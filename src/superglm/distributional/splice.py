"""A severity law spliced from a body and a generalized Pareto tail at one fixed threshold."""

from __future__ import annotations

import ast
import copy
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
import scipy.linalg
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, optimize, special

from superglm._experimental import warn_experimental
from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm.distributional.api import SuperLSS, _renderer
from superglm.distributional.binding import BoundPredictor, bind_predictor
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.generalized_pareto import GeneralizedParetoLSS
from superglm.distributional.families.log_normal import LogNormalLS
from superglm.distributional.kernels._gamma_windows import gamma_shape_scale_window_jets
from superglm.distributional.kernels._severity_primitives import logratio
from superglm.distributional.offsets import (
    normalize_offset,
    prediction_offsets,
    shape_fit_offsets,
    sources_of,
    sum_offset_sources,
    take_offset,
)
from superglm.distributional.rebuild import unfitted_clone
from superglm.distributional.response import unvalidated_response, validated_response_array
from superglm.distributional.row_law import (
    LEVELS,
    DistributionCurve,
    check_curve_request,
    curve_grid,
    finite_amounts,
    refuse_missing,
    row_log_density,
)
from superglm.distributional.weights import WeightContract, _weight_values
from superglm.distributions import Binomial, resolve_distribution
from superglm.model.api import SuperGLM
from superglm.model.base import model_build_design_matrix
from superglm.model.fit_state import fitted_lambda2
from superglm.model.reml_setup import collect_reml_groups
from superglm.reml.penalty_algebra import build_penalty_components
from superglm.terms import TermInput

_VERSION = 1
_LOCATION_LOG_NORMAL = LogNormalLS(parametrisation="location", scale_floor=0)
_FREQUENCY = WeightContract("frequency")
_LOG_TINY = np.log(np.finfo(np.float64).tiny)
_LOG_HALF_SMALLEST = np.log(np.finfo(np.float64).smallest_subnormal) - np.log(2.0)
_LOG_UNIT_ROUNDOFF = -53.0 * np.log(2.0)
_METHODS = ("split", "layer")
_PIECES = ("body", "tail", "exceedance")

type _Body = GammaLS | LogNormalLS
type _Method = Literal["split", "layer"]
type _FitMethod = Literal["fit", "fit_reml"]


def _aligned(frame: EagerFrame, values: object, name: str) -> None:
    if isinstance(values, pd.Series) and isinstance(frame.native, pd.DataFrame):
        if not values.index.equals(frame.native.index):
            raise ValueError(f"{name} index must match X in row order")


@contextmanager
def _split_offsets(model: SuperLSS, rows: NDArray) -> Iterator[None]:
    """Give the component fit its row subset and keep the original declarations."""
    templates = model._predictors
    model._predictors = tuple(
        replace(predictor, offset=take_offset(sources_of(predictor), rows))
        if any(not isinstance(source, str) for source in sources_of(predictor))
        else predictor
        for predictor in templates
    )
    try:
        yield
    finally:
        model._predictors = templates


def _row_values(X: FrameLike, values: ArrayLike, name: str) -> NDArray[np.float64]:
    frame = as_eager_frame(X)
    _aligned(frame, values, name)
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        return np.broadcast_to(array, (len(frame),))
    if array.shape != (len(frame),):
        raise ValueError(f"{name} must be a scalar or one value per row of X")
    return array


def _log_window(family: _Body, a: ArrayLike, b: ArrayLike, theta: NDArray) -> NDArray:
    return family.log_window_probability(np.asarray(a), np.asarray(b), theta)


def _body_quantile(family: _Body, log_p: NDArray, theta: NDArray, u: float) -> NDArray:
    if isinstance(family, LogNormalLS):
        mu, sigma = _log_normal_coordinates(family, theta)
        return np.exp(np.minimum(np.log(u), mu + sigma * special.ndtri_exp(log_p)))

    mean, cv = theta.T
    shape = 1.0 / (cv * cv)
    lower = log_p <= -np.log(2.0)
    quantile = np.empty(len(log_p))
    quantile[lower] = special.gammaincinv(shape[lower], np.exp(log_p[lower]))
    quantile[~lower] = special.gammainccinv(shape[~lower], -np.expm1(log_p[~lower]))
    with np.errstate(over="ignore", invalid="ignore"):
        quantile *= mean / shape
    # The parent probability, Gamma scale or scaled inverse can fall outside float64 range.
    use_log = (log_p < _LOG_TINY) | (quantile == 0) | ~np.isfinite(quantile)
    for i in np.flatnonzero(use_log):
        log_scale = np.log(mean[i]) - np.log(shape[i])
        log_u = np.log(u)
        log_normalizer = special.gammaln(shape[i] + 1.0)

        def residual(log_y):
            log_x = log_y - log_scale
            if log_x < _LOG_UNIT_ROUNDOFF:
                # e**(-x) <= P(shape,x)*Gamma(shape+1)/x**shape <= 1.
                return shape[i] * log_x - log_normalizer - log_p[i]
            y = u if log_y == log_u else np.exp(log_y)
            return _log_window(family, 0.0, y, theta[i : i + 1])[0] - log_p[i]

        if residual(_LOG_HALF_SMALLEST) >= 0.0:
            quantile[i] = 0.0
        elif residual(log_u) <= 0.0:
            quantile[i] = u
        else:
            quantile[i] = np.exp(optimize.brentq(residual, _LOG_HALF_SMALLEST, log_u, xtol=2e-13))
    return np.minimum(quantile, u)


def _log_normal_coordinates(family: LogNormalLS, theta: NDArray) -> tuple[NDArray, NDArray]:
    first, sigma = theta.T
    mu = np.log(first) - 0.5 * sigma**2 if family.parametrisation == "mean" else first
    return mu, sigma


def _log_body_moment(family: _Body, a: ArrayLike, b: ArrayLike, theta: NDArray) -> NDArray:
    """Log of E[Y 1(a < Y <= b)] by exponentially tilting the density."""
    if isinstance(family, GammaLS):
        mean, cv = theta.T
        v = cv * cv
        with np.errstate(over="ignore"):
            shifted = np.column_stack((mean * (1.0 + v), cv / np.sqrt(1.0 + v)))
        finite = np.isfinite(shifted[:, 0]) & (shifted[:, 1] > 0.0)
        if np.all(finite):
            return np.log(mean) + _log_window(family, a, b, shifted)
        lo, hi, _ = np.broadcast_arrays(a, b, mean)
        log_mass = np.empty(len(mean))
        if np.any(finite):
            log_mass[finite] = family.log_window_probability(
                lo[finite], hi[finite], shifted[finite]
            )
        rows = ~finite
        log_mass[rows] = gamma_shape_scale_window_jets(
            lo[rows],
            hi[rows],
            1.0 / v[rows] + 1.0,
            np.log(mean[rows]) + 2.0 * np.log(cv[rows]),
            order=0,
        )[0]
        return np.log(mean) + log_mass

    mu, sigma = _log_normal_coordinates(family, theta)
    shifted = np.column_stack((mu + sigma**2, sigma))
    log_mean = np.log(theta[:, 0]) if family.parametrisation == "mean" else mu + 0.5 * sigma**2
    return log_mean + _log_window(_LOCATION_LOG_NORMAL, a, b, shifted)


def _log_ramp_mean(family: _Body, a: float, w: float, theta: NDArray) -> float:
    """Log of E[Y-a | a < Y <= a+w] when subtracting moments loses precision."""
    # In log response the normalizing mass is proportional to a Gamma
    # density times y, or a normal density for the lognormal.
    ratio = w / a
    end = np.log1p(ratio) if np.isfinite(ratio) else np.log(w) - np.log(a)
    first, second = theta
    if isinstance(family, GammaLS):
        shape = 1.0 / (second * second)
        mode = logratio(first, a)
        peak = np.clip(mode, 0.0, end)
        offset = peak - mode
        rate = np.exp(np.log(shape) + offset)
        slope = -shape * np.expm1(offset) if abs(offset) < 0.5 else shape - rate
        scale = 1.0 / max(1.0, abs(slope), np.sqrt(rate))

        def log_density(delta):
            # exp(d)-1-d = d² * 1F1(1;3;d)/2, stable near the peak.
            if abs(delta) < 0.5:
                curvature = (rate * delta) * delta * (0.5 * special.hyp1f1(1, 3, delta))
            else:
                curvature = rate * (np.expm1(delta) - delta)
            return slope * delta - curvature
    else:
        mu, sigma = _log_normal_coordinates(family, theta[None, :])
        mode = mu[0] - np.log(a)
        peak = np.clip(mode, 0.0, end)
        z_peak = (peak - mode) / sigma[0]
        scale = min(1.0, sigma[0] / max(1.0, abs(z_peak)))

        def log_density(delta):
            shift = delta / sigma[0]
            return -shift * (z_peak + 0.5 * shift)

    # The slope and curvature at the clipped mode set the local width.
    # Map each side separately by distance = scale*t/(1-t), so even a
    # window many widths across spends quadrature nodes near the mode.
    mass = ramp = 0.0
    pivot = min(end, peak + scale)
    log_expm1_pivot = np.log(-np.expm1(-pivot))
    for sign, extent in ((-1, peak), (1, end - peak)):
        if extent <= 0.0:
            continue
        bound = extent / (scale + extent)

        def integrand(t, payout):
            delta = sign * scale * (t / (1.0 - t))
            log_weight = log_density(delta) - 2.0 * np.log1p(-t)
            if payout:
                x = min(peak + delta, end)
                if x <= 0.0:
                    return 0.0
                # Divide expm1(x) by expm1(pivot) before integrating.
                log_weight += x - pivot + np.log(-np.expm1(-x)) - log_expm1_pivot
            return np.exp(log_weight)

        mass += integrate.quad(integrand, 0.0, bound, args=(False,), epsabs=0, epsrel=1e-10)[0]
        ramp += integrate.quad(integrand, 0.0, bound, args=(True,), epsabs=0, epsrel=1e-10)[0]
    if not (0.0 < mass < np.inf and 0.0 < ramp < np.inf):
        raise ArithmeticError("body layer moment could not be resolved in float64")
    return np.log(a) + pivot + log_expm1_pivot + np.log(ramp / mass)


def _body_layer(family: _Body, a: NDArray, w: NDArray, u: float, theta: NDArray) -> NDArray:
    b = np.minimum(a + w, u)
    log_norm = _log_window(family, 0.0, u, theta)
    above = np.exp(np.log(w) + _log_window(family, b, u, theta) - log_norm)
    ramp = np.zeros(len(a))
    rows = b > a
    if np.any(rows):
        lo, hi, width, params = a[rows], b[rows], w[rows], theta[rows]
        log_mass = _log_window(family, lo, hi, params)
        log_moment = _log_body_moment(family, lo, hi, params)
        norm = log_norm[rows]
        with np.errstate(divide="ignore", invalid="ignore"):
            gap = np.log(lo) + log_mass - log_moment
            log_value = log_moment - norm + np.log(-np.expm1(np.minimum(gap, 0.0)))
        value = np.exp(log_value)
        # The ramp is at most width times its conditional probability.
        log_bound = log_mass - norm + np.log(width)
        negligible = log_bound <= _LOG_HALF_SMALLEST
        value[negligible] = 0.0
        fallback = (lo > 0) & ~negligible & ((gap > -0.01) | ~np.isfinite(value))
        for i in np.flatnonzero(fallback):
            log_ramp = _log_ramp_mean(family, float(lo[i]), float(width[i]), params[i])
            value[i] = np.exp(log_mass[i] - norm[i] + log_ramp)
        ramp[rows] = value
    return np.minimum(above + ramp, w)


def _tail_layer(family: GeneralizedParetoLSS, a: NDArray, w: NDArray, theta: NDArray, q: NDArray):
    """Integrate q*S over [a, a+w] after shifting the GPD scale to a."""
    scale, shape = theta.T
    log_width = np.log(w)
    with np.errstate(divide="ignore", over="ignore"):
        log_xi = np.log(shape)
        log_scale = np.logaddexp(np.log(scale), log_xi + np.log(a))
        log_r = log_width - log_scale
        log_z = log_xi + log_r
        # h = log1p(xi*w/scale_at_a)/xi. Its small-argument limit is w/scale_at_a.
        log_h = log_r.copy()
        ordinary = log_z >= -36.0
        log_h[ordinary] = np.log(np.logaddexp(0.0, log_z[ordinary])) - log_xi[ordinary]
        log_decay = np.log1p(-shape)
        log_k = log_h + log_decay
        log_area = np.where(
            log_k < -36.0,
            np.where(ordinary, log_scale + log_h, log_width),
            log_scale - log_decay + np.log(-np.expm1(-np.exp(log_k))),
        )
        log_survival = family.log_window_probability(a, np.inf, theta)
        return np.minimum(np.exp(np.log(q) + log_survival + log_area), w)


def _window_probability(u: float, y: NDArray, survival: bool, law: tuple) -> NDArray:
    """``P(Y > y)`` or ``P(Y <= y)`` per row of predicted components ``law``."""
    family, tail_family, body, tail, q, mass, valid = law
    out = np.full(len(q), np.nan)
    out[valid & (y <= 0.0)] = float(survival)
    boundary = valid & (y == u)
    out[boundary] = q[boundary] if survival else mass[boundary]
    below = valid & (y > 0.0) & (y < u)
    if np.any(below):
        params, z, p = body[below], y[below], q[below]
        log_norm = _log_window(family, 0.0, u, params)
        lo, hi = (z, u) if survival else (0.0, z)
        log_ratio = _log_window(family, lo, hi, params) - log_norm
        conditional = np.exp(np.minimum(log_ratio, 0.0))
        out[below] = mass[below] * conditional + (p if survival else 0.0)
    above = valid & (y > u) & np.isfinite(y) & (q > 0.0)
    if np.any(above):
        log_sf = tail_family.log_window_probability(y[above] - u, np.inf, tail[above])
        if survival:
            out[above] = np.exp(np.log(q[above]) + log_sf)
        else:
            out[above] = np.minimum(mass[above] - q[above] * np.expm1(log_sf), 1.0)
    out[valid & (y > u) & ((q == 0.0) | (y == np.inf))] = float(not survival)
    return out


@dataclass(frozen=True)
class _ExceedanceOffset:
    """The exceedance model's offset declaration, resolved like a predictor's."""

    offset: tuple | None
    name: ClassVar[str] = "exceedance"


@dataclass(frozen=True, eq=False)
class _Config:
    """Everything the constructor fixes. The pieces here are templates and are never fitted."""

    method: _Method
    threshold: float
    body: SuperLSS
    tail: SuperLSS
    exceedance: SuperGLM | None
    exceedance_offset: _ExceedanceOffset


@dataclass(frozen=True)
class _Unfitted:
    tag: ClassVar[str] = "unfitted"


def _kaplan_meier_share(loss: NDArray, right: NDArray, counts: NDArray, u: float) -> float:
    """The count-weighted Kaplan-Meier (1958) estimate of ``P(Y > u)``.

    ``prod (1 - d_j / n_j)`` over the distinct complete losses ``t_j <= u``, where
    ``d_j`` counts the claims complete at ``t_j`` and ``n_j`` those with a loss or
    limit at or above it: a claim censored at ``t_j`` is still at risk there. With
    no limit below ``u`` the product is the plain share of claims above ``u``.
    """
    events = ~right & (loss <= u)
    times, slot = np.unique(loss[events], return_inverse=True)
    deaths = np.bincount(slot, weights=counts[events], minlength=len(times))
    order = np.argsort(loss, kind="stable")
    below = np.concatenate(([0.0], np.cumsum(counts[order])))
    at_risk = below[-1] - below[np.searchsorted(loss[order], times, side="left")]
    return float(np.prod(1.0 - deaths / at_risk))


@dataclass(frozen=True, eq=False)
class _Record:
    """What :meth:`Splice.summary` reports of one fit's rows.

    ``rows`` packs each piece's rows of the ``n_rows`` given to the fit as bits;
    ``counts`` holds each piece's rows, censored rows and summed counts. The shares
    are count-weighted over the rows with a positive count.
    """

    n_rows: int
    rows: Mapping[str, NDArray[np.uint8]]
    counts: Mapping[str, tuple[int, int, float]]
    observed_share: float
    fitted_share: float

    @classmethod
    def of(
        cls,
        n_rows: int,
        positions: NDArray,
        counts: NDArray,
        pieces: Mapping[str, tuple[NDArray, NDArray]],
        observed_share: float,
        q: NDArray,
    ) -> _Record:
        """``pieces`` maps each piece to its rows of ``positions`` and their censoring."""

        def packed(rows: NDArray) -> NDArray[np.uint8]:
            mask = np.zeros(n_rows, dtype=bool)
            mask[positions[rows]] = True
            return np.packbits(mask)

        total = float(counts.sum())
        return cls(
            n_rows,
            {role: packed(rows) for role, (rows, _) in pieces.items()},
            {
                role: (len(rows), int(np.count_nonzero(censored)), float(counts[rows].sum()))
                for role, (rows, censored) in pieces.items()
            },
            observed_share,
            float(counts @ q) / total,
        )

    def piece_rows(self, role: str) -> NDArray[np.intp]:
        """The piece's rows of the frame the splice was fitted on."""
        return np.flatnonzero(np.unpackbits(self.rows[role], count=self.n_rows))


@dataclass(frozen=True, eq=False)
class _Fitted:
    """One published fit: its pieces, the revision each had then, their smoothing and rows."""

    fit_method: _FitMethod
    body: SuperLSS
    tail: SuperLSS
    exceedance: SuperGLM | None
    revisions: tuple[int, int, int]
    lambdas: dict[str, float]
    record: _Record
    tag: ClassVar[str] = "fitted"


type _State = _Unfitted | _Fitted

#: The splice's lifecycle as (state, event) -> next state. ``fit`` and ``fit_reml``
#: publish a fit from either state. Unpickling a fitted splice restores its fit onto a
#: new, unfitted one. A failed fit publishes nothing: the pieces are fitted as copies
#: of the templates and the state moves only once all of them have fitted. A piece
#: refitted outside the splice leaves the state ``fitted`` with a revision that no
#: longer matches, and every answer refuses until the splice is refitted.
MOVES: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("unfitted", "fit"): "fitted",
        ("fitted", "fit"): "fitted",
        ("unfitted", "restore"): "fitted",
    }
)


def _advance(splice: Splice, event: str, fitted: _Fitted) -> None:
    """Move ``splice`` by ``event`` to ``fitted``; the only writer of a splice's state."""
    target = MOVES.get((splice._state.tag, event))
    if target != fitted.tag:
        raise ValueError(f"a {splice._state.tag} splice has no {event!r} move")
    splice._state = fitted


def _revision(model: SuperLSS | SuperGLM | None) -> int:
    if model is None:
        return 0
    if isinstance(model, SuperLSS):
        return 0 if model._model is None else model._model.fit_state.revision
    return model._fit_revision


def _check_method(method: object) -> _Method:
    if method not in _METHODS:
        raise ValueError(f"method must be 'split' or 'layer'; got {method!r}.")
    return method  # type: ignore[return-value]


def _check_threshold(threshold: object) -> float:
    try:
        u = np.nan if isinstance(threshold, bool) else float(threshold)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        u = np.nan
    if not (np.isfinite(u) and u > 0.0):
        raise ValueError(f"threshold must be a finite positive amount; got {threshold!r}.")
    return u


def _check_body(family: object) -> None:
    if not isinstance(family, GammaLS | LogNormalLS):
        raise TypeError(
            "Splice takes a GammaLS or LogNormalLS body family, as in "
            f"Splice(LogNormalLS(), threshold=...); got {type(family).__name__}."
        )


def _check_tail(family: object) -> None:
    if not isinstance(family, GeneralizedParetoLSS):
        raise TypeError(
            f"Splice's tail must be a GeneralizedParetoLSS family; got {type(family).__name__}. "
            "Leave tail= unset to use GeneralizedParetoLSS()."
        )


def _refuse_layer_exceedance(method: _Method, *given: object) -> None:
    if method == "layer" and any(value is not None for value in given):
        raise ValueError(
            "The exceedance model belongs to the split method: the layer method reads "
            "P(Y > u) from the body. Remove the exceedance settings, or pass method='split'."
        )


def _route(
    predictors: Sequence[object], body: object, tail: object
) -> dict[str, dict[str, BoundPredictor]]:
    """Each declaration under the piece whose family instance made it."""
    routed: dict[str, dict[str, BoundPredictor]] = {"body": {}, "tail": {}}
    for position, predictor in enumerate(predictors, start=2):
        if not isinstance(predictor, BoundPredictor):
            raise TypeError(
                f"Splice argument {position} must be a declaration made by the body's or the "
                f"tail's helpers, such as body.scale(...); got {type(predictor).__name__}."
            )
        role = "body" if predictor.family is body else "tail" if predictor.family is tail else None
        if role is None:
            raise ValueError(
                f"The declaration for {predictor.name!r} comes from a family instance that is "
                "neither the body nor the tail. Declare it with the helpers of the family passed "
                "first, or of the family passed as tail=."
            )
        if predictor.name in routed[role]:
            raise ValueError(
                f"Splice got two declarations for the {role}'s {predictor.name!r}. "
                "Declare each parameter once."
            )
        routed[role][predictor.name] = predictor
    return routed


def _declarations(
    family: Any, routed: Mapping[str, BoundPredictor], terms: tuple, main: str
) -> tuple[BoundPredictor, ...]:
    """A declaration per parameter: the given one, else ``terms`` on ``main`` and intercepts."""
    return tuple(
        routed.get(spec.name)
        or bind_predictor(family, spec.name, *(terms if spec.name == main else ()))
        for spec in family.parameters
    )


def _glm_components(model: SuperGLM, X: FrameLike, y: NDArray, weights: NDArray | None) -> list:
    """The fitted exceedance model's penalty components.

    A model fitted with ``retain_fit_state=False`` keeps no design: a REML fit keeps its
    components, and a fixed fit's are read from the design an unfitted copy builds on
    the same rows.
    """
    design = model
    if model._dm is None:
        kept = getattr(model, "_reml_penalties", None)
        if kept is not None:
            return list(kept)
        design = model.clone_unfitted()
        with warnings.catch_warnings():
            # The fit has already warned about these rows.
            warnings.simplefilter("ignore")
            model_build_design_matrix(
                design, X, y, np.ones(len(y)) if weights is None else weights, None
            )
    matrices = design._dm.group_matrices
    return build_penalty_components(matrices, collect_reml_groups(design._groups, matrices))


def _glm_lambdas(model: SuperGLM, components: list) -> dict[str, float]:
    """The fitted exceedance model's smoothing strength for each penalty component."""
    searched = getattr(model, "_reml_lambdas", None)
    if searched is not None:
        return {str(name): float(value) for name, value in searched.items()}
    fixed = fitted_lambda2(model)
    return {
        item.name: float(
            fixed.get(item.name, fixed.get(item.group_name, 0.0))
            if isinstance(fixed, Mapping)
            else fixed
        )
        for item in components
    }


def _frequency_copy[M: (SuperLSS, SuperGLM)](model: M) -> M:
    """An unfitted copy of a piece that reads ``sample_weight`` as claim counts."""
    if isinstance(model, SuperLSS):
        copied = unfitted_clone(model)
        copied._weight_contract = _FREQUENCY
        return copied
    copied = model.clone_unfitted()
    copied._weight_semantics = "frequency"
    copied._config = copied._config.with_value(weight_semantics="frequency")
    return copied


def _censoring(censored: ArrayLike | None, n_rows: int) -> NDArray:
    if censored is None:
        return np.zeros(n_rows, dtype=bool)
    right = np.asarray(censored, dtype=object if isinstance(censored, list | tuple) else None)
    if right.ndim != 0 and right.shape != (n_rows,):
        raise ValueError("censored must be a boolean flag per row or one boolean scalar")
    return np.broadcast_to(right, (n_rows,))


def _boolean(right: NDArray) -> NDArray:
    if right.dtype.kind == "b":
        return right
    if right.dtype.kind != "O" or any(not isinstance(v, bool | np.bool_) for v in right):
        raise ValueError("censored must be a boolean flag per row or one boolean scalar")
    return right.astype(bool)


def _lambda_error(role: str, error: ValueError) -> ValueError | None:
    """A piece's refusal of ``lambdas`` names, restated in the splice's names."""
    problem, _, names = str(error).partition(": ")
    if problem not in ("unknown penalty lambda names", "missing penalty lambda names"):
        return None
    qualified = ", ".join(f"{role}.{name}" for name in ast.literal_eval(names))
    if problem.startswith("unknown"):
        return ValueError(
            f"lambdas has {role} names the {role} does not have: {qualified}. Copy the names "
            "from a fitted splice's lambdas_."
        )
    return ValueError(
        f"fit holds every smoothing strength of the {role} fixed, and lambdas lacks "
        f"{qualified}. Name all of them (a fitted splice's lambdas_ has them), or call "
        "fit_reml to estimate them."
    )


def _restore_splice(version: int, config: tuple, fitted: tuple | None) -> Splice:
    if version != _VERSION:
        raise ValueError(f"unsupported Splice artifact version {version}")
    splice = Splice.__new__(Splice)
    *settings, offset = config
    splice._config = _Config(*settings, _ExceedanceOffset(offset))
    splice._state = _Unfitted()
    if fitted is not None:
        fit_method, body, tail, exceedance, lambdas, record = fitted
        revisions = (_revision(body), _revision(tail), _revision(exceedance))
        restored = _Fitted(fit_method, body, tail, exceedance, revisions, lambdas, record)
        _advance(splice, "restore", restored)
    return splice


def _converged(model: SuperLSS | SuperGLM) -> bool:
    """Whether the piece converged, as its own summary says.

    A ``SuperLSS`` result counts its smoothing search; a ``SuperGLM`` REML fit's
    smoothing search is its ``_reml_result``.
    """
    if isinstance(model, SuperLSS):
        return bool(model.result_.converged)
    search = getattr(model, "_reml_result", None)
    return bool((model.result if search is None else search).converged)


def _terms_text(model: SuperLSS | SuperGLM) -> str:
    """The piece's terms by parameter, or "intercept only" for a piece without any."""
    if isinstance(model, SuperLSS):
        named = {p.name: [*p.features, *p.interaction_specs] for p in model.predictors_}
    else:
        named = {"": [*model._specs, *model._interaction_specs]}
    if not any(named.values()):
        return "intercept only"
    parts = [
        (f"{name}: " if name else "") + (", ".join(map(str, terms)) or "intercept only")
        for name, terms in named.items()
    ]
    return "; ".join(parts)


@dataclass(frozen=True, eq=False)
class SpliceSummary:
    """A fitted splice's report, from :meth:`Splice.summary`.

    ``pieces`` has one row per piece: its fit method, whether it converged, its rows,
    censored rows, claims (the counts summed) and terms, "intercept only" for a piece
    fitted without any. ``observed_share`` is the count-weighted Kaplan-Meier estimate
    of the share of claims above the threshold in the training rows, which counts a
    claim censored at a limit below the threshold as at risk up to its limit; with no
    such limit, as always in the split method, it is the plain share. ``fitted_share``
    is the count-weighted mean of the fitted ``q`` over the same rows. ``tables`` holds
    each piece's own ``summary()``. Printing it shows all of these.
    """

    family: str
    threshold: float
    method: Literal["split", "layer"]
    observed_share: float
    fitted_share: float
    pieces: pd.DataFrame
    tables: Mapping[str, Any]

    def __str__(self) -> str:
        source = "the exceedance model" if self.method == "split" else "the body, 1 - F_body(u)"
        lines = [
            f"{self.family} at threshold u = {self.threshold:,.6g}",
            f"Share of claims above u: observed (Kaplan-Meier) {self.observed_share:.4f}, "
            f"fitted mean of q {self.fitted_share:.4f} (q from {source})",
            "",
            self.pieces.to_string(),
        ]
        for role, table in self.tables.items():
            text = table.to_string() if isinstance(table, pd.DataFrame) else str(table)
            lines += ["", f"{role}:", text]
        return "\n".join(lines)

    __repr__ = __str__


class Splice:
    """A severity law joined at a threshold ``u`` from a body and a generalized Pareto tail.

    Configure the pieces here, then call :meth:`fit` or :meth:`fit_reml` with the loss
    rows. The law below ``u`` is the body; above ``u`` it is ``u`` plus a generalized
    Pareto excess, and ``q = P(Y > u | x)`` joins them. Two methods differ only in the
    body's fit and in ``q``:

    - ``"split"`` (default): the body is fitted to the losses at or below ``u``,
      truncated at ``u``, and ``q`` is a binomial :class:`SuperGLM` of ``Y > u``. A
      censored limit must be at or above ``u``, so that each row's side is known.
    - ``"layer"``: the body is fitted to every loss capped at ``u`` (a loss above ``u``
      is censored there), and ``q`` is the body's own ``1 - F_body(u | x)``. A censored
      limit may sit anywhere; one below ``u`` censors the body only.

    In both methods the tail is fitted to the excess ``Y - u`` of the losses above ``u``.

    Parameters
    ----------
    body : GammaLS or LogNormalLS
        The body family, passed first.
    *predictors : BoundPredictor
        Declarations made by the body's helpers (``body.scale(cat("region"))``) or the
        tail's (``tail.shape(...)``). A declaration replaces that parameter's default,
        terms and offset alike.
    threshold : float
        The threshold ``u``, a finite positive amount. A complete loss equal to ``u``
        belongs to the body.
    terms : sequence of terms, default=()
        Terms for each piece's main parameter: the body's first parameter, the tail's
        ``scale`` and, in the split method, the exceedance model. Every other parameter
        is intercept-only unless declared.
    method : {"split", "layer"}, default="split"
        How the body is fitted and where ``q`` comes from, as above.
    tail : GeneralizedParetoLSS, optional
        The tail family whose helpers made any tail declarations. Defaults to
        ``GeneralizedParetoLSS()``.
    exceedance_terms : sequence of terms, optional
        The exceedance model's terms in the split method; defaults to ``terms``.
    exceedance_offset : column name or array-like, optional
        A fixed addition to the exceedance model's linear predictor, in the split method.
    discrete, n_bins, separation
        Passed to every piece, as on :class:`SuperLSS` and :class:`SuperGLM`.

    Notes
    -----
    ``sample_weight`` is always an integer count of identical claims. The pieces are
    fitted as copies: ``body_``, ``tail_`` and ``exceedance_`` (``None`` in the layer
    method) are the fitted pieces, and refitting one of them outside the splice makes
    every answer refuse until the splice is refitted. ``lambdas_`` names each smoothing
    strength by its piece, a dot and the piece's own name, as ``"body.mean:age#wiggle"``,
    ``"tail.scale:age#wiggle"`` or ``"exceedance.age"``, and ``lambdas=`` takes the same
    names. Every answer takes ``X`` first and an ``offsets=`` mapping keyed by
    ``"body.<parameter>"``, ``"tail.<parameter>"`` or ``"exceedance"`` for the new rows'
    values of array offsets; column offsets are read from ``X``. A pickle, joblib or
    ``copy.deepcopy`` round trip keeps the method, threshold and fitted pieces.
    """

    def __init__(
        self,
        body: GammaLS | LogNormalLS,
        /,
        *predictors: BoundPredictor,
        threshold: float,
        terms: Sequence[TermInput] = (),
        method: Literal["split", "layer"] = "split",
        tail: GeneralizedParetoLSS | None = None,
        exceedance_terms: Sequence[TermInput] | None = None,
        exceedance_offset: str | ArrayLike | None = None,
        discrete: bool = False,
        n_bins: int | Mapping[str, int] = 256,
        separation: Literal["warn", "error", "ignore"] = "warn",
    ) -> None:
        method = _check_method(method)
        u = _check_threshold(threshold)
        _check_body(body)
        tail = GeneralizedParetoLSS() if tail is None else tail
        _check_tail(tail)
        _refuse_layer_exceedance(method, exceedance_terms, exceedance_offset)
        routed = _route(predictors, body, tail)
        terms = tuple(terms)
        settings: dict[str, Any] = {
            "weight_semantics": "frequency",
            "discrete": discrete,
            "n_bins": n_bins,
            "separation": separation,
        }
        main = body.parameters[0].name
        exceedance = None
        if method == "split":
            exceedance = SuperGLM(
                family="binomial",
                terms=copy.deepcopy(list(terms if exceedance_terms is None else exceedance_terms)),
                discrete=discrete,
                n_bins=dict(n_bins) if isinstance(n_bins, Mapping) else n_bins,
                separation=separation,
                weight_semantics="frequency",
            )
        self._start(
            _Config(
                method,
                u,
                SuperLSS(body, *_declarations(body, routed["body"], terms, main), **settings),
                SuperLSS(tail, *_declarations(tail, routed["tail"], terms, "scale"), **settings),
                exceedance,
                _ExceedanceOffset(normalize_offset(exceedance_offset)),
            )
        )

    @classmethod
    def from_models(
        cls,
        *,
        body: SuperLSS,
        tail: SuperLSS,
        threshold: float,
        method: Literal["split", "layer"] = "split",
        exceedance: SuperGLM | None = None,
        exceedance_offset: str | ArrayLike | None = None,
    ) -> Splice:
        """Build a splice from configured pieces, for settings the constructor does not take.

        ``body`` is a :class:`SuperLSS` with a ``GammaLS`` or ``LogNormalLS`` family,
        ``tail`` one with ``GeneralizedParetoLSS``, and ``exceedance`` a binomial
        :class:`SuperGLM`, required in the split method and refused in the layer
        method. The splice copies them, sets ``weight_semantics="frequency"`` on the
        copies, and fits the copies; the models passed are never fitted or changed, and
        a fitted model is read as configuration only.
        """
        method = _check_method(method)
        u = _check_threshold(threshold)
        if not isinstance(body, SuperLSS):
            raise TypeError(
                "from_models takes body=SuperLSS(GammaLS() or LogNormalLS(), ...); "
                f"got {type(body).__name__}."
            )
        _check_body(body.family)
        if not isinstance(tail, SuperLSS):
            raise TypeError(
                "from_models takes tail=SuperLSS(GeneralizedParetoLSS(), ...); "
                f"got {type(tail).__name__}."
            )
        _check_tail(tail.family)
        _refuse_layer_exceedance(method, exceedance, exceedance_offset)
        if method == "split" and not (
            isinstance(exceedance, SuperGLM)
            and isinstance(resolve_distribution(exceedance.family), Binomial)
        ):
            raise TypeError(
                "The split method takes exceedance=SuperGLM(family='binomial', terms=[...]), "
                f"got {type(exceedance).__name__}. Pass method='layer' to read P(Y > u) from "
                "the body instead."
            )
        splice = cls.__new__(cls)
        splice._start(
            _Config(
                method,
                u,
                _frequency_copy(body),
                _frequency_copy(tail),
                None if exceedance is None else _frequency_copy(exceedance),
                _ExceedanceOffset(normalize_offset(exceedance_offset)),
            )
        )
        return splice

    def _start(self, config: _Config) -> None:
        self._config = config
        self._state: _State = _Unfitted()

    def __reduce__(self) -> tuple[Any, tuple]:
        config = self._config
        fitted = None
        if self._state.tag == "fitted":
            state = self._current()
            fitted = (
                state.fit_method,
                state.body,
                state.tail,
                state.exceedance,
                state.lambdas,
                state.record,
            )
        return _restore_splice, (
            _VERSION,
            (
                config.method,
                config.threshold,
                config.body,
                config.tail,
                config.exceedance,
                config.exceedance_offset.offset,
            ),
            fitted,
        )

    @property
    def threshold(self) -> float:
        """The threshold ``u`` separating the body from strictly larger losses."""
        return self._config.threshold

    @property
    def method(self) -> Literal["split", "layer"]:
        """``"split"`` or ``"layer"``."""
        return self._config.method

    def _published(self) -> _Fitted:
        state = self._state
        if not isinstance(state, _Fitted):
            raise RuntimeError("This Splice is not fitted. Call fit(X, y) or fit_reml(X, y) first.")
        return state

    @property
    def body_(self) -> SuperLSS:
        """The fitted body."""
        return self._published().body

    @property
    def tail_(self) -> SuperLSS:
        """The fitted tail, a model of the excess ``Y - u`` above ``u``."""
        return self._published().tail

    @property
    def exceedance_(self) -> SuperGLM | None:
        """The fitted binomial model of ``Y > u`` in the split method; ``None`` in the layer method."""
        return self._published().exceedance

    @property
    def lambdas_(self) -> dict[str, float]:
        """Every piece's smoothing strengths under piece-qualified names, ready for ``lambdas=``."""
        return dict(self._current().lambdas)

    def fit(
        self,
        X: FrameLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        *,
        censored: ArrayLike | None = None,
        lambdas: Mapping[str, float] | None = None,
    ) -> Splice:
        """Fit every piece with its ``fit``, holding smoothing strengths fixed.

        Parameters
        ----------
        X : DataFrame
            The loss rows, with every column the pieces read.
        y : array-like of shape (n_rows,)
            Positive loss amounts, or the limit for a censored row.
        sample_weight : array-like of shape (n_rows,), optional
            Integer counts of identical claims. Rows with a count of zero are dropped
            before their values are checked.
        censored : bool or array-like of shape (n_rows,), optional
            ``True`` for a row whose loss is known only to exceed its limit ``y``. In the
            split method a limit must be at or above ``threshold``.
        lambdas : mapping of str to float, optional
            Smoothing strengths under ``lambdas_``'s names. A piece with smooth terms
            needs every one of its strengths named; the exceedance model, named
            nowhere, keeps its configured ``spline_penalty``.

        Returns
        -------
        Splice
            This splice, fitted.
        """
        return self._fit("fit", X, y, sample_weight, censored, lambdas, {})

    def fit_reml(
        self,
        X: FrameLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        *,
        censored: ArrayLike | None = None,
        lambdas: Mapping[str, float] | None = None,
        reml_tol: float | None = None,
        max_reml_iter: int | None = None,
    ) -> Splice:
        """Fit every piece with its ``fit_reml``, estimating smoothing strengths.

        Takes the arguments of :meth:`fit`. ``reml_tol`` and ``max_reml_iter`` go to every
        piece's ``fit_reml``, which keeps its own default where they are ``None``.
        ``lambdas`` gives starting strengths under ``lambdas_``'s names, as
        :meth:`SuperLSS.fit_reml` reads its ``lambdas``: the search still chooses every
        strength, and any subset may be named. Body and tail names start that piece's
        search; exceedance names start the exceedance model's, as
        :meth:`SuperGLM.fit_reml`'s ``lambda2_init``. Hold a term's strength on the term,
        with ``lambda_policy=LambdaPolicy.fixed(value)``, or every strength with
        :meth:`fit`.
        """
        options = {
            name: value
            for name, value in (("reml_tol", reml_tol), ("max_reml_iter", max_reml_iter))
            if value is not None
        }
        return self._fit("fit_reml", X, y, sample_weight, censored, lambdas, options)

    def _lambda_parts(self, lambdas: Mapping[str, float] | None) -> dict[str, dict[str, float]]:
        pieces = _PIECES if self.method == "split" else _PIECES[:2]
        parts: dict[str, dict[str, float]] = {piece: {} for piece in _PIECES}
        if lambdas is None:
            return parts
        if not isinstance(lambdas, Mapping):
            raise TypeError(
                "lambdas must be a mapping from piece-qualified names, such as "
                "'body.mean:age#wiggle', to smoothing strengths"
            )
        for name, value in lambdas.items():
            piece, dot, own = str(name).partition(".")
            if not (dot and own and piece in pieces):
                raise ValueError(
                    f"lambdas name {name!r} names no piece of this splice. A name is a piece, "
                    "a dot and that piece's own penalty name: "
                    f"{', '.join(repr(f'{p}.<name>') for p in pieces)}. "
                    "Copy them from a fitted splice's lambdas_."
                )
            parts[piece][own] = value
        return parts

    def _fit_exceedance(
        self,
        fit_method: _FitMethod,
        X: FrameLike,
        is_tail: NDArray,
        weights: NDArray | None,
        offset: NDArray | None,
        given: Mapping[str, float],
        options: Mapping[str, Any],
    ) -> tuple[SuperGLM, dict[str, float]]:
        """Fit a copy of the exceedance template and read its smoothing strengths.

        Under ``fit`` ``given`` holds every strength or none, as for the body and the
        tail. Under ``fit_reml`` it starts the search, and any subset may be named.
        """
        assert self._config.exceedance is not None
        model = copy.deepcopy(self._config.exceedance)
        start = {}
        if given and fit_method == "fit":
            model.lambda2 = dict(given)
        elif given:
            start = {"lambda2_init": dict(given)}
        with warnings.catch_warnings():
            # The splice refuses an unknown name itself, below.
            warnings.filterwarnings("ignore", "lambda2_init names no smoothing parameter")
            response = is_tail.astype(np.float64)
            getattr(model, fit_method)(X, response, weights, offset, **options, **start)
        components = _glm_components(model, X, response, weights)
        known = {name for item in components for name in (item.name, item.group_name)}
        unknown = sorted(set(given) - known)
        missing = [
            item.name
            for item in components
            if item.name not in given and item.group_name not in given
        ]
        if unknown or (given and missing and fit_method == "fit"):
            names = ", ".join(f"exceedance.{name}" for name in unknown or missing)
            problem = (
                f"lambdas has exceedance names the exceedance model does not have: {names}"
                if unknown
                else "fit holds every smoothing strength of the exceedance fixed, and lambdas "
                f"lacks {names}"
            )
            valid = ", ".join(sorted(f"exceedance.{name}" for name in known)) or "none"
            raise ValueError(f"{problem}. Its names are {valid}.")
        return model, _glm_lambdas(model, components)

    def _fit(
        self,
        fit_method: _FitMethod,
        X: FrameLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None,
        censored: ArrayLike | None,
        lambdas: Mapping[str, float] | None,
        options: Mapping[str, Any],
    ) -> Splice:
        config = self._config
        u = config.threshold
        parts = self._lambda_parts(lambdas)
        frame = as_eager_frame(X)
        for name, values in (("y", y), ("censored", censored), ("sample_weight", sample_weight)):
            _aligned(frame, values, name)
        right = _censoring(censored, len(frame))
        weights = None
        positions = np.arange(len(frame))
        if sample_weight is not None:
            weights = _weight_values(np.asarray(sample_weight), len(frame), _FREQUENCY)
            if np.any(weights == 0):
                positions = np.flatnonzero(weights > 0)
                y = unvalidated_response(y, family=config.body.family, n_rows=len(frame))
                y, right, weights = y[positions], right[positions], weights[positions]
        if len(right) == 0:
            raise ValueError("the splice needs rows with a positive count")
        loss = validated_response_array(y, family=config.body.family, n_rows=len(right))
        if np.any(loss <= 0.0):
            raise ValueError("loss amounts must be positive")
        right = _boolean(right)
        if config.method == "split":
            below = np.flatnonzero(right & (loss < u))
            if len(below):
                raise ValueError(
                    f"Rows {positions[below][:5].tolist()} are censored at a limit below the "
                    f"threshold {u:g}, so their tail membership is unknown and the split method "
                    "cannot place them. Fit with method='layer', which censors the body "
                    "at those limits."
                )
            is_tail = (loss > u) | right
            if not (np.any(is_tail) and np.any(~is_tail)):
                raise ValueError(
                    "the split method needs positive-count rows on both sides of the threshold"
                )
        else:
            is_tail = (loss > u) | (right & (loss >= u))
            if not np.any(is_tail):
                raise ValueError(
                    "the layer method needs positive-count rows above the threshold to fit the tail"
                )
        for template in (config.body, config.tail):
            shape_fit_offsets(template._predictors, frame)
        offset = None
        if config.exceedance_offset.offset is not None:
            shaped = shape_fit_offsets((config.exceedance_offset,), frame)
            offset = sum_offset_sources(shaped, positions)["exceedance"]

        exceedance, lambdas_ = None, {}
        rows_X = X if len(positions) == len(frame) else frame.take_rows(positions)
        if config.method == "split":
            exceedance, fitted = self._fit_exceedance(
                fit_method,
                rows_X,
                is_tail,
                weights,
                offset,
                parts["exceedance"],
                options,
            )
            lambdas_ = {f"exceedance.{name}": value for name, value in fitted.items()}

        def piece(role, template, rows, response, **bounds) -> SuperLSS:
            model = copy.deepcopy(template)
            inputs = positions[rows]
            with _split_offsets(model, inputs):
                try:
                    getattr(model, fit_method)(
                        frame.take_rows(inputs),
                        response,
                        None if weights is None else weights[rows],
                        lambdas=parts[role] or None,
                        **bounds,
                        **options,
                    )
                except ValueError as error:
                    restated = _lambda_error(role, error)
                    if restated is None:
                        raise
                    raise restated from error
            return model

        counts = np.ones(len(loss)) if weights is None else np.asarray(weights, dtype=np.float64)
        tail_rows = np.flatnonzero(is_tail)
        if config.method == "split":
            body_rows = np.flatnonzero(~is_tail)
            body = piece("body", config.body, body_rows, loss[body_rows], truncation=(None, u))
            body_censored = np.zeros(len(body_rows), dtype=bool)
            assert exceedance is not None
            q, _ = exceedance._predict_with_complement(rows_X, offset=offset)
        else:
            body_rows = np.arange(len(loss))
            body_censored = is_tail | right
            body = piece(
                "body", config.body, body_rows, np.minimum(loss, u), censored=body_censored
            )
            # q is the body's own survival at u, read at its fitted parameters on these rows.
            theta = body._require_fitted().fit_state.retained_rows.fitted_parameters
            q = np.exp(body.family.log_window_probability(np.full(len(theta), u), np.inf, theta))
        tail = piece("tail", config.tail, tail_rows, loss[tail_rows] - u, censored=right[tail_rows])
        pieces = {"body": (body_rows, body_censored), "tail": (tail_rows, right[tail_rows])}
        if exceedance is not None:
            pieces["exceedance"] = (np.arange(len(loss)), np.zeros(len(loss), dtype=bool))
        observed = _kaplan_meier_share(loss, right, counts, u)
        record = _Record.of(len(frame), positions, counts, pieces, observed, q)
        lambdas_ = {
            **{f"body.{k}": float(v) for k, v in body.smoothing_parameters_.items()},
            **{f"tail.{k}": float(v) for k, v in tail.smoothing_parameters_.items()},
            **lambdas_,
        }
        revisions = (_revision(body), _revision(tail), _revision(exceedance))
        fitted_ = _Fitted(fit_method, body, tail, exceedance, revisions, lambdas_, record)
        _advance(self, "fit", fitted_)
        return self

    def _current(self) -> _Fitted:
        """The published fit, refused when a piece was refitted outside the splice."""
        state = self._published()
        pieces = (state.body, state.tail, state.exceedance)
        for role, model, revision in zip(_PIECES, pieces, state.revisions, strict=True):
            if _revision(model) != revision:
                raise ValueError(
                    f"The splice's {role} was refitted outside the splice, so its pieces no "
                    "longer come from one fit; refit the splice with fit or fit_reml."
                )
        return state

    def _offset_keys(self, state: _Fitted) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The accepted ``offsets`` keys, and those whose declarations need new-row values."""
        accepted, required = [], []
        declared = [("body", p) for p in state.body.predictors_]
        declared += [("tail", p) for p in state.tail.predictors_]
        if self.method == "split":
            declared.append(("", self._config.exceedance_offset))
        for role, predictor in declared:
            key = f"{role}.{predictor.name}" if role else predictor.name
            accepted.append(key)
            if any(not isinstance(source, str) for source in sources_of(predictor)):
                required.append(key)
        return tuple(accepted), tuple(required)

    def _law(self, X: FrameLike, offsets: Mapping[str, ArrayLike] | None) -> tuple:
        """Each row's predicted pieces: families, parameters, ``q``, the body mass, validity."""
        supplied: Mapping[str, ArrayLike] = {} if offsets is None else offsets
        if not isinstance(supplied, Mapping):
            raise TypeError("offsets must be a mapping such as {'body.mean': values}")
        state = self._current()
        accepted, required = self._offset_keys(state)
        unknown = [str(key) for key in supplied if key not in accepted]
        missing = [key for key in required if key not in supplied]
        if unknown or missing:
            problem = (
                f"offsets has keys this splice does not have: {', '.join(unknown)}"
                if unknown
                else f"offsets needs {', '.join(missing)}: its declared offset has array "
                "sources, so new rows need their own values"
            )
            raise ValueError(f"{problem}. Accepted keys are {', '.join(accepted)}.")
        by_piece: dict[str, dict[str, ArrayLike]] = {"body": {}, "tail": {}}
        for key, value in supplied.items():
            role, _, name = key.partition(".")
            if role in by_piece:
                by_piece[role][name] = value
        body = state.body.predict_parameters(X, offsets=by_piece["body"] or None).to_numpy()
        tail = state.tail.predict_parameters(X, offsets=by_piece["tail"] or None).to_numpy()
        family = state.body._require_fitted().family
        tail_family = state.tail._require_fitted().family
        assert isinstance(family, GammaLS | LogNormalLS) and isinstance(
            tail_family, GeneralizedParetoLSS
        )
        finite = np.all(np.isfinite(body) & np.isfinite(tail), axis=1)
        if state.exceedance is not None:
            declaration = self._config.exceedance_offset
            offset = None
            if declaration.offset is not None or "exceedance" in supplied:
                replacement = (
                    {"exceedance": supplied["exceedance"]} if "exceedance" in supplied else None
                )
                offset = prediction_offsets((declaration,), as_eager_frame(X), replacement)[
                    "exceedance"
                ]
            # the body's mass 1 - q at the row's own predictor: q can round to 1 above it
            q, mass = state.exceedance._predict_with_complement(X, offset=offset)
        else:
            # The layer method's q is the body's own survival at u, and its mass F_body(u).
            q, mass = np.full(len(body), np.nan), np.full(len(body), np.nan)
            u = np.full(int(finite.sum()), self.threshold)
            q[finite] = np.exp(family.log_window_probability(u, np.inf, body[finite]))
            mass[finite] = np.exp(family.log_window_probability(np.zeros(len(u)), u, body[finite]))
        valid = (q >= 0.0) & (q <= 1.0) & finite
        return family, tail_family, body, tail, q, mass, valid

    def _probability(
        self, X: FrameLike, y: ArrayLike, survival: bool, offsets: Mapping | None
    ) -> NDArray:
        y = _row_values(X, y, "y")
        return _window_probability(self.threshold, y, survival, self._law(X, offsets))

    def predict_cdf(
        self, X: FrameLike, y: ArrayLike, *, offsets: Mapping[str, ArrayLike] | None = None
    ) -> NDArray:
        """Return ``P(Y <= y)`` per row for a scalar or row-aligned ``y``."""
        return self._probability(X, y, False, offsets)

    def predict_survival(
        self, X: FrameLike, y: ArrayLike, *, offsets: Mapping[str, ArrayLike] | None = None
    ) -> NDArray:
        """Return ``P(Y > y)`` per row, including probabilities below CDF precision.

        Above ``threshold`` it is ``q (1 - G(y - u))``, read from the tail's own survival,
        never from ``1 - predict_cdf``.
        """
        return self._probability(X, y, True, offsets)

    def predict_quantile(
        self, X: FrameLike, p: ArrayLike, *, offsets: Mapping[str, ArrayLike] | None = None
    ) -> NDArray:
        """Return each row's ``p``-quantile for probabilities strictly inside (0, 1)."""
        p = _row_values(X, p, "p")
        if np.any(~((p > 0.0) & (p < 1.0))):
            raise ValueError("quantile probabilities must lie strictly inside (0, 1)")
        family, _, body, tail, q, cut, valid = self._law(X, offsets)
        u = self.threshold
        out = np.full(len(q), np.nan)
        out[valid & (p == cut)] = u
        below = valid & (p < cut)
        if np.any(below):
            probability, mass = p[below], cut[below]
            relative = probability / mass
            log_relative = np.log(relative)
            near = relative > 0.5
            log_relative[near] = np.log1p((probability[near] - mass[near]) / mass[near])
            params = body[below]
            log_p = log_relative + _log_window(family, 0.0, u, params)
            out[below] = _body_quantile(family, log_p, params, u)
        above = valid & (p > cut)
        scale, shape = tail[above].T
        remaining = 1.0 - p[above]
        q_above = q[above]
        distance = -np.log(remaining / q_above)
        near = remaining > 0.5 * q_above
        # For q >= 1/2 the cutoff is exact, so subtract from p before it
        # disappears in 1-p. For smaller q, use the exact complement of p.
        delta = np.where(q_above >= 0.5, p[above] - cut[above], q_above - remaining)
        distance[near] = -np.log1p(-delta[near] / q_above[near])
        with np.errstate(over="ignore"):
            out[above] = u + scale * (distance * special.exprel(shape * distance))
        return out

    def predict(self, X: FrameLike, *, offsets: Mapping[str, ArrayLike] | None = None) -> NDArray:
        """Return each row's mean severity on the original scale."""
        family, _, body, tail, q, mass, valid = self._law(X, offsets)
        u = self.threshold
        out = np.full(len(q), np.nan)
        out[valid] = q[valid] * u
        in_body = valid & (mass > 0.0)
        if np.any(in_body):
            params = body[in_body]
            log_mean = _log_body_moment(family, 0.0, u, params) - _log_window(
                family, 0.0, u, params
            )
            out[in_body] += mass[in_body] * np.exp(np.minimum(log_mean, np.log(u)))
        in_tail = valid & (q > 0.0)
        scale, shape = tail[in_tail].T
        with np.errstate(over="ignore"):
            out[in_tail] += (q[in_tail] * scale) / (1.0 - shape)
        return out

    def predict_layer(
        self,
        X: FrameLike,
        attachment: ArrayLike,
        limit: ArrayLike,
        *,
        offsets: Mapping[str, ArrayLike] | None = None,
    ) -> NDArray:
        """Return each row's layer loss cost ``E[min(max(Y - attachment, 0), limit)]``.

        A layer straddling ``threshold`` is the body's part below it plus the tail's part
        above it.
        """
        a = _row_values(X, attachment, "attachment")
        w = _row_values(X, limit, "limit")
        if np.any(~np.isfinite(a) | ~np.isfinite(w) | (w < 0.0)):
            raise ValueError("attachment and limit must be finite and limit nonnegative")
        family, tail_family, body, tail, q, mass, valid = self._law(X, offsets)
        u = self.threshold
        # Keep widths explicitly: a small layer can have a+limit rounded to a.
        certain = np.minimum(np.maximum(-a, 0.0), w)
        a = np.maximum(a, 0.0)
        remaining = w - certain
        below_u = np.minimum(np.maximum(u - a, 0.0), remaining)
        tail_width = remaining - below_u
        out = np.where(valid, certain + q * below_u, np.nan)
        below = valid & (below_u > 0.0) & (mass > 0.0)
        if np.any(below):
            out[below] += mass[below] * _body_layer(
                family, a[below], below_u[below], u, body[below]
            )
        above = valid & (tail_width > 0.0) & (q > 0.0)
        if np.any(above):
            out[above] += _tail_layer(
                tail_family, np.maximum(a[above] - u, 0.0), tail_width[above], tail[above], q[above]
            )
        return np.minimum(out, w)

    def predict_pdf(
        self, X: FrameLike, y: ArrayLike, *, offsets: Mapping[str, ArrayLike] | None = None
    ) -> NDArray:
        """Return each row's spliced probability density at ``y``.

        Evaluates ``(1 - q) f_body(y) / F_body(u)`` for ``0 < y <= u`` and
        ``q g(y - u)`` for ``y > u``, where ``u`` is ``threshold`` and ``q`` is
        the row's exceedance probability; in the layer method the first is the
        body's own ``f_body(y)``. A loss equal to ``u`` belongs to the body, so
        the density at ``u`` is the body's left limit and the spliced density
        is left-continuous at the step. Amounts at or below 0 or infinite
        return ``0.0``; rows with an invalid piece prediction return ``NaN``.
        Experimental: its name, arguments and return layout may change in a
        minor release without a deprecation period; its numbers are tested
        like the rest of superglm.

        Parameters
        ----------
        X : DataFrame
            Rows to evaluate.
        y : float or array-like of shape (n_rows,)
            Unit-free loss amount(s).
        offsets : mapping, optional
            New-row values for array offsets, keyed ``"body.<parameter>"``,
            ``"tail.<parameter>"`` or ``"exceedance"``.

        Returns
        -------
        ndarray of shape (n_rows,)
            Spliced density values.

        Raises
        ------
        ValueError
            If ``y`` contains missing (``NaN``) values, has the wrong length,
            cannot be evaluated in float64 at an in-support amount (naming the
            rows), if an ``offsets`` key is unknown or missing, or if a piece
            was refitted outside the splice.
        """
        warn_experimental("predict_pdf")
        y = _row_values(X, y, "y")
        return self._density(y, y > self.threshold, self._law(X, offsets))

    def predict_mean_excess(
        self, X: FrameLike, v: ArrayLike, *, offsets: Mapping[str, ArrayLike] | None = None
    ) -> NDArray:
        """Return each row's expected excess ``E[Y - v | Y > v]`` at ``v``.

        At or above ``threshold`` ``u``, evaluates the generalized Pareto tail's
        exact linear form ``(scale + shape * (v - u)) / (1 - shape)``. Below
        ``u``, combines the truncated body layer and the tail contribution over
        the spliced survival ``P(Y > v)``; for ``v < 0``, returns
        ``predict(X) - v``. Rows with an invalid piece prediction return
        ``NaN``. Experimental: its name, arguments and return layout may change
        in a minor release without a deprecation period; its numbers are tested
        like the rest of superglm.

        Parameters
        ----------
        X : DataFrame
            Rows to evaluate.
        v : float or array-like of shape (n_rows,)
            Finite unit-free threshold amount(s).
        offsets : mapping, optional
            New-row values for array offsets, keyed ``"body.<parameter>"``,
            ``"tail.<parameter>"`` or ``"exceedance"``.

        Returns
        -------
        ndarray of shape (n_rows,)
            Mean excess values.

        Raises
        ------
        ValueError
            If ``v`` contains missing (``NaN``) or infinite values, has the
            wrong length, if an ``offsets`` key is unknown or missing, or if a
            piece was refitted outside the splice.
        """
        warn_experimental("predict_mean_excess")
        v = finite_amounts(_row_values(X, v, "v"), "predict_mean_excess")
        return self._mean_excess(v, self._law(X, offsets))

    def summary(self, *, X_train: FrameLike | None = None) -> SpliceSummary:
        """Report the fit: a header for the whole splice, then each piece's own summary.

        The header gives the threshold, the method and, for each piece, its fit method,
        convergence, rows, censored rows, claims (the counts summed) and terms, with
        "intercept only" for a piece fitted without any. Beside the observed share of
        claims above the threshold in the training rows, a count-weighted Kaplan-Meier
        (1958) estimate that keeps a claim censored at a limit below the threshold at
        risk up to its limit, it sets the count-weighted mean of the fitted ``q`` over
        the same rows. In the layer method ``q`` comes from the body, so a gap between
        the two beyond sampling noise says the body's mass above the threshold is off.

        Each piece's table is its own ``summary()``. The body's and the tail's read their
        training rows; a splice restored by pickle or joblib carries none, so it needs
        ``X_train=``, the frame the splice was fitted on.

        Returns
        -------
        SpliceSummary
            The header fields, the per-piece table ``pieces`` and the piece summaries
            ``tables``; printing it shows all of them.
        """
        state = self._current()
        record = state.record
        frame = None if X_train is None else as_eager_frame(X_train)
        if frame is not None and len(frame) != record.n_rows:
            raise ValueError(
                f"X_train has {len(frame)} rows, and the splice was fitted on {record.n_rows}. "
                "Pass the frame the splice was fitted on."
            )
        if frame is None and state.body._training_frame is None:
            raise RuntimeError(
                "This splice carries no training rows, as a splice restored by pickle or "
                "joblib never does. Pass X_train=, the frame the splice was fitted on."
            )
        models = {"body": state.body, "tail": state.tail, "exceedance": state.exceedance}
        tables: dict[str, Any] = {
            role: models[role].summary(
                X_train=None if frame is None else frame.take_rows(record.piece_rows(role))
            )
            for role in ("body", "tail")
        }
        if state.exceedance is not None:
            tables["exceedance"] = state.exceedance.summary()
        pieces = pd.DataFrame(
            [
                {
                    "fit": state.fit_method,
                    "converged": _converged(models[role]),
                    "rows": rows,
                    "censored rows": censored,
                    "claims": claims,
                    "terms": _terms_text(models[role]),
                }
                for role, (rows, censored, claims) in record.counts.items()
            ],
            index=pd.Index(list(record.counts), name="piece"),
        )
        family = type(state.body.family).__name__
        return SpliceSummary(
            f"Splice({family}, {type(state.tail.family).__name__}, {self.method})",
            self.threshold,
            self.method,
            record.observed_share,
            record.fitted_share,
            pieces,
            tables,
        )

    def distribution_curve(
        self,
        row: FrameLike,
        *,
        kind: str = "density",
        y: ArrayLike | None = None,
        n_points: int = 200,
        offsets: Mapping[str, ArrayLike] | None = None,
    ) -> DistributionCurve:
        """Return one row's spliced law on a grid split at the threshold.

        Builds the ``DistributionCurve`` payload behind :meth:`plot_distribution`
        for a single row: its ``"density"``, ``"survival"``, or
        ``"mean_excess"``. Without ``y``, the body receives
        ``max(n_points // 2, 2)`` points from its conditional 0.001 quantile
        (0.01 for survival) up to ``threshold``, and the tail receives
        ``max(n_points - n_body, 2)`` points from ``threshold`` to
        ``threshold`` plus its 0.999 quantile (``1 - 1e-6`` for survival), so
        even a rare tail gets its own stretch of the grid. Whenever the grid
        spans ``threshold``, ``threshold`` appears twice: as the last
        ``"body"`` point (left limit) and as the first ``"tail"`` point (right
        limit, ``q * g(0)`` for density). Experimental: its name, arguments and
        return layout may change in a minor release without a deprecation
        period; its numbers are tested like the rest of superglm.

        Parameters
        ----------
        row : DataFrame
            A single row to evaluate (for example ``X.iloc[[0]]``).
        kind : {"density", "survival", "mean_excess"}, default="density"
            Which curve to evaluate.
        y : array-like of shape (n_points,), optional
            Explicit grid of at least two finite, strictly increasing amounts.
        n_points : int, default=200
            Target grid size when ``y`` is ``None`` (at least 2; each piece
            receives at least 2 points, so ``n_points`` of 2 or 3 returns 4
            points).
        offsets : mapping, optional
            New-row values for array offsets, keyed ``"body.<parameter>"``,
            ``"tail.<parameter>"`` or ``"exceedance"``.

        Returns
        -------
        DistributionCurve
            Frozen curve payload with ``parameters`` keyed ``body_<name>``,
            ``"exceedance"`` (the row's ``q``), and ``tail_<name>``, and a
            family label ``"Splice(<body>, <tail>, <method>)"``.

        Raises
        ------
        ValueError
            If ``row`` does not have length 1, ``kind`` is unknown,
            ``n_points < 2`` (when ``y`` is ``None``), ``y`` is not a 1-D
            strictly increasing finite array of at least two amounts, an
            ``offsets`` key is unknown or missing, or a piece was refitted
            outside the splice.
        """
        warn_experimental("distribution_curve")
        return self._curve(row, kind, y, n_points, offsets, "distribution_curve")

    def plot_distribution(
        self,
        row: FrameLike,
        *,
        kind: str = "density",
        engine: str = "matplotlib",
        y: ArrayLike | None = None,
        n_points: int = 200,
        offsets: Mapping[str, ArrayLike] | None = None,
    ) -> Any:
        """Draw one row's spliced density, survival or mean excess curve.

        Calls :meth:`distribution_curve` and draws the body and tail in two
        colours, marks the threshold, and connects the two one-sided values at
        the threshold with a vertical step (visible on density plots; survival
        and mean excess are continuous there). Survival is drawn on log-log
        axes. Experimental: its name, arguments and return layout may change in
        a minor release without a deprecation period; its numbers are tested
        like the rest of superglm.

        Parameters
        ----------
        row : DataFrame
            A single row to plot (for example ``X.iloc[[0]]``).
        kind : {"density", "survival", "mean_excess"}, default="density"
            Which curve to draw.
        engine : {"matplotlib", "plotly"}, default="matplotlib"
            Plotting backend.
        y : array-like of shape (n_points,), optional
            Explicit grid of at least two finite, strictly increasing amounts.
        n_points : int, default=200
            Target grid size when ``y`` is ``None`` (at least 2).
        offsets : mapping, optional
            New-row values for array offsets, keyed ``"body.<parameter>"``,
            ``"tail.<parameter>"`` or ``"exceedance"``.

        Returns
        -------
        Figure
            Matplotlib or Plotly figure for the row's spliced law.

        Raises
        ------
        ValueError
            If ``row`` does not have length 1, ``kind`` or ``engine`` is
            unknown, ``y`` / ``n_points`` is invalid, an ``offsets`` key is
            unknown or missing, or a piece was refitted outside the splice.
        """
        warn_experimental("plot_distribution")
        curve = self._curve(row, kind, y, n_points, offsets, "plot_distribution")
        return _renderer(engine, "distribution")(curve)

    def _density(self, y: NDArray, in_tail: NDArray, law: tuple) -> NDArray:
        """The density at ``y``, read from the tail where ``in_tail`` and the body elsewhere."""
        family, tail_family, body, tail, q, mass, valid = law
        u = self.threshold
        refuse_missing(y, "predict_pdf")
        out = np.where(valid, 0.0, np.nan)
        below = valid & ~in_tail & (y > 0.0)
        if np.any(below):
            rows = np.flatnonzero(below)
            log_f = row_log_density(family, y[rows], body[rows], positions=rows)
            if self.method == "layer":
                # 1 - q is F_body(u) itself, so the body side is the body's own density.
                out[rows] = np.exp(log_f)
            else:
                log_body = log_f - _log_window(family, 0.0, u, body[rows])
                with np.errstate(over="ignore"):
                    out[rows] = mass[rows] * np.exp(log_body)
        above = valid & in_tail & np.isfinite(y)
        if np.any(above):
            rows = np.flatnonzero(above)
            log_g = row_log_density(tail_family, y[rows] - u, tail[rows], positions=rows)
            with np.errstate(over="ignore"):
                out[rows] = q[rows] * np.exp(log_g)
        return out

    def _mean_excess(self, v: NDArray, law: tuple) -> NDArray:
        """``E[Y - v | Y > v]``: the tail's line from the threshold, a ratio of positive terms below."""
        family, _, body, tail, q, mass, valid = law
        u = self.threshold
        scale, shape = tail.T
        out = np.full(len(q), np.nan)
        above = valid & (v >= u)
        with np.errstate(over="ignore"):
            out[above] = (scale[above] + shape[above] * (v[above] - u)) / (1.0 - shape[above])
        below = valid & (v < u)
        if np.any(below):
            # S(v) = 1 for v below 0, so e(v) = e(0) - v there.
            a = np.maximum(v[below], 0.0)
            params, p, body_mass = body[below], q[below], mass[below]
            log_ratio = _log_window(family, a, u, params) - _log_window(family, 0.0, u, params)
            survival = body_mass * np.exp(np.minimum(log_ratio, 0.0)) + p
            layer = (
                body_mass * _body_layer(family, a, u - a, u, params)
                + p * (u - a)
                + p * scale[below] / (1.0 - shape[below])
            )
            out[below] = layer / survival + np.maximum(-v[below], 0.0)
        return out

    def _curve(
        self,
        row: FrameLike,
        kind: str,
        y: ArrayLike | None,
        n_points: int,
        offsets: Mapping[str, ArrayLike] | None,
        caller: str,
    ) -> DistributionCurve:
        grid = check_curve_request(len(as_eager_frame(row)), kind, y, n_points, caller)
        law = self._law(row, offsets)
        family, tail_family, body, tail, q, mass, valid = law
        u = self.threshold
        empty = np.empty(0)
        if grid is None:
            p_low, p_high = LEVELS[kind]
            low = _body_quantile(
                family, np.log([p_low]) + _log_window(family, 0.0, u, body), body, u
            )
            high = u + tail_family.quantile(np.array([p_high]), tail)
            n_body = max(n_points // 2, 2)
            body_grid = curve_grid(kind, n_body, low[0], u, positive=True)
            tail_grid = curve_grid(kind, max(n_points - n_body, 2), u, high[0], positive=True)
        elif grid[0] <= u < grid[-1]:
            body_grid = np.append(grid[grid < u], u)
            tail_grid = np.insert(grid[grid > u], 0, u)
        else:
            body_grid, tail_grid = (grid, empty) if grid[-1] <= u else (empty, grid)
        points = np.concatenate([body_grid, tail_grid])
        in_tail = np.arange(len(points)) >= len(body_grid)
        take = np.zeros(len(points), dtype=np.intp)
        rows = (family, tail_family, body[take], tail[take], q[take], mass[take], valid[take])
        if kind == "density":
            values = self._density(points, in_tail, rows)
        elif kind == "survival":
            values = _window_probability(u, points, True, rows)
        else:
            values = self._mean_excess(points, rows)
        state = self._current()
        parameters = {
            **{
                f"body_{name}": float(value)
                for name, value in zip(state.body.parameter_names_, body[0])
            },
            "exceedance": float(q[0]),
            **{
                f"tail_{name}": float(value)
                for name, value in zip(state.tail.parameter_names_, tail[0])
            },
        }
        return DistributionCurve(
            kind=kind,
            y=points,
            values=values,
            piece=("body",) * len(body_grid) + ("tail",) * len(tail_grid),
            threshold=u,
            mean=float(self.predict(row, offsets=offsets)[0]),
            family=(
                f"Splice({type(family).__name__}, {type(tail_family).__name__}, {self.method})"
            ),
            parameters=parameters,
            amount_scale="log" if kind == "survival" else "linear",
        )
