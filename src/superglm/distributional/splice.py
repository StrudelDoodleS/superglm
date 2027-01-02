"""A severity law spliced from a body and a generalized Pareto tail at one fixed threshold."""

from __future__ import annotations

import ast
import copy
import hashlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import MappingProxyType, MethodType
from typing import Any, ClassVar, Literal, NamedTuple

import numpy as np
import pandas as pd
import scipy.linalg
from numpy.typing import ArrayLike, NDArray
from scipy import special

from superglm._experimental import warn_experimental
from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._warn import quiet_warnings, warn_caller
from superglm.distributional._common import readonly
from superglm.distributional.api import SuperLSS, _renderer
from superglm.distributional.binding import BoundPredictor, bind_predictor
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.generalized_gamma import GeneralizedGammaLSS
from superglm.distributional.families.generalized_pareto import GeneralizedParetoLSS
from superglm.distributional.families.log_normal import LogNormalLS
from superglm.distributional.kernels.generalized_gamma import mean_exists
from superglm.distributional.offsets import (
    _shaped,
    normalize_offset,
    prediction_offsets,
    shape_fit_offsets,
    sources_of,
    sum_offset_sources,
    take_offset,
)
from superglm.distributional.predictor import Predictor
from superglm.distributional.rebuild import unfitted_clone
from superglm.distributional.response import unvalidated_response, validated_response_array
from superglm.distributional.row_law import (
    LAWLESS_ROW,
    LEVELS,
    NO_LAW_REASON,
    DistributionCurve,
    check_curve_request,
    curve_grid,
    finite_amounts,
    refuse_missing,
    row_log_density,
)
from superglm.distributional.splice_levels import PieceLevels, factorised, lower_degree
from superglm.distributional.splice_scores import (
    _body_layer,
    _gpd_log_survival,
    _log_chance_above,
    _splice_log_window_parts,
)
from superglm.distributional.weights import (
    UnsupportedLikelihoodContractError,
    WeightContract,
    WeightSemantics,
    _weight_values,
)
from superglm.distributions import Binomial, resolve_distribution
from superglm.features.categorical import Categorical
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.model.api import SuperGLM
from superglm.model.base import NoPredictedMeanError, model_build_design_matrix
from superglm.model.fit_state import edited_statistics_unavailable, fitted_lambda2
from superglm.model.reml_setup import collect_reml_groups
from superglm.reml.penalty_algebra import build_penalty_components
from superglm.solvers.dispersion import model_weight_semantics
from superglm.terms import TermInput
from superglm.types import reported_lambdas

_VERSION = 1
_METHODS = ("split", "layer")
_PIECES = ("body", "tail", "exceedance")
_NON_UNIT_PRIOR_MESSAGE = (
    "Splice does not admit non-unit prior weights: reproductive prior weights assume "
    "the observation law is closed under arithmetic averaging (dispersion phi/w), which "
    "fails for GeneralizedParetoLSS, non-reproductive body families, and a fixed scalar "
    "threshold u. Fit with unit weights, use weight_semantics='case' for fractional "
    "observation weights, or use weight_semantics='frequency' for integer replication counts."
)

type _Body = GammaLS | LogNormalLS | GeneralizedGammaLSS
type _Method = Literal["split", "layer"]
type _FitMethod = Literal["fit", "fit_reml"]


def _aligned(frame: EagerFrame, values: object, name: str) -> None:
    if isinstance(values, pd.Series) and isinstance(frame.native, pd.DataFrame):
        if not values.index.equals(frame.native.index):
            raise ValueError(f"{name} index must match X in row order")


def _kept_offset(frame: EagerFrame, key: str, value: object, positions: NDArray) -> Any:
    """A replacement offset checked against every row of ``frame`` as prediction checks it
    (its index and length), then its retained rows. A column name is passed on for prediction
    to refuse."""
    if isinstance(value, str):
        return value
    return _shaped(value, frame, key)[positions]


@contextmanager
def _split_offsets(
    model: SuperLSS, rows: NDArray, predictors: Sequence[Predictor] | None = None
) -> Iterator[None]:
    """Slice array offsets to ``rows`` for the piece fit and restore the declared predictors on exit.

    When ``predictors`` is supplied, it replaces the model's declared predictors for the piece fit.
    """
    templates = model._predictors
    model._predictors = tuple(
        replace(predictor, offset=take_offset(sources_of(predictor), rows))
        if any(not isinstance(source, str) for source in sources_of(predictor))
        else predictor
        for predictor in (templates if predictors is None else predictors)
    )
    try:
        yield
    finally:
        model._predictors = templates


def _fit_piece(
    model: SuperLSS, method: str, levels: PieceLevels, inputs: NDArray, *data: Any, **options: Any
) -> list[str]:
    """Fit ``model`` using the prepared predictors and smoothing strengths in ``levels``.

    ``inputs`` indexes the rows of the caller's frame corresponding to ``data``, used to
    slice array offsets. Returns the consolidated level notes from :meth:`PieceLevels.teach`.
    """
    with (
        quiet_warnings(message="Feature .*: Categorical levels with no effective training"),
        _split_offsets(model, inputs, levels.predictors),
    ):
        getattr(model, method)(*data, lambdas=levels.lambdas(), **options)
    return levels.teach(model._require_fitted().compiled_predictors)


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


def _survival(body: SuperLSS, X: FrameLike, offsets: Mapping[str, Any], u: float) -> NDArray:
    """The predicted chance, row by row, that the body exceeds ``u``; NaN without a law."""
    theta = body.predict_parameters(X, offsets=offsets or None).to_numpy()
    family: Any = body._require_fitted().family
    defined = _body_defined(family, theta)
    q = np.full(len(theta), np.nan)
    if defined.any():
        above = np.full(int(defined.sum()), u)
        q[defined] = np.exp(family.log_window_probability(above, np.inf, theta[defined]))
    return q


def _tail_layer(
    family: GeneralizedParetoLSS,
    a: NDArray,
    w: NDArray,
    theta: NDArray,
    q: NDArray,
    *,
    log_q: NDArray | None = None,
):
    """Integrate q*S over [a, a+w] after shifting the GPD scale to a."""
    values = family._theta(theta, None)
    scale, shape = values[:, 0], values[:, 1]
    log_width = np.log(w)
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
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
        log_survival = _gpd_log_survival(a, scale, shape)
        log_chance = np.log(q) if log_q is None else log_q
        return np.minimum(np.exp(log_chance + log_survival + log_area), w)


def _law_rows(law: tuple, rows: NDArray) -> tuple:
    """The predicted pieces ``law`` on ``rows`` (a mask or positions) alone."""
    family, tail_family, *per_row = law
    return (family, tail_family, *(values[rows] for values in per_row))


def _law_quantile(u: float, p: NDArray, law: tuple, log_norm: NDArray | None = None) -> NDArray:
    """Each row's ``p``-quantile of predicted components ``law``, ``p`` inside (0, 1).

    ``log_norm``, each row's log body window from 0 to ``u``, is read where a caller already
    holds it: a redraw asks the same law at new ``p`` many times.
    """
    family, _, body, tail, q, cut, valid = law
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
        norm = _log_window(family, 0.0, u, params) if log_norm is None else log_norm[below]
        out[below] = family.quantile_from_log_probability(log_relative + norm, params, u)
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


def _below_excess(
    u: float,
    a: NDArray,
    law: tuple,
    rows: NDArray,
    log_norm: NDArray | None = None,
    log_mass: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """``P(Y > a)`` and ``E (Y - a)+`` on ``rows`` of predicted components ``law``, ``a`` in
    ``[0, u)``: the body's layer from ``a`` to ``u`` and the tail's whole mean excess, each
    weighted by its piece's mass. ``log_norm`` and ``log_mass`` are reused when supplied."""
    family, _, body, tail, q, mass, _ = law
    params, p, body_mass = body[rows], q[rows], mass[rows]
    scale, shape = tail[rows].T
    log_norm = _log_window(family, 0.0, u, params) if log_norm is None else log_norm
    log_mass = _log_window(family, a, u, params) if log_mass is None else log_mass
    survival = body_mass * np.exp(np.minimum(log_mass - log_norm, 0.0)) + p
    layer = (
        body_mass * _body_layer(family, a, u - a, u, params, log_norm, log_mass)
        + p * (u - a)
        + p * scale / (1.0 - shape)
    )
    return survival, layer


def _below_mean_excess_deep(
    u: float,
    a: NDArray,
    family: Any,
    body: NDArray,
    tail: NDArray,
    log_survival: NDArray,
    log_body: NDArray,
    log_tail: NDArray,
) -> NDArray[np.float64]:
    """Conditional mean excess below ``u`` in log-normalised weights when linear survival underflows."""
    with np.errstate(under="ignore"):
        p_body = np.exp(log_body - log_survival)
        p_tail = np.exp(log_tail - log_survival)
    body_part = np.zeros(len(a), dtype=np.float64)
    has_body = p_body > 0.0
    if np.any(has_body):
        with np.errstate(over="ignore", under="ignore"):
            body_part[has_body] = p_body[has_body] * np.exp(
                family.log_window_mean_excess(a[has_body], u - a[has_body], body[has_body])
            )
    scale, shape = tail.T
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        tail_excess = (u - a) + scale / (1.0 - shape)
        tail_part = np.where(p_tail > 0.0, p_tail * tail_excess, 0.0)
    return body_part + tail_part


def _log_survival_and_mean_excess(
    u: float,
    v: NDArray,
    law: tuple,
    log_norm: NDArray | None = None,
    *,
    method: str,
    log_q: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """``log P(Y > v)`` and mean excess ``E (Y - v | Y > v)`` per row, ``v >= 0``.

    Log survival is read from :func:`_splice_log_window_parts`, preserving sub-float64
    survivals for both split and layer splices. Above ``u`` the mean excess is the tail's
    closed form; below ``u`` it falls back to log-normalised body/tail weights whenever
    linear survival underflows so deep-tail rows never produce ``0 / 0 = NaN``.
    """
    family, _, body, tail, q, _, valid = law
    below = valid & (v < u)
    log_body_window: NDArray | None = None
    if np.any(below):
        log_body_window = np.full(len(q), -np.inf, dtype=np.float64)
        a_below = np.maximum(v[below], 0.0)
        log_body_window[below] = _log_window(family, a_below, u, body[below])
    log_survival, log_body, log_tail = _splice_log_window_parts(
        law,
        u,
        method,
        v,
        np.inf,
        log_norm=log_norm,
        log_q=log_q,
        log_body_window=log_body_window,
    )
    excess = np.full(len(q), np.nan)
    above = valid & (v >= u)
    if np.any(above):
        x = v[above] - u
        scale, shape = tail[above].T
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            excess[above] = (scale + shape * x) / (1.0 - shape)
    if np.any(below):
        assert log_body_window is not None
        norm = None if log_norm is None else log_norm[below]
        a_below = np.maximum(v[below], 0.0)
        survival, layer = _below_excess(
            u, a_below, law, below, norm, log_mass=log_body_window[below]
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            ex_below = layer / survival
        ls_below = log_survival[below]
        deep = (survival < 1e-300) & np.isfinite(ls_below)
        if np.any(deep):
            ex_below[deep] = _below_mean_excess_deep(
                u,
                a_below[deep],
                family,
                body[below][deep],
                tail[below][deep],
                ls_below[deep],
                log_body[below][deep],
                log_tail[below][deep],
            )
        excess[below] = ex_below
    return log_survival, excess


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


def censored_rows(fitted: _Fitted, method: _Method) -> int:
    """The rows the splice was fitted with as censored. In the layer method the body also
    counts every row above the threshold as censored there, which the tail's rows count."""
    counts = fitted.record.counts
    censored = counts["tail"][1]
    if method == "layer":
        censored += counts["body"][1] - counts["tail"][0]
    return censored


#: The splice's lifecycle as (state, event) -> next state. ``fit`` and ``fit_reml``
#: publish a fit from either state. Unpickling a fitted splice, or the editor's copy with
#: hand-edited pieces, restores its fit onto a new, unfitted one. A failed fit publishes
#: nothing: the pieces are fitted as copies of the templates and the state moves only once
#: all of them have fitted. A piece refitted outside the splice leaves the state ``fitted``
#: with a revision that no longer matches, and every answer refuses until the splice is
#: refitted.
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
    if not isinstance(family, GammaLS | LogNormalLS | GeneralizedGammaLSS):
        raise TypeError(
            "Splice takes a GammaLS, LogNormalLS or GeneralizedGammaLSS body family, as in "
            f"Splice(LogNormalLS(), threshold=...); got {type(family).__name__}."
        )
    if isinstance(family, GeneralizedGammaLSS) and family.parametrisation != "mean":
        raise ValueError(
            "Splice takes a GeneralizedGammaLSS body in its mean parametrisation only: in the "
            "location form the mean may not exist, and the splice's mean severity and layer "
            "loss costs need it. Use GeneralizedGammaLSS(), the mean form."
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
    family: Any,
    routed: Mapping[str, BoundPredictor],
    terms: tuple,
    main: str,
    extra_offsets: Mapping[str, Any] = MappingProxyType({}),
) -> tuple[BoundPredictor, ...]:
    """A declaration per parameter: the given one, else ``terms`` on ``main`` and intercepts."""
    return tuple(
        routed.get(spec.name)
        or bind_predictor(
            family,
            spec.name,
            *(terms if spec.name == main else ()),
            offset=extra_offsets.get(spec.name),
        )
        for spec in family.parameters
    )


def _merge_offsets(
    method: _Method,
    body: Any,
    tail: Any,
    routed: dict[str, dict[str, BoundPredictor]],
    exceedance_offset: Any,
    offsets: Mapping[str, Any] | None,
) -> tuple[Any, dict[str, dict[str, Any]]]:
    """Validate constructor ``offsets=`` and merge them with predictor/exceedance declarations."""
    extra: dict[str, dict[str, Any]] = {"body": {}, "tail": {}}
    if offsets is None:
        return exceedance_offset, extra
    if not isinstance(offsets, Mapping):
        raise TypeError(
            "offsets must be a mapping keyed by 'body.<parameter>', 'tail.<parameter>', "
            f"or 'exceedance'; got {type(offsets).__name__}."
        )
    if method == "layer" and offsets.get("exceedance") is not None:
        _refuse_layer_exceedance(method, True)
    body_params = {spec.name for spec in body.parameters}
    tail_params = {spec.name for spec in tail.parameters}
    valid_order = [
        *(f"body.{spec.name}" for spec in body.parameters),
        *(f"tail.{spec.name}" for spec in tail.parameters),
        *(("exceedance",) if method == "split" else ()),
    ]
    valid = set(valid_order)
    unknown = [
        key
        for key, value in offsets.items()
        if key not in valid and not (method == "layer" and key == "exceedance" and value is None)
    ]
    if unknown:
        names = ", ".join(repr(key) for key in unknown)
        expected = ", ".join(repr(key) for key in valid_order)
        raise ValueError(f"unknown offsets keys {names}; expected keys from {expected}.")
    if "exceedance" in offsets and offsets["exceedance"] is not None:
        if exceedance_offset is not None:
            raise ValueError(
                "exceedance offset was given both as exceedance_offset= and in "
                "offsets['exceedance']; declare it once."
            )
        exceedance_offset = offsets["exceedance"]
    for role, family, params in (("body", body, body_params), ("tail", tail, tail_params)):
        for param in params:
            key = f"{role}.{param}"
            if key not in offsets or offsets[key] is None:
                continue
            value = offsets[key]
            if param in routed[role]:
                template = routed[role][param].template
                if template.offset is not None:
                    raise ValueError(
                        f"{key!r} offset was declared both on its predictor and in offsets=; "
                        "declare it once."
                    )
                routed[role][param] = BoundPredictor(
                    family, replace(template, offset=normalize_offset(value))
                )
            else:
                extra[role][param] = value
    return exceedance_offset, extra


def _splice_weights(
    sample_weight: ArrayLike | None, n_rows: int, contract: WeightContract
) -> NDArray[np.float64]:
    """Validate row weights under ``contract`` and enforce unit-only prior weights on splices."""
    weights = _weight_values(
        None if sample_weight is None else np.asarray(sample_weight), n_rows, contract
    )
    if contract.semantics == "prior":
        positive = weights > 0.0
        if np.any(positive) and not np.all(weights[positive] == 1.0):
            raise UnsupportedLikelihoodContractError(_NON_UNIT_PRIOR_MESSAGE)
    return weights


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
        with quiet_warnings():
            # The fit has already warned about these rows.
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


def _piece_copy[M: (SuperLSS, SuperGLM)](model: M, contract: WeightContract) -> M:
    """An unfitted copy of a piece configured with ``contract``."""
    if isinstance(model, SuperLSS):
        copied = unfitted_clone(model)
        copied._weight_contract = contract
        return copied
    copied = model.clone_unfitted()
    copied._weight_semantics = contract.semantics
    copied._config = copied._config.with_value(weight_semantics=contract.semantics)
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
    problem, found, names = str(error).partition(" penalty lambda names: ")
    if not found:
        return None
    qualified = ", ".join(f"{role}.{name}" for name in ast.literal_eval(names))
    if problem == "unknown":
        return ValueError(
            f"lambdas has {role} names the {role} does not have: {qualified}. Copy the names "
            "from a fitted splice's lambdas_."
        )
    return ValueError(
        f"fit holds every smoothing strength of the {role} fixed, and lambdas lacks "
        f"{qualified}. Name all of them (a fitted splice's lambdas_ has them), or call "
        "fit_reml to estimate them."
    )


#: The attributes a pickle carries beside the fit, when the splice has them: the editor's
#: timeline on an exported splice.
_EXTRAS = ("_editor_history",)


def _restore_splice(
    version: int, config: tuple, fitted: tuple | None, extras: Mapping[str, Any] | None = None
) -> Splice:
    if version != _VERSION:
        raise ValueError(f"unsupported Splice artifact version {version}")
    *settings, offset = config
    restored = None
    if fitted is not None:
        fit_method, body, tail, exceedance, lambdas, record = fitted
        revisions = (_revision(body), _revision(tail), _revision(exceedance))
        restored = _Fitted(fit_method, body, tail, exceedance, revisions, lambdas, record)
    splice = _restored(_Config(*settings, _ExceedanceOffset(offset)), restored)
    for name, value in (extras or {}).items():
        if name in _EXTRAS:
            setattr(splice, name, value)
    return splice


def _restored(config: _Config, fitted: _Fitted | None) -> Splice:
    """A new splice on ``config``, moved by ``restore`` to ``fitted`` when one is given."""
    splice = Splice.__new__(Splice)
    splice._start(config)
    if fitted is not None:
        _advance(splice, "restore", fitted)
    return splice


def _layout(model: object) -> tuple | None:
    """What an edit of a fitted piece keeps, which fixes what each coefficient means.

    Its kind, family and links, its coefficients in order, and a digest of each term's
    fitted encoding: levels and their order, reference level, knots, basis and
    constraints. Names alone do not fix the meaning: a categorical term with another
    reference level, or a spline on other knots, keeps its width and its names. The
    digest records a level value such as a date by its class alone, so the values
    themselves (``_level_values``, compared by their own equality) and the GLM's
    coefficient labels are compared too. Hand edits carried beside a term's coefficients,
    and records of separated levels or values (which an edit may clear), do not alter
    coefficient meaning and are omitted from the digest.
    """
    from superglm.features.hand_drawn import carrying
    from superglm.inference.sandwich import _feed_state, _settings, _terms_digest
    from superglm.reml.identified import coefficient_labels

    def as_fitted(specs: Mapping[Any, Any]) -> dict[Any, Any]:
        fitted = {name: carrying(spec, None) for name, spec in specs.items()}
        for spec in fitted.values():
            vars(spec).pop("_separated_levels_at_fit", None)
        return fitted

    if isinstance(model, SuperLSS) and model._model is not None:
        fitted: Any = model._model
        encoding = hashlib.blake2b(digest_size=16)
        for predictor in fitted.compiled_predictors:
            design = predictor.compiled
            terms = (as_fitted(design.specs), design.interaction_specs)
            _feed_state(encoding, (predictor.name, _settings(predictor.link), *terms))
        _feed_state(encoding, (model._discrete, model._n_bins))
        names = tuple(fitted.fitted_result.coefficient_names)
        terms = [
            (p.compiled.specs, p.compiled.interaction_specs) for p in fitted.compiled_predictors
        ]
        values = tuple(_level_values(terms))
        return ("lss", fitted.family.to_config(), names, encoding.digest(), values)
    if isinstance(model, SuperGLM) and getattr(model, "_result", None) is not None:
        glm: Any = copy.copy(model)
        glm._specs = as_fitted(glm._specs)
        family = (_settings(glm._distribution), _settings(glm._link))
        groups = tuple((group.name, group.start, group.end) for group in glm._groups)
        specs = {**glm._specs, **glm._interaction_specs}
        columns = [i for group in glm._groups for i in range(group.start, group.end)]
        labels = coefficient_labels(glm._groups, columns, specs)
        values = tuple(_level_values((glm._specs, glm._interaction_specs)))
        return ("glm", family, groups, labels, _terms_digest(glm), values)
    return None


def _level_values(value: Any, enclosing: frozenset[int] = frozenset()) -> Iterator[tuple[str, Any]]:
    """The class name and the value itself of every value object held in ``value``'s
    fitted state, so two layouts compare their levels by the levels' own equality.

    A value object is one without instance attributes that compares by value, such
    as a ``datetime.date``, ``pandas.Timestamp``, ``pandas.Period`` or
    ``decimal.Decimal`` level: the encoding digest sees only its class. Read in the
    digest's order: sequences and mappings in order, a set's members sorted, an
    object's attributes by name.
    """
    if value is None or isinstance(value, bool | int | float | complex | str | bytes | np.generic):
        return
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        return
    if isinstance(value, set | frozenset):
        members = sorted((tuple(_level_values(member, enclosing)) for member in value), key=repr)
        yield from (pair for member in members for pair in member)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _level_values(key, enclosing)
            yield from _level_values(item, enclosing)
    elif isinstance(value, list | tuple | np.ndarray):
        for item in value:
            yield from _level_values(item, enclosing)
    elif isinstance(value, type | MethodType) or id(value) in enclosing:
        return
    elif getattr(value, "__dict__", None):
        for _, attribute in sorted(vars(value).items()):
            yield from _level_values(attribute, enclosing | {id(value)})
    elif type(value).__eq__ is not object.__eq__:
        yield (type(value).__qualname__, value)


def _body_defined(family: object, body: NDArray) -> NDArray[np.bool_]:
    """The rows whose predicted body parameters give a law: finite, and for a
    mean-form generalized gamma a mean that exists. Any other row is an invalid
    prediction, which the body's kernels are never asked to evaluate."""
    defined = np.all(np.isfinite(body), axis=1)
    if isinstance(family, GeneralizedGammaLSS):
        defined[defined] = mean_exists(body[defined, 1], body[defined, 2])
    return defined


def _scored(model: Any) -> bool:
    """Whether the model's fit statistics describe its coefficients, or say why they cannot."""
    return model._fit_stats is not None or edited_statistics_unavailable(model) is not None


def _exceedance_table(model: Any) -> Any:
    """The exceedance model's own summary, or, for an edit without fit statistics, the
    reason it has none: the splice's other figures need only its predictions."""
    if model._fit_stats is not None:
        return model.summary()
    return edited_statistics_unavailable(model) or (
        "This model has no fit statistics. Its curves were edited for prediction "
        "only, so they were not computed for the edit."
    )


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


class _ScoredRows(NamedTuple):
    """The rows a score reads: those of positive count, with their predicted laws."""

    n_rows: int
    positions: NDArray[np.intp]
    counts: NDArray[np.float64]
    response: NDArray[np.float64]
    censored: NDArray[np.bool_]
    law: tuple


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
    each piece's own ``summary()``, or for an exceedance model edited without fit
    statistics the reason it has none. Printing it shows all of these.
    """

    family: str
    threshold: float
    method: Literal["split", "layer"]
    observed_share: float
    fitted_share: float
    pieces: pd.DataFrame
    tables: Mapping[str, Any]
    weight_semantics: WeightSemantics = "frequency"

    def __str__(self) -> str:
        source = "the exceedance model" if self.method == "split" else "the body, 1 - F_body(u)"
        lines = [
            f"{self.family} at threshold u = {self.threshold:,.6g}",
            f"Share of claims above u: observed (Kaplan-Meier) {self.observed_share:.4f}, "
            f"fitted mean of q {self.fitted_share:.4f} (q from {source})",
        ]
        if self.weight_semantics == "case":
            lines.append(
                "Weights: case (weighted log-likelihood sum w_i log f(y_i) on unit row laws; "
                "model-based SEs and REML treat weights as effective information mass)"
            )
        elif self.weight_semantics == "prior":
            lines.append("Weights: prior (unit weights only)")
        lines += ["", self.pieces.to_string()]
        for role, table in self.tables.items():
            text = table.to_string() if type(table) is pd.DataFrame else str(table)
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
    body : GammaLS, LogNormalLS or GeneralizedGammaLSS
        The body family, passed first. A ``GeneralizedGammaLSS`` body takes its mean
        parametrisation, ``GeneralizedGammaLSS()``.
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
    offsets : mapping of str to column name or array-like, optional
        Ergonomic offset declarations keyed by ``"body.<parameter>"``,
        ``"tail.<parameter>"``, or (in the split method) ``"exceedance"``.
        Cannot duplicate an offset already declared on a ``BoundPredictor`` or
        ``exceedance_offset``.
    weight_semantics : {"frequency", "case", "prior"}, default="frequency"
        How ``sample_weight`` is interpreted across all pieces:

        - ``"frequency"`` (default): exact nonnegative integer replication counts;
          a row with weight ``w`` stands for ``w`` identical independent rows.
        - ``"case"``: nonnegative real observation weights forming the weighted
          log-likelihood ``sum w_i log f(y_i | x_i)`` on unit single-observation
          row laws; physical rows govern spline/bin geometry and variance sums
          scale as ``w_i^2 Var_unit(Y_i)``. Rescale positive case weights to
          have mean 1 (``sum(w_i) = n_pos``) when using REML smoothing or
          model-based Hessian standard errors.
        - ``"prior"``: unit weights only (``w in {0, 1}``). Non-unit reproductive
          prior weights are refused because neither ``GeneralizedParetoLSS``,
          non-reproductive body families, nor a fixed scalar threshold ``u`` is
          closed under arithmetic averaging.
    discrete, n_bins, separation
        Passed to every piece, as on :class:`SuperLSS` and :class:`SuperGLM`.

    Notes
    -----
    The pieces are fitted as copies: ``body_``, ``tail_`` and ``exceedance_`` (``None``
    in the layer method) are the fitted pieces, and refitting one of them outside the
    splice makes every answer refuse until the splice is refitted. ``lambdas_`` names
    each smoothing strength by its piece, a dot and the piece's own name, as
    ``"body.mean:age#wiggle"``, ``"tail.scale:age#wiggle"`` or ``"exceedance.age"``,
    and ``lambdas=`` takes the same names. Every answer takes ``X`` first and an
    ``offsets=`` mapping keyed by ``"body.<parameter>"``, ``"tail.<parameter>"`` or
    ``"exceedance"`` for the new rows' values of array offsets; column offsets are read
    from ``X``.

    The threshold ``u`` is fixed on the unscaled response ``Y``. A log-link offset
    added to a body or tail predictor shifts that piece's distribution relative to the
    fixed scalar ``u`` (moving ``q = 1 - F_body(u)`` automatically in ``method="layer"``
    but leaving ``q`` independent of body offsets in ``method="split"``). If the
    threshold itself should scale multiplicatively with an index ``E_i``, fit on the
    deflated response ``Y_i / E_i`` at the fixed scalar threshold ``u``. A pickle,
    joblib or ``copy.deepcopy`` round trip keeps the method, threshold,
    ``weight_semantics``, and fitted pieces.
    """

    def __init__(
        self,
        body: GammaLS | LogNormalLS | GeneralizedGammaLSS,
        /,
        *predictors: BoundPredictor,
        threshold: float,
        terms: Sequence[TermInput] = (),
        method: Literal["split", "layer"] = "split",
        tail: GeneralizedParetoLSS | None = None,
        exceedance_terms: Sequence[TermInput] | None = None,
        exceedance_offset: str | ArrayLike | None = None,
        offsets: Mapping[str, Any] | None = None,
        weight_semantics: WeightSemantics = "frequency",
        discrete: bool = False,
        n_bins: int | Mapping[str, int] = 256,
        separation: Literal["warn", "error", "ignore"] = "warn",
    ) -> None:
        method = _check_method(method)
        u = _check_threshold(threshold)
        _check_body(body)
        tail = GeneralizedParetoLSS() if tail is None else tail
        _check_tail(tail)
        contract = WeightContract(weight_semantics)
        _refuse_layer_exceedance(method, exceedance_terms, exceedance_offset)
        routed = _route(predictors, body, tail)
        exceedance_offset, extra_offsets = _merge_offsets(
            method, body, tail, routed, exceedance_offset, offsets
        )
        terms = tuple(terms)
        settings: dict[str, Any] = {
            "weight_semantics": contract.semantics,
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
                weight_semantics=contract.semantics,
            )
        self._start(
            _Config(
                method,
                u,
                SuperLSS(
                    body,
                    *_declarations(body, routed["body"], terms, main, extra_offsets["body"]),
                    **settings,
                ),
                SuperLSS(
                    tail,
                    *_declarations(tail, routed["tail"], terms, "scale", extra_offsets["tail"]),
                    **settings,
                ),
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
        weight_semantics: WeightSemantics | None = None,
    ) -> Splice:
        """Build a splice from configured pieces, for settings the constructor does not take.

        ``body`` is a :class:`SuperLSS` with a ``GammaLS``, ``LogNormalLS`` or mean-form
        ``GeneralizedGammaLSS`` family, ``tail`` one with ``GeneralizedParetoLSS``, and
        ``exceedance`` a binomial :class:`SuperGLM`, required in the split method and
        refused in the layer method.

        All pieces must declare the same ``weight_semantics``. When ``weight_semantics``
        is omitted: if every piece carries the default ``"prior"``, the splice copies read
        weights as integer replication counts (``"frequency"``), matching
        :class:`Splice`; otherwise the shared ``"frequency"`` or ``"case"`` contract is
        preserved. Pass ``weight_semantics="prior"`` (or ``"frequency"`` / ``"case"``)
        explicitly to require and validate that exact contract on every piece. The models
        passed are never fitted or changed, and a fitted model is read as configuration
        only.
        """
        method = _check_method(method)
        u = _check_threshold(threshold)
        if not isinstance(body, SuperLSS):
            raise TypeError(
                "from_models takes body=SuperLSS(GammaLS(), LogNormalLS() or "
                f"GeneralizedGammaLSS(), ...); got {type(body).__name__}."
            )
        _check_body(body.family)
        if not isinstance(tail, SuperLSS):
            raise TypeError(
                "from_models takes tail=SuperLSS(GeneralizedParetoLSS(), ...); "
                f"got {type(tail).__name__}."
            )
        _check_tail(tail.family)
        for role, piece in zip(_PIECES, (body, tail, exceedance), strict=True):
            if getattr(piece, "_cluster", None) is not None:
                raise ValueError(
                    f"A splice does not support cluster= (its {role} was created with "
                    f"cluster={piece._cluster!r}), because a cluster's rows span both sides of "
                    "the threshold and cross-piece noise is not modelled. Fit the piece on its "
                    "own as a SuperLSS, or omit cluster=."
                )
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
        piece_semantics = {
            "body": body.weight_semantics,
            "tail": tail.weight_semantics,
            **(
                {"exceedance": model_weight_semantics(exceedance)} if exceedance is not None else {}
            ),
        }
        unique_semantics = set(piece_semantics.values())
        if len(unique_semantics) != 1:
            details = ", ".join(f"{name}={sem!r}" for name, sem in piece_semantics.items())
            raise ValueError(
                f"from_models requires every piece to share one weight_semantics; got {details}. "
                "Build all pieces with the same weight_semantics."
            )
        shared = next(iter(unique_semantics))
        if weight_semantics is None:
            target_contract = WeightContract("frequency" if shared == "prior" else shared)
        else:
            target_contract = WeightContract(weight_semantics)
            if shared != target_contract.semantics:
                details = ", ".join(f"{name}={sem!r}" for name, sem in piece_semantics.items())
                raise ValueError(
                    f"from_models received weight_semantics={target_contract.semantics!r}, "
                    f"but pieces declare {details}. Build all pieces with "
                    f"weight_semantics={target_contract.semantics!r}."
                )
        splice = cls.__new__(cls)
        splice._start(
            _Config(
                method,
                u,
                _piece_copy(body, target_contract),
                _piece_copy(tail, target_contract),
                None if exceedance is None else _piece_copy(exceedance, target_contract),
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
        arguments: tuple = (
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
        extras = {name: vars(self)[name] for name in _EXTRAS if name in vars(self)}
        return _restore_splice, (*arguments, extras) if extras else arguments

    @property
    def threshold(self) -> float:
        """The threshold ``u`` separating the body from strictly larger losses."""
        return self._config.threshold

    @property
    def method(self) -> Literal["split", "layer"]:
        """``"split"`` or ``"layer"``."""
        return self._config.method

    @property
    def _weight_contract(self) -> WeightContract:
        return self._config.body._weight_contract

    @property
    def weight_semantics(self) -> WeightSemantics:
        """How ``sample_weight`` is read: ``"frequency"``, ``"case"``, or ``"prior"``."""
        return self._config.body._weight_contract.semantics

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
        coded: Any,
    ) -> tuple[SuperGLM, dict[str, float]]:
        """Fit a copy of the exceedance template and read its smoothing strengths.

        Under ``fit`` ``given`` holds every strength or none, as for the body and the
        tail. Under ``fit_reml`` it starts the search, and any subset may be named.
        """
        assert self._config.exceedance is not None
        model = copy.deepcopy(self._config.exceedance)
        terms = dict(model._config.feature_templates)
        for name, spec in terms.items():
            if isinstance(spec, OrderedCategorical) and name in as_eager_frame(X).columns:
                if lower := lower_degree(spec, coded(name)[1], name, "exceedance"):
                    terms[name], text = lower
                    model._config = model._config.with_value(feature_templates=tuple(terms.items()))
                    warn_caller(f"Splice exceedance: {text}")
        start = {}
        if given and fit_method == "fit":
            model.lambda2 = dict(given)
        elif given:
            start = {"lambda2_init": dict(given)}
        # The splice refuses an unknown name itself, below.
        with quiet_warnings(message="lambda2_init names no smoothing parameter"):
            response = is_tail.astype(np.float64)
            getattr(model, fit_method)(X, response, weights, offset, **options, **start)
        components = _glm_components(model, X, response, weights)
        known = {name for item in components for name in (item.name, item.group_name)}
        # Ignore held strengths for level curves absent from this fit or replaced as reference.
        spare = tuple(
            f"{term}[{level}]"
            for term, smooth in model._interaction_specs.items()
            for spec in map(model._specs.get, smooth.parent_names)
            if isinstance(spec, Categorical)
            for level in (*spec._pinned_levels, *(spec._base_fallback or ())[1:])
        )
        names = set(reported_lambdas(given)) - known
        unknown = sorted(name for name in names if not name.startswith(spare))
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
            weights = _splice_weights(sample_weight, len(frame), self._weight_contract)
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
        kept = frame if len(positions) == len(frame) else as_eager_frame(rows_X)
        coded = factorised(kept)
        counts = np.ones(len(loss)) if weights is None else np.asarray(weights, dtype=np.float64)
        exposure = counts if self._weight_contract.semantics == "frequency" else None
        if config.method == "split":
            exceedance, fitted = self._fit_exceedance(
                fit_method,
                rows_X,
                is_tail,
                weights,
                offset,
                parts["exceedance"],
                options,
                coded,
            )
            lambdas_ = {f"exceedance.{name}": value for name, value in fitted.items()}

        def piece(role, template, rows, response, **bounds) -> SuperLSS:
            model = copy.deepcopy(template)
            inputs = positions[rows]
            given = parts[role]
            levels = PieceLevels(role, model._predictors, kept, rows, coded, given, exposure)
            own = None if weights is None else weights[rows]
            data = (frame.take_rows(inputs), response, own)
            try:
                notes = _fit_piece(model, fit_method, levels, inputs, *data, **bounds, **options)
            except ValueError as error:
                restated = _lambda_error(role, error)
                if restated is None:
                    raise
                raise restated from error
            for note in notes:
                warn_caller(f"Splice {note}")
            model._given_lambdas = given or None
            return model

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
            # q is the body's own survival at u, also on the rows its fit left out.
            array_sources = {
                predictor.name: tuple(
                    _shaped(source, frame, predictor.name)
                    for source in sources_of(predictor)
                    if not isinstance(source, str)
                )
                for predictor in config.body._predictors
            }
            given = sum_offset_sources(
                {name: own for name, own in array_sources.items() if own}, positions
            )
            q = _survival(body, rows_X, given, u)
        tail = piece("tail", config.tail, tail_rows, loss[tail_rows] - u, censored=right[tail_rows])
        pieces = {"body": (body_rows, body_censored), "tail": (tail_rows, right[tail_rows])}
        if exceedance is not None:
            pieces["exceedance"] = (np.arange(len(loss)), np.zeros(len(loss), dtype=bool))
        observed = _kaplan_meier_share(loss, right, counts, u)
        record = _Record.of(len(frame), positions, counts, pieces, observed, q)
        lambdas_ = reported_lambdas(
            {
                **{f"body.{k}": float(v) for k, v in body.smoothing_parameters_.items()},
                **{f"tail.{k}": float(v) for k, v in tail.smoothing_parameters_.items()},
                **lambdas_,
            }
        )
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

    def _with_edited_pieces(
        self,
        X: FrameLike,
        sample_weight: ArrayLike | None = None,
        offsets: Mapping[str, ArrayLike] | None = None,
        *,
        body: SuperLSS | None = None,
        tail: SuperLSS | None = None,
        exceedance: SuperGLM | None = None,
        statistics: bool = True,
    ) -> Splice:
        """Return a new fitted splice with given pieces replaced by copies whose curves were changed by hand.

        This splice is unchanged. It keeps the configuration, fit method, smoothing
        strengths and rows, and records the pieces' revisions, so refitting refuses as on
        any splice. The fitted share above the threshold is recomputed on ``X``,
        ``sample_weight`` and ``offsets`` by the exceedance model (or the body under the
        layer method), giving NaN where rows have no defined law. By default the kept
        exceedance model must carry fit statistics for :meth:`summary`; pass
        ``statistics=False`` for a predict-and-score splice whose summary says why they
        are missing.
        """
        state = self._current()
        if self.method == "layer" and exceedance is not None:
            raise ValueError(
                "The layer method has no exceedance model: its P(Y > u) is the body's own. "
                "Edit the body to move it."
            )
        given = zip(_PIECES, (body, tail, exceedance), (state.body, state.tail, state.exceedance))
        for role, piece, opened in given:
            if piece is not None and _layout(piece) != _layout(opened):
                raise ValueError(
                    f"The edited {role} has another family or other coefficients than the "
                    f"splice's {role}. Give the {role} with only its coefficient values edited."
                )
        body = state.body if body is None else body
        tail = state.tail if tail is None else tail
        exceedance = state.exceedance if exceedance is None else exceedance
        if statistics and exceedance is not None and not _scored(exceedance):
            raise ValueError(
                "The exceedance model has no fit statistics for its edit, and the splice's "
                "summary shows them. Score the edit on the exceedance model's training "
                "rows, or build the splice with statistics=False to predict only."
            )
        revisions = (_revision(body), _revision(tail), _revision(exceedance))
        lambdas = dict(state.lambdas)
        edited = _Fitted(state.fit_method, body, tail, exceedance, revisions, lambdas, state.record)
        record = state.record
        frame = as_eager_frame(X)
        if len(frame) != record.n_rows:
            raise ValueError(
                f"X has {len(frame)} rows, and the splice was fitted on {record.n_rows}. "
                "Pass the frame the splice was fitted on."
            )
        counts = np.ones(len(frame))
        if sample_weight is not None:
            counts = _splice_weights(sample_weight, len(frame), self._weight_contract)
        # q is read where the piece that sets it was fitted: every row of positive count.
        rows = record.piece_rows("exceedance" if self.method == "split" else "body")
        if not np.array_equal(np.flatnonzero(counts > 0), rows):
            raise ValueError(
                "sample_weight gives a positive count to other rows than the splice was "
                "fitted on. Pass the counts the splice was fitted with."
            )
        kept = frame.native if len(rows) == len(frame) else frame.take_rows(rows)
        kept_offsets = (
            None
            if offsets is None
            else {key: _kept_offset(frame, key, value, rows) for key, value in offsets.items()}
        )
        q = _restored(self._config, edited)._chance_above(kept, kept_offsets)
        share = float(counts[rows] @ q) / float(counts[rows].sum())
        return _restored(self._config, replace(edited, record=replace(record, fitted_share=share)))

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

    def _exceedance_offset(
        self, X: FrameLike | EagerFrame, supplied: Mapping[str, ArrayLike]
    ) -> Any:
        """The split method's exceedance offset on the rows of ``X``, or ``None`` without one."""
        declaration = self._config.exceedance_offset
        if declaration.offset is None and "exceedance" not in supplied:
            return None
        replacement = {"exceedance": supplied["exceedance"]} if "exceedance" in supplied else None
        return prediction_offsets((declaration,), as_eager_frame(X), replacement)["exceedance"]

    def _piece_offsets(
        self, offsets: Mapping[str, ArrayLike] | None
    ) -> tuple[_Fitted, Mapping[str, ArrayLike], dict[str, dict[str, Any]]]:
        """The published fit, ``offsets`` checked against its accepted keys, and the body's
        and tail's offsets by name."""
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
        by_piece: dict[str, dict[str, Any]] = {"body": {}, "tail": {}}
        for key, value in supplied.items():
            role, _, name = key.partition(".")
            if role in by_piece:
                by_piece[role][name] = value
        return state, supplied, by_piece

    def _chance_above(self, X: FrameLike, offsets: Mapping[str, ArrayLike] | None) -> NDArray:
        """``q`` on the rows of ``X`` from the one piece that sets it, as :meth:`_law` reads it.

        The split method's exceedance model, or the layer method's body survival at ``u``:
        the other pieces are not read, so rows outside their training sets are fine.
        """
        state, supplied, by_piece = self._piece_offsets(offsets)
        if state.exceedance is not None:
            offset = self._exceedance_offset(X, supplied)
            return state.exceedance._predict_with_complement(X, offset=offset)[0]
        return _survival(state.body, X, by_piece["body"], self.threshold)

    def _law(self, X: FrameLike, offsets: Mapping[str, ArrayLike] | None) -> tuple:
        """Each row's predicted pieces: families, parameters, ``q``, the body mass, validity."""
        state, supplied, by_piece = self._piece_offsets(offsets)
        body = state.body.predict_parameters(X, offsets=by_piece["body"] or None).to_numpy()
        tail = state.tail.predict_parameters(X, offsets=by_piece["tail"] or None).to_numpy()
        family = state.body._require_fitted().family
        tail_family = state.tail._require_fitted().family
        assert isinstance(family, GammaLS | LogNormalLS | GeneralizedGammaLSS) and isinstance(
            tail_family, GeneralizedParetoLSS
        )
        finite = _body_defined(family, body) & np.all(np.isfinite(tail), axis=1)
        if state.exceedance is not None:
            offset = self._exceedance_offset(X, supplied)
            # the body's mass 1 - q at the row's own predictor: q can round to 1 above it
            q, mass = state.exceedance._predict_with_complement(X, offset=offset)
        else:
            # The layer method's q is the body's own survival at u, and its mass F_body(u).
            # A family reads no parameters on zero rows, so rows without a law are left NaN.
            q, mass = np.full(len(body), np.nan), np.full(len(body), np.nan)
            if np.any(finite):
                u = np.full(int(finite.sum()), self.threshold)
                q[finite] = np.exp(family.log_window_probability(u, np.inf, body[finite]))
                mass[finite] = np.exp(
                    family.log_window_probability(np.zeros(len(u)), u, body[finite])
                )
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
        return _law_quantile(self.threshold, p, self._law(X, offsets))

    def predict(self, X: FrameLike, *, offsets: Mapping[str, ArrayLike] | None = None) -> NDArray:
        """Return each row's mean severity on the original scale."""
        return self._mean(self._law(X, offsets))

    def _mean(self, law: tuple) -> NDArray:
        """Each row's mean from its predicted pieces ``law``."""
        family, _, body, tail, q, mass, valid = law
        u = self.threshold
        out = np.full(len(q), np.nan)
        out[valid] = q[valid] * u
        in_body = valid & (mass > 0.0)
        if np.any(in_body):
            params = body[in_body]
            log_mean = family.log_partial_moment(0.0, u, params) - _log_window(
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
        law = self._law(X, offsets)
        family, tail_family, body, tail, q, mass, valid = law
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
        if self.method == "layer":
            underflow_below = valid & (below_u > 0.0) & (q == 0.0)
            if np.any(underflow_below):
                log_q_below = _log_chance_above(law, u, self.method, underflow_below)
                with np.errstate(over="ignore", under="ignore"):
                    out[underflow_below] += np.exp(log_q_below + np.log(below_u[underflow_below]))
            above = valid & (tail_width > 0.0)
        else:
            above = valid & (tail_width > 0.0) & (q > 0.0)
        if np.any(above):
            log_q_above = _log_chance_above(law, u, self.method, above)
            out[above] += _tail_layer(
                tail_family,
                np.maximum(a[above] - u, 0.0),
                tail_width[above],
                tail[above],
                q[above],
                log_q=log_q_above,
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

    def _scored_rows(
        self,
        X: FrameLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None,
        censored: ArrayLike | None,
        offsets: Mapping[str, ArrayLike] | None,
        caller: str,
        *,
        lawless: Literal["refuse", "keep"] = "refuse",
    ) -> _ScoredRows:
        """The rows of positive count, their outcomes, counts, censoring and predicted laws.

        A row without a valid predicted law is refused, or with ``lawless="keep"`` kept for
        a per-row answer to read as NaN.
        """
        frame = as_eager_frame(X)
        n = len(frame)
        for name, values in (("y", y), ("censored", censored), ("sample_weight", sample_weight)):
            _aligned(frame, values, name)
        counts = _splice_weights(sample_weight, n, self._weight_contract)
        positions = np.flatnonzero(counts > 0)
        response = np.asarray(unvalidated_response(y, family=self._config.body.family, n_rows=n))
        response = np.asarray(response[positions], dtype=np.float64)
        right = _boolean(_censoring(censored, n))[positions]
        bad = ~(np.isfinite(response) & (response > 0.0))
        if np.any(bad):
            raise ValueError(
                f"{caller} needs a positive, finite loss amount on every row of positive count; "
                f"rows {positions[bad][:5].tolist()} are not. Drop those rows or give them "
                "a count of zero."
            )
        kept = frame.native if len(positions) == n else frame.take_rows(positions)
        kept_offsets = (
            None
            if offsets is None
            else {key: _kept_offset(frame, key, value, positions) for key, value in offsets.items()}
        )
        law = self._law(kept, kept_offsets)
        if lawless == "refuse" and not np.all(law[-1]):
            invalid = positions[~law[-1]]
            raise NoPredictedMeanError(
                f"{caller}: rows {invalid[:5].tolist()} have no valid predicted law "
                f"({NO_LAW_REASON}); check those rows' inputs and offsets.",
                positions=invalid,
                n_rows=n,
                link="splice",
                what=caller,
                value="law",
            )
        return _ScoredRows(n, positions, counts[positions], response, right, law)

    def scores(
        self,
        X: FrameLike,
        y: ArrayLike,
        *,
        which: Sequence[str] = ("log", "crps"),
        thresholds: Sequence[float] = (),
        sample_weight: ArrayLike | None = None,
        censored: ArrayLike | None = None,
        offsets: Mapping[str, ArrayLike] | None = None,
        n_nodes: int = 12,
    ) -> pd.DataFrame:
        """Return the log score, the CRPS and threshold-weighted CRPS of each row.

        All three are proper, so a lower mean is evidence for the model behind it (Gneiting
        and Raftery 2007, *JASA* 102(477)). The log score is ``-log f(y)``, from
        :meth:`predict_pdf`'s density. The CRPS, ``int (F(z) - 1{y <= z})^2 dz``, is in
        amount units: the body's part through its partial moments and one quantile integral,
        the tail's in closed form (Friederichs and Thorarinsdottir 2012, *Environmetrics*
        23(7); Jordan, Krueger and Lerch 2019, *J. Stat. Softw.* 90(12), for the point mass at
        the threshold). Each entry of ``thresholds`` adds a column ``twcrps_<t>``, the CRPS
        weighted by ``1{z > t}`` (Gneiting and Ranjan 2011, *JBES* 29(3)), which scores the
        amounts above ``t`` alone; at the splice's own threshold it scores the tail.

        Parameters
        ----------
        X : DataFrame
            The rows to score, with every column the pieces read.
        y : array-like of shape (n_rows,)
            Positive loss amounts, or the limit of a censored row.
        which : sequence of {"log", "crps"}, default ("log", "crps")
            The scores to return, in this order, before any threshold columns.
        thresholds : sequence of float, default ()
            Amounts above which a threshold-weighted CRPS column is added.
        sample_weight : array-like of shape (n_rows,), optional
            Integer counts of identical claims, as :meth:`fit` reads them. A row holds its
            count times its score, as :meth:`~superglm.SuperLSS.scores` does; a row of count
            zero is ``NaN`` in every column.
        censored : bool or array-like of shape (n_rows,), optional
            ``True`` where the loss is known only to exceed ``y``. Such a row's log score is
            ``-log P(Y > y)``; the CRPS needs the complete amount, so with any censored row
            only ``which=("log",)`` is taken.
        offsets : mapping, optional
            New-row values for array offsets, as :meth:`predict` takes them.
        n_nodes : int, default 12
            Gauss-Legendre nodes in each of the body quantile integral's eight probit panels.

        Returns
        -------
        DataFrame
            One column per score, one row per row of ``X``, indexed like ``X``. A row of
            count zero, or without a valid predicted law, scores NaN.

        Raises
        ------
        ValueError
            When an amount is not positive and finite, a score name is unknown, or a CRPS
            is asked of censored rows. The message says what to do.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import superglm as sg
        >>> rng = np.random.default_rng(0)
        >>> big = rng.random(3000) < 0.05
        >>> y = np.where(big, 1e4 + rng.pareto(3.0, 3000) * 5e3, rng.lognormal(7.0, 1.0, 3000))
        >>> y = np.where(~big, np.minimum(y, 1e4), y)
        >>> X = pd.DataFrame({"g": np.zeros(3000)})
        >>> splice = sg.Splice(sg.LogNormalLS(), threshold=1e4).fit(X, y)
        >>> table = splice.scores(X, y, thresholds=(1e4,))
        >>> list(table.columns)
        ['log', 'crps', 'twcrps_10000']
        """
        from superglm.distributional._common import row_index
        from superglm.distributional.splice_scores import splice_crps, splice_log_score

        names = tuple(which)
        unknown = [name for name in names if name not in ("log", "crps")]
        if not names or unknown:
            raise ValueError(
                "which names the scores to return, from 'log' and 'crps'"
                + (f"; {', '.join(map(str, unknown))} is not one" if unknown else "")
            )
        levels = tuple(float(value) for value in thresholds)
        labels = [f"twcrps_{value:g}" for value in levels]
        if len(set(labels)) != len(labels):
            raise ValueError("thresholds give the same column name twice; pass each once")
        rows = self._scored_rows(X, y, sample_weight, censored, offsets, "scores", lawless="keep")
        if ("crps" in names or levels) and np.any(rows.censored):
            first = int(rows.positions[np.flatnonzero(rows.censored)[0]])
            raise ValueError(
                f"{int(np.count_nonzero(rows.censored))} rows are censored (first: row {first}); "
                "the CRPS needs each row's complete amount, and a censored row has only a "
                "lower bound. Score them with which=('log',), or leave the censored rows out "
                "to compare the CRPS on complete claims."
            )
        u = self.threshold
        # Scored on the rows with a law; the others stay NaN.
        valid = rows.law[-1]
        law = _law_rows(rows.law, valid)
        response, counts = rows.response[valid], rows.counts[valid]
        columns: dict[str, NDArray[np.float64]] = {}
        # A family reads no parameters on zero rows, so with no row to score every column
        # stays NaN.
        if np.any(valid):
            if "log" in names:
                columns["log"] = splice_log_score(
                    law, u, self.method, response, rows.censored[valid]
                )
            if "crps" in names:
                columns["crps"] = splice_crps(law, u, response, n_nodes=n_nodes)
            for label, level in zip(labels, levels, strict=True):
                columns[label] = splice_crps(law, u, response, threshold=level, n_nodes=n_nodes)
        table = {}
        for name in [*(name for name in ("log", "crps") if name in names), *labels]:
            full = np.full(rows.n_rows, np.nan)
            if name in columns:
                full[rows.positions[valid]] = counts * columns[name]
            table[name] = full
        return pd.DataFrame(table, index=row_index(X, rows.n_rows))

    def residuals(
        self,
        X: FrameLike,
        y: ArrayLike,
        *,
        kind: Literal["quantile", "pit"] = "quantile",
        sample_weight: ArrayLike | None = None,
        censored: ArrayLike | None = None,
        offsets: Mapping[str, ArrayLike] | None = None,
        seed: int = 42,
    ) -> NDArray[np.float64]:
        """Return one residual per row of positive count: ``"quantile"`` or ``"pit"``.

        The PIT is ``F(y)`` from :meth:`predict_cdf` and the quantile residual
        ``Phi^-1(F(y))`` (Dunn and Smyth 1996, *J. Comput. Graph. Statist.* 5(3)): standard
        normal when the splice is right, so a mean away from zero in a group of rows says the
        splice is off there. The residual is read on the side that keeps its digits:
        ``Phi^-1(F)`` where ``F <= 1/2`` and ``-Phi^-1(S)`` above, with ``S`` the survival from
        :meth:`predict_survival`, so a loss far in the tail, whose ``F`` rounds to 1, keeps
        its residual. The side probability is clipped at
        :meth:`~superglm.SuperLSS.residuals`'s ``1e-12``, so a residual is at most about 7.03
        from 0, as a SuperLSS residual is. A censored row's PIT is drawn
        uniformly on ``(F(c), 1)``, the values its loss can take, as
        :meth:`~superglm.SuperLSS.residuals` draws it, and its survival with it. Rows of count
        zero are left out, as :meth:`~superglm.SuperLSS.residuals` leaves them. A row without
        a valid predicted law has residual NaN.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import superglm as sg
        >>> rng = np.random.default_rng(0)
        >>> big = rng.random(3000) < 0.05
        >>> y = np.where(big, 1e4 + rng.pareto(3.0, 3000) * 5e3, rng.lognormal(7.0, 1.0, 3000))
        >>> y = np.where(~big, np.minimum(y, 1e4), y)
        >>> X = pd.DataFrame({"g": np.zeros(3000)})
        >>> splice = sg.Splice(sg.LogNormalLS(), threshold=1e4).fit(X, y)
        >>> bool(abs(splice.residuals(X, y).mean()) < 0.1)
        True
        """
        from superglm.distributional.residuals import (
            _PROBABILITY_CEILING,
            _PROBABILITY_FLOOR,
            _residual_rng,
        )

        if kind not in ("quantile", "pit"):
            raise ValueError("kind must be 'quantile' or 'pit'")
        rows = self._scored_rows(
            X, y, sample_weight, censored, offsets, "residuals", lawless="keep"
        )
        pit = _window_probability(self.threshold, rows.response, False, rows.law)
        survival = _window_probability(self.threshold, rows.response, True, rows.law)
        # A censored row's draw on (F(c), 1) is F(c) + S(c) v, so its survival is S(c) (1 - v).
        draw = _residual_rng(seed, 0).random(len(pit))
        pit = np.where(rows.censored, pit + survival * draw, pit)
        survival = np.where(rows.censored, survival * (1.0 - draw), survival)
        if kind == "pit":
            return pit
        lower = pit <= 0.5
        side = np.where(lower, pit, survival)
        # SuperLSS's clip into [1e-12, 1 - 1e-12], applied on the side read.
        clip = np.where(lower, _PROBABILITY_FLOOR, 1.0 - _PROBABILITY_CEILING)
        side = np.maximum(side, clip)
        return np.where(lower, 1.0, -1.0) * special.ndtri(side)

    def actual_expected(
        self,
        X: FrameLike,
        y: ArrayLike,
        covariate: str | ArrayLike,
        *,
        name: str | None = None,
        sample_weight: ArrayLike | None = None,
        offsets: Mapping[str, ArrayLike] | None = None,
        n_bins: int = 20,
    ) -> Any:
        """Return actual over expected loss amount per bin or level of a covariate.

        As :meth:`~superglm.SuperLSS.actual_expected` reads it: each group's ratio is
        ``sum w y`` over ``sum w mu`` with ``mu`` the splice's mean (:meth:`predict`) and ``w``
        the claim counts, so it is the total amount over the total expected amount.
        ``ratio_se`` is the standard deviation of the realised total under the splice's law,
        ``sqrt(sum w Var(Y))``, over the expected total; ``Var(Y)`` is the law of total
        variance over body and tail, infinite where the tail's shape reaches 1/2.
        ``covariate`` is a column of ``X`` or one value per row; numeric values fall into
        ``n_bins`` equal-count bins, other values give one group per level. Every row is read
        as complete.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import superglm as sg
        >>> rng = np.random.default_rng(0)
        >>> big = rng.random(3000) < 0.05
        >>> y = np.where(big, 1e4 + rng.pareto(3.0, 3000) * 5e3, rng.lognormal(7.0, 1.0, 3000))
        >>> y = np.where(~big, np.minimum(y, 1e4), y)
        >>> X = pd.DataFrame({"g": rng.choice(["a", "b"], 3000)})
        >>> splice = sg.Splice(sg.LogNormalLS(), threshold=1e4).fit(X, y)
        >>> table = splice.actual_expected(X, y, "g")
        >>> table.levels, table.ratio.shape
        (('a', 'b'), (2,))
        """
        from superglm.distributional.checks._aggregate import grouped_ratio
        from superglm.distributional.checks.binned import _covariate_bins
        from superglm.distributional.checks.calibration import ActualExpected
        from superglm.distributional.splice_scores import splice_variance

        frame = as_eager_frame(X)
        if isinstance(covariate, str):
            if covariate not in frame.columns:
                raise ValueError(f"covariate {covariate!r} is not a column of X")
            values, label = frame.column_array(covariate), covariate if name is None else name
        else:
            values = np.asarray(covariate)
            if values.shape != (len(frame),):
                raise ValueError("covariate must name a column of X or give one value per row")
            label = "covariate" if name is None else str(name)
        rows = self._scored_rows(X, y, sample_weight, None, offsets, "actual_expected")
        binning = _covariate_bins(np.asarray(values)[rows.positions], n_bins)
        width = binning.n_groups
        counts = rows.counts
        mean = self._mean(rows.law)
        actual, weight, _ = grouped_ratio(
            counts * rows.response, counts, binning.codes, n_groups=width
        )
        _, expected, ratio = grouped_ratio(
            counts * rows.response, counts * mean, binning.codes, n_groups=width
        )
        variance = splice_variance(rows.law, self.threshold)
        semantics = self.weight_semantics
        with np.errstate(invalid="ignore", over="ignore"):
            if semantics == "frequency":
                total = np.bincount(binning.codes, weights=counts * variance, minlength=width)
                total_sd = np.sqrt(total)
            else:
                largest = np.zeros(width, dtype=np.float64)
                np.maximum.at(largest, binning.codes, counts)
                power = np.where(largest > 0.0, np.frexp(largest)[1] - 1, 0)
                scaled_counts = np.ldexp(counts, -power[binning.codes])
                scaled_var = np.bincount(
                    binning.codes,
                    weights=scaled_counts * scaled_counts * variance,
                    minlength=width,
                )
                total_sd = np.ldexp(np.sqrt(scaled_var), power)
            error = total_sd / np.abs(expected)
        return ActualExpected(
            covariate=str(label),
            edges=None if binning.edges is None else readonly(binning.edges),
            levels=binning.levels,
            centers=readonly(binning.centers),
            n=readonly(np.bincount(binning.codes, minlength=width).astype(np.int64)),
            weight=readonly(weight),
            actual=readonly(actual),
            expected=readonly(expected),
            ratio=readonly(ratio),
            ratio_se=readonly(error),
            variance_law="family",
            weight_semantics=semantics,
        )

    def explain(self, *args: Any, **kwargs: Any) -> Any:
        """Raise ``NotImplementedError``: a splice joins separate models; explain each piece."""
        raise NotImplementedError(
            "Splice has no explain() because it joins two or three models. Explain one piece "
            "instead: splice.body_.explain(rows, reference=...), splice.tail_ or, in the split "
            "method, splice.exceedance_."
        )

    def report(self, *args: Any, **kwargs: Any) -> Any:
        """Raise ``NotImplementedError``: report on each piece instead."""
        raise NotImplementedError(
            "Splice has no report() because it joins two or three models. Report on each piece: "
            "splice.body_.report(X, y), splice.tail_ or, in the split method, splice.exceedance_."
        )

    def compare(self, other: Any, X: FrameLike, y: ArrayLike, **kwargs: Any) -> Any:
        """Compare this splice's predictions with another model's on the same rows, paired.

        This is :func:`superglm.compare` with this splice as ``a``: below zero, the data
        prefer this splice. ``which="crps"`` or ``"log"`` compares the two laws row by row;
        the default compares the predicted means under a score for the mean.
        """
        from superglm.evaluation.paired import compare

        return compare(self, other, X, y, **kwargs)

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
            tables["exceedance"] = _exceedance_table(state.exceedance)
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
            self.weight_semantics,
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
            strictly increasing finite array of at least two amounts, the
            row has no valid predicted law (when ``y`` is ``None``; given ``y``
            its values are ``NaN``), an ``offsets`` key is unknown or missing,
            or a piece was refitted outside the splice.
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
                with np.errstate(over="ignore", under="ignore"):
                    out[rows] = np.exp(log_f)
            else:
                log_body = log_f - _log_window(family, 0.0, u, body[rows])
                with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
                    out[rows] = np.where(
                        mass[rows] > 0.0, np.exp(np.log(mass[rows]) + log_body), 0.0
                    )
        above = valid & in_tail & np.isfinite(y)
        if np.any(above):
            rows = np.flatnonzero(above)
            log_g = row_log_density(tail_family, y[rows] - u, tail[rows], positions=rows)
            log_q = _log_chance_above(law, u, self.method, rows)
            with np.errstate(over="ignore", under="ignore"):
                out[rows] = np.where(log_q == -np.inf, 0.0, np.exp(log_q + log_g))
        return out

    def _mean_excess(self, v: NDArray, law: tuple) -> NDArray:
        """``E[Y - v | Y > v]``: the tail's line from the threshold, a ratio of positive terms below."""
        family, _, body, tail, q, _, valid = law
        u = self.threshold
        scale, shape = tail.T
        out = np.full(len(q), np.nan)
        above = valid & (v >= u)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            out[above] = (scale[above] + shape[above] * (v[above] - u)) / (1.0 - shape[above])
        below = valid & (v < u)
        if np.any(below):
            # S(v) = 1 for v below 0, so e(v) = e(0) - v there.
            a_below = np.maximum(v[below], 0.0)
            log_mass = _log_window(family, a_below, u, body[below])
            survival, layer = _below_excess(u, a_below, law, below, log_mass=log_mass)
            with np.errstate(divide="ignore", invalid="ignore"):
                ex_below = layer / survival
            deep = survival < 1e-300
            if np.any(deep):
                below_idx = np.flatnonzero(below)
                deep_idx = below_idx[deep]
                sub_law = _law_rows(law, deep_idx)
                a_deep = a_below[deep]
                ls, lb, lt = _splice_log_window_parts(
                    sub_law,
                    u,
                    self.method,
                    a_deep,
                    np.inf,
                    log_body_window=log_mass[deep],
                )
                finite_deep = np.isfinite(ls)
                if np.any(finite_deep):
                    deep_pos = np.flatnonzero(deep)[finite_deep]
                    ex_below[deep_pos] = _below_mean_excess_deep(
                        u,
                        a_deep[finite_deep],
                        family,
                        body[deep_idx[finite_deep]],
                        tail[deep_idx[finite_deep]],
                        ls[finite_deep],
                        lb[finite_deep],
                        lt[finite_deep],
                    )
            out[below] = ex_below + np.maximum(-v[below], 0.0)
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
        if grid is None and not valid[0]:
            raise ValueError(
                f"{caller}: {LAWLESS_ROW}, so there is no range of amounts to draw; check "
                "the row's inputs and offsets."
            )
        if grid is None:
            p_low, p_high = LEVELS[kind]
            low = family.quantile_from_log_probability(
                np.log([p_low]) + _log_window(family, 0.0, u, body), body, u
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
