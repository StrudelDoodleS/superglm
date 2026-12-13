"""A fitted splice read as one family over stacked parameters, for the checks a SuperLSS feeds.

The residuals, calibration tables, threshold views and held-out bands read a fitted SuperLSS's
core: a family over each row's natural parameters, a predictor, and draws from its posterior
pushed to the rows. :class:`SplicedFit` is that core for a :class:`~superglm.Splice`. Each
row's parameters are the columns of the splice's own predicted law, ``theta = [body parameters
| tail scale | tail shape | q | body mass]``, where ``q = P(Y > u)`` and the body mass is
``1 - q``. :class:`SplicedLaw` reads them with the splice's own functions, so a check sees
exactly the law the splice answers with.

**Posterior.** The pieces are fitted separately, and with no censored row the splice's
log-likelihood splits into one block per piece with no parameter in common (Reynkens,
Verbelen, Beirlant and Antonio 2017, arXiv:1608.01566, sections 3.2 and 4.1; in the layer
method the body and the tail share no parameter either). The joint Laplace posterior at fixed
smoothing is then the product of the pieces' own, so one draw of the splice is one independent
draw per piece, each on its own stream of ``SeedSequence(seed).spawn(3)``: the body and the tail
through :func:`~superglm.distributional.posterior.posterior_draws`, and the exceedance model's
coefficients as its own replicates draw them, its linear predictor mapped through its own
inverse link. In the layer method ``q`` is ``1 - F_body(u)`` at the body's draw. A splice whose
pieces were edited draws around the edits, as an edited SuperLSS does.

Internal: the editor reads a splice through it; nothing here is exported.
"""

from __future__ import annotations

import hashlib
import threading
import weakref
from collections.abc import Generator, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm.distributional.families.generalized_gamma import GeneralizedGammaLSS
from superglm.distributional.families.generalized_pareto import GeneralizedParetoLSS
from superglm.distributional.family import ParameterSpec, ParameterSupport
from superglm.distributional.kernels.generalized_gamma import mean_exists
from superglm.distributional.offsets import prediction_offsets, sources_of
from superglm.distributional.posterior import (
    PosteriorDraws,
    _draw_provenance,
    _frame_designs,
    _resolved_chunk_rows,
    posterior_draws,
    posterior_parameters,
)
from superglm.distributional.splice import (
    _NON_UNIT_PRIOR_MESSAGE,
    Splice,
    _Body,
    _law_quantile,
    _log_window,
    _revision,
    _window_probability,
)
from superglm.distributional.splice_scores import splice_variance
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
    WeightContract,
)

_UNIT_INTERVAL = ParameterSupport(lower=0.0, upper=1.0, lower_inclusive=True, upper_inclusive=True)


def piece_seeds(seed: int) -> tuple[int, int, int]:
    """The body's, the tail's and the exceedance model's seeds for one draw of a splice: the
    first word of each of three independent streams of ``SeedSequence(seed)``."""
    children = np.random.SeedSequence(int(seed)).spawn(3)
    body, tail, exceedance = (int(child.generate_state(1)[0]) for child in children)
    return body, tail, exceedance


def piece_offsets(
    offsets: Mapping[str, ArrayLike] | None, piece: str, positions: NDArray[np.intp]
) -> dict[str, NDArray] | None:
    """The array offsets the splice's ``offsets`` give ``piece``, on ``positions``."""
    found = {
        key.partition(".")[2]: np.asarray(value)[positions]
        for key, value in (offsets or {}).items()
        if key.startswith(f"{piece}.") and not isinstance(value, str)
    }
    return found or None


def layer_chance(family: Any, u: float, theta: NDArray) -> NDArray:
    """``q = 1 - F_body(u)`` at each row of body parameters ``theta``, from the body's tail-safe
    window: the layer method's chance above."""
    return _probability(family.log_window_probability(np.full(len(theta), u), np.inf, theta))


def _probability(log_probability: NDArray) -> NDArray[np.float64]:
    """A probability from its log, a log rounded above zero read as zero: a probability lies in
    ``[0, 1]`` before anything reads it."""
    with np.errstate(under="ignore"):
        return np.exp(np.minimum(log_probability, 0.0))


def _log1mexp(d: NDArray) -> NDArray[np.float64]:
    """``log(1 - exp(-d))`` for ``d >= 0``: ``log(-expm1(-d))`` up to ``log 2``, where
    ``1 - exp(-d)`` would cancel, ``log1p(-exp(-d))`` beyond, where ``expm1`` would round to
    ``-1`` (Maechler, *Accurately Computing log(1 - exp(-|a|))*, Rmpfr vignette, 2012)."""
    with np.errstate(divide="ignore", under="ignore"):
        return np.where(d <= np.log(2.0), np.log(-np.expm1(-d)), np.log1p(-np.exp(-d)))


def _log_excess_window(
    family: GeneralizedParetoLSS, start: NDArray, width: NDArray, tail: NDArray
) -> NDArray[np.float64]:
    """``log P(start < Z <= start + width)`` of each row's generalized Pareto excess ``Z``.

    The window is read from its start and its width, never from two translated ends, whose
    roundings can erase or double a width far below the start's spacing. With
    ``S(z) = (1 + xi z / sigma)^(-1/xi)``,
    ``log S(start) - log S(start + width) = d = log1p(xi r) / xi``, ``r = width / (sigma + xi
    start)``, the scale at the start, so the log window is ``log S(start) + log(1 - e^-d)``.
    ``d`` is read as ``r log1p(v) / v``, ``v = xi r``, with its limit ``r (1 - v / 2)`` where
    ``v`` is too small to divide by, the exponential excess's ``width / sigma`` at ``xi = 0``;
    an open window has ``d = inf``. ``log S(start)`` is the family's own upper window.
    """
    scale, shape = tail.T
    log_start = family.log_window_probability(start, np.inf, tail)
    with np.errstate(over="ignore", invalid="ignore"):
        r = width / (scale + shape * start)
        v = shape * r
        small = np.abs(v) < 1e-8
        safe = np.where(small, 1.0, v)
        d = r * np.where(small, 1.0 - 0.5 * v, np.log1p(safe) / safe)
    # An open window, or a width so far beyond the start's scale that ``r`` overflows, holds
    # the whole tail above the start: ``e^-d`` is 0 well before ``r`` reaches the overflow.
    d[(width == np.inf) | np.isinf(r)] = np.inf
    return np.where(log_start == -np.inf, -np.inf, log_start + _log1mexp(d))


def exceedance_chances(
    model: Any,
    frame: EagerFrame,
    offset: NDArray | None,
    selected: Any,
    delta: NDArray,
    *,
    warn: bool = True,
) -> tuple[NDArray, NDArray]:
    """Each draw's chance above the threshold on ``frame``'s rows, and its complement.

    ``delta`` holds the exceedance model's coefficient draws less their fitted values
    (:func:`superglm.inference.checks._coefficient_deltas` on its ``selected`` columns). Each
    shifts the model's unclipped linear predictor, which its own inverse link maps to the chance
    as its replicates read it (:func:`superglm.inference.checks._replicate_mean`). The
    complement is formed in the predictor where the model's binomial link reads its tail rows
    there, as :meth:`~superglm.SuperGLM.predict` forms it, so a chance that rounds to 1 keeps
    the body's mass.
    """
    from superglm._family_link import pair_of
    from superglm.inference.checks import _delta_shifts, _replicate_mean
    from superglm.links import interior_eta, outside_eta_domain
    from superglm.model.base import predict_eta_raw_exact
    from superglm.offset_input import offset_frame
    from superglm.solvers.clip_rows import tail_complement

    shifts = _delta_shifts(model, offset_frame(model, frame, offset), selected, delta)
    eta = predict_eta_raw_exact(model, frame, offset, warn=warn) + shifts
    q = _replicate_mean(model._distribution, model._link, eta)
    if pair_of(model._distribution, model._link).tail_rows:
        outside = outside_eta_domain(model._link)
        missing = None if outside is None else outside(eta)
        if missing is not None and np.any(missing):
            comp = np.array(
                tail_complement(model._link, np.where(missing, interior_eta(model._link), eta)),
                dtype=np.float64,
                copy=True,
            )
            comp[missing] = np.nan
            return q, comp
        return q, tail_complement(model._link, eta)
    return q, 1.0 - q


def _has_law(family: Any, body: NDArray) -> NDArray[np.bool_]:
    """Rows whose body parameters give a law, as :meth:`Splice._law` reads them: finite, and
    for a mean-form generalized gamma body a mean that exists."""
    finite = np.all(np.isfinite(body), axis=1)
    if isinstance(family, GeneralizedGammaLSS):
        finite[finite] = mean_exists(body[finite, 1], body[finite, 2])
    return finite


def _stacked(law: tuple) -> NDArray[np.float64]:
    """The predicted law ``(family, tail family, body, tail, q, mass, valid)`` as one matrix."""
    _, _, body, tail, q, mass, _ = law
    return np.column_stack([body, tail, q, mass]).astype(np.float64, copy=False)


def _spec(name: str, piece: ParameterSpec, label: str) -> ParameterSpec:
    return ParameterSpec(
        name=name,
        default_link="identity",
        role=piece.role,
        support=piece.support,
        label=f"{label} {piece.label or piece.name}",
        description=piece.description,
    )


class SplicedLaw:
    """A splice's law as a family over each row's stacked parameters ``theta``.

    ``theta`` is ``[body parameters | tail scale | tail shape | q | body mass]``, the columns of
    :meth:`Splice._law`. Each method rebuilds the law from them and reads it with the splice's
    own function: :func:`~superglm.distributional.splice._window_probability` for ``cdf``,
    ``_law_quantile``, :meth:`Splice._mean` and ``splice_variance``. Windows and the upper tail
    add each piece's own window in log space. The law is continuous, so it declares no atom.
    """

    default_prediction_name = "mean"

    def __init__(self, splice: Splice) -> None:
        state = splice._current()
        self._splice = splice
        self.threshold = splice.threshold
        self.method = splice.method
        self.body = cast(_Body, state.body._require_fitted().family)
        self.tail = cast(GeneralizedParetoLSS, state.tail._require_fitted().family)
        self._width = len(self.body.parameters)
        self._held_norm: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
        tail_scale, tail_shape = self.tail.parameters
        self.parameters = (
            *(_spec(f"body_{spec.name}", spec, "Body") for spec in self.body.parameters),
            _spec("tail_scale", tail_scale, "Tail"),
            _spec("tail_shape", tail_shape, "Tail"),
            ParameterSpec("chance_above", "identity", "probability", _UNIT_INTERVAL),
            ParameterSpec("body_mass", "identity", "probability", _UNIT_INTERVAL),
        )

    def law(self, theta: ArrayLike) -> tuple:
        """The predicted law ``(family, tail family, body, tail, q, mass, valid)`` of each row
        of ``theta``, valid where :meth:`Splice._law` finds it valid."""
        values = np.asarray(theta, dtype=np.float64)
        k = self._width
        body, tail = values[:, :k], values[:, k : k + 2]
        q, mass = values[:, k + 2], values[:, k + 3]
        finite = _has_law(self.body, body) & np.all(np.isfinite(tail), axis=1)
        valid = (q >= 0.0) & (q <= 1.0) & finite
        return self.body, self.tail, body, tail, q, mass, valid

    def cdf(self, y: ArrayLike, theta: NDArray) -> NDArray:
        """``P(Y <= y)`` per row."""
        law = self.law(theta)
        return _window_probability(self.threshold, _per_row(y, law), False, law)

    def quantile(self, p: ArrayLike, theta: NDArray) -> NDArray:
        """Each row's ``p``-quantile, ``p`` strictly inside ``(0, 1)``."""
        law = self.law(theta)
        return _law_quantile(self.threshold, _per_row(p, law), law, self._log_norm(theta, law))

    def _log_norm(self, theta: ArrayLike, law: tuple) -> NDArray[np.float64]:
        """Each valid row's log body window from 0 to the threshold, NaN elsewhere.

        A redraw asks the quantile of one ``theta`` many times, so this law keeps the last
        ``theta``'s windows (owner: this law; held until another ``theta`` is asked, compared
        by value, so a ``theta`` changed in place is read again).
        """
        values = np.asarray(theta, dtype=np.float64)
        held = self._held_norm
        if held is not None and held[0].shape == values.shape and np.array_equal(held[0], values):
            return held[1]
        family, _, body, _, _, _, valid = law
        log_norm = np.full(len(valid), np.nan)
        log_norm[valid] = _log_window(family, 0.0, self.threshold, body[valid])
        self._held_norm = (values.copy(), log_norm)
        return log_norm

    def default_prediction(self, theta: NDArray) -> NDArray:
        """Each row's mean."""
        return self._splice._mean(self.law(theta))

    def variance(self, theta: NDArray) -> NDArray:
        """Each row's variance, infinite where the tail's shape reaches 1/2."""
        return splice_variance(self.law(theta), self.threshold)

    def log_window_probability(
        self,
        lower: ArrayLike,
        upper: ArrayLike,
        theta: NDArray,
        weights: NDArray | None = None,
    ) -> NDArray[np.float64]:
        """``log P(lower < Y <= upper)`` per row, each piece's part from that piece's own window.

        The window splits at the threshold ``u``. Below it the body's part is the body's own
        window ``P_body(lower < Y <= min(upper, u))``, scaled in the split method by
        ``mass / P_body(0 < Y <= u)`` and taken whole in the layer method, whose body below
        ``u`` is the whole body's. Above it the tail's part is ``q`` times the excess law's
        window from ``max(lower, u) - u`` of width ``upper - max(lower, u)``, both taken in the
        original amounts (:func:`_log_excess_window`), the layer method's ``log q`` being the
        body's log survival at ``u`` from the body's parameters. The parts add in log space, so
        a window narrower than its ends' survivals can tell apart keeps its mass, and a
        survival beyond float64's range keeps its log. Every value is at most zero, a sum
        rounded above it read as zero, and the whole support is zero exactly. A splice's rows
        carry counts, never prior weights, so ``weights`` must be ``None``.
        """
        if weights is not None:
            raise ValueError(
                "a splice has no prior-weighted row law (rows carry counts or case weights, "
                "not prior weights); pass weights=None for the unit row law"
            )
        law = self.law(theta)
        family, tail_family, body, tail, q, mass, valid = law
        u = self.threshold
        low, high = _per_row(lower, law), _per_row(upper, law)
        body_low, body_high = np.maximum(low, 0.0), np.minimum(high, u)
        log_body = np.full(len(q), -np.inf)
        rows = valid & (body_low < body_high)
        if np.any(rows):
            log_body[rows] = _log_window(family, body_low[rows], body_high[rows], body[rows])
            if self.method == "split":
                share = log_body[rows] - _log_window(family, 0.0, u, body[rows])
                with np.errstate(divide="ignore"):
                    log_body[rows] = np.log(mass[rows]) + np.minimum(share, 0.0)
        log_tail = np.full(len(q), -np.inf)
        rows = valid & (np.maximum(low, u) < high)
        if np.any(rows):
            if self.method == "split":
                with np.errstate(divide="ignore"):
                    log_q = np.log(q[rows])
            else:
                log_q = _log_window(family, u, np.inf, body[rows])
            start = np.maximum(low[rows], u)
            excess = _log_excess_window(tail_family, start - u, high[rows] - start, tail[rows])
            log_tail[rows] = log_q + excess
        out = np.where(valid, np.minimum(np.logaddexp(log_body, log_tail), 0.0), np.nan)
        out[valid & (low <= 0.0) & (high == np.inf)] = 0.0
        return out

    def bind_likelihood(self, y: Any, weights: ResolvedLikelihoodWeights, observation: Any) -> Any:
        """Check weight contract compatibility for check-code callers (unit prior, frequency, or case)."""
        if weights.provenance.contract.semantics == "prior" and not weights.provenance.all_unit:
            raise UnsupportedLikelihoodContractError(_NON_UNIT_PRIOR_MESSAGE)
        return _SplicedPlan(weights=weights, observation=observation)

    def to_config(self) -> dict[str, object]:
        """The splice's threshold, method and piece families."""
        return {
            "family": "Splice",
            "threshold": self.threshold,
            "method": self.method,
            "body": self.body.to_config(),
            "tail": self.tail.to_config(),
        }


def _per_row(values: ArrayLike, law: tuple) -> NDArray[np.float64]:
    """``values``, a scalar or one per row, as one float per row of ``law``."""
    n = len(law[4])
    return np.array(np.broadcast_to(np.asarray(values, dtype=np.float64), (n,)))


@dataclass(frozen=True)
class _OffsetKey:
    """A stand-in predictor for one ``offsets`` key the splice accepts, declaring what
    :func:`~superglm.distributional.offsets.prediction_offsets` must check of it: one array
    source where the splice needs new-row values, the key's column sources where it reads only
    columns (so a replacement is refused, as the splice refuses it), else nothing."""

    name: str
    offset: tuple | None


#: Where an array source stands in a template: its values are never read.
_ARRAY_SOURCE = np.zeros(0)


@dataclass(frozen=True)
class _SplicedPlan:
    """Minimal bound plan returned by :meth:`SplicedLaw.bind_likelihood` for row checks."""

    weights: ResolvedLikelihoodWeights
    observation: Any


class _SplicedState(NamedTuple):
    """What the check code reads of a fitted model's ``fit_state``. A splice's rows are counts,
    and v1 opens no bounded splice, so it has no truncated or censored row; its split body is
    truncated, but that is the body's own fit, never the splice's."""

    weight_contract: WeightContract
    truncated_row_count: int
    censored_row_count: int
    predictor_templates: tuple[_OffsetKey, ...]
    hand_edit: None = None


class _SplicedLayout(NamedTuple):
    """The stacked parameters, and the coordinates of a draw of the splice."""

    predictors: tuple[ParameterSpec, ...]
    coefficient_names: tuple[str, ...]


class _SplicedDesigns(NamedTuple):
    """The body's and the tail's prediction designs on a frame's rows (``_frame_designs``)."""

    body: list
    tail: list


def _templates(splice: Splice, state: Any) -> tuple[tuple[_OffsetKey, ...], frozenset[str]]:
    """A stand-in per ``offsets`` key the splice accepts, and the keys it reads from columns
    alone."""
    declared = [(f"body.{p.name}", p) for p in state.body.predictors_]
    declared += [(f"tail.{p.name}", p) for p in state.tail.predictors_]
    if state.exceedance is not None:
        declared.append(("exceedance", splice._config.exceedance_offset))
    templates, columns_only = [], set()
    for key, predictor in declared:
        sources = sources_of(predictor)
        columns = tuple(source for source in sources if isinstance(source, str))
        if len(columns) != len(sources):
            templates.append(_OffsetKey(key, (_ARRAY_SOURCE,)))
        else:
            templates.append(_OffsetKey(key, columns or None))
            if columns:
                columns_only.add(key)
    return tuple(templates), frozenset(columns_only)


#: One reading per published fit while anything holds it: identity-keyed caches see one core.
_READINGS: weakref.WeakValueDictionary[int, SplicedFit] = weakref.WeakValueDictionary()
_READINGS_LOCK = threading.Lock()


class SplicedFit:
    """A fitted splice as the fitted core the check code reads from a SuperLSS.

    It answers ``family`` (:class:`SplicedLaw`), ``fit_state`` (its splice's weight contract, no bounded
    row, a stand-in predictor per ``offsets`` key), ``layout``, ``predict_eta`` and
    ``_predict_eta_resolved`` (the stacked parameters), ``parameters_from_eta`` (the identity),
    ``prediction_coefficients`` (the pieces' own, concatenated) and ``signature()``. Read one with
    :meth:`of`, which gives the same object for one published fit while anything holds it.
    :func:`~superglm.distributional.posterior.posterior_draws`,
    :func:`~superglm.distributional.posterior.posterior_parameters` and
    :func:`~superglm.evaluation._law.row_law` read it as the splice.
    """

    def __init__(self, splice: Splice, state: Any) -> None:
        from superglm.inference.checks import _drawn_columns

        self._splice = splice
        self._state = state
        self.family = SplicedLaw(splice)
        self._body = state.body._require_fitted()
        self._tail = state.tail._require_fitted()
        self.exceedance = state.exceedance
        templates, self._columns_only = _templates(splice, state)
        self.fit_state = _SplicedState(WeightContract(splice.weight_semantics), 0, 0, templates)
        names = [f"body.{name}" for name in self._body.layout.coefficient_names]
        names += [f"tail.{name}" for name in self._tail.layout.coefficient_names]
        pieces = [self._body.prediction_coefficients, self._tail.prediction_coefficients]
        provenance = [
            f"{role}={identifier}@{revision}"
            for role, (identifier, revision) in (
                ("body", _draw_provenance(self._body)),
                ("tail", _draw_provenance(self._tail)),
            )
        ]
        self._selected = None
        if self.exceedance is not None:
            self._selected = _drawn_columns(self.exceedance)
            result = self.exceedance.result
            names.append("exceedance.(intercept)")
            names += [f"exceedance.column[{int(j)}]" for j in self._selected]
            beta = np.asarray(result.beta, dtype=np.float64)
            own = np.r_[float(result.intercept), beta[np.asarray(self._selected, np.intp)]]
            pieces.append(own)
            digest = hashlib.sha256(np.ascontiguousarray(own).tobytes()).hexdigest()[:16]
            provenance.append(f"exceedance={digest}@{_revision(self.exceedance)}")
        self.layout = _SplicedLayout(self.family.parameters, tuple(names))
        self.prediction_coefficients = np.concatenate(pieces).astype(np.float64)
        self.prediction_coefficients.setflags(write=False)
        # Draws are stamped with every piece's fit and revision, an edit through its
        # coefficients, so draws of another fit or edit are refused.
        self._provenance = ("splice(" + ";".join(provenance) + ")", 1)

    @classmethod
    def of(cls, splice: Splice) -> SplicedFit:
        """The reading of ``splice``'s published fit; refused as the splice's answers refuse it
        when a piece was refitted outside the splice."""
        if not isinstance(splice, Splice):
            raise TypeError(f"SplicedFit reads a fitted Splice; got {type(splice).__name__}.")
        state = splice._current()
        with _READINGS_LOCK:
            found = _READINGS.get(id(state))
            if found is not None and found._state is state:
                return found
            reading = cls(splice, state)
            _READINGS[id(state)] = reading
            return reading

    @property
    def splice(self) -> Splice:
        """The splice, while it still publishes the fit this reading was taken of."""
        return self._live()

    def _live(self) -> Splice:
        """The splice, refused once it publishes another fit, and, as the splice's own answers
        refuse it, once a piece was refitted outside it. Every answer of the reading reads the
        splice here first, so draws and predictions never mix pieces of two fits."""
        if self._splice._current() is not self._state:
            raise ValueError(
                "The splice was refitted after this reading of it was taken; read it again "
                "with SplicedFit.of(splice)."
            )
        return self._splice

    # -- the predictor --------------------------------------------------------------------- #

    def predict_eta(
        self, X: FrameLike | EagerFrame, *, offsets: Mapping[str, ArrayLike] | None = None
    ) -> NDArray[np.float64]:
        """Each row's stacked parameters, ``offsets`` keyed as the splice's answers take them."""
        return _stacked(self.splice._law(as_eager_frame(X).native, offsets))

    def _predict_parameters_resolved(
        self, frame: EagerFrame, offsets: Mapping[str, ArrayLike] | None
    ) -> NDArray[np.float64]:
        resolved = {} if offsets is None else offsets
        return self._predict_eta_resolved(self.prediction_coefficients, frame, resolved)

    def _predict_eta_resolved(
        self, coefficients: NDArray, frame: EagerFrame, resolved: Mapping[str, NDArray]
    ) -> NDArray[np.float64]:
        """The stacked parameters from ``resolved`` offsets, as ``prediction_offsets`` resolves
        them on :attr:`fit_state`'s stand-ins: each key's new-row values, which the splice adds
        to the columns it reads itself. A key read from columns alone is the splice's to read."""
        offsets = {key: value for key, value in resolved.items() if key not in self._columns_only}
        return self.predict_eta(frame, offsets=offsets)

    def parameters_from_eta(self, eta: ArrayLike) -> NDArray[np.float64]:
        """The stacked parameters are the predictor."""
        return np.asarray(eta, dtype=np.float64)

    def signature(self) -> tuple[Any, ...]:
        """What the checks read from this fit, for a cache keyed on it: the law's threshold,
        method and piece families, every piece's fit, revision and edit, and the coefficients.
        A refit of any piece is a new fit, so it changes the signature."""
        self._live()
        coefficients = self.prediction_coefficients.tobytes()
        return (repr(self.family.to_config()), self._provenance, coefficients)

    # -- the posterior --------------------------------------------------------------------- #

    def posterior_draws(self, n_draws: int, *, covariance: str, seed: int) -> PosteriorDraws:
        """One draw of the splice per row: the body's, the tail's and the exceedance model's
        coefficients, each from its own posterior at fixed smoothing on its own stream of
        ``seed`` (:func:`piece_seeds`); the exceedance model's less their fitted values."""
        from superglm.inference.checks import _coefficient_deltas

        self._live()
        if covariance != "fixed":
            raise ValueError(
                "A splice's posterior draws hold each piece's smoothing at its fitted values; "
                "pass covariance='fixed'."
            )
        body_seed, tail_seed, exceedance_seed = piece_seeds(seed)
        blocks = [
            posterior_draws(self._body, n_draws, seed=body_seed).coefficients,
            posterior_draws(self._tail, n_draws, seed=tail_seed).coefficients,
        ]
        if self.exceedance is not None:
            rng = np.random.default_rng(exceedance_seed)
            blocks.append(_coefficient_deltas(self.exceedance, self._selected, len(blocks[0]), rng))
        return PosteriorDraws(
            coefficients=np.hstack(blocks),
            covariance_kind="fixed",
            seed=int(seed),
            coefficient_names=self.layout.coefficient_names,
            provenance=self._provenance,
        )

    def frame_designs(self, X: FrameLike | EagerFrame) -> _SplicedDesigns:
        """The body's and the tail's prediction designs on ``X``'s rows, for
        :meth:`posterior_parameters`' ``designs``."""
        self._live()
        return _SplicedDesigns(_frame_designs(self._body, X), _frame_designs(self._tail, X))

    def posterior_parameters(
        self,
        X: FrameLike | EagerFrame,
        draws: PosteriorDraws,
        *,
        offsets: Mapping[str, ArrayLike] | None = None,
        chunk_rows: int | None = None,
        name_levels: bool = True,
        shift: NDArray | None = None,
        designs: _SplicedDesigns | None = None,
    ) -> Generator[tuple[slice, NDArray[np.float64]], None, None]:
        """Yield ``(rows, theta)`` blocks of shape ``(draws, rows, parameters)``, each draw's
        stacked parameters on a span of ``X``'s rows.

        The body's and the tail's draws are pushed by their own
        :func:`~superglm.distributional.posterior.posterior_parameters`, a cell without a value
        NaN, on the same spans of ``chunk_rows`` rows; the exceedance model's shift its linear
        predictor (:func:`exceedance_chances`). In the layer method ``q`` and the body's mass
        are the body draw's own (:func:`layer_chance`). A splice's draws centre on its pieces'
        own coefficients, edits included, so they take no ``shift``.
        """
        splice = self.splice
        if not isinstance(draws, PosteriorDraws):
            raise TypeError("draws must be a PosteriorDraws")
        if draws.coefficient_names != self.layout.coefficient_names:
            raise ValueError("draw coefficient names do not match the fitted layout")
        if draws.provenance is not None and draws.provenance != self._provenance:
            raise ValueError("posterior draws belong to a different fit or revision")
        if shift is not None:
            raise ValueError(
                "A splice's draws centre on its pieces' own coefficients, edits included, so "
                "they take no shift; draw from the edited splice's own reading."
            )
        frame = as_eager_frame(X)
        n, count, k = len(frame), draws.n_draws, len(self.layout.predictors)
        # The stand-ins refuse an unknown key, a missing array and a replacement of columns.
        prediction_offsets(self.fit_state.predictor_templates, frame, offsets)
        supplied = dict(offsets or {})
        rows = max(
            n
            if designs is not None
            else _resolved_chunk_rows(chunk_rows, n_draws=count, n_parameters=k),
            1,
        )
        start = 0
        streams = []
        for role, fit in (("body", self._body), ("tail", self._tail)):
            names = tuple(fit.layout.coefficient_names)
            piece = PosteriorDraws(
                coefficients=draws.coefficients[:, start : start + len(names)],
                covariance_kind="fixed",
                seed=draws.seed,
                coefficient_names=names,
                provenance=_draw_provenance(fit),
            )
            start += len(names)
            own = {
                key.partition(".")[2]: value
                for key, value in supplied.items()
                if key.startswith(f"{role}.")
            }
            streams.append(
                posterior_parameters(
                    fit,
                    frame,
                    piece,
                    offsets=cast(Mapping[str, NDArray], own) or None,
                    chunk_rows=rows,
                    name_levels=name_levels,
                    designs=None if designs is None else getattr(designs, role),
                )
            )
        delta = draws.coefficients[:, start:]
        offset = None
        if self.exceedance is not None:
            offset = splice._exceedance_offset(frame, supplied)
            if name_levels:
                from superglm.model.base import predict_eta_raw_exact

                # One whole-frame prediction gives the notices a prediction would.
                predict_eta_raw_exact(self.exceedance, frame, offset)
        width = self.family._width
        blocks = len(range(0, n, rows))
        for (span, body), (tail_span, tail) in self._while_live(zip(*streams, strict=True), blocks):
            if span != tail_span:
                raise RuntimeError("the body's and the tail's draws cover different rows")
            block = np.empty((*body.shape[:2], k), dtype=np.float64)
            block[..., :width] = body
            block[..., width : width + 2] = tail
            if self.exceedance is not None:
                part = frame
                if span.stop - span.start != n:
                    part = as_eager_frame(frame.take_rows(np.arange(span.start, span.stop)))
                kept = None if offset is None else offset[span]
                q, mass = exceedance_chances(
                    self.exceedance, part, kept, self._selected, delta, warn=False
                )
            else:
                q, mass = self._layer_chances(body.reshape(-1, width))
            block[..., width + 2] = np.reshape(q, body.shape[:2])
            block[..., width + 3] = np.reshape(mass, body.shape[:2])
            yield span, block

    def _while_live(self, blocks: Iterator[Any], total: int) -> Generator[Any, None, None]:
        """The ``total`` blocks of ``blocks``, each read only after the splice is checked still
        to publish this reading's fit with every piece unrefitted: a stream suspended between
        blocks while a piece is refitted refuses its next block rather than push old draws
        through the new piece. After the last block the stream ends without a check, since it
        reads no piece again."""
        for _ in range(total):
            self._live()
            found = next(blocks, None)
            if found is None:
                return
            yield found

    def _layer_chances(self, body: NDArray) -> tuple[NDArray, NDArray]:
        """The layer method's ``q`` and body mass ``F_body(u)`` at each row of body parameters,
        as :meth:`Splice._law` forms them; NaN where they give no law."""
        family, u = self.family.body, self.family.threshold
        q, mass = np.full(len(body), np.nan), np.full(len(body), np.nan)
        has = _has_law(family, body)
        q[has] = layer_chance(family, u, body[has])
        ends = np.full(int(has.sum()), u)
        mass[has] = _probability(
            family.log_window_probability(np.zeros(len(ends)), ends, body[has])
        )
        return q, mass


__all__ = [
    "SplicedFit",
    "SplicedLaw",
    "exceedance_chances",
    "layer_chance",
    "piece_offsets",
    "piece_seeds",
]
