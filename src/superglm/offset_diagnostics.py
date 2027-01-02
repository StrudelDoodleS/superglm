"""Check a fitted model's offset: actual over expected by offset band, and its free slope.

An offset is a regressor whose coefficient is fixed at 1 (CAS Monograph 5,
Goldburd, Khare, Tevet and Guller, section 2.6). Checking it tests that one
restriction. :func:`offset_check` reads it two ways on the rows it is given:

* **Bands.** Rows cut into equal-weight bands of the offset, tied offsets kept
  in one band (``superglm._utils.score_bins``), or by explicit ``edges=``, or
  one band per level of a discrete source. Each band reports actual
  ``sum w y`` over expected ``sum w mu_hat`` (CAS Monograph 5, sections 6.3.2
  and 7.1) with an interval held for the whole graph by Bonferroni over the
  bands: exact Poisson limits (Garwood 1936) for a Poisson GLM or ``PoissonLS``, exact
  binomial limits (Clopper and Pearson 1934) in low-variance binomial GLM bands, and
  otherwise ``ratio -/+ z se`` from the fitted law (using a gamma approximation after
  Fay and Feuer 1997 for non-negative ``SuperLSS`` families).
* **Free slope.** The recalibration of Cox (1958, *Biometrika* 45, 562-565)
  taken along the offset: with each row's fitted linear predictor held, fit
  ``eta = eta_hat + a + gamma * offset`` by the model's own family, link and
  weights, and report the slope ``1 + gamma`` with an HC0 sandwich standard
  error (the robust variance of Boos 1992, *Am. Stat.* 46(4), 327-333), since
  counts are commonly overdispersed. For a SuperLSS the same two-parameter
  fit runs on one parameter's predictor, maximising the family likelihood
  with the other parameters held.

On held-out rows nothing else is estimated, so the slope's Wald test is the
recalibration test. On the rows the model was fitted on, the other terms have
already absorbed part of any departure: the estimate is pulled toward 1 and
the test is conservative (the payload's note says so).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import scipy.spatial  # noqa: F401  (scipy.stats enters scipy.spatial; see tests/test_import_compat.py)
from numpy.typing import NDArray
from scipy import stats

from superglm._frame import as_eager_frame
from superglm._roundoff import newton_step_within_noise
from superglm._utils import score_bins
from superglm.diagnostics.separation import _one_slope, response_boundaries
from superglm.stats._check_scores import ae_interval
from superglm.stats.intervals import garwood_interval

if TYPE_CHECKING:
    from superglm.distributional.observation import BoundPair, CensoredRows

#: Bands a check cuts the offset into by default.
DEFAULT_BANDS = 10
#: The export's rules for a source column: per-unit to this relative tolerance,
#: or one offset value per level up to this many levels.
_SOURCE_RTOL = 1e-10
_SOURCE_LEVELS = 20
#: Newton steps the two-parameter recalibration may take.
_MAX_NEWTON_STEPS = 100
#: Halvings of a recalibration step before it is given up.
_MAX_HALVINGS = 30
#: An offset whose rows spread over no more than this many unit roundoffs of its
#: size is one value rounded more than one way: it has no slope to read.
_CONSTANT_ROUNDOFFS = 8
_U = np.finfo(np.float64).eps / 2

FITTED_ROWS_NOTE = (
    "On the rows the model was fitted on, other terms have absorbed part of this; "
    "read it on held-out rows"
)
CONSTANT_OFFSET_NOTE = "Every row carries the same offset, so its slope cannot be read"
NO_EVENTS_NOTE = (
    "These rows have no events (every response is 0), so the recalibration's level has no "
    "finite estimate and the free slope is not read"
)
NO_ESTIMATE_NOTE = (
    "The recalibration has no finite estimate on these rows: the offset separates boundary "
    "responses (such as all zeros or all ones) at one end of its range, or the fit did not "
    f"settle in {_MAX_NEWTON_STEPS} steps, so the free slope is not read"
)
LINE_SEARCH_NOTE = (
    "The recalibration could not find a valid step that increased the likelihood "
    "on these rows (the line search failed), so the free slope is not read"
)
NO_START_NOTE = (
    "Neither the model's own prediction nor the level read from actual over expected gives "
    "every row a likelihood (a mean outside what the family allows under its link, or one too "
    "far in a tail for float64), so the recalibration has no valid start and the free slope "
    "is not read"
)
#: ``_ascend``'s answers when no valid start or step exists.
_NO_START = object()
_LINE_SEARCH_FAILED = object()
FISHER_BREAD_NOTE = (
    "This family and link declare no observed curvature, so the slope's standard error "
    "reads the expected information"
)

Relation = Literal["per_unit", "discrete"]
Interval = Literal["garwood", "binomial_or_normal", "normal"]


@dataclass(frozen=True)
class OffsetCheck:
    """Actual over expected by offset band, and the offset's free slope.

    ``bands`` has one row per filled band, in increasing offset: ``o_lo`` and
    ``o_hi`` (the band's offset range), ``source_lo`` and ``source_hi`` (the
    same in source units, or the level for a discrete source; NaN without a
    source), ``rows``, ``weight``, ``actual`` (``sum w y``), ``expected``
    (``sum w mu_hat``), ``ratio``, ``lower`` and ``upper`` (the interval) and
    ``outside`` (whether it excludes 1).

    ``interval`` names how the limits were computed: ``"garwood"`` (exact Poisson),
    ``"binomial_or_normal"`` (binomial GLM: exact Clopper–Pearson 1934 limits where
    band variance is below 30, normal otherwise) or ``"normal"`` (``ratio -/+ z se``
    from the fitted law, or a gamma approximation for non-negative ``SuperLSS`` families). ``band_level`` is
    each band's two-sided level, ``alpha`` over the number of bands, so the
    whole graph keeps every band inside with probability at least
    ``1 - alpha`` when the offset is right.

    ``slope`` is ``1 + gamma`` from the recalibration
    ``eta = eta_hat + a + gamma * offset``, ``slope_se`` its HC0 sandwich
    standard error, ``z = gamma / slope_se`` and ``level_shift`` is ``a``.
    They are NaN, with a note saying why, when every row carries the same
    offset, the recalibration has no valid start, its line search fails, or it
    has no finite estimate (rows with no events, or responses the offset
    separates). ``rows_fitted`` says
    the rows are the ones the model was fitted on, which turns on the note
    that the slope is attenuated there.
    """

    parameter: str | None
    source: str | None
    relation: Relation | None
    bands: pd.DataFrame
    interval: Interval
    band_level: float
    alpha: float
    slope: float
    slope_se: float
    z: float
    level_shift: float
    rows_fitted: bool
    weight_semantics: str
    n_rows: int
    notes: tuple[str, ...]
    kind: str = "offset_check"
    schema_version: int = 1

    @property
    def n_bands(self) -> int:
        """How many filled bands the rows were cut into."""
        return len(self.bands)

    @property
    def n_outside(self) -> int:
        """How many bands' intervals exclude 1."""
        return int(self.bands["outside"].sum())

    @property
    def headline(self) -> str:
        """The check in one line: bands outside, then the free slope."""
        slope = (
            "free slope not read"
            if not math.isfinite(self.slope)
            else f"free slope {self.slope:.2f} ± {self.slope_se:.2f} (fixed at 1)"
        )
        return f"{self.n_outside} of {self.n_bands} bands outside; {slope}"

    def to_json(self) -> dict[str, Any]:
        """A JSON-clean dict: lists for the band columns, None for NaN."""
        bands = {
            column: [_json_value(value) for value in self.bands[column].tolist()]
            for column in self.bands.columns
        }
        return {
            "kind": self.kind,
            "schema_version": int(self.schema_version),
            "parameter": self.parameter,
            "source": self.source,
            "relation": self.relation,
            "bands": bands,
            "interval": self.interval,
            "band_level": _json_value(self.band_level),
            "alpha": _json_value(self.alpha),
            "slope": _json_value(self.slope),
            "slope_se": _json_value(self.slope_se),
            "z": _json_value(self.z),
            "level_shift": _json_value(self.level_shift),
            "rows_fitted": bool(self.rows_fitted),
            "weight_semantics": self.weight_semantics,
            "n_rows": int(self.n_rows),
            "n_outside": self.n_outside,
            "notes": list(self.notes),
        }


def _json_value(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return None if value is None else str(value)


# --------------------------------------------------------------------------- #
# Bands
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Source:
    name: str
    relation: Relation
    values: NDArray


def _source_relation(offset: NDArray, frame, offset_source, weights: NDArray) -> _Source:
    """The named source and the relation the export's rule finds between it and the offset."""
    from superglm.export.rating_tables import (
        OffsetRelationError,
        _offset_source_block,
        _resolve_offset_source,
    )

    source, name = _resolve_offset_source(offset_source, frame, offset_name=None)
    try:
        block = _offset_source_block(
            offset,
            offset_source,
            frame,
            weights,
            offset_name=None,
            offset_kind="auto",
            offset_max_exact_levels=_SOURCE_LEVELS,
            offset_mapping_rtol=_SOURCE_RTOL,
        )
    except ValueError as exc:
        raise OffsetRelationError(
            f"offset_source {name!r} does not carry the offset: the offset is neither "
            f"log(c * {name}) on every row to {_SOURCE_RTOL:g} relative, nor one value per "
            f"level of at most {_SOURCE_LEVELS} levels. Name the column the offset "
            "was computed from, or leave offset_source unset to band the offset itself"
        ) from exc
    relation: Relation = "per_unit" if block.kind == "offset_per_unit" else "discrete"
    values = source.to_numpy()
    if relation == "per_unit":
        values = values.astype(np.float64)
    return _Source(str(name), relation, values)


def _edge_codes(values: NDArray, edges) -> NDArray[np.intp]:
    """Right-closed bands ``(e_j, e_j+1]``, the first closed at its lower edge."""
    cuts = np.asarray(edges, dtype=np.float64)
    if cuts.ndim != 1 or len(cuts) < 2 or not np.all(np.isfinite(cuts)):
        raise ValueError("edges must be at least two finite cut points in increasing order")
    if np.any(np.diff(cuts) <= 0.0):
        raise ValueError("edges must be at least two finite cut points in increasing order")
    outside = (values < cuts[0]) | (values > cuts[-1])
    if np.any(outside):
        raise ValueError(
            f"edges must cover every row: {int(outside.sum())} rows lie outside "
            f"[{cuts[0]:g}, {cuts[-1]:g}]; widen the first or last edge"
        )
    return np.maximum(np.searchsorted(cuts, values, side="left") - 1, 0).astype(np.intp)


def _band_codes(
    offset: NDArray, weights: NDArray, source: _Source | None, n_bins: int, edges
) -> NDArray[np.intp]:
    """Each row's filled band, numbered from 0 in increasing offset."""
    if edges is not None:
        raw = _edge_codes(offset if source is None else source.values, edges)
    elif source is not None and source.relation == "discrete":
        # One band per source level, the levels in the order of their offsets, ties by level.
        level, _ = pd.factorize(source.values, sort=True)
        level_offset = np.bincount(level, weights=offset) / np.bincount(level)
        raw = np.argsort(np.argsort(level_offset, kind="stable"))[level]
    else:
        if not isinstance(n_bins, (int, np.integer)) or isinstance(n_bins, bool) or n_bins < 1:
            raise ValueError(f"n_bins must be a positive integer, got {n_bins!r}")
        raw = score_bins(offset, weights, int(n_bins))
    filled, codes = np.unique(raw, return_inverse=True)
    del filled
    return codes.astype(np.intp)


def _band_table(
    codes: NDArray[np.intp],
    offset: NDArray,
    source: _Source | None,
    weights: NDArray,
    actual: NDArray,
    expected: NDArray,
    lower: NDArray,
    upper: NDArray,
) -> pd.DataFrame:
    count = int(codes.max()) + 1 if len(codes) else 0
    frame = pd.DataFrame({"band": codes, "o": offset})
    grouped = frame.groupby("band", sort=True)["o"]
    table = pd.DataFrame(
        {
            "o_lo": grouped.min().to_numpy(),
            "o_hi": grouped.max().to_numpy(),
        }
    )
    if source is None:
        table["source_lo"] = np.nan
        table["source_hi"] = np.nan
    else:
        by_source = pd.DataFrame({"band": codes, "s": source.values}).groupby("band", sort=True)
        table["source_lo"] = by_source["s"].min().to_numpy()
        table["source_hi"] = by_source["s"].max().to_numpy()
    table["rows"] = np.bincount(codes, minlength=count).astype(np.int64)
    table["weight"] = np.bincount(codes, weights=weights, minlength=count)
    table["actual"] = actual
    table["expected"] = expected
    with np.errstate(divide="ignore", invalid="ignore"):
        table["ratio"] = actual / expected
    table["lower"] = lower
    table["upper"] = upper
    table["outside"] = (lower > 1.0) | (upper < 1.0)
    return table


def _garwood_limits(actual: NDArray, expected: NDArray, band_level: float) -> tuple:
    low, high = garwood_interval(actual, band_level)
    with np.errstate(divide="ignore", invalid="ignore"):
        return low / expected, high / expected, "garwood"


# --------------------------------------------------------------------------- #
# The two-parameter recalibration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Slope:
    slope: float
    slope_se: float
    z: float
    level_shift: float
    #: Why the slope is not read, or how its error was read, when that needs saying.
    note: str | None = None


def _no_slope(note: str) -> _Slope:
    return _Slope(math.nan, math.nan, math.nan, math.nan, note)


def _centred(offset: NDArray, weights: NDArray) -> tuple[NDArray, float] | None:
    """The offset less its weighted mean, or None when it does not vary.

    Constancy is read on the offset as given, before centring: rows of positive
    weight spread over at most ``8 u`` of its size hold one value rounded more
    than one way, which centring would turn into a column of rounding residue.
    """
    if np.ptp(offset) <= _CONSTANT_ROUNDOFFS * _U * np.max(np.abs(offset)):
        return None
    centre = float(np.dot(weights, offset) / np.sum(weights))
    return offset - centre, centre


def _covariance(
    information: NDArray, scores: NDArray, columns: NDArray, meat_factor: NDArray
) -> NDArray | None:
    """``B (sum m_i s_i^2 z_i z_i') B`` with ``B`` the inverse information; None if singular."""
    try:
        bread = np.linalg.inv(information)
    except np.linalg.LinAlgError:
        return None
    weighted = meat_factor * scores**2
    meat = (columns * weighted[:, None]).T @ columns
    return bread @ meat @ bread


def _unsettled(response: NDArray, note: str = NO_ESTIMATE_NOTE) -> _Slope:
    """No slope from a recalibration that did not settle, saying why when the rows show it."""
    return _no_slope(note if np.any(response) else NO_EVENTS_NOTE)


def _separated(response: NDArray, offset: NDArray, ends: tuple[str, ...]) -> bool:
    """Return whether the offset separates boundary responses so no finite recalibration exists.

    ``ends`` lists the response boundaries reachable only at an infinite predictor
    (Albert and Anderson 1984).
    """
    down, up = (response <= 0.0) & ("zero" in ends), (response >= 1.0) & ("one" in ends)
    return _one_slope(offset[:, None], down, up, constant=True, halfway=False) is not None


def _finish(
    params: NDArray, covariance: NDArray | None, centre: float, note: str | None = None
) -> _Slope:
    """The slope on the caller's offset: the level moves back by ``gamma * centre``."""
    if covariance is None:
        return _no_slope("The recalibration's information is singular on these rows")
    gamma = float(params[1])
    se = float(math.sqrt(max(covariance[1, 1], 0.0)))
    return _Slope(
        slope=1.0 + gamma,
        slope_se=se,
        z=gamma / se if se > 0.0 else math.nan,
        level_shift=float(params[0]) - gamma * centre,
        note=note,
    )


def _closed_form_level(response: NDArray, mean: NDArray, weights: NDArray, link) -> float:
    """The level ``a`` the link gives in closed form at ``gamma = 0``, else 0 (predict's predictor).

    Log link: actual over expected, ``log(sum w y / sum w mu_hat)`` (Poisson's level
    exactly). Identity link (and ``PowerLink(1.0)``): the weighted mean residual
    (Gaussian's level exactly).
    """
    from superglm.links import IdentityLink, LogLink, PowerLink

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if isinstance(link, LogLink):
            level = np.log(np.dot(weights, response)) - np.log(np.dot(weights, mean))
        elif isinstance(link, IdentityLink) or (isinstance(link, PowerLink) and link.power == 1.0):
            level = np.dot(weights, response - mean) / np.sum(weights)
        else:
            level = 0.0
    return float(level) if np.isfinite(level) else 0.0


def _gamma_k(k: int) -> float:
    """Higham's ``gamma_k = k u / (1 - k u)``, which bounds ``k`` roundings (2002, 3.1)."""
    return k * _U / (1.0 - k * _U)


def _evaluation_error(
    size: float, gradient_rows: NDArray, base: NDArray, columns: NDArray, params: NDArray
) -> float:
    """A first-order bound on the rounding error of one evaluation of ``sum_i w_i l_i``.

    The rows' values, each a few roundings from exact, and their sum err by at most
    ``gamma_{n+4} sum |w_i l_i|`` (``size``; Higham 2002, (3.5)). Each row's predictor
    ``eta_hat_i + a + gamma c_i``, formed in three roundings and passed through the inverse
    link in a fourth, is the exact one moved by at most ``gamma_4 (|eta_hat_i| + |a| +
    |gamma c_i| + 1)``, the 1 being the log link's ``u |h / h'|``; that moves the row by its
    score ``d (w_i l_i) / d eta_i`` times as much. The rows are the weighted ones.
    """
    parts = np.abs(base) + np.abs(columns) @ np.abs(params) + 1.0
    spread = float(np.abs(gradient_rows) @ parts)
    return _gamma_k(len(base) + 4) * size + _gamma_k(4) * spread


def _ascend(columns: NDArray, start: float, evaluate, derivatives, base):
    """Safeguarded Newton ascent of the recalibration's likelihood: ``(params, state)`` or None.

    From ``(start, 0)`` or, where that has no likelihood, predict's predictor (``_NO_START`` if
    neither has, where ``glm.fit`` stops too): Newton on the observed curvature, Levenberg-shifted
    where not negative definite (Nocedal and Wright 2006, 3.4), its largest move of a weighted
    row's predictor ``base + a + gamma c`` capped at a radius that starts at the distributional
    solver's ``max_predictor_step`` and doubles after a capped step is taken whole (their
    Algorithm 4.1), halved until it gives sufficient increase (Armijo, their 3.1). An undamped
    ascent settles at a zero score or where two evaluations within ``_evaluation_error`` cannot
    confirm a full step's gain ``g'p / 2`` (``newton_step_within_noise`` at ``c1 = 0``; Moré
    and Wild 2011, 9), and takes it: near the maximum it passes Armijo (Theorem 3.6).
    """
    from superglm.distributional.results.solver import DenseSolverConfig
    from superglm.distributional.solver.solver import DenseSolverError, _solve_direction

    config = DenseSolverConfig()
    params = np.array([start, 0.0])
    current = evaluate(params)
    if current is None and start != 0.0:
        params, current = np.zeros(2), evaluate(np.zeros(2))
    if current is None:
        return _NO_START
    radius = config.max_predictor_step
    for _ in range(_MAX_NEWTON_STEPS):
        gradient_rows, hessian_rows = derivatives(current[0])
        gradient = columns.T @ gradient_rows
        if not np.any(gradient):
            return params, current[0]
        half = -0.5 * (columns * hessian_rows[:, None]).T @ columns
        try:
            direction = _solve_direction(half + half.T, gradient, config)
        except DenseSolverError:
            return _LINE_SEARCH_FAILED
        step = np.asarray(direction.step)
        error = _evaluation_error(current[2], gradient_rows, base, columns, params)
        if direction.levenberg_shift == 0.0 and newton_step_within_noise(
            float(gradient @ step), 0.0, error
        ):
            final = evaluate(params + step)
            return (params, current[0]) if final is None else (params + step, final[0])
        move = float(np.max(np.abs(columns @ step)))
        capped = move > radius
        step = step * (radius / move) if capped else step
        for halving in range(_MAX_HALVINGS + 1):
            trial = evaluate(params + step)
            required = current[1] + max(config.armijo_constant * float(gradient @ step), 0.0)
            if trial is not None and trial[1] >= required:
                break
            step = step * config.backtrack_factor
        else:
            return _LINE_SEARCH_FAILED
        radius = 2.0 * radius if capped and halving == 0 else radius
        params, current = params + step, trial
    return None


def _glm_recalibration(
    y: NDArray,
    mu_hat: NDArray,
    eta_hat: NDArray,
    offset: NDArray,
    weights: NDArray,
    meat_factor: NDArray,
    distribution,
    link,
) -> _Slope:
    """Maximum likelihood of ``eta = eta_hat + a + gamma * o`` under the GLM's family and link.

    ``_ascend`` maximizes ``-deviance / 2``. Pairs with ``tail_rows`` or binomial/log read exact
    unclipped log-likelihood, score and observed information; others read clipped means. Trials
    failing ``FamilyLinkPair.boundary_violation`` (domain or finite binomial boundary cap on a
    weighted row) or overflowing float64 have no likelihood. The bread is the score Jacobian
    (Stefanski and Boos 2002, *Am. Stat.* 56, 29-38): ``sum w h z z'`` with observed curvature
    ``h`` (``_observed_score_and_curvature``), else ``(dmu/deta)^2 / V(mu)``. The meat sums
    each row's squared score times ``meat_factor`` (``w^2`` prior, ``w`` frequency weights).
    """
    from superglm._family_link import _inverse_owner, pair_of, working_mean
    from superglm.distributions import Binomial
    from superglm.inference.sandwich import _observed_score_and_curvature
    from superglm.links import NegativeBinomialLink, stabilize_eta
    from superglm.solvers.clip_rows import tail_rows
    from superglm.solvers.irls_state import (
        _log_one_minus_exp,
        mean_space_log_likelihood_rows,
        mean_space_score_rows,
    )

    centred = _centred(offset, weights)
    if centred is None:
        return _no_slope(CONSTANT_OFFSET_NOTE)
    if _separated(y, offset, response_boundaries(distribution, link)):
        return _unsettled(y)
    deviation, centre = centred
    columns = np.column_stack([np.ones_like(deviation), deviation])
    pair = pair_of(distribution, link)
    outside = pair.boundary_violation
    unclipped = pair.tail_rows
    log_binomial = pair.mean_space_violation is not None
    nb_binomial = (
        isinstance(distribution, Binomial)
        and _inverse_owner(link) is NegativeBinomialLink
        and isinstance(link, NegativeBinomialLink)
    )
    nb_theta = float(link.theta) if nb_binomial else 0.0
    nb_log_theta = math.log(nb_theta) if nb_binomial else 0.0
    nb_log_1p_theta = math.log1p(nb_theta) if nb_binomial else 0.0
    unit_weights = np.ones_like(weights)

    def evaluate(params: NDArray):
        """The trial's state, ``-deviance / 2`` and ``sum |w l|``; None where it has no likelihood."""
        raw = eta_hat + columns @ params
        if outside is not None and outside(raw, weights):
            return None
        if unclipped:
            log_likelihood, score, _, curvature = tail_rows(link, y, raw)
            value = float(np.dot(weights, log_likelihood))
            size = float(np.dot(weights, np.abs(log_likelihood)))
            return ((score, curvature), value, size) if math.isfinite(value) else None
        if log_binomial:
            rows_ll = mean_space_log_likelihood_rows(y, weights, raw)
            value = float(np.sum(rows_ll))
            size = float(np.sum(np.abs(rows_ll)))
            return (raw, value, size) if math.isfinite(value) else None
        if nb_binomial:
            with np.errstate(under="ignore", over="ignore", divide="ignore", invalid="ignore"):
                log_q = np.log(-np.expm1(raw))
                log_mu = nb_log_theta + raw - log_q
                log_comp = _log_one_minus_exp(raw + nb_log_1p_theta) - log_q
                rows_ll = y * log_mu + (1.0 - y) * log_comp
            value = float(np.dot(weights, rows_ll))
            size = float(np.dot(weights, np.abs(rows_ll)))
            return (raw, value, size) if math.isfinite(value) else None
        eta = stabilize_eta(raw, link)
        mu = working_mean(distribution, link, eta)
        half = 0.5 * distribution.deviance_unit(y, mu)
        value, size = -float(np.dot(weights, half)), float(np.dot(weights, np.abs(half)))
        return ((eta, mu), value, size) if math.isfinite(value) else None

    def rows(state) -> tuple[NDArray, NDArray, bool]:
        """Each row's unit score and information, and whether that information is observed."""
        if unclipped:
            return state[0], state[1], True
        if log_binomial:
            raw = state
            score, odds = mean_space_score_rows(y, unit_weights, raw)
            with np.errstate(under="ignore", over="ignore", divide="ignore", invalid="ignore"):
                curvature = (1.0 - y) * odds / -np.expm1(raw)
            return score, curvature, True
        if nb_binomial:
            raw = state
            with np.errstate(under="ignore", over="ignore", divide="ignore", invalid="ignore"):
                u = np.exp(raw)
                q = -np.expm1(raw)
                r = -np.expm1(raw + nb_log_1p_theta)
                score = y / q - (1.0 - y) * nb_theta * u / (q * r)
                curvature = (1.0 - y) * (1.0 + nb_theta) * u / (r * r) - u / (q * q)
            return score, curvature, True
        eta, mu = state
        observed = _observed_score_and_curvature(distribution, link, y, mu, eta)
        if observed is not None:
            return observed[0], observed[1], True
        slope_mu, variance = link.deriv_inverse(eta), distribution.variance(mu)
        return (y - mu) * slope_mu / variance, slope_mu**2 / variance, False

    def derivatives(state) -> tuple[NDArray, NDArray]:
        score, curvature, _ = rows(state)
        return weights * score, -weights * curvature

    start = _closed_form_level(y, mu_hat, weights, link)
    found = _ascend(columns, start, evaluate, derivatives, eta_hat)
    if found is _NO_START:
        return _no_slope(NO_START_NOTE)
    if found is _LINE_SEARCH_FAILED:
        return _unsettled(y, LINE_SEARCH_NOTE)
    if found is None:
        return _unsettled(y, NO_ESTIMATE_NOTE)
    params, state = found
    score, curvature, observed = rows(state)
    information = (columns * (weights * curvature)[:, None]).T @ columns
    covariance = _covariance(information, score, columns, meat_factor)
    return _finish(params, covariance, centre, None if observed else FISHER_BREAD_NOTE)


def _lss_recalibration(
    fitted,
    response: NDArray,
    theta: NDArray,
    eta: NDArray,
    index: int,
    offset: NDArray,
    resolved_weights,
    meat_factor: NDArray,
    weights: NDArray,
) -> _Slope:
    """Maximum likelihood of ``eta_k = eta_hat_k + a + gamma * o``, the other parameters held.

    The steps are ``_ascend``'s on the family likelihood, from the closed-form level when ``k``
    is the predicted mean. Through ``k``'s inverse link ``h``, each row's natural score ``s``
    and Hessian ``H`` give ``d l / d eta = s h'`` and ``d2 l / d eta2 = H h'^2 + s h''``. A trial
    outside the family's support has no likelihood; an unsettled recalibration has no slope.
    The bread inverts the negated observed Hessian; the meat sums each row's squared score
    times ``meat_factor`` (1 for prior and case weights, ``1 / w`` for frequency weights,
    which the family already weights).
    """
    from superglm.distributional import separation
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.solver.packing import packed_pairs
    from superglm.links import outside_eta_domain

    centred = _centred(offset, weights)
    if centred is None:
        return _no_slope(CONSTANT_OFFSET_NOTE)
    deviation, centre = centred
    columns = np.column_stack([np.ones_like(deviation), deviation])
    family = fitted.family
    link = fitted.layout.predictors[index].link
    links = [own.link for own in fitted.layout.predictors]
    ends = separation.predictor_response_boundaries(family, links)
    # Read this predictor's own scan response (for a standalone zero part, whether y > 0).
    own = separation.of_predictor(separation.scanned_response(response, None, family), index)
    if _separated(np.nan_to_num(own), offset, ends[index]):
        return _unsettled(response)
    outside = outside_eta_domain(link)
    plan = family.bind_likelihood(response, resolved_weights, COMPLETE_OBSERVATION)
    channel = packed_pairs(theta.shape[1]).index((index, index))
    base = np.array(theta, dtype=np.float64, copy=True)

    def evaluate(params: NDArray):
        """The trial's predictor and evaluation, log-likelihood and ``sum |l|``; None outside."""
        moved = eta[:, index] + columns @ params
        if outside is not None and np.any(outside(moved)):
            return None
        trial = base.copy()
        try:
            with np.errstate(over="ignore", under="ignore"):
                trial[:, index] = link.inverse(moved)
            evaluation = family.evaluate_natural(response, trial, plan, derivative_order=2)
        except (ValueError, FloatingPointError, OverflowError):
            return None
        rows = np.asarray(evaluation.optimizing_log_likelihood)
        value, size = float(np.sum(rows)), float(np.sum(np.abs(rows)))
        return ((moved, evaluation), value, size) if math.isfinite(value) else None

    def derivatives(state) -> tuple[NDArray, NDArray]:
        moved, evaluation = state
        score = np.asarray(evaluation.score)[:, index]
        hessian = np.asarray(evaluation.hessian_packed)[:, channel]
        first = link.deriv_inverse(moved)
        second = link.deriv2_inverse(moved)
        return score * first, hessian * first**2 + score * second

    mean = np.asarray(family.default_prediction(theta), dtype=np.float64)
    is_mean = np.array_equal(mean, theta[:, index])
    start = _closed_form_level(response, mean, weights, link) if is_mean else 0.0
    found = _ascend(columns, start, evaluate, derivatives, eta[:, index])
    if found is _NO_START:
        return _no_slope(NO_START_NOTE)
    if found is _LINE_SEARCH_FAILED:
        return _unsettled(response, LINE_SEARCH_NOTE)
    if found is None:
        return _unsettled(response, NO_ESTIMATE_NOTE)
    params, state = found
    gradient_rows, curvature_rows = derivatives(state)
    hessian = (columns * curvature_rows[:, None]).T @ columns
    covariance = _covariance(-hessian, gradient_rows, columns, meat_factor)
    return _finish(params, covariance, centre)


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #


def _rows_fitted(model, y: NDArray, offset: NDArray) -> bool:
    """Whether these are the fit's own rows: the same offset and response, row for row."""
    fit_offset = getattr(model, "_fit_offset", None)
    if fit_offset is None or len(fit_offset) != len(offset):
        return False
    if not np.array_equal(np.asarray(fit_offset, dtype=np.float64), offset):
        return False
    fit_y = getattr(model, "_fit_y_ref", None)
    return fit_y is None or np.array_equal(np.asarray(fit_y, dtype=np.float64), y)


def _validated_alpha(alpha) -> float:
    level = float(alpha)
    if not 0.0 < level < 1.0:
        raise ValueError(f"alpha must lie strictly inside (0, 1), got {alpha!r}")
    return level


def _glm_check(
    model,
    X,
    y,
    *,
    sample_weight,
    offset,
    offset_source,
    n_bins: int,
    edges,
    alpha: float,
) -> OffsetCheck:
    from superglm.distributions import Poisson
    from superglm.inference.checks import _Groups, _table
    from superglm.model.base import predict_eta_raw_exact, predict_priced
    from superglm.model.fit_state import warn_if_left_out
    from superglm.model.input_validation import rows_of, validate_prediction_offset
    from superglm.solvers.dispersion import CASE_WEIGHTS, FREQUENCY_WEIGHTS, model_weight_semantics

    if model._result is None:
        raise RuntimeError("Fit the model before checking its offset")
    if not getattr(model, "_fit_used_offset", False):
        raise ValueError(
            "This model was fitted without an offset, so there is no offset to check; "
            "fit with offset= to check one"
        )
    frame = as_eager_frame(X)
    n = len(frame)
    o = validate_prediction_offset(offset, n, frame=frame)
    if o is None:
        raise ValueError(
            "offset_check needs these rows' offset; pass offset= with the values the "
            "rows carry, as predict takes them"
        )
    response = np.asarray(y, dtype=np.float64)
    if response.shape != (n,) or not np.all(np.isfinite(response)):
        raise ValueError(f"y must be {n} finite values, one per row of X")
    warn_if_left_out(model, X, response, sample_weight, o)
    distribution, link = model._distribution, model._link
    semantics = model_weight_semantics(model)
    response, weights = rows_of(model, response, sample_weight)
    # predict's means, with its checks: a weighted row with no mean is refused by name, and a
    # capped one is named; a row of weight zero adds nothing and may have none.
    mu = predict_priced(model, frame, o, weights, "offset_check")
    # Read the unclipped predictor so offset variation past clip_eta (log, negative binomial,
    # power, tail links) is preserved in ``eta_hat + a + gamma * o``.
    eta = np.asarray(predict_eta_raw_exact(model, frame, o, warn=False), dtype=np.float64)

    fitted_rows = _rows_fitted(model, response, o)
    # Exclude zero-weight rows before forming bands, source levels or relations.
    kept = np.flatnonzero(weights > 0.0)
    response, mu, eta, o, weights = (rows[kept] for rows in (response, mu, eta, o, weights))
    source = None
    if offset_source is not None:
        book = as_eager_frame(frame.take_rows(kept))
        source = _source_relation(o, book, _retained_source(offset_source, X, kept), weights)
    codes = _band_codes(o, weights, source, n_bins, edges)
    count = int(codes.max()) + 1
    band_level = alpha / count
    # Reuse actual_expected_table's band limits, overriding with Garwood limits for Poisson totals.
    how: dict[str, Any] = {"alpha": alpha, "weight_semantics": semantics, "center": None}
    groups = _Groups(codes, None, None, None, count)
    read = _table(distribution, model.result, response, mu, weights, groups, name="offset", **how)
    actual, expected, lower, upper = read.actual, read.expected, read.lower, read.upper
    interval: Interval = "binomial_or_normal" if "binomial" in read.interval else "normal"
    if isinstance(distribution, Poisson) and (semantics != CASE_WEIGHTS or np.all(weights == 1.0)):
        lower, upper, interval = _garwood_limits(actual, expected, band_level)
    table = _band_table(codes, o, source, weights, actual, expected, lower, upper)

    if semantics != FREQUENCY_WEIGHTS:
        w_exp = math.frexp(float(np.max(weights)))[1] - 1
        w_scaled = np.ldexp(weights, -w_exp)
        slope = _glm_recalibration(
            response, mu, eta, o, w_scaled, w_scaled * w_scaled, distribution, link
        )
    else:
        slope = _glm_recalibration(response, mu, eta, o, weights, weights, distribution, link)
    n = len(response)
    return _payload(
        None, source, table, interval, band_level, alpha, slope, fitted_rows, semantics, n
    )


def _offset_parameter(fitted, offsets: Mapping | None, parameter: str | None) -> int:
    """The index of the parameter whose offset is checked."""
    from superglm.distributional.offsets import sources_of

    templates = fitted.fit_state.predictor_templates
    specs = fitted.family.parameters
    supplied = {} if offsets is None else dict(offsets)
    with_offset = [
        index
        for index, template in enumerate(templates)
        if sources_of(template) or template.name in supplied
    ]
    if parameter is None:
        if len(with_offset) == 1:
            return with_offset[0]
        if not with_offset:
            raise ValueError(
                "No parameter of this model has an offset, so there is no offset to check; "
                "declare one with offset= on a parameter's predictor"
            )
        names = ", ".join(repr(templates[index].name) for index in with_offset)
        raise ValueError(
            f"Several parameters have an offset ({names}); name the one to check with parameter="
        )
    wanted = str(parameter).casefold()
    for index, spec in enumerate(specs):
        if wanted in {spec.name.casefold(), str(getattr(spec, "label", spec.name)).casefold()}:
            if index not in with_offset:
                raise ValueError(
                    f"Parameter {parameter!r} has no offset to check; the parameters with one "
                    f"are {[templates[i].name for i in with_offset]}"
                )
            return index
    raise ValueError(
        f"Unknown parameter {parameter!r}; this model's parameters are "
        f"{[spec.name for spec in specs]}"
    )


def _refuse_limits(fitted, y, kept: NDArray[np.bool_], truncation, censored) -> None:
    """Refuse censored or truncated rows, or omitted limits after a fit with them.

    Zero-weight rows are ignored here, just as in the rest of the check.
    """
    from superglm.evaluation.bounded import rows_bounded, support_floor

    state = fitted.fit_state
    if truncation is None and censored is None:
        limited = state.truncated_row_count + state.censored_row_count > 0
    else:
        # A finite floor forces full parsing so invalid limits raise ``fit``'s own errors.
        floor = max(support_floor([fitted.family]), np.finfo(np.float64).min)
        limited = rows_bounded(truncation, censored, len(kept), kept, floor, y)
    if limited:
        raise NotImplementedError(
            "offset_check compares actual totals, which censored or truncated rows do not have; "
            "refit with sg.offset_smooth() beside the offset so the fit reads their limits (a "
            "flat curve confirms the offset), or pass truncation=(None, None) if these rows are "
            "complete"
        )


def _lss_check(
    model,
    X,
    y,
    *,
    sample_weight,
    offsets,
    parameter,
    offset_source,
    n_bins: int,
    edges,
    alpha: float,
    truncation,
    censored,
) -> OffsetCheck:
    import functools

    from superglm.distributional.checks.binned import _Binning
    from superglm.distributional.checks.calibration import (
        _actual_expected,
        _count_weights,
        _log_zero,
        _retained_rows,
        _row_variance,
    )
    from superglm.distributional.families.poisson import PoissonLS
    from superglm.distributional.family import DefaultPredictionFamily, family_label, no_mean
    from superglm.distributional.offsets import prediction_offsets
    from superglm.distributional.response import require_scalar_response
    from superglm.distributional.weights import resolve_likelihood_weights

    fitted = model._require_fitted()
    require_scalar_response(fitted.family, "offset_check")
    if not isinstance(fitted.family, DefaultPredictionFamily):
        raise NotImplementedError(
            f"{family_label(fitted.family)} {no_mean(fitted.family)}, so offset_check has no "
            "expected total to compare; use calibration() across offset bands instead"
        )
    n_rows = len(as_eager_frame(X))
    resolved = resolve_likelihood_weights(
        sample_weight, n_observations=n_rows, contract=fitted.fit_state.weight_contract
    )
    kept = np.isin(np.arange(n_rows), resolved.input_positions)
    _refuse_limits(fitted, y, kept, truncation, censored)
    model._warn_if_weights_left_out(y, sample_weight)
    index = _offset_parameter(fitted, offsets, parameter)
    name = fitted.fit_state.predictor_templates[index].name
    rows = _retained_rows(fitted, X, y, sample_weight=sample_weight, offsets=offsets)
    _count_weights(fitted.family, rows)  # Refuse non-integer outcomes for count families.
    resolved_offsets = prediction_offsets(
        fitted.fit_state.predictor_templates, rows.frame, rows.offsets
    )
    o = np.asarray(resolved_offsets[name], dtype=np.float64)
    eta = np.asarray(fitted.predict_eta(rows.frame, offsets=rows.offsets), dtype=np.float64)
    theta = np.asarray(fitted.parameters_from_eta(eta), dtype=np.float64)

    source = (
        None
        if offset_source is None
        else _source_relation(
            o, rows.frame, _retained_source(offset_source, X, rows.positions), rows.weights
        )
    )
    codes = _band_codes(o, rows.weights, source, n_bins, edges)
    count = int(codes.max()) + 1
    binning = _Binning(
        codes=codes,
        n_groups=count,
        edges=None,
        levels=None,
        centers=np.zeros(count),
    )
    variance = functools.partial(_row_variance, fitted, rows, theta, n_draws=200, seed=42)
    mean = np.asarray(fitted.family.default_prediction(theta), dtype=np.float64)
    table_ae = _actual_expected(rows, mean, binning, name=name, variance=variance)
    band_level = alpha / count
    actual, expected = np.asarray(table_ae.actual), np.asarray(table_ae.expected)
    # Use gamma-approximated limits for non-negative families because small band totals are skewed.
    log_zero = np.bincount(codes, weights=_log_zero(fitted, rows, theta), minlength=count)
    critical = float(stats.norm.isf(band_level / 2.0))
    lower, upper = ae_interval(table_ae.ratio, table_ae.ratio_se, log_zero, critical)
    interval: Interval = "normal"
    whole = rows.semantics == "frequency" or np.all(rows.weights == 1.0)
    if whole and isinstance(fitted.family, PoissonLS):
        lower, upper, interval = _garwood_limits(actual, expected, band_level)
    table = _band_table(codes, o, source, rows.weights, actual, expected, lower, upper)

    meat_factor = (
        1.0 / rows.weights if rows.semantics == "frequency" else np.ones_like(rows.weights)
    )
    slope = _lss_recalibration(
        fitted, rows.response, theta, eta, index, o, resolved, meat_factor, rows.weights
    )
    fitted_rows = _lss_rows_fitted(model, rows.response, o, name)
    label = str(getattr(fitted.family.parameters[index], "label", name))
    return _payload(
        label,
        source,
        table,
        interval,
        band_level,
        alpha,
        slope,
        fitted_rows,
        rows.semantics,
        len(rows.response),
    )


def _retained_source(offset_source, X, positions: NDArray[np.intp]):
    """A Series source checked against the caller's rows, then cut to the retained ones as a column is."""
    if not isinstance(offset_source, pd.Series):
        return offset_source
    from superglm.export.rating_tables import _resolve_offset_source

    source, _ = _resolve_offset_source(offset_source, as_eager_frame(X), offset_name=None)
    return source.iloc[positions].reset_index(drop=True)


def _lss_rows_fitted(model, response: NDArray, offset: NDArray, name: str) -> bool:
    """Whether these are the fit's retained rows: the same response and this parameter's offset."""
    retained = model._require_fitted().fit_state.retained_rows
    if retained is None or name not in retained.offsets:
        return False
    fit_offsets, fit_y = retained.offsets, retained.response
    fit_offset = np.asarray(fit_offsets[name], dtype=np.float64)
    return (
        fit_offset.shape == offset.shape
        and np.array_equal(fit_offset, offset)
        and np.array_equal(np.asarray(fit_y, dtype=np.float64), response)
    )


def _payload(
    parameter, source, table, interval, band_level, alpha, slope: _Slope, fitted_rows, semantics, n
) -> OffsetCheck:
    notes: list[str] = []
    if fitted_rows:
        notes.append(FITTED_ROWS_NOTE)
    if slope.note is not None:
        notes.append(slope.note)
    return OffsetCheck(
        parameter=parameter,
        source=None if source is None else source.name,
        relation=None if source is None else source.relation,
        bands=table,
        interval=interval,
        band_level=float(band_level),
        alpha=float(alpha),
        slope=slope.slope,
        slope_se=slope.slope_se,
        z=slope.z,
        level_shift=slope.level_shift,
        rows_fitted=bool(fitted_rows),
        weight_semantics=str(semantics),
        n_rows=int(n),
        notes=tuple(notes),
    )


def offset_check(
    model,
    X,
    y,
    *,
    sample_weight=None,
    offset=None,
    offsets: Mapping[str, NDArray] | None = None,
    parameter: str | None = None,
    offset_source=None,
    n_bins: int = DEFAULT_BANDS,
    edges=None,
    alpha: float = 0.05,
    truncation: BoundPair = None,
    censored: CensoredRows = None,
) -> OffsetCheck:
    """Check that a fitted model's offset scales its predictions as assumed.

    The offset enters the linear predictor with its coefficient fixed at 1.
    This reads that restriction on the rows given, which should be held-out
    rows (CAS Monograph 5, section 7.1): on the rows the model was fitted on,
    other terms have already absorbed part of any departure.

    It reports two things (see :class:`OffsetCheck`):

    * actual over expected in bands of the offset, each with an interval
      held for the whole graph (Bonferroni over the bands; exact Poisson
      limits for a Poisson GLM). A band outside its interval shows where the
      predictions miss and by how much;
    * the free slope, the offset's coefficient refitted with each row's
      prediction held (``eta = eta_hat + a + gamma * offset``, Cox 1958),
      ``1 + gamma`` with an HC0 sandwich standard error. It is a note: a slope
      near 1 can hide one end that misses, which the bands show.

    The check says whether the offset's fixed slope fits these data. It does
    not say why it does not. A slope other than 1 is information, not a fault:
    a term may be held fixed on purpose, and bands that all miss beside a slope
    near 1 point to the overall level. When the offset is known at prediction
    time, keep it and try :func:`superglm.offset_smooth` beside it; when it is
    not, such as predicting a full period when observation can end early, keep
    the plain offset whatever the slope.

    Parameters
    ----------
    model : SuperGLM or SuperLSS
        A fitted model with an offset. For a splice, check ``splice.tail_``
        and, under ``method="split"``, ``splice.exceedance_``, each on its own
        rows.
    X : pandas or eager Polars DataFrame
        The rows to read.
    y : array-like
        Their responses.
    sample_weight : array-like, optional
        Their weights, read under the model's weight semantics. Frequency
        weights replicate rows; band mass is the weight.
    offset : array-like, optional
        A SuperGLM's offset for these rows, as ``predict`` takes it. Required
        for a SuperGLM.
    offsets : mapping, optional
        A SuperLSS's replacement offsets by parameter, as ``predict`` takes
        them. Declared column offsets are read from ``X``.
    parameter : str, optional
        For a SuperLSS, the parameter whose offset is checked, by name or
        label (``"mean"``, ``"CV"``). Defaults to the only one with an offset.
    offset_source : str or pandas.Series, optional
        The column the offset was computed from, such as ``"Exposure"``. The
        band ranges are then also given in its units. It must hold the
        rating-table export's relation: ``offset = log(c * source)`` on every
        row to 1e-10 relative, or one offset value per level with at most 20
        levels (then one band per level). Otherwise it is refused.
    n_bins : int, default 10
        Equal-weight bands of the offset; tied offsets stay in one band, so
        fewer bands may fill.
    edges : array-like, optional
        Explicit right-closed band edges, in source units when a source is
        named and offset units otherwise. They must cover every row.
    alpha : float, default 0.05
        The whole graph's level: where the offset is right, every band stays
        inside its interval with probability at least ``1 - alpha``.
    truncation, censored : optional
        For a SuperLSS, truncation or censoring bounds as
        :meth:`superglm.SuperLSS.fit` takes them. Bounded rows have no complete
        actual total to compare and are refused, as are rows passed without
        bounds after a bounded fit; pass ``truncation=(None, None)`` for
        complete rows.

    Returns
    -------
    OffsetCheck

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import superglm as sg
    >>> rng = np.random.default_rng(1)
    >>> n = 20_000
    >>> X = pd.DataFrame({"area": rng.choice(["a", "b"], n)})
    >>> exposure = rng.uniform(0.05, 1.0, n)
    >>> y = rng.poisson(0.2 * exposure**0.7)
    >>> glm = sg.SuperGLM(family="poisson", features={"area": sg.Categorical()})
    >>> glm = glm.fit(X, y, offset=np.log(exposure))
    >>> check = sg.offset_check(glm, X, y, offset=np.log(exposure))
    >>> check.n_bands
    10
    >>> round(check.slope, 1)
    0.7
    >>> check.slope + 2 * check.slope_se < 1
    True
    """
    from superglm.distributional.api import SuperLSS
    from superglm.distributional.splice import Splice

    level = _validated_alpha(alpha)
    if isinstance(model, Splice):
        raise TypeError(
            "Check a splice's parts on their own rows: splice.tail_ (SuperLSS) and, with "
            "method='split', splice.exceedance_ (SuperGLM). Its body is truncated or censored at "
            "the threshold, so add sg.offset_smooth() beside its offset instead"
        )
    if isinstance(model, SuperLSS):
        if offset is not None:
            raise TypeError(
                "A SuperLSS takes its offsets by parameter: pass offsets={parameter: values}, "
                "not offset="
            )
        return _lss_check(
            model,
            X,
            y,
            sample_weight=sample_weight,
            offsets=offsets,
            parameter=parameter,
            offset_source=offset_source,
            n_bins=n_bins,
            edges=edges,
            alpha=level,
            truncation=truncation,
            censored=censored,
        )
    if any(given is not None for given in (offsets, parameter, truncation, censored)):
        raise TypeError(
            "A SuperGLM takes one offset and treats every row as complete: pass offset=values; "
            "offsets=, parameter=, truncation= and censored= are for a SuperLSS"
        )
    return _glm_check(
        model,
        X,
        y,
        sample_weight=sample_weight,
        offset=offset,
        offset_source=offset_source,
        n_bins=n_bins,
        edges=edges,
        alpha=level,
    )


__all__ = ["DEFAULT_BANDS", "FITTED_ROWS_NOTE", "OffsetCheck", "offset_check"]
