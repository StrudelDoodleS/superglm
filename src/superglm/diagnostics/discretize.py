"""Discretization impact analysis.

Answers the question: "If I bin this fit's smooth terms into N buckets, how do
my predictions and model metrics change?"

This is a read-only analysis tool — no refitting. It takes a fitted model,
discretizes the smooth contributions analytically — spline and polynomial main
effects into bins, a continuous-by-continuous interaction onto the grid its
rating-table block is sampled on — and reports the impact.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from functools import partial
from inspect import signature
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._family_link import pair_of
from superglm._frame import FrameLike, as_eager_frame
from superglm._link_display import shown_on
from superglm._warn import warn_caller
from superglm.features._spline_runtime import circle, on_table, period_of, turned
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.interaction import SplineCategorical, SplineNumeric
from superglm.features.missing import numbers_of, paired, require_value, valued
from superglm.features.points import points_of
from superglm.offset_input import offset_frame

if TYPE_CHECKING:
    from superglm.model import SuperGLM


@dataclass
class DiscretizationResult:
    """Result of discretizing smooth spline curves into rating tables.

    Attributes
    ----------
    tables : dict[str, DataFrame]
        Per-MAIN-EFFECT rating tables with columns: bin_from, bin_to,
        relativity, log_relativity, n_obs, sample_weight. ``n_obs`` is always
        the physical row count. ``sample_weight`` is the supplied weight total
        in the bin -- replication mass under the frequency contract, precision
        mass under the prior one -- and is reported for display rather than
        reinterpreted as a count under either reading. A bin with no row of
        positive weight, which ``bin_strategy="uniform"`` can leave, has the
        fitted curve's relativity inside it. On an additive link (any link other
        than log, floored log and logit), ``relativity`` holds the link-scale
        amount itself, identical to ``log_relativity``.
    interaction_tables : dict[str, DataFrame]
        Per-INTERACTION grids, one row per grid cell, with two axis-value
        columns named for the parents -- suffixed ``(axis 1)``/``(axis 2)``
        when the parent names would collide with each other or with a value
        column -- and then relativity,
        log_relativity, n_obs and sample_weight on the same terms as
        ``tables``. Kept in its own mapping because the two shapes are not
        interchangeable: a main effect is binned into intervals and a
        continuous-by-continuous interaction is SAMPLED at grid nodes, so it
        has axis values where a bin has a half-open interval, and one row per
        cell rather than per bin.  A spline-by-categorical interaction, named in
        ``features``, has one row per bin and non-base level: ``bin_from``,
        ``bin_to``, ``level``, ``relativity`` (the level's curve relative to the
        base level's at the bin's representative covariate) and
        ``log_relativity``. A ``FactorSmooth`` uses the same layout with one row
        per bin and fitted level, where ``relativity`` is that level's own factor.
        Under ``bin_strategy="exact"`` the bins are the
        main effect's exact bands and a cell is the band's weighted mean of the
        level's deviation, not a point value (see ``band_diagnostics``).  When
        the spline parent is an ordered categorical
        the table is exact, so the rows are its levels: ``parent_level``,
        ``level``, ``relativity`` and ``log_relativity``, and nothing moves.
        A varying slope along the covariate uses the same layout, with
        ``level`` naming each endpoint of the number's training range and
        ``Numeric(boundary=)``; between endpoints the log factor varies linearly.
    predictions : NDArray
        Predictions using discretized (binned) curves.
    original_predictions : NDArray
        Original smooth predictions.
    metrics : dict[str, float]
        Comparison metrics between original and discretized predictions. Joint
        over everything discretized in the call, main effects and interactions
        alike, since that is the prediction a consumer of the whole table gets.
        Prediction changes are reported both as percentages
        (``mean_abs_prediction_change_pct``, ``max_abs_prediction_change_pct``)
        and in prediction units (``mean_abs_prediction_change``,
        ``max_abs_prediction_change``).
    band_diagnostics : dict[str, dict[str, float]]
        Per main effect banded with ``bin_strategy="exact"``: ``bands``,
        ``tolerance_factor`` (1.0 unless ``n_bins`` forced a wider limit),
        ``worst_error`` and ``mean_error`` (relative error of the band factor
        against the curve, ``|band / curve - 1|``, the mean weighted by
        geometry mass) and ``worst_error_se`` (the largest gap in standard
        errors).  Empty for the other strategies.  The standard errors are the
        term's own under its centring, so they narrow where the curve crosses
        its weighted mean and bands can bunch there.  A spline-by-categorical
        interaction named in ``features`` has an entry too, for its levels'
        curves on the shared bands: each level's total relativity ``main +
        deviation`` when the main effect is binned in the same call, the
        level's deviation alone when it is not.  With several such
        interactions on the covariate, the entry also covers each
        combination of levels it takes part in that occurs among the rows of
        positive weight, and when a level was dropped, the main effect's
        curve, which is that level's total.  The worst and mean are taken
        over all of those curves.  The covariate's entries share one
        ``bands`` and one ``tolerance_factor``. On an additive link (any link
        other than log, floored log and logit), ``worst_error`` and
        ``mean_error`` are absolute errors on the link scale rather than
        relative factor errors.
    """

    tables: dict[str, pd.DataFrame]
    predictions: NDArray
    original_predictions: NDArray
    metrics: dict[str, float]
    interaction_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    band_diagnostics: dict[str, dict[str, float]] = field(default_factory=dict)


def _validated_discretization_weights(
    model,
    sample_weight,
    n_rows: int,
) -> tuple[NDArray, NDArray]:
    """Return likelihood/display weights and family-appropriate geometry mass."""
    from superglm._utils import contract_weights
    from superglm.solvers.dispersion import FREQUENCY_WEIGHTS, model_weight_semantics

    weight_semantics = model_weight_semantics(model)
    weights = contract_weights(
        sample_weight,
        n_rows,
        family=model._distribution,
        weight_semantics=weight_semantics,
        finite_sum=True,
    )

    # Frequency weights are replication mass and therefore shape the same
    # support as literal replicated rows.  Prior weights are precision:
    # fit-time spline/discrete geometry remains a function of physical rows.
    geometry_weight = (
        weights if weight_semantics == FREQUENCY_WEIGHTS else (weights > 0.0).astype(np.float64)
    )
    return weights, geometry_weight


def _weighted_quantile_edges(x: NDArray, sample_weight: NDArray, n_bins: int) -> NDArray:
    """Compute edges with roughly equal geometry mass in each bin."""
    positive = sample_weight > 0.0
    x = np.asarray(x[positive], dtype=np.float64)
    sample_weight = np.asarray(sample_weight[positive], dtype=np.float64)
    order = np.argsort(x)
    x_sorted = x[order]
    weight_sorted = sample_weight[order]
    cumulative_weight = np.cumsum(weight_sorted)
    total = cumulative_weight[-1]

    if x_sorted[0] == x_sorted[-1]:
        return np.array([x_sorted[0], x_sorted[0]], dtype=np.float64)

    edges = [x_sorted[0]]
    for i in range(1, n_bins):
        target = total * i / n_bins
        idx = np.searchsorted(cumulative_weight, target, side="right")
        idx = min(idx, len(x_sorted) - 1)
        edges.append(x_sorted[idx])
    edges.append(x_sorted[-1])

    # Deduplicate: if repeated values collapse bins, keep unique edges
    edges = np.unique(edges)
    if len(edges) == 1:
        return np.repeat(edges, 2)
    return edges


def _uniform_edges(x: NDArray, n_bins: int) -> NDArray:
    """Compute equal-width bin edges across the data range."""
    return np.linspace(x.min(), x.max(), n_bins + 1)


def _weighted_percentiles(
    x: NDArray,
    sample_weight: NDArray,
    quantiles: NDArray,
) -> NDArray:
    """Percentiles matching NumPy on literal integer row replication."""
    positive = sample_weight > 0.0
    x_active = np.asarray(x[positive], dtype=np.float64)
    weight_active = np.asarray(sample_weight[positive], dtype=np.float64)
    order = np.argsort(x_active)
    x_sorted = x_active[order]
    cumulative_weight = np.cumsum(weight_active[order])
    total = float(cumulative_weight[-1])
    if total <= 1.0:
        indices = np.searchsorted(
            cumulative_weight,
            total * np.asarray(quantiles, dtype=np.float64),
            side="right",
        )
        return x_sorted[np.clip(indices, 0, len(x_sorted) - 1)]

    positions = (total - 1.0) * np.asarray(quantiles, dtype=np.float64)
    lower_positions = np.floor(positions)
    upper_positions = np.ceil(positions)
    lower_indices = np.searchsorted(cumulative_weight, lower_positions, side="right")
    upper_indices = np.searchsorted(cumulative_weight, upper_positions, side="right")
    lower = x_sorted[np.clip(lower_indices, 0, len(x_sorted) - 1)]
    upper = x_sorted[np.clip(upper_indices, 0, len(x_sorted) - 1)]
    return lower + (positions - lower_positions) * (upper - lower)


def _winsorized_edges(x: NDArray, sample_weight: NDArray, n_bins: int) -> NDArray:
    """Geometry-quantile binning on the [p5, p95] interior, with tail bins."""
    if n_bins < 3:
        # Not enough bins for tail+interior+tail, fall back to weight quantiles.
        return _weighted_quantile_edges(x, sample_weight, n_bins)

    positive = sample_weight > 0.0
    x_geometry = x[positive]
    p5, p95 = _weighted_percentiles(
        x,
        sample_weight,
        np.array([0.05, 0.95], dtype=np.float64),
    )
    x_min, x_max = x_geometry.min(), x_geometry.max()

    # If percentiles collapse (very little spread), fall back
    if p5 >= p95:
        return _weighted_quantile_edges(x, sample_weight, n_bins)

    # Interior: geometry-weight quantiles on observations within [p5, p95].
    interior_mask = (x >= p5) & (x <= p95)
    if not np.any(sample_weight[interior_mask] > 0.0):
        return _weighted_quantile_edges(x, sample_weight, n_bins)
    n_interior = n_bins - 2
    interior_edges = _weighted_quantile_edges(
        x[interior_mask], sample_weight[interior_mask], n_interior
    )

    # Assemble: [x_min, p5, ...interior..., p95, x_max]
    edges = np.concatenate([[x_min], interior_edges, [x_max]])
    edges = np.unique(edges)
    return edges


def require_bin_strategy(strategy: str) -> None:
    """Raise ``ValueError`` if ``strategy`` is not a supported binning strategy."""
    if strategy not in ("exposure_quantile", "uniform", "winsorized", "exact"):
        raise ValueError(
            f"Unknown bin_strategy: {strategy!r}. "
            "Use 'exposure_quantile', 'uniform', 'winsorized' or 'exact'."
        )


def _compute_edges(x: NDArray, sample_weight: NDArray, n_bins: int, strategy: str) -> NDArray:
    """Return ascending rating-band edges for ``x`` under ``strategy``.

    Under ``"exposure_quantile"`` and ``"winsorized"``, positive-weight whole
    numbers with at most ``n_bins`` distinct values get one band each; repeating
    the largest value closes the final band on it.
    """
    if strategy in ("exposure_quantile", "winsorized"):
        held = x[sample_weight > 0.0]
        # Round-tripped offsets such as exp(log(3)) or exp(log(5)) can sit one ULP
        # either side of an integer; include both in the band.
        whole = np.rint(held)
        if (
            np.allclose(held, whole, rtol=1e-12, atol=0.0)
            and len(values := np.unique(np.minimum(held, whole))) <= n_bins
        ):
            return np.append(values, max(held.max(), whole.max()))
    if strategy == "exposure_quantile":
        return _weighted_quantile_edges(x, sample_weight, n_bins)
    elif strategy == "uniform":
        return _uniform_edges(x[sample_weight > 0.0], n_bins)
    elif strategy == "winsorized":
        return _winsorized_edges(x, sample_weight, n_bins)
    raise ValueError(
        "bin_strategy='exact' places bands on a fitted curve and its standard "
        "errors, and this block has no fitted curve. Use 'exposure_quantile', "
        "'uniform' or 'winsorized' here."
    )


class StretchEnds(NamedTuple):
    """Where the stretches of the interactions banded on a covariate start and stop, ascending.

    An interaction on a stretch is 1.0 at ``before`` and at ``past`` (``_stretch.stretch_rows``).
    """

    before: NDArray  # the last value before each stretch that has a start
    inside: NDArray  # the first value inside it
    past: NDArray  # the first value past each stretch that has a stop
    whole: bool  # whether every value of the covariate is a whole number
    circle: tuple[float, float] | None = None  # ends (lo, hi) of a closed covariate
    edges: NDArray | None = None  # explicit band edges replacing the binning strategy's

    def on_curve(self, x: NDArray) -> NDArray:
        """Map band evaluation points onto the curve's circle, leaving open covariates unchanged."""
        return x if self.circle is None else turned(x, *self.circle)


def stretch_ends(model, covariate: Hashable | None, x: NDArray, n_bins: int) -> StretchEnds:
    """The stretch ends that the bands of ``covariate``, whose values are ``x``, keep an edge at.

    A jump or a kink in the covariate's own curve is an end too: a band starts at it. The
    first value inside a stretch is the next whole number where every value is one, so
    that a table of ages reads ``[71, 79)``, and otherwise the next double. On a closed
    whole-number covariate, gives each integer of the turn its own band (such as ``[12, 13)``
    for December), seen or not, whenever ``n_bins`` has room for a full turn.
    """
    whole = bool(np.all(x == np.floor(x)))
    if covariate is None:
        return StretchEnds(np.empty(0), np.empty(0), np.empty(0), whole)
    terms = [
        model._interaction_specs[name] for name in banding_companions(model).get(covariate, [])
    ]
    inside = [
        term._marginal1.inside
        if isinstance(term, SplineNumeric)
        else term._spline_spec._stretch_inside
        for term in terms
    ]
    before, past = (
        np.unique([ends[side] for ends in inside if ends is not None and np.isfinite(ends[side])])
        for side in (0, 1)
    )
    past = np.union1d(past, [point.at for point in points_of(model._specs.get(covariate))])
    ends, edges, spec = None, None, model._specs.get(covariate)
    if period_of(spec) is not None:
        lo, hi = ends = circle(spec)
        first, last = np.ceil([lo, hi]) if lo in x else np.floor([lo, hi]) + 1.0
        if last - first <= n_bins and whole:
            edges = np.arange(first, last + 1.0)
    step = np.spacing(np.maximum(np.abs(before), 1.0))
    inside = np.floor(before) + 1.0 if whole else before + step
    return StretchEnds(before, inside, past, whole, ends, edges)


def _edges_at_stretch_ends(edges: NDArray, ends: StretchEnds) -> NDArray:
    """``edges`` with the edges that keep each band on one side of every stretch end.

    A band holds its lower edge and not its upper, so one starts at the first value inside
    a stretch and at the first past it. The first band is read for every value below it and
    the last for every value above: an end that the bands do not pass gets a band of its own
    beyond them, for a stretch that still applies at their first or last value. On a closed
    covariate, the bands span one turn from the first edge as ``[lower, upper)`` so the last
    band covers values up to the first edge one turn on.
    """
    if ends.circle is not None:
        turn = ends.circle[1] - ends.circle[0]
        edges = np.append(edges[:-1], edges[0] + turn) if ends.edges is None else ends.edges
        cuts = np.union1d(ends.inside, ends.past)
        return np.union1d(edges, np.where(cuts < edges[0], cuts + turn, cuts))
    for before, inside in zip(ends.before[::-1], ends.inside[::-1], strict=True):
        if inside <= edges[0]:
            edges = np.concatenate([[before, inside], edges[1:]])
    if ends.past.size and ends.past[-1] > edges[-1]:
        edges = np.append(edges[:-1], ends.past[-1])
    cuts = np.union1d(ends.inside, ends.past)
    # Keep a stretch end at the largest value so that value gets its own band.
    cuts = cuts[(cuts > edges[0]) & (cuts <= edges[-1])]
    return np.append(np.union1d(edges[:-1], cuts), edges[-1]) if cuts.size else edges


def _points_inside(edges: NDArray, whole: bool) -> NDArray:
    """Return one point inside each rating band: its midpoint, or a whole number near it when ``whole``.

    Falls back to the midpoint for any band containing no whole number in ``[lower, upper)``.
    """
    lower, upper = edges[:-1], edges[1:]
    middle = 0.5 * lower + 0.5 * upper
    middle = np.where(middle < upper, middle, lower)  # the middle of adjacent doubles is an end
    below, above = np.floor(middle), np.ceil(middle)
    near = np.where(below >= lower, below, np.where(above < upper, above, middle))
    return near if whole else middle


def _positive_finite(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return value


def say_max_error_unread(model, band_max_error: float) -> None:
    """Warn when a non-default ``band_max_error`` is supplied on an additive link."""
    if shown_on(model).adds and band_max_error != 0.10:
        warn_caller(
            f"band_max_error={band_max_error:g} is ignored on this link: terms combine "
            "additively, so a relative factor tolerance does not apply. Control rating bands "
            "with band_se for bin_strategy='exact' or n_bins for other strategies, and omit "
            "band_max_error to silence this warning."
        )


def _term_se_at(model: SuperGLM, name: str, x: NDArray) -> NDArray:
    """Pointwise standard error of a continuous term's log relativity at ``x``.

    Native centering, the identification ``discretization_impact`` bins.  A
    spline goes through ``_spline_se`` with ``x_eval``; a polynomial takes the
    same quadratic form ``diag(M Cov M')`` on its own basis, as
    ``feature_se_from_cov`` does on its grid.
    """
    from superglm.features.spline import _SplineBase
    from superglm.inference._term_helpers import _spline_se

    cov_active, active_groups = model._coef_covariance
    spec = model._specs[name]
    x = np.asarray(x, dtype=np.float64)
    if isinstance(spec, _SplineBase):
        feature_groups = [g for g in model._groups if g.feature_name == name]
        return _spline_se(spec, name, feature_groups, active_groups, cov_active, x_eval=x)
    active = [g for g in active_groups if g.feature_name == name]
    if not active:
        return np.zeros(len(x), dtype=np.float64)
    indices = np.concatenate([np.arange(g.start, g.end) for g in active])
    basis = np.asarray(spec.transform(x), dtype=np.float64)
    q = basis @ cov_active[np.ix_(indices, indices)]
    return np.sqrt(np.maximum(np.sum(q * basis, axis=1), 0.0))


@dataclass(frozen=True)
class _ExactBands:
    """One exact banding of a covariate, shared by everything that is read on its bands.

    ``edges`` are the bands' edges, ``main_factors`` the main effect's band
    factors in log (``None`` when the main effect is not banded in this call),
    ``cells[name]`` an interaction's log cell for each band and non-base level
    (``bands x levels``), and ``diagnostics`` the report of the main effect
    and of each interaction, keyed by their names.
    """

    edges: NDArray
    main_factors: NDArray | None
    cells: dict[str, NDArray]
    diagnostics: dict[str, dict[str, float]]


class _TotalCurveSE:
    """Standard errors of curves built from a covariate's main effect and its levels' deviations.

    A curve is the main effect's log relativity (with ``with_main``) plus the
    deviation of one level of each of several spline-by-categorical terms on
    the covariate, and its variance is that of the stacked row
    ``[a(x), b_1(x), ...]`` against the covariance of the main effect's and
    those levels' coefficients together,
    ``Var main + 2 Cov(main, f) + Var f + ...``; without the main effect the
    curve is the deviations alone.  The rows are the ones the main effect's
    own standard error (``_term_se_at``) and the terms' scores use, and the
    covariance is the model's, so a curve's error is the error of the number
    the workbook approximates.  Native centering, as ``_term_se_at`` has it.

    ``terms`` are the interactions as ``(name, spec)``.  The covariance block
    over the main effect and every level the fit kept is taken once, and
    :meth:`se` reads any selection of ``(name, level)`` pairs from it.  A
    level the fit dropped has no group in the covariance: its deviation is
    exactly zero, so it is not ``live`` and a curve that selects it is the
    selection without it.
    """

    def __init__(
        self,
        model: Any,
        covariate: str,
        terms: list[tuple[str, Any]],
        x: NDArray,
        *,
        with_main: bool,
    ) -> None:
        from superglm.inference._term_helpers import _active_spline_columns
        from superglm.inference.covariance import covariance_selected_block

        covariance, active_groups = model._coef_covariance
        self.n = len(x)
        self.live: dict[tuple[str, str], bool] = {}
        level_indices: dict[tuple[str, str], NDArray] = {}
        self._rows: dict[tuple[str, str], NDArray] = {}
        for interaction, ispec in terms:
            by_name = {g.name: g for g in active_groups if g.feature_name == interaction}
            for level, level_rows in ispec.level_design_rows(x):
                # A varying slope forms one group named after the interaction term.
                group = by_name.get(f"{interaction}[{level}]", by_name.get(interaction))
                self.live[(interaction, level)] = group is not None
                if group is not None:
                    level_indices[(interaction, level)] = np.arange(group.start, group.end)
                    self._rows[(interaction, level)] = level_rows
        main_indices = np.empty(0, dtype=np.intp)
        self._main_rows = np.zeros((self.n, 0), dtype=np.float64)
        if with_main:
            main_groups = [ag for ag in active_groups if ag.feature_name == covariate]
            if main_groups:
                main_indices = np.concatenate([np.arange(ag.start, ag.end) for ag in main_groups])
                feature_groups = [g for g in model._groups if g.feature_name == covariate]
                columns = _active_spline_columns(covariate, feature_groups, main_groups)
                self._main_rows = np.asarray(
                    model._specs[covariate].transform(x), dtype=np.float64
                )[:, columns]
        selected = np.unique(np.concatenate([main_indices, *level_indices.values()]))
        self._block = covariance_selected_block(covariance, selected) if selected.size else None
        self._main_position = np.searchsorted(selected, main_indices)
        self._position = {
            key: np.searchsorted(selected, indices) for key, indices in level_indices.items()
        }

    def se(self, selection: list[tuple[str, str]]) -> NDArray:
        """Standard error at ``x`` of the curve for the ``(name, level)`` pairs in ``selection``."""
        keys = [key for key in selection if self.live[key]]
        if self._block is None:
            return np.zeros(self.n, dtype=np.float64)
        position = np.concatenate([self._main_position, *(self._position[k] for k in keys)])
        rows = np.hstack([self._main_rows, *(self._rows[k] for k in keys)])
        q = rows @ self._block[np.ix_(position, position)]
        return np.sqrt(np.maximum(np.sum(q * rows, axis=1), 0.0))


def _joint_exact_bands(
    model: SuperGLM,
    name: str,
    x_raw: NDArray,
    main_rows: NDArray | None,
    geometry_weight: NDArray,
    companions: list[tuple[str, Any, NDArray, Callable[[], NDArray]]],
    *,
    main_at: Callable[[NDArray], NDArray] | None = None,
    max_bands: int,
    band_se: float,
    band_max_error: float,
) -> _ExactBands:
    """Bands of the covariate ``name`` that hold every curve read on them within its limit.

    Each band starts at its smallest value and the last edge is the largest value, the convention
    the other strategies use, so ``np.digitize`` with the final clip assigns every row.  A
    single-value last band therefore has equal ``bin_from`` and ``bin_to``.  A band also starts
    at each stretch end (``stretch_ends``), and its edge is the end.

    ``main_rows`` is the main effect's log relativity at each row and ``main_at`` at any value,
    ``None`` when the main effect is not binned (an exact piecewise form exports it),
    and ``companions`` are the spline-by-categorical interactions on the
    covariate, as ``(name, spec, coefficients, labels)``, ``labels()`` giving the
    categorical's value at each row (read only to find which level combinations
    occur, which takes two companions).  The curves banded together are those a
    consumer of the table reads through its bands: a binned main effect and,
    for each level of each companion, the level's total log relativity
    ``main + deviation``, whose band factor is the weighted mean with the
    main effect's own weights, so the main effect's factor plus the level's
    cell, the mean of its deviation, is that factor and the published product
    stays exact in the factors.  Without a binned main effect the curves are
    the deviations.  A row in a non-base level of two companions at once is
    priced at ``main + f + g``, which the single-level curves do not bound
    (their limits add), so each combination of levels that occurs among the
    rows of positive weight is banded too, as the sum of the main effect and
    its levels' deviations; the combination's factor, a weighted mean, is the
    sum of the factors already published (means are linear), so these curves
    only constrain the bands and carry no cell.  Each curve keeps the limit
    ``min(band_se * SE, log(1 + band_max_error))`` with its own standard error
    (``_TotalCurveSE``), the fewest bands that hold all of them are chosen,
    then the least weighted squared error summed over the curves
    (``exact_bands``), and a cap on ``max_bands`` widens every limit by one
    common factor.  A level the fit dropped has the main effect's curve
    already, or a zero deviation, and adds no curve of its own: the main
    effect's error is reported on its companion's row, being that level's
    error.

    A term carrying a post-fit shape repair, or a model carrying editor
    edits, is refused: its standard errors would not be the published
    curve's, which ``feature_se``, ``term_inference`` and ``summary()``
    withhold.  The bound holds at the observed values the bands are placed
    on; between two of them the curve can bend.
    """
    from superglm.diagnostics.exact_banding import MAX_EXACT_VALUES, exact_bands
    from superglm.model.explain_ops import _shape_repaired

    if getattr(model, "_editor_inference_stale", False):
        raise ValueError(
            "Curves were changed by hand in the editor, leaving this model's standard errors "
            "from the earlier fit; bin_strategy='exact' cannot band on them. Refit the model, "
            "or use another bin_strategy."
        )
    banded_terms = ([name] if main_rows is not None else []) + [c[0] for c in companions]
    for term in banded_terms:
        if _shape_repaired(model, term):
            raise ValueError(
                f"Feature {term!r} carries a post-fit shape repair, so its standard errors "
                "would come from the unconstrained fit's covariance around constrained "
                "coefficients, which bin_strategy='exact' would band on. Fit the constraint "
                "(Constraint.fit.*) or use another bin_strategy."
            )
    positive = geometry_weight > 0.0
    values = np.unique(x_raw[positive])
    forced = stretch_ends(model, name, x_raw, max_bands)
    if forced.edges is not None:
        # Seen integers may merge into shared bands; any unseen integer of the turn keeps its own.
        unheld = np.setdiff1d(forced.edges[:-1], values)
        kept = np.unique([*forced.edges[[0, -1]], *unheld, *(unheld + 1.0)])
        forced = forced._replace(edges=kept)
    segments = _edges_at_stretch_ends(values[[0, -1]], forced)
    cuts = segments[1:-1]
    if len(cuts) >= max_bands:
        raise ValueError(
            f"bin_strategy='exact' needs at least {len(cuts) + 1} bands on {name!r}, to keep the "
            "values inside each interaction's stretch and the values outside it in different "
            f"bands, and n_bins allows {max_bands}. Raise n_bins, and every count in "
            f"impact_bins, to at least {len(cuts) + 1}, or use another bin_strategy."
        )
    # A segment between two ends that holds no row is banded at a value inside it.
    held = np.digitize(values, segments).clip(1, len(segments) - 1) - 1
    unseen = np.delete(_points_inside(segments, forced.whole), held) if cuts.size else cuts
    values = np.union1d(values, unseen)
    at = forced.on_curve(values)
    inverse = np.searchsorted(values, x_raw[positive])
    if len(values) > MAX_EXACT_VALUES:
        raise ValueError(
            f"Feature {name!r} has {len(values)} distinct values; bin_strategy='exact' "
            f"supports at most {MAX_EXACT_VALUES}. Round the feature or use another bin_strategy."
        )
    weight = np.bincount(inverse, weights=geometry_weight[positive], minlength=len(values))
    # It is alone in its band, whose mean no weight moves.
    weight[np.isin(values, unseen)] = weight[inverse].min()

    curves: list[NDArray] = []
    errors: list[NDArray] = []
    # Where each banded term's curves sit among the columns, and for a companion
    # which of its levels they are.
    columns: dict[str, NDArray] = {}
    live_levels: dict[str, NDArray] = {}
    main_curve: NDArray | None = None
    if main_rows is not None:
        main_curve = np.empty(len(values), dtype=np.float64)
        main_curve[inverse] = main_rows[positive]
        if unseen.size and main_at is not None:
            main_curve[np.isin(values, unseen)] = main_at(forced.on_curve(unseen))
        curves.append(main_curve[:, None])
        errors.append(_term_se_at(model, name, at)[:, None])
        columns[name] = np.array([0])
    width = len(curves)
    standard_errors = _TotalCurveSE(
        model,
        name,
        [(companion, ispec) for companion, ispec, _, _ in companions],
        at,
        # An error that falls to nothing with the curve, toward a stretch end, would ask for a
        # band per value there. The level's whole relativity is never so certain.
        with_main=main_curve is not None or cuts.size > 0,
    )
    deviations: dict[str, NDArray] = {}
    for companion, ispec, beta, _ in companions:
        deviation = deviations[companion] = ispec.level_log_deviations(at, beta)
        kept = [
            j
            for j, level in enumerate(ispec.banded_levels)
            if standard_errors.live[(companion, level)]
        ]
        live_levels[companion] = np.array(kept, dtype=np.intp)
        total = deviation if main_curve is None else main_curve[:, None] + deviation
        curves.append(total[:, live_levels[companion]])
        errors.append(
            np.column_stack(
                [standard_errors.se([(companion, ispec.banded_levels[j])]) for j in kept]
            )
            if kept
            else np.zeros((len(values), 0))
        )
        columns[companion] = width + np.arange(len(kept))
        width += len(kept)
    # The level combinations present among the positive-weight rows, over the
    # levels the fit kept (a dropped level is the base: no deviation).
    combinations = np.empty((0, len(companions)), dtype=np.intp)
    if len(companions) > 1:
        slopes = [isinstance(ispec, SplineNumeric) for _, ispec, _, _ in companions]
        codes = np.column_stack(
            [
                np.where(np.isin(index, live_levels[companion]), index, -1)
                for companion, index in (
                    (companion, np.full(len(x_raw), -1) if slope else ispec.level_index(labels()))
                    for slope, (companion, ispec, _, labels) in zip(slopes, companions, strict=True)
                )
            ]
        )[positive]
        if not any(slopes):  # Rows at the base of all partners but one form no combination.
            codes = codes[(codes >= 0).sum(axis=1) > 1]
        seen = np.unique(codes, axis=0)
        # Pair every observed combination of categorical partners with each numeric
        # endpoint and the number's average (-1), since rows may sit at intermediate values.
        for column in np.flatnonzero(slopes):
            at_ends = [seen] * (1 + len(live_levels[companions[column][0]]))
            ends = np.repeat(np.arange(len(at_ends)) - 1, len(seen))
            seen = np.vstack(at_ends)
            seen[:, column] = ends
        combinations = seen[(seen >= 0).sum(axis=1) > 1]
    combination_columns: dict[str, list[int]] = {companion: [] for companion, *_ in companions}
    for combination in combinations:
        total = np.zeros(len(values)) if main_curve is None else main_curve.copy()
        picked: list[tuple[str, str]] = []
        for (companion, ispec, _, _), code in zip(companions, combination, strict=True):
            if code >= 0:
                total += deviations[companion][:, code]
                picked.append((companion, ispec.banded_levels[code]))
                combination_columns[companion].append(width)
        curves.append(total[:, None])
        errors.append(standard_errors.se(picked)[:, None])
        width += 1
    if width == 0:
        # Every level of every companion was dropped: nothing to certify, one band.
        curves.append(np.zeros((len(values), 1)))
        errors.append(np.zeros((len(values), 1)))
    all_curves = np.hstack(curves)
    all_errors = np.hstack(errors)
    # A relative factor limit applies on multiplicative links; additive links use band_se alone.
    adds = shown_on(model).adds
    # A band_se near the largest double overflows once SE passes 1; that inf is
    # above the finite relative cap, so the minimum is the cap either way.
    with np.errstate(over="ignore"):
        tol = np.minimum(band_se * all_errors, np.inf if adds else np.log1p(band_max_error))
    # Only the weights' ratios set the bands, and exact_bands divides by the
    # largest itself, so this changes no band; it keeps the banding's squared
    # error, which no export reads, from refusing weights near the largest double.
    # A ratio below 2**-1022 underflows here, and exact_bands refuses it with its
    # own message: the underflow must not raise first under a caller's np.seterr,
    # and a ratio that reaches zero keeps the raw weights so the refusal names
    # the span rather than a zero weight.
    with np.errstate(under="ignore"):
        normalised = weight / weight.max()
    breaks = np.searchsorted(values, cuts)
    banding = exact_bands(
        all_curves, normalised if normalised.min() > 0.0 else weight, tol, max_bands, breaks
    )
    edges = np.append(values[banding.starts], segments[-1])
    edges[np.searchsorted(banding.starts, breaks)] = cuts
    ends = np.append(banding.starts[1:], len(values))
    # Band minus curve, so the relative error is the band factor's against the curve's.
    gap = np.repeat(banding.factors, ends - banding.starts, axis=0) - all_curves

    def report(term_columns: NDArray) -> dict[str, float]:
        if term_columns.size == 0:
            return {
                "bands": len(banding.starts),
                "tolerance_factor": banding.tolerance_factor,
                "worst_error": 0.0,
                "worst_error_se": 0.0,
                "mean_error": 0.0,
            }
        term_gap = gap[:, term_columns]
        term_se = all_errors[:, term_columns]
        relative = np.abs(term_gap if adds else np.expm1(term_gap))
        in_se = np.divide(
            np.abs(term_gap), term_se, out=np.zeros_like(term_gap), where=term_se > 0.0
        )
        mean = [np.average(relative[:, c], weights=normalised) for c in range(relative.shape[1])]
        return {
            "bands": len(banding.starts),
            "tolerance_factor": banding.tolerance_factor,
            "worst_error": float(relative.max()),
            "worst_error_se": float(in_se.max()),
            "mean_error": float(np.mean(mean)),
        }

    # What each term's row reports: its own curves; for an interaction, also the
    # main effect's curve when the fit dropped a level (that level's total
    # relativity is the main curve, banded in the main effect's own column) and
    # every combination of levels it takes part in.
    reported = dict(columns)
    for companion, ispec, _, _ in companions:
        dropped = main_curve is not None and len(live_levels[companion]) < len(ispec.banded_levels)
        reported[companion] = np.concatenate(
            [
                columns[companion],
                np.array([0] if dropped else [], dtype=np.intp),
                np.array(combination_columns[companion], dtype=np.intp),
            ]
        ).astype(np.intp)

    cells: dict[str, NDArray] = {}
    for companion, ispec, _, _ in companions:
        # The level's factor less the main effect's, so that the main factor plus
        # the cell is the level's certified factor; the deviation's own factor
        # when the main effect is exact.
        factors = banding.factors[:, columns[companion]]
        if main_curve is not None:
            factors = factors - banding.factors[:, [0]]
        cell = np.zeros((len(banding.starts), len(ispec.banded_levels)))
        cell[:, live_levels[companion]] = factors
        cells[companion] = cell
    return _ExactBands(
        edges=edges,
        main_factors=banding.factors[:, 0] if main_curve is not None else None,
        cells=cells,
        diagnostics={term: report(reported[term]) for term in banded_terms},
    )


def _is_continuous_feature(model: SuperGLM, name: str) -> bool:
    """Check if a feature is a spline or polynomial (has 'x' in reconstruct)."""
    from superglm.features.polynomial import Polynomial
    from superglm.features.spline import _SplineBase

    return isinstance(model._specs[name], _SplineBase | Polynomial)


_GRID_RECONSTRUCTION_KEYS = frozenset({"x1", "x2", "relativity"})


def grid_nodes(model, ispec, n_points: int) -> dict[str, Any] | None:
    """Return sampling kwargs for ``TensorInteraction.reconstruct``, or ``None`` for even grids.

    Lookup uses the nearest grid node. Placing a node at each finite stretch end
    (where the surface is ``1.0``) ensures values outside the stretch match that
    boundary node rather than an interior one. For an ``OrderedCategorical`` parent,
    only its smooth levels' axis scores are sampled (``n_points=0`` on that axis),
    giving one node per level with no interpolation across scores.
    """
    from superglm.features.interaction import TensorInteraction
    from superglm.features.ordered_categorical import OrderedCategorical

    if type(ispec) is not TensorInteraction:  # Subclasses may define their own grid layout.
        return None
    even, nodes = [], []
    for parent, info in zip(ispec.parent_names, (ispec._marginal1, ispec._marginal2)):
        spec = model._specs[parent]
        ordered = isinstance(spec, OrderedCategorical)
        ends = (info.inside or ())[:2]
        at = [spec._level_to_value[level] for level in spec._smooth_levels] if ordered else ends
        even.append(0 if ordered else n_points)
        nodes.append(np.array([value for value in at if np.isfinite(value)], dtype=np.float64))
    if all(even) and not any(map(len, nodes)):
        return None
    return {"n_points": tuple(even), "also_at": tuple(nodes)}


def reconstruct_interaction(
    ispec, beta: NDArray, n_points: int, nodes: dict[str, Any] | None = None
) -> dict:
    """Reconstruct an interaction, passing ``n_points`` only if it accepts one.

    ``nodes`` is the term's ``grid_nodes`` at ``n_points``.

    Shared with the rating-table export so both decide whether an interaction
    reconstructs as a grid in the same way. A custom spec whose
    ``reconstruct(beta)`` takes no ``n_points`` and still returns a surface is
    exported as a grid and swept as one.
    """
    reconstruct = getattr(ispec, "reconstruct", None)
    if reconstruct is None:
        raise TypeError(f"{type(ispec).__name__} has no reconstruct()")
    if nodes is not None:
        return reconstruct(beta, **nodes)
    try:
        takes_n_points = "n_points" in signature(reconstruct).parameters
    except (TypeError, ValueError):
        takes_n_points = False
    if takes_n_points:
        return reconstruct(beta, n_points=n_points)
    return reconstruct(beta)


def orient_grid_surface(name: str, axis1: NDArray, axis2: NDArray, surface: NDArray) -> NDArray:
    """Normalise a reconstructed surface to ``surface[i, j] = f(x1[i], x2[j])``.

    Shared with ``_continuous_interaction_block`` so the sweep and the exported
    block cannot orient the same grid differently. Two shapes are accepted
    because both built-ins return the meshgrid convention
    ``surface[j, i] = f(x1[i], x2[j])`` while a custom spec may already be in
    the natural order, and a non-square grid distinguishes them.

    A SQUARE grid does not: both built-ins sample ``n_points`` nodes per axis,
    so the first branch always fires there and the shape cannot witness the
    orientation. What decides it is the convention, which
    ``TensorInteraction.reconstruct`` states and ``PolynomialInteraction``
    inherits from ``np.meshgrid``'s default ``indexing="xy"`` -- and what pins
    it is ``test_the_exported_grids_orientation_is_load_bearing``, which checks
    an exported cell against the fitted interaction's own factor on a
    deliberately asymmetric domain.
    """
    surface = np.asarray(surface, dtype=np.float64)
    if surface.shape == (len(axis2), len(axis1)):
        return surface.T
    if surface.shape != (len(axis1), len(axis2)):
        raise ValueError(
            f"Interaction {name!r} returned a {surface.shape} grid, "
            f"expected {(len(axis1), len(axis2))} or {(len(axis2), len(axis1))}."
        )
    return surface


def _non_grid_builtin_interactions() -> tuple[type, ...]:
    """Built-in interaction types whose reconstruction is never a 2D surface.

    This is a negative fast path only: any type not listed goes through the
    reconstruction contract used by the exporter. It avoids calling
    ``reconstruct()`` on every level of a high-cardinality non-grid term such
    as ``SplineCategorical`` just to learn that it is not a surface.
    """
    from superglm.features.factor_smooth import FactorSmooth
    from superglm.features.interaction import (
        CategoricalInteraction,
        NumericCategorical,
        NumericInteraction,
        PolynomialCategorical,
    )

    return (
        SplineCategorical,
        SplineNumeric,
        PolynomialCategorical,
        NumericCategorical,
        CategoricalInteraction,
        NumericInteraction,
        FactorSmooth,
    )


def unpositionable_grid_parent(ispec, specs: dict) -> str | None:
    """Return the parent of a would-be grid whose column has no numeric axis position.

    A 2D grid lookup is keyed on two numeric axes. Spline, polynomial, plain
    numeric, and spline-mode ``OrderedCategorical`` parents have numeric axis
    positions; a plain ``Categorical`` or an unspec'd column does not. Both the
    exporter and the discretization sweep decline a custom grid-shaped
    interaction over an unpositionable parent here.

    Returns the offending parent's name, or ``None`` when both are positionable.
    """
    from superglm.features.categorical import Categorical
    from superglm.features.ordered_categorical import OrderedCategorical

    for parent in ispec.parent_names:
        spec = specs.get(parent)
        # A parent with NO spec entry is unpositionable for the same reason a
        # ``Categorical`` is: nothing says its column holds numbers, and the
        # sweep reads it as float64.  It is the state a ``FactorSmooth`` group
        # column is in -- ``validate_factor_smooth_configuration`` refuses a
        # ``Categorical`` or ``RandomEffect`` group, so the group is either
        # numeric or absent from ``specs`` -- and reading ``None`` as
        # positionable is what let a ``FactorSmooth`` SUBCLASS returning a
        # surface be shipped as a grid and then die in the sweep on
        # ``could not convert string to float``.  There was an exemption here
        # for ``FactorSmooth`` that made that worse and bought nothing: the
        # exact type cannot reach this function from either side, since its
        # ``reconstruct`` carries no grid keys and it is on the non-grid list,
        # and its stated reason -- the second parent is a grouping column read
        # as labels -- is an argument for REFUSING a grid over it.
        if spec is None or (
            isinstance(spec, Categorical) and not isinstance(spec, OrderedCategorical)
        ):
            return parent
    return None


def _grid_log_surface(
    name: str, axis1: NDArray, axis2: NDArray, grid: dict, relativity: NDArray, *, amounts: bool
) -> NDArray:
    """The log surface, taking the printed factor wherever it is one.

    Two requirements pull against each other.  The sweep must measure the
    surface the workbook PRINTS, which is ``relativity`` -- a custom
    reconstruction can return two fields that disagree, and measuring the one
    that does not ship reports error for a table nobody holds.  But
    ``relativity`` is ``exp`` of the log surface for both built-ins, and a
    finite log surface outside float64's exponential range comes back as ``0``
    or ``inf`` while the fit's own predictor stays perfectly representable --
    so refusing on the factor would reject a diagnostic with nothing wrong.

    Resolved CELL BY CELL rather than by choosing one field for the whole
    grid: every cell whose printed factor is usable is measured from it, and
    only the cells where it is not fall back to the log field -- and only when
    ``exp`` of the log value reproduces that cell exactly, which is what the
    range losing it looks like.  So the sheet never measures a surface the
    workbook does not carry, at any tolerance, the log field's extra range is
    used exactly where it is the only thing left, and a caller who supplied a
    factor the log contradicts is still refused.

    When ``amounts`` is true, the workbook prints ``log_relativity`` directly
    whenever the grid provides it. Otherwise ``log_relativity`` is outside the
    grid contract, so a copy that fails orientation is treated as absent rather
    than refusing an interaction the exporter accepts.
    """
    if amounts and "log_relativity" in grid:
        return orient_grid_surface(name, axis1, axis2, grid["log_relativity"])
    usable = np.isfinite(relativity) & (relativity > 0.0)
    if np.all(usable):
        return np.log(relativity)

    log_surface = None
    if "log_relativity" in grid:
        try:
            candidate = orient_grid_surface(name, axis1, axis2, grid["log_relativity"])
        except (ValueError, TypeError):
            candidate = None
        if candidate is not None and np.all(np.isfinite(candidate[~usable])):
            # The log field may only speak for a cell whose printed factor the
            # exponential RANGE lost -- ``exp`` of it must reproduce that cell
            # exactly, which an underflow to ``0`` or an overflow to ``inf``
            # does because ``exp`` does the same thing to the same number.  A
            # caller who simply supplied a zero the log contradicts is still
            # refused, since nothing explains the disagreement.
            with np.errstate(over="ignore", under="ignore"):
                round_trip = np.exp(candidate[~usable])
            if np.array_equal(round_trip, relativity[~usable], equal_nan=True):
                log_surface = candidate

    if log_surface is None:
        raise ValueError(
            f"Interaction {name!r} reconstructed a relativity that is not a usable "
            "factor: every cell must be finite and strictly positive, or carry a "
            "finite ``log_relativity`` for the cells that are not."
        )

    surface = np.empty_like(relativity, dtype=np.float64)
    surface[usable] = np.log(relativity[usable])
    surface[~usable] = log_surface[~usable]
    return surface


def _grid_reconstruction(
    ispec, beta: NDArray, n_points: int, nodes: dict[str, Any] | None = None
) -> dict | None:
    """The spec's reconstruction if it is a sampled surface, else ``None``.

    Classified by the reconstruction CONTRACT rather than by class, because
    that is the rule the rating-table export ships on: ``_interaction_blocks``
    routes any interaction whose reconstruction carries ``x1``, ``x2`` and
    ``relativity`` to the grid block, including an explicit interaction spec a
    caller supplied. An isinstance check against the two built-ins would let
    such a spec be exported approximately and left off the impact sheet, which
    is the same gap this module closes for the built-ins.
    """
    if getattr(ispec, "reconstruct", None) is None:
        return None
    # ``type(...) in``, not ``isinstance``: a SUBCLASS of a listed type is not
    # listed, and it can override ``reconstruct`` to return a surface.  The
    # exporter would ship it as a grid on the contract while an isinstance
    # short-circuit refused it here -- the sixth expression of the same
    # exporter-accepts/sweep-refuses fork, introduced by this very speedup.
    # An exact-type check makes that case unreachable rather than untested,
    # and makes the sentence above literally true.
    if type(ispec) in _non_grid_builtin_interactions():
        return None
    raw = reconstruct_interaction(ispec, beta, n_points, nodes)
    # The exporter's test verbatim -- a key-subset check and nothing else.  An
    # ``isinstance(raw, dict)`` beside it is stricter than what ships: a mapping
    # that is not a ``dict`` (a ``UserDict``, say) is exported as a grid, since
    # ``_interaction_blocks`` only iterates keys and subscripts values, and
    # would then be refused here -- taking the whole payload down.
    if not _GRID_RECONSTRUCTION_KEYS <= set(raw):
        return None
    return raw


def is_spline_categorical(ispec) -> bool:
    """Return whether ``ispec`` is tabulated as a curve-by-level block, checking ``type(ispec)`` directly.

    Subclasses are excluded for the reason ``_grid_reconstruction`` excludes
    them: a subclass can override ``reconstruct`` to return a surface, which
    the exporter then ships as a grid. Both the exporter and the sweep call
    this so neither routes a term differently. Covers ``SplineCategorical``,
    ``SplineNumeric`` (keyed on the endpoints of its numeric ranges) and
    ``FactorSmooth`` (callers reject terms named by
    ``unidentified_factor_smooths`` first).
    """
    return type(ispec) in (SplineCategorical, SplineNumeric, FactorSmooth)


def unidentified_factor_smooths(model) -> dict[Hashable, str]:
    """Return each ``basis="sz"`` factor smooth whose levels lack identified curves, mapped to its formatted term and level labels.

    For these levels, ``predict()`` substitutes a population-adjusted curve
    that a per-level rating table cannot represent. Calls
    ``_ensure_factor_smooth_levels_recorded`` first so models saved before
    level tracking was stored are checked on the same footing.
    """
    from superglm.diagnostics.separation import _format_labels
    from superglm.model.fit_ops import _ensure_factor_smooth_levels_recorded

    _ensure_factor_smooth_levels_recorded(model)
    named: dict[Hashable, str] = {}
    for name, spec in model._interaction_specs.items():
        if isinstance(spec, FactorSmooth) and spec._has_population_offset:
            codes = sorted({*spec._left_out, *spec._levels_at_population()})
            named[name] = f"{name!r} levels {_format_labels([spec._levels[c] for c in codes])}"
    return named


#: A rating band is split when a curve's movement across it exceeds both ``band_max_error`` and
#: this multiple of an even share of the curve's total movement over ``n_bins``.
_STARVED = 4.0


def _curves_on_bands(model, covariate: Hashable, x: NDArray) -> NDArray:
    """Return the log-scale curves evaluated on the rating bands of ``covariate`` at ``x``.

    Column 0 holds the reported main curve (including any ``sz`` population share
    from ``_population_share``), followed by each level's total curve (main effect
    plus deviation) for every interaction banded on ``covariate``
    (``is_spline_categorical``).
    """
    from superglm.model import base

    plan, beta = base._prediction_plan(model), model.result.beta
    main = share = np.zeros(len(x))
    for term in plan["features"]:
        if term["name"] == covariate:
            main = base._score_feature(term["spec"], x, beta=beta[term["beta_idx"]])
            share = _population_share(model, covariate, term["spec"], x)
    columns = [(main + share)[:, None]]
    for term in plan["interactions"]:
        ispec = term["spec"]
        if ispec.parent_names[0] == covariate and is_spline_categorical(ispec):
            columns.append(main[:, None] + ispec.level_log_deviations(x, beta[term["beta_idx"]]))
    return np.hstack(columns)


def rating_edges(
    model,
    covariate: Hashable,
    x: NDArray,
    geometry_weight: NDArray,
    n_bins: int,
    bin_strategy: str,
    band_max_error: float,
    ends: StretchEnds,
) -> NDArray:
    """Return ascending rating-band edges for ``covariate`` after splitting high-variation bands.

    Starts from ``bin_strategy``'s edges and ``ends``, then repeatedly halves any band where
    a curve on ``covariate`` (see ``_curves_on_bands``) varies across five points by more than
    both ``log1p(band_max_error)`` and ``_STARVED`` times an even share of its initial total
    movement over ``n_bins``. Splits can push the band count past ``n_bins`` across data gaps
    or sparse tails. Whole-number columns are split only at whole numbers.
    """
    edges = _edges_at_stretch_ends(_compute_edges(x, geometry_weight, n_bins, bin_strategy), ends)
    whole, limit = ends.whole, None
    while True:
        lower, top = edges[:-1], np.nextafter(edges[1:], edges[:-1])
        if ends.circle is None:
            top[-1] = edges[-1]  # Open curves close their last band at its upper edge.
        points = [(1.0 - share) * lower + share * top for share in (0.0, 0.25, 0.5, 0.75, 1.0)]
        middle = np.ceil(points[2]) if whole else points[2]
        inside = np.clip(np.floor(points) if whole else points, lower, top)
        curves = _curves_on_bands(model, covariate, ends.on_curve(inside.ravel()))
        moves = np.ptp(curves.reshape(*inside.shape, -1), axis=0)
        if limit is None:
            # Additive curves carry link-scale units, so only the even-share rule limits splits;
            # the sqrt(eps) threshold keeps float64 rounding on flat curves from splitting forever.
            rounding = np.sqrt(np.finfo(np.float64).eps) * np.abs(curves).max()
            least = rounding if shown_on(model).adds else np.log1p(band_max_error)
            limit = np.maximum(least, _STARVED * moves.sum(axis=0) / n_bins)
        cut = np.any(moves > limit, axis=1) & (middle > lower) & (middle <= top)
        if not np.any(cut):
            return edges
        edges = np.insert(edges, np.flatnonzero(cut) + 1, middle[cut])


def spline_categorical_bins(
    model,
    ispec,
    beta: NDArray,
    x: NDArray,
    geometry_weight: NDArray,
    n_bins: int,
    bin_strategy: str,
    band_max_error: float,
) -> tuple[NDArray, NDArray]:
    """Bin a ``SplineCategorical`` covariate and tabulate each level's curve.

    Returns ``(edges, log_deviation)``, where ``log_deviation`` has one row per
    rating band and one column per level in ``ispec.banded_levels``.

    Shared by the rating-table export and the impact sweep, so the table a
    workbook ships and the table the sheet measures are one computation.

    The bins are the main effect's: the same covariate, geometry weights,
    ``n_bins`` and strategy through the same ``rating_edges``, so a binned
    main effect on this covariate and this block carry identical intervals.
    ``bin_strategy="exact"`` has no edges to compute from the covariate alone:
    it bands curves against their standard errors, jointly with the main
    effect, which ``discretization_impact`` does (``_joint_exact_bands``) and
    ``banded_cells`` reads back.

    A bin is evaluated at its geometry-weighted mean covariate (or a point inside
    it from ``_points_inside`` — a whole number for whole-number covariates,
    otherwise its midpoint — when it holds no mass), which is a POINT, not an
    average of the curve over
    the bin: the table is then the model itself at the representative, for
    every level, whether or not the level has rows in that bin.
    """
    x = np.asarray(x, dtype=np.float64)
    ends = stretch_ends(model, axis_term(ispec), x, n_bins)
    edges = rating_edges(
        model,
        ispec.parent_names[0],
        x,
        geometry_weight,
        n_bins,
        bin_strategy,
        band_max_error,
        ends,
    )
    n_edge_bins = len(edges) - 1
    index = np.clip(np.digitize(x, edges, right=False), 1, n_edge_bins) - 1

    # Scaled by the largest weight, which only ratios see, as the main effect's
    # bin average is: a weight near the largest double would overflow w * x.
    peak = float(np.max(geometry_weight))
    scaled = geometry_weight / peak if peak > 0.0 else geometry_weight
    mass = np.bincount(index, weights=scaled, minlength=n_edge_bins)
    moment = np.bincount(index, weights=scaled * x, minlength=n_edge_bins)
    middle = _points_inside(edges, ends.whole)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(mass > 0.0, moment / mass, middle)
    representatives = np.clip(mean, edges[:-1], edges[1:])

    return edges, ispec.level_log_deviations(ends.on_curve(representatives), beta)


def axis_term(ispec) -> Hashable | None:
    """Return the main-effect name whose axis ``ispec`` shares, or ``None`` for a ``FactorSmooth``.

    A ``FactorSmooth`` reads its numeric column directly rather than through
    a main effect's closed-curve turn or ordered-factor scores, and that
    column need not have a main effect of its own.
    """
    return None if isinstance(ispec, FactorSmooth) else ispec.parent_names[0]


def has_ordinal_parent(model, ispec) -> bool:
    """Whether a ``SplineCategorical``'s spline parent is an ``OrderedCategorical``.

    Its main effect is exported as one row per level, so the interaction is
    keyed on the same levels rather than binned on a covariate.
    """
    from superglm.features.ordered_categorical import OrderedCategorical

    return isinstance(model._specs.get(axis_term(ispec)), OrderedCategorical)


def refuse_exact_factor_smooths(model, names, bin_strategy: str) -> None:
    """Raise ``ValueError`` when ``bin_strategy="exact"`` is asked for a ``FactorSmooth`` in ``names``.

    Exact rating banding places rating bands using each level curve's
    standard error, which is not yet computed for factor smooths.
    """
    curves = [n for n in names if isinstance(model._interaction_specs[n], FactorSmooth)]
    if bin_strategy == "exact" and curves:
        raise ValueError(
            f"bin_strategy='exact' is not supported for factor smooth terms {curves!r}: exact "
            "banding places bands from each level curve's standard error, which is not yet "
            "available for factor smooths. Use another bin_strategy such as 'exposure_quantile'."
        )


def banding_companions(model, names=None) -> dict[str, list[str]]:
    """The spline-by-categorical interactions banded with each spline covariate under ``"exact"``.

    Keyed by the covariate, in interaction order, and limited to ``names``
    when given.  A term with an ordinal parent is tabulated per level and has
    no bands to share.  The impact sweep and the rating-table export both ask
    this, so they cannot band one covariate against different sets of curves.
    """
    companions: dict[str, list[str]] = {}
    for name in model._interaction_order:
        ispec = model._interaction_specs[name]
        if (names is not None and name not in names) or axis_term(ispec) is None:
            continue
        if is_spline_categorical(ispec) and not has_ordinal_parent(model, ispec):
            companions.setdefault(ispec.parent_names[0], []).append(name)
    return companions


def banded_cells(table: pd.DataFrame, n_levels: int) -> tuple[NDArray, NDArray]:
    """Edges and log cells, one row per band and column per level, of a banded interaction table.

    Reads back what ``discretization_impact`` returned in ``interaction_tables``
    for a spline-by-categorical term (rows are bin-major, ``n_levels`` to a
    bin), so the workbook ships the cells the sheet measured.
    """
    edges = np.append(
        table["bin_from"].to_numpy(dtype=np.float64)[::n_levels],
        table["bin_to"].to_numpy(dtype=np.float64)[-1],
    )
    return edges, table["log_relativity"].to_numpy(dtype=np.float64).reshape(-1, n_levels)


def ordinal_parent_cells(model, ispec, beta: NDArray) -> tuple[list, NDArray]:
    """Every level's curve at each level of an ordinal parent, exactly.

    The ordinal parent's main block lists its levels, and a row is rated at its
    level's score, so a cell is the level's curve at that score and nothing is
    binned.  ``log_deviation[i, j]`` is non-base level ``ispec.banded_levels[j]``
    at ``labels[i]``.
    """
    labels, scores = ordinal_parent_levels(model, ispec.parent_names[0])
    # Blank rows have no axis score and contribute 0 to the interaction.
    rows, cells = paired(ispec, scores), np.zeros((len(labels), len(ispec.banded_levels)))
    cells[rows] = ispec.level_log_deviations(scores[rows], beta)
    return labels, cells


def ordinal_parent_levels(model, parent: str) -> tuple[list, NDArray]:
    """Return an ordinal parent's main-block labels and the axis scores ``predict`` uses."""
    from superglm.features.ordered_categorical import resolve_interaction_parent

    labels = list(model.term_inference(parent, with_se=False).levels)
    _, scores = resolve_interaction_parent(model._specs[parent], np.asarray(labels, dtype=object))
    return labels, scores


_INTERACTION_TABLE_RESERVED_COLUMNS = ("relativity", "log_relativity", "n_obs", "sample_weight")


def _axis_column_labels(parent1: str, parent2: str) -> tuple[str, str]:
    """Two distinct, non-reserved names for a grid's axis-value columns.

    Both collisions are reachable and both lose an axis silently, because a
    later key in a ``DataFrame`` dict literal simply overwrites an earlier one.
    ``interactions=[("age", "age")]`` fits and exports, so ``parent1`` and
    ``parent2`` can be the same string; and a feature may be named
    ``relativity`` or ``n_obs``, in which case its axis values would be
    replaced by the value column of that name. Same hazard the offset block
    already guards with ``_OFFSET_SOURCE_RESERVED_COLUMNS``.

    Disambiguated by axis index on BOTH columns rather than on the second
    alone, so a reader never has to know which one moved.
    """
    reserved = set(_INTERACTION_TABLE_RESERVED_COLUMNS)
    if parent1 == parent2 or reserved & {parent1, parent2}:
        return f"{parent1} (axis 1)", f"{parent2} (axis 2)"
    return parent1, parent2


def _grid_lookup_index(axis1: NDArray, axis2: NDArray, printed: NDArray) -> tuple[NDArray, NDArray]:
    """The rows and columns a lookup keeps, in ascending axis order.

    Returned as INDICES rather than as reordered arrays because the sweep holds
    two surfaces -- the printed factor and the log surface it measures through
    -- and the decision has to be made on the printed one on both sides.  ``log``
    is not injective in float64: above ``|log r| ~ 2`` the gap between adjacent
    doubles is below ``ulp(log r)``, so ``1e100`` and ``nextafter(1e100)`` are
    distinct factors with an identical logarithm.  Comparing log rows on one
    side and factor rows on the other would refuse a repeated node in the
    workbook and collapse it on the sheet -- the exporter-refuses/sweep-accepts
    fork, in the guard written to close the reverse of it.

    ``_nearest_grid_index`` is a binary search, so a descending or unsorted
    axis would silently map a risk onto a non-nearest node -- and the exporter
    preserves whatever order a reconstruction supplies without a monotonicity
    gate. Sorting rather than refusing, because the set of cells is unchanged:
    every factor a reader can look up off the exported block is still here,
    and the lookup that finds it is now the documented one.

    A REPEATED node is settled here too, by ``_distinct_grid_nodes``: the set of
    cells a reader can look up is what matters, and two nodes printing one key
    are either the same cell twice or a lookup with no answer.

    A non-finite or empty axis IS refused, because there is no order that
    rescues it.  ``np.argsort`` puts a ``NaN`` last, the binary search then
    compares against it and gets ``False`` for every finite risk above the
    last real node, and that risk is priced off the ``NaN``-keyed cell -- a
    cell the exported block prints as the string ``nan``, which no reader can
    find themselves in.  Both sides normalise through here, so the refusal
    reaches the workbook and the sheet together.
    """
    for axis, which in ((axis1, "x1"), (axis2, "x2")):
        if axis.size == 0:
            raise ValueError(
                f"A reconstructed interaction grid has an empty {which} axis; "
                "a grid with no nodes is not a lookup table."
            )
        if not np.all(np.isfinite(axis)):
            raise ValueError(
                f"A reconstructed interaction grid has a non-finite {which} axis; "
                "a risk has no nearest node among values that are not numbers, and "
                "the exported block would print the cell's key as 'nan'."
            )
    order1 = np.argsort(axis1, kind="stable")
    order2 = np.argsort(axis2, kind="stable")
    sorted1, sorted2 = axis1[order1], axis2[order2]
    printed = printed[np.ix_(order1, order2)]
    keep1 = _distinct_grid_nodes(sorted1, printed, "x1")
    keep2 = _distinct_grid_nodes(sorted2, printed.T, "x2")
    return order1[keep1], order2[keep2]


def _ascending_grid(
    axis1: NDArray, axis2: NDArray, surface: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """``_grid_lookup_index`` applied to one surface, for a caller holding only it."""
    index1, index2 = _grid_lookup_index(axis1, axis2, surface)
    return axis1[index1], axis2[index2], surface[np.ix_(index1, index2)]


def _distinct_grid_nodes(axis: NDArray, slices: NDArray, which: str) -> NDArray:
    """First-occurrence mask, refusing a repeated node that carries two factors.

    The exported block is keyed on axis VALUES, so a repeated coordinate prints
    the same key twice.  ``_nearest_grid_index`` bisects and resolves the tie to
    one of the copies, but nothing the workbook carries says which -- a reader
    holding a risk finds two rows under its nearest key and no way to tell which
    factor the sheet measured.  Unlike an axis merely out of order, no ordering
    rescues that, so it is refused.

    A repeat whose copies carry the SAME factor is a different thing: either row
    answers the lookup identically, so nothing is ambiguous and refusing would
    reject an export with nothing wrong with it.  Those collapse to one node --
    the set of distinct cells is unchanged, and a reader is spared checking that
    two rows under one key agree.

    ``axis`` is sorted and finite by the time this runs, so equal values are
    adjacent and ``==`` decides them; ``slices`` is the surface indexed along
    that axis, so ``slices[i]`` is the factor row printed against ``axis[i]``.
    """
    repeated = np.empty(axis.shape, dtype=bool)
    repeated[:1] = False
    repeated[1:] = axis[1:] == axis[:-1]
    if not np.any(repeated):
        return np.ones(axis.shape, dtype=bool)
    at = np.flatnonzero(repeated)
    # Consecutive comparison is enough: a run is identical throughout exactly
    # when each member equals the one before it.  ``equal_nan`` because a
    # reconstruction may carry a ``NaN`` cell, and two NaNs print the same key
    # and the same string, so they are not what makes a repeat ambiguous.
    rows = np.asarray(slices, dtype=np.float64)
    if not np.array_equal(rows[at], rows[at - 1], equal_nan=True):
        raise ValueError(
            f"A reconstructed interaction grid has a repeated {which} axis node whose "
            "copies carry different factors; the exported block would print the same "
            "key twice and a reader could not tell which of them the nearest-node "
            "lookup used."
        )
    return ~repeated


def _nearest_grid_index(grid: NDArray, x: NDArray) -> NDArray:
    """Index of the closest grid node, ties to the lower index.

    The exported interaction block is keyed on the grid's axis VALUES, not on
    intervals, so a consumer holding a raw risk has no bin to fall into and the
    only lookup the sheet supports is the nearest printed axis value on each
    axis. This is that rule, so what the impact sweep measures is the factor a
    reader will actually apply.
    """
    grid = np.asarray(grid, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if len(grid) < 2:
        return np.zeros(len(x), dtype=np.intp)
    right = np.clip(np.searchsorted(grid, x), 1, len(grid) - 1)
    take_left = (x - grid[right - 1]) <= (grid[right] - x)
    return np.where(take_left, right - 1, right).astype(np.intp)


def _population_share(model, name: Hashable, spec, x: NDArray) -> NDArray | float:
    """Return what ``sz`` terms add to main curve ``name`` at ``x``, or 0.0 when none apply."""
    from superglm.features.factor_smooth import population_curve_shift

    return population_curve_shift(
        name, spec, x, model._interaction_specs, model._groups, model.result.beta
    )


def _reported_curve(model, name: str, spec, own: NDArray, x: NDArray) -> NDArray:
    """Return main curve ``name`` as reported at ``x``: its own coefficients plus any ``sz`` share."""
    from superglm.model import base

    return base._score_feature(spec, x, beta=own) + _population_share(model, name, spec, x)


def _weighted_correlation(x: NDArray, y: NDArray, weights: NDArray) -> float:
    """Correlation under frequency mass or unit physical-row mass."""
    positive = weights > 0.0
    x_active = np.asarray(x[positive], dtype=np.float64)
    y_active = np.asarray(y[positive], dtype=np.float64)
    # Correlation is invariant to positive scale; scaling to unit max keeps the
    # squared deviations finite for means near the top of the float64 range.
    x_active = x_active / np.max(np.abs(x_active))
    y_active = y_active / np.max(np.abs(y_active))
    # Constant predictions up to floating-point rounding have no defined correlation.
    if min(np.ptp(x_active), np.ptp(y_active)) <= 64 * np.finfo(np.float64).eps:
        return float("nan")
    mass = np.asarray(weights[positive], dtype=np.float64)
    mass /= np.sum(mass, dtype=np.float64)
    x_centered = x_active - float(np.sum(mass * x_active))
    y_centered = y_active - float(np.sum(mass * y_active))
    variance_x = float(np.sum(mass * x_centered**2))
    variance_y = float(np.sum(mass * y_centered**2))
    if variance_x <= 0.0 or variance_y <= 0.0:
        return float("nan")
    correlation = float(np.sum(mass * x_centered * y_centered) / np.sqrt(variance_x * variance_y))
    return float(np.clip(correlation, -1.0, 1.0))


def discretization_impact(
    model: SuperGLM,
    X: FrameLike,
    y: NDArray,
    sample_weight: NDArray | None = None,
    *,
    offset: NDArray | None = None,
    n_bins: int = 100,
    bin_strategy: str = "exposure_quantile",
    features: list[str] | None = None,
    band_se: float = 1.0,
    band_max_error: float = 0.10,
    _offset_delta: NDArray | None = None,
    _scores: dict[str | None, NDArray] | None = None,
) -> DiscretizationResult:
    """Analyse the impact of discretizing the smooth terms of a fit.

    For each spline/polynomial feature, the smooth per-observation
    log-relativity is replaced with a family-appropriate bin average. For each
    continuous-by-continuous interaction it is replaced with the value at the
    nearest node of the ``n_bins``-per-axis grid the rating-table export ships
    -- a SAMPLING rather than an averaging, because that block is keyed on axis
    values and a consumer's only available lookup is the nearest one.
    Predictions are recomputed and compared to the originals. Under a log
    link the approximated mean is not clipped, because the workbook's product
    is not, and one that is non-finite or zero raises ``OverflowError``.

    Both are covered because both are approximations the exported workbook
    carries, and reporting one without the other understates how far the table
    sits from the model. The returned ``metrics`` are joint over everything
    discretized in the call, which is the error a consumer applying the whole
    table actually gets.

    Under ``weight_semantics="frequency"`` ``sample_weight`` is replication
    mass: bin geometry, bin averages, mean prediction change, and prediction
    correlation match literal integer row replication. Zero-frequency rows
    retain predictions and physical ``n_obs`` entries but cannot change bin
    geometry or summary metrics. Under ``"prior"`` the weights are precisions:
    they weight deviance and the displayed ``sample_weight`` totals, while bin
    geometry, bin averages, and pure prediction-comparison summaries use
    positive-weight physical rows. A Tweedie fit under ``"prior"`` additionally
    requires them finite and strictly positive.

    Parameters
    ----------
    model : SuperGLM
        A fitted SuperGLM model.
    X : pandas or eager Polars DataFrame
        Data used for analysis (typically training data).
    y : NDArray
        Response variable.
    sample_weight : NDArray, optional
        Nonnegative observation weights, read under the model's declared
        ``weight_semantics``; a Tweedie fit under ``"prior"`` requires them
        strictly positive. Defaults to ones.
    offset : NDArray, optional
        Link-scale offset aligned to ``X``. Used when comparing original and
        discretized predictions for offset-fitted models.
    n_bins : int, default 100
        Bin budget per feature (or hard maximum band count under ``"exact"``).
        Under non-``"exact"`` strategies, splitting bands that exceed
        ``band_max_error`` can increase the band count beyond ``n_bins``.
        Where a spline-by-categorical interaction is on a stretch of the
        feature, an edge at each stretch end keeps every bin on one side of it;
        each adds at most one bin to ``n_bins``, but counts towards the maximum
        under ``"exact"``, which raises ``ValueError`` when it cannot hold them.
    bin_strategy : str, default "exposure_quantile"
        Binning strategy: ``"exposure_quantile"``, ``"uniform"``,
        ``"winsorized"``, or ``"exact"``. ``"exposure_quantile"`` places edges
        at equal geometry-weight mass; ``"uniform"`` uses equal-width bins;
        ``"winsorized"`` uses geometry-weight quantiles on the interior
        ``[p5, p95]`` with dedicated tail bins (under either of these two
        strategies, a whole-number column with at most ``n_bins`` distinct
        values gets one band for each value); ``"exact"`` chooses the fewest
        bands that keep every positive-weight observed value's band average in
        ``X`` within ``min(band_se * SE, log(1 + band_max_error))`` of the curve
        (not unobserved values between them, where the curve can bend), then the
        least weighted squared error, with ``n_bins`` as the maximum band
        count. When that is too few, every tolerance is widened by the least
        factor that fits and ``band_diagnostics`` reports it. A
        spline-by-categorical interaction named in ``features`` is banded with
        its covariate's main effect: one set of bands holds the main effect
        and each level's total relativity (main effect plus the level's
        deviation, with its own standard error) within their limits, and the
        cells are the bands' weighted means of the deviations. Where the main
        effect is not named the bands hold the deviations themselves. With
        several such interactions on one covariate, every combination of their
        levels that occurs among positive-weight rows is held within its limit
        too. Geometry weight means replication mass under the frequency
        contract and unit mass per positive-weight physical row under the
        prior contract.
    features : list[str], optional
        Subset of names to discretize: spline/polynomial features, and
        continuous-by-continuous interaction names as they appear in
        ``model._interaction_order``. None means every one of both. A
        spline-by-categorical interaction is discretized only when named: its
        rating-table block bins the spline covariate, and the sweep measures
        that table. A varying slope along a spline covariate behaves the same way.
        A ``FactorSmooth`` is tabulated the same way when named, except under
        ``bin_strategy="exact"`` (raises ``ValueError``) or when a
        ``basis="sz"`` term has levels whose own curves the data do not
        identify (raises ``ValueError`` under every strategy).
    band_se : float, default 1.0
        Under ``"exact"``: the tolerance in pointwise standard errors of the
        term's log relativity (native centering).
    band_max_error : float, default 0.10
        Under ``"exact"``: the largest relative error of a band factor against
        the curve. Under other strategies: the relative curve variation across a
        band above which the band is split, provided it also exceeds four times
        an even share of the curve's total variation over ``n_bins``.
        Applies only to multiplicative links (log, floored log and logit). On
        additive links, terms carry link-scale units so this option is ignored
        (passing a non-default value emits a warning): ``band_se`` alone limits
        ``"exact"`` banding, and the even-share rule alone splits bands under
        other strategies.

    Returns
    -------
    DiscretizationResult
    """
    frame = as_eager_frame(X)
    result = model.result  # raises if not fitted
    unidentified = unidentified_factor_smooths(model)
    n = len(frame)
    if n == 0:
        raise ValueError("X and y must be non-empty")

    from superglm.distributions import validate_response
    from superglm.model.input_validation import _finite_vector, rows_of, validate_prediction_offset

    y = _finite_vector("y", y, n, require_nonempty=True)
    validate_response(y, model._distribution)
    y, trials = rows_of(model, y, sample_weight)
    evaluation_weight, geometry_weight = _validated_discretization_weights(model, trials, n)
    if offset is not None:
        offset = validate_prediction_offset(offset, n, frame=as_eager_frame(X))
    # The model's own offset as a column when a term reads it, as fit and predict read it.
    frame = as_eager_frame(offset_frame(model, X, offset))
    if isinstance(n_bins, bool) or not isinstance(n_bins, int | np.integer) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins!r}")
    n_bins = int(n_bins)
    require_bin_strategy(bin_strategy)
    # Checked under every strategy, as the export does: the defaults are valid.
    band_se = _positive_finite("band_se", band_se)
    band_max_error = _positive_finite("band_max_error", band_max_error)

    beta = result.beta
    from superglm._utils import weighted_row_sum
    from superglm.links import is_multiplicative, stabilize_eta
    from superglm.model import base

    shown, tail_rows = shown_on(model), pair_of(model._distribution, model._link).tail_rows
    if _scores is None:  # Rating-table export warns once up front before sweeping.
        say_max_error_unread(model, band_max_error)
    plan = base._prediction_plan(model)
    terms_by_name = {term["name"]: term for term in plan["features"]}
    interaction_terms = {term["name"]: term for term in plan["interactions"]}

    def _interaction_beta(name: str) -> NDArray:
        term = interaction_terms.get(name)
        if term is None:
            raise RuntimeError(f"prediction plan does not define fitted interaction {name!r}")
        return beta[np.asarray(term["beta_idx"], dtype=np.intp)]

    # Classifying an interaction means reconstructing it, and the loop below
    # needs the same surface at the same ``n_bins`` -- so it is kept rather
    # than built twice. On the ``PolynomialInteraction`` path a reconstruction
    # allocates a dense ``(n_points**2, n1*n2)`` array, so the second one was
    # not free.
    grids: dict[str, dict | None] = {}

    def _grid_for(name: str) -> dict | None:
        if name not in grids:
            ispec = model._interaction_specs[name]
            # Surface reconstruction evaluates exp(log_relativity), which additive tables ignore.
            with np.errstate(over="ignore" if shown.adds else None):
                grids[name] = _grid_reconstruction(
                    ispec, _interaction_beta(name), n_bins, grid_nodes(model, ispec, n_bins)
                )
        return grids[name]

    # Determine which terms to discretize. Two namespaces, because a
    # continuous-by-continuous interaction is approximated by the same export
    # and by the same ``n_bins``, and leaving it out understates the answer.
    target_features: list[str] = []
    target_interactions: list[str] = []
    # Named explicitly only: ``features=None`` keeps meaning the main effects and
    # the sampled grids, so a model carrying one of these reports what it did
    # before.  The rating-table export names the ones it ships.
    target_spline_categorical: list[str] = []
    if features is not None:
        # De-duplicated, order preserved. A repeated name used to add its
        # replacement delta once per occurrence while writing one table, so
        # ``features=["age:density", "age:density"]`` reported twice the
        # discretisation error of a block the workbook ships once.
        features = list(dict.fromkeys(features))
        for name in features:
            if name in model._specs:
                if not _is_continuous_feature(model, name):
                    raise ValueError(
                        f"Feature '{name}' is not a spline or polynomial — "
                        "only continuous features can be discretized."
                    )
                target_features.append(name)
            elif name in unidentified:
                raise ValueError(
                    f"Cannot measure rating-table impact for {unidentified[name]}: the data do not "
                    "identify their own curves, so predict() uses another curve and no rating table "
                    "can be built for this term. Group those levels with similar ones, refit with "
                    "basis='fs', or leave the term out of features."
                )
            elif name in model._interaction_specs:
                if _grid_for(name) is not None:
                    target_interactions.append(name)
                elif is_spline_categorical(model._interaction_specs[name]):
                    target_spline_categorical.append(name)
                else:
                    raise ValueError(
                        f"Interaction '{name}' is not continuous-by-continuous — "
                        "only interactions exported as a sampled grid, or a "
                        "spline-by-categorical one exported as a binned table, can be "
                        "discretized."
                    )
            else:
                raise ValueError(f"Unknown feature: {name}")
    else:
        target_features = [
            name for name in model._feature_order if _is_continuous_feature(model, name)
        ]
        target_interactions = [
            name for name in model._interaction_order if _grid_for(name) is not None
        ]

    refuse_exact_factor_smooths(model, target_spline_categorical, bin_strategy)
    from superglm.model.input_validation import validate_x_columns

    required = list(
        dict.fromkeys(
            target_features
            + [
                parent
                for name in (*target_interactions, *target_spline_categorical)
                for parent in model._interaction_specs[name].parent_names
            ]
        )
    )
    frame.require_columns(tuple(required))
    validate_x_columns(frame, required, model._specs)
    # predict's predictor, without its warning (#440 review): the deltas below
    # read only the binned main effects and continuous interactions. Its means
    # are predict's (``base.response_mean``).
    # Per-row unbinned values invariant across bin counts: raw linear predictor under
    # None and each binned term's contribution under its name, shared across an export sweep.
    scores = _scores
    if scores is None:
        scores = {None: base.predict_eta_raw_exact(model, frame, offset, warn=False)}
    eta_raw = scores[None]

    def scored(term: dict[str, Any]) -> NDArray:
        if term["name"] not in scores:
            scores[term["name"]] = base._score_prediction_term_exact(term, frame, beta)
        return scores[term["name"]]

    # Score spline-by-categorical terms first while few other cached arrays are live,
    # as their temporary evaluation arrays dominate peak memory.
    for name in target_spline_categorical:
        if not has_ordinal_parent(model, interaction_terms[name]["spec"]):
            scored(interaction_terms[name])

    def means(eta: NDArray) -> tuple[NDArray, NDArray, NDArray[np.bool_]]:
        """Return ``(predicted_mean, deviance_mean, missing_mask)`` at ``eta``."""
        scored_on, missing = base._response_mean_and_missing(model, eta)
        # On tail-preserving binary links, deviance uses clipped means while predict() does not.
        read = base.predicted_mean(model, eta, warn=False) if tail_rows else scored_on
        return read, scored_on, missing

    original_predictions, original_scored_on, no_mean = means(eta_raw)
    # A weighted row the fitted terms give no mean is left out, from the bins too, as at
    # weight zero, and named: the comparison is the same for every term without it.
    left_out = no_mean & (evaluation_weight != 0.0)
    if np.any(left_out):
        if not np.any(evaluation_weight[~left_out]):
            base.require_priced_rows(
                model, original_predictions, evaluation_weight, "the comparison", missing=no_mean
            )
        warn_caller(base.left_out_message(model, left_out, "discretization_impact"))
        evaluation_weight = np.where(left_out, 0.0, evaluation_weight)
        geometry_weight = np.where(left_out, 0.0, geometry_weight)

    # For each target feature, compute the delta (binned - smooth)
    tables: dict[str, pd.DataFrame] = {}
    band_diagnostics: dict[str, dict[str, float]] = {}
    # The rating-table export bins a requested offset itself and passes the
    # change in its log factor, which joins the fitted terms' changes.
    total_delta = np.zeros(n) if _offset_delta is None else np.array(_offset_delta, dtype=float)
    # Under "exact" a covariate's main effect and the spline-by-categorical
    # interactions on it are read on ONE set of bands, so the table keys them
    # alike and every curve it approximates keeps its limit (_joint_exact_bands).
    companions = (
        banding_companions(model, target_spline_categorical) if bin_strategy == "exact" else {}
    )
    joint_bands: dict[str, _ExactBands] = {}

    def _companion_terms(
        covariate: str, rows: NDArray[np.bool_] | slice
    ) -> list[tuple[str, Any, NDArray, Callable[[], NDArray]]]:
        from superglm.features.ordered_categorical import resolve_interaction_parent_of

        def labels_of(term: str) -> Callable[[], NDArray]:
            # The categorical's value at each row, resolved as the term's scores are.
            def labels() -> NDArray:
                spec = interaction_terms[term]["spec"]
                _, right_spec = interaction_terms[term].get("parent_specs", (None, None))
                return resolve_interaction_parent_of(
                    spec, right_spec, frame.column_array(spec.parent_names[1])
                )[1][rows]

            return labels

        return [
            (term, interaction_terms[term]["spec"], _interaction_beta(term), labels_of(term))
            for term in companions.get(covariate, [])
        ]

    for name in target_features:
        x_raw = numbers_of(model._specs[name], frame.column_array(name))
        x_raw = on_table(model._specs[name], x_raw)
        # Blank rows sit outside every rating band and incur no banding error.
        rows = valued(model._specs[name], x_raw)
        x_raw, band_geometry, band_weight = (
            x_raw[rows],
            geometry_weight[rows],
            evaluation_weight[rows],
        )
        require_value(name, band_geometry)

        # Per-observation smooth log-relativity for this feature
        term = terms_by_name.get(name)
        if term is None:
            raise RuntimeError(f"prediction plan does not define fitted term {name!r}")
        beta_feature = beta[np.asarray(term["beta_idx"], dtype=np.intp)]
        # Score the reported curve (main effect plus any sz population share): beside
        # levels without their own curve, the main effect alone is unidentified.
        main_at = partial(_reported_curve, model, name, term["spec"], beta_feature)
        log_rel_smooth = scored(term)[rows] + _population_share(model, name, term["spec"], x_raw)

        # Compute bin edges using the selected strategy
        if bin_strategy == "exact":
            banded = joint_bands[name] = _joint_exact_bands(
                model,
                name,
                x_raw,
                log_rel_smooth,
                band_geometry,
                _companion_terms(name, rows),
                main_at=main_at,
                max_bands=n_bins,
                band_se=band_se,
                band_max_error=band_max_error,
            )
            edges, exact_factors = banded.edges, banded.main_factors
            band_diagnostics.update(banded.diagnostics)
        else:
            ends = stretch_ends(model, name, x_raw, n_bins)
            edges = rating_edges(
                model, name, x_raw, band_geometry, n_bins, bin_strategy, band_max_error, ends
            )
            exact_factors = None
        actual_n_bins = len(edges) - 1

        # Assign observations to bins
        bin_idx = np.digitize(x_raw, edges, right=False)
        # digitize returns 1-based; clip to valid range
        bin_idx = np.clip(bin_idx, 1, actual_n_bins) - 1

        bin_n_obs = np.bincount(bin_idx, minlength=actual_n_bins)
        bin_weight = np.bincount(bin_idx, weights=band_weight, minlength=actual_n_bins)
        if exact_factors is None:
            # Replication-weighted under the frequency contract; physical-row mean under
            # the prior one. Scaled by the largest, which only ratios see: a weight near
            # the largest double would overflow weight * value.
            top = band_geometry.max()
            mass = np.bincount(bin_idx, weights=band_geometry / top, minlength=actual_n_bins)
            moment = np.bincount(
                bin_idx, weights=band_geometry / top * log_rel_smooth, minlength=actual_n_bins
            )
            # A bin that holds no row of positive weight carries the curve inside it.
            empty = mass == 0.0
            bin_log_rel = moment / np.where(empty, 1.0, mass)
            if np.any(empty):
                inside = _points_inside(edges, ends.whole)[empty]
                bin_log_rel[empty] = main_at(ends.on_curve(inside))
        else:
            # Exact bands export the factors they were certified with, one per band,
            # rather than a re-averaged copy that can differ by a rounding.
            bin_log_rel = np.asarray(exact_factors, dtype=np.float64)

        # Build rating table
        tables[name] = pd.DataFrame(
            {
                "bin_from": edges[:-1],
                "bin_to": edges[1:],
                "relativity": shown.to_display(bin_log_rel),
                "log_relativity": bin_log_rel,
                "n_obs": bin_n_obs,
                "sample_weight": bin_weight,
            }
        )

        # Per-observation delta: replace smooth with bin mean
        binned_log_rel = bin_log_rel[bin_idx]
        total_delta[rows] += binned_log_rel - log_rel_smooth

    # Interactions: sampled at grid nodes rather than averaged over bins, so
    # the per-observation replacement is the node a consumer's lookup lands on.
    from superglm.features.ordered_categorical import resolve_interaction_parent_of

    interaction_tables: dict[str, pd.DataFrame] = {}

    for name in target_interactions:
        term = interaction_terms[name]
        beta_term = _interaction_beta(name)
        log_rel_exact = scored(term)

        # The same grid the export ships, at the same resolution: ``n_bins``
        # nodes per axis. Reading it back from the spec rather than
        # re-deriving it is what makes the measured error the EXPORTED error.
        ispec = term["spec"]
        grid = _grid_for(name)
        if grid is None:
            raise RuntimeError(
                f"Interaction {name!r} was classified as a sampled grid but its "
                "reconstruction no longer carries one."
            )
        # From ``relativity``, which is the field ``_continuous_interaction_block``
        # prints, rather than from ``log_relativity`` beside it.  For the two
        # built-ins the pair is consistent to an ulp, but a custom reconstructor
        # can return two surfaces that disagree, and then measuring the one the
        # workbook does NOT ship would report error for a table nobody holds.
        axis1 = np.asarray(grid["x1"], dtype=np.float64)
        axis2 = np.asarray(grid["x2"], dtype=np.float64)
        relativity = orient_grid_surface(name, axis1, axis2, grid["relativity"])
        surface = _grid_log_surface(name, axis1, axis2, grid, relativity, amounts=shown.adds)
        # Ascending, because the nearest-node search is a binary search and the
        # exporter applies no monotonicity gate to a supplied axis. Sorting the
        # surface with its axes leaves the set of cells -- and so every factor a
        # reader can look up -- unchanged.
        # Decided on ``relativity`` -- the factor the workbook PRINTS -- and
        # applied to the log surface, so the exporter and the sweep refuse the
        # same grids rather than the sweep deciding on a logarithm that is
        # coarser than the factor it came from.
        index1, index2 = _grid_lookup_index(axis1, axis2, surface if shown.adds else relativity)
        axis1, axis2 = axis1[index1], axis2[index2]
        surface = surface[np.ix_(index1, index2)]

        # Through the same parent resolution prediction and design assembly
        # use.  A spline-mode ``OrderedCategorical`` parent contributes its
        # inner spline on MAPPED SCORES, so the frame holds level labels while
        # the grid axis is in score space; reading the column as float64
        # directly raised ``could not convert string to float`` and took every
        # rating-table export of such a model down with it.
        parent1, parent2 = term["parent_names"]
        # The exporter's rule for whether a grid is a lookup, applied here so
        # the two decline the same terms.  Without it the label column reached
        # ``np.asarray(..., dtype=np.float64)`` below and the whole export died
        # on ``could not convert string to float``.
        offender = unpositionable_grid_parent(ispec, model._specs)
        if offender is not None:
            raise NotImplementedError(
                f"Interaction {name!r} reconstructs a numeric grid, but its parent "
                f"{offender!r} is a Categorical whose values have no position on a "
                "grid axis, so the surface is not a lookup table for it. Use an "
                "OrderedCategorical parent, whose level scores do have positions, "
                "or reconstruct the term as a cell table."
            )
        left_spec, right_spec = term.get("parent_specs", (None, None))
        _, values1 = resolve_interaction_parent_of(ispec, left_spec, frame.column_array(parent1))
        _, values2 = resolve_interaction_parent_of(ispec, right_spec, frame.column_array(parent2))
        values1, values2 = (np.asarray(x, dtype=np.float64) for x in (values1, values2))
        rows = paired(ispec, values1, values2)
        index1 = _nearest_grid_index(axis1, values1[rows])
        index2 = _nearest_grid_index(axis2, values2[rows])
        total_delta[rows] += surface[index1, index2] - log_rel_exact[rows]

        n_cells = len(axis1) * len(axis2)
        cell = index1 * len(axis2) + index2
        label1, label2 = _axis_column_labels(parent1, parent2)
        interaction_tables[name] = pd.DataFrame(
            {
                label1: np.repeat(axis1, len(axis2)),
                label2: np.tile(axis2, len(axis1)),
                "relativity": shown.to_display(surface).ravel(),
                "log_relativity": surface.ravel(),
                "n_obs": np.bincount(cell, minlength=n_cells),
                "sample_weight": np.bincount(
                    cell, weights=evaluation_weight[rows], minlength=n_cells
                ),
            }
        )

    # A spline-by-categorical interaction is binned on its spline covariate, giving
    # one factor per rating band and level. Under strategies other than exact banding,
    # each cell holds its level's curve at the band representative; under every strategy
    # each row takes its value from its cell in the exported table.
    for name in target_spline_categorical:
        term = interaction_terms[name]
        beta_term = _interaction_beta(name)
        if has_ordinal_parent(model, term["spec"]):
            # Tabulated per level of the ordinal parent, at its scores: the
            # table is the term itself, so the replacement moves nothing.
            ordinal_labels, log_deviation = ordinal_parent_cells(model, term["spec"], beta_term)
            non_base = [str(level) for level in term["spec"].banded_levels]
            interaction_tables[name] = pd.DataFrame(
                {
                    "parent_level": np.repeat(
                        np.asarray(ordinal_labels, dtype=object), len(non_base)
                    ),
                    "level": np.tile(non_base, len(ordinal_labels)),
                    "relativity": shown.to_display(log_deviation).ravel(),
                    "log_relativity": log_deviation.ravel(),
                }
            )
            continue
        log_rel_exact = scored(term)
        ispec = term["spec"]
        parent1, parent2 = term["parent_names"]
        _, right_spec = term.get("parent_specs", (None, None))
        _, labels = resolve_interaction_parent_of(ispec, right_spec, frame.column_array(parent2))
        axis = axis_term(ispec)
        parent = model._specs.get(axis)
        x_values = on_table(parent, numbers_of(parent or ispec, frame.column_array(parent1)))
        rows = paired(ispec, x_values)
        x_values, labels, log_rel_exact = x_values[rows], labels[rows], log_rel_exact[rows]
        if bin_strategy == "exact":
            # A band carries the weighted mean of the level's deviation, the
            # cell that keeps main + cell the level's certified band factor,
            # not the curve at a point.  The bands are the main effect's: they
            # were solved with it above, or here when the main effect is not
            # binned in this call and the deviations are banded alone.
            if parent1 not in joint_bands:
                banded = joint_bands[parent1] = _joint_exact_bands(
                    model,
                    parent1,
                    x_values,
                    None,
                    geometry_weight[rows],
                    _companion_terms(parent1, rows),
                    max_bands=n_bins,
                    band_se=band_se,
                    band_max_error=band_max_error,
                )
                band_diagnostics.update(banded.diagnostics)
            edges = joint_bands[parent1].edges
            log_deviation = joint_bands[parent1].cells[name]
        else:
            edges, log_deviation = spline_categorical_bins(
                model,
                ispec,
                beta_term,
                x_values,
                geometry_weight[rows],
                n_bins,
                bin_strategy,
                band_max_error,
            )
        band = np.clip(np.digitize(x_values, edges, right=False), 1, len(edges) - 1) - 1
        total_delta[rows] += ispec.banded_deviation(band, labels, log_deviation) - log_rel_exact
        levels = [str(level) for level in ispec.banded_levels]
        n_levels = len(levels)
        interaction_tables[name] = pd.DataFrame(
            {
                "bin_from": np.repeat(edges[:-1], n_levels),
                "bin_to": np.repeat(edges[1:], n_levels),
                "level": np.tile(levels, len(edges) - 1),
                "relativity": shown.to_display(log_deviation).ravel(),
                "log_relativity": log_deviation.ravel(),
            }
        )

    # A log-link workbook multiplies its factors with no clip on the predictor
    # or the mean, so neither is clipped here: clipping would hide the error
    # where binning removes cancellation between terms.
    link, dist = model._link, model._distribution
    if is_multiplicative(link):
        with np.errstate(over="ignore", under="ignore"):
            predictions = np.exp(stabilize_eta(eta_raw, link) + total_delta)
        unusable = ~np.isfinite(predictions) | (predictions == 0.0)
        scored_on, binned_no_mean = predictions, no_mean
    else:
        # The binned predictor's means as predict forms them, its domain read on the raw
        # binned predictor before any clip: binning can move a row across ``eta = 0`` either
        # way.
        predictions, scored_on, binned_no_mean = means(eta_raw + total_delta)
        unusable = ~np.isfinite(predictions) & ~binned_no_mean
    if np.any(unusable):
        raise OverflowError(
            f"Discretizing at n_bins={n_bins} gives non-finite or zero predictions on "
            f"{np.count_nonzero(unusable)} rows, outside float64's range: the binned terms "
            "no longer cancel the way the fitted terms do. Increase n_bins or exclude those "
            "terms."
        )

    # A row only the binned terms leave with no mean makes the comparison unavailable,
    # rather than read without the rows binning prices worst.
    unpriced = binned_no_mean & ~no_mean & (evaluation_weight != 0.0)

    # Compute metrics
    deviance_original = weighted_row_sum(
        evaluation_weight, dist.deviance_unit, y, original_scored_on
    )
    summary_active = geometry_weight > 0.0
    if np.any(unpriced):
        warn_caller(
            f"Discretizing at n_bins={n_bins} leaves {np.count_nonzero(unpriced)} rows of "
            f"positive weight, which the fitted terms predict, with no predicted mean under the "
            f"{type(link).__name__} (row positions "
            f"{base._shown_positions(np.flatnonzero(unpriced))}): the binned predictor is "
            "past the link's domain there, so the comparison is unavailable (NaN) and "
            "metrics['rows_without_binned_mean'] counts them. Increase n_bins or exclude the "
            "terms that move them."
        )
        nan = float("nan")
        deviance_discretized = deviance_change = deviance_change_pct = nan
        max_abs_prediction_change_pct = mean_abs_prediction_change_pct = nan
        max_abs_prediction_change = mean_abs_prediction_change = nan
        prediction_correlation = nan
    else:
        deviance_discretized = weighted_row_sum(evaluation_weight, dist.deviance_unit, y, scored_on)
        deviance_change = deviance_discretized - deviance_original
        # When the original model fits the response without error, original deviance is
        # rounding noise: zero change is 0%, and any non-zero change has no percentage.
        if deviance_original > np.finfo(np.float64).eps * abs(deviance_change):
            deviance_change_pct = 100.0 * deviance_change / deviance_original
        else:
            deviance_change_pct = float("nan") if deviance_change else 0.0
        # Prediction-only summaries follow the geometry mass: replication rows
        # under the frequency contract, physical rows under the prior one.
        safe_orig = np.maximum(np.abs(original_predictions), 1e-300)
        abs_change = np.abs(predictions - original_predictions)
        abs_pct_change = abs_change / safe_orig * 100.0
        summary_weight = geometry_weight[summary_active]
        mean_abs_prediction_change = float(
            summary_weight @ abs_change[summary_active] / summary_weight.sum()
        )
        max_abs_prediction_change = float(np.max(abs_change[summary_active]))
        mean_abs_prediction_change_pct = float(
            np.average(abs_pct_change[summary_active], weights=summary_weight)
        )
        max_abs_prediction_change_pct = float(np.max(abs_pct_change[summary_active]))
        prediction_correlation = _weighted_correlation(
            original_predictions, predictions, geometry_weight
        )

    metrics = {
        "deviance_original": deviance_original,
        "deviance_discretized": deviance_discretized,
        "deviance_change": deviance_change,
        "deviance_change_pct": deviance_change_pct,
        "max_abs_prediction_change_pct": max_abs_prediction_change_pct,
        "mean_abs_prediction_change_pct": mean_abs_prediction_change_pct,
        "max_abs_prediction_change": max_abs_prediction_change,
        "mean_abs_prediction_change": mean_abs_prediction_change,
        "prediction_correlation": prediction_correlation,
    }
    if np.any(unpriced):
        metrics["rows_without_binned_mean"] = float(np.count_nonzero(unpriced))

    return DiscretizationResult(
        tables=tables,
        predictions=predictions,
        original_predictions=original_predictions,
        metrics=metrics,
        interaction_tables=interaction_tables,
        band_diagnostics=band_diagnostics,
    )
