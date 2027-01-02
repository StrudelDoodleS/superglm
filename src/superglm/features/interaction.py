"""Interaction features for SuperGLM.

Eight interaction types covering all supported feature combinations:

- SplineCategorical: per-level spline curves (varying coefficient)
- PolynomialCategorical: per-level polynomial curves (varying coefficient)
- NumericCategorical: per-level slopes (varying slope)
- CategoricalInteraction: cross-product indicator columns
- NumericInteraction: product of two numerics
- PolynomialInteraction: cross-product of two polynomial bases
- TensorInteraction: ti()-style tensor product spline interaction
- SplineNumeric: slope of a number varying smoothly along a spline curve
"""

from __future__ import annotations

import copy
import functools
import inspect
import itertools
import warnings
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import partial, wraps
from typing import Any, cast

import numpy as np
import numpy.random
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray

from superglm._roundoff import PENALTY_RANK_CUT
from superglm._warn import quiet_warnings, warn_feature
from superglm.features import _basis_kernels
from superglm.features._interaction_rules import (
    Side,
    _table_rows,
    interaction_rules,
    level_rows,
    level_side,
    spline_coefficients,
    spline_side,
)
from superglm.features._spline_build import (
    _rows_identify_null_products,
    counted_rows,
    declared_null_coordinates,
    tensor_marginal_info,
)
from superglm.features._spline_config import SplineOptionWarning
from superglm.features._spline_knots import knot_geometry_data
from superglm.features._spline_penalties import _gapped_rank, structural_penalty_ranks
from superglm.features._spline_ranges import constraint_null_space
from superglm.features._spline_runtime import bin_knots
from superglm.features._spline_select import _certified_range, _null_mask
from superglm.features._stretch import (
    Ends,
    binned_by_side,
    checked_stretch,
    held_taper,
    margins_on_stretches,
    no_stretch,
    stretch_rows,
    stretch_text,
    stretch_words,
    weights_inside,
)
from superglm.features.categorical import (
    _UNSEEN_POLICIES,
    _codes_against,
    _refuse_unseen_categorical_levels,
    _resolve_categorical_labels,
    _route_unseen_to_group,
    _validate_missing_only,
    _warn_unseen_routed,
)
from superglm.features.constraint import (
    ConstraintRules,
    ConstraintSpec,
    _fmt,
    reaches_interactions,
    rules_of,
)
from superglm.features.given_curve import (
    GivenCurve,
    by_level,
    closest_miss,
    given_slice,
    logs_of_pairs,
    side_by_side,
    weighed,
)
from superglm.features.missing import (
    LEVEL,
    Blank,
    coded_support,
    factor_shares,
    level_parts,
    paired,
    unpaired,
)
from superglm.features.numeric import NumberScale, Numeric, number_scale
from superglm.features.points import to_find
from superglm.solvers.rank import SHARED_RANK_POLICY, _eigensolver_relative_bar
from superglm.types import (
    DiscreteTensorBuildResult,
    FeatureSpec,
    GroupInfo,
    GroupSlice,
    TensorMarginalInfo,
    TensorRawChannels,
)


def _zero_where_unpaired(read: Callable) -> Callable:
    """Wrap an interaction scorer to return 0 on rows where a continuous parent is blank.

    Checks for blanks only when a parent opted in (``_reads_blanks`` set at build).
    """

    @wraps(read)
    def evaluate(self, x1, x2, *rest):
        if not self._reads_blanks or not (gap := unpaired(x1, x2)).any():
            return read(self, x1, x2, *rest)
        rows = np.asarray(read(self, x1[~gap], x2[~gap], *rest))
        out = np.zeros((len(gap), *rows.shape[1:]), dtype=rows.dtype)
        out[~gap] = rows
        return out

    return evaluate


def _zero_at_blanks(spec: Any) -> Any:
    """Return a copy of a built parent whose blank-row design row is zeros for an interaction margin."""
    margin = copy.deepcopy(spec)
    if spec._blank is not None:
        margin._blank = Blank(False, None, 0, np.zeros(len(spec._blank.row)))
    return margin


def _categorical_build_labels(x: NDArray, cat_spec, *, context: str) -> NDArray:
    """Resolve fit labels only when the categorical parent is grouped.

    An ungrouped parent has already validated and learned this same fit column,
    so its interaction build preserves the original normalization-only path.
    Grouped parents still need the raw -> collapsed -> fitted-domain contract.
    """
    if cat_spec._grouping is None:
        return np.asarray(x).ravel()
    return _resolve_categorical_labels(
        x,
        cat_spec._grouping,
        known_levels=set(cat_spec._levels),
        context=context,
    )


def _categorical_predict_labels(
    x: NDArray,
    *,
    grouping,
    universe: list,
    unseen: str,
    context: str,
) -> NDArray:
    """Resolve predict labels for a derived term under its PARENT's policy.

    The known set is the parent's whole level universe, not the levels that earned
    a design column: a level pinned to base is known.  A label matching no emitted
    level codes as ``-1`` and contributes zero, which is base routing, so
    ``unseen="base"`` only has to stop erroring and name what it let through.  A
    group policy routes those rows to the group's label, as the parent does.
    """
    if unseen not in _UNSEEN_POLICIES:
        return _route_unseen_to_group(x, grouping, universe, unseen)
    if unseen == "base" and grouping is not None:
        return _route_unseen_to_group(x, grouping, universe, None)
    x = _resolve_categorical_labels(
        x,
        grouping,
        known_levels=set(universe) if unseen == "error" else None,
        context=context,
    )
    codes = _codes_against(x, universe)
    if unseen == "error":
        if np.any(codes < 0):
            _refuse_unseen_categorical_levels(
                set(x[codes < 0].tolist()), set(universe), context=context
            )
    else:
        # The policy governs unknown LEVELS only. A NaN is still a broken
        # column and still says so.
        _validate_missing_only(x, context=context)
        _warn_unseen_routed(x, codes)
    # Equality-mask consumers need the fitted label objects, including when
    # the lookup accepts another spelling (for example a datetime string).
    # Keep numeric masks vectorized when conversion preserves every level.
    # Mixed string/numeric universes must not be coerced to strings, and a
    # mixed numeric universe may contain an integer a float cannot represent.
    levels = np.asarray(universe)
    if levels.dtype.kind in "biuf" and np.all(codes >= 0):
        if all(level == converted for level, converted in zip(universe, levels.tolist())):
            return levels[codes]
    # The final NaN slot is the unmatched marker for code -1 on the base route.
    return np.asarray([*universe, np.nan], dtype=object)[codes]


def _level_labels(pair: Any, x_cat: NDArray) -> NDArray:
    """Resolve predict labels of the factor of a pair with one curve or slope per level."""
    return _categorical_predict_labels(
        x_cat,
        grouping=pair._cat_grouping,
        universe=pair._cat_levels,
        unseen=pair._cat_unseen,
        context=pair.cat_name,
    )


def _restore_parent_policy(state: dict, prefix: str, non_base: str, base: str) -> None:
    """Give a derived term pickled before it carried its parent's policy that policy.

    ``{prefix}_grouping`` arrived in 0.18, ``{prefix}_levels`` and
    ``{prefix}_unseen`` in 0.26.  These defaults reproduce the older behaviour:
    validate against ``set(universe)`` with ``unseen="error"``.
    """
    state.setdefault(f"{prefix}_grouping", None)
    if f"{prefix}_levels" not in state:
        built = state.get(base, "") != ""
        state[f"{prefix}_levels"] = [state[base], *state.get(non_base, ())] if built else []
    state.setdefault(f"{prefix}_unseen", "error")


def interaction_spline_spec(
    spec,
    x: NDArray,
    n_knots_override: int | None = None,
    geometry_weight: NDArray | None = None,
    *,
    keep_ranges: bool = True,
    own_basis: bool = False,
):
    """The spline spec an INTERACTION marginal is built from.

    A main effect uses ``CubicRegressionSpline`` (a B-spline basis projected via
    Z); every interaction marginal instead uses ``CardinalCRSpline``, which is much
    closer to mgcv's ``bs="cr"`` geometry.  The routing belongs to interactions as
    a class, so ``TensorInteraction``, ``SplineCategorical`` and the screening
    probe share one basis and the probe cannot span directions the refit cannot
    build.  A default ``knot_strategy="uniform"`` parent is re-placed on quantiles
    (the placement the probe uses); an explicitly knotted or quantile parent is
    left alone.

    Returns *spec* unchanged for every other spline type, a subclass of
    ``CubicRegressionSpline`` among them (its basis is its own, so its
    interactions read it), for the cr configurations the cardinal basis
    cannot express, and with ``own_basis``: an interaction with a parent whose
    rules reach it (``.with_interactions``) builds every margin on its parent's
    own basis, whose functions are non-negative and sum to one, so a rule held
    at each coefficient holds between them.  The returned spec has its
    knots already placed on *x*; callers must store it and read the basis back from
    the stored copy, since a predict-time basis rebuilt from the original spec
    would disagree with the fitted design.
    """
    from superglm.features.spline import CubicRegressionSpline

    if own_basis or type(spec) is not CubicRegressionSpline or spec.period is not None:
        return spec

    # A select=True parent's double-penalty shrinkage lives in its own
    # identifiability projection; the cardinal spec is built with select=False, so
    # substituting would drop it and leave the design rank-deficient.
    if getattr(spec, "select", False):
        return spec
    # ``CardinalCRSpline`` penalises the integrated squared SECOND derivative only
    # (``_penalty_semantics="fixed"``, m > 2 rejected), so any other penalty order
    # keeps the parent's quadrature penalty.
    if getattr(spec, "_m_orders", (2,)) != (2,):
        return spec
    # Polynomial ranges are equality constraints on the parent's own basis
    # (``_constraint_rows``) that the cardinal basis lacks, so a ranged parent keeps
    # its constrained basis. SuperGLM's refit and screen both defer ranged
    # parents, while SuperLSS carries the ranges into the interaction.
    if keep_ranges and getattr(spec, "polynomial_ranges", ()):
        return spec

    knot_strategy = spec.knot_strategy
    if knot_strategy == "uniform" and spec._explicit_knots is None:
        knot_strategy = "quantile"
    # The parent already warned about any option outside its accepted values.
    with quiet_warnings(SplineOptionWarning):
        cardinal = _cardinal_margin(spec, n_knots_override, knot_strategy)
    cardinal._place_knots(
        np.asarray(x, dtype=np.float64).ravel(),
        geometry_weight,
    )
    return cardinal


def _cardinal_margin(spec, n_knots_override, knot_strategy):
    """The ``CardinalCRSpline`` an interaction marginal of cr parent ``spec`` uses."""
    from superglm.features.spline import CardinalCRSpline

    return CardinalCRSpline(
        n_knots=n_knots_override if n_knots_override is not None else spec.n_knots,
        knot_strategy=knot_strategy,
        penalty=spec.penalty,
        knots=spec._explicit_knots,
        discrete=spec.discrete,
        n_bins=spec.n_bins,
        extrapolation=spec.extrapolation,
        boundary=spec._explicit_boundary,
        knot_alpha=spec.knot_alpha,
        select=False,
        constraint=None,
        m=spec._m_orders[0],
        lambda_policy=None,
    )


def _varying_coefficient_spline_spec(
    spec,
    x: NDArray,
    geometry_weight: NDArray | None = None,
    *,
    own_basis: bool = False,
):
    """``interaction_spline_spec`` for a per-level masked block, centered.

    The cardinal basis reproduces the constant function (its columns sum to 1), so
    masking an uncentered block to a level would rebuild that level's categorical
    indicator and lose one rank per non-base level.  ``build_knots_and_penalty()``
    runs the constraint and identifiability steps a main effect runs and leaves the
    projection on the spec.  The tensor path centres its own marginals instead.
    """
    resolved = interaction_spline_spec(
        spec,
        x,
        geometry_weight=geometry_weight,
        own_basis=own_basis,
    )
    if resolved is not spec:
        resolved.build_knots_and_penalty(x, geometry_weight)
    return resolved


def _plan_spline_cat_support(
    B: sp.spmatrix, x: NDArray, active: NDArray, *, n_levels: int, index: NDArray | None = None
):
    """Lossless row-support compression for a shared ``spline_cat`` basis.

    When the spline covariate repeats, one dense block of distinct rows serves every level's
    row subset. The gate is ``_build_ssp_group``'s, except that the cost model counts the levels
    sharing the support, the grouping (equal *x*, equal rows) is offered and still checked by
    ``plan_verified_row_support``, and only ``active`` rows count (the base level is absorbed
    into the main effect). ``index`` reads ``B`` as one row per distinct ``x`` plus each row's
    index into them; the support is then the active rows' values in increasing order. Returns
    ``None`` when the gate declines, leaving CSR in place.
    """
    # Function-local on purpose: these thresholds are read at call time so a test
    # that lowers the module global reaches the pre-gate below.  Hoisting to module
    # scope would freeze them at import and desynchronise this gate from the one
    # inside plan_verified_row_support.
    from superglm._group_matrix._group_matrix_support import (
        DEFAULT_MAX_SUPPORT_BYTES,
        DEFAULT_MIN_SPEEDUP,
        _passes_support_gates,
        plan_verified_row_support,
    )

    active = np.asarray(active, dtype=np.intp).ravel()
    if n_levels <= 0 or active.size == 0:
        return None

    if index is None:
        codes = np.unique(np.asarray(x, dtype=np.float64).ravel()[active], return_inverse=True)[1]
        row_of = active
    else:
        used = np.bincount(index[active], minlength=B.shape[0]) > 0
        codes = (np.cumsum(used) - 1)[index[active]]
        row_of = index[active]
    codes = np.ravel(codes).astype(np.intp, copy=False)
    # Active nnz off the indptr rather than off a slice: the gate has to be
    # cheap on the DECLINED path, which is every continuous covariate, and
    # slicing the basis there would cost a copy of most of it.
    nnz_active = int(np.diff(B.indptr)[row_of].sum())
    # One resolution feeds both gates, so the pre-gate and the gate inside
    # plan_verified_row_support cannot disagree under a patched threshold.
    min_speedup = DEFAULT_MIN_SPEEDUP
    max_support_bytes = DEFAULT_MAX_SUPPORT_BYTES
    if not _passes_support_gates(
        int(active.size),
        int(codes.max()) + 1,
        int(B.shape[1]),
        nnz_active,
        min_speedup,
        max_support_bytes,
        n_levels,
    ):
        return None

    if index is None:
        planned = plan_verified_row_support(
            sp.csr_matrix(B)[active],
            codes,
            min_speedup=min_speedup,
            max_support_bytes=max_support_bytes,
            gram_repeats=n_levels,
        )
    else:
        planned = sp.csr_matrix(B)[np.flatnonzero(used)].toarray(), codes
    if planned is None:
        return None
    b_unique, active_codes = planned
    # Full-length, because the builder indexes it by each level's own row ids.
    # Base-level entries are never read; zero is simply a valid index.
    row_index = np.zeros(B.shape[0] if index is None else index.size, dtype=np.intp)
    row_index[active] = active_codes
    return b_unique, row_index


def _penalty_null_space(omega: NDArray, info: GroupInfo) -> NDArray:
    """Orthonormal null space of a level's penalty, sized by its structural rank, or as REML's is."""
    if info.null_coordinates is not None:
        return info.null_coordinates.basis
    values, vectors = np.linalg.eigh(omega)
    ranks = info.structural_ranks or {}
    rank = ranks.get("")
    if rank is None:
        top = max(float(values[-1]), 0.0)
        rank = int(np.count_nonzero(values > PENALTY_RANK_CUT * top))
    return vectors[:, : omega.shape[0] - int(rank)]


def _raw_penalty_null(omega_raw: NDArray, projection: NDArray, projected_null: NDArray) -> NDArray:
    """Orthonormal null space of the raw penalty.

    Centring removes the constant, which a derivative penalty never sees, so
    the raw penalty has the block's rank and its null space is one wider for
    each direction centring removed: the smallest eigenvectors, as many as
    the raw width less that rank.
    """
    rank = projection.shape[1] - projected_null.shape[1]
    return np.linalg.eigh(omega_raw)[1][:, : omega_raw.shape[0] - rank]


def _support_flags(
    idx: NDArray, rows: NDArray, n_support: int, rows_by_kind: tuple[NDArray, NDArray, NDArray]
) -> tuple[NDArray, NDArray, NDArray]:
    """Which support points hold a level's rows on the lower boundary, the upper one, or between."""
    lower, upper, inside = (
        np.bincount(idx[kind[rows]], minlength=n_support) > 0 for kind in rows_by_kind
    )
    return lower, upper, inside


def _separated_points(support: NDArray, scan_map: NDArray, flags: tuple, scan) -> tuple | None:
    """``scan`` over the support points a level's rows use; separated points as support indices."""
    if scan is None:
        return None
    lower, upper, inside = flags
    used = np.flatnonzero(lower | upper | inside)
    result = scan(support[used], scan_map, lower[used], upper[used], inside[used])
    return None if result is None else (used[result[0]], result[1])


def _anchors(separated: NDArray, flags: tuple) -> NDArray:
    """The first and last support points a separated level's curve is held at, or none.

    From the outermost separated point on each side: the outermost point that is not
    separated and holds a response off that point's boundary. A count's is its outermost
    positive response; a binomial's may hold the other outcome alone, as every point
    does with one row per value.
    """
    lower, upper, inside = flags
    pinned = lower | upper | inside
    pinned[separated] = False

    def off(point: int) -> NDArray:
        return np.flatnonzero(pinned & (inside | (upper if lower[point] else lower)))

    low, high = off(separated[0]), off(separated[-1])
    both = low.size and high.size and low[0] <= high[-1]
    return np.array([low[0], high[-1]] if both else [], dtype=np.intp)


def _level_responses(
    value: NDArray, flags: tuple, idx: NDArray, x: NDArray, weights: NDArray, y: NDArray
) -> Any:
    """A level's ``LevelResponses``: its rows' ``x``, ``weights`` and ``y`` at the points ``idx``.

    ``value`` is every support point's covariate value and ``flags`` their rows' responses
    (``_support_flags``).
    """
    from superglm.diagnostics.separation import LevelResponses

    lower, upper, inside = flags
    used = np.flatnonzero(lower | upper | inside)
    live = weights > 0.0
    low, high = np.full(len(value), np.inf), np.full(len(value), -np.inf)
    np.minimum.at(low, idx[live], x[live])
    np.maximum.at(high, idx[live], x[live])
    return LevelResponses(
        value=value[used],
        low=low[used],
        high=high[used],
        rows=np.bincount(idx[live], minlength=len(value))[used],
        weight=np.bincount(idx, weights=weights, minlength=len(value))[used],
        side=np.where(inside[used], 0, upper[used].astype(int) - lower[used]),
        mean=float(np.average(y, weights=weights)),
    )


def _outermost_claim(
    x: NDArray, idx: NDArray, kinds: tuple, flags: tuple, anchor: int, past: slice, pick: Any
) -> float:
    """The outermost of a level's claims at the support point ``anchor``: ``pick`` of their values.

    ``kinds`` sorts its rows and ``flags`` its support points (``_support_flags``). A claim
    is a row whose response is off the boundary that its rows at the points ``past`` the
    anchor sit on. In a bin, rows without one may lie beyond it.
    """
    claim = kinds[2] | (kinds[1] & flags[0][past].any()) | (kinds[0] & flags[1][past].any())
    return float(pick(x[claim & (idx == anchor)]))


def _separated_ranges(
    separated: NDArray,
    flags: tuple,
    idx: NDArray,
    x: NDArray,
    weights: NDArray,
    anchors: tuple[int, int],
    clip: tuple[float, float],
    n_held: int,
    edges: tuple[str, str, str],
    ends: tuple[float, float] = (-np.inf, np.inf),
) -> tuple:
    """A level's held covariate values, as runs of adjacent support points it uses.

    ``idx``, ``x`` and ``weights`` are the level's rows and ``anchors`` its first
    and last support points with a response off the boundary; ``edges`` names the
    lower boundary, the upper and both.  Past a clipped anchor every point is held
    at ``clip`` (one run per side) and tapered to that side's stretch end in
    ``ends``, where it is finite; between the anchors each run of separated points
    is held at the interpolation of its neighbours when ``n_held``.
    """
    from superglm.diagnostics.separation import SeparatedRange

    lower, upper, inside = flags
    used = np.flatnonzero(lower | upper | inside)
    first, last = anchors
    marked = np.isin(used, separated)
    if np.isfinite(clip[0]):
        marked |= used < first
    if np.isfinite(clip[1]):
        marked |= used > last
    starts = np.flatnonzero(marked & ~np.concatenate([[False], marked[:-1]]))
    stops = np.flatnonzero(marked & ~np.concatenate([marked[1:], [False]]))
    ranges = []
    for start, stop in zip(starts, stops, strict=True):
        points = used[start : stop + 1]
        in_run = np.isin(idx, points) & (weights > 0.0)
        values = x[in_run]
        on_lower, on_upper = bool(np.any(lower[points])), bool(np.any(upper[points]))
        end = np.inf
        if np.isfinite(clip[0]) and points[-1] < first:
            held_at: float | None = clip[0]
            end = ends[0]
        elif np.isfinite(clip[1]) and points[0] > last:
            held_at = clip[1]
            end = ends[1]
        else:
            held_at = None
        ranges.append(
            SeparatedRange(
                low=float(values.min()),
                high=float(values.max()),
                n_rows=int(in_run.sum()),
                weight=float(weights[in_run].sum()),
                boundary=edges[2 if on_lower and on_upper else int(on_upper)],
                held_at=held_at,
                interpolated=held_at is None and n_held > 0,
                tapered_to=float(end) if np.isfinite(end) else None,
            )
        )
    return tuple(ranges)


# A held range that chance leaves with no response less often than this has its rows left out of
# the fit. Each end of each level is a test, so 1 in 20 would leave rows out of many models.
_CHANCE = 0.001


def _left_out(r: Any, x: NDArray, y: NDArray, exposure: NDArray, counts: NDArray) -> NDArray:
    """Return a mask of rows past a held level's last response that are excluded from the fit.

    Excluding these rows prevents them from pulling the curve down just before the held end.
    With ``k = sum(counts)`` across responding rows and exposure share ``s`` past the last
    response, rows stay in unless ``(1 - s)**k < _CHANCE``.
    """
    from superglm.diagnostics.separation import UPPER_BOUNDARIES

    if r.held_at is None or r.boundary.startswith("mixed"):
        return np.zeros(len(x), dtype=bool)
    responds = y != UPPER_BOUNDARIES.get(r.boundary, 0.0)
    responses = x[responds]
    past = x > responses.max() if r.held_at < r.low else x < responses.min()
    chance = (1.0 - np.sum(exposure[past]) / np.sum(exposure)) ** np.sum(counts[responds])
    return past & (chance < _CHANCE)


# ── SplineCategorical ──────────────────────────────────────────

# Distinct values a held level's row total evaluates at once, so it holds no dense column.
_CENTRING_BLOCK_ROWS = 8192


def _made_up_by_all(moves: dict, responses: dict) -> list:
    """The base's ranges that one level or more, and all with a response off them, make up for.

    ``moves`` holds, by level, the base's ranges where that level's curve moves against the
    main effect's, and ``responses`` each level's ``LevelResponses``.
    """
    lows = {level: {r.low for r in ranges} for level, ranges in moves.items()}
    made_up = []
    for r in {r.low: r for ranges in moves.values() for r in ranges}.values():
        off = [level for level, held in responses.items() if held.off_boundary_of(r)]
        if off and all(r.low in lows[level] for level in off):
            made_up.append(r)
    return made_up


def driven_curves(
    specs: Mapping[str, Any], groups: Sequence[GroupSlice], beta: NDArray, **options: Any
) -> list:
    """Every spline-by-factor curve a fit drove to a boundary (``_name_driven_ranges``).

    ``beta`` is the predictor's coefficients without its intercept, ``options`` the
    ``link`` and ``rises`` of ``separation.driven_ranges``.
    """
    return [
        curve
        for name, spec in specs.items()
        if isinstance(spec, SplineCategorical) and getattr(spec, "_responses", None)
        for curve in spec._name_driven_ranges(
            np.concatenate([beta[g.sl] for g in groups if g.feature_name == name]), **options
        )
    ]


class SplineCategorical:
    """Varying-coefficient interaction: spline curve per categorical level.

    For each non-base level of the categorical, produces one group of K
    B-spline columns masked by the level indicator. The base level's effect
    is absorbed into the main spline term.

    ``stretch`` puts the interaction on a stretch of the spline parent, outside
    which it is exactly 1.0: a pair aligned with the two parents, whose first
    entry is the spline's ``(lo, hi)`` with ``None`` for an open end and whose
    second is ``None``, as in ``stretch=((None, 30), None)`` for below 30.
    ``interaction(age.below(30), area)`` declares the same from two terms. On a
    numeric spline the interaction fades to 1.0 at each end; an ordered term's
    ends are level labels, and its stretch is the set of levels from one to the
    other, both included.
    """

    # The weights its build learns from (``_predictor_compiler._Build.weight``).
    # Its margins follow the model geometry.
    _build_weight = "geometry"

    # Whether the curves follow the spline's extrapolation policy, decided when the term is
    # built: they do on superglm's own spline classes (``tensor_marginal_info`` decides so for a
    # tensor margin). The curves of a subclass, or of a term pickled before this (which reads
    # the default), read the spline's ``_raw_basis_matrix`` as they always have (``_raw_rows``).
    _margins_follow_policy = False

    # Each parent's stretch, None for a parent the interaction covers whole. The class
    # default is what a term pickled before stretches reads.
    _stretch: tuple[Ends | None, Ends | None] = (None, None)
    # The stretch as it prints once built, with the ends its fit found.
    _read_stretch: tuple[Ends | None, Ends | None] | None = None
    # On a stretch, the non-base levels with no row of positive weight outside it: the
    # data do not separate such a level's own effect from its curve on the stretch.
    _levels_inside_only: tuple = ()
    # On a stretch, whether the base level has no row of positive weight inside it: the data
    # do not separate the levels' curves there from the spline's own.
    _base_outside_only: bool = False
    # The interaction its cap is against (``given_curve.read_given_crossing``).
    _given: Any = (None, None)
    # Whether either parent opts in to blank values (``_zero_where_unpaired``).
    _reads_blanks: bool = False
    # NEON: Level shares a blank reads, by factor (``missing.factor_shares``); none in an older save.
    _blank_shares: Mapping = {}
    # (axis position, level label) pairs from an ordered spline parent for range formatting.
    _axis_names: tuple = ()

    # level -> raw directions of its curve that its fitted rows and the penalty do not see
    # (``_declare_curve``).
    _unseen: Mapping = {}
    # level -> constant value each ``_unseen`` direction takes on the level's fitted rows
    # (absorbed by its own effect); 0.0 where zero on those rows or when absent.
    _unseen_constant: Mapping = {}

    def __init__(
        self,
        spline_name: str,
        cat_name: str,
        *,
        stretch: Any = None,
        constraint: ConstraintSpec | ConstraintRules | None = None,
    ):
        self.spline_name = spline_name
        self.cat_name = cat_name
        self._stretch = checked_stretch(stretch)
        if self._stretch[1] is not None:
            what = f"cat({cat_name!r}).{stretch_words(*self._stretch[1])}"
            raise no_stretch(what, cat_name, "categorical")
        if constraint is not None:
            self.constraint_rules = interaction_rules(constraint, self.parent_names, self._stretch)

        self._knots: NDArray = np.array([])
        self._n_basis: int = 0
        self._degree: int = 3
        self._lo: float = 0.0
        self._hi: float = 1.0
        self._non_base: list[str] = []
        self._base_level: str = ""
        self._R_inv_dict: dict[Hashable, NDArray] | NDArray = {}
        self._projection: NDArray | None = None
        self._cat_grouping = None
        self._cat_levels: list = []
        self._cat_unseen: str = "error"
        self._separated_curves: tuple = ()
        # The rows this build leaves out of the fit, until the build reads them.
        self._left_out: list[NDArray] = []
        # level -> (low, high): covariate bounds a level's curve is held at
        # past a separated range (``_hold_separated_levels``).
        self._level_clip: dict = {}
        # level -> the spline's raw basis averaged over the training rows at
        # their held values (``_held_basis_means``).
        self._held_means: dict = {}
        # level -> its ``LevelResponses``, from the scan until the fit's curves are
        # known (``_name_driven_ranges``).
        self._responses: dict = {}

    def __setstate__(self, state: dict) -> None:
        _restore_parent_policy(state, "_cat", "_non_base", "_base_level")
        self.__dict__.update(state)
        # Each fitted map is keyed by its level. A key that is no level is
        # text an earlier superglm parsed from a REML group's name (a
        # pandas.cut band's, say), and the levels it missed score without
        # their fitted map.
        maps = self._R_inv_dict
        if isinstance(maps, dict) and any(key not in self._non_base for key in maps):
            unmapped = [level for level in self._non_base if level not in maps]
            warnings.warn(
                f"The saved interaction of {self.spline_name!r} by {self.cat_name!r} has no "
                f"fitted map for levels {unmapped}, so its predictions for them are wrong. "
                "Refit the model with this version of superglm.",
                UserWarning,
                stacklevel=2,
            )

    @property
    def parent_names(self) -> tuple[str, str]:
        return (self.spline_name, self.cat_name)

    def stretch_text(self) -> str | None:
        """Where the interaction applies and where it is 1.0; None without a stretch.

        Once built, with the ends the fit kept (``kept_stretch``).
        """
        inside = getattr(getattr(self, "_spline_spec", None), "_stretch_inside", None)
        ends = self._read_stretch or self._stretch
        text = stretch_text(self.parent_names, ends, (inside, None))
        if text is None:
            return None
        if self._levels_inside_only:
            levels = ", ".join(repr(level) for level in self._levels_inside_only)
            one = len(self._levels_inside_only) == 1
            text += (
                f". {self.cat_name} {levels} {'has' if one else 'have'} no row outside the "
                f"stretch, so the data do not determine {'its' if one else 'their'} relativity there"
            )
        if self._base_outside_only:
            text += (
                f". {self.cat_name} {self._base_level!r}, the base, has no row inside the stretch, "
                f"so the data do not separate this interaction from the {self.spline_name} curve "
                "there"
            )
        return text + "".join(self._separated_range_texts())

    def _separated_range_texts(self) -> list[str]:
        """A sentence for each range of the stretch where a level's responses sit on a boundary.

        The first three, then how many more the fit's separation warning names. The base
        level's ranges are the main effect's, on the whole term, and are not the stretch's.
        """
        from superglm.diagnostics.separation import BOUNDARY_WORDS, range_text

        found = [
            (curve, r)
            for curve in self._separated_curves
            if curve.level != self._base_level
            for r in curve.ranges
        ]
        texts = [
            f". {self.cat_name} {curve.level!r} has {BOUNDARY_WORDS[r.boundary]} on "
            f"{', where its curve is '.join(range_text(r, curve))}"
            for curve, r in found[:3]
        ]
        if len(found) > 3:
            texts.append(f". The fit's separation warning names {len(found) - 3} more")
        return texts

    def _stretch_margin(self, parent: Any, x: NDArray, weight: NDArray | None) -> Any:
        """The stretch's margin when the term is built on its parents directly, not by a model."""
        name = f"Interaction '{self.spline_name}:{self.cat_name}'"
        parents = ((self.spline_name, parent, x), (self.cat_name, None, x))
        return margins_on_stretches(self, parents, weight, name=name)[0]

    def _resolve_build(
        self,
        x_spline: NDArray,
        x_cat: NDArray,
        parent_specs: dict,
        sample_weight: NDArray | None,
        margin: Any = None,
    ) -> tuple[Any, NDArray, NDArray]:
        """Record the parents' resolved state and return the spline spec and both columns.

        ``margin`` is the spline the curves are built from on a stretch
        (``stretch_margin``), from the model that placed the stretch.
        """
        from superglm.features.categorical import Categorical
        from superglm.features.spline import _BUILT_IN_SPLINES, _SplineBase

        spline_spec = parent_specs[self.spline_name]
        cat_spec = parent_specs[self.cat_name]
        if not isinstance(spline_spec, _SplineBase):
            raise TypeError(f"Expected a spline spec for {self.spline_name}")
        if not isinstance(cat_spec, Categorical):
            raise TypeError(f"Expected Categorical spec for {self.cat_name}")

        x_spline = np.asarray(x_spline, dtype=np.float64).ravel()
        # Curves are drawn over the parent's whole range, where a stretch leaves them at 1.0.
        drawn = spline_spec
        if self._stretch[0] is not None:
            if margin is None:
                margin = self._stretch_margin(spline_spec, x_spline, sample_weight)
            spline_spec = margin
        else:
            # Interaction marginals use the cardinal cr basis, or the parent's own
            # where a parent's rules reach the interaction; store the resolved
            # spec so transform()/score() rebuild the SAME basis at predict time.
            spline_spec = drawn = _varying_coefficient_spline_spec(
                spline_spec,
                x_spline,
                sample_weight,
                own_basis=reaches_interactions(spline_spec) or reaches_interactions(cat_spec),
            )

        self._spline_spec = spline_spec
        self._margins_follow_policy = type(spline_spec) in _BUILT_IN_SPLINES
        self._knots = spline_spec._knots
        self._n_basis = spline_spec._n_basis
        self._degree = spline_spec.degree
        self._lo = drawn._lo
        self._hi = drawn._hi
        self._non_base = list(cat_spec._non_base)
        self._base_level = cat_spec._base_level
        self._projection = getattr(spline_spec, "_interaction_projection", None)
        self._blank_shares = factor_shares(self, parent_specs)
        self._cat_grouping = cat_spec._grouping
        self._cat_levels = list(cat_spec._levels)
        self._cat_unseen = cat_spec.unseen
        x_cat = _categorical_build_labels(
            x_cat,
            cat_spec,
            context=self.cat_name,
        )
        self._levels_inside_only, self._base_outside_only = (), False
        if spline_spec._stretch_inside is not None:
            inside = weights_inside(spline_spec, x_spline, None)
            seen = True if sample_weight is None else np.asarray(sample_weight) > 0.0
            self._levels_inside_only = tuple(
                level
                for level in self._non_base
                if not np.any(seen & (inside == 0.0) & (x_cat == level))
            )
            self._base_outside_only = not np.any(
                seen & (inside != 0.0) & (x_cat == self._base_level)
            )
        return spline_spec, x_spline, x_cat

    def build(
        self,
        x_spline: NDArray,
        x_cat: NDArray,
        parent_specs: dict,
        sample_weight: NDArray | None = None,
        separation: tuple | None = None,
        *,
        precision_weight: NDArray | None = None,
        margin: Any = None,
        own_effect: bool = False,
    ) -> list[GroupInfo]:
        """``precision_weight`` is the fit's weight on each row where it is not ``sample_weight``.

        ``sample_weight`` places the knots and centres the curves; whether a
        level's rows identify its penalty's null directions is asked of the
        solver's weights (``_declare_level_penalties``). ``margin`` is a
        stretch's margin (``_resolve_build``). ``own_effect`` indicates that the
        model includes the factor's levels as unpenalised main effects.
        """
        from superglm._group_matrix._group_matrix_support import distinct_values

        spline_spec, x_spline, x_cat = self._resolve_build(
            x_spline, x_cat, parent_specs, sample_weight, margin
        )

        # Union of the non-base masks: exactly the rows some emitted block owns.
        active_rows = np.flatnonzero(np.isin(x_cat, self._non_base))
        # The basis once per distinct covariate value; its rows only on a decline.
        distinct = distinct_values(x_spline)
        if distinct is None:
            B = sp.csr_matrix(self._raw_rows(x_spline))
            compressed = _plan_spline_cat_support(
                B, x_spline, active_rows, n_levels=len(self._non_base)
            )
            # Equal values share a row, so a level counts its distinct values.
            _, first, same = np.unique(x_spline, return_index=True, return_inverse=True)
            level_rows, index = B, first[np.ravel(same)]
        else:
            values, index = distinct
            level_rows = values_basis = self._raw_rows(values)
            compressed = _plan_spline_cat_support(
                sp.csr_matrix(values_basis),
                x_spline,
                active_rows,
                n_levels=len(self._non_base),
                index=index,
            )
            B = None if compressed is not None else sp.csr_matrix(values_basis[index])

        omega = spline_spec._build_penalty()

        # Project the penalty through the full constraint projection; the basis columns
        # stay sparse and dm_builder folds the projection into R_inv.
        if self._projection is not None:
            omega = self._projection.T @ omega @ self._projection
            n_cols = self._projection.shape[1]
        else:
            n_cols = self._n_basis

        groups: list[GroupInfo] = []
        for level in self._non_base:
            mask = x_cat == level
            # dict[str, Any]: a heterogeneous kwargs bag; inference would make a union that
            # the checker flags at every GroupInfo call site.
            shared: dict[str, Any] = dict(
                columns=None,
                n_cols=n_cols,
                penalty_matrix=None if spline_spec._straight_margin else omega,
                reparametrize=True,
                projection=self._projection,
                spline_cat_mask=mask,
                spline_cat_level=str(level),
                spline_cat_feature=self.cat_name,
            )
            if compressed is None:
                groups.append(GroupInfo(spline_cat_basis=B, **shared))
            else:
                b_unique, row_index = compressed
                groups.append(
                    GroupInfo(
                        spline_cat_basis_unique=b_unique,
                        spline_cat_bin_idx=row_index,
                        spline_cat_support_lossless=True,
                        **shared,
                    )
                )
        _declare_level_penalties(
            self,
            groups,
            level_rows,
            index,
            weights_inside(
                spline_spec,
                x_spline,
                sample_weight if precision_weight is None else precision_weight,
            ),
            own_effect,
        )
        self._separated_curves = ()
        self._level_clip, self._held_means, self._responses = {}, {}, {}
        if separation is None or not separation[2]:
            groups = self._hold_as_given(
                groups, x_cat, x_spline, parent_specs, sample_weight, own_effect
            )
            return self._with_shared_blanks(groups, x_cat, x_spline)
        groups = self._hold_separated_levels(
            groups, x_cat, x_spline, separation, sample_weight, own_effect
        )
        self._held_means = self._held_basis_means(x_spline, sample_weight)
        return self._with_shared_blanks(groups, x_cat, x_spline)

    def build_discrete(
        self,
        x_spline: NDArray,
        x_cat: NDArray,
        parent_specs: dict,
        n_bins: int,
        sample_weight: NDArray | None = None,
        separation: tuple | None = None,
        *,
        precision_weight: NDArray | None = None,
        margin: Any = None,
        own_effect: bool = False,
    ) -> list[GroupInfo]:
        """Build spline-by-category groups from compressed spline support."""
        spline_spec, x_spline, x_cat = self._resolve_build(
            x_spline, x_cat, parent_specs, sample_weight, margin
        )

        support, bin_idx = binned_by_side(
            x_spline,
            int(n_bins),
            sample_weight,
            bin_knots(spline_spec, x_spline, sample_weight),
            spline_spec._stretch_inside,
        )
        B_unique = np.asarray(self._raw_rows(support), dtype=np.float64)

        omega = spline_spec._build_penalty()
        if self._projection is not None:
            omega = self._projection.T @ omega @ self._projection
            n_cols = self._projection.shape[1]
        else:
            n_cols = self._n_basis

        groups: list[GroupInfo] = []
        for level in self._non_base:
            mask = x_cat == level
            groups.append(
                GroupInfo(
                    columns=None,
                    n_cols=n_cols,
                    penalty_matrix=omega,
                    reparametrize=True,
                    projection=self._projection,
                    spline_cat_mask=mask,
                    spline_cat_basis_unique=B_unique,
                    spline_cat_bin_idx=bin_idx,
                    spline_cat_level=str(level),
                    spline_cat_feature=self.cat_name,
                )
            )
        _declare_level_penalties(
            self,
            groups,
            B_unique,
            bin_idx,
            weights_inside(
                spline_spec,
                x_spline,
                sample_weight if precision_weight is None else precision_weight,
            ),
            own_effect,
        )
        self._separated_curves = ()
        self._level_clip, self._held_means, self._responses = {}, {}, {}
        if separation is None or not separation[2]:
            binned = np.asarray(bin_idx, np.intp), np.asarray(support, np.float64)
            groups = self._hold_as_given(
                groups, x_cat, x_spline, parent_specs, sample_weight, own_effect, binned
            )
            return self._with_shared_blanks(groups, x_cat, binned[1][binned[0]])
        groups = self._hold_separated_levels(
            groups,
            x_cat,
            x_spline,
            separation,
            sample_weight,
            own_effect,
            binned=(B_unique, np.asarray(bin_idx, np.intp), np.asarray(support, np.float64)),
        )
        self._held_means = self._held_basis_means(x_spline, sample_weight)
        return self._with_shared_blanks(groups, x_cat, np.asarray(support, np.float64)[bin_idx])

    def _with_shared_blanks(
        self, groups: list[GroupInfo], x_cat: NDArray, x_spline: NDArray
    ) -> list[GroupInfo]:
        """NEON: Add the blank rows that read the factor's average to every level they share.

        NEON: A level's curve is declared and held on its own rows before this: a blank row tells
        no level where its responses are. ``x_spline`` is what the fit reads, a bin's value there.
        Each level gains one support row per distinct value of a blank row, as ``predict`` reads it.
        """
        shares, blank = self._blank_shares.get(self.cat_name), x_cat == LEVEL
        if shares is None or not np.any(blank):
            return groups
        gap, (values, at) = np.flatnonzero(blank), np.unique(x_spline[blank], return_inverse=True)
        found = []
        for level, info, share in zip(self._non_base, groups, shares, strict=True):
            own, index = cast(NDArray, info.spline_cat_mask), cast(NDArray, info.spline_cat_bin_idx)
            if info.spline_cat_basis_unique is None:
                own_values, index = np.unique(x_spline[own], return_inverse=True)
                support, lossless = np.asarray(self._raw_rows(own_values)), True
            else:
                support, lossless = info.spline_cat_basis_unique, info.spline_cat_support_lossless
                index = index if info.spline_cat_bin_idx_is_level else index[own]
            # A curve held at the one value it is centred on is fitted as zero (see the hold).
            share = share * np.any(support)
            rows = self._held_rows(values, self._level_clip.get(level, (-np.inf, np.inf)))
            between = np.searchsorted(np.flatnonzero(own), gap)
            held = replace(
                info,
                spline_cat_mask=own | blank,
                spline_cat_basis=None,
                spline_cat_basis_unique=np.vstack([support, share * rows]),
                spline_cat_bin_idx=np.insert(np.ravel(index), between, len(support) + np.ravel(at)),
                spline_cat_bin_idx_is_level=True,
                spline_cat_support_lossless=lossless,
            )
            found.append(held if share else info)
        return found

    def _hold_as_given(
        self,
        groups: list[GroupInfo],
        x_cat: NDArray,
        x_spline: NDArray,
        specs: Mapping,
        weight: NDArray | None,
        own_effect: bool,
        binned: tuple[NDArray, NDArray] | None = None,
    ) -> list[GroupInfo]:
        """Hold a level's curve flat where its comparator curve is flat, if needed for the cap.

        A comparator curve held flat beyond its data support has a slope break that a smooth
        curve cannot follow inside a narrow relativity cap; holding this level at the same
        cut makes the cap feasible. Checks this term's cap or a spline cap reaching it;
        ``binned`` is the discrete path's ``(bin_idx, bin_values)``.
        """
        spec = specs[self.spline_name]
        reaching = [
            given[1:] for given in getattr(spec, "_given_crossed", ()) if given[0] == self.cat_name
        ]
        along, across = reaching[0] if reaching else self._given
        # Multiple comparator interactions are compared together (_reach._beside_the_given), and
        # an unplaced jump cannot yet tell whether the cap is feasible; hold neither.
        left = len(reaching) > 1 or (reaching and to_find(spec))
        left = left or self._spline_spec._stretch_inside is not None
        if left or not (isinstance(along, GivenCurve) and isinstance(across, dict)):
            return groups
        across = by_level(specs[self.cat_name], across) if reaching else across
        groups, weights = list(groups), np.ones(len(x_cat)) if weight is None else weight
        for at, level in enumerate(self._non_base):
            if np.isnan(across[level]).any():
                continue
            clip = weighed(along, across[level]).moves_between
            if not np.isfinite(clip).any():
                continue
            if reaching:
                both = given_slice(spec, side_by_side([spec._given, along]), [1.0, *across[level]])
                rows = both._build_monotone_constraints_raw().compose(self._projection)
            else:
                rows = _table_rows(rules_of(self), self._rule_sides(level, specs), self._projection)
            if not closest_miss(rows.whole, rows.b):
                continue
            self._level_clip[level], mine = clip, np.flatnonzero(x_cat == level)
            if binned is None:
                values, index = np.unique(x_spline[mine], return_inverse=True)
            else:
                values, index = binned[1], binned[0][mine]
            support = self._held_rows(values, clip)
            held = replace(
                groups[at],
                spline_cat_basis=None,
                spline_cat_basis_unique=support,
                spline_cat_bin_idx=index,
                spline_cat_bin_idx_is_level=True,
                spline_cat_support_lossless=binned is None,
            )
            groups[at] = held = self._centred_as_scored(held, x_spline, clip, weight)
            mass = np.bincount(index, weights=weights[mine], minlength=len(support))
            _declare_curve(self, level, held, support[mass > 0.0], mass[mass > 0.0], own_effect)
        self._held_means = self._held_basis_means(x_spline, weight)
        return groups

    def _hold_separated_levels(
        self,
        groups: list[GroupInfo],
        x_cat: NDArray,
        x_spline: NDArray,
        separation: tuple,
        geometry_weight: NDArray | None,
        own_effect: bool,
        binned: tuple[NDArray, NDArray, NDArray] | None = None,
    ) -> list[GroupInfo]:
        """Hold each level's curve where its responses all sit on a boundary.

        ``separation`` is ``(response, prior weights, boundaries, level effect, main curve, centre
        as scored, offset, cap, reads zeros)``, ``binned`` the discrete path's ``(support basis, bin
        index, bin values)``. There only the penalty bounds a curve (``separated_curve_support``).
        Beyond the level's anchors (first and last values where responses vary) the curve is held
        (``_level_clip``), centred as scored when asked (``_centred_as_scored``); between anchors
        the directions only that range sees are held (``continuation_basis``). Findings go on
        ``_separated_curves`` (the base level's are only named), and the rows to leave out of the fit
        on ``_left_out``. A stretch is scanned on the rows inside it and not centred: past an
        anchor its curve is held and tapered to zero at a faded end (``held_taper``).
        """
        from superglm.diagnostics.separation import (
            UPPER_BOUNDARIES,
            SeparatedCurve,
            continuation_basis,
            separated_curve_support,
        )

        response, prior_weights, boundaries, level_effect, main_curve = separation[:5]
        centre_as_scored, offset, cap, reads_zeros = separation[5:]
        y = np.asarray(response, dtype=np.float64)
        weights = (
            np.ones(len(y)) if prior_weights is None else np.asarray(prior_weights, np.float64)
        )
        positive = weights > 0.0
        none = np.zeros(len(y), dtype=bool)
        lower_rows = positive & (y <= 0.0) if "zero" in boundaries else none
        upper = "right-censored" if "right-censored" in boundaries else "one"
        edges = ("zero", upper, "mixed" if upper == "one" else "mixed censored")
        upper_rows = positive & (y >= UPPER_BOUNDARIES[upper]) if upper in boundaries else none
        rows_by_kind = (lower_rows, upper_rows, positive & ~lower_rows & ~upper_rows)
        projection = np.eye(self._n_basis) if self._projection is None else self._projection
        # With the factor's main effect in the model the level's own constant
        # joins its curve, so the curve separates in the raw (uncentred)
        # basis; without it, only through the block's centred coefficients.
        scan_map = np.eye(projection.shape[0]) if level_effect else projection
        circle = self._spline_spec.period is not None
        if circle and level_effect:
            scan_map = constraint_null_space(self._spline_spec._constraint_rows())
        stretch = self._spline_spec._stretch_inside
        level_kinds = rows_by_kind
        if stretch is not None:
            # The margin's own equality rows without its ends', on the rows inside the stretch.
            own_rows = self._spline_spec._constraint_rows()
            scan_map = constraint_null_space(own_rows) if len(own_rows) else np.eye(self._n_basis)
            inside = weights_inside(self._spline_spec, x_spline, None) != 0.0
            level_kinds = tuple(kind & inside for kind in rows_by_kind)
        fitted = np.any(level_kinds, axis=0)
        # Binary curves are not held at build time; they follow their rows and driven ranges are
        # named post-fit by ``_name_driven_ranges``.
        support_scan = None if "one" in boundaries else separated_curve_support
        # Only the shares matter: scaled to the largest, no offset overflows.
        exposure = weights if offset is None else weights * np.exp(offset - np.max(offset))
        counts = np.ones(len(y)) if geometry_weight is None else np.asarray(geometry_weight)

        def scan(*levels):
            rows = np.flatnonzero(np.any([x_cat == level for level in levels], axis=0))
            if not positive[rows].any():
                return None
            if binned is None:
                values, idx = np.unique(x_spline[rows], return_inverse=True)
                idx = np.ravel(idx).astype(np.intp)
                support = np.asarray(self._raw_rows(values), np.float64)
            else:
                support, idx, values = binned[0], binned[1][rows], binned[2]
            flags = _support_flags(idx, rows, len(support), level_kinds)
            result = _separated_points(support, scan_map, flags, support_scan)
            separated = None if result is None else result[0]
            return rows, support, idx, flags, separated, values

        def scan_base(*levels):
            # The base's curve is the main effect's: its raw basis on its own
            # knots, through its own projection, plus the constant the
            # factor's main effect moves.
            main_projection = getattr(main_curve, "_interaction_projection", None)
            rows = np.flatnonzero(np.any([x_cat == level for level in levels], axis=0))
            if main_projection is None or not positive[rows].any():
                return None
            if binned is None:
                values, idx = np.unique(x_spline[rows], return_inverse=True)
                idx = np.ravel(idx).astype(np.intp)
            else:
                values, idx = binned[2], binned[1][rows]
            support = np.asarray(main_curve._raw_basis_matrix(values), np.float64)
            base_map = np.asarray(main_projection, dtype=np.float64)
            if level_effect:
                constant = np.linalg.lstsq(support, np.ones(len(support)), rcond=None)[0]
                base_map = np.column_stack([base_map, constant])
            flags = _support_flags(idx, rows, len(support), rows_by_kind)
            result = _separated_points(support, base_map, flags, support_scan)
            separated = None if result is None else result[0]
            return rows, support, idx, flags, separated, values

        scans = {level: scan(level) for level in self._non_base}
        base = self._base_level
        scans[base] = scan_base(base) if groups else None
        scans = {level: scanned for level, scanned in scans.items() if scanned is not None}
        # NEON: A blank that reads the curve by its share tells of it too, where its own rows do not.
        if (shares := self._blank_shares.get(self.cat_name)) is not None:
            share_of = dict(zip([*self._non_base, base], [*shares, 1.0 - shares.sum()]))
            left_open = [level for level, scanned in scans.items() if scanned[4] is not None]
            for level in left_open:
                if share_of[level] > SHARED_RANK_POLICY.factor_rcond:
                    scans[level] = (scan_base if level == base else scan)(level, LEVEL)
        floor, ceiling = (side is not None for side in (cap.bounds if cap else (None, None)))
        # A reaching cap's floor ties each non-base curve to the base from below, and its
        # ceiling ties the base to every level. A boundary-only level therefore separates only
        # where the tied levels separate jointly; one-sided caps are skipped when upper boundaries exist.
        if not (floor and ceiling) and upper_rows.any():
            floor = ceiling = False
        together = functools.cache(scan_base)
        for level, (*scanned, separated, values) in scans.items():
            tie = ceiling if level == base else floor
            if tie and separated is not None and not _anchors(separated, scanned[3]).size:
                tied = together(*([base, *self._non_base] if ceiling else [base, level]))
                left = np.empty(0) if tied is None or tied[4] is None else tied[5][tied[4]]
                separated = separated[np.isin(values[separated], left)]
                scans[level] = *scanned, separated if separated.size else None, values
        self._responses = {
            level: _level_responses(values, flags, idx, x_spline[rows], weights[rows], y[rows])
            for level, (rows, _, idx, flags, _, values) in scans.items()
        }
        held_groups: list[GroupInfo] = []
        found: list[SeparatedCurve] = []
        self._left_out = []
        term = f"{self.spline_name}:{self.cat_name}"
        if base in scans and scans[base][4] is not None:
            rows, support, idx, flags, separated, _ = scans[base]
            found.append(
                SeparatedCurve(
                    term=term,
                    covariate=str(self.spline_name),
                    level=base,
                    ranges=_separated_ranges(
                        separated,
                        flags,
                        idx,
                        x_spline[rows],
                        weights[rows],
                        (len(support), -1),
                        (-np.inf, np.inf),
                        0,
                        edges,
                    ),
                    note=(
                        "the factor's base, whose curve is the main effect's: found on the "
                        "main effect alone, so approximate"
                    ),
                    refusable=False,
                )
            )
        for level, info in zip(self._non_base, groups, strict=True):
            scanned = scans.get(level)
            # A straight margin on a stretch has no penalty, and is held like any other.
            skipped = info.penalty_matrix is None and stretch is None
            if skipped or scanned is None or scanned[4] is None:
                held_groups.append(info)
                continue
            rows, support, idx, flags, separated, values = scanned
            anchors = _anchors(separated, flags)
            if circle and anchors.size and anchors[0] < anchors[1]:
                # A closed curve has no boundary ends to hold flat, so an empty season lies
                # between observed responses and is bridged smoothly across the join.
                anchors = np.array([-1, len(support)], dtype=np.intp)
            unclipped = idx
            first, last = map(int, anchors) if anchors.size else (len(support), -1)
            low = separated[separated < first] if anchors.size else separated[:0]
            high = separated[separated > last] if anchors.size else separated[:0]
            held = info
            clip = (-np.inf, np.inf)
            if low.size or high.size:
                x_rows = x_spline[rows][positive[rows]]
                idx_rows = idx[positive[rows]]
                if stretch is None:
                    clip = (
                        float(x_rows[idx_rows == first].min()) if low.size else -np.inf,
                        float(x_rows[idx_rows == last].max()) if high.size else np.inf,
                    )
                else:
                    kinds = tuple(kind[rows][positive[rows]] for kind in level_kinds)
                    claim = partial(_outermost_claim, x_rows, idx_rows, kinds, flags)
                    clip = (
                        claim(first, slice(first), np.min) if low.size else -np.inf,
                        claim(last, slice(last + 1, None), np.max) if high.size else np.inf,
                    )
                if stretch is None:
                    bounds = (first if low.size else 0, last if high.size else len(support))
                    idx = np.clip(idx, *bounds)
                else:
                    # The fit reads the curve at each support point as prediction does there.
                    support = self._held_rows(values, clip)
                held = replace(
                    info,
                    spline_cat_basis=None,
                    spline_cat_basis_unique=support,
                    spline_cat_bin_idx=idx[x_cat[rows] == level],
                    spline_cat_bin_idx_is_level=True,
                    spline_cat_support_lossless=binned is None,
                )
                self._level_clip[level] = clip
                if centre_as_scored and level_effect and stretch is None:
                    held = self._centred_as_scored(held, x_spline, clip, geometry_weight)
                    read = support[np.unique(idx)] @ held.projection
                    if abs(read).max() <= SHARED_RANK_POLICY.factor_rcond * abs(support).max():
                        # Read at the one value it is centred on, the curve is rounding, which
                        # whitening would scale up and coefficients grow to fit.
                        held.spline_cat_basis_unique = np.zeros_like(support)
            n_held = 0
            if (
                stretch is None
                and anchors.size
                and np.any((separated > first) & (separated < last))
            ):
                inner = _separated_points(
                    support,
                    scan_map,
                    _support_flags(idx, rows, len(support), rows_by_kind),
                    separated_curve_support,
                )
                omega = np.asarray(held.penalty_matrix, dtype=np.float64)
                omega_raw = np.asarray(self._spline_spec._build_penalty(), dtype=np.float64)
                projected_null = _penalty_null_space(omega, held)
                level_projection = projection if held.projection is None else held.projection
                basis = (
                    None
                    if inner is None
                    else continuation_basis(
                        np.linalg.qr(scan_map @ inner[1])[0],
                        omega_raw,
                        _raw_penalty_null(omega_raw, level_projection, projected_null),
                        level_projection,
                        projected_null,
                    )
                )
                if basis is not None:
                    n_held = int(omega.shape[0] - basis.shape[1])
                    held = replace(
                        held,
                        n_cols=basis.shape[1],
                        penalty_matrix=basis.T @ omega @ basis,
                        projection=level_projection @ basis,
                    )
                    held.structural_ranks = structural_penalty_ranks(self._spline_spec, held)
                    # Both bases are orthonormal and each null direction is kept or held whole,
                    # so this squared Frobenius norm counts the kept unpenalised directions.
                    if round(np.linalg.norm(projected_null.T @ basis) ** 2) == basis.shape[1]:
                        # Every remaining direction is unpenalised: non-zero entries in the
                        # projected penalty are rounding and would push lambda to the search box
                        # ceiling.
                        held.penalty_matrix = np.zeros((basis.shape[1],) * 2)
                        held.structural_ranks = {"": 0}
            if held is not info:
                mass = np.bincount(idx, weights=weights[rows], minlength=len(support))
                read = mass > 0.0
                _declare_curve(self, level, held, support[read], mass[read], own_effect)
            held_groups.append(held)
            ranges = _separated_ranges(
                separated,
                flags,
                unclipped,
                x_spline[rows],
                weights[rows],
                (first, last),
                clip,
                n_held,
                edges,
                (-np.inf, np.inf) if stretch is None or stretch[2] else stretch[:2],
            )
            own = rows[fitted[rows] & (x_cat[rows] == level)]
            given = [values[own] for values in (x_spline, y, exposure, counts)]
            # Keep held all-zero rows in the fit when a hurdle's zero part still needs them.
            left_out = [own[reads_zeros & _left_out(r, *given)] for r in ranges]
            ranges = tuple(
                replace(r, left_out=at.size > 0) for r, at in zip(ranges, left_out, strict=True)
            )
            self._left_out += left_out
            found.append(SeparatedCurve(term, str(self.spline_name), level, ranges))
        self._separated_curves = tuple(replace(curve, names=self._axis_names) for curve in found)
        return held_groups

    def _name_driven_ranges(self, beta: NDArray, **options: Any) -> tuple:
        """Name the ranges where a fitted curve goes to a response boundary (``driven_ranges``).

        The base's curve is the main effect's: a range of the base's is named where the curve
        of every level with a response off the boundary on it makes up for the move. The ranges
        join ``_separated_curves``, less any that overlaps one there, unless that one is held at
        an interpolation, which can itself go to the boundary.
        """
        from superglm.diagnostics.separation import SeparatedCurve, driven_ranges

        responses, self._responses = self._responses, {}
        base = responses.pop(self._base_level, None)
        raw = dict(self._level_raw_coefficients(beta))

        def driven(held, level, sign):
            clip = self._level_clip.get(level, (-np.inf, np.inf))

            def read(x):
                return sign * (self._held_rows(x, clip) @ raw[level])

            return driven_ranges(held, read, **options)

        by_level = {level: driven(held, level, 1.0) for level, held in responses.items()}
        if base is not None:
            moves = {level: driven(base, level, -1.0) for level in responses}
            by_level[self._base_level] = _made_up_by_all(moves, responses)
        found = []
        for level, ranges in by_level.items():
            named = [
                r
                for c in self._separated_curves
                if c.level == level
                for r in c.ranges
                if not r.interpolated
            ]
            new = [r for r in ranges if not any(r.low <= n.high and n.low <= r.high for n in named)]
            is_base = level == self._base_level
            if new:
                found.append(
                    SeparatedCurve(
                        term=f"{self.spline_name}:{self.cat_name}",
                        covariate=str(self.spline_name),
                        level=level,
                        ranges=tuple(new),
                        note="the factor's base, whose curve every level shares" if is_base else "",
                        refusable=False,
                        names=self._axis_names,
                    )
                )

        def driven_there(r, level):
            free = () if r.held_at is not None or r.interpolated else by_level.get(level, ())
            return next((d for d in free if r.low <= d.high and d.low <= r.high), r)

        # Replace unheld build-time ranges with post-fit driven metrics so summary and predict report them.
        self._separated_curves = tuple(
            replace(c, ranges=tuple(driven_there(r, c.level) for r in c.ranges))
            for c in self._separated_curves
        ) + tuple(found)
        return tuple(found)

    def _centred_as_scored(
        self,
        info: GroupInfo,
        x_spline: NDArray,
        clip: tuple[float, float],
        geometry_weight: NDArray | None,
    ) -> GroupInfo:
        """``info`` with its level's curve centred on the book as the level scores it past ``clip``.

        The shared projection centres a curve on every row at the row's own value, a held range
        included, where no row of the level reads it, so only the penalty sets that part and the
        level's main effect takes its mean. Here each row reads the curve at its value clipped to
        ``clip``, through the term's own basis (``_raw_rows``), weighted by the geometry weights
        that centre every curve, within the spline's equality constraints. The two curves differ
        by a constant, which the level's main effect takes and a derivative penalty does not see.
        """
        spec = self._spline_spec
        omega = np.asarray(spec._build_penalty(), dtype=np.float64)
        constraint = spec._apply_constraints(None, omega, main_effect=False)[3]
        centring = self._held_row_total(x_spline, clip, geometry_weight)
        centring = centring if constraint is None else centring @ constraint
        complement = np.linalg.qr(centring.reshape(-1, 1), mode="complete")[0][:, 1:]
        projection = complement if constraint is None else constraint @ complement
        held = replace(
            info,
            n_cols=projection.shape[1],
            penalty_matrix=projection.T @ omega @ projection,
            projection=projection,
            null_coordinates=None,
        )
        held.structural_ranks = structural_penalty_ranks(spec, held)
        return held

    def _held_basis_means(self, x: NDArray, weight: NDArray | None) -> dict:
        """Each held level's raw-basis mean over the training rows, read at their held values.

        A cap on the spline that reaches this term measures a level's curve
        against its own average over the training rows, as it measures the
        spline's (``_store_training_basis_mean``, each row counted as there);
        a held level's curve is read at the held values.
        Empty without such a cap.
        """
        spline = self._spline_spec
        capped = getattr(spline, "_training_basis_mean", None) is not None
        if not (self._level_clip and capped and reaches_interactions(spline)):
            return {}
        x, weight = counted_rows(x, weight)
        count = len(x) if weight is None else np.sum(weight)
        return {
            level: self._held_row_total(x, clip, weight) / count
            for level, clip in self._level_clip.items()
        }

    def _held_row_total(
        self, x: NDArray, clip: tuple[float, float], weight: NDArray | None = None
    ) -> NDArray:
        """The raw-basis rows a curve held past ``clip`` reads at ``x``, weighted and summed."""
        values, inverse = np.unique(x, return_inverse=True)
        counts = np.bincount(np.ravel(inverse), weights=weight, minlength=values.size)
        blocks = (
            slice(at, at + _CENTRING_BLOCK_ROWS)
            for at in range(0, values.size, _CENTRING_BLOCK_ROWS)
        )
        return sum(counts[at] @ self._held_rows(values[at], clip) for at in blocks)

    def _reach_corners(self, parent: str, spec: Any, partner: Any, intervals: int) -> Any:
        """This term's corners for a rule on either parent that reaches it (``_reach.Corners``).

        A slice along the spline at one level is the spline's basis on the main effect's
        coefficients plus that level's: one corner per level, the base's being the interaction
        left out. A level's group holds its corner, read where its curve is held (``_level_clip``).

        A cap on the factor compares a level with the base at one value of the spline: the
        level's own effect plus its curve there, a weighted average of the curve's coefficients
        where it moves. That is one corner per coefficient (``spline_partner``), on a basis that
        is non-negative and sums to one; any other is refused (``_reach.UnreachableError``). An
        ordered term in the spline's place is read at its levels, one corner each.
        """
        from superglm.features._reach import (
            Corners,
            Hold,
            UnreachableError,
            ordered_partner,
            partner_refusal,
            spline_partner,
        )

        levels: list[Any] = self._non_base
        clips, means = getattr(self, "_level_clip", {}), getattr(self, "_held_means", {})
        if parent == self.cat_name:
            if partner._term_kind == "ordered":

                def read(clip: tuple[float, float]) -> NDArray:
                    scored = partial(self._held_rows, clip=clip)
                    return level_rows(partner, self._spline_spec, scored)

                reads = read((-np.inf, np.inf))
                fields = ordered_partner(self.spline_name, len(reads))
            else:
                refusal = partner_refusal(self.spline_name, self._spline_spec)
                if refusal is not None:
                    raise UnreachableError(refusal)

                def read(clip: tuple[float, float]) -> NDArray:
                    return self._moving_rows(clip, intervals)[0]

                reads, fields = spline_partner(
                    self.spline_name,
                    self._knots,
                    self._degree,
                    (self._spline_spec._lo, self._spline_spec._hi),
                    self._spline_spec._stretch_inside,
                    intervals=intervals,
                    held=bool(self._level_clip),
                )

            held = {level: read(clip) for level, clip in self._level_clip.items()}
            count = max(map(len, [reads, *held.values()]))
            fields["count"] = fields["absent"] + count

            def coefficient_corners(group: GroupSlice) -> tuple[NDArray, NDArray]:
                # A level with fewer corners than another repeats its last.
                own = held.get(group.level, reads)
                to_gamma = np.zeros((count, len(levels), self._n_basis))
                to_gamma[:, levels.index(group.level)] = own[
                    np.minimum(np.arange(count), len(own) - 1)
                ]
                return fields["absent"] + np.arange(count), to_gamma

            return Corners(maps=coefficient_corners, **fields)
        margin, mean = None, None
        if self._stretch[0] is not None:
            margin, mean = self._spline_spec, self._spline_spec._training_basis_mean
            clips = dict.fromkeys(levels, (-np.inf, np.inf)) | clips
        # A rule on the spline holds on its own basis ``spec``, which an interaction it did not
        # reach at the fit need not be on (``_varying_coefficient_spline_spec``).
        elif type(self._spline_spec) is not type(spec) or not np.array_equal(
            self._knots, spec._knots
        ):
            raise UnreachableError(
                f"it was fitted on a basis of its own for {parent!r}, as an interaction is when the "
                "term's rules do not reach it, and the rules hold on the term's basis; refit with "
                "the rules in place, which builds the interaction on that basis"
            )
        return Corners(
            partner=("levels", self.cat_name, self._base_level, tuple(levels)),
            count=1 + len(levels),
            absent=True,
            maps=lambda group: (np.array([1 + levels.index(group.level)]), None),
            held={
                1 + levels.index(level): Hold(lo, hi, means.get(level, mean), margin)
                for level, (lo, hi) in clips.items()
            },
        )

    def _moving_rows(
        self, clip: tuple[float, float], intervals: int = 1
    ) -> tuple[NDArray, NDArray]:
        """Rows reading a curve held at the values ``clip`` as B-spline coefficients where it moves.

        It takes the values it has there and no other: held beside the range or at one value,
        it has one value. Also returns the coefficients' knots.
        """
        lo, hi = max(clip[0], self._spline_spec._lo), min(clip[1], self._spline_spec._hi)
        if lo < hi:
            return spline_coefficients(self._spline_spec, lo, hi, intervals)
        return self._raw_rows(np.clip([self._spline_spec._lo], *clip)), np.zeros(0)

    def _rule_sides(self, level: Hashable, specs: Mapping) -> tuple[Side, Side]:
        """The table of ``level``'s curve against the base, for this term's own rules."""
        clip = self._level_clip.get(level, (-np.inf, np.inf))
        curve = spline_side(
            specs[self.spline_name],
            self._spline_spec,
            np.eye(self._n_basis),
            partial(self._moving_rows, clip),
            partial(self._held_rows, clip=clip),
            self._given[0],
            clip,
        )
        return curve, level_side(self._cat_levels, level, self._given[1])

    def _raw_rows(self, x: NDArray) -> Any:
        """The spline's raw basis at ``x``: its own basis, policy included, where the curves follow it.

        On a stretch, exactly zero at every value outside it (``stretch_rows``).
        """
        if self._spline_spec._stretch_inside is not None:
            return stretch_rows(self._spline_spec, x)
        if self._margins_follow_policy:
            return self._spline_spec._basis_matrix(x).toarray()
        return self._spline_spec._raw_basis_matrix(x)

    def _held_rows(self, x: NDArray, clip: tuple[float, float]) -> NDArray:
        """The raw basis at ``x`` of a level whose curve is held at the values ``clip``.

        Past a held value the level reads the basis there, as its rows did when it was
        fitted, tapered toward a stretch end (``held_taper``).
        """
        rows = self._raw_rows(np.clip(x, *clip))
        margin = self._spline_spec
        if margin._stretch_inside is None:
            return rows
        return rows * held_taper(x, clip, margin)[:, None]

    def set_reparametrisation(self, R_inv_dict: dict[Hashable, NDArray] | NDArray) -> None:
        if isinstance(R_inv_dict, dict):
            self._R_inv_dict = R_inv_dict
            return

        arr = np.asarray(R_inv_dict, dtype=np.float64)
        if len(self._non_base) == 0:
            self._R_inv_dict = {}
            return

        n_cols = arr.shape[1] // len(self._non_base)
        if n_cols * len(self._non_base) != arr.shape[1]:
            raise ValueError("SplineCategorical R_inv array width is not divisible by level count.")

        self._R_inv_dict = {
            level: arr[:, i * n_cols : (i + 1) * n_cols] for i, level in enumerate(self._non_base)
        }

    @_zero_where_unpaired
    def transform(self, x_spline: NDArray, x_cat: NDArray) -> NDArray:
        x_spline = np.asarray(x_spline, dtype=np.float64).ravel()
        x_cat = _level_labels(self, x_cat)
        B = self._raw_rows(x_spline)
        clips = getattr(self, "_level_clip", {})

        blocks = []
        for level, part in level_parts(self, x_cat):
            B_level = B * part[:, None]
            mask = part > 0.0
            if level in clips and np.any(mask):
                B_level[mask] = self._held_rows(x_spline[mask], clips[level]) * part[mask, None]
            R_inv = self._R_inv_dict.get(level)
            if R_inv is not None:
                # R_inv already includes projection (P @ R_inv_local)
                B_level = B_level @ R_inv
            elif self._projection is not None:
                B_level = B_level @ self._projection
            blocks.append(B_level)
        return np.hstack(blocks)

    @_zero_where_unpaired
    def score(self, x_spline: NDArray, x_cat: NDArray, beta: NDArray) -> NDArray:
        """Score the interaction directly from its public runtime blocks."""
        x_spline = np.asarray(x_spline, dtype=np.float64).ravel()
        x_cat = _level_labels(self, x_cat)
        return self._score_resolved(x_spline, x_cat, beta)

    @_zero_where_unpaired
    def unseen_rows(self, x_spline: NDArray, x_cat: NDArray, tolerance: float) -> NDArray:
        """Rows where a curve departs past ``tolerance`` from an ``_unseen`` direction's constant.

        Measured against the Euclidean norm of each held basis row.
        """
        x_spline = np.asarray(x_spline, dtype=np.float64).ravel()
        found = np.zeros(len(x_spline), dtype=bool)
        for level, part in level_parts(self, _level_labels(self, x_cat)):
            if (unseen := self._unseen.get(level)) is None:
                continue
            mask = part > 0.0
            rows = self._held_rows(x_spline[mask], self._level_clip.get(level, (-np.inf, np.inf)))
            size = np.linalg.norm(rows, axis=1)
            moved = rows @ unseen - self._unseen_constant.get(level, 0.0)
            found[mask] |= np.linalg.norm(moved, axis=1) > tolerance * size
        return found

    def _score_resolved(
        self,
        x_spline: NDArray,
        x_cat: NDArray,
        beta: NDArray,
    ) -> NDArray:
        """Score labels already mapped into the fitted grouped-level domain.

        When the spline covariate has few distinct values relative to the row count, evaluates every
        level's curve once per distinct value via ``level_log_deviations`` and indexes the table
        per row.
        """
        width = 1 + len(self._non_base)
        if len(x_spline) > width:
            at, values = pd.factorize(x_spline, use_na_sentinel=False)
            if values.size * width <= x_spline.size:
                # Column 0 holds zeros for the base level and any label with no curve, NEON: and the
                # last what a blank reads of the levels' curves.
                table = np.zeros((values.size, width + 1))
                table[:, 1:-1] = self.level_log_deviations(values, beta)
                # Match distinct labels as the row-by-row route does; missing labels code as -1
                # and index the trailing zero entry.
                label_of, labels = pd.factorize(x_cat)
                column = np.zeros(len(labels) + 1, dtype=np.intp)
                for j, level in enumerate(self._non_base, start=1):
                    column[np.flatnonzero(labels == level)] = j
                if (shares := self._blank_shares.get(self.cat_name)) is not None:
                    table[:, -1] = table[:, 1:-1] @ shares
                    column[np.flatnonzero(labels == LEVEL)] = width
                return table[at, column[label_of]]
        B = sp.csr_matrix(self._raw_rows(x_spline))
        out = np.zeros(len(x_spline), dtype=np.float64)

        curves = zip(level_parts(self, x_cat), self._level_raw_coefficients(beta), strict=True)
        for (level, part), (_, beta_raw) in curves:
            mask = part > 0.0
            if not np.any(mask):
                continue
            clip = getattr(self, "_level_clip", {}).get(level)
            # A level held past a separated range reads its curve at the
            # clipped covariate there, as its rows did when it was fitted.
            rows_basis = B[mask] if clip is None else self._held_rows(x_spline[mask], clip)
            out[mask] += part[mask] * np.asarray(rows_basis @ beta_raw, dtype=np.float64).ravel()
        return out

    def _level_coefficient_maps(self) -> Iterator[tuple[str, NDArray | None, int]]:
        """Each non-base level with its fitted width and the map to raw-basis coefficients.

        The map is ``None`` where the fitted coefficients already are the
        raw-basis ones.  The one place the stacked coefficient vector's layout
        is decided, so scoring rows, tabulating the curves and propagating
        their covariance cannot read it three ways.
        """
        for level in self._non_base:
            R_inv = self._R_inv_dict.get(level)
            if R_inv is not None:
                yield level, R_inv, R_inv.shape[1]
            elif self._projection is not None:
                yield level, self._projection, self._projection.shape[1]
            else:
                yield level, None, self._n_basis

    def _level_raw_coefficients(self, beta: NDArray) -> Iterator[tuple[str, NDArray]]:
        """Each non-base level with its curve's coefficients on the raw basis."""
        beta = np.asarray(beta, dtype=np.float64).ravel()
        offset = 0
        for level, raw_map, n_cols in self._level_coefficient_maps():
            part = beta[offset : offset + n_cols]
            offset += n_cols
            yield level, part if raw_map is None else raw_map @ part

    @property
    def banded_levels(self) -> list:
        """Return the levels tabulated as curves by ``diagnostics.discretize``."""
        return self._non_base

    def level_design_rows(self, x: NDArray) -> Iterator[tuple[str, NDArray]]:
        """Each non-base level with the matrix taking its fitted coefficients to its curve at ``x``.

        Shape ``(len(x), width)``: ``rows @ beta_level`` is that level's
        column of :meth:`level_log_deviations`, held-range clip included, so
        a covariance of the fitted coefficients gives the curve's variance as
        ``rows @ cov @ rows.T``.
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        B = sp.csr_matrix(self._raw_rows(x))
        clips = getattr(self, "_level_clip", {})
        for level, raw_map, _ in self._level_coefficient_maps():
            clip = clips.get(level)
            basis = B if clip is None else self._held_rows(x, clip)
            rows = basis if raw_map is None else basis @ raw_map
            yield level, np.asarray(rows.toarray() if sp.issparse(rows) else rows, dtype=np.float64)

    def level_log_deviations(self, x: NDArray, beta: NDArray) -> NDArray:
        """Every non-base level's log deviation from the base curve at ``x``.

        Shape ``(len(x), len(non_base))``, columns in ``_non_base`` order, and
        the same numbers ``score`` gives a row of that level at that ``x``: it
        goes through the same coefficients and the same held-range clip.  One
        basis evaluation serves every level, so the cost is linear in the
        number of levels, which a loop over ``score`` or ``reconstruct`` is not.
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        B = sp.csr_matrix(self._raw_rows(x))
        clips = getattr(self, "_level_clip", {})
        out = np.zeros((len(x), len(self._non_base)), dtype=np.float64)
        for j, (level, beta_raw) in enumerate(self._level_raw_coefficients(beta)):
            clip = clips.get(level)
            basis = B if clip is None else self._held_rows(x, clip)
            out[:, j] = np.asarray(basis @ beta_raw, dtype=np.float64).ravel()
        return out

    def level_index(self, x_cat: NDArray) -> NDArray:
        """Each row's position ``j`` in ``_non_base``, or -1 for a row of the base level.

        The labels are routed as ``score`` routes them -- grouping, unseen
        policy and all -- so this is the level a row's curve is read for.
        """
        x_cat = _level_labels(self, x_cat)
        index = np.full(len(x_cat), -1, dtype=np.intp)
        for j, level in enumerate(self._non_base):
            index[x_cat == level] = j
        return index

    def banded_deviation(self, band: NDArray, x_cat: NDArray, cells: NDArray) -> NDArray:
        """Each row's cell: ``cells[band, j]`` for a row of non-base level ``j``, 0 for any other.
        NEON: A blank that reads the factor's average reads the levels' cells by their shares.

        ``cells`` is ``(bands, len(non_base))`` in ``_non_base`` order and
        ``band`` gives each row's band; the row's level is the one its curve
        would have been read for (``level_parts``).
        """
        out = np.zeros(len(band), dtype=np.float64)
        for j, (_, part) in enumerate(level_parts(self, _level_labels(self, x_cat))):
            rows = part > 0.0
            out[rows] += part[rows] * cells[band[rows], j]
        return out

    def reconstruct(self, beta: NDArray, n_points: int = 200) -> dict[str, Any]:
        x_grid = np.linspace(self._lo, self._hi, n_points)

        per_level: dict[str, dict[str, Any]] = {}
        for level in self._non_base:
            level_codes = np.full(n_points, level, dtype=object)
            log_rels = self._score_resolved(x_grid, level_codes, beta)
            per_level[level] = {
                "log_relativity": log_rels,
                "relativity": np.exp(log_rels),
            }

        return {
            "x": x_grid,
            "levels": self._non_base,
            "per_level": per_level,
            "base_level": self._base_level,
            "interaction": True,
        }


def _held_to_level_range(spec: Any, level: Hashable, x: Any) -> Any:
    """NEON: ``x`` as ``level``'s curve reads it, on its own rows and on a blank that shares it.

    A ``NumericCategorical`` or ``PolynomialCategorical`` level whose curve
    separates (``separation.separated_slopes``) is held beyond its rows'
    range, as ``extrapolation="clip"`` holds a spline.  A model saved before 0.41
    has no such record and predicts as it did.
    """
    ranges = getattr(spec, "_separated_ranges", None) or {}
    return np.clip(x, *ranges[level]) if level in ranges else x


# ── PolynomialCategorical ─────────────────────────────────────


class PolynomialCategorical:
    """Varying-coefficient interaction: polynomial curve per categorical level.

    For each non-base level, produces one group of the parent Polynomial's
    orthonormal component columns masked by the level indicator.

    The per-level columns come from the parent's *stored* factor (a deep
    copy of the fitted parent spec), so margins match the main effect
    exactly.  Note the parent's orthonormality is a whole-book property:
    within a single level the masked columns are not orthonormal under
    the level-conditional weights, and no per-level re-orthogonalization
    is attempted.
    """

    # NEON: Level shares a blank reads, by factor (``missing.factor_shares``); none in an older save.
    _blank_shares: Mapping = {}

    def __init__(self, poly_name: str, cat_name: str):
        self.poly_name = poly_name
        self.cat_name = cat_name

        self._poly = None
        self._n_poly_cols: int = 0
        self._lo: float = 0.0
        self._hi: float = 1.0
        self._non_base: list[str] = []
        self._base_level: str = ""
        self._cat_grouping = None
        self._cat_levels: list = []
        self._cat_unseen: str = "error"

    def __setstate__(self, state: dict) -> None:
        _restore_parent_policy(state, "_cat", "_non_base", "_base_level")
        self.__dict__.update(state)

    @property
    def parent_names(self) -> tuple[str, str]:
        return (self.poly_name, self.cat_name)

    def _poly_basis(self, x_poly: NDArray) -> NDArray:
        if self._poly is None:
            raise ValueError(
                f"PolynomialCategorical({self.poly_name!r}, {self.cat_name!r}) is not built."
            )
        return self._poly.transform(x_poly)

    def _level_basis(self, level: Hashable, x_poly: NDArray, P: NDArray) -> NDArray:
        """NEON: ``level``'s basis at ``x_poly``: ``P``, or read again where its range is held."""
        held = _held_to_level_range(self, level, x_poly)
        return P if held is x_poly else self._poly_basis(held)

    def build(
        self,
        x_poly: NDArray,
        x_cat: NDArray,
        parent_specs: dict,
        sample_weight: NDArray | None = None,
    ) -> list[GroupInfo]:
        from superglm.features.categorical import Categorical
        from superglm.features.polynomial import Polynomial

        poly_spec = parent_specs[self.poly_name]
        cat_spec = parent_specs[self.cat_name]
        if not isinstance(poly_spec, Polynomial):
            raise TypeError(f"Expected Polynomial spec for {self.poly_name}")
        if not isinstance(cat_spec, Categorical):
            raise TypeError(f"Expected Categorical spec for {self.cat_name}")
        if poly_spec._R is None:
            raise ValueError(
                f"Polynomial parent {self.poly_name!r} must be built before the interaction."
            )

        # Deep copy the fitted parent: margins evaluate through the same
        # stored orthonormalization factor as the main effect.
        self._poly = _zero_at_blanks(poly_spec)
        self._n_poly_cols = len(poly_spec.powers)
        self._lo = poly_spec._lo
        self._hi = poly_spec._hi
        self._non_base = list(cat_spec._non_base)
        self._base_level = cat_spec._base_level
        self._cat_grouping = cat_spec._grouping
        self._cat_levels = list(cat_spec._levels)
        self._cat_unseen = cat_spec.unseen

        x_poly = np.asarray(x_poly, dtype=np.float64).ravel()
        x_cat = _categorical_build_labels(
            x_cat,
            cat_spec,
            context=self.cat_name,
        )
        P = self._poly_basis(x_poly)
        self._blank_shares = factor_shares(self, parent_specs)
        return [
            GroupInfo(columns=P * part[:, None], n_cols=self._n_poly_cols)
            for _, part in level_parts(self, x_cat)
        ]

    def _reach_corners(self, parent: str, spec: Any, partner: Any, intervals: int) -> Any:
        """Refuse a cap on the factor that reaches this term (``_reach.UnreachableError``).

        A cap needs each level's curve bounded over the polynomial input's
        range by rows on its coefficients, and none are stated for this basis.
        """
        from superglm.features._reach import UnreachableError

        raise UnreachableError(
            "it is a polynomial per level, and no bounds are supplied for this "
            f"representation; give {self.poly_name!r} a spline (Spline(kind='cr'), 'ps' or "
            "'bs') so the interaction is a curve per level, or drop .with_interactions"
        )

    def transform(self, x_poly: NDArray, x_cat: NDArray) -> NDArray:
        x_poly = np.asarray(x_poly, dtype=np.float64).ravel()
        x_cat = _level_labels(self, x_cat)
        P = self._poly_basis(x_poly)
        parts = level_parts(self, x_cat)
        return np.hstack(
            [self._level_basis(level, x_poly, P) * part[:, None] for level, part in parts]
        )

    def score(self, x_poly: NDArray, x_cat: NDArray, beta: NDArray) -> NDArray:
        x_poly = np.asarray(x_poly, dtype=np.float64).ravel()
        x_cat = _level_labels(self, x_cat)
        P = self._poly_basis(x_poly)
        beta = np.asarray(beta, dtype=np.float64).ravel()
        out = np.zeros(len(x_poly), dtype=np.float64)
        offset = 0
        for level, part in level_parts(self, x_cat):
            b_level = beta[offset : offset + self._n_poly_cols]
            offset += self._n_poly_cols
            rows = part > 0.0
            if np.any(rows):
                out[rows] += part[rows] * (self._level_basis(level, x_poly, P)[rows] @ b_level)
        return out

    def reconstruct(self, beta: NDArray, n_points: int = 200) -> dict[str, Any]:
        """Each level's curve on the global grid.

        A level whose curve separates at fit (``_separated_ranges``) is read at
        its own rows' range and held there beyond it, as ``score`` holds it,
        so every report of the curve (relativities, plots, term inference)
        agrees with ``predict``.
        """
        x_grid = np.linspace(self._lo, self._hi, n_points)
        P_grid = self._poly_basis(x_grid)

        per_level: dict[str, dict[str, Any]] = {}
        offset = 0
        for level in self._non_base:
            b_level = beta[offset : offset + self._n_poly_cols]
            offset += self._n_poly_cols
            log_rels = self._level_basis(level, x_grid, P_grid) @ b_level
            per_level[level] = {
                "log_relativity": log_rels,
                "relativity": np.exp(log_rels),
            }

        return {
            "x": x_grid,
            "levels": self._non_base,
            "per_level": per_level,
            "base_level": self._base_level,
            "interaction": True,
        }


# ── NumericCategorical ─────────────────────────────────────────


class NumericCategorical:
    """Varying-slope interaction: per-level numeric slope.

    Single group of L-1 columns, each ``x_num * I(cat == level)``.
    Group lasso selects/deselects the entire interaction as a unit.
    """

    # Use geometry weights so the numeric training average weights rows equally under
    # prior and case weights, matching ``number_scale``.
    _build_weight = "geometry"
    # Fitted numeric average (where the factor's levels are reported) and display step;
    # ``None`` when absent from an older save, in which case levels are reported at 0.
    _number: NumberScale | None = None
    # NEON: Level shares a blank reads, by factor (``missing.factor_shares``); none in an older save.
    _blank_shares: Mapping = {}

    def __init__(self, num_name: str, cat_name: str):
        self.num_name = num_name
        self.cat_name = cat_name

        self._non_base: list[str] = []
        self._base_level: str = ""
        self._cat_grouping = None
        self._cat_levels: list = []
        self._cat_unseen: str = "error"

    def __setstate__(self, state: dict) -> None:
        _restore_parent_policy(state, "_cat", "_non_base", "_base_level")
        self.__dict__.update(state)

    @property
    def parent_names(self) -> tuple[str, str]:
        return (self.num_name, self.cat_name)

    def build(
        self,
        x_num: NDArray,
        x_cat: NDArray,
        parent_specs: dict,
        sample_weight: NDArray | None = None,
    ) -> GroupInfo:
        from superglm.features.categorical import Categorical
        from superglm.features.numeric import Numeric

        num_spec = parent_specs[self.num_name]
        cat_spec = parent_specs[self.cat_name]
        if not isinstance(num_spec, Numeric):
            raise TypeError(f"Expected Numeric spec for {self.num_name}")
        if not isinstance(cat_spec, Categorical):
            raise TypeError(f"Expected Categorical spec for {self.cat_name}")

        self._non_base = list(cat_spec._non_base)
        self._base_level = cat_spec._base_level
        self._cat_grouping = cat_spec._grouping
        self._cat_levels = list(cat_spec._levels)
        self._cat_unseen = cat_spec.unseen

        x_num = np.asarray(x_num, dtype=np.float64).ravel()
        x_cat = _categorical_build_labels(
            x_cat,
            cat_spec,
            context=self.cat_name,
        )
        self._blank_shares = factor_shares(self, parent_specs)
        there = np.isfinite(x_num)
        mass = None if sample_weight is None else np.asarray(sample_weight)[there]
        self._number = number_scale(x_num[there], mass)

        # A cap on the factor that reaches this term is stated at the ends of this range.
        if reaches_interactions(cat_spec):
            rows, _ = knot_geometry_data(x_num, sample_weight)
            self._num_range = num_spec.held_range(float(rows.min()), float(rows.max()))

        columns = np.column_stack([x_num * part for _, part in level_parts(self, x_cat)])
        return GroupInfo(columns=columns, n_cols=len(self._non_base))

    def _reach_corners(self, parent: str, spec: Any, partner: Any, intervals: int) -> Any:
        """This term's corners for a cap on its factor that reaches it (``_reach.Corners``).

        A level's line ``x * beta`` lies between its values at the two ends of
        the numeric input's training range (the rows of positive weight, kept
        at the build): one corner per end. The columns are fitted as they are.
        """
        from superglm.features._reach import Corners

        ends = np.unique(self._num_range)
        to_gamma = ends[:, None, None] * np.eye(len(self._non_base))
        return Corners(
            partner=("numeric", self.num_name),
            count=len(ends),
            absent=False,
            maps=lambda group: (np.arange(len(ends)), to_gamma),
            within=self._num_range,
        )

    def transform(self, x_num: NDArray, x_cat: NDArray) -> NDArray:
        x_num = np.asarray(x_num, dtype=np.float64).ravel()
        x_cat = _level_labels(self, x_cat)
        parts = level_parts(self, x_cat)
        cols = [_held_to_level_range(self, level, x_num) * part for level, part in parts]
        return np.column_stack(cols)

    def score(self, x_num: NDArray, x_cat: NDArray, beta: NDArray) -> NDArray:
        x_num = np.asarray(x_num, dtype=np.float64).ravel()
        x_cat = _level_labels(self, x_cat)
        beta = np.asarray(beta, dtype=np.float64).ravel()
        out = np.zeros(len(x_num), dtype=np.float64)
        for (level, part), slope in zip(level_parts(self, x_cat), beta, strict=True):
            rows = part > 0.0
            if np.any(rows):
                out[rows] += _held_to_level_range(self, level, x_num[rows]) * part[rows] * slope
        return out

    def reconstruct(self, beta: NDArray) -> dict[str, Any]:
        log_rels_per_unit: dict[str, float] = {}
        rels_per_unit: dict[str, float] = {}
        for i, level in enumerate(self._non_base):
            b = float(beta[i])
            log_rels_per_unit[level] = b
            rels_per_unit[level] = float(np.exp(b))
        if (shares := self._blank_shares.get(self.cat_name)) is not None:
            log_rels_per_unit[LEVEL] = float(shares @ np.ravel(beta))
            rels_per_unit[LEVEL] = float(np.exp(log_rels_per_unit[LEVEL]))
        return {
            "levels": self._non_base,
            "base_level": self._base_level,
            "log_relativities_per_unit": log_rels_per_unit,
            "relativities_per_unit": rels_per_unit,
            # a level whose slope separates at fit is held to its rows' range
            # (``_held_to_level_ranges``); the per-unit rate is that of the
            # curve inside it, and the line stops there
            "held_ranges": dict(getattr(self, "_separated_ranges", None) or {}),
            "interaction": True,
        }


def average_numbers(name: Any, interaction_specs: Any) -> dict[Any, NDArray]:
    """Return the per-level numeric evaluation points for factor ``name``.

    Maps each ``NumericCategorical`` interaction on ``name`` to one value per non-base
    level: the numeric training average from ``number_scale``, clamped to a held level's
    training range as in ``predict``. Empty when ``name`` has no per-level numeric slopes
    or the model stores no numeric averages.
    """
    return {
        pair: np.array(
            [_held_to_level_range(spec, level, spec._number.centre) for level in spec._non_base]
        )
        for pair, spec in (interaction_specs or {}).items()
        if isinstance(spec, NumericCategorical)
        and spec.cat_name == name
        and spec._number is not None
    }


def numbers_at_a_blank(name: Any, interaction_specs: Any) -> dict[Any, NDArray]:
    """NEON: Return what a blank in factor ``name`` reads of each level's slope at ``average_numbers``.

    NEON: The blank level's own number, or every level's by its share where a blank reads the average.
    """
    return {
        pair: average
        * np.ravel([part for _, part in level_parts(interaction_specs[pair], np.array([LEVEL]))])
        for pair, average in average_numbers(name, interaction_specs).items()
    }


def average_note(name: Any, interaction_specs: Any) -> str:
    """Return the summary note stating where factor ``name``'s levels are evaluated, or ``""``."""
    return "; ".join(
        f"{name} levels are reported at the training average "
        f"{interaction_specs[pair].num_name} = {interaction_specs[pair]._number.centre + 0.0:.6g} "
        f"because {pair} fits a separate slope per level"
        for pair in average_numbers(name, interaction_specs)
    )


def slopes_at_averages(
    name: Any, interaction_specs: Any, groups: Any, beta: NDArray
) -> dict[Any, float]:
    """NEON: Return the total log-effect shift at ``average_numbers``, by non-base level and blank."""
    added: dict[Any, float] = {}
    at_a_blank = numbers_at_a_blank(name, interaction_specs)
    for pair, average in average_numbers(name, interaction_specs).items():
        slopes = np.concatenate([beta[g.sl] for g in groups if g.feature_name == pair])
        own = dict(zip(interaction_specs[pair]._non_base, average * slopes, strict=True))
        own[LEVEL] = at_a_blank[pair] @ slopes
        for level, at in own.items():
            added[level] = added.get(level, 0.0) + float(at)
    return added


# ── CategoricalInteraction ────────────────────────────────────


def _pair_codes(
    x_cat1: NDArray,
    x_cat2: NDArray,
    non_base1: list,
    non_base2: list,
) -> NDArray:
    """Row-wise index into the non-base level pairs, ``-1`` off the grid.

    A two-categorical interaction is one-hot, so one integer describes a row:
    ``i1 * len(non_base2) + i2``, the order the pair list is generated in.  Rows at
    either parent's base level take ``-1``.
    """
    from superglm.features.categorical import _codes_against

    return _grid_codes(
        _codes_against(x_cat1, non_base1), _codes_against(x_cat2, non_base2), len(non_base2)
    )


def _grid_codes(idx1: NDArray, idx2: NDArray, n2: int) -> NDArray:
    """Map pre-coded parent non-base indices onto flat pair codes, or ``-1`` off the grid."""
    on_grid = (idx1 >= 0) & (idx2 >= 0)
    return np.where(on_grid, idx1 * n2 + idx2, -1).astype(np.intp, copy=False)


def blank_weights(
    shares: Sequence[NDArray], mass: NDArray, told: NDArray[np.bool_]
) -> tuple[NDArray, NDArray]:
    """NEON: Return the cell weights of every blank pair of two factors, and which pairs are open.

    NEON: ``shares`` holds each factor's share of its levels for a blank, ``mass`` the weight of
    each cell's rows and ``told`` the cells with an estimate; base levels come first. The pairs are
    a blank of the first factor beside each level and the blank of the second, then each level of
    the first beside a blank. A blank reads the cells by its shares, with any other cell at the value
    of the additive two-way fit by least squares to the others, weighted by ``mass`` (estimable
    marginal means: Searle, Speed and Milliken, Am. Stat. 34(4), 1980). Its weights then keep both
    factors' shares, so its design row is that sum of the cells' own rows. A level with rows beside
    a blank alone keeps its own effect there, and its cells differ as the others' do; one with rows
    but no estimate is left to its own effect. A pair is open where the cells fall into parts with
    no level in common and its shares differ between them: no row tells the parts' levels apart.
    """
    from superglm.model.estimability_ops import PREDICTION_TOLERANCE

    (n1, n2), alone1, alone2 = mass.shape, ~mass.any(axis=1), ~mass.any(axis=0)
    one = np.vstack([np.tile(shares[0], (n2 + 1, 1)), np.eye(n1)])
    two = np.vstack([np.eye(n2), np.tile(shares[1], (n1 + 1, 1))])
    gone = ~told & (alone1 | told.any(axis=1))[:, None] & (alone2 | told.any(axis=0))
    lost = np.hstack([one * (two @ gone.T), two * (one @ gone)])
    alone = np.concatenate([alone2, [False], alone1])
    beside, lost[alone] = lost[alone], 0.0
    mass = np.where(told, mass, 0.0)
    links = np.block([[np.diag(mass.sum(axis=1)), mass], [mass.T, np.diag(mass.sum(axis=0))]])
    links += (mass.sum() or 1.0) * beside.T @ beside
    # Scaled to a unit diagonal, so that rare cells do not decide the rank.
    size = np.sqrt(np.diag(links))
    size = np.divide(1.0, size, out=np.zeros_like(size), where=size > 0.0)
    effects = (lost * size) @ scipy.linalg.pinvh(size[:, None] * links * size) * size
    is_open = np.abs(effects @ links - lost).max(axis=1) > PREDICTION_TOLERANCE
    corrected = mass * (effects[:, :n1, None] + effects[:, None, n1:])
    return told * one[:, :, None] * two[:, None, :] + corrected, is_open


def interaction_cells(raw: dict[str, Any], values: str = "relativities") -> dict[tuple, float]:
    """A categorical interaction's non-base cells, ``raw[values]`` keyed by ``(level1, level2)``.

    The ``"level1:level2"`` labels of ``raw[values]`` are not unique once a level holds a
    colon (``("a", "b:c")`` and ``("a:b", "c")``), so the cells are read from the per-pair
    list aligned with ``raw["pairs"]``. A spec that returns only the labelled dict is read
    through its labels. A base cell is absent, and its value is 1 (0 on the log scale).
    """
    pairs = [tuple(pair) for pair in raw["pairs"]]
    per_pair = raw.get(f"pair_{values}")
    if per_pair is None:
        labelled = raw[values]
        per_pair = [labelled[f"{level1}:{level2}"] for level1, level2 in pairs]
    return dict(zip(pairs, map(float, per_pair), strict=True))


class InteractionCellLabelWarning(UserWarning):
    """Two cells of a categorical interaction share a ``"level1:level2"`` label.

    Raised by ``term_inference`` and ``reconstruct_feature`` when a level holds a colon:
    ``("x", "y:z")`` and ``("x:y", "z")`` are both labelled ``"x:y:z"``, so a dict keyed by
    those labels holds one value for both, and a fitted cell's label can read like a base
    cell's. The values themselves are right. Read each cell by its pair of levels from the
    per-pair fields the warning names, or rename the levels so none contains ``":"``.
    """


def shared_cell_labels(levels1, levels2) -> dict[str, list[tuple]]:
    """The ``"level1:level2"`` labels that several cells of the full grid share, with the cells."""
    cells_by_label: dict[str, list[tuple]] = {}
    for pair in itertools.product(levels1, levels2):
        cells_by_label.setdefault(f"{pair[0]}:{pair[1]}", []).append(pair)
    return {label: cells for label, cells in cells_by_label.items() if len(cells) > 1}


def warn_shared_cell_labels(name: str, raw: dict[str, Any], per_pair_fields: str) -> None:
    """Warn, at the caller's line, when ``raw``'s label-keyed dicts merge two cells."""
    pairs = raw["pairs"]
    shared = shared_cell_labels(
        raw.get("levels1") or dict.fromkeys(pair[0] for pair in pairs),
        raw.get("levels2") or dict.fromkeys(pair[1] for pair in pairs),
    )
    if not shared:
        return
    from superglm._warn import warn_caller

    examples = [f"{label!r} is {' and '.join(map(repr, cells))}" for label, cells in shared.items()]
    more = f", and {len(examples) - 3} more" if len(examples) > 3 else ""
    warn_caller(
        f"Interaction {name!r} has levels containing ':', so some of its cells share a "
        f"'level1:level2' label ({'; '.join(examples[:3])}{more}). A dict keyed by those "
        "labels gives one cell's value for the other. Read each cell by its pair of levels "
        f"from {per_pair_fields}, or rename the levels so none contains ':'.",
        InteractionCellLabelWarning,
    )


class CategoricalInteraction:
    """Cross-product interaction between two categorical features.

    Produces a single group of (L1-1) * (L2-1) indicator columns for
    all non-base level pairs.
    """

    # The builder asks for this by name: only a spec that prunes aliased cells
    # needs telling whether a selection penalty or fit-time rule makes that unsafe.
    accepts_alias_prune_flag = True
    # (pin_a, pin_b, pin_c) recorded by the build-time scan; unpickled models
    # saved before this field existed keep the unconstrained default.
    _bounded_groups_at_fit: tuple[bool, bool, bool] = (False, False, False)
    # The interaction its cap is against (``given_curve.read_given_crossing``).
    _given: Any = (None, None)
    # Mask of averaged blank pairs left undetermined at fit time (``blank_weights``), or None.
    _open_blanks_at_fit: NDArray | None = None
    # NEON: Level shares a blank reads, by factor (``missing.factor_shares``); none in an older save.
    _blank_shares: Mapping = {}
    # NEON: Sparse design rows of the blank pairs, in the order of ``blank_weights``, or None.
    _blank_rows: Any = None

    def __init__(
        self,
        cat1_name: str,
        cat2_name: str,
        *,
        constraint: ConstraintSpec | ConstraintRules | None = None,
    ):
        self.cat1_name = cat1_name
        self.cat2_name = cat2_name
        if constraint is not None:
            self.constraint_rules = interaction_rules(constraint, self.parent_names)

        self._non_base1: list[str] = []
        self._non_base2: list[str] = []
        self._base1: str = ""
        self._base2: str = ""
        self._pairs: list[tuple[str, str]] = []
        # ``_pairs`` is the emitted (kept) cells in fitted-coefficient order,
        # ``_all_pairs`` the full non-base grid in build order, and ``_grid_to_col`` maps
        # a full-grid cell to its emitted column (-1 when pruned).
        self._all_pairs: list[tuple[str, str]] = []
        self._pruned_pairs: list[tuple[str, str]] = []
        self._grid_to_col: NDArray | None = None
        self._cat1_grouping = None
        self._cat2_grouping = None
        self._cat1_levels: list = []
        self._cat2_levels: list = []
        self._cat1_unseen: str = "error"
        self._cat2_unseen: str = "error"

    def __setstate__(self, state: dict) -> None:
        _restore_parent_policy(state, "_cat1", "_non_base1", "_base1")
        _restore_parent_policy(state, "_cat2", "_non_base2", "_base2")
        self.__dict__.update(state)

    @property
    def parent_names(self) -> tuple[str, str]:
        return (self.cat1_name, self.cat2_name)

    def build(
        self,
        x_cat1: NDArray,
        x_cat2: NDArray,
        parent_specs: dict,
        sample_weight: NDArray | None = None,
        alias_prune: bool = True,
        informative: Sequence[NDArray[np.bool_]] = (),
    ) -> GroupInfo:
        from superglm.features.categorical import Categorical, _codes_against

        cat1_spec = parent_specs[self.cat1_name]
        cat2_spec = parent_specs[self.cat2_name]
        if not isinstance(cat1_spec, Categorical):
            raise TypeError(f"Expected Categorical spec for {self.cat1_name}")
        if not isinstance(cat2_spec, Categorical):
            raise TypeError(f"Expected Categorical spec for {self.cat2_name}")

        self._read_parents(cat1_spec, cat2_spec)
        x_cat1 = _categorical_build_labels(
            x_cat1,
            cat1_spec,
            context=self.cat1_name,
        )
        x_cat2 = _categorical_build_labels(
            x_cat2,
            cat2_spec,
            context=self.cat2_name,
        )
        # One-hot over the occupied cells, carried as codes so the builder makes a
        # CategoricalGroupMatrix and reaches the structured Gram kernels.
        idx1 = _codes_against(x_cat1, self._non_base1)
        idx2 = _codes_against(x_cat2, self._non_base2)
        nb2 = len(self._non_base2)
        codes = _grid_codes(idx1, idx2, nb2)

        # Record every observed cell, including base-level cells not represented by fitted columns.
        # Blank rows reading an averaged categorical parent belong to no cell.
        weight = np.ones(len(codes)) if sample_weight is None else np.asarray(sample_weight)
        gap, at = self._at_blanks(x_cat1, x_cat2)
        known, shape = weight > 0, (len(self._non_base1) + 1, nb2 + 1)
        known[gap] = False
        cells = (idx1 + 1) * (nb2 + 1) + idx2 + 1

        def met(rows: NDArray[np.bool_]) -> NDArray[np.bool_]:
            return np.bincount(cells[rows], minlength=shape[0] * shape[1]).reshape(shape) > 0

        seen = met(known)
        self._place_cells(seen, alias_prune)
        if self._blank_shares:
            told = np.all([seen, *(met(known & rows) for rows in informative)], axis=0)
            mass = np.bincount(cells[known], weight[known], told.size).reshape(shape)
            weights, is_open = blank_weights(self.full_shares(), mass, told)
            # NEON: A level whose claims are all beside a blank shares its effect there with a cell.
            first, second = (seen.any(axis=i) & ~told.any(axis=i) for i in (0, 1))
            claims = [
                np.bincount(at[(weight > 0)[gap] & rows[gap]], minlength=len(weights)) > 0
                for rows in informative
            ]
            is_open |= np.all([np.concatenate([first, [False], second]), *claims], axis=0)
            kept = slice(None) if self._grid_to_col is None else self._grid_to_col >= 0
            self._blank_rows = sp.csr_matrix(weights[:, 1:, 1:].reshape(len(weights), -1)[:, kept])
            if is_open.any():
                first, second = np.split(is_open, [nb2 + 2])
                known = np.zeros(shape, dtype=np.bool_)
                self._open_blanks_at_fit = np.block([[known, second[:, None]], [first]])
                warn_feature(
                    "NEON: the pairs of levels with claims do not settle the price of every blank: "
                    "they fall into groups with no level in common, or the claims of a level are all "
                    "beside a blank. Such a price depends on the base levels and has no standard "
                    "error. Use missing='level' to give blanks an estimate of their own.",
                    f"{self.cat1_name}:{self.cat2_name}",
                )
        if self._grid_to_col is not None:
            codes = np.where(codes >= 0, self._grid_to_col[np.maximum(codes, 0)], -1)

        # Report the width this term spans alongside the emitted width (the
        # identifiable rank).  Whether the group-lasso ``sqrt(p_g)`` weight and the df
        # ledger price the rank (``group_pricing="rank"``, default) or the spanned width
        # is the builder's decision (``_predictor_compiler._priced_group_dimension``).
        info = GroupInfo(
            columns=None,
            n_cols=len(self._pairs),
            cat_codes=codes,
            penalty_width=len(self._all_pairs),
        )
        if len(gap):
            met_pairs, at = np.unique(at, return_inverse=True)
            info.row_support = coded_support(codes, gap, self._blank_rows[met_pairs].toarray(), at)
        return info

    def _read_parents(self, cat1_spec: Any, cat2_spec: Any) -> None:
        """Copy level metadata and policies from both built parent factors and build ``_pairs``."""
        self._non_base1, self._non_base2 = list(cat1_spec._non_base), list(cat2_spec._non_base)
        self._base1, self._base2 = cat1_spec._base_level, cat2_spec._base_level
        self._cat1_grouping, self._cat2_grouping = cat1_spec._grouping, cat2_spec._grouping
        self._cat1_levels, self._cat2_levels = list(cat1_spec._levels), list(cat2_spec._levels)
        self._cat1_unseen, self._cat2_unseen = cat1_spec.unseen, cat2_spec.unseen
        self._blank_shares = factor_shares(
            self, {self.cat1_name: cat1_spec, self.cat2_name: cat2_spec}
        )
        self._pairs = [(lev1, lev2) for lev1 in self._non_base1 for lev2 in self._non_base2]
        if not self._pairs:
            raise ValueError(
                f"CategoricalInteraction {self.cat1_name}:{self.cat2_name} "
                "produced 0 pairs — at least one parent has only 1 level."
            )

    def _place_cells(
        self,
        seen: NDArray[np.bool_],
        alias_prune: bool = True,
    ) -> None:
        """Prune unobserved and aliased non-base pairs, recording cell maps.

        ``seen`` flags occupied cells with each parent's base level at index ``0``.
        """
        # Prune the cells this fit cannot identify, as Categorical.build pins levels
        # with no effective rows:
        # * empty cells (no positive-weight row): identically zero columns that each add
        #   a null direction to X'WX;
        # * aliased (copied) cells of nested parent levels (skipped when the caller passes
        #   ``alias_prune=False``, as under a selection penalty or a relativity cap on the
        #   crossing or either parent): when every non-blank positive-weight row at a
        #   non-base level of one parent sits on the other parent's non-base grid, its
        #   main effect matches the sum of its occupied cells on every non-blank row.
        #   Dropping one cell per nested level matches earliest-representative zeroing
        #   without forcing the dense streamed-QR fallback. NEON: Blank rows that read the
        #   average change nothing here: they read a sum of the occupied cells' rows, and where
        #   they do not (``blank_weights``) what they add is a main effect, which stays.
        # A grid with no occupied cell, or where the alias rule would empty the block,
        # keeps its columns and leaves rank handling to the solver.
        self._all_pairs, n_pairs = list(self._pairs), len(self._pairs)
        self._pruned_pairs, self._open_blanks_at_fit, self._grid_to_col = [], None, None
        self._seen_cells_at_fit = np.flatnonzero(seen)
        grid_occupied, nb2 = seen[1:, 1:].ravel(), len(self._non_base2)
        if not grid_occupied.any():
            return
        drop = ~grid_occupied
        nested = np.r_[
            seen[1:, 1:].any(axis=1) & ~seen[1:, 0], seen[1:, 1:].any(axis=0) & ~seen[0, 1:]
        ]
        if alias_prune and nested.any():
            grid = np.arange(n_pairs).reshape(-1, nb2)
            lines = [*grid, *grid.T]
            for level in np.flatnonzero(nested):
                drop[lines[level][grid_occupied[lines[level]]][-1]] = True
        kept = np.flatnonzero(~drop)
        if len(kept) == 0:
            # The alias rule would empty the block (e.g. a fully nested
            # one-cell grid).  Keep the occupied cells and let the solver
            # resolve the aliasing at runtime.
            kept = np.flatnonzero(grid_occupied)
        if len(kept) < n_pairs:
            remap = np.full(n_pairs, -1, dtype=np.intp)
            remap[kept] = np.arange(len(kept), dtype=np.intp)
            self._grid_to_col = remap
            self._pruned_pairs = [self._pairs[i] for i in range(n_pairs) if remap[i] < 0]
            self._pairs = [self._pairs[i] for i in kept]

    def _reach_corners(self, parent: str, spec: Any, partner: Any, intervals: int) -> Any:
        """This table's corners for a cap on ``parent`` that reaches it (``_reach.Corners``).

        At one level of the other factor each level of ``parent`` has its own
        effect plus its cell there: one corner per level of the other factor,
        its base's being the interaction left out. A cell the fit left out
        (``_pruned_pairs``) contributes zero and enters no corner. The
        columns are fitted as they are.
        """
        from superglm.features._reach import Corners

        first = parent == self.cat1_name
        own, other = self._non_base1, self._non_base2
        name, base = self.cat2_name, self._base2
        cells = np.array([(own.index(a), other.index(b)) for a, b in self._pairs])
        if not first:
            own, other, name, base, cells = other, own, self.cat1_name, self._base1, cells[:, ::-1]
        to_gamma = np.zeros((len(other), len(own), len(self._pairs)))
        to_gamma[cells[:, 1], cells[:, 0], np.arange(len(cells))] = 1.0
        return Corners(
            partner=("levels", name, base, tuple(other)),
            count=1 + len(other),
            absent=True,
            maps=lambda group: (1 + np.arange(len(other)), to_gamma),
        )

    def _rule_sides(self, level: None, specs: Mapping) -> tuple[Side, Side]:
        """The cells the fit kept, for this term's own rules; every other cell is 1.0."""
        del level, specs
        levels1, levels2 = self._pairs[0]
        cells = np.eye(len(self._pairs))
        first = level_side(self._cat1_levels, levels1)._replace(values=cells, to_basis=None)
        second = level_side(self._cat2_levels, levels2)
        if self._given[0]:
            first = first._replace(given=logs_of_pairs(self)[:, None])
            second = second._replace(given=np.eye(1))
        return first, second

    def _never_seen(self) -> NDArray[np.bool_] | None:
        """Return a mask of cells with no positive-weight training row, indexed by ``i * (n_2 + 1) + j``.

        Index ``0`` on either axis is that parent's base level; the trailing entry (for code
        ``-1``) is ``False``. Returns ``None`` if every cell was observed or no record exists.
        """
        seen = getattr(self, "_seen_cells_at_fit", None)
        size = (len(self._non_base1) + 1) * (len(self._non_base2) + 1)
        if seen is None or len(seen) == size:
            return None
        never = np.ones(size + 1, dtype=np.bool_)
        never[seen] = never[-1] = False
        return never

    def _at_blanks(self, x_cat1: NDArray, x_cat2: NDArray) -> tuple[NDArray, NDArray]:
        """NEON: Return the rows with a blank that reads its levels, and each one's place in ``_blank_rows``."""
        if not self._blank_shares:
            return np.empty(0, np.intp), np.empty(0, np.intp)
        one, two = (
            labels == LEVEL if name in self._blank_shares else np.zeros(len(labels), dtype=np.bool_)
            for name, labels in zip(self.parent_names, (x_cat1, x_cat2), strict=True)
        )
        gap, last = np.flatnonzero(one | two), len(self._non_base2) + 1
        beside1 = _codes_against(x_cat1[gap], self._non_base1) + 1
        beside2 = np.where(two[gap], last, _codes_against(x_cat2[gap], self._non_base2) + 1)
        return gap, np.where(one[gap], beside2, last + 1 + beside1)

    def blank_logs(self, beta: Sequence[float]) -> dict[tuple, float]:
        """NEON: Return the log effect of every pair with a blank that reads its levels, by labels."""
        levels = [self._base1, *self._non_base1], [self._base2, *self._non_base2]
        both = [[*own, LEVEL] for own in levels]
        one, two = np.array([*itertools.product(*both)], dtype=object).T
        gap, at = self._at_blanks(one, two)
        logs = self._blank_rows @ np.asarray(beta) if len(gap) else np.empty(0)
        return dict(zip(zip(one[gap], two[gap]), logs[at].tolist(), strict=True))

    def full_shares(self) -> list[NDArray[np.float64]]:
        """NEON: Return each factor's shares of a blank, base level first; all base where it has none."""
        sides = zip(self.parent_names, (self._non_base1, self._non_base2), strict=True)
        own = [self._blank_shares.get(name, np.zeros(len(levels))) for name, levels in sides]
        return [np.append(1.0 - its.sum(), its) for its in own]

    def _pruned_codes(self, x_cat1: NDArray, x_cat2: NDArray) -> NDArray:
        """Row codes in EMITTED column space; ``-1`` off-grid or pruned.

        ``_pair_codes`` indexes the full non-base grid.  After build-time
        pruning the emitted columns are a subset, so grid codes must pass
        through the stored remap; a pruned cell routes to ``-1`` and
        contributes zero -- exactly the coefficient its column carries in
        the unpruned parametrisation.
        """
        codes = _pair_codes(x_cat1, x_cat2, self._non_base1, self._non_base2)
        grid_to_col = getattr(self, "_grid_to_col", None)
        if grid_to_col is not None:
            codes = np.where(codes >= 0, grid_to_col[np.maximum(codes, 0)], -1)
        return codes

    def prediction_cells(self, x_cat1: NDArray, x_cat2: NDArray) -> NDArray[np.intp]:
        """Validate parent labels and return each row's emitted interaction column index, or ``-1``."""
        return self._pruned_codes(*self._predict_labels(x_cat1, x_cat2))

    def _predict_labels(self, x_cat1: NDArray, x_cat2: NDArray) -> tuple[NDArray, NDArray]:
        x_cat1 = _categorical_predict_labels(
            x_cat1,
            grouping=self._cat1_grouping,
            universe=self._cat1_levels,
            unseen=self._cat1_unseen,
            context=self.cat1_name,
        )
        x_cat2 = _categorical_predict_labels(
            x_cat2,
            grouping=self._cat2_grouping,
            universe=self._cat2_levels,
            unseen=self._cat2_unseen,
            context=self.cat2_name,
        )
        return x_cat1, x_cat2

    def transform(self, x_cat1: NDArray, x_cat2: NDArray) -> NDArray:
        labels = self._predict_labels(x_cat1, x_cat2)
        codes = self._pruned_codes(*labels)
        out = np.zeros((len(codes), len(self._pairs)), dtype=np.float64)
        on_grid = codes >= 0
        out[np.flatnonzero(on_grid), codes[on_grid]] = 1.0
        gap, at = self._at_blanks(*labels)
        if len(gap):
            out[gap] = self._blank_rows[at].toarray()
        return out

    def score(self, x_cat1: NDArray, x_cat2: NDArray, beta: NDArray) -> NDArray:
        labels = self._predict_labels(x_cat1, x_cat2)
        codes = self._pruned_codes(*labels)
        beta = np.asarray(beta, dtype=np.float64).ravel()
        # Pad with a zero sink so the off-grid rows (-1) gather 0.0.
        beta_ext = np.zeros(len(self._pairs) + 1, dtype=np.float64)
        beta_ext[: len(self._pairs)] = beta[: len(self._pairs)]
        out = beta_ext[np.where(codes < 0, len(self._pairs), codes)]
        gap, at = self._at_blanks(*labels)
        if len(gap):
            out[gap] = (self._blank_rows @ beta_ext[:-1])[at]
        return out

    def reconstruct(self, beta: NDArray) -> dict[str, Any]:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        # Report the FULL non-base grid: a pruned cell carries the coefficient rank
        # truncation would give it (zero), so table shapes do not depend on which cells
        # a training slice occupied.
        all_pairs = getattr(self, "_all_pairs", None) or self._pairs
        grid_to_col = getattr(self, "_grid_to_col", None)
        log_rels = {}
        rels = {}
        pair_log_rels = []
        for g, (lev1, lev2) in enumerate(all_pairs):
            col = g if grid_to_col is None else int(grid_to_col[g])
            value = float(beta[col]) if col >= 0 else 0.0
            label = f"{lev1}:{lev2}"
            log_rels[label] = value
            rels[label] = float(np.exp(value))
            pair_log_rels.append(value)
        return {
            "pairs": list(all_pairs),
            # Keyed "level1:level2", which two cells share when a level holds a colon;
            # ``interaction_cells`` reads the per-pair lists below instead.
            "log_relativities": log_rels,
            "relativities": rels,
            "pair_log_relativities": pair_log_rels,
            "pair_relativities": [float(np.exp(value)) for value in pair_log_rels],
            "levels1": [self._base1] + self._non_base1,
            "levels2": [self._base2] + self._non_base2,
            "base_level1": self._base1,
            "base_level2": self._base2,
            "pruned_pairs": list(getattr(self, "_pruned_pairs", [])),
            "interaction": True,
        }


# ── NumericInteraction ─────────────────────────────────────────


class NumericInteraction:
    """Product interaction between two numeric features.

    Single group of 1 column: ``x1 * x2``.
    """

    def __init__(self, num1_name: str, num2_name: str):
        self.num1_name = num1_name
        self.num2_name = num2_name

    @property
    def parent_names(self) -> tuple[str, str]:
        return (self.num1_name, self.num2_name)

    def _prep(self, x1: NDArray, x2: NDArray) -> tuple[NDArray, NDArray]:
        x1 = np.asarray(x1, dtype=np.float64).ravel()
        x2 = np.asarray(x2, dtype=np.float64).ravel()
        return x1, x2

    def build(
        self,
        x1: NDArray,
        x2: NDArray,
        parent_specs: dict,
        sample_weight: NDArray | None = None,
    ) -> GroupInfo:
        from superglm.features.numeric import Numeric

        s1 = parent_specs[self.num1_name]
        s2 = parent_specs[self.num2_name]
        if not isinstance(s1, Numeric):
            raise TypeError(f"Expected Numeric spec for {self.num1_name}")
        if not isinstance(s2, Numeric):
            raise TypeError(f"Expected Numeric spec for {self.num2_name}")

        x1s, x2s = self._prep(x1, x2)
        return GroupInfo(columns=(x1s * x2s).reshape(-1, 1), n_cols=1)

    def transform(self, x1: NDArray, x2: NDArray) -> NDArray:
        x1s, x2s = self._prep(x1, x2)
        return (x1s * x2s).reshape(-1, 1)

    def score(self, x1: NDArray, x2: NDArray, beta: NDArray) -> NDArray:
        x1s, x2s = self._prep(x1, x2)
        return x1s * x2s * float(np.asarray(beta, dtype=np.float64).ravel()[0])

    def _centred_values(self, x1: NDArray, x2: NDArray) -> NDArray:
        """The product column ``_score_centred`` differences about its centre."""
        x1s, x2s = self._prep(x1, x2)
        return x1s * x2s

    def _score_centred(self, x1: NDArray, x2: NDArray, beta: NDArray, centre: NDArray) -> NDArray:
        """``(x1 x2 - c) beta``: the product column about the fit's centre, differenced first."""
        values = self._centred_values(x1, x2)
        return (values - float(centre[0])) * float(np.asarray(beta, dtype=np.float64).ravel()[0])

    def reconstruct(self, beta: NDArray) -> dict[str, Any]:
        b = float(beta[0])
        return {
            "coef": b,
            "relativity_per_unit_unit": float(np.exp(b)),
            "interaction": True,
        }


# ── PolynomialInteraction ─────────────────────────────────────


class PolynomialInteraction:
    """Cross-product of two polynomial bases.

    Single group of ``n1 * n2`` columns formed by all pairwise products
    of the two parents' orthonormal components (constant excluded).
    Both margins evaluate through the parents' *stored* factors (deep
    copies of the fitted parent specs) — never re-orthogonalized.

    Note the parents' weight-orthonormality does not transfer to this
    block: pairwise products of two weight-orthonormal margins are not
    weight-orthonormal unless the margins are independent under the
    weights, so the standardized-group-lasso argument is a main-effect
    property and does not extend to the product columns.
    """

    def __init__(self, poly1_name: str, poly2_name: str):
        self.poly1_name = poly1_name
        self.poly2_name = poly2_name

        self._poly1 = None
        self._poly2 = None
        self._n1: int = 0
        self._n2: int = 0
        self._lo1: float = 0.0
        self._hi1: float = 1.0
        self._lo2: float = 0.0
        self._hi2: float = 1.0

    @property
    def parent_names(self) -> tuple[str, str]:
        return (self.poly1_name, self.poly2_name)

    def _marginal_bases(self, x1: NDArray, x2: NDArray) -> tuple[NDArray, NDArray]:
        if self._poly1 is None or self._poly2 is None:
            raise ValueError(
                f"PolynomialInteraction({self.poly1_name!r}, {self.poly2_name!r}) is not built."
            )
        return self._poly1.transform(x1), self._poly2.transform(x2)

    def _cross_design(self, x1: NDArray, x2: NDArray) -> NDArray:
        x1 = np.asarray(x1, dtype=np.float64).ravel()
        x2 = np.asarray(x2, dtype=np.float64).ravel()
        P1, P2 = self._marginal_bases(x1, x2)
        n = len(x1)
        n_cols = self._n1 * self._n2
        cols = np.empty((n, n_cols))
        idx = 0
        for j in range(self._n1):
            for k in range(self._n2):
                cols[:, idx] = P1[:, j] * P2[:, k]
                idx += 1
        return cols

    def build(
        self,
        x1: NDArray,
        x2: NDArray,
        parent_specs: dict,
        sample_weight: NDArray | None = None,
    ) -> GroupInfo:
        from superglm.features.polynomial import Polynomial

        s1 = parent_specs[self.poly1_name]
        s2 = parent_specs[self.poly2_name]
        if not isinstance(s1, Polynomial):
            raise TypeError(f"Expected Polynomial spec for {self.poly1_name}")
        if not isinstance(s2, Polynomial):
            raise TypeError(f"Expected Polynomial spec for {self.poly2_name}")
        if s1._R is None or s2._R is None:
            raise ValueError(
                f"Polynomial parents {self.poly1_name!r} and {self.poly2_name!r} "
                "must be built before the interaction."
            )

        self._poly1 = _zero_at_blanks(s1)
        self._poly2 = _zero_at_blanks(s2)
        self._n1, self._lo1, self._hi1 = len(s1.powers), s1._lo, s1._hi
        self._n2, self._lo2, self._hi2 = len(s2.powers), s2._lo, s2._hi

        cols = self._cross_design(x1, x2)
        return GroupInfo(columns=cols, n_cols=cols.shape[1])

    def transform(self, x1: NDArray, x2: NDArray) -> NDArray:
        return self._cross_design(x1, x2)

    def score(self, x1: NDArray, x2: NDArray, beta: NDArray) -> NDArray:
        x1 = np.asarray(x1, dtype=np.float64).ravel()
        x2 = np.asarray(x2, dtype=np.float64).ravel()
        P1, P2 = self._marginal_bases(x1, x2)
        C = np.asarray(beta, dtype=np.float64).reshape(self._n1, self._n2)
        return np.einsum("ij,jk,ik->i", P1, C, P2, optimize=True)

    def reconstruct(self, beta: NDArray, n_points: int = 50) -> dict[str, Any]:
        """Evaluate the surface on a grid without materialising a cross design.

        The product structure gives ``f(x1_i, x2_j) = P1[i] C P2[j]``, so the
        ``(n_points**2, n1*n2)`` meshgrid design is never formed.  ``surface[j, i] =
        f(x1[i], x2[j])`` (``np.meshgrid``'s default ``"xy"`` indexing), reached by the
        association ``TensorInteraction`` uses.
        """
        x1_grid = np.linspace(self._lo1, self._hi1, n_points)
        x2_grid = np.linspace(self._lo2, self._hi2, n_points)
        P1, P2 = self._marginal_bases(x1_grid, x2_grid)
        C = np.asarray(beta, dtype=np.float64).reshape(self._n1, self._n2)
        surface = P2 @ C.T @ P1.T
        return {
            "x1": x1_grid,
            "x2": x2_grid,
            "log_relativity": surface,
            "relativity": np.exp(surface),
            "interaction": True,
        }


# ── Row-wise Kronecker utility ────────────────────────────────


def _row_kron_columns(B1: sp.spmatrix, B2: sp.spmatrix) -> sp.csr_matrix:
    """``_row_kron`` by SciPy column products, for factors with a non-finite entry."""
    B1c = sp.csc_matrix(B1)
    B2c = sp.csc_matrix(B2)
    k2 = B2c.shape[1]
    blocks = []
    for j1 in range(B1c.shape[1]):
        c1 = B1c[:, j1]
        for j2 in range(k2):
            blocks.append(c1.multiply(B2c[:, j2]))
    return sp.csr_matrix(sp.hstack(blocks, format="csr"))


@njit(cache=True, nogil=True)
def _row_kron_counts(p1, i1, d1, p2, i2, d2, counts):  # pragma: no cover - compiled
    """Stored entries of each row of the row-wise Kronecker product: nonzero products only."""
    for r in range(counts.shape[0] - 1):
        stored = 0
        for a in range(p1[r], p1[r + 1]):
            for b in range(p2[r], p2[r + 1]):
                if d1[a] * d2[b] != 0.0:
                    stored += 1
        counts[r + 1] = stored


@njit(cache=True, nogil=True)
def _row_kron_fill(p1, i1, d1, p2, i2, d2, k2, indptr, indices, data):  # pragma: no cover
    """Fill each row's entries in column order ``j1 * k2 + j2`` (sorted ``j1``, then ``j2``)."""
    for r in range(indptr.shape[0] - 1):
        out = indptr[r]
        for a in range(p1[r], p1[r + 1]):
            for b in range(p2[r], p2[r + 1]):
                value = d1[a] * d2[b]
                if value != 0.0:
                    indices[out] = i1[a] * k2 + i2[b]
                    data[out] = value
                    out += 1


def _warmup_row_kron() -> None:
    """Compile the row Kronecker kernels for the operands an interaction build passes (empty)."""
    i64, f64 = np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.float64)
    empty = np.zeros(0, dtype=np.int64)
    _row_kron_counts(i64, empty, f64, i64, empty, f64, np.zeros(0, dtype=np.int64))
    _row_kron_fill(
        i64, empty, f64, i64, empty, f64, 0, np.zeros(1, dtype=np.int64),
        np.zeros(0, dtype=np.int32), f64,
    )  # fmt: skip


_POOLED_BUILD_KERNELS = (_row_kron_counts, _row_kron_fill)
"""The kernels an interaction build runs on its pool worker (``_predictor_compiler``):
``nogil``, never ``prange``, writing only the arrays the call allocates."""


def _row_kron(B1: sp.spmatrix, B2: sp.spmatrix) -> sp.csr_matrix:
    """Row-wise Kronecker product of two sparse matrices.

    For B1 (n, k1) and B2 (n, k2), returns T (n, k1*k2) with T[i, :] = B1[i, :] ⊗
    B2[i, :]; column j1*k2 + j2 is B1[:,j1] * B2[:,j2].  Two compiled sweeps
    (count, then fill) store each product of two stored entries once, nonzeros
    only, in sorted column order: entry for entry the matrix the column loop
    built.  A non-finite entry keeps the column loop (``_row_kron_columns``),
    since SciPy multiplies it by the other column's implicit zeros as well.
    """
    B1c = sp.csr_matrix(B1)
    B2c = sp.csr_matrix(B2)
    if not (np.all(np.isfinite(B1c.data)) and np.all(np.isfinite(B2c.data))):
        return _row_kron_columns(B1, B2)
    B1c.sum_duplicates()
    B2c.sum_duplicates()
    B1c.sort_indices()
    B2c.sort_indices()
    n, k1 = B1c.shape
    k2 = B2c.shape[1]
    args = (
        B1c.indptr.astype(np.int64),
        B1c.indices.astype(np.int64),
        np.asarray(B1c.data, dtype=np.float64),
        B2c.indptr.astype(np.int64),
        B2c.indices.astype(np.int64),
        np.asarray(B2c.data, dtype=np.float64),
    )
    counts = np.zeros(n + 1, dtype=np.int64)
    _row_kron_counts(*args, counts)
    indptr = np.cumsum(counts)
    index_dtype = _row_kron_index_dtype(int(indptr[-1]), k1 * k2)
    # The fill writes the final index dtype: no int64 copy at the build's peak.
    indices = np.empty(int(indptr[-1]), dtype=index_dtype)
    data = np.empty(int(indptr[-1]), dtype=np.float64)
    _row_kron_fill(*args, k2, indptr, indices, data)
    T = sp.csr_matrix((data, indices, indptr.astype(index_dtype)), shape=(n, k1 * k2))
    T.has_sorted_indices = True
    return T


def _uncentred_margin(candidate) -> NotImplementedError:
    """The refusal of a one-argument custom margin under unequal geometry weights."""
    return NotImplementedError(
        f"{type(candidate).__name__}'s tensor margin cannot certify unequal geometry "
        "weights: it takes x alone. Implement tensor_marginal_ingredients(x, *, support=..., "
        "counts=...) to evaluate the basis on support and centre it on counts, or fit with "
        "equal positive weights."
    )


def _row_kron_index_dtype(nnz: int, n_cols: int) -> type:
    """The index dtype ``_row_kron`` stores: int32 while the entries and columns fit in it."""
    return np.int32 if max(nnz, n_cols) <= np.iinfo(np.int32).max else np.int64


def _rows_repeat(basis: NDArray, index: NDArray, block_rows: int = 65_536) -> bool:
    """Whether the rows of ``basis`` sharing an ``index`` value are bit for bit equal.

    Compared ``block_rows`` rows at a time, so the check copies no more of
    the basis than one block.
    """
    first = np.empty(int(index.max()) + 1, dtype=np.intp)
    first[index[::-1]] = np.arange(index.size - 1, -1, -1, dtype=np.intp)
    bits = np.ascontiguousarray(basis, dtype=np.float64).view(np.uint64)
    return all(
        np.array_equal(
            bits[first[index[start : start + block_rows]]], bits[start : start + block_rows]
        )
        for start in range(0, index.size, block_rows)
    )


def _tensor_cell_support(basis1: NDArray, distinct1, basis2: NDArray, distinct2):
    """The row support of ``_row_kron(basis1, basis2)``, formed on its occupied cells.

    The product's rows repeat by occupied cell, the distinct ``(x1, x2)`` pairs of
    the margins' groupings (``TensorMarginalInfo.distinct``), and each is formed
    once (Wood, Li, Shaddick & Augustin 2017; Li & Wood 2020).  The support found
    on those rows is the one scanning the full product finds; ``DECLINED`` when the
    gates decline it.  ``None`` leaves the scan to the builder: a margin without a
    grouping or with projected rows differing within a covariate value, cells that
    do not repeat or whose dense support would hold over half the rows, or a hash
    collision.
    """
    from superglm._group_matrix import _group_matrix_support as support

    n = basis1.shape[0]
    if n == 0 or distinct1 is None or distinct2 is None:
        return None
    if n < support._MIN_CALIBRATED_ROWS:
        return support.DECLINED
    _, first, cell = np.unique(
        distinct1[1] * distinct2[0].size + distinct2[1], return_index=True, return_inverse=True
    )
    support_bytes = 8 * first.size * basis1.shape[1] * basis2.shape[1]
    if first.size == n or (
        2 * first.size > n and support_bytes > support.DEFAULT_MAX_SUPPORT_BYTES
    ):
        return None
    if not (_rows_repeat(basis1, distinct1[1]) and _rows_repeat(basis2, distinct2[1])):
        return None
    rows = _row_kron(sp.csr_matrix(basis1[first]), sp.csr_matrix(basis2[first]))
    cell = np.asarray(cell, dtype=np.intp).ravel()
    nnz = int(np.bincount(cell, minlength=first.size) @ np.diff(rows.indptr))
    width = np.dtype(_row_kron_index_dtype(nnz, rows.shape[1])).itemsize
    return support.detect_cell_support(
        rows, cell, nnz=nnz, replaced_bytes=nnz * (8 + width) + (n + 1) * width
    )


def _row_kron_dense(B1: NDArray, B2: NDArray) -> NDArray:
    """Dense row-wise Kronecker product for discretized tensor support."""
    return np.einsum("ij,ik->ijk", B1, B2).reshape(B1.shape[0], B1.shape[1] * B2.shape[1])


def _declare_level_penalties(term, groups, rows, index, weights, own_effect):
    """The levels share the parent's penalty but identify its null directions on their own rows.

    ``rows[index]`` is the raw basis the fit reads on each observation, with
    one row of ``rows`` per distinct value or bin, and ``weights`` are the
    fit's precision weights. A level reads the rows its observations of
    positive weight reach: its curve is centred on the whole column, so one
    value leaves its null direction a constant only the row count would miss.
    """
    ranks = structural_penalty_ranks(term._spline_spec, groups[0]) if groups else None
    term._unseen, term._unseen_constant = {}, {}
    for level, info in zip(term._non_base, groups, strict=True):
        info.structural_ranks = ranks
        mask = info.spline_cat_mask
        reached, position = np.unique(index[mask], return_inverse=True)
        mass = np.bincount(
            np.ravel(position),
            weights=None if weights is None else weights[mask],
            minlength=reached.size,
        )
        seen = mass > 0
        _declare_curve(term, level, info, rows[reached[seen]], mass[seen], own_effect)


def _declare_curve(term, level, info: GroupInfo, rows: Any, weights: NDArray, own_effect) -> None:
    """Declare ``level``'s curve's null directions (``declared_null_coordinates``), or drop some.

    ``rows`` are the raw basis rows read with positive ``weights``. A smoothing-penalty
    null direction that ``rows`` leave at zero carries only rounding, which whitening
    would scale up. With ``own_effect`` active (outside a stretch), any null direction
    constant across ``rows`` duplicates the level's unpenalised main effect. Such
    directions leave the block, keeping the flattest representative in raw-coefficient
    differences, and are stored in ``term._unseen`` (with constants in ``_unseen_constant``).
    """
    info.null_coordinates = declared_null_coordinates(term._spline_spec, info, rows, weights)
    if info.null_coordinates is not None:
        return
    omega = np.zeros((info.n_cols,) * 2) if info.penalty_matrix is None else info.penalty_matrix
    projection = np.eye(info.n_cols) if info.projection is None else info.projection
    null = _penalty_null_space(omega, info)
    seen, turn, constant = 0, np.eye(null.shape[1]), np.zeros(null.shape[1])
    if weights.size:
        read = rows @ (projection @ null)
        if own_effect and term._spline_spec._stretch_inside is None:
            constant = read.mean(axis=0)
        sizes, turn = np.linalg.svd(np.linalg.qr(read - constant, mode="r"))[1:]
        seen = int(np.count_nonzero(sizes > SHARED_RANK_POLICY.factor_rcond * abs(rows).max()))
    unseen = projection @ (null @ turn[seen:].T)
    if not 0 < unseen.shape[1] < info.n_cols:
        return
    term._unseen[level], term._unseen_constant[level] = unseen, constant @ turn[seen:].T
    slopes = np.diff(unseen, axis=0).T @ np.diff(projection, axis=0)
    basis = np.linalg.svd(slopes)[2][unseen.shape[1] :].T
    info.n_cols, info.projection = basis.shape[1], projection @ basis
    if info.penalty_matrix is not None:
        info.penalty_matrix = basis.T @ omega @ basis


def _normalize_cardinal_margin(info: TensorMarginalInfo) -> None:
    """Scale the cardinal penalty and its root together before tensor assembly."""
    if info.penalty_root is None:
        info.normalize_penalty = True
        return
    scale = np.linalg.norm(info.penalty_root, 2) if info.penalty_root.size else 0.0
    if scale > 0.0:
        info.penalty_root = info.penalty_root / scale
        info.penalty = info.penalty_root.T @ info.penalty_root


def _require_one_tensor_null(n_null: int) -> None:
    if n_null != 1:
        raise ValueError(f"Expected 1 null eigenvalue for centered tensor penalty, got {n_null}.")


def declared_group_names(interaction_specs: Mapping[str, Any]) -> set[str]:
    """The group names the interactions declare, fitted or not.

    A decomposed tensor declares its bilinear and wiggly groups. Rows that do not identify
    the bilinear direction leave that group out of the fit (``_build_group_infos``), and its
    name stays one the model knows, which selects nothing.
    """
    return {
        f"{name}:{subgroup}"
        for name, spec in interaction_specs.items()
        if isinstance(spec, TensorInteraction) and spec._decompose
        for subgroup in ("bilinear", "wiggly")
    }


def _normalize_tensor_penalty(S: NDArray) -> NDArray:
    """Scale a marginal tensor penalty to unit leading eigenvalue.

    mgcv rescales marginal penalties before constructing tensor penalties; this
    keeps margins on comparable scales.  A penalty is left as it is when its
    largest eigenvalue is not positive and finite, or when its spectrum is not
    positive semidefinite to the eigensolver's resolution
    (``_eigensolver_relative_bar`` widened by the rank policy's
    ``certification_band``).  Both tests are relative, so a margin's units cannot
    trip them.
    """
    eigvals = np.linalg.eigvalsh(S)
    if not eigvals.size:
        return S
    max_eig = float(eigvals[-1])
    if not (np.isfinite(max_eig) and max_eig > 0.0):
        return S
    resolution = SHARED_RANK_POLICY.certification_band * _eigensolver_relative_bar(S.shape[0])
    if -float(eigvals[0]) > resolution * max_eig:
        return S
    return S / max_eig


def _range_spread(margin: TensorMarginalInfo) -> float:
    """A margin's least penalised direction's eigenvalue over its most penalised's, on its range.

    The range is the structural penalty's (``TensorMarginalInfo.structural_penalty``),
    so a direction the real penalty puts under round-off still counts; 1.0 for a
    margin without a structural penalty, whose spectrum the split does not read
    against one.
    """
    if margin.structural_penalty is None:
        return 1.0
    values, vectors = np.linalg.eigh(_normalize_tensor_penalty(margin.structural_penalty))
    basis = vectors[:, ~_null_mask(values)]
    restricted = np.linalg.eigvalsh(basis.T @ margin.penalty @ basis)
    return max(float(restricted[0]), 0.0) / float(restricted[-1])


_TENSOR_SCORE_CHUNK_SIZE = 8192
_TENSOR_SCORE_SAMPLE_SIZE = 4096
_SMALL_FRAME_ROWS = 16
_MAX_TENSOR_SCORE_SUPPORT_CELLS = 2_000_000


def _raw_band(raw: NDArray) -> tuple[NDArray, NDArray]:
    """Band-compress a raw spline support into ``(offsets, values)``.

    Row ``r`` of ``raw`` is ``values[r]`` at columns ``offsets[r]:offsets[r] +
    width``, with ``width`` the widest span of non-zeros.  The window is clamped to
    ``offsets <= k - width`` because the kernel indexes it without a bounds check
    (a clamped knot vector puts a lone non-zero in the last column at the upper
    boundary).  A row of zeros, a point outside a margin's stretch, spans nothing.
    """
    nonzero = raw != 0.0
    first = np.argmax(nonzero, axis=1)
    last = raw.shape[1] - 1 - np.argmax(nonzero[:, ::-1], axis=1)
    width = int(np.max(np.where(nonzero.any(axis=1), last - first + 1, 1)))
    offsets = np.minimum(first, raw.shape[1] - width).astype(np.intp)
    return offsets, np.take_along_axis(raw, offsets[:, None] + np.arange(width), axis=1)


def _margin_rows(info: TensorMarginalInfo, x: NDArray, *, kernels: bool = True) -> NDArray:
    """A margin's raw basis at ``x``, dense, from the compiled kernels where they serve it.

    ``kernels=False`` gives the library's rows instead, from which a fit's bases are built. A
    margin following its spline's extrapolation policy (``TensorMarginalInfo.follows_policy``)
    reads that spline's basis at ``x`` as it is, so past the training range it continues, holds
    or refuses as the spline does. Any other margin reads ``raw_basis_eval`` at ``x`` clamped to
    the range, as every margin did before. A margin on a stretch reads its spline so on the
    values inside the stretch, and is exactly zero at every other (``stretch_rows``).
    """
    x = np.asarray(x, dtype=np.float64)
    if not info.follows_policy:
        held = np.clip(x, info.lo, info.hi)
        if kernels:
            return _basis_kernels.dense_raw_basis(info.raw_basis_eval, held)
        return np.asarray(info.raw_basis_eval(held), dtype=np.float64)
    evaluator: Any = info.raw_basis_eval  # bound to the spline ``tensor_marginal_info`` read
    spline = evaluator.__self__
    if info.inside is not None:
        whole = replace(info, inside=None)
        return stretch_rows(spline, x, lambda inside: _margin_rows(whole, inside, kernels=kernels))
    if kernels:
        in_range = bool(np.all((x >= info.lo) & (x <= info.hi)))
        return _basis_kernels.dense_basis(spline, x, in_range=in_range)
    return spline._basis_matrix(x).toarray()


def _tensor_raw_channels(
    info1: TensorMarginalInfo,
    support1: NDArray,
    info2: TensorMarginalInfo,
    support2: NDArray,
) -> TensorRawChannels | None:
    """The raw band of both margins with the joint projection, or ``None``.

    ``info.basis`` is ``raw @ info.projection``, so a cross-Gram accumulated in the
    band and projected afterwards is the same block up to round-off.  A pair keeps
    its stored centred channels when the band is no narrower than the centred joint
    row (the cardinal ``cr`` basis).  A custom spline whose ``raw_basis_eval``
    disagrees with its basis is not re-checked here.
    """
    if not (np.any(info1.basis) and np.any(info2.basis)):
        # A zero margin basis (such as a still margin, holding one value over the rows) keeps no
        # raw band. Projecting the band would put rounding into cross-Grams with other surfaces
        # beside an exact-zero diagonal Gram.
        return None
    raw1 = _margin_rows(info1, support1, kernels=False)
    raw2 = _margin_rows(info2, support2, kernels=False)
    offsets1, values1 = _raw_band(raw1)
    offsets2, values2 = _raw_band(raw2)
    if values1.shape[1] * values2.shape[1] >= info1.K_eff * info2.K_eff:
        return None
    return TensorRawChannels(
        offsets1=offsets1,
        values1=values1,
        offsets2=offsets2,
        values2=values2,
        k2_raw=raw2.shape[1],
        projection=np.kron(info1.projection, info2.projection),
    )


# ── TensorInteraction ─────────────────────────────────────────


class TensorInteraction:
    """Interaction-only tensor product spline (`ti`) term.

    Builds centered marginal bases from parent spline specs, inheriting
    their knot vectors, penalties, and boundary constraints.  Forms
    the row-wise Kronecker product to yield an interaction-only surface:
    constant and main-effect directions are excluded structurally.

    The tensor penalty is ``kron(S1, I) + kron(I, S2)`` on the centered
    marginals.  This leaves the bilinear ``x1 * x2`` direction in the
    tensor null space while excluding the constant, ``x1`` and ``x2``
    lower-order pieces.  Group lasso can still zero the whole
    interaction block cleanly.

    Parameters
    ----------
    feat1_name, feat2_name : str
        Names of the parent spline features.
    n_knots : tuple of int or None
        ``(n_knots1, n_knots2)`` interior knots for each marginal basis.
        When None (default), the parent's knot count is used directly.
    decompose : bool
        If True, split the centered tensor basis into a 1D bilinear subgroup
        and a wiggly subgroup. This is useful when you want the bilinear null
        space to be selectable/shrinkable separately from the higher-order
        interaction surface.
    stretch : pair or None
        Puts the interaction on a stretch of one parent or of both, outside
        which it is exactly 1.0. A pair aligned with the two parents: each
        entry is ``None``, for a parent covered whole, or that parent's
        ``(lo, hi)`` with ``None`` for an open end, as in
        ``stretch=((None, 30), None)`` for the first parent below 30.
        ``interaction(age.below(30), power)`` declares the same from two terms.
        On a numeric spline the interaction fades to 1.0 at each end; an
        ordered term's ends are level labels, and its stretch is the set of
        levels from one to the other, both included.
    """

    # The weights its build learns from (``_predictor_compiler._Build.weight``).
    # Its margins follow the model geometry.
    _build_weight = "geometry"

    # The parents whose flat stretches their rules hold in this tensor too
    # (``.with_interactions``), decided when the term is built.
    _flat_margins: tuple[str, ...] = ()
    # Margins with a period; a closed curve has no unpenalised linear part.
    _closed_margins: tuple[str, ...] = ()
    # Each parent's stretch, None for a parent the interaction covers whole. The class
    # default is what a term pickled before stretches reads.
    _stretch: tuple[Ends | None, Ends | None] = (None, None)
    # The stretch as it prints once built, with the ends its fit found.
    _read_stretch: tuple[Ends | None, Ends | None] | None = None
    # On stretches of both parents, whether no row of positive weight lies on both at once:
    # every column of the term is then zero on the rows, and the data do not determine it.
    _no_row_inside: bool = False
    # The interaction its cap is against (``given_curve.read_given_crossing``).
    _given: Any = (None, None)
    # Whether either parent opts in to blank values (``_zero_where_unpaired``).
    _reads_blanks: bool = False

    def __init__(
        self,
        feat1_name: str,
        feat2_name: str,
        *,
        n_knots: tuple[int, int] | None = None,
        decompose: bool = False,
        stretch: Any = None,
        constraint: ConstraintSpec | ConstraintRules | None = None,
    ):
        self.feat1_name = feat1_name
        self.feat2_name = feat2_name
        self._n_knots = n_knots
        self._decompose = decompose
        self._stretch = checked_stretch(stretch)
        if decompose and self._stretch != (None, None):
            raise ValueError(
                f"TensorInteraction({feat1_name!r}, {feat2_name!r}, decompose=True) on a "
                "stretch: splitting off the bilinear part is not available for an "
                "interaction on a stretch; pass decompose=False"
            )

        if constraint is not None:
            if decompose:
                raise ValueError(
                    f"TensorInteraction({feat1_name!r}, {feat2_name!r}, decompose=True) takes no "
                    "constraint=; pass decompose=False"
                )
            self.constraint_rules = interaction_rules(constraint, self.parent_names, self._stretch)

        # State set during build()
        self._marginal1: TensorMarginalInfo | None = None
        self._marginal2: TensorMarginalInfo | None = None
        self._p1: int = 0
        self._p2: int = 0
        self._R_inv: NDArray | None = None

    @property
    def parent_names(self) -> tuple[str, str]:
        return (self.feat1_name, self.feat2_name)

    def stretch_text(self) -> str | None:
        """Where the interaction applies and where it is 1.0; None without a stretch.

        Once built, with the ends the fit kept (``kept_stretch``).
        """
        inside = [None if m is None else m.inside for m in (self._marginal1, self._marginal2)]
        ends = self._read_stretch or self._stretch
        text = stretch_text(self.parent_names, ends, (inside[0], inside[1]))
        if text is not None and self._no_row_inside:
            text += (
                ". No row lies on both stretches at once, so the data do not determine this "
                "interaction"
            )
        return text

    def _stretch_margins(
        self,
        x1: NDArray,
        x2: NDArray,
        parent_specs: dict,
        weight: NDArray | None,
        margins: tuple[Any, Any] | None,
    ) -> tuple[Any, Any] | None:
        """Each parent's margin on its stretch: the model's, or placed on the rows given here.

        A term built on its parents directly places its own (``margins_on_stretches``).
        """
        if margins is not None or self._stretch == (None, None):
            return margins
        parents = (
            (self.feat1_name, parent_specs[self.feat1_name], x1),
            (self.feat2_name, parent_specs[self.feat2_name], x2),
        )
        name = f"Interaction '{self.feat1_name}:{self.feat2_name}'"
        return margins_on_stretches(self, parents, weight, name=name)

    @staticmethod
    def _marginal_from_spec(
        spec,
        x: NDArray,
        n_knots_override: int | None,
        *,
        support: NDArray | None = None,
        counts: NDArray | None = None,
        geometry_weight: NDArray | None = None,
        keep_ranges: bool = True,
        root_coordinates: bool = True,
        own_basis: bool = False,
    ) -> TensorMarginalInfo:
        """Get marginal ingredients from a parent spec, optionally overriding n_knots.

        ``keep_ranges`` keeps a ranged parent's polynomial ranges in the margin and
        ``own_basis`` builds it on the parent's own basis (see
        ``interaction_spline_spec``).  The mgcv te()/ti() contract (no select, no
        multi-m) is enforced on the original spec before any cloning.
        ``root_coordinates=False`` keeps the margin's formed penalty in its centred
        basis (``tensor_marginal_info``), which the interaction screen scores.
        """
        candidate, cardinal = TensorInteraction._marginal_spec(
            spec,
            x,
            n_knots_override,
            geometry_weight=geometry_weight,
            keep_ranges=keep_ranges,
            own_basis=own_basis,
        )
        info = TensorInteraction._marginal_ingredients(
            candidate,
            x,
            support=support,
            counts=counts,
            geometry_weight=geometry_weight,
            root_coordinates=root_coordinates,
        )
        if cardinal or candidate.period is not None:
            _normalize_cardinal_margin(info)
        return info

    @staticmethod
    def _marginal_spec(
        spec,
        x: NDArray,
        n_knots_override: int | None,
        *,
        geometry_weight: NDArray | None = None,
        keep_ranges: bool = True,
        n_bins: int | None = None,
        own_basis: bool = False,
    ) -> tuple[Any, bool]:
        """The spec a margin is built from, with its knots placed, and whether it is cardinal.

        ``n_bins`` is the margin's bin count in a binned build: a clone placed
        for a knot-count override certifies its ranges on the support that
        build bins it to, on its own knots, as the parent certified its own.
        """
        from superglm.features.spline import _BUILT_IN_SPLINES

        # Reject unsupported parent configs before cloning
        reasons: list[str] = []
        if getattr(spec, "select", False):
            reasons.append("select=True")
        if hasattr(spec, "_m_orders") and len(spec._m_orders) > 1:
            reasons.append(f"m={spec._m_orders}")
        if reasons:
            detail = " and ".join(reasons)
            raise NotImplementedError(
                f"Tensor interactions require single-penalty parent smooths, but "
                f"{type(spec).__name__} was configured with {detail}. "
                "This matches the mgcv te()/ti() marginal-smooth contract."
            )

        # Route cubic regression splines through the cardinal CR implementation; a cr
        # parameterisation it cannot express comes back unchanged and takes the
        # ordinary marginal path below.
        cardinal = interaction_spline_spec(
            spec,
            x,
            n_knots_override,
            geometry_weight,
            keep_ranges=keep_ranges,
            own_basis=own_basis,
        )
        if cardinal is not spec:
            return cardinal, True

        # Explicit knots take precedence over a knot count, as on the spline itself.
        if (
            n_knots_override is not None
            and n_knots_override != spec.n_knots
            and getattr(spec, "_explicit_knots", None) is None
        ):
            kwargs: dict = dict(
                n_knots=n_knots_override,
                knot_strategy=spec.knot_strategy,
                penalty=spec.penalty,
                boundary=(spec._lo, spec._hi),
                knot_alpha=spec.knot_alpha,
                # Single-penalty by the guard above, so the parent's order
                # carries over intact; dropping it would rebuild a cr m=1 or
                # m=3 margin on the default second-derivative penalty.
                m=spec._m_orders[0],
            )
            # CubicRegressionSpline/CardinalCRSpline hardcode degree=3
            if "degree" in inspect.signature(type(spec).__init__).parameters:
                kwargs["degree"] = spec.degree
            # The ranges travel with the margin at the new knot count, or the
            # clone would bend the interaction inside them.
            if keep_ranges and getattr(spec, "polynomial_ranges", ()):
                kwargs["polynomial_ranges"] = spec.polynomial_ranges
            # A margin of superglm's own spline follows its policy (``tensor_marginal_info``);
            # a subclass's clone is built as before.
            if type(spec) in _BUILT_IN_SPLINES:
                kwargs["extrapolation"] = spec.extrapolation
            if spec.period is not None:
                kwargs["period"] = spec.period
            try:
                with quiet_warnings(SplineOptionWarning):
                    clone = type(spec)(**kwargs)
            except TypeError as exc:
                raise TypeError(
                    f"A tensor knot-count override rebuilds the {type(spec).__name__} margin "
                    f"through its constructor, which failed: {exc}. Give the main effect the "
                    "knot count itself, or drop the override."
                ) from exc
            clone._place_knots(x, geometry_weight, n_bins)
            return clone, False
        return spec, False

    @staticmethod
    def _marginal_ingredients(
        candidate,
        x: NDArray,
        *,
        support: NDArray | None,
        counts: NDArray | None,
        geometry_weight: NDArray | None,
        precision: NDArray | None = None,
        root_coordinates: bool = True,
    ) -> TensorMarginalInfo:
        """A margin's basis, penalty and projection from its resolved spec (``_marginal_spec``).

        A method taking ``support`` and ``counts`` evaluates its basis on the
        support and centres it on the counts, as the built-in one does
        (``tensor_marginal_info``). One taking ``x`` alone is handed the rows of
        positive geometry weight, so it is centred on ``counts`` when the positive
        weights are equal (0/1 indicators, equal frequencies), and refused otherwise.
        ``precision`` is the fit's weight on each row or support point, which
        decides whether a built-in margin states its null coordinates.
        """
        from superglm.features.spline import _BUILT_IN_SPLINES

        method = candidate.tensor_marginal_ingredients
        if (precision is not None or not root_coordinates) and type(candidate) in _BUILT_IN_SPLINES:
            # Only superglm's own splines, which cannot override the method, take root
            # coordinates and state null ones (``tensor_marginal_info``).
            method = partial(
                tensor_marginal_info,
                candidate,
                precision=precision,
                root_coordinates=root_coordinates,
            )
        if support is None and geometry_weight is None:
            return method(x)

        effective_support = x if support is None else support
        effective_counts = geometry_weight if counts is None else counts
        if effective_counts is None:  # pragma: no cover - guarded by the branch above
            raise RuntimeError("tensor marginal geometry mass is unavailable")

        def compact_legacy(legacy: TensorMarginalInfo) -> TensorMarginalInfo:
            support_clipped = np.clip(
                np.asarray(effective_support, dtype=np.float64), legacy.lo, legacy.hi
            )
            compact_basis = np.asarray(legacy.raw_basis_eval(support_clipped), dtype=np.float64)
            compact_basis = compact_basis @ legacy.projection
            return replace(legacy, basis=compact_basis)

        def on_support(info: TensorMarginalInfo) -> TensorMarginalInfo:
            if np.asarray(info.basis).shape[0] == len(effective_support):
                return info
            return compact_legacy(info)

        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            parameters = {}
        accepts_keywords = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
        )
        if accepts_keywords or {"support", "counts"} <= parameters.keys():
            return on_support(method(x, support=effective_support, counts=effective_counts))

        # A custom spline overriding the old one-argument method keeps its projection
        # and penalty geometry, evaluated on the support.
        rows = x
        if geometry_weight is not None:
            weight = np.asarray(geometry_weight, dtype=np.float64)
            rows = np.asarray(x, dtype=np.float64).ravel()[weight > 0.0]
            if np.unique(weight[weight > 0.0]).size > 1:
                raise _uncentred_margin(candidate)
        return compact_legacy(method(rows))

    def _centered_marginal_dense(self, x: NDArray, info: TensorMarginalInfo) -> NDArray:
        return _margin_rows(info, np.ravel(x)) @ info.projection

    def _centered_marginal_basis(self, x: NDArray, info: TensorMarginalInfo) -> sp.csr_matrix:
        return sp.csr_matrix(self._centered_marginal_dense(x, info))

    def _prepare_marginal_infos(
        self,
        x1: NDArray,
        x2: NDArray,
        parent_specs: dict,
        *,
        geometry_weight: NDArray | None = None,
        discrete_n_bins: tuple[int, int] | None = None,
        precision_weight: NDArray | None = None,
        root_coordinates: bool = True,
        margins: tuple[Any, Any] | None = None,
    ) -> tuple[TensorMarginalInfo, TensorMarginalInfo, tuple | None]:
        """Both margins' ingredients, binned on their own knots when ``discrete_n_bins`` is set.

        The third value is ``((support1, idx1), (support2, idx2))`` for a binned
        build (``discretize_column`` with each margin's knots), else None.
        ``precision_weight`` is the fit's weight on each row where it is not
        ``geometry_weight``, and ``root_coordinates=False`` keeps both margins'
        formed penalties in the data's coordinates (``_marginal_ingredients``).
        ``margins`` holds the spline of each margin on a stretch (``_stretch_margins``):
        it is not centred, its rows are binned on their own side of each stretch
        end, and the term is drawn over the parent's range.
        """
        from superglm.features.spline import _SplineBase

        spec1 = parent_specs[self.feat1_name]
        spec2 = parent_specs[self.feat2_name]
        if not isinstance(spec1, _SplineBase):
            raise TypeError(f"Expected a spline spec for {self.feat1_name}")
        if not isinstance(spec2, _SplineBase):
            raise TypeError(f"Expected a spline spec for {self.feat2_name}")

        x1 = np.asarray(x1, dtype=np.float64).ravel()
        x2 = np.asarray(x2, dtype=np.float64).ravel()

        nk1 = self._n_knots[0] if self._n_knots is not None else None
        nk2 = self._n_knots[1] if self._n_knots is not None else None

        # A parent whose rules reach the tensor puts both margins on their parents' own bases.
        own_basis = reaches_interactions(spec1) or reaches_interactions(spec2)
        self._flat_margins = tuple(
            name
            for name, spec in ((self.feat1_name, spec1), (self.feat2_name, spec2))
            if reaches_interactions(spec) and spec._flat_rows is not None and len(spec._flat_rows)
        )
        # tensor_marginal_ingredients() raises TypeError for CardinalCRSpline
        infos = []
        bins = []
        closed = []
        reached = geometry_weight
        for axis, (spec, x, nk) in enumerate(((spec1, x1, nk1), (spec2, x2, nk2))):
            n_bins = None if discrete_n_bins is None else int(discrete_n_bins[axis])
            if self._stretch[axis] is None:
                candidate, cardinal = self._marginal_spec(
                    spec, x, nk, geometry_weight=geometry_weight, n_bins=n_bins, own_basis=own_basis
                )
            else:
                candidate, cardinal = cast("tuple[Any, Any]", margins)[axis], False
                reached = weights_inside(candidate, x, reached)
            support = counts = None
            precision = precision_weight
            if n_bins is not None:
                support, idx = binned_by_side(
                    x,
                    n_bins,
                    geometry_weight,
                    bin_knots(candidate, x, geometry_weight),
                    candidate._stretch_inside,
                )
                counts = np.bincount(idx, weights=geometry_weight, minlength=len(support))
                if precision_weight is not None:
                    precision = np.bincount(idx, weights=precision_weight, minlength=len(support))
                bins.append((support, idx))
            info = self._marginal_ingredients(
                candidate,
                x,
                support=support,
                counts=counts,
                geometry_weight=geometry_weight,
                precision=precision,
                root_coordinates=root_coordinates,
            )
            if candidate.period is not None:
                closed.append(self.parent_names[axis])
            if cardinal or candidate.period is not None:
                _normalize_cardinal_margin(info)
            if info.inside is not None:
                info.drawn = (spec._lo, spec._hi)
            infos.append(info)
        self._marginal1, self._marginal2 = infos
        self._closed_margins = tuple(closed)
        self._no_row_inside = self._stretch != (None, None) and not np.any(reached)

        self._p1 = self._marginal1.K_eff
        self._p2 = self._marginal2.K_eff
        return self._marginal1, self._marginal2, (tuple(bins) if bins else None)

    def _prepare_centered_marginals(
        self,
        x1: NDArray,
        x2: NDArray,
        parent_specs: dict,
        geometry_weight: NDArray | None,
        precision_weight: NDArray | None = None,
        root_coordinates: bool = True,
        margins: tuple[Any, Any] | None = None,
    ) -> tuple[NDArray, NDArray, NDArray, NDArray, Any, Any]:
        """The centred margin bases on the rows, their penalties, and each margin's ``distinct``."""
        m1, m2, _ = self._prepare_marginal_infos(
            x1,
            x2,
            parent_specs,
            geometry_weight=geometry_weight,
            precision_weight=precision_weight,
            root_coordinates=root_coordinates,
            margins=margins,
        )

        B1 = np.asarray(m1.basis, dtype=np.float64)
        B2 = np.asarray(m2.basis, dtype=np.float64)
        # The design is built from B1 and B2.  Scoring evaluates new rows from
        # ``raw_basis_eval`` and ``projection``, so the spec keeps no (n, K) copy of its
        # own (it would dominate the pickle).
        self._marginal1 = replace(m1, basis=np.empty((0, m1.K_eff)))
        self._marginal2 = replace(m2, basis=np.empty((0, m2.K_eff)))
        S1 = _normalize_tensor_penalty(m1.penalty) if m1.normalize_penalty else m1.penalty
        S2 = _normalize_tensor_penalty(m2.penalty) if m2.normalize_penalty else m2.penalty
        return B1, B2, S1, S2, getattr(m1, "distinct", None), getattr(m2, "distinct", None)

    def _structural_tensor_penalty(self) -> NDArray | None:
        """The tensor penalty built from margins without knot-spacing spread, if any margin has one.

        ``A (x) I + I (x) B`` with ``A`` and ``B`` positive semidefinite has null
        space ``null(A) (x) null(B)``, so margins with the real penalties' null
        spaces (``TensorMarginalInfo.structural_penalty``) give the real
        tensor penalty's null space without the spread a skewed ``cr`` or
        ``bs`` margin carries. A margin without one keeps its own penalty.
        """
        m1, m2 = self._marginal1, self._marginal2
        if m1.structural_penalty is None and m2.structural_penalty is None:
            return None
        S1, S2 = (
            _normalize_tensor_penalty(
                m.penalty if m.structural_penalty is None else m.structural_penalty
            )
            for m in (m1, m2)
        )
        return np.kron(S1, np.eye(self._p2)) + np.kron(np.eye(self._p1), S2)

    def _structural_margin_ranks(self) -> dict[str, int] | None:
        """Each margin component's rank from its margin's structural penalty.

        ``rank(A (x) I_q) = rank(A) q``, and restricting it to the complement
        of the tensor null space (``decompose=True``) keeps that rank, since
        the tensor null space lies in the component's own.
        """
        ranks = {}
        for name, margin, repeat in (
            (self.feat1_name, self._marginal1, self._p2),
            (self.feat2_name, self._marginal2, self._p1),
        ):
            if margin.structural_penalty is None:
                continue
            rank = _gapped_rank(np.linalg.eigvalsh(margin.structural_penalty))
            if rank is not None:
                ranks[f"margin_{name}"] = rank * repeat
        return ranks or None

    def _split_refusal(self) -> str:
        """Why ``decompose=True`` cannot split this tensor, naming it and its spread margin."""
        spreads = {
            name: _range_spread(margin)
            for name, margin in (
                (self.feat1_name, self._marginal1),
                (self.feat2_name, self._marginal2),
            )
            if margin is not None
        }
        margin = min(spreads, key=spreads.__getitem__)
        return (
            f"TensorInteraction({self.feat1_name!r}, {self.feat2_name!r}, decompose=True) cannot "
            "split its penalty into a bilinear part and the rest. On the "
            f"{margin!r} margin the penalty on the least penalised curve shape is "
            f"{spreads[margin]:.1e} of the penalty on the most penalised one, too small for "
            "double precision to hold beside it; that comes from knot intervals that differ "
            "greatly in width, usually the tail of a heavy-tailed column under quantile knots. "
            f"Pass decompose=False, which needs no split. To keep the split, give {margin!r} "
            'kind="ps", transform it (for example, take its logarithm), or place its knots '
            "yourself."
        )

    def _spectral_split(self, omega):
        """Split a tensor containing a custom margin with no declared null coordinates."""
        values, vectors = np.linalg.eigh(omega)
        null = _null_mask(values)
        structural = self._structural_tensor_penalty()
        if structural is not None:
            values_s, vectors_s = np.linalg.eigh(structural)
            null_s = _null_mask(values_s)
            _require_one_tensor_null(int(np.sum(null_s)))
            if np.sum(null) != np.sum(null_s):
                try:
                    span, _ = _certified_range(
                        omega, vectors_s[:, ~null_s], subject="decompose=True"
                    )
                except ValueError as err:
                    raise ValueError(self._split_refusal()) from err
                return vectors_s[:, null_s], span
        _require_one_tensor_null(int(np.sum(null)))
        return vectors[:, null], vectors[:, ~null]

    def _build_group_infos(
        self,
        omega_1: NDArray,
        omega_2: NDArray,
        projection: NDArray | None = None,
        *,
        unidentified: int = 0,
    ) -> GroupInfo | list[GroupInfo]:
        """The term's group, or with ``decompose=True`` its bilinear and wiggly subgroups.

        ``unidentified`` counts the margins' null products when the rows do not identify them
        (``_rows_identify_null_products``). A split takes exactly one, so with that one
        unidentified there is no bilinear direction to split off: a decomposed tensor is one
        wiggly subgroup holding every coordinate under both margin penalties, the undecomposed
        tensor's group. A split of more than one is refused, identified or not. A margin held
        flat on a stretch (``_flat_margins``) has no line, so its tensor has no bilinear
        direction either and is that one wiggly subgroup, as are tensors with
        ``_closed_margins``.
        """
        omega = omega_1 + omega_2
        n_cols = omega.shape[0]
        m1, m2 = self._marginal1, self._marginal2
        assert m1 is not None and m2 is not None
        nullity = (
            None
            if m1.penalty_nullity is None or m2.penalty_nullity is None
            else m1.penalty_nullity * m2.penalty_nullity
        )
        if self._decompose and unidentified:
            _require_one_tensor_null(unidentified)
        elif self._decompose and not self._flat_margins and not self._closed_margins:
            if nullity is not None:
                # The joint null space is the product of the marginal null
                # spaces. A bilinear split removes the first coordinate.
                _require_one_tensor_null(nullity)
                axes = np.eye(n_cols)
                U_null, U_range = axes[:, :1], axes[:, 1:]
                omega_1_range, omega_2_range = omega_1[1:, 1:], omega_2[1:, 1:]
            else:
                U_null, U_range = self._spectral_split(omega)
                omega_1_range = U_range.T @ omega_1 @ U_range
                omega_2_range = U_range.T @ omega_2 @ U_range
                omega_1_range = 0.5 * (omega_1_range + omega_1_range.T)
                omega_2_range = 0.5 * (omega_2_range + omega_2_range.T)
            omega_range = omega_1_range + omega_2_range
            return [
                GroupInfo(
                    columns=None,
                    n_cols=1,
                    penalty_matrix=None,
                    reparametrize=False,
                    penalized=False,
                    subgroup_name="bilinear",
                    projection=U_null,
                ),
                GroupInfo(
                    columns=None,
                    n_cols=n_cols - 1,
                    penalty_matrix=omega_range,
                    reparametrize=False,
                    subgroup_name="wiggly",
                    projection=U_range if projection is None else projection @ U_range,
                    penalty_components=[
                        (f"margin_{self.feat1_name}", omega_1_range),
                        (f"margin_{self.feat2_name}", omega_2_range),
                    ],
                    structural_ranks=self._structural_margin_ranks(),
                    penalty_in_term_coordinates=nullity is not None,
                ),
            ]

        # Non-decompose: emit one penalty component per marginal,
        # matching mgcv te()/ti() single-penalty marginal contract.
        whole = GroupInfo(
            columns=None,
            n_cols=n_cols,
            penalty_matrix=omega,
            reparametrize=False,
            subgroup_name="wiggly" if self._decompose else None,
            projection=projection,
            penalty_in_term_coordinates=nullity is not None,
            penalty_components=[
                (f"margin_{self.feat1_name}", omega_1),
                (f"margin_{self.feat2_name}", omega_2),
            ],
            structural_ranks=self._structural_margin_ranks(),
        )
        return [whole] if self._decompose else whole

    def build(
        self,
        x1: NDArray,
        x2: NDArray,
        parent_specs: dict,
        sample_weight: NDArray | None = None,
    ) -> GroupInfo | list[GroupInfo]:
        return self._build_exact(x1, x2, parent_specs, sample_weight, on_cells=False)

    def _build_exact(
        self,
        x1: NDArray,
        x2: NDArray,
        parent_specs: dict,
        sample_weight: NDArray | None = None,
        *,
        on_cells: bool,
        precision_weight: NDArray | None = None,
        intercept: bool = True,
        margins: tuple[Any, Any] | None = None,
    ) -> GroupInfo | list[GroupInfo]:
        """``build``; ``on_cells`` also finds the row support on the occupied cells.

        That is the design builder's build (``GroupInfo.row_support``): with a
        support found, ``columns`` stays ``None`` and the product over every
        row is never formed. It passes the fit's ``precision_weight`` where
        that is not ``sample_weight``, the weight the margins' knots and
        centring follow, and whether the predictor has an ``intercept``.
        Margins whose null coordinates' products those rows do not identify
        (``_rows_identify_null_products``) keep the data's coordinates and
        their formed penalties. ``margins`` is the model's spline for each
        margin on a stretch (``_stretch_margins``).
        """
        margins = self._stretch_margins(x1, x2, parent_specs, sample_weight, margins)

        def centred_margins(root_coordinates: bool):
            return self._prepare_centered_marginals(
                x1, x2, parent_specs, sample_weight, precision_weight, root_coordinates, margins
            )

        B1, B2, S1, S2, distinct1, distinct2 = centred_margins(True)
        m1, m2 = self._marginal1, self._marginal2
        assert m1 is not None and m2 is not None
        n1, n2 = m1.penalty_nullity, m2.penalty_nullity
        weights = sample_weight if precision_weight is None else precision_weight
        unidentified = 0
        if (
            n1
            and n2
            and not _rows_identify_null_products(B1, B2, (n1, n2), weights, intercept=intercept)
        ):
            unidentified = n1 * n2
            B1, B2, S1, S2, distinct1, distinct2 = centred_margins(False)
        support = _tensor_cell_support(B1, distinct1, B2, distinct2) if on_cells else None
        # The row-wise Kronecker product, unless the support stands in for it.
        T = None if isinstance(support, tuple) else _row_kron(sp.csr_matrix(B1), sp.csr_matrix(B2))

        # Tensor product penalty on the centered marginal spaces.
        omega_1 = np.kron(S1, np.eye(self._p2))
        omega_2 = np.kron(np.eye(self._p1), S2)
        infos = self._build_group_infos(omega_1, omega_2, unidentified=unidentified)
        for info in infos if isinstance(infos, list) else [infos]:
            info.columns = T
            info.row_support = support
        return infos

    def build_discrete(
        self,
        x1: NDArray,
        x2: NDArray,
        parent_specs: dict,
        n_bins: tuple[int, int],
        sample_weight: NDArray | None = None,
        *,
        precision_weight: NDArray | None = None,
        intercept: bool = True,
        margins: tuple[Any, Any] | None = None,
    ) -> DiscreteTensorBuildResult:
        """Build a discretized tensor basis on observed joint support pairs.

        Margins whose null coordinates' products the occupied cells do not
        identify beside any ``intercept`` (``_rows_identify_null_products``)
        keep the data's coordinates and their formed penalties. ``margins`` is
        the model's spline for each margin on a stretch (``_stretch_margins``).
        """
        margins = self._stretch_margins(x1, x2, parent_specs, sample_weight, margins)

        def binned_margins(root_coordinates: bool):
            return self._prepare_marginal_infos(
                x1,
                x2,
                parent_specs,
                geometry_weight=sample_weight,
                discrete_n_bins=(int(n_bins[0]), int(n_bins[1])),
                precision_weight=precision_weight,
                root_coordinates=root_coordinates,
                margins=margins,
            )

        m1, m2, bins = binned_margins(True)
        if bins is None:  # pragma: no cover - set by discrete_n_bins
            raise RuntimeError("tensor margins were not binned")
        (support1, idx1), (support2, idx2) = bins

        # Encode joint support pairs into one integer to avoid the much slower
        # np.unique(..., axis=0) path on large observation arrays.
        n_support2 = len(support2)
        pair_codes = idx1.astype(np.int64) * n_support2 + idx2.astype(np.int64)
        observed_codes, pair_idx = np.unique(pair_codes, return_inverse=True)
        observed_i1 = (observed_codes // n_support2).astype(np.intp)
        observed_i2 = (observed_codes % n_support2).astype(np.intp)
        n1, n2 = m1.penalty_nullity, m2.penalty_nullity
        unidentified = 0
        if n1 and n2:
            weights = sample_weight if precision_weight is None else precision_weight
            cells = np.bincount(pair_idx, weights=weights, minlength=observed_codes.size)
            rows = m1.basis[observed_i1], m2.basis[observed_i2]
            if not _rows_identify_null_products(*rows, (n1, n2), cells, intercept=intercept):
                unidentified = n1 * n2
                m1, m2, _ = binned_margins(False)
        S1 = _normalize_tensor_penalty(m1.penalty) if m1.normalize_penalty else m1.penalty
        S2 = _normalize_tensor_penalty(m2.penalty) if m2.normalize_penalty else m2.penalty
        B1_unique = np.asarray(m1.basis, dtype=np.float64)
        B2_unique = np.asarray(m2.basis, dtype=np.float64)
        B_joint = _row_kron_dense(
            B1_unique[observed_i1],
            B2_unique[observed_i2],
        )
        omega_1 = np.kron(S1, np.eye(self._p2))
        omega_2 = np.kron(np.eye(self._p1), S2)
        infos = self._build_group_infos(omega_1, omega_2, unidentified=unidentified)
        return DiscreteTensorBuildResult(
            infos=infos,
            B_joint=B_joint,
            pair_idx=pair_idx.astype(np.intp),
            B1_unique=B1_unique,
            B2_unique=B2_unique,
            idx1=idx1.astype(np.intp),
            idx2=idx2.astype(np.intp),
            raw_channels=_tensor_raw_channels(m1, support1, m2, support2),
        )

    def _reach_corners(self, parent: str, spec: Any, partner: Any, intervals: int) -> Any:
        """This tensor's corners for a rule on ``parent`` that reaches it (``_reach.Corners``).

        With ``C`` the tensor's coefficient matrix on its centred margins and
        ``P`` their projections, a slice along ``parent`` at a partner value
        ``z`` is ``parent``'s raw basis on ``sum_j B_j(z) Gamma(j)``, where
        ``B_j`` is the partner margin's basis and ``Gamma(j) = P_own C
        P_other[j]``: one corner per partner coefficient (``spline_partner``).
        That needs ``parent``'s margin on the term's own knots (``spec``) and the
        ``partner``'s basis non-negative and summing to one; anything else is
        refused (``_reach.UnreachableError``).
        """
        from superglm.features._reach import (
            Corners,
            Hold,
            UnreachableError,
            ordered_partner,
            partner_refusal,
            spline_partner,
        )

        first = parent == self.feat1_name
        m1, m2 = self._rule_margins()
        own, other = (m1, m2) if first else (m2, m1)
        other_name = self.feat2_name if first else self.feat1_name
        own_knots = own.degree != spec.degree or not np.array_equal(own.knots, spec._knots)
        if own_knots and own.inside is None:
            raise UnreachableError(
                f"the interaction gives {parent!r} its own knots, and the rule needs the "
                f"interaction on the term's knots; drop n_knots for {parent!r} in the "
                "interaction, or give the term that knot count"
            )
        if partner._term_kind == "ordered":
            spline = cast(Any, other.raw_basis_eval).__self__
            reads = level_rows(partner, spline, partial(_margin_rows, other, kernels=False))
            fields = ordered_partner(other_name, len(reads))
        else:
            refusal = partner_refusal(other_name, partner)
            if refusal is not None:
                raise UnreachableError(refusal)
            reads, fields = spline_partner(
                other_name,
                other.knots,
                other.degree,
                (other.lo, other.hi),
                other.inside,
                intervals=intervals,
            )
        # Coefficient (a, b) of C enters Gamma(j)[i] with weight P_own[i, .] P_other[j, .].
        pair = (own.projection, reads @ other.projection)
        weights = np.einsum("ia,jb->jiab" if first else "ib,ja->jiab", *pair)
        to_gamma = weights.reshape(len(reads), own.projection.shape[0], -1)
        held = {}
        if own.inside is not None:
            # Outside the stretch of ``parent`` it is left out, whatever the partner's value.
            first, spans = not fields["absent"], fields.get("spans")
            if spans is not None:
                at = np.append(spans.corner + first, 0)
                start, stop = np.append(spans.start, -np.inf), np.append(spans.stop, np.inf)
                fields["spans"] = spans._replace(corner=at, start=start, stop=stop)
            fields["count"] += first
            fields.update(partner=(fields["partner"], parent), absent=True)
            margin = cast(Any, own.raw_basis_eval).__self__
            hold = Hold(-np.inf, np.inf, margin._training_basis_mean, margin)
            held = dict.fromkeys(range(1, 1 + len(reads)), hold)
        corners = fields["absent"] + np.arange(len(reads))
        return Corners(maps=lambda group: (corners, to_gamma), held=held, **fields)

    def _rule_sides(self, level: None, specs: Mapping) -> tuple[Side, Side]:
        """This tensor's table, for its own rules."""
        del level

        def side(axis: int, name: str, margin: TensorMarginalInfo) -> Side:
            spline = cast(Any, margin.raw_basis_eval).__self__
            return spline_side(
                specs[name],
                spline,
                margin.projection,
                partial(spline_coefficients, spline, margin.lo, margin.hi),
                partial(_margin_rows, margin, kernels=False),
                self._given[axis],
            )

        m1, m2 = self._rule_margins()
        return side(0, self.feat1_name, m1), side(1, self.feat2_name, m2)

    def _rule_margins(self) -> tuple[TensorMarginalInfo, TensorMarginalInfo]:
        """Return the two margin descriptions read when assembling fit-time constraint rows."""
        assert self._marginal1 is not None and self._marginal2 is not None
        return self._marginal1, self._marginal2

    def set_reparametrisation(self, R_inv: NDArray) -> None:
        self._R_inv = R_inv

    @_zero_where_unpaired
    def transform(self, x1: NDArray, x2: NDArray) -> NDArray:
        """Design rows: the row-wise Kronecker product of the margins, times ``R_inv``.

        A margin has at most ``degree + 1`` entries per row, but the product with ``R_inv`` is a
        dense matrix product anyway, so each chunk of rows forms the dense Kronecker rows and
        multiplies them with one BLAS call, in the memory of one chunk.
        """
        x1 = np.asarray(x1, dtype=np.float64).ravel()
        x2 = np.asarray(x2, dtype=np.float64).ravel()
        if x1.shape != x2.shape:
            raise ValueError("tensor interaction margins must have the same number of rows")
        width = self._p1 * self._p2 if self._R_inv is None else self._R_inv.shape[1]
        design = np.empty((len(x1), width), dtype=np.float64)
        for start in range(0, len(x1), _TENSOR_SCORE_CHUNK_SIZE):
            stop = min(start + _TENSOR_SCORE_CHUNK_SIZE, len(x1))
            B1 = self._centered_marginal_dense(x1[start:stop], self._marginal1)
            B2 = self._centered_marginal_dense(x2[start:stop], self._marginal2)
            rows = (B1[:, :, None] * B2[:, None, :]).reshape(stop - start, -1)
            design[start:stop] = rows if self._R_inv is None else rows @ self._R_inv
        return design

    @_zero_where_unpaired
    def score(self, x1: NDArray, x2: NDArray, beta: NDArray) -> NDArray:
        """Score the tensor interaction without materialising the row-Kronecker block."""
        x1 = np.asarray(x1, dtype=np.float64).ravel()
        x2 = np.asarray(x2, dtype=np.float64).ravel()
        if x1.shape != x2.shape:
            raise ValueError("tensor interaction margins must have the same number of rows")

        beta_eff = np.asarray(beta, dtype=np.float64).ravel()
        if self._R_inv is not None:
            beta_eff = self._R_inv @ beta_eff
        C = beta_eff.reshape(self._p1, self._p2)

        if x1.size == 0:
            return np.empty(0, dtype=np.float64)

        sample_step = max(1, len(x1) // _TENSOR_SCORE_SAMPLE_SIZE)
        sample1 = x1[::sample_step][:_TENSOR_SCORE_SAMPLE_SIZE]
        sample2 = x2[::sample_step][:_TENSOR_SCORE_SAMPLE_SIZE]
        # A quote of a few rows has nothing to share: the chunk path below scores it directly.
        repeated_support = (
            len(x1) > _SMALL_FRAME_ROWS
            and np.unique(sample1).size <= max(1, sample1.size // 2)
            and np.unique(sample2).size <= max(1, sample2.size // 2)
        )
        if repeated_support:
            support1, inverse1 = np.unique(x1, return_inverse=True)
            support2, inverse2 = np.unique(x2, return_inverse=True)
            support_cells = support1.size * self._p1 + support2.size * self._p2
            if support_cells <= _MAX_TENSOR_SCORE_SUPPORT_CELLS:
                B1_support = self._centered_marginal_basis(support1, self._marginal1).toarray()
                B2_support = self._centered_marginal_basis(support2, self._marginal2).toarray()
                pair_codes = inverse1.astype(np.int64) * len(support2) + inverse2
                observed_codes, pair_idx = np.unique(pair_codes, return_inverse=True)
                cells_per_pair = self._p1 + self._p2 + min(self._p1, self._p2)
                batch_size = max(1, _MAX_TENSOR_SCORE_SUPPORT_CELLS // cells_per_pair)
                support_values = np.empty(len(observed_codes), dtype=np.float64)
                for start in range(0, len(observed_codes), batch_size):
                    stop = min(start + batch_size, len(observed_codes))
                    batch_codes = observed_codes[start:stop]
                    left = B1_support[batch_codes // len(support2)]
                    right = B2_support[batch_codes % len(support2)]
                    support_values[start:stop] = np.einsum(
                        "ij,jk,ik->i",
                        left,
                        C,
                        right,
                        optimize=True,
                    )
                return np.asarray(support_values[pair_idx], dtype=np.float64)

        result = np.empty(len(x1), dtype=np.float64)
        for start in range(0, len(x1), _TENSOR_SCORE_CHUNK_SIZE):
            stop = min(start + _TENSOR_SCORE_CHUNK_SIZE, len(x1))
            B1 = self._centered_marginal_dense(x1[start:stop], self._marginal1)
            B2 = self._centered_marginal_dense(x2[start:stop], self._marginal2)

            if self._p1 <= self._p2:
                result[start:stop] = np.einsum("ij,ij->i", B1 @ C, B2)
            else:
                result[start:stop] = np.einsum("ij,ij->i", B2 @ C.T, B1)

        return result

    def reconstruct(
        self,
        beta: NDArray,
        n_points: int | tuple[int, int] = 50,
        *,
        also_at: tuple[NDArray, NDArray] | None = None,
    ) -> dict[str, Any]:
        """Evaluate the interaction surface on an axis grid, returning coordinates and relativities.

        Samples ``n_points`` evenly spaced values per axis and merges any extra
        coordinates from ``also_at``. Passing a pair ``(n1, n2)`` sets each axis's
        count separately; ``0`` uses only that axis's ``also_at`` values.
        """
        # Map from SSP space to original space
        if self._R_inv is not None:
            beta_orig = self._R_inv @ beta
        else:
            beta_orig = beta

        m1, m2 = self._marginal1, self._marginal2
        assert m1 is not None and m2 is not None

        # Reshape to the centered marginal coefficient layout.
        C = beta_orig.reshape(self._p1, self._p2)

        # Evaluate on grid
        # A margin on a stretch is drawn over its parent's range, where it leaves the term at 1.0.
        n1, n2 = np.broadcast_to(n_points, 2)
        x1_grid = np.linspace(*(m1.drawn or (m1.lo, m1.hi)), n1)
        x2_grid = np.linspace(*(m2.drawn or (m2.lo, m2.hi)), n2)
        if also_at is not None:
            x1_grid, x2_grid = np.union1d(x1_grid, also_at[0]), np.union1d(x2_grid, also_at[1])

        B1_grid = self._centered_marginal_basis(x1_grid, m1).toarray()
        B2_grid = self._centered_marginal_basis(x2_grid, m2).toarray()

        # surface[j, i] = f(x1_grid[i], x2_grid[j]) — matches meshgrid convention
        surface = B2_grid @ C.T @ B1_grid.T

        return {
            "x1": x1_grid,
            "x2": x2_grid,
            "log_relativity": surface,
            "relativity": np.exp(surface),
            "interaction": True,
        }


# ── SplineNumeric ─────────────────────────────────────────────


def _straight_line(lo: float, hi: float) -> Any:
    """Build a linear B-spline margin on ``[lo, hi]`` that continues linearly past both ends."""
    from superglm.features.spline import BSplineSmooth

    # A single distinct value needs a non-degenerate span so the margin keeps one column.
    hi = hi if hi > lo else lo + max(1.0, abs(lo))
    line = BSplineSmooth(n_knots=0, degree=1, m=1, extrapolation="extend", boundary=(lo, hi))
    line._straight_margin = True  # Unpenalised straight-line margin.
    line._place_knots(np.array([lo, hi]))
    return line


class SplineNumeric(TensorInteraction):
    """Varying-slope interaction ``g(x) * z`` whose linear slope in a number varies along a curve.

    Built by ``interaction(value, year)``, this implements a varying-coefficient
    model (Hastie & Tibshirani, *JRSS B* 55(4), 1993) as a tensor product whose
    second margin is a straight line in spreads from the number's training
    average over rows that hold both values (the plain average over positive-weight
    rows, weighted only under ``weight_semantics="frequency"``; where off-boundary
    responses all sit at one value of the number, that value replaces the average). The curve ``g`` takes the basis, ``k``,
    single smoothing penalty order and optional stretch of its parent spline or
    ordered term, places its own knots (see ``knot_strategy`` in :func:`~superglm.s`),
    and carries one smoothing parameter of
    its own. Centring ``g`` on the fitting weights keeps the number's own row as
    the fitting-weight average slope (for example, weighted by exposure) unless
    the number also enters a factor or numeric pair or the curve is on a
    stretch, and keeps the curve's own row at that training average of the
    number. Setting ``select=True`` on the parent spline adds a selection
    penalty on the curve's null space so the extra slope can shrink to zero.
    Outside the training range of the number, the term continues as a straight
    line.

    Parameters
    ----------
    spline_name, num_name : str
        Names of the parent spline (or ordered term) and parent ``Numeric``
        term.
    stretch : tuple or None, optional
        Sub-range specification as on ``TensorInteraction``; the numeric entry
        is always ``None``.
    constraint : ConstraintSpec, ConstraintRules or None, optional
        Fit-time rules on the pair: ``cap``, ``max_step``,
        ``increasing_differences`` or ``decreasing_differences``.
    """

    # Set at build time from the parent spline's ``select`` flag.
    _select: bool = False
    # Single off-boundary value of the numeric partner (set before build), or ``None``.
    # Measuring from it makes the interaction 0 on all off-boundary rows so the main curve stays theirs.
    _claims_at: float | None = None

    def __init__(
        self,
        spline_name: str,
        num_name: str,
        *,
        stretch: Any = None,
        constraint: ConstraintSpec | ConstraintRules | None = None,
    ):
        super().__init__(spline_name, num_name, stretch=stretch)
        if constraint is not None:
            self.constraint_rules = interaction_rules(constraint, self.parent_names, self._stretch)
        # Set at build time: numeric summary, rule enforcement range, and endpoints
        # checked when constructing exact rating bands.
        self._number: NumberScale | None = None
        self._held: tuple[float, float] | None = None
        self._ends: list[float] = []
        # Set after build by ``keep_averages``: training-row average slope contribution
        # of each linear partner of the number, and factor levels excluded from those averages.
        self._beside: dict[str, NDArray] = {}
        self._levels_out: dict[Hashable, list] = {}

    def _per_spread(self, values: NDArray) -> NDArray:
        """Divide ``values`` by the number's spread, returning zeros when spread is zero."""
        assert self._number is not None
        spread = self._number.spread
        return values / spread if spread > 0.0 else np.zeros_like(values)

    def _in_spreads(self, z: NDArray) -> NDArray:
        """Evaluate the numeric margin at ``z`` in spreads from its paired training average."""
        assert self._number is not None
        return self._per_spread(np.asarray(z, dtype=np.float64)[:, None] - self._number.centre)

    @staticmethod
    def _marginal_ingredients(
        candidate,
        x: NDArray,
        *,
        support: NDArray | None,
        counts: NDArray | None,
        geometry_weight: NDArray | None,
        precision: NDArray | None = None,
        root_coordinates: bool = True,
    ) -> TensorMarginalInfo:
        """Build the curve margin centred on the fitting weights so the numeric main effect averages over them."""
        if precision is not None:
            if support is None:
                geometry_weight = precision
            else:
                counts = precision
        return TensorInteraction._marginal_ingredients(
            candidate,
            x,
            support=support,
            counts=counts,
            geometry_weight=geometry_weight,
            precision=precision,
            root_coordinates=root_coordinates,
        )

    def _prepare_marginal_infos(
        self,
        x1: NDArray,
        x2: NDArray,
        parent_specs: dict,
        *,
        geometry_weight: NDArray | None = None,
        **options: Any,
    ) -> tuple[TensorMarginalInfo, TensorMarginalInfo, tuple | None]:
        """Prepare both margins, replacing the numeric parent with a centred straight-line margin."""
        curve, number = (parent_specs[name] for name in self.parent_names)
        if not isinstance(number, Numeric):
            raise TypeError(f"Expected Numeric spec for {self.feat2_name}")
        if len(getattr(curve, "_m_orders", ())) > 1:
            raise NotImplementedError(
                f"Interaction '{self.feat1_name}:{self.feat2_name}' supports only one penalty "
                f"order, but {self.feat1_name!r} has m={curve._m_orders}. Pass a single integer "
                "m to the spline."
            )
        self._select = bool(getattr(curve, "select", False))
        if self._select:
            curve = copy.copy(curve)
            curve.select = False
        z = np.asarray(x2, dtype=np.float64).ravel()
        self._number = scale = number_scale(z, geometry_weight, self._claims_at)
        self._held = number.held_range(scale.lo, scale.hi)
        # Ensure a non-degenerate upper end when the number takes one distinct value.
        far = _straight_line(*self._held)._hi
        self._ends = sorted({scale.lo, scale.hi, *(number.boundary or ()), far})
        line = _straight_line(scale.lo, scale.hi)
        m1, m2, bins = super()._prepare_marginal_infos(
            x1,
            z,
            {self.feat1_name: curve, self.feat2_name: line},
            geometry_weight=geometry_weight,
            **options,
        )
        m2.projection = self._in_spreads(m2.knots[1:-1])  # Linear basis functions peak at knots.
        m2.basis = self._in_spreads(z if bins is None else bins[1][0])
        return m1, m2, bins

    def _build_group_infos(
        self,
        omega_1: NDArray,
        omega_2: NDArray,
        projection: NDArray | None = None,
        *,
        unidentified: int = 0,
    ) -> GroupInfo:
        """Build one group under the curve's smoothing penalty, adding a null-space penalty when ``select=True``."""
        del omega_2, unidentified
        m1 = self._marginal1
        assert m1 is not None
        structural = m1.penalty if m1.structural_penalty is None else m1.structural_penalty
        rank = _gapped_rank(np.linalg.eigvalsh(structural))
        info = GroupInfo(
            columns=None,
            n_cols=omega_1.shape[0],
            penalty_matrix=omega_1,
            projection=projection,
            penalty_in_term_coordinates=m1.penalty_nullity is not None,
            structural_ranks=None if rank is None else {"": rank},
        )
        free = _penalty_null_space(omega_1, info) if self._select else np.empty((0, 0))
        if free.size:  # A curve on a stretch has no unpenalised null space.
            line = free @ free.T
            info.penalty_matrix = omega_1 + line
            info.penalty_components = [("null", line), ("wiggle", omega_1)]
            info.component_types = {"null": "selection"}
            info.structural_ranks = None if rank is None else {"wiggle": rank}
        return info

    def _rule_margins(self) -> tuple[TensorMarginalInfo, TensorMarginalInfo]:
        """Return margins for constraint assembly, spanning ``Numeric.boundary`` on the numeric axis."""
        m1, m2 = super()._rule_margins()
        assert self._held is not None
        line = _straight_line(*self._held)
        return m1, replace(
            m2,
            knots=line._knots,
            lo=line._lo,
            hi=line._hi,
            projection=self._in_spreads(line._knots[1:-1]),
            raw_basis_eval=line._raw_basis_matrix,
        )

    def _held_text(self) -> str:
        """Format the warning suffix naming the training range and the ``Numeric(boundary=...)`` remedy."""
        assert self._number is not None
        lo, hi, _, _, step = self._number
        return (
            f"{self.feat2_name!r} from {_fmt(lo)} to {_fmt(hi)} (its training range). Outside "
            "that range the interaction continues as a straight line and the rule is not enforced. "
            "To enforce it over values you will predict, pass "
            f"sg.Numeric(boundary=({_fmt(lo)}, {_fmt(hi + step)}))."
        )

    def _reach_corners(self, parent: str, spec: Any, partner: Any, intervals: int) -> Any:
        """Return constraint-reach corners using the two endpoints of the enforced numeric range."""
        del partner, intervals
        line = cast(Any, self._rule_margins()[1].raw_basis_eval).__self__
        return replace(super()._reach_corners(parent, spec, line, 1), within=self._held)

    @property
    def drawn(self) -> tuple[float, float]:
        """Return the plotting range along the curve (the parent's full range on a stretch)."""
        assert self._marginal1 is not None
        return self._marginal1.drawn or (self._marginal1.lo, self._marginal1.hi)

    def _margin_slope_rows(self, x: NDArray) -> NDArray:
        """Return the per-unit numeric slope design rows at ``x`` in un-reparametrised coordinates."""
        assert self._marginal1 is not None
        x = np.asarray(x, dtype=np.float64)
        return self._per_spread(self._centered_marginal_dense(x, self._marginal1))

    def average_slope_row(self, x: NDArray, weight: NDArray) -> NDArray:
        """Return the weighted mean of ``_margin_slope_rows`` over ``x`` in chunks, 0 at blanks."""
        total, there = np.zeros(self._p1), paired(self, x)
        x, own = x[there], weight[there]
        for start in range(0, len(x), _TENSOR_SCORE_CHUNK_SIZE):
            rows = slice(start, start + _TENSOR_SCORE_CHUNK_SIZE)
            total += own[rows] @ self._margin_slope_rows(x[rows])
        return total / weight.sum()

    def slope_rows(self, x: NDArray) -> NDArray:
        """Return per-unit slope design rows in fitted coefficient coordinates (``rows @ beta``)."""
        rows = self._margin_slope_rows(x)
        return rows if self._R_inv is None else rows @ self._R_inv

    def reconstruct(self, beta: NDArray, n_points: int = 50, **options: Any) -> dict[str, Any]:
        """Reconstruct the interaction's own per-unit numeric factor on an even grid along the curve.

        For one step of the number, the returned factor multiplies the numeric
        main effect to give the total change (a prediction raises it to
        ``number - centre``); at ``centre`` the interaction contributes 1.0 at
        every value of ``x``.
        """
        del options
        assert self._number is not None
        x = np.linspace(*self.drawn, n_points)
        log_relativity = self.slope_rows(x) @ beta
        return {
            "x": x,
            "centre": self._number.centre,
            "log_relativity_per_unit": log_relativity,
            "relativity_per_unit": np.exp(log_relativity),
            "interaction": True,
        }

    # Methods matching ``SplineCategorical``'s banding contract in ``diagnostics.discretize``,
    # evaluated at ``_ends`` (plus the average via the main curve): the log effect is linear in
    # the number, though the SE-based error limit varies along it so intermediate values can sit
    # slightly past the limit.

    @property
    def banded_levels(self) -> list[str]:
        """Return formatted numeric endpoints as level keys for ``diagnostics.discretize``."""
        return [_fmt(end) for end in self._ends]

    def level_design_rows(self, x: NDArray) -> Iterator[tuple[str, NDArray]]:
        """Yield each numeric endpoint with the design matrix mapping coefficients to its log effect at ``x``."""
        assert self._number is not None
        rows = self.slope_rows(x)
        for end in self._ends:
            yield _fmt(end), (end - self._number.centre) * rows

    def level_log_deviations(self, x: NDArray, beta: NDArray) -> NDArray:
        """Evaluate the interaction's log effect at ``x`` (rows) for each endpoint in ``_ends`` (columns)."""
        return np.column_stack([rows @ beta for _, rows in self.level_design_rows(x)])

    def per_step(self, cells: NDArray) -> NDArray:
        """Convert endpoint log effects in ``cells`` into the log factor for one display step."""
        assert self._number is not None
        spanned = self._ends[-1] - self._ends[0]
        return self._number.step / spanned * (cells[:, -1] - cells[:, 0])

    @_zero_where_unpaired
    def banded_deviation(self, band: NDArray, z: NDArray, cells: NDArray) -> NDArray:
        """Evaluate each row's banded log effect from its band's per-step factor and numeric value ``z``."""
        assert self._number is not None
        steps = (np.asarray(z, dtype=np.float64) - self._number.centre) / self._number.step
        return steps * self.per_step(cells)[band]


# How each term kind pairs in an interaction. A smoothed ordinal pairs as its
# spline: ``refuse_unsupported_interaction_parents`` refuses an OrderedCategorical
# without one.
_INTERACTION_KINDS = {
    "spline": "spline",
    "ordered": "spline",
    "polynomial": "polynomial",
    "numeric": "numeric",
    "categorical": "categorical",
}

# The interaction class each pair of parent kinds builds. An asymmetric pair is
# listed in one orientation (spline first, categorical second) and matched
# either way round.
_INTERACTION_CLASSES: dict[tuple[str, str], type] = {
    ("spline", "categorical"): SplineCategorical,
    ("polynomial", "categorical"): PolynomialCategorical,
    ("numeric", "categorical"): NumericCategorical,
    ("categorical", "categorical"): CategoricalInteraction,
    ("numeric", "numeric"): NumericInteraction,
    ("polynomial", "polynomial"): PolynomialInteraction,
    ("spline", "spline"): TensorInteraction,
    ("spline", "numeric"): SplineNumeric,
}


def _spec_kind(spec: FeatureSpec) -> str:
    """Classify a feature spec into one of the four canonical kinds, else its class name."""
    kind = _INTERACTION_KINDS.get(getattr(spec, "_term_kind", None))
    return type(spec).__name__ if kind is None else kind


def interaction_class(spec1: FeatureSpec, spec2: FeatureSpec) -> tuple[type, bool]:
    """The interaction class two parent specs build, and whether the class takes them swapped.

    The ``(left, right)`` tuple of ``interactions=`` and ``interaction(a, b)`` both
    read this, so a pair of kinds builds one class however it is declared.
    """
    kinds = _spec_kind(spec1), _spec_kind(spec2)
    if kinds in _INTERACTION_CLASSES:
        return _INTERACTION_CLASSES[kinds], False
    if kinds[::-1] in _INTERACTION_CLASSES:
        return _INTERACTION_CLASSES[kinds[::-1]], True
    raise TypeError(
        f"Cannot create interaction between {kinds[0]} "
        f"and {kinds[1]}. Supported: {', '.join('+'.join(k) for k in _INTERACTION_CLASSES)}."
    )
