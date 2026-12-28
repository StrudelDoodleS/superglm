"""Runtime evaluation helpers for spline feature specs."""

from __future__ import annotations

import datetime
from typing import Any, cast

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.interpolate import BSpline as BSpl

from superglm._group_matrix._group_matrix_bins import discretize_column
from superglm._row_arrays import as_numbers, holds_dates
from superglm.features import _basis_kernels, _spline_knots
from superglm.features._spline_ranges import (
    NARROWEST_GAP,
    RangeError,
    certify_determined,
    determining_cuts,
    merged_interior_knots,
    validate_ranges,
)
from superglm.features.hand_drawn import with_drawn
from superglm.features.missing import numbers_of, own_columns, rows_at, with_level
from superglm.features.points import columns, curve_grid, points_of

_SPLINE_SCORE_CHUNK_SIZE = 8192
_SPLINE_SCORE_SAMPLE_SIZE = 4096
_MAX_SPLINE_SCORE_SUPPORT_CELLS = 2_000_000


def period_of(spec: Any) -> float | None:
    """Return the period of a term's spline (or an ordered term's inner spline), or None if open."""
    return getattr(getattr(spec, "_spline", None) or spec, "period", None)


def closes(specs: Any, interaction_specs: Any, name: Any) -> bool:
    """Return whether ``name`` is a closed curve or an interaction built on a whole closed curve.

    Such terms have no unpenalised directions and use the shrunk-curve Wald test. Interactions on
    a stretch of a circle and ``FactorSmooth`` terms are open and return False.
    """
    crossed = interaction_specs.get(name)
    if crossed is None:
        return period_of(specs.get(name)) is not None
    curve = getattr(crossed, "_spline_spec", None)
    return period_of(curve) is not None or bool(getattr(crossed, "_closed_margins", ()))


def circle(spec: Any) -> tuple[float, float]:
    """Return the cut ``(lo, hi)`` of a closed spline or its ``SplineMetadata``."""
    return getattr(spec, "boundary", None) or spec._explicit_boundary


def turned(x: NDArray, lo: float, hi: float) -> NDArray:
    """Read ``x`` round the circle into ``(lo, hi]``, leaving values already inside unchanged.

    Maps ``lo`` and out-of-range values via ``hi - ((hi - x) mod (hi - lo))`` so every whole turn
    from the join lands on ``hi``. Non-finite values become NaN so downstream finite checks refuse
    them.
    """
    beyond = ~((x > lo) & (x <= hi))
    if not beyond.any():
        return x
    x = x.copy()
    with np.errstate(invalid="ignore"):
        read = hi - np.mod(hi - x[beyond], hi - lo)
    x[beyond] = np.where(read <= lo, hi, read)
    return x


def on_axis(spec: Any, x: NDArray) -> NDArray:
    """Map a raw column onto the curve's axis, reading closed terms round the circle.

    Accepts a spline spec or ``SplineMetadata`` and returns open terms unchanged. Under
    ``extrapolation="error"``, only ``lo`` moves to ``hi`` so values outside the turn reach the
    range check. Refuses dates, times, durations, and text.
    """
    if getattr(spec, "period", None) is None:
        return x
    lo, hi = circle(spec)
    x = numbers_of(spec, x)
    return np.where(x == lo, hi, x) if spec.extrapolation == "error" else turned(x, lo, hi)


def on_table(spec: Any, x: NDArray) -> NDArray:
    """Map a column onto a closed term's table axis, placing the join where the data hold it.

    Places the join at ``lo`` when the column contains ``lo`` and never ``hi`` (such as hours 0 to
    23), and at ``hi`` otherwise; both represent the same point on the curve.
    """
    read = on_axis(spec, x)
    if getattr(spec, "period", None) is None:
        return read
    (lo, hi), given = circle(spec), np.asarray(x, dtype=np.float64)
    return np.where(read == hi, lo, read) if np.any(given == lo) and hi not in given else read


def closed_numbers(x: NDArray) -> NDArray:
    """Convert a closed term's column to float64, or raise with the numeric conversion to use."""
    if not holds_dates(x):
        try:
            return as_numbers(x)
        except (TypeError, ValueError):
            pass
    first = next((value for value in x.ravel() if isinstance(value, str)), x.ravel()[0])
    if isinstance(first, str):
        give = "OrderedCategorical(order=[...], basis=Spline(period=...)) for named levels in order"
    elif x.dtype.kind == "m" or isinstance(first, datetime.timedelta):
        give = "a number, such as .dt.total_seconds() / 3600 for hours"
    elif isinstance(first, datetime.time):
        give = "a number, such as the hour ([t.hour for t in column])"
    else:
        give = "a number, such as .dt.month or .dt.dayofyear"
    raise ValueError(
        f"period= requires numeric values, but this column holds {first!r}; pass {give}."
    )


def read_elsewhere(spec: Any, x: NDArray, read: NDArray, of: str = "rows") -> str | None:
    """Return a warning message for closed-term values read round the circle or covering under a quarter turn.

    Reports how many rows or levels moved, the first four distinct values with their mapped
    positions, and how to accept or refuse them. Returns None under ``extrapolation="wrap"`` or
    when only ``lo`` maps to ``hi`` with no rows at ``hi`` and coverage is at least a quarter turn.
    """
    lo, hi = spec._explicit_boundary
    turn, said = hi - lo, []
    if spec.extrapolation == "wrap":
        return None
    moved = np.isfinite(read) & (read != x)
    if np.any(moved & (x != lo)) or (moved.any() and np.any(x == hi)):
        values, at, rows = np.unique(x[moved], return_index=True, return_counts=True)
        each = [
            f"{value:.12g} as {place:.12g} ({n:,} {of if n > 1 else of[:-1]})"
            for value, place, n in zip(values[:4], read[moved][at], rows)
        ]
        left = len(values) - 4
        more = f" and {left:,} more value{'s' if left > 1 else ''}" if left > 0 else ""
        said.append(
            f"with period={turn:.12g}, {int(moved.sum()):,} of {len(x):,} {of} were read round "
            f"the circle: {', '.join(each)}{more}. "
            + (
                "Pass extrapolation='wrap' if intended, or extrapolation='error' to refuse values "
                "outside one turn"
                if np.any(moved & (x != lo))
                else f"{lo:.12g} and {hi:.12g} are the same point on the circle: if {lo:.12g} "
                f"stands for a missing value, recode it; otherwise write it as {hi:.12g} or pass "
                "extrapolation='wrap'"
            )
        )
    from_first = np.mod(read - read[0] + turn / 2, turn) - turn / 2
    covered = float(np.ptp(from_first))
    if covered < turn / 4:
        said.append(f"the {of} cover {covered:.6g} of the {turn:.12g} in one turn (check period=)")
    return "; ".join(said) or None


def prepare_eval_points(spec: Any, x: NDArray) -> tuple[NDArray, bool]:
    """Apply the configured extrapolation policy for basis evaluation."""
    x = numbers_of(spec, on_axis(spec, x))
    if spec.extrapolation == "clip":
        return np.clip(x, spec._lo, spec._hi), False
    if spec.extrapolation == "extend":
        return x, True

    scale = max(1.0, abs(spec._lo), abs(spec._hi), abs(spec._hi - spec._lo))
    tol = 1e-12 * scale
    lo_mask = x < (spec._lo - tol)
    hi_mask = x > (spec._hi + tol)
    if np.any(lo_mask) or np.any(hi_mask):
        raise ValueError(
            f"Spline received values outside training range "
            f"[{spec._lo:.6g}, {spec._hi:.6g}] with extrapolation='error'."
        )
    # A tolerated point must also lie in the basis evaluator's domain. In
    # particular, an unpadded CR knot vector ends exactly at these boundaries.
    return np.clip(x, spec._lo, spec._hi), False


def _bspline_design(spec: Any, x: NDArray, *, extrapolate: bool) -> Any:
    """The B-spline design at ``x``; at no points, which SciPy refuses, no rows."""
    if x.size == 0:
        return sp.csr_array((0, len(spec._knots) - spec.degree - 1), dtype=np.float64)
    design = BSpl.design_matrix(x, spec._knots, spec.degree, extrapolate=extrapolate)
    _basis_kernels.without_rounding(design.data)
    return design


def basis_matrix(spec: Any, x: NDArray):
    """Evaluate the raw B-spline basis under the extrapolation policy."""
    if spec._read_to is not None and spec.extrapolation != "error":
        # Continue linearly past an explicit boundary so convex/concave rules still hold there.
        return linear_tail_basis_matrix(spec, np.clip(x, *spec._read_to))
    x_eval, extrapolate = prepare_eval_points(spec, x)
    return _bspline_design(spec, x_eval, extrapolate=extrapolate)


def raw_basis_matrix(spec: Any, x: NDArray) -> NDArray:
    """Evaluate the raw (pre-projection) basis at points clipped to training range."""
    x = numbers_of(spec, on_axis(spec, x))
    x_clip = np.clip(x, spec._lo, spec._hi)
    return _bspline_design(spec, x_clip, extrapolate=False).toarray()


def basis_value_and_slope_at(spec: Any, x0: float) -> tuple[NDArray, NDArray]:
    """Return the raw basis row and its first derivative at ``x0``."""
    basis = BSpl.design_matrix(
        np.array([x0], dtype=np.float64), spec._knots, spec.degree, extrapolate=False
    ).toarray()[0]
    slope = np.zeros(spec._n_basis)
    for j in range(spec._n_basis):
        c = np.zeros(spec._n_basis)
        c[j] = 1.0
        slope[j] = BSpl(spec._knots, c, spec.degree)(x0, nu=1)
    return basis, slope


def boundary_linear_rows(spec: Any) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Cache basis value/slope rows for linear continuation at the boundaries."""
    if spec._basis_lo is None or spec._basis_d1_lo is None:
        spec._basis_lo, spec._basis_d1_lo = basis_value_and_slope_at(spec, spec._lo)
        spec._basis_hi, spec._basis_d1_hi = basis_value_and_slope_at(spec, spec._hi)
        return spec._basis_lo, spec._basis_d1_lo, spec._basis_hi, spec._basis_d1_hi
    if spec._basis_hi is None or spec._basis_d1_hi is None:
        spec._basis_hi, spec._basis_d1_hi = basis_value_and_slope_at(spec, spec._hi)
    return spec._basis_lo, spec._basis_d1_lo, spec._basis_hi, spec._basis_d1_hi


def linear_tail_basis_matrix(spec: Any, x: NDArray) -> sp.csr_matrix:
    """Evaluate the raw basis with explicit linear continuation outside the fit range."""
    basis_lo, slope_lo, basis_hi, slope_hi = boundary_linear_rows(spec)
    x = np.asarray(x, dtype=np.float64).ravel()
    lo_mask = x < spec._lo
    hi_mask = x > spec._hi
    mid_mask = ~(lo_mask | hi_mask)

    rows = np.zeros((len(x), spec._n_basis))
    if np.any(mid_mask):
        rows[mid_mask] = _basis_kernels.without_rounding(
            BSpl.design_matrix(x[mid_mask], spec._knots, spec.degree, extrapolate=False).toarray()
        )
    if np.any(lo_mask):
        rows[lo_mask] = basis_lo + (x[lo_mask, None] - spec._lo) * slope_lo
    if np.any(hi_mask):
        rows[hi_mask] = basis_hi + (x[hi_mask, None] - spec._hi) * slope_hi
    return sp.csr_matrix(rows)


def place_knots(
    spec: Any,
    x: NDArray,
    sample_weight: NDArray | None = None,
    n_bins: int | None = None,
    *,
    certify: bool = True,
) -> None:
    """Place interior knots and build the full knot vector.

    ``n_bins`` is the bin count of a discretised fit, which sees the feature
    only at bin centres; polynomial ranges are certified against those unless
    ``certify`` is False (a caller that only needs the knot vector).
    """
    named = getattr(spec, "_named_knots", None)
    if named is not None:
        # Reachable only when a Spline stated as knots=[level names] is built
        # on a numeric axis: hosted as an OrderedCategorical basis, the host
        # resolved the names to level values at construction and cleared this.
        names = [entry for entry in named if isinstance(entry, str)]
        raise ValueError(
            f"{type(spec).__name__} knots {names!r} are stated as level names, which "
            "only resolve against the declared levels of an OrderedCategorical "
            "(pass this spline as its basis=). On a numeric axis, state the knots "
            "as numbers."
        )
    x, sample_weight = _spline_knots.knot_geometry_data(on_axis(spec, x), sample_weight)
    given = spec._explicit_boundary
    lo, hi = given or (float(x.min()), float(x.max()))
    if lo < hi:
        lo, hi = min([lo, *spec._bent_to]), max([hi, *spec._bent_to])
    spec._lo, spec._hi = given or (lo, hi)
    spec._read_to = (lo, hi) if given and given != (lo, hi) else None
    spec._basis_lo = None
    spec._basis_hi = None
    spec._basis_d1_lo = None
    spec._basis_d1_hi = None
    spec._difference_penalty = {}

    interior, spec._knot_strategy_actual = _spline_knots.resolve_interior_knots(
        x,
        lo=spec._lo,
        hi=spec._hi,
        n_knots=spec.n_knots,
        knot_strategy=spec.knot_strategy,
        knot_alpha=spec.knot_alpha,
        explicit_knots=spec._explicit_knots,
        explicit_boundary=spec._explicit_boundary,
        sample_weight=sample_weight,
        narrowest=None if spec.period is None else NARROWEST_GAP,
    )
    if spec._ends_on_boundary and spec._knot_strategy_actual in _spline_knots.QUANTILE_STRATEGIES:
        interior, spec._knot_strategy_actual = _spline_knots.knots_inside_boundary(
            interior, spec._knot_strategy_actual, lo=spec._lo, hi=spec._hi, n_knots=spec.n_knots
        )
    spec._base_interior_knots = np.array(interior, dtype=np.float64)
    if not spec._polynomial_ranges:
        spec._assemble_knot_vector(interior)
        return
    # The ranges' edge knots go in first: a binned fit's bins follow the
    # assembled knots, so the ranges are certified on that support.
    ranges = validate_ranges(spec._polynomial_ranges, spec.degree, spec._lo, spec._hi)
    spec._assemble_knot_vector(
        merged_interior_knots(interior, ranges, spec.degree, spec._lo, spec._hi)
    )
    if certify:
        _certify_ranges(spec, x, ranges, n_bins, sample_weight)
    else:
        spec._bins_equal_width = False
        spec._polynomial_ranges = ranges


def fit_support(
    x: NDArray,
    n_bins: int | None = None,
    knots: NDArray | None = None,
    weights: NDArray | None = None,
) -> NDArray:
    """The sorted distinct values a fit evaluates the basis at, from positive-weight rows.

    An exact fit sees the distinct values themselves; a discretised one sees
    the support points of the occupied bins of ``discretize_column`` on the
    spline's ``knots``, with the rows counted by their geometry ``weights``:
    the placement its design is built on.
    """
    if n_bins is None:
        return np.unique(x)
    centres, index = discretize_column(x, n_bins, knots, weights)
    return centres[np.unique(index)]


def bin_knots(spec: Any, x: NDArray, weights: NDArray | None = None) -> NDArray | None:
    """The knots a binned fit's bins follow: the spline's, plus its ranges' cuts.

    A spline with polynomial ranges adds ``determining_cuts`` on the rows of
    positive ``weights``, so the adaptive grid of ``discretize_column`` gives
    each range and free stretch the support points certification asks of it
    wherever its rows have them. Every site that bins a spline's column, and
    the certification, reads its knots here.
    """
    if not spec._polynomial_ranges:
        return spec._knots
    if getattr(spec, "_bins_equal_width", False):
        return None
    # Sorted along the axis, as certification reads them: the declared order may differ.
    ranges = validate_ranges(spec._polynomial_ranges, spec.degree, spec._lo, spec._hi)
    values, _ = _spline_knots.knot_geometry_data(x, weights)
    order = max(spec._m_orders)
    cuts = determining_cuts(ranges, values, spec._lo, spec._hi, order)
    return np.concatenate([spec._knots, cuts])


def _certify_ranges(
    spec: Any, x: NDArray, ranges: Any, n_bins: int | None, weights: NDArray | None
) -> None:
    """Certify the spec's ranges against the support the fit sees on its assembled knots.

    The highest penalty order is the one certified: REML may take the lower
    orders' smoothing parameters towards zero.
    """
    note = "" if n_bins is None else f" once binned to {n_bins} bins"
    order = max(spec._m_orders)
    spec._bins_equal_width = False
    try:
        support = fit_support(x, n_bins, bin_knots(spec, x, weights), weights)
        certify_determined(ranges, support, spec._lo, spec._hi, order, note)
    except RangeError as short:
        if n_bins is None:
            raise
        # A ranged fit the equal-width bins carry is not refused: where the bins that
        # follow the knots leave a range or stretch short and the equal-width ones do
        # not, this spline keeps the equal-width bins at every site (``bin_knots``).
        try:
            certify_determined(
                ranges, fit_support(x, n_bins, None, weights), spec._lo, spec._hi, order, note
            )
        except RangeError:
            raise short from None
        spec._bins_equal_width = True
    spec._polynomial_ranges = ranges


def assemble_clamped_knot_vector(spec: Any, interior: NDArray) -> None:
    """Build the default clamped knot vector from interior knots."""
    pad = (spec._hi - spec._lo) * 1e-6
    spec._knots = np.concatenate(
        [
            np.repeat(spec._lo - pad, spec.degree + 1),
            interior,
            np.repeat(spec._hi + pad, spec.degree + 1),
        ]
    )
    spec._n_basis = len(spec._knots) - spec.degree - 1


def transform(spec: Any, x: NDArray) -> NDArray:
    """Build the design matrix using knots learned during build()."""
    basis = rows_at(spec, x, _basis_kernels.dense_basis, 0, spec._n_basis)
    distributional_mean = getattr(spec, "_distributional_basis_mean", None)
    if distributional_mean is not None:
        basis = basis - distributional_mean
    scop_sigma = getattr(spec, "_scop_Sigma", None)
    if scop_sigma is not None:
        null_dim = getattr(spec, "_scop_null_dim", 1)
        x_sigma = basis @ scop_sigma
        return x_sigma[:, null_dim:] - getattr(spec, "_scop_col_means")
    if spec._R_inv is not None:
        basis = basis @ spec._R_inv
    if points_of(spec):
        beside = rows_at(spec, x, columns, spec._n_basis)
        if spec._point_means is not None:
            beside = beside - spec._point_means
        basis = np.column_stack([basis, beside])
    return with_level(spec, x, basis)


def score(spec: Any, x: NDArray, beta: NDArray) -> NDArray:
    """Score a spline term directly from the public runtime basis."""
    if np.size(x) == 0:
        return np.empty(0, dtype=np.float64)
    x = numbers_of(spec, on_axis(spec, x))
    beta = np.asarray(beta, dtype=np.float64).ravel()

    sample_step = max(1, len(x) // _SPLINE_SCORE_SAMPLE_SIZE)
    sample = x[::sample_step][:_SPLINE_SCORE_SAMPLE_SIZE]
    if np.unique(sample).size <= max(1, sample.size // 2):
        support, inverse = np.unique(x, return_inverse=True)
        if support.size * max(beta.size, 1) <= _MAX_SPLINE_SCORE_SUPPORT_CELLS:
            support_values = np.asarray(transform(spec, support) @ beta, dtype=np.float64).ravel()
            return cast(NDArray, with_drawn(spec, support, support_values)[inverse])

    result = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), _SPLINE_SCORE_CHUNK_SIZE):
        stop = min(start + _SPLINE_SCORE_CHUNK_SIZE, len(x))
        result[start:stop] = np.asarray(
            transform(spec, x[start:stop]) @ beta,
            dtype=np.float64,
        ).ravel()
    return with_drawn(spec, x, result)


def reconstruct(spec: Any, beta: NDArray, n_points: int = 200) -> dict[str, Any]:
    """Reconstruct a spline curve on a regular grid."""
    x_grid = curve_grid(spec, n_points)
    log_rels = with_drawn(spec, x_grid, transform(spec, x_grid) @ beta)
    scop_sigma = getattr(spec, "_scop_Sigma", None)
    if scop_sigma is not None:
        beta_orig = beta
    else:
        curve = own_columns(spec, beta)
        curve = curve[: len(curve) - len(points_of(spec))]
        beta_orig = spec._R_inv @ curve if spec._R_inv is not None else curve
    return {
        "x": x_grid,
        "log_relativity": log_rels,
        "relativity": np.exp(log_rels),
        "knots_interior": spec.fitted_knots,
        "coefficients_original": beta_orig,
    }
