"""Exact piecewise-polynomial form of a fitted smooth term.

A fitted spline is a piecewise polynomial exactly. Whatever basis a spec uses internally, the
fitted curve lies in the clamped B-spline space on the knots the model already reports, so the
coefficients are recoverable from the knots and the curve by one solve, uniformly across every
kind (residual 1.9e-15 to 2.9e-15, ``cond(B) = 5.16`` on all five).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy.interpolate import BSpline, PPoly

# The solve needs comfortably more curve samples than basis functions.  1201 is
# ~100x the basis size of a typical rating spline, which keeps the least-squares
# problem strongly over-determined without making ``term_inference`` expensive.
_DEFAULT_GRID_POINTS = 1201

# The recovered coefficients are only usable if they reproduce the curve.  The
# measured residual across every spline kind and configuration is <= 2.9e-15;
# 1e-11 is four orders of margin over that and still far tighter than any
# approximation this replaces.
_EXACTNESS_TOLERANCE = 1e-11

_PPFORM_DEGREE = 3
_N_COEFFICIENTS = _PPFORM_DEGREE + 1


class PpformNotExactError(ValueError):
    """A term's fitted curve is not the piecewise polynomial its knots imply."""


@dataclass(frozen=True)
class PpformSegments:
    """One fitted smooth as exact polynomial pieces.

    ``coefficients[i]`` are ascending powers of the normalised local variable ``u = (x - breaks[i])
    / (breaks[i + 1] - breaks[i])``, so segment ``i`` is ``a + b*u + c*u**2 + d*u**3`` on
    ``[breaks[i], breaks[i+1])``. Normalised because a raw local variable on a covariate ranging to
    1e5 loses enough precision in a fixed-scale decimal column to give a 3.3x relativity error. A
    term below cubic degree reports four coefficients with the unused high powers exactly zero.

    ``period`` is the units in one turn of a closed curve (whose breaks span one turn), or None
    for an open curve.

    ``centering_shift`` is the constant these coefficients have already had subtracted, carried with
    them because under ``centering="mean"`` it is the curve's mean over the grid it was read on, and
    a second ``term_inference`` call at a different ``n_points`` returns a different constant. Zero
    under ``centering="native"``.
    """

    breaks: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    residual: float
    degree: int
    extrapolation: str
    centering_shift: float
    period: float | None = None

    @property
    def n_segments(self) -> int:
        return len(self.breaks) - 1

    def evaluate(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Log relativity at ``x``, clipped to the outermost breaks.

        Clipping here matches ``extrapolation="clip"`` and makes the emitted
        tail rows of the export block agree with this evaluator, so a test can
        compare the two without reimplementing either.
        """
        x = np.asarray(x, dtype=np.float64)
        lo, hi = self.breaks[0], self.breaks[-1]
        idx = np.clip(np.searchsorted(self.breaks, x, side="right") - 1, 0, self.n_segments - 1)
        width = self.breaks[idx + 1] - self.breaks[idx]
        u = np.clip((np.clip(x, lo, hi) - self.breaks[idx]) / width, 0.0, 1.0)
        c = self.coefficients[idx]
        return c[:, 0] + u * (c[:, 1] + u * (c[:, 2] + u * c[:, 3]))


def _clamped_knot_vector(interior: NDArray, boundary: tuple[float, float], degree: int) -> NDArray:
    """The full knot vector, with the boundary repeated ``degree + 1`` times.

    ``SplineMetadata.interior_knots`` is interior only by contract, but a spec
    that reports a boundary value among them would silently produce a repeated
    knot and a discontinuous piece, so they are filtered rather than trusted.
    """
    lo, hi = float(boundary[0]), float(boundary[1])
    interior = np.asarray(interior, dtype=np.float64)
    interior = np.sort(interior[(interior > lo) & (interior < hi)])
    return np.concatenate([np.full(degree + 1, lo), interior, np.full(degree + 1, hi)])


def extract_ppform(
    model,
    name,
    *,
    centering: str = "native",
    n_points: int = _DEFAULT_GRID_POINTS,
) -> PpformSegments:
    """Recover the exact polynomial pieces of a fitted smooth term.

    Raises ``PpformNotExactError`` if the recovered pieces do not reproduce the
    fitted curve.  That is a hard error rather than a warning: the entire value
    of this block is that it is exact, so a block that is not exact must not be
    written at all.
    """
    ti = model.term_inference(name, n_points=n_points, with_se=False, centering=centering)
    meta = getattr(ti, "spline", None)
    if meta is None:
        raise PpformNotExactError(
            f"Term {name!r} reports no spline metadata, so its knots are unknown and "
            "its piecewise-polynomial form cannot be recovered."
        )

    degree = int(meta.degree)
    if degree > _PPFORM_DEGREE:
        # Four coefficients cannot carry a quartic, and truncating one silently
        # is precisely the approximation this module exists to remove.
        raise PpformNotExactError(
            f"Term {name!r} is degree {degree}, above the cubic form's "
            f"{_N_COEFFICIENTS} coefficients. Its rating block cannot be exported "
            "as ppform."
        )
    knots = _clamped_knot_vector(meta.interior_knots, meta.boundary, degree)
    x_grid = np.asarray(ti.x, dtype=np.float64)
    f_grid = np.asarray(ti.log_relativity, dtype=np.float64)

    inside = (x_grid >= knots[0]) & (x_grid <= knots[-1])
    x_fit, f_fit = x_grid[inside], f_grid[inside]

    # The curve less its jumps, kinks and any hand edit is the underlying spline.
    points, drawn = getattr(ti, "points", ()), meta.drawn
    if drawn is not None:
        from superglm.features.hand_drawn import point_change

        # Reported point sizes include the edit's own change; strip it to avoid double-counting.
        points = [replace(p, size=p.size - point_change(drawn, p)) for p in points]
        f_fit = f_fit - drawn(x_fit)
    for point in points:
        if point.kind == "jump" and point.at >= knots[-1]:
            raise PpformNotExactError(
                f"Term {name!r} jumps at its highest value, which no piece of a polynomial "
                "holds on its own; export it by bands"
            )
        f_fit = f_fit - point.effect(x_fit)

    basis = BSpline.design_matrix(x_fit, knots, degree, extrapolate=False).toarray()
    coef, _residuals, rank, _singular = np.linalg.lstsq(basis, f_fit, rcond=None)
    if rank != basis.shape[1]:
        # ``lstsq`` answers a rank-deficient system with the minimum-norm solution, whose residual stays
        # at round-off and certifies nothing between the sampled points (rank 5 of 12 on an 8-knot ``ps``
        # read at 5 points mis-rates the curve by up to 2.41x). A knot interval with no grid point fails
        # the same way, so the guard is on rank, not on ``n_points``.
        raise PpformNotExactError(
            f"Term {name!r} has an underdetermined piecewise-polynomial solve: its "
            f"B-spline basis has {basis.shape[1]} columns but the {len(x_fit)} curve "
            f"samples give rank {int(rank)}, so the recovered coefficients are the "
            "minimum-norm solution rather than the term's own and are unconstrained "
            "between the sampled points. Read the curve at more points, and check "
            "the term's knots for an interval no sample falls in. Its rating block "
            "cannot be exported as ppform."
        )
    residual = float(np.abs(basis @ coef - f_fit).max())
    # Scale the exactness tolerance with curve magnitude so float64 round-off on large
    # additive curves does not trigger a false refusal.
    tolerance = _EXACTNESS_TOLERANCE * max(1.0, float(np.abs(f_fit).max()))
    if not np.isfinite(residual) or residual > tolerance:
        raise PpformNotExactError(
            f"Term {name!r} is not the piecewise polynomial its {len(meta.interior_knots)} "
            f"reported knots imply: the recovered form misses the fitted curve by "
            f"{residual:.3e}, above the {tolerance:.0e} tolerance. Its rating "
            "block cannot be exported as ppform."
        )

    spline = BSpline(knots, coef, degree)
    for point in points:
        spline = spline.insert_knot(point.at)
    if drawn is not None:
        cuts = drawn.cuts[(drawn.cuts > knots[0]) & (drawn.cuts < knots[-1])]
        for cut in np.setdiff1d(cuts, spline.t):
            spline = spline.insert_knot(cut)
    pp = PPoly.from_spline(spline, extrapolate=False)
    # ``from_spline`` keeps degenerate zero-width pieces at the clamped ends.
    keep = np.diff(pp.x) > 0
    breaks = np.concatenate([pp.x[:-1][keep], [pp.x[-1]]])
    # PPoly stores DESCENDING powers of ``x - breaks[i]``; the export wants
    # ASCENDING powers of the NORMALISED ``u``.  Rescaling by the segment width
    # is what converts between the two, and is the step that makes the emitted
    # coefficients safe in a fixed-scale numeric column.
    raw = pp.c[:, keep].T  # (n_segments, degree + 1), descending powers of (x - break)
    widths = np.diff(breaks)
    ascending = raw[:, ::-1]
    # A sub-cubic fit reports fewer than four powers; the missing high powers are
    # zero rather than absent, so every block downstream has one column shape.
    padded = np.zeros((ascending.shape[0], _N_COEFFICIENTS), dtype=np.float64)
    padded[:, : ascending.shape[1]] = ascending
    powers = np.arange(_N_COEFFICIENTS)
    coefficients = padded * widths[:, None] ** powers[None, :]
    for point in points:
        coefficients[:, 0] += point.effect(breaks[:-1])
        if point.kind == "kink":
            coefficients[:, 1] += point.size * widths * (breaks[:-1] >= point.at)
    if drawn is not None:
        # Past a clip boundary the fit is flat; extend with one flat piece per outer edit cut.
        if meta.extrapolation == "clip":
            left = drawn.cuts[drawn.cuts < breaks[0]]
            right = drawn.cuts[drawn.cuts > breaks[-1]]
            if left.size or right.size:
                flat = np.zeros((left.size + right.size, _N_COEFFICIENTS))
                flat[: left.size, 0] = coefficients[0, 0]
                flat[left.size :, 0] = coefficients[-1].sum()
                coefficients = np.vstack((flat[: left.size], coefficients, flat[left.size :]))
                breaks = np.concatenate((left, breaks, right))
                widths = np.diff(breaks)
        # Each piece of drawn has degree <= 3; recover its power-basis terms on four nodes.
        u = (powers + 0.5) / _N_COEFFICIENTS
        moved = drawn(breaks[:-1, None] + widths[:, None] * u)
        coefficients += np.linalg.solve(np.vander(u, increasing=True), moved.T).T

    return PpformSegments(
        breaks=breaks,
        coefficients=np.ascontiguousarray(coefficients, dtype=np.float64),
        residual=residual,
        degree=degree,
        extrapolation=str(meta.extrapolation),
        # Read off THIS inference call -- the one whose curve the coefficients
        # above were solved against.  Not ``getattr(..., 0.0)``: a term that
        # stopped reporting the field should fail here, not silently export a
        # zero shift for a curve that had a constant removed.
        centering_shift=float(ti.centering_shift),
        period=meta.period,
    )
