"""Hand-drawn curve edits held beside the fitted coefficients as a known additive function.

An edited curve evaluates as ``f(x) + h(x)``, where ``f`` is the fit's design
multiplied by its coefficients and ``h`` is a known piecewise-polynomial function
of the covariate (a ``GivenCurve``), acting like an offset. The design matrix,
smoothing penalty and covariance stay the fit's and omit ``h``; every feature build
starts without an edit, so refitting in Python drops it.

Entry points: :func:`hand_drawn` builds ``h`` from chart edits; :func:`carrying`
attaches or clears it on a shallow copy of a term; :func:`drawn_on`,
:func:`cuts_of`, :func:`with_drawn`, :func:`drawn_part`, :func:`drawn_at_base`
and :func:`point_change` read it during scoring and reporting; :func:`follows`
checks a drawn curve against a post-fit shape rule.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.polynomial import Polynomial
from numpy.typing import NDArray
from scipy.optimize import isotonic_regression

from superglm.features.missing import numbers_of
from superglm.features.points import points_of

if TYPE_CHECKING:
    from superglm.features.given_curve import GivenCurve

#: Link-scale tolerance treating two changes as equal, covering rounding on a constant move.
_ONE_MOVE = 1e-12
#: Maximum link-scale deviation (about 0.1% under a log link) allowed between chart points
#: for a polynomial run or against a post-fit shape rule.
_SWING = 1e-3


def drawn_on(spec: Any) -> GivenCurve | None:
    """Return the hand edit carried by a fitted term's curve, or ``None``."""
    # Ordered terms store edits on their inner spline.
    curve = getattr(spec, "_spline", None) or spec
    return getattr(curve, "_drawn", None)


def cuts_of(spec: Any) -> NDArray[np.float64]:
    """Return breakpoints introduced by a term's hand edit, or an empty array when unedited."""
    drawn = drawn_on(spec)
    return np.empty(0) if drawn is None else drawn.cuts


def with_drawn(spec: Any, x: Any, fitted: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``fitted`` plus any hand edit carried by ``spec`` at covariate values ``x``.

    Unchanged stretches return ``fitted`` bit for bit.
    """
    drawn = drawn_on(spec)
    if drawn is None:
        return fitted
    from superglm.features._spline_runtime import on_axis

    moved = drawn(numbers_of(spec, on_axis(spec, x)))
    # Snap residual polynomial rounding on zero pieces back to exact 0.0.
    moved[np.abs(moved) <= _ONE_MOVE] = 0.0
    return fitted + moved


def point_change(drawn: GivenCurve | None, point: Any) -> float:
    """Return the link-scale jump or slope change added by ``drawn`` at ``point``.

    Returns ``0.0`` when ``drawn`` is ``None`` or has no breakpoint at ``point.at``.
    """
    if drawn is None:
        return 0.0
    i = int(np.searchsorted(drawn.cuts, point.at))
    if i == len(drawn.cuts) or drawn.cuts[i] != point.at:
        return 0.0
    sides = drawn.pieces[:, i : i + 2]
    if point.kind == "kink":
        sides = np.polynomial.chebyshev.chebder(sides) * (2 / np.diff(drawn.ends[i : i + 3]))
    left, right = np.polynomial.chebyshev.chebval(np.array([1.0, -1.0]), sides, tensor=False)
    return float(right - left)


def drawn_part(spec: Any, x: Any) -> NDArray[np.float64] | float:
    """Return the link-scale contribution of ``spec``'s hand edit at ``x``, or ``0.0`` if unedited."""
    if drawn_on(spec) is None:
        return 0.0
    return spec.score(x, np.zeros(spec.transform(x[:1]).shape[1]))


def drawn_at_base(spec: Any) -> float:
    """Return the hand edit's link-scale value at the base level or base knot, or ``0.0`` if none."""
    if drawn_on(spec) is None:
        return 0.0
    if getattr(spec, "_spline", None) is not None:
        spec, base = spec._spline, spec._level_to_value[spec._base_level]
    elif hasattr(spec, "_base_index"):
        base = spec._knots[spec._base_index]
    else:
        return 0.0
    return float(np.sum(drawn_part(spec, np.array([base]))))


def carrying(spec: Any, drawn: GivenCurve | None) -> Any:
    """Return a shallow copy of ``spec`` carrying ``drawn``, or cleared when ``drawn`` is ``None``.

    Models can share term objects, so the edit is never written onto ``spec`` itself.
    """
    spec = curve = copy.copy(spec)
    if getattr(spec, "_spline", None) is not None:
        curve = spec._spline = copy.copy(spec._spline)
    vars(curve).pop("_drawn", None)
    if drawn is not None:
        curve._drawn = drawn
    return spec


def hand_drawn(
    curve: Any,
    beta: NDArray[np.float64],
    at: NDArray[np.float64],
    change: NDArray[np.float64],
) -> GivenCurve:
    """Return the cumulative hand edit on ``curve`` after shifting ``at`` by ``change``.

    ``beta`` holds the fitted coefficients; any edit already carried by ``curve`` is composed
    into the result. Between adjacent points in ``at``, the change runs linearly on the link
    scale, except where adjacent targets are equal (keeping the curve level at that height) or
    where a run of points lies on one polynomial of the curve's degree (:func:`_runs`). Beyond
    the outer points of ``at``, the end shift stays constant.
    """
    from superglm.features.given_curve import GivenCurve

    before, points = drawn_on(curve), points_of(curve)
    degree = max(1, *(getattr(curve, "degrees", None) or [getattr(curve, "degree", 1)]))
    own = getattr(curve, "fitted_knots", getattr(curve, "_knots", ()))
    own = np.unique(np.asarray([*own, *(point.at for point in points)], dtype=np.float64))
    height = curve.score(at, beta) + change
    one = np.abs(np.diff(change)) <= _ONE_MOVE
    # Tag each interval by interpolation mode: unique linear index, run start,
    # constant shift (-1) or level height (-2). Mode transitions mark breakpoints.
    way, runs = np.arange(len(one)), _runs(at, change, own, degree)
    for first, last, _ in runs:
        way[first:last] = first
    way[one] = -1
    way[~one & (np.abs(np.diff(height)) <= _ONE_MOVE)] = -2
    # Closed curves and error-extrapolated curves clamp queries to the chart range.
    held = getattr(curve, "period", None) or getattr(curve, "extrapolation", "") == "error"

    def move(x: NDArray) -> NDArray:
        inside = np.clip(x, at[0], at[-1])
        x = inside if held else x
        gap = np.clip(np.searchsorted(at, x, side="right") - 1, 0, len(way) - 1)
        moved = np.interp(x, at, change)
        for first, _, polynomial in runs:
            along = way[gap] == first
            moved[along] = polynomial(inside[along])
        # Hold the flat height only inside ``at``; beyond the ends keep the boundary shift.
        level = (way[gap] == -2) & (x == inside)
        moved[level] = height[gap[level]] - curve.score(x[level], beta)
        return moved if before is None else moved + before(x)

    turns = at[1:-1][way[:-1] != way[1:]]
    cuts = np.concatenate([at[[0, -1]], turns, own, cuts_of(curve)])
    jumps = [point.at for point in points if point.kind == "jump"]
    above = np.nextafter(cuts, np.inf)  # Snap breakpoints immediately below a jump onto it.
    cuts = np.where(np.isin(above, jumps), above, cuts)
    return GivenCurve.read(move, cuts, degree, steps=bool(jumps))


def follows(curve: Any, beta: NDArray[np.float64], kind: str) -> bool:
    """Return whether ``curve`` obeys post-fit shape rule ``kind`` within ``_SWING``.

    For monotonicity, deviation is measured below the running maximum after sign flip;
    for convexity or concavity, from the greatest convex minorant, whose piecewise slopes
    are the step-weighted isotonic regression of the discrete slopes.
    """
    from superglm.constraints import _shape_order_and_sign

    order, sign = _shape_order_and_sign(kind)
    x = np.unique([*np.linspace(curve._lo, curve._hi, 500), *cuts_of(curve)])
    value, step = sign * curve.score(x, beta), np.diff(x)
    if order == 1:
        away = np.maximum.accumulate(value) - value
    else:
        slope = np.diff(value) / step
        away = np.cumsum((slope - isotonic_regression(slope, weights=step).x) * step)
    return bool(np.max(away) <= _SWING)


def _runs(at: NDArray, change: NDArray, own: NDArray, degree: int) -> list[tuple[int, int, Any]]:
    """Return contiguous runs of points lying on one polynomial of ``degree`` as ``(first, last, poly)``.

    A run spans at least ``degree + 2`` points and contains none of the curve's ``own`` knots.
    """
    wide = degree + 2
    if len(at) < wide:
        return []
    x, y = sliding_window_view(at, wide), sliding_window_view(change, wide)
    # The (degree + 1)-th divided difference vanishes on any polynomial of this degree.
    weight = 1.0 / np.prod(x[:, :, None] - x[:, None, :] + np.eye(wide), axis=2)
    joined = np.abs(np.sum(weight * y, axis=1)) <= _ONE_MOVE * np.max(np.abs(weight), axis=1)
    joined &= np.searchsorted(own, x[:, 0], "right") == np.searchsorted(own, x[:, -1], "left")
    runs = []
    for windows in np.ma.clump_masked(np.ma.masked_where(joined, joined)):
        first, last = windows.start, windows.stop + degree
        x, y = at[first : last + 1], change[first : last + 1]
        polynomial = Polynomial.fit(x, y, degree)
        # Reject coincidental polynomial fits that swing past _SWING between points.
        swing = polynomial((x[:-1] + x[1:]) / 2) - (y[:-1] + y[1:]) / 2
        if np.max(np.abs(swing)) <= _SWING:
            runs.append((first, last, polynomial))
    return runs
