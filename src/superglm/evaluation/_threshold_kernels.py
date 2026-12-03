"""Compiled passes of :func:`superglm.crps_by_threshold`: the cell rule and the CORP split.

**The cell rule.** Each row's ``F`` is read at the thresholds and taken as linear between
neighbouring ones, and the row's own step ``1{y <= z}`` is placed exactly, so a cell's
integral of ``(F - 1{y <= z})^2`` is exact for the line (``cell_square``). The split's totals
integrate the difference of two such squares, ``(G - e)^2 - (R - e)^2 = (G - R)(G + R - 2e)``,
as one product of lines (``cell_split``): a total such as the MCB, small beside the areas it
separates, is then formed from per-row differences rather than as the difference of two
large integrals.

**The PAV fit.** At one threshold the CORP recalibration is the weighted isotonic regression
of the rows' outcomes on their forecast probabilities, one value to each distinct forecast
(Dimitriadis, Gneiting and Jordan 2021, *PNAS* 118(8)): the secondary approach to ties of de
Leeuw, Hornik and Mair (2009, *J. Stat. Softw.* 32(5), section 2.1). For least squares each run
of tied forecasts is then one point, its outcomes' total over its summed mass, and the fit
runs over those points, as Henzi, Moesching and Duembgen reduce isotonic distributional
regression to the distinct covariate values (2022, *Methodol. Comput. Appl. Probab.* 24(4),
section 3.2). ``pav_fit`` does both in one pass over the rows in forecast order: a run is
summed as it is read, and once read whole it meets the stack of the pool-adjacent-violators
algorithm (Ayer et al. 1955, *Ann. Math. Stat.* 26(4)), so the pass is linear after the sort
and tied rows share their block's value by construction. As in Henzi et al.'s modified PAVA
(section 3.1), a run joins the point being formed when they share a mean, since pooling equal
means leaves the fit as it is, so the stack moves only where the outcomes change. It keeps
what the split reads: ``sum m F e`` and, over the blocks, ``sum T^2 / W``. Within a block the
recalibrated value is ``T / W``, so ``sum m (R - e)^2 = sum m e^2 - sum T^2 / W``, and the
Brier score's MCB is ``(sum m F^2 - 2 sum m F e + sum T^2 / W) / sum m`` (Gneiting and Resin
2023, *EJS* 17(2), Theorem 3.3). The MCB is a small difference of those sums, so the pass forms
both by Sum2, TwoSum's errors carried beside the sum (Ogita, Rump and Oishi 2005, *SIAM J. Sci.
Comput.* 26(6), Algorithm 4.4): within ``u`` of the sum and ``gamma_{n-1}^2`` of the terms'
absolute sum, as if summed in twice the working precision. Means are compared by
cross-multiplied totals, so counts compare exactly. The observed outcomes and every redraw go
through the one kernel, so outcomes no redraw can move give the same bits. A redraw is a fresh
outcome vector on the same order, so each costs one pass: reusing a neighbour's fit (their
abridged PAVA) needs a fixed order and outcomes that change in a few rows.
"""

from __future__ import annotations

import numpy as np
import numpy.random
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray


def native(values: object, dtype: type = np.float64) -> NDArray:
    """``values`` as the read-only C-contiguous array the kernels compile one signature for."""
    array = np.ascontiguousarray(values, dtype=dtype).view()
    array.flags.writeable = False
    return array


@njit(cache=True, nogil=True, inline="always")
def _cell_square(a, b, fa, fb, y):
    """``int_a^b (F - 1{y <= z})^2 dz`` for ``F`` linear from ``fa`` to ``fb``, exactly.

    The square of a line integrates to the width times ``(f0^2 + f0 f1 + f1^2) / 3``: of
    ``F`` below the outcome and of ``1 - F`` above it, so a cell holding ``y`` is split there.
    """
    width = b - a
    if y >= b:
        return (width / 3.0) * (fa * fa + fa * fb + fb * fb)
    ga, gb = 1.0 - fa, 1.0 - fb
    if y <= a:
        return (width / 3.0) * (ga * ga + ga * gb + gb * gb)
    at = (y - a) / width
    fy = fa + (fb - fa) * at
    gy = 1.0 - fy
    return (width / 3.0) * (
        at * (fa * fa + fa * fy + fy * fy) + (1.0 - at) * (gy * gy + gy * gb + gb * gb)
    )


@njit(cache=True, nogil=True, inline="always")
def _cell_gap(a, b, start, ga, ra, gb, rb):
    """``int_a^b (G - e)^2 - (R - e)^2 dz`` for lines ``G``, ``R`` and ``e = 1{z >= start}``.

    The difference is ``p s - 2 p e`` with ``p = G - R`` and ``s = G + R``: the product of two
    lines integrates to ``w (2 p0 s0 + p0 s1 + p1 s0 + 2 p1 s1) / 6``, and ``p`` alone from
    the outcome's step to the cell's end. Rows whose ``G`` and ``R`` agree add exactly 0.
    """
    width = b - a
    pa, pb = ga - ra, gb - rb
    sa, sb = ga + ra, gb + rb
    whole = (width / 6.0) * (2.0 * pa * sa + pa * sb + pb * sa + 2.0 * pb * sb)
    at_step = pa + (pb - pa) * ((start - a) / width)
    return whole - (b - start) * (at_step + pb)


@njit(cache=True, nogil=True, inline="always")
def _compensated(total, carry, term):
    """``total + term`` and its rounding error added to ``carry``: one step of Sum2."""
    summed = total + term
    virtual = summed - total
    return summed, carry + ((total - (summed - virtual)) + (term - virtual))


@njit(cache=True, nogil=True)
def row_cell_areas(forecast, y, z):
    """Each row's area under its Brier curve by the cell rule, ``(rows, thresholds)`` in."""
    rows, points = forecast.shape
    out = np.zeros(rows)
    # The rule sums each row over its cells: a loop over rows and cells by its nature.
    for i in range(rows):
        for j in range(points - 1):
            out[i] += _cell_square(z[j], z[j + 1], forecast[i, j], forecast[i, j + 1], y[i])
    return out


@njit(cache=True, nogil=True)
def cell_split(
    a, b, y, mass, before, recalibrated_before, climate_before, after, recalibrated_after,
    climate_after,
):  # fmt: skip
    """The cell ``[a, b]``'s MCB, DSC and UNC by the cell rule, summed over rows by mass.

    ``before`` and ``after`` are the forecasts at ``a`` and ``b``, ``recalibrated_*`` their
    CORP recalibrations and ``climate_*`` the events' share: MCB integrates
    ``(F - e)^2 - (R - e)^2``, DSC ``(c - e)^2 - (R - e)^2`` and UNC ``(c - e)^2``. The
    rows' terms are summed by Sum2, so each sum is within ``u`` of itself and
    ``gamma_{n-1}^2`` of the terms' absolute sum, far below the areas the MCB separates.
    """
    mcb = mcb_carry = dsc = dsc_carry = unc = unc_carry = 0.0
    for i in range(len(y)):
        start = min(max(y[i], a), b)
        ra, rb = recalibrated_before[i], recalibrated_after[i]
        gap = _cell_gap(a, b, start, before[i], ra, after[i], rb)
        mcb, mcb_carry = _compensated(mcb, mcb_carry, mass[i] * gap)
        gap = _cell_gap(a, b, start, climate_before, ra, climate_after, rb)
        dsc, dsc_carry = _compensated(dsc, dsc_carry, mass[i] * gap)
        square = _cell_square(a, b, climate_before, climate_after, y[i])
        unc, unc_carry = _compensated(unc, unc_carry, mass[i] * square)
    return mcb + mcb_carry, dsc + dsc_carry, unc + unc_carry


@njit(cache=True, nogil=True, inline="always")
def _push(totals, weights, ends, top, total, weight, end):
    """Put a point on the stack and pool it down while the block below has the larger mean."""
    top += 1
    totals[top], weights[top], ends[top] = total, weight, end
    while top > 0 and totals[top - 1] * weights[top] >= totals[top] * weights[top - 1]:
        totals[top - 1] += totals[top]
        weights[top - 1] += weights[top]
        ends[top - 1] = ends[top]
        top -= 1
    return top


@njit(cache=True, nogil=True)
def pav_fit(order, sorted_forecast, sorted_mass, outcome, totals, weights, ends):
    """The CORP fit of ``outcome`` on the forecast: ``(sum m F e, sum T^2 / W, blocks)``.

    ``outcome`` holds each row's outcomes at or below the threshold, summed (``m e``), in
    input order; ``order`` sorts the forecast. The blocks' totals, weights and last sorted
    positions are left in the first ``blocks`` entries of ``totals``, ``weights``, ``ends``.
    """
    count = len(order)
    top, last = -1, -1
    cross = cross_carry = total = weight = run = run_weight = 0.0
    for i in range(count):
        value = 1.0 * outcome[order[i]]  # a count, or a redraw's event as 0 or 1
        cross, cross_carry = _compensated(cross, cross_carry, sorted_forecast[i] * value)
        run += value
        run_weight += sorted_mass[i]
        # A run of tied forecasts is one point, met once read whole: the point being formed
        # (last sorted position ``last``) takes it if they share a mean, else is pushed. Only
        # a push hands the stack's arrays to a helper, as Numba counts references to the
        # arrays a call is handed, atomically, at every call.
        if i + 1 == count or sorted_forecast[i + 1] != sorted_forecast[i]:
            if run * weight != total * run_weight:
                top = _push(totals, weights, ends, top, total, weight, last)
                total = weight = 0.0
            total, weight, last = total + run, weight + run_weight, i
            run = run_weight = 0.0
    top = _push(totals, weights, ends, top, total, weight, count - 1)
    fitted = fitted_carry = 0.0
    for block in range(top + 1):
        term = totals[block] * totals[block] / weights[block]
        fitted, fitted_carry = _compensated(fitted, fitted_carry, term)
    return cross + cross_carry, fitted + fitted_carry, top + 1


@njit(cache=True, nogil=True)
def observed_fit(order, sorted_forecast, sorted_mass, outcome):
    """``pav_fit`` of the observed outcomes, and each row's recalibrated value in input order."""
    count = len(order)
    totals, weights = np.empty(count), np.empty(count)
    ends = np.empty(count, dtype=np.intp)
    cross, fitted, _ = pav_fit(order, sorted_forecast, sorted_mass, outcome, totals, weights, ends)
    recalibrated = np.empty(count)
    block, value = 0, totals[0] / weights[0]
    for i in range(count):
        if i > ends[block]:
            block += 1
            value = totals[block] / weights[block]
        recalibrated[order[i]] = value
    return cross, fitted, recalibrated


@njit(cache=True, nogil=True)
def redrawn_mcbs(order, sorted_forecast, sorted_mass, outcomes, squares, total):
    """Each redraw's MCB at one threshold; ``outcomes`` holds one redraw per row of it.

    ``squares`` is ``sum m F^2`` and ``total`` is ``sum m``: the MCB of every redraw is formed
    as the observed one is, from ``pav_fit``'s two sums.
    """
    count = len(order)
    totals, weights = np.empty(count), np.empty(count)
    ends = np.empty(count, dtype=np.intp)
    out = np.empty(outcomes.shape[0])
    # One PAV pass per redraw: a loop over redraws around a loop over rows.
    for r in range(outcomes.shape[0]):
        cross, fitted, _ = pav_fit(
            order, sorted_forecast, sorted_mass, outcomes[r], totals, weights, ends
        )
        out[r] = (squares - 2.0 * cross + fitted) / total
    return out


def _warmup_threshold_kernels() -> None:
    """Compile the kernels for the operands ``crps_by_threshold`` passes."""
    forecast = native([0.25, 0.5, 0.5])
    order = native(np.argsort(forecast), np.intp)
    mass, y = native(np.ones(3)), native([1.0, 2.0, 3.0])
    row_cell_areas(native(np.ones((3, 2))), y, native([0.0, 1.0]))
    cell_split(0.0, 1.0, y, mass, forecast, forecast, 0.5, forecast, forecast, 0.5)
    observed_fit(order, forecast, mass, forecast)
    for outcomes in (native(np.ones((2, 3)), np.bool_), native(np.ones((2, 3)), np.int64)):
        redrawn_mcbs(order, forecast, mass, outcomes, 1.0, 3.0)


#: The kernels that release the GIL: the luck line's redraws run them on the worker pool.
_POOLED_ROW_KERNELS = (
    _cell_square,
    _cell_gap,
    _compensated,
    row_cell_areas,
    cell_split,
    _push,
    pav_fit,
    observed_fit,
    redrawn_mcbs,
)

__all__ = ["cell_split", "native", "observed_fit", "redrawn_mcbs", "row_cell_areas"]
