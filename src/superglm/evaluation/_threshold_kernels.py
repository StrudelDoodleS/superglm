"""Compiled passes of :func:`superglm.crps_by_threshold`: the cell rule, the CORP split and
the count lattice (:func:`lattice_cdf`, a count law's distribution function at every whole number).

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
cross-multiplied totals, so counts compare exactly.

**The minority side.** ``sum m F e`` is read from the threshold's minority side: summed over
the events where at most half are expected (``sum m F <= sum m / 2``), else as ``sum m F``
less the sum over the non-events. A row of the majority side adds exactly 0, so a pass may skip
it, and the redraws' passes do (``unit_redrawn_mcbs`` for rows of one outcome each,
``count_redrawn_mcbs`` for rows of several): each gathers the sorted positions of the rows with
outcomes on the minority side, and ``_minority_fit`` hands the fit each stretch of majority
rows between them as one point of mean 0 or 1, since adjacent points of equal mean pool
without changing the fit (Henzi et al.'s Fact 2, the modified PAVA's run of equal responses),
and each tie run holding minority rows as one mixed point. Its points, block totals and sums
are ``pav_fit``'s, term for term, so the two give the same bits on the same outcomes, and its
cost is a gather per row plus the minority rows' work, which most thresholds of a wide grid
keep below a few per cent. The observed outcomes go through ``pav_fit`` and every redraw
through ``_minority_fit``, so outcomes no redraw can move give the same bits. Reusing a
neighbouring threshold's fit (their abridged PAVA, section 3.1) keeps only the blocks below the
lowest outcome that changed, under a fixed order; here the order moves wherever the laws cross,
and the outcomes a redraw changes between neighbouring thresholds are spread over every
forecast level, so each threshold is read afresh.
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
def whole_sum(sorted_forecast, sorted_mass):
    """``sum m F`` in sorted order by Sum2, as its sum and carry: the minority side's whole."""
    total = carry = 0.0
    for i in range(len(sorted_forecast)):
        total, carry = _compensated(total, carry, sorted_mass[i] * sorted_forecast[i])
    return total, carry


@njit(cache=True, nogil=True, inline="always")
def _cross(minor, carry, ones_minor, whole, whole_carry):
    """``sum m F e`` from the minority side's sum: itself, or the whole less it."""
    if ones_minor:
        return minor + carry
    return (whole - minor) + (whole_carry - carry)


@njit(cache=True, nogil=True)
def pav_fit(
    order, sorted_forecast, sorted_mass, outcome, ones_minor, whole, whole_carry, totals,
    weights, ends,
):  # fmt: skip
    """The CORP fit of ``outcome`` on the forecast: ``(sum m F e, sum T^2 / W, blocks)``.

    ``outcome`` holds each row's outcomes at or below the threshold, summed (``m e``), in
    input order; ``order`` sorts the forecast. ``sum m F e`` is read from the minority side
    ``ones_minor`` names, with ``whole`` and ``whole_carry`` from :func:`whole_sum`. The
    blocks' totals, weights and last sorted positions are left in the first ``blocks``
    entries of ``totals``, ``weights``, ``ends``.
    """
    count = len(order)
    top, last = -1, -1
    minor = minor_carry = total = weight = run = run_weight = 0.0
    for i in range(count):
        value = 1.0 * outcome[order[i]]  # a count, or a redraw's event as 0 or 1
        side = value if ones_minor else sorted_mass[i] - value
        minor, minor_carry = _compensated(minor, minor_carry, sorted_forecast[i] * side)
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
    cross = _cross(minor, minor_carry, ones_minor, whole, whole_carry)
    return cross, _fitted(totals, weights, top), top + 1


@njit(cache=True, nogil=True, inline="always")
def _fitted(totals, weights, top):
    """``sum T^2 / W`` over the blocks on the stack, by Sum2 in stack order."""
    fitted = fitted_carry = 0.0
    for block in range(top + 1):
        term = totals[block] * totals[block] / weights[block]
        fitted, fitted_carry = _compensated(fitted, fitted_carry, term)
    return fitted + fitted_carry


@njit(cache=True, nogil=True)
def observed_fit(order, sorted_forecast, sorted_mass, outcome, ones_minor, whole, whole_carry):
    """``pav_fit`` of the observed outcomes, and each row's recalibrated value in input order."""
    count = len(order)
    totals, weights = np.empty(count), np.empty(count)
    ends = np.empty(count, dtype=np.intp)
    cross, fitted, _ = pav_fit(
        order, sorted_forecast, sorted_mass, outcome, ones_minor, whole, whole_carry, totals,
        weights, ends,
    )  # fmt: skip
    recalibrated = np.empty(count)
    block, value = 0, totals[0] / weights[0]
    for i in range(count):
        if i > ends[block]:
            block += 1
            value = totals[block] / weights[block]
        recalibrated[order[i]] = value
    return cross, fitted, recalibrated


@njit(cache=True, nogil=True)
def tie_runs(sorted_forecast):
    """Each sorted position's tie run of equal forecasts, as its first and last position."""
    count = len(sorted_forecast)
    start = np.empty(count, dtype=np.intp)
    end = np.empty(count, dtype=np.intp)
    first = 0
    for i in range(1, count + 1):
        if i == count or sorted_forecast[i] != sorted_forecast[i - 1]:
            start[first:i] = first
            end[first:i] = i - 1
            first = i
    return start, end


@njit(cache=True, nogil=True)
def _minority_fit(
    found, side, held, sorted_forecast, start, end, cumulative, unit, ones_minor, whole,
    whole_carry, totals, weights,
):  # fmt: skip
    """``pav_fit``'s ``(sum m F e, sum T^2 / W)`` from the minority rows alone.

    ``found[:held]`` are the sorted positions of the rows with outcomes on the minority side,
    ``side`` their outcomes there (``m e``, or ``m - m e`` when the ones are the majority), and
    ``cumulative`` the sorted masses' running sum. The fit is handed, in sorted order, each
    stretch of majority rows between them as one point of mean 0 or 1 and each tie run holding
    minority rows as one point: ``pav_fit``'s runs with those of equal mean already joined, so
    its join tests, blocks and sums, and its bits. ``unit`` rows have mass and side 1.
    """
    count = len(sorted_forecast)
    majority = 0.0 if ones_minor else 1.0
    top = -1
    minor = minor_carry = total_events = weight = 0.0
    q = position = 0
    # Each step reads the next point; the step past the last row pushes the point formed.
    while position <= count:
        run_start = start[found[q]] if q < held else count
        if position == count:
            value = width = 0.0
            stop = count + 1
        elif run_start > position:
            if unit:
                width = float(run_start - position)
            else:
                width = cumulative[run_start] - cumulative[position]
            value, stop = majority * width, run_start
        else:
            run_end = end[run_start]
            moved = 0.0
            while q < held and found[q] <= run_end:
                share = 1.0 if unit else side[q]
                minor, minor_carry = _compensated(
                    minor, minor_carry, sorted_forecast[found[q]] * share
                )
                moved += share
                q += 1
            if unit:
                width = float(run_end + 1 - run_start)
            else:
                width = cumulative[run_end + 1] - cumulative[run_start]
            value = moved if ones_minor else width - moved
            stop = run_end + 1
        if position == count or value * weight != total_events * width:
            # _push written out: a helper handed the stack's arrays costs reference counts
            # at every call, and here a push can come at every other row.
            top += 1
            totals[top], weights[top] = total_events, weight
            while top > 0 and totals[top - 1] * weights[top] >= totals[top] * weights[top - 1]:
                totals[top - 1] += totals[top]
                weights[top - 1] += weights[top]
                top -= 1
            total_events = weight = 0.0
        total_events, weight = total_events + value, weight + width
        position = stop
    cross = _cross(minor, minor_carry, ones_minor, whole, whole_carry)
    return cross, _fitted(totals, weights, top)


@njit(cache=True, nogil=True)
def unit_redrawn_mcbs(
    order, sorted_forecast, start, end, events, ones_minor, whole, whole_carry, squares, total
):
    """Each redraw's MCB at one threshold for rows of one outcome each, from the minority rows.

    ``events`` holds one redraw's events per row of it, in input order; ``start`` and ``end``
    are :func:`tie_runs`. A gather in sorted order keeps the positions whose event is on the
    minority side, and :func:`_minority_fit` fits them. ``squares`` is ``sum m F^2`` and
    ``total`` is ``sum m``: the MCB of every redraw is formed as the observed one is.
    """
    count = len(order)
    totals, weights = np.empty(count), np.empty(count)
    found = np.empty(count, dtype=np.intp)
    none = np.empty(0)
    out = np.empty(events.shape[0])
    # One pass per redraw: a loop over redraws around a gather over rows.
    for r in range(events.shape[0]):
        seen = events[r]
        held = 0
        for i in range(count):
            found[held] = i
            held += seen[order[i]] == ones_minor
        cross, fitted = _minority_fit(
            found, none, held, sorted_forecast, start, end, none, True, ones_minor, whole,
            whole_carry, totals, weights,
        )  # fmt: skip
        out[r] = (squares - 2.0 * cross + fitted) / total
    return out


@njit(cache=True, nogil=True)
def count_redrawn_mcbs(
    order, sorted_forecast, sorted_mass, cumulative, start, end, hits, ones_minor, whole,
    whole_carry, squares, total,
):  # fmt: skip
    """``unit_redrawn_mcbs`` for rows of several outcomes: ``hits`` holds each redraw's count of
    each row's outcomes at or below the threshold, and a row is on the minority side when it
    has any there (or, the ones the majority, any above). ``cumulative`` is the sorted masses'
    running sum from 0."""
    count = len(order)
    totals, weights = np.empty(count), np.empty(count)
    found = np.empty(count, dtype=np.intp)
    side = np.empty(count)
    out = np.empty(hits.shape[0])
    # One pass per redraw: a loop over redraws around a gather over rows.
    for r in range(hits.shape[0]):
        drawn = hits[r]
        held = 0
        for i in range(count):
            below = 1.0 * drawn[order[i]]
            above = sorted_mass[i] - below
            found[held] = i
            side[held] = below if ones_minor else above
            held += (below > 0.0) if ones_minor else (above > 0.0)
        cross, fitted = _minority_fit(
            found, side, held, sorted_forecast, start, end, cumulative, False, ones_minor,
            whole, whole_carry, totals, weights,
        )  # fmt: skip
        out[r] = (squares - 2.0 * cross + fitted) / total
    return out


#: The count laws :func:`lattice_cdf` walks, by their mass ratio (:func:`_mass_ratio`).
POISSON, NEGATIVE_BINOMIAL, BINOMIAL = 0, 1, 2
#: Half the unit roundoff: a tail sum stops where what it leaves out is below this share of it.
_HALF_U = 2.0**-54
#: A tail sum reads at most this many masses past the range, beyond the range's own count.
_TAIL_TERMS = 64


@njit(cache=True, nogil=True, inline="always")
def _mass_ratio(law, k, first, second, third):
    """``P(C = k + 1) / P(C = k)``: Poisson of mean ``first``; NB2 of failure chance ``first``
    and size ``second``; binomial of ``third`` trials at chance ``first``, complement
    ``second``. Each takes at most three roundings (``k + 1`` and ``n - k`` are exact)."""
    if law == POISSON:
        return first / (k + 1.0)
    if law == NEGATIVE_BINOMIAL:
        return first * ((k + second) / (k + 1.0))
    return ((third - k) * first) / ((k + 1.0) * second)


@njit(cache=True, nogil=True, inline="always")
def _row_masses(mass, lo, hi, anchor, start, law, first, second, third):
    """``P(C = lo + o)`` into ``mass[o]`` for ``o`` up to ``hi - lo``: ``start`` at the anchor,
    then each ratio outward from it, so the masses fall away from the largest."""
    at = int(anchor - lo)
    mass[at] = start
    for o in range(at, int(hi - lo)):
        mass[o + 1] = mass[o] * _mass_ratio(law, lo + o, first, second, third)
    for o in range(at - 1, -1, -1):
        mass[o] = mass[o + 1] / _mass_ratio(law, lo + o, first, second, third)


@njit(cache=True, nogil=True, inline="always")
def _row_cdf(mass, cdf, last, below, above):
    """``P(C <= lo + o)`` into ``cdf[o]`` for ``o`` up to ``last``, from whichever tail is the
    smaller there: the lower sum ``below + mass[0] + ... + mass[o]``, or one less the upper
    ``above + mass[o + 1] + ... + mass[last]``, each a sum of nonnegative terms."""
    cdf[last] = above
    for o in range(last, 0, -1):
        cdf[o - 1] = cdf[o] + mass[o]
    lower = below
    for o in range(last + 1):
        lower += mass[o]
        cdf[o] = lower if lower <= cdf[o] else 1.0 - cdf[o]


@njit(cache=True, nogil=True, inline="always")
def _row_tail(last, hi, terms, law, first, second, third):
    """``P(C > hi)`` from ``last = P(C = hi)`` as Loader's tail sum ``last (r(hi) + r(hi)
    r(hi + 1) + ...)``, to where the rest is within ``u / 2`` of the sum, else NaN.

    Past a count ``K`` every ratio is at most ``rho = max(r(K), q)``: a Poisson's and a
    binomial's ratios fall, and an NB2's ``q (k + size) / (k + 1)`` moves monotonically to its
    failure chance ``q`` (``q`` is 0 for the other two). With ``rho < 1`` the masses past the
    last one summed, ``m``, add at most ``m rho / (1 - rho)``. Below the mode ``rho >= 1``,
    and a tail that falls too slowly takes more than ``terms`` masses: both give NaN, and the
    caller reads the special function.
    """
    limit = first if law == NEGATIVE_BINOMIAL else 0.0
    term, total, k = last, 0.0, hi
    for _ in range(terms):
        term *= _mass_ratio(law, k, first, second, third)
        total += term
        k += 1.0
        rho = max(_mass_ratio(law, k, first, second, third), limit)
        if rho < 1.0 and term * rho <= _HALF_U * (1.0 - rho) * total:
            return total
    return np.nan


@njit(cache=True, nogil=True, inline="always")
def _row_gather(out, counts, lo, hi, cdf):
    """Each grid count's ``P(C <= k)``: 0 below 0, 1 past ``hi`` (a binomial's last trial)."""
    for j in range(len(counts)):
        k = counts[j]
        out[j] = 0.0 if k < 0.0 else (1.0 if k > hi else cdf[int(k - lo)])


@njit(cache=True, nogil=True)
def lattice_cdf(counts, lo, hi, anchor, anchor_mass, below, above, law, first, second, third):
    """``P(C <= k)`` at every row's grid counts ``counts[i]`` (nondecreasing), from one pass
    over its whole numbers ``lo[i]`` to ``hi[i]``, and whether each row's upper end was found.

    A count law's masses follow ``P(k + 1) = P(k) r(k)``. Started at ``anchor[i]`` (the mode
    held inside the range) from its mass ``anchor_mass[i]``, read in Loader's form, they fall
    away on both sides, so none overflows and the largest keeps its digits (Fox and Glynn
    1988, *Commun. ACM* 31(4)). The distribution function is then a sum of nonnegative
    terms from either end: ``below[i] = P(C <= lo - 1)`` plus the masses up to ``k`` for the
    lower tail, and ``P(C > hi)`` plus the masses above ``k`` for the upper one, each read
    where it is the smaller, as an incomplete gamma ratio is read from the smaller of ``P``
    and ``Q`` and stepped by ``Q(a + 1, x) = Q(a, x) + x^a e^-x / Gamma(a + 1)`` (Gil, Segura
    and Temme 2012, *SIAM J. Sci. Comput.* 34(6), eqs. 1.6 and 2.8). ``P(C > hi)`` is
    ``above[i]``, or where that is NaN Loader's (2000) tail sum of the masses past ``hi``
    (:func:`_row_tail`); a row whose sum does not settle is left unfound for the caller.

    **Rounding.** Each ratio takes at most three roundings and its product one, so a mass
    ``d`` counts from the anchor is within ``gamma_{4d}`` of the anchor's mass times the
    ratios' product, and a tail summed over ``m`` terms adds ``gamma_m``. With ``e_m`` the log
    mass's absolute error, which ``exp`` carries as a relative one, and ``e_d`` the special
    functions' relative error, the walk's ``F`` is within ``(e_m + e_d + gamma_{5D+1}) min(F,
    1 - F)`` of the law's, ``D = hi - lo``, plus ``u`` where it is read as ``1 - S``, ``e_d``
    only where an end is read by a special function; one threshold's reading is within ``e_d
    F``.
    """
    rows, points = counts.shape
    out = np.empty((rows, points))
    found = np.ones(rows, dtype=np.bool_)
    width = int(np.max(hi - lo)) + 1 if rows else 1
    mass, cdf = np.empty(width), np.empty(width)
    for i in range(rows):
        last = int(hi[i] - lo[i])
        _row_masses(
            mass, lo[i], hi[i], anchor[i], anchor_mass[i], law, first[i], second[i], third[i]
        )
        end = above[i]
        if np.isnan(end):
            terms = _TAIL_TERMS + last
            end = _row_tail(mass[last], hi[i], terms, law, first[i], second[i], third[i])
        found[i] = not np.isnan(end)
        _row_cdf(mass, cdf, last, below[i], end)
        _row_gather(out[i], counts[i], lo[i], hi[i], cdf)
    return out, found


def _warmup_threshold_kernels() -> None:
    """Compile the kernels for the operands ``crps_by_threshold`` passes."""
    forecast = native([0.25, 0.5, 0.5])
    order = native(np.argsort(forecast), np.intp)
    mass, y = native(np.ones(3)), native([1.0, 2.0, 3.0])
    row_cell_areas(native(np.ones((3, 2))), y, native([0.0, 1.0]))
    cell_split(0.0, 1.0, y, mass, forecast, forecast, 0.5, forecast, forecast, 0.5)
    whole, carry = whole_sum(forecast, mass)
    start, end = tie_runs(forecast)
    observed_fit(order, forecast, mass, forecast, True, whole, carry)
    events = native(np.ones((2, 3)), np.bool_)
    cumulative = native([0.0, 1.0, 2.0, 3.0])
    hits = native(np.ones((2, 3)), np.int64)
    for ones_minor in (True, False):
        unit_redrawn_mcbs(order, forecast, start, end, events, ones_minor, whole, carry, 1.0, 3.0)
        count_redrawn_mcbs(
            order, forecast, mass, cumulative, start, end, hits, ones_minor, whole, carry, 1.0,
            3.0,
        )  # fmt: skip
    one = native(np.ones(1))
    for law in (POISSON, NEGATIVE_BINOMIAL, BINOMIAL):
        for above in (0.5, np.nan):
            lattice_cdf(
                native([[0.0, 1.0]]), native([0.0]), native([1.0]), native([0.0]), one,
                native([0.0]), native([above]), law, native([0.5]), native([0.5]),
                native([2.0]),
            )  # fmt: skip


#: The kernels that release the GIL: the luck line's redraws run them on the worker pool.
_POOLED_ROW_KERNELS = (
    _cell_square,
    _cell_gap,
    _compensated,
    row_cell_areas,
    cell_split,
    _push,
    whole_sum,
    _cross,
    pav_fit,
    _fitted,
    observed_fit,
    tie_runs,
    _minority_fit,
    unit_redrawn_mcbs,
    count_redrawn_mcbs,
    _mass_ratio,
    _row_masses,
    _row_cdf,
    _row_gather,
    _row_tail,
    lattice_cdf,
)

__all__ = [
    "BINOMIAL",
    "NEGATIVE_BINOMIAL",
    "POISSON",
    "cell_split",
    "native",
    "count_redrawn_mcbs",
    "lattice_cdf",
    "observed_fit",
    "row_cell_areas",
    "tie_runs",
    "unit_redrawn_mcbs",
    "whole_sum",
]
