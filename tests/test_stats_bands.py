"""Simultaneous bands: the equal-local-levels Q-Q band, the Bonferroni binomial band and the
null bands of a normal sample's moments."""

import contextlib
import math
from fractions import Fraction
from math import comb

import numpy as np
import pytest
from scipy import optimize, special, stats

import superglm.stats.bands as bands
from superglm.stats.bands import (
    band_at_level,
    binomial_cell_level,
    bonferroni_binomial_band,
    equal_local_levels_band,
    monte_carlo_level,
    normal_moment_bands,
    normal_moment_levels,
    order_statistic_level,
)
from tests._beta_tail_oracle import log_beta_tail, mp
from tests._oracle_store import read_or_run


def _escape_rate(lower, upper, n, sims, seed):
    """Share of `sims` uniform samples whose order statistics leave the band anywhere."""
    rng = np.random.default_rng(seed)
    u = np.sort(rng.uniform(size=(sims, n)), axis=1)
    return float(np.mean(np.any((u < lower) | (u > upper), axis=1)))


@pytest.mark.parametrize("n", [20, 50, 331, 2000])
def test_the_band_holds_for_every_point_at_once_at_its_level(n):
    band = equal_local_levels_band(n, alpha=0.05)
    assert 0.035 <= _escape_rate(band.lower, band.upper, n, 4000, seed=n + 7) <= 0.065


def test_a_pointwise_local_level_breaks_the_global_level(monkeypatch):
    """Mutation check: the local level, not the Beta quantiles, sets the global level."""
    bands._stored_band.cache_clear()
    monkeypatch.setattr(bands, "_local_level", lambda n, alpha: alpha)
    try:
        band = bands.equal_local_levels_band(2000, alpha=0.05)
        assert _escape_rate(band.lower, band.upper, 2000, 2000, seed=3) > 0.5
    finally:
        bands._stored_band.cache_clear()


def _steck_inside(lower, upper):
    """``P(lower_i < U_(i) < upper_i for every i)`` for ``n`` iid uniforms, in mpmath.

    Steck (1971), *Ann. Math. Statist.* 42(1), 1-11, as Theorem I of Pitman (1972), *Bull.
    Austral. Math. Soc.* 7, 227-232, states it: ``n! det[(v_i - u_j)_+^(j-i+1) / (j-i+1)!]``,
    entries with ``i > j + 1`` zero. That matrix is upper Hessenberg with ones below the
    diagonal, so its leading minors satisfy ``D_k = sum_i (-1)^(k-i) m_ik D_(i-1)``. The
    alternating sum cancels, so it runs at 60 digits, which agree with 120 to 1e-34 at n = 249.
    """
    mpmath = pytest.importorskip("mpmath")
    with mpmath.workdps(60):
        u = [mpmath.mpf(float(x)) for x in lower]
        v = [mpmath.mpf(float(x)) for x in upper]
        n = len(u)
        factorial = [mpmath.factorial(k) for k in range(n + 1)]
        minors = [mpmath.mpf(1)]
        for k in range(n):
            total = mpmath.mpf(0)
            for i in range(k + 1):
                gap = v[i] - u[k]
                if gap > 0:
                    term = gap ** (k - i + 1) / factorial[k - i + 1] * minors[i]
                    total += term if (k - i) % 2 == 0 else -term
            minors.append(total)
        return float(factorial[n] * minors[n])


@pytest.mark.parametrize("alpha", [0.1, 0.05, 0.01])
@pytest.mark.parametrize("n", [2, 5, 20, 99, 249])
def test_the_searched_local_level_gives_exactly_the_global_level(n, alpha):
    """Below the asymptotic cutover the band's global level is alpha, by an independent formula.

    The search stops with ``eta`` known to a relative 1e-9 and the recursion behind it rounds
    to about 1e-13 per bound. Measured, the level is within 3e-10 of alpha relative at every
    ``n`` from 2 to 249; the test allows the module's promised 1e-7. Mutation checks: a search
    stopped at a relative 1e-3, or a recursion that skips the last bound, fails it, as does
    the Monte Carlo calibration this search replaced (4.65% at n = 2).
    """
    band = equal_local_levels_band(n, alpha=alpha)
    level = 1.0 - _steck_inside(band.lower, band.upper)
    assert abs(level - alpha) <= 1e-7 * alpha


def test_each_bound_is_its_order_statistics_beta_quantile():
    n = 331
    band = equal_local_levels_band(n)
    i = np.arange(1, n + 1)
    np.testing.assert_allclose(
        band.lower, stats.beta.ppf(band.local_level / 2, i, n + 1 - i), rtol=1e-12
    )
    np.testing.assert_allclose(
        band.upper, stats.beta.isf(band.local_level / 2, i, n + 1 - i), rtol=1e-12
    )
    np.testing.assert_allclose(band.lower, 1 - band.upper[::-1], rtol=0, atol=8 * 2.0**-53)
    assert np.all((band.lower < band.median) & (band.median < band.upper))


def test_one_point_is_tested_at_the_global_level():
    band = equal_local_levels_band(1, alpha=0.05)
    assert band.local_level == 0.05
    np.testing.assert_allclose([band.lower[0], band.upper[0]], [0.025, 0.975], rtol=1e-14)


def test_the_band_is_the_same_on_every_call():
    a, b = equal_local_levels_band(57), equal_local_levels_band(57)
    np.testing.assert_array_equal(a.lower, b.lower)
    assert not a.lower.flags.writeable


@pytest.mark.parametrize("bad", [0, -3])
def test_a_band_needs_a_point(bad):
    with pytest.raises(ValueError, match="at least one"):
        equal_local_levels_band(bad)


def test_alpha_is_one_the_published_levels_cover():
    with pytest.raises(ValueError, match="0.01, 0.05 or 0.1"):
        equal_local_levels_band(500, alpha=0.2)


def test_the_binomial_band_cuts_each_tail_at_alpha_over_2m():
    lower, upper = bonferroni_binomial_band([40, 40], [0.05, 0.5], alpha=0.05)
    for trials, p, lo, hi in zip([40, 40], [Fraction(1, 20), Fraction(1, 2)], lower, upper):
        cdf = lambda k: sum(comb(trials, j) * p**j * (1 - p) ** (trials - j) for j in range(k + 1))  # noqa: E731
        cut = Fraction(1, 80)  # alpha / (2 m), m = 2 cells
        assert cdf(int(lo) - 1) < cut <= cdf(int(lo))  # P(X < lo) < cut
        assert 1 - cdf(int(hi)) <= cut < 1 - cdf(int(hi) - 1)  # P(X > hi) <= cut


def test_each_binomial_bound_is_decided_by_its_own_tail():
    """A bound meets ``P(X < lower) < cut <= P(X <= lower)`` and ``P(X > upper) <= cut <
    P(X > upper - 1)``, read from ``binom.cdf`` and ``binom.sf`` and compared exactly with
    ``cut = alpha / 2`` for one cell. Here ``P(X > 0) = p`` lies one rounding above the cut.

    Mutation check: bounds from ``binom.ppf(cut)`` and ``binom.isf(cut)`` fail it.
    """
    trials, p, alpha = 1, 0.025000000000000005, 0.05
    (lower,), (upper,) = bonferroni_binomial_band([trials], [p], alpha=alpha)
    cut = Fraction(alpha) / 2
    lo, hi = int(lower), int(upper)
    cdf = lambda k: Fraction(float(stats.binom.cdf(k, trials, p)))  # noqa: E731
    sf = lambda k: Fraction(float(stats.binom.sf(k, trials, p)))  # noqa: E731
    assert 0 <= lo <= hi <= trials
    assert cdf(lo - 1) < cut <= cdf(lo)
    assert sf(hi) <= cut < sf(hi - 1)


@pytest.mark.parametrize("alpha", [1e-13, 1e-20, 5e-324, 0.0, 1.0])
def test_the_binomial_band_refuses_a_level_outside_its_range(alpha):
    """Mutation check: without the lower limit, 1e-13, 1e-20 and 5e-324 are accepted."""
    with pytest.raises(ValueError, match="at least 1e-12 and below 1"):
        bonferroni_binomial_band([40], [0.5], alpha=alpha)


def test_the_bisection_ends_within_one_step_per_bit_of_the_trials():
    """At ``low = 2**53 - 5``, ``high = 2**53 - 4`` a float midpoint rounds to ``high``.

    Mutation check: the float midpoint ``floor((low + high) / 2)`` never moves there; the
    counting predicate stops it at 64 steps instead of letting it loop.
    """
    trials = np.array([2.0**53 - 4])
    steps = []

    def holds(k):
        steps.append(k)
        if len(steps) > 64:
            raise RuntimeError("the bisection did not end in 64 steps")
        return k >= trials

    assert bands._least_count(trials, holds)[0] == trials[0]
    assert len(steps) <= 54
    lower, upper = bonferroni_binomial_band(2**53 - 4, 1.0)
    assert (float(lower), float(upper)) == (2.0**53 - 4, 2.0**53 - 4)


def test_an_input_the_band_refuses_is_refused_after_a_valid_call_too():
    """Mutation check: validating inside the cached function lets ``2.0`` reach the cached ``2``."""
    equal_local_levels_band(2, alpha=0.05)
    with pytest.raises(TypeError):
        equal_local_levels_band(2.0, alpha=0.05)
    with pytest.raises(ValueError, match="0.01, 0.05 or 0.1"):
        equal_local_levels_band(2, alpha=0.2)


def test_equal_inputs_share_one_cached_band(monkeypatch):
    """``61``, ``np.int64(61)`` and the default ``alpha`` given or not compute one band.

    Mutation check: caching on the arguments as given, as the first version did, computes it
    three times. No other test asks for 61 points, so its entry starts cold.
    """
    calls = []
    level = bands._local_level
    monkeypatch.setattr(bands, "_local_level", lambda n, alpha: calls.append(n) or level(n, alpha))
    forms = [(61, {}), (np.int64(61), {}), (61, {"alpha": 0.05}), (61, {"alpha": np.float64(0.05)})]
    first, *others = [equal_local_levels_band(n, **keywords) for n, keywords in forms]
    assert calls == [61]
    for other in others:
        np.testing.assert_array_equal(other.lower, first.lower)


def test_changing_a_returned_band_leaves_later_calls_intact():
    """Mutation check: handing every caller the cached arrays lets the write below through."""
    first = equal_local_levels_band(64)
    pristine = first.lower.copy()
    with contextlib.suppress(ValueError, AttributeError):
        first.lower.setflags(write=True)
    with contextlib.suppress(ValueError, AttributeError):
        first.lower.base.setflags(write=True)
    with contextlib.suppress(ValueError):
        first.lower[0] = 0.99
    later = equal_local_levels_band(64)
    np.testing.assert_array_equal(later.lower, pristine)
    assert later.lower is not first.lower
    with pytest.raises(ValueError):
        later.upper.setflags(write=True)


def test_a_band_at_a_given_level_is_the_beta_quantiles_at_that_level():
    n, eta = 331, 0.003
    band = band_at_level(n, eta, alpha=0.05)
    i = np.arange(1, n + 1)
    np.testing.assert_allclose(band.lower, stats.beta.ppf(eta / 2, i, n + 1 - i), rtol=1e-12)
    np.testing.assert_allclose(band.upper, stats.beta.ppf(1 - eta / 2, i, n + 1 - i), rtol=1e-11)
    np.testing.assert_allclose(band.median, stats.beta.ppf(0.5, i, n + 1 - i), rtol=1e-12)
    assert (band.local_level, band.alpha) == (eta, 0.05)


@pytest.mark.parametrize("n", [1, 5, 331])
def test_a_band_at_the_known_level_is_the_equal_local_levels_band(n):
    known = equal_local_levels_band(n)
    band = band_at_level(n, known.local_level)
    for name in ("lower", "upper", "median"):
        np.testing.assert_array_equal(getattr(band, name), getattr(known, name))
    assert band.local_level == known.local_level and band.alpha == known.alpha


def _exact_order_statistic_level(u):
    """Every point's two-sided Beta tail, read from SciPy's Beta law."""
    n = len(u)
    i = np.arange(1, n + 1)
    tails = 2 * np.minimum(stats.beta.cdf(u, i, n + 1 - i), stats.beta.sf(u, i, n + 1 - i))
    return float(tails.min()), int(tails.argmin())


@pytest.mark.parametrize("n", [1, 7, 250, 3000])
def test_the_order_statistic_level_is_the_least_tail_over_every_point(n):
    for seed in range(3):
        u = np.sort(np.random.default_rng(100 * n + seed).uniform(size=n))
        assert order_statistic_level(u) == pytest.approx(
            _exact_order_statistic_level(u)[0], rel=1e-12
        )


def _skewed_bump(n=2000, centre=1350, width=250, height=3.05):
    """Sorted values that sit ``height`` standard deviations above each mean on a flat-topped bump.

    Above the middle each order statistic's law is skewed left, so its upper tail is shorter
    than a normal one: the least tail sits on the bump's far side, where ``|z|`` is a little
    below the bump's top, and away from both ends.
    """
    i = np.arange(1, n + 1.0)
    mean = i / (n + 1)
    sd = np.sqrt(i * (n + 1 - i) / ((n + 1) ** 2 * (n + 2)))
    z = height * np.exp(-0.5 * ((i - centre) / width) ** 4)
    return mean + z * sd, np.abs(z)


def test_the_order_statistic_level_finds_a_least_tail_that_no_normal_screen_ranks_first():
    """Mutation check: a screen of the 64 lowest, the 64 highest and the 64 largest ``|z|``
    in between misses this sample's least tail, and fails here.
    """
    u, absz = _skewed_bump()
    assert np.all(np.diff(u) > 0)
    level, where = _exact_order_statistic_level(u)
    middle = np.arange(64, len(u) - 64)
    largest = middle[np.argsort(-absz[middle])[:64]]
    assert 64 <= where < len(u) - 64 and where not in largest
    assert order_statistic_level(u) == pytest.approx(level, rel=1e-12)


def test_the_batched_levels_are_exact_up_to_the_rank_they_resolve():
    """The ``resolve`` smallest levels are the direct ones to the bit; any other is at most its
    own level and above every exact one, so the ``resolve``-th smallest is exact."""
    rng = np.random.default_rng(5)
    u = np.sort(rng.uniform(size=(40, 600)) ** rng.uniform(0.9, 1.1, size=(40, 1)), axis=1)
    exact = np.array([_exact_order_statistic_level(row)[0] for row in u])
    levels = bands._order_statistic_levels(u, resolve=5)
    order = np.argsort(exact)
    np.testing.assert_array_equal(levels[order[:5]], exact[order[:5]])
    assert np.all(levels <= exact) and np.all(levels[order[5:]] > exact[order[4]])


def _direct_levels(rows):
    """Each row's least two-sided tail, every point read from SciPy's Beta law."""
    return np.array([_exact_order_statistic_level(row)[0] for row in rows])


def test_replicates_past_the_screening_block_read_as_one_block_does(monkeypatch):
    """Twenty replicates, the three with the least levels in the last, ragged block of 16.

    Every level is the one-block result to the bit, the three least are the direct Beta tails,
    and the tails are read at the same points. Mutation check: a screen or a final pass that
    drops the replicates after its first block fails it.
    """
    rng = np.random.default_rng(13)
    u = np.sort(rng.uniform(size=(20, 300)) ** rng.uniform(0.9, 1.1, size=(20, 1)), axis=1)
    order = np.argsort(-_direct_levels(u))
    u, direct = u[order], _direct_levels(u)[order]
    assert len(u) > bands._SCREEN_BLOCK
    read = []
    tails = bands._beta_tail_levels

    def spy(values, i, n):
        read.append(np.ravel(values))
        return tails(values, i, n)

    monkeypatch.setattr(bands, "_beta_tail_levels", spy)
    levels = bands._order_statistic_levels(u, resolve=3)
    blocked, read[:] = np.sort(np.concatenate(read)), []
    monkeypatch.setattr(bands, "_SCREEN_BLOCK", len(u))
    np.testing.assert_array_equal(levels, bands._order_statistic_levels(u, resolve=3))
    np.testing.assert_array_equal(blocked, np.sort(np.concatenate(read)))
    np.testing.assert_array_equal(levels[-3:], direct[-3:])


@pytest.mark.parametrize("replicates", [19, 99])
def test_the_monte_carlo_level_of_order_statistics_is_the_direct_level_at_barnards_rank(
    replicates,
):
    """Each row one replicate: the level is Barnard's rank of the direct levels, to the bit.

    Mutation check: a screen that resolves only the least level reads the 5th of 99 from a
    floor and fails it.
    """
    rng = np.random.default_rng(7)
    spread = rng.uniform(0.9, 1.1, size=(replicates, 1))
    u = np.sort(rng.uniform(size=(replicates, 300)) ** spread, axis=1)
    level = bands._monte_carlo_order_statistic_level(u, alpha=0.05)
    assert level == monte_carlo_level(_direct_levels(u), alpha=0.05)


@pytest.mark.parametrize(("n", "ratio"), [(12, 10.0), (20, 20.0)])
def test_a_least_tail_beside_a_band_edge_float64_cannot_place_is_read(n, ratio):
    """Next to 1 the band's edge rounds onto a sample value whose tail is far below the target.

    Row A is ``n`` copies of the float below 1, row B ``n`` copies of a small value whose least
    tail is ``ratio`` times A's, so B's level is the target and A's least tail lies on the
    band's rounded upper edge. Both levels are the direct ones, so A ranks first, and A's
    single-row level is its direct one, not the float above it. At ``n = 20`` both levels are
    subnormal, at ``n = 12`` normal. Mutation check: trusting every band edge, as SciPy rounds
    it, ranks B first and returns the float above A's level.
    """
    top = np.full(n, np.nextafter(1.0, 0.0))
    small = np.full(n, (ratio * _exact_order_statistic_level(top)[0] / 2.0) ** (1.0 / n))
    rows = np.stack([top, small])
    direct = _direct_levels(rows)
    assert direct[1] / direct[0] == pytest.approx(ratio, rel=1e-3)
    levels = bands._order_statistic_levels(rows, resolve=2)
    np.testing.assert_array_equal(levels, direct)
    assert list(np.argsort(levels)) == [0, 1]
    assert order_statistic_level(top) == direct[0]


def test_a_screening_target_of_zero_reads_every_row():
    """Two rows at level zero make the target zero, where the band holds every value.

    Every row's level is then its direct one, the positive ones included, across a ragged
    second block of rows. Mutation checks: filling the rows the band does not resolve with the
    target, zero, or reading only the first block, fails it.
    """
    rng = np.random.default_rng(11)
    positive = np.sort(rng.uniform(size=(17, 40)), axis=1)
    rows = np.concatenate([np.zeros((2, 40)), positive])
    direct = _direct_levels(rows)
    assert np.all(direct[:2] == 0.0) and np.all(direct[2:] > 0.0)
    np.testing.assert_array_equal(bands._order_statistic_levels(rows, resolve=2), direct)


def test_an_unsorted_sample_has_no_order_statistic_level():
    with pytest.raises(ValueError, match="ascending"):
        order_statistic_level([0.4, 0.2])


def test_the_monte_carlo_level_is_barnards_rank():
    """Barnard (1963): at 99 replicates and 5% the 5th smallest, or the 5th largest."""
    values = np.random.default_rng(3).permutation(99).astype(np.float64)
    assert monte_carlo_level(values, alpha=0.05) == 4.0
    assert monte_carlo_level(values, alpha=0.05, larger_is_extreme=True) == 94.0
    assert monte_carlo_level(values[:19], alpha=0.05) == np.min(values[:19])


def test_too_few_replicates_have_no_monte_carlo_level():
    with pytest.raises(ValueError, match="at least 19"):
        monte_carlo_level(np.arange(18.0), alpha=0.05)


def test_the_monte_carlo_level_reads_both_ends_of_its_alpha_range():
    """At 0.5 the rank is the 50th of 99; at 1e-12 it needs about 10**12 replicates."""
    values = np.random.default_rng(3).permutation(99).astype(np.float64)
    assert monte_carlo_level(values, alpha=0.5) == 49.0
    assert monte_carlo_level(values, alpha=0.5, larger_is_extreme=True) == 49.0
    with pytest.raises(ValueError, match="needs at least 999999999999 replicates; got 99"):
        monte_carlo_level(values, alpha=1e-12)


@pytest.mark.parametrize(
    "alpha",
    [np.nextafter(1e-12, 0.0), np.nextafter(0.5, 1.0), 5e-324, np.nextafter(1.0, 0.0), np.nan],
)
def test_an_alpha_outside_its_range_has_no_monte_carlo_level(alpha):
    """Mutation check: without the range, the float below 1 reads past the last replicate and
    the least subnormal overflows the replicate count it reports."""
    with pytest.raises(ValueError, match=r"alpha must lie in \[1e-12, 0\.5\]"):
        monte_carlo_level(np.arange(99.0), alpha=alpha)


@pytest.mark.parametrize("trials", [1, 2, 5, 12])
@pytest.mark.parametrize("p", [0.05, 0.3, 0.5])
def test_a_count_is_inside_the_band_at_a_cut_exactly_when_its_level_reaches_the_cut(trials, p):
    """At ``cut=c`` the band holds every count whose two tails are each at least ``c``.

    The cuts include every count's own level, where the two sides of the comparison are equal.
    Mutation check: an upper bound decided by ``P(X > upper) <= c``, as the Bonferroni band's
    is, puts a count whose upper tail equals the cut outside and fails it.
    """
    counts = np.arange(trials + 1)
    levels = [binomial_cell_level([k], [trials], [p]) for k in counts]
    for cut in [*levels, 1e-6, 0.01, 0.2]:
        (lower,), (upper,) = bonferroni_binomial_band([trials], [p], cut=cut)
        inside = (counts >= lower) & (counts <= upper)
        np.testing.assert_array_equal(inside, np.asarray(levels) >= cut)


def test_the_cell_level_is_the_least_one_sided_tail_over_cells():
    counts, trials, p = [3, 0, 7], [10, 10, 10], [0.2, 0.2, 0.5]
    tails = [
        min(stats.binom.cdf(k, n, q), stats.binom.sf(k - 1, n, q))
        for k, n, q in zip(counts, trials, p, strict=True)
    ]
    assert binomial_cell_level(counts, trials, p) == min(tails)


@pytest.mark.parametrize(("trials", "probability"), [(2.5, 0.3), (3, 1.1)])
def test_the_cell_level_refuses_the_laws_the_band_refuses(trials, probability):
    """Fractional trials and a probability above 1 have no binomial law, so no level.

    Each refusal names the function called, and says the same after the name.
    """
    with pytest.raises(ValueError, match="^bonferroni_binomial_band: ") as band:
        bonferroni_binomial_band(trials, probability)
    with pytest.raises(ValueError, match="^binomial_cell_level: ") as cell:
        binomial_cell_level(1, trials, probability)
    assert str(cell.value).split(": ", 1)[1] == str(band.value).split(": ", 1)[1]


_U = 2.0**-53
#: Log tails each side of float64's least normal and least subnormal numbers, a normal one and
#: one far below both.
_LOG_TAILS = (
    -700.0,
    math.log(np.finfo(np.float64).tiny) + 0.1,
    math.log(np.finfo(np.float64).tiny) - 0.1,
    math.log(np.nextafter(0.0, 1.0)) + 0.1,
    math.log(np.nextafter(0.0, 1.0)) - 0.1,
    -5000.0,
)


def _log_tail_bound(a, b, log_x, log_y, log_tail):
    """The log prefix's rounding: a few ``u`` times its terms, ``betaln``'s and the tail's own."""
    terms = a * max(1.0, abs(log_x)) + b * abs(log_y) + (a + b) * math.log(a + b) + abs(log_tail)
    return 8.0 * _U * terms


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (1, 1),
        (2, 3),
        (3, 50),
        (50, 3),
        (40, 40),
        (1, 1000),
        (1000, 1),
        (1000, 9000),
        (5000, 5001),
        (20000, 80001),
    ],
)
def test_each_tail_reads_its_log_below_float64s_range_as_an_oracle_does(a, b):
    """The ``a``-th of ``n = a + b - 1`` order statistics at its two band edges, for log tails
    each side of float64's least normal and least subnormal numbers, against a 60-digit sum.

    The lower edge solves ``I_x(a, b) = p``, the upper ``I_x(b, a) = p`` with ``x = 1 - u``.
    Each edge's own tail, read at ``exp(t)`` to 60 digits, checks the inverse. The continued
    fraction is read at the float ``x`` the edge rounds to. Below the least normal float, where
    SciPy returns 0 or a subnormal, ``_log_beta_tail_levels`` is read at the float ``u`` of the
    edge, from its own side of the mean. Mutation checks: dropping the fraction (``F = 1``),
    reading the deep tail on the other side of the mean, or stopping Newton after one step, each
    fails it.
    """
    n = a + b - 1
    i = np.array([float(a)])
    for log_tail in _LOG_TAILS:
        # Build all ranks once per size to catch index overflow; other large-n tails need only two.
        log_level = log_tail + math.log(2.0)
        if n <= 100 or log_tail == _LOG_TAILS[0]:
            log_lower = bands._log_band_lower(n, log_level)
            t_low, t_high = log_lower[a - 1], log_lower[n - a]
        else:
            t_low, t_high = bands._log_beta_quantile(
                np.array([float(a), float(b)]),
                np.array([float(b), float(a)]),
                log_level - math.log(2.0),
            )
        for (p, q), t, upper in (
            ((a, b), t_low, False),
            ((b, a), t_high, True),
        ):
            bound = _log_tail_bound(p, q, t, math.log(-math.expm1(t)), log_tail)
            with mp.workdps(60):
                edge = mp.exp(mp.mpf(t))
            assert abs(log_beta_tail(p, q, edge) - log_tail) <= bound, (log_tail, upper)
            x = math.exp(t)
            if x == 0.0:
                continue
            one = np.ones(1)
            got = bands._log_fraction(
                p * one, q * one, x * one, (1.0 - x) * one, math.log(x) * one, math.log1p(-x) * one
            )[0][0]
            assert abs(got - log_beta_tail(p, q, mp.mpf(x))) <= bound, (log_tail, upper, got)
            u = -math.expm1(t) if upper else x
            if log_tail >= math.log(np.finfo(np.float64).tiny) or not 0.0 < u < 1.0:
                continue
            with mp.workdps(60):
                read_at = 1 - mp.mpf(u) if upper else mp.mpf(u)
            got = bands._log_beta_tail_levels(np.array([u]), i, n)[0] - math.log(2.0)
            assert abs(got - log_beta_tail(p, q, read_at)) <= bound, (log_tail, upper, got)


@pytest.mark.parametrize(
    ("count", "trials", "p", "side"),
    [
        (2000, 10_000, 0.5, "at_most"),
        (8000, 10_000, 0.5, "at_least"),
        (3, 1000, 0.6, "at_most"),
        (900, 1000, 0.3, "at_least"),
        (0, 20_000, 0.1, "at_most"),
        (20_000, 20_000, 0.1, "at_least"),
    ],
)
def test_a_cell_level_reads_its_log_below_float64s_range_as_an_oracle_does(count, trials, p, side):
    """``P(X <= k) = I_{1-p}(n - k, k + 1)`` and ``P(X >= k) = I_p(k, n - k + 1)``, each below
    float64's range, against a 60-digit sum. SciPy's tail is 0 at each. Mutation check: the
    fraction read on the wrong side's parameters fails it."""
    assert binomial_cell_level([count], [trials], [p]) == 0.0
    if side == "at_most":
        want = log_beta_tail(trials - count, count + 1, 1 - mp.mpf(p))
        terms = (trials - count, count + 1, math.log1p(-p), math.log(p))
    else:
        want = log_beta_tail(count, trials - count + 1, mp.mpf(p))
        terms = (count, trials - count + 1, math.log(p), math.log1p(-p))
    got = binomial_cell_level([count], [trials], [p], log=True)
    assert abs(got - want) <= _log_tail_bound(*terms, want), (got, want)


@pytest.mark.parametrize(
    ("count", "trials", "p", "side"),
    [
        (88, 100, 0.00023511506920747736, "at_least"),
        (30, 40, 3.6456898361820964e-11, "at_least"),
        (170, 200, 0.012603550518499661, "at_least"),
        (970, 1000, 0.48270031068723546, "at_least"),
        (30, 60, 8.734940878962786e-12, "at_least"),
        (20, 200, 0.9836854398072006, "at_most"),
        (38, 1000, 0.5198716943653137, "at_most"),
        (5, 500, 0.7830553682926431, "at_most"),
    ],
)
def test_a_normal_tail_scipy_sums_from_a_subnormal_term_is_read_as_an_oracle_does(
    count, trials, p, side
):
    """Tails within 40 counts of the trials or of none, whose binomial sum SciPy starts from a
    term with subnormal powers ``x^(a+1) y^(b-2)``: normal tails it reads up to 0.8 off in log
    (the first, at ``e^-700``, 11% off), and below them the underflowed tails past
    ``e^-712``. Each level, with and without ``log``, against a 60-digit sum, and the band at a
    cut 0.05 either side of it. Mutation checks: SciPy's tail wherever it is normal fails each
    normal case, the first band's upper bound reading 87; dropping ``y^(b-2)`` from the
    subnormal product fails the fourth and seventh.
    """
    if side == "at_most":
        want = log_beta_tail(trials - count, count + 1, 1 - mp.mpf(p))
        terms = (trials - count, count + 1, math.log1p(-p), math.log(p))
    else:
        want = log_beta_tail(count, trials - count + 1, mp.mpf(p))
        terms = (count, trials - count + 1, math.log(p), math.log1p(-p))
    bound = _log_tail_bound(*terms, want)
    got = binomial_cell_level([count], [trials], [p], log=True)
    assert abs(got - want) <= bound, (got, want)
    if want >= math.log(2.0 * np.finfo(np.float64).tiny):
        got = math.log(binomial_cell_level([count], [trials], [p]))
        assert abs(got - want) <= bound, (got, want)
    for cut, inside in ((want - 0.05, True), (want + 0.05, False)):
        (lower,), (upper,) = bonferroni_binomial_band([trials], [p], cut=cut, log=True)
        assert bool(lower <= count <= upper) == inside, (cut, lower, upper)


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_an_order_statistic_scipy_sums_from_a_subnormal_term_is_read_as_an_oracle_does(
    side, monkeypatch
):
    """The 30th of 40 order statistics, with the 29 below it, at ``u = 3.6e-11``, where
    ``I_u(30, 11)`` is ``e^-700.5`` and SciPy reads it 0.64 off in log; mirrored, its upper tail.
    The level with and without ``log``, and the lower tail and edge level the Q-Q band checks its
    edges with, against a 60-digit sum. SciPy computes the upper tail in long double, which holds
    it on Linux x86-64 and not where long double is float64, so here it is doubled below 1e-290.
    Mutation checks: SciPy's tail wherever it is normal fails both; the upper tail repaired as
    the lower one's parameters fails the upper.
    """
    u, n, i = 3.6456898361820964e-11, 40, 30
    values = np.array([u] * i + [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99])
    read_at = mp.mpf(u)
    if side == "upper":
        values = np.sort(1.0 - values)
        read_at = 1 - mp.mpf(values[n - i])
        complement = special.betaincc

        def float64_complement(a, b, x):
            tails = complement(a, b, x)
            return np.where(tails < 1e-290, 2.0 * tails, tails)

        monkeypatch.setattr(special, "betaincc", float64_complement)
    want = math.log(2.0) + log_beta_tail(i, n + 1 - i, read_at)
    bound = _log_tail_bound(i, n + 1 - i, math.log(u), math.log1p(-u), want)
    assert abs(order_statistic_level(values, log=True) - want) <= bound
    assert abs(math.log(order_statistic_level(values)) - want) <= bound
    if side == "lower":
        a, b, x = np.array([30.0]), np.array([11.0]), np.array([u])
        assert abs(bands._log_lower_tail(a, b, x)[0] + math.log(2.0) - want) <= bound
        edge = bands._edge_levels(x, np.array([0.99]), a, n)[0]
        assert abs(math.log(edge) - want) <= bound


@pytest.mark.parametrize("log_tail", _LOG_TAILS[1:5])
def test_a_band_at_a_cut_below_float64s_range_holds_the_counts_whose_log_tails_reach_it(log_tail):
    """Each bound of ``bonferroni_binomial_band(..., log=True)`` against the counts' 60-digit log
    tails, at cuts each side of float64's least normal and least subnormal numbers.

    The lower bound is the least count with ``log P(X <= k) >= cut``, the upper the least with
    ``log P(X > k) < cut``. Mutation check: comparing SciPy's probabilities with ``exp(cut)``,
    as the band without ``log`` does, puts every count inside and fails it.
    """
    trials, p = 4000, 0.3
    (lower,), (upper,) = bonferroni_binomial_band([trials], [p], cut=log_tail, log=True)
    lower, upper = int(lower), int(upper)

    def at_most(k):
        return log_beta_tail(trials - k, k + 1, 1 - mp.mpf(p))

    def above(k):
        return log_beta_tail(k + 1, trials - k, mp.mpf(p))

    assert at_most(lower) >= log_tail > at_most(lower - 1)
    assert above(upper) < log_tail <= above(upper - 1)


def test_a_screen_below_float64s_range_resolves_its_rank_in_logs():
    """Rows far from uniform toward 0 and toward 1, with levels far below float64's range,
    screened in logs.

    The ``resolve`` smallest log levels are those read from every point, to the bit, and any
    other is at most its own and above every exact one. Mutation check: upper edges read
    without reversing the lower ones fail it.
    """
    rng = np.random.default_rng(17)
    power = rng.uniform(4.0, 6.0, size=(20, 1))
    power[10:] = 1.0 / power[10:]
    u = np.sort(rng.uniform(size=(20, 2000)) ** power, axis=1)
    i = np.arange(1, 2001, dtype=np.float64)
    direct = np.min(bands._log_beta_tail_levels(u, i, 2000), axis=1)
    assert np.all(direct < math.log(np.finfo(np.float64).tiny))
    levels = bands._order_statistic_levels(u, resolve=3, log=True)
    order = np.argsort(direct)
    np.testing.assert_array_equal(levels[order[:3]], direct[order[:3]])
    assert np.all(levels <= direct) and np.all(levels[order[3:]] > direct[order[2]])


def test_a_level_of_minus_infinity_holds_every_value():
    """A statistic exactly zero has log ``-inf``. Barnard's rule reads ``-inf`` when that many
    replicates tie there, no observed statistic lies below it, and the bands hold everything:
    each edge is exactly 0 or 1, and every count from 0 to ``trials`` is in."""
    assert order_statistic_level([0.0, 0.5, 0.75], log=True) == -np.inf
    assert binomial_cell_level([3], [3], [0.0], log=True) == -np.inf
    replicates = np.r_[np.full(5, -np.inf), np.linspace(-900.0, -1.0, 94)]
    assert monte_carlo_level(replicates, alpha=0.05) == -np.inf
    band = band_at_level(12, -np.inf, log=True)
    assert np.all(band.lower == 0.0) and np.all(band.upper == 1.0) and band.local_level == 0.0
    (lower,), (upper,) = bonferroni_binomial_band([12], [0.3], cut=-np.inf, log=True)
    assert (lower, upper) == (0.0, 12.0)


def test_an_edge_scipy_cannot_invert_at_a_representable_level_is_found_in_logs():
    """At local level ``e^-400``, which float64 holds, SciPy's inverse returns NaN for the lower
    edges of ranks 3 and 4 of 20 and the upper edges of ranks 17 and 18, and no point compares
    beyond a NaN. Each such edge is found in logs: every lower edge's tail equals half the level
    to a 60-digit oracle's reading, the upper edges mirror the lower, and a sample whose
    statistic is below the level crosses the band. Mutation check: without the repair in
    ``_bounds`` the edges are NaN and the sample crosses nothing."""
    n, level = 20, math.exp(-400.0)
    band = band_at_level(n, level)
    assert np.all(np.isfinite(band.lower)) and np.all(np.isfinite(band.upper))
    tails = [log_beta_tail(i, n + 1 - i, band.lower[i - 1]) for i in range(1, n + 1)]
    # A rank-i tail's relative error is about i times the edge's rounding.
    np.testing.assert_allclose(tails, math.log(level / 2.0), rtol=0, atol=64 * n * _U)
    np.testing.assert_allclose(band.upper, 1.0 - band.lower[::-1], rtol=0, atol=4 * _U)
    u = band.median.copy()
    u[:3] = [1e-100, 1e-70, 1e-65]
    assert order_statistic_level(u) < band.local_level
    assert np.any((u < band.lower) | (u > band.upper))


def test_a_subnormal_level_given_as_a_probability_is_read_in_logs():
    """A local level below twice the least normal float, given as a probability, has a half that
    float64 cannot hold, so it is read in logs as its log is given: every lower edge float64
    holds has a tail equal to the level's half to a 60-digit oracle's reading, and the level is
    kept as given. A sample with four points at 1e-100 of 20 has a statistic below the level and
    crosses the band. Mutation check: reading it on the probability scale gives edges of 0 and 1
    and no crossing."""
    n, level = 20, float(np.nextafter(0.0, 1.0))
    band = band_at_level(n, level)
    assert band.local_level == level
    # Rank 1's edge, about the level over 40, is below the least subnormal float and reads 0.
    assert band.lower[0] == 0.0 and np.all(band.lower[1:] > 0.0)
    tails = [log_beta_tail(i, n + 1 - i, band.lower[i - 1]) for i in range(2, n + 1)]
    target = math.log(level) - math.log(2.0)
    # The edge's rounding moves a rank-i tail by about i u; the target, near -745, carries its own.
    np.testing.assert_allclose(tails, target, rtol=0, atol=64 * n * _U + 8 * _U * abs(target))
    u = band.median.copy()
    u[:4] = 1e-100
    assert order_statistic_level(u, log=True) < math.log(level)
    assert np.any((u < band.lower) | (u > band.upper))


def test_a_finite_edge_scipy_misses_deep_in_a_tail_is_found_again():
    """At local level ``e^-700``, still a normal float, SciPy's inverse returns 6.93e-6 for the
    lower edge of rank 63 of 100, whose quantile is 5.40e-6, so a sample inside the band crossed
    it. Each lower edge is checked by its own tail, read forward, and a missed one is found in
    logs: every lower edge's tail equals half the level to a 60-digit oracle's reading, the upper
    edges mirror the lower, and a sample whose statistic is above the level crosses nothing.
    Mutation check: without the forward check the rank-63 edge stays at 6.93e-6 and the sample
    crosses."""
    n = 100
    band = band_at_level(n, -700.0, log=True)
    tails = [log_beta_tail(i, n + 1 - i, band.lower[i - 1]) for i in range(1, n + 1)]
    # SciPy's tails this deep are good to about 1e-10 relative, where its path and the log path
    # meet, so an edge it keeps is good to that: far finer than any point a decision reads.
    np.testing.assert_allclose(tails, -700.0 - math.log(2.0), rtol=0, atol=1e-9)
    assert band.lower[62] == pytest.approx(5.40357e-6, rel=1e-5)
    np.testing.assert_allclose(band.upper, 1.0 - band.lower[::-1], rtol=0, atol=4 * _U)
    u = band.median.copy()
    u[:63] = np.linspace(5.9e-6, 6e-6, 63)
    assert order_statistic_level(u, log=True) > -700.0
    assert not np.any((u < band.lower) | (u > band.upper))


def test_a_deep_tail_at_a_hundred_trillion_trials_keeps_its_count():
    """At ``10^14`` trials the prefix ``a log x + b log y - log B(a, b)`` cancels terms near
    ``7e13`` and lost about 0.3 of the log tail, so a count whose tail is above the cut fell
    outside the band. Loader's form keeps it: the prefix equals a 60-digit ``loggamma``
    reading, and the level equals an independent 75-digit integration of the Beta density,
    -799.7873376746786. Mutation check: the plain prefix reads -800.080 and the band's lower
    bound passes the count."""
    n, p, k = 10**14, 0.5, 49999800603170
    a, b = np.array([5e13 + 2e8]), np.array([5e13 - 2e8 + 1.0])
    prefix = bands._log_beta_prefix(
        a, b, np.array([0.5]), np.array([0.5]), np.log([0.5]), np.log([0.5])
    )
    with mp.workdps(60):
        A, B = mp.mpf(a[0]), mp.mpf(b[0])
        exact = float(
            (A + B) * mp.log(mp.mpf(0.5)) - mp.loggamma(A) - mp.loggamma(B) + mp.loggamma(A + B)
        )
    # The log is near -785; a few roundings of its terms, each well below 1e-12 of it.
    assert prefix[0] == pytest.approx(exact, rel=0, abs=1e-9)
    assert binomial_cell_level(k, n, p, log=True) == pytest.approx(
        -799.7873376746786, rel=0, abs=1e-9
    )
    (lower,), _ = bonferroni_binomial_band([n], [p], cut=-800.0, log=True)
    assert lower <= k


# Null bands of a normal sample's mean, SD and skewness (``normal_moment_bands``).


def _moments(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mean, sample SD and moment-ratio skewness along the last axis, as SciPy defines them."""
    return z.mean(axis=-1), z.std(axis=-1, ddof=1), stats.skew(z, axis=-1)


@pytest.mark.parametrize("cut", [0.025, 2.1e-4, 1e-9])
def test_mean_and_sd_bands_are_exact(cut):
    n = np.array([2, 9, 96, 400, 25_000])
    band = normal_moment_bands(n, cut=cut)
    np.testing.assert_allclose(band.mean_half, stats.norm.isf(cut) / np.sqrt(n), rtol=1e-13)
    k = n - 1
    np.testing.assert_allclose(band.sd_lower, np.sqrt(stats.chi2.ppf(cut, k) / k), rtol=1e-13)
    np.testing.assert_allclose(band.sd_upper, np.sqrt(stats.chi2.isf(cut, k) / k), rtol=1e-13)
    assert band.cut == cut and band.log_cut == pytest.approx(math.log(cut), rel=1e-15)
    # The default cut is Bonferroni over three moments in each cell.
    assert normal_moment_bands(n, alpha=0.05, cells=40).cut == pytest.approx(0.05 / 240)


def _skew_edge(n, cut):
    rng = np.random.default_rng(n)
    skews = np.concatenate(
        [stats.skew(rng.standard_normal((20_000, n)), axis=1) for _ in range(10)]
    )
    return float(np.quantile(np.abs(skews), 1.0 - 2.0 * cut))


_simulated_skew_edge = read_or_run("stats_bands_skew_edge", _skew_edge)


@pytest.mark.parametrize("n", [20, 96, 400])
def test_skew_band_against_direct_simulation(n):
    """The skewness edge at a 120-cell view's cut, ``2.1e-4`` in each tail, is within 3% of the
    edge read from 200,000 simulated samples of ``n`` normals. D'Agostino's ``Z`` is an
    approximation, close to normal from 8 rows; at ``n = 96`` it was 1.4% narrow (measured)."""
    cut = 0.05 / 240
    simulated = _simulated_skew_edge(n, cut)
    (edge,) = normal_moment_bands([n], cut=cut).skew_half
    assert edge == pytest.approx(simulated, rel=0.03)


def test_view_flags_a_correct_model_at_most_alpha():
    """Two thousand views of 40 cells of 50 normals, each read on its mean, SD and skewness: the
    share with any of the 120 moments outside lies in ``[0.02, 0.07]``. Mutation check: drawn at
    the pointwise cut ``0.025``, every view of 120 moments is flagged with chance near 1, and the
    share exceeds 0.3."""
    rng = np.random.default_rng(20261128)
    z = rng.standard_normal((2_000, 40, 50))
    mean, sd, skew = _moments(z)
    band = normal_moment_bands(np.full(40, 50), alpha=0.05)
    outside = (
        (np.abs(mean) > band.mean_half)
        | (sd < band.sd_lower)
        | (sd > band.sd_upper)
        | (np.abs(skew) > band.skew_half)
    )
    assert 0.02 <= float(np.mean(np.any(outside, axis=1))) <= 0.07


def test_levels_and_bands_agree():
    """Each cell's level is below the cut exactly when one of its moments leaves its band, on
    cells of 1 to 300 rows read off a misfit: the values have SD 1.3 and mean 0.2."""
    rng = np.random.default_rng(7)
    n = rng.integers(1, 300, 400)
    rows = [0.2 + 1.3 * rng.standard_normal(count) for count in n]
    mean = np.array([r.mean() for r in rows])
    sd = np.array([r.std(ddof=1) if len(r) > 1 else np.nan for r in rows])
    skew = np.array([stats.skew(r) if len(r) >= 8 else np.nan for r in rows])
    for cut in (0.05 / 2400, 1e-3, 0.02):
        band = normal_moment_bands(n, cut=cut)
        with np.errstate(invalid="ignore"):
            outside = (
                (np.abs(mean) > band.mean_half)
                | (sd < band.sd_lower)
                | (sd > band.sd_upper)
                | (np.abs(skew) > band.skew_half)
            )
        levels = normal_moment_levels(n, mean, sd, skew)
        np.testing.assert_array_equal(levels < cut, outside)
        assert 0 < np.count_nonzero(outside) < len(n)
        np.testing.assert_allclose(
            np.exp(normal_moment_levels(n, mean, sd, skew, log=True)), levels, rtol=1e-12
        )


def test_below_eight_rows_has_no_skew_band():
    band = normal_moment_bands([0, 1, 2, 7, 8], cut=1e-3)
    assert np.isnan(band.mean_half[0]) and np.all(np.isfinite(band.mean_half[1:]))
    assert np.all(np.isnan(band.sd_lower[:2])) and np.all(np.isfinite(band.sd_upper[2:]))
    assert np.all(np.isnan(band.skew_half[:4])) and np.isfinite(band.skew_half[4])
    # A moment with no band has no tail, and a cell with none has level 1.
    levels = normal_moment_levels([0, 7], [np.nan, 0.0], [np.nan, 1.0], [np.nan, 5.0])
    assert levels[0] == 1.0 and levels[1] > 0.1


def test_moment_levels_and_sd_edges_below_float64s_range_are_read_in_logs():
    """A log cut of -2000 and SDs whose chi-square tails lie near ``exp(-2000)``: the levels'
    logs match a 50-digit incomplete gamma, and each SD edge's own log tail is the cut.
    Mutation check: reading the tails through SciPy alone leaves both at ``-inf``, and the SD
    edges at a cut below float64's range are then 0 and inf."""
    n = np.array([96.0, 400.0, 2_000.0])
    band = normal_moment_bands(n, cut=-2000.0, log=True)
    assert band.cut == 0.0 and band.log_cut == -2000.0
    k = n - 1.0
    low, high = band.sd_lower**2 * k, band.sd_upper**2 * k
    with mp.workdps(50):
        for q_low, q_high, dof in zip(low, high, k, strict=True):
            a = mp.mpf(dof) / 2
            lower = mp.log(mp.gammainc(a, 0, mp.mpf(q_low) / 2, regularized=True))
            upper = mp.log(mp.gammainc(a, mp.mpf(q_high) / 2, mp.inf, regularized=True))
            assert float(lower) == pytest.approx(-2000.0, abs=1e-9)
            assert float(upper) == pytest.approx(-2000.0, abs=1e-9)
    # A cell twice its edge's distance away has a log level near the closed form's reading.
    sd = np.array([band.sd_upper[0] * 1.5])
    (level,) = normal_moment_levels(n[:1], [0.0], sd, [np.nan], log=True)
    with mp.workdps(50):
        q = mp.mpf(k[0]) * mp.mpf(sd[0]) ** 2 / 2
        exact = float(mp.log(mp.gammainc(mp.mpf(k[0]) / 2, q, mp.inf, regularized=True)))
    assert exact < -2000.0 and level == pytest.approx(exact, rel=1e-12)
    # The mean and skewness read their normal tails in logs too.
    mean = -special.ndtri_exp(-3000.0) / math.sqrt(96.0)
    (mean_level,) = normal_moment_levels([96], [mean], [np.nan], [np.nan], log=True)
    assert mean_level == pytest.approx(-3000.0, rel=1e-12)


def _log_gamma_tail_oracle(a: float, t: float, upper: bool, *, dps: int = 40) -> float:
    """``log Q(a, t)`` if ``upper``, else ``log P(a, t)``, at 40 digits by tanh-sinh quadrature,
    apart from the series, fraction and uniform expansion it checks. ``Gamma(a, t) = t^a e^-t
    int_1^inf v^(a-1) e^(-t (v - 1)) dv``, and ``gamma(a, t)`` is the same over ``[0, 1]`` with
    ``e^(t (1 - v))``. On a deep tail's own side of the mean the integrand falls away from ``v =
    1`` at rate ``|a - 1 - t|`` with curvature ``a``; the breakpoints follow both scales."""
    with mp.workdps(dps):
        a, t = mp.mpf(a), mp.mpf(t)
        scales = (1 / max(abs(a - 1 - t), mp.sqrt(a)), 1 / mp.sqrt(a))
        offsets = sorted({c * s for s in scales for c in (1, 4, 16, 64, 256, 1024)})
        if upper:
            points = [mp.mpf(1)] + [1 + o for o in offsets] + [mp.inf]
            exponent = lambda v: (a - 1) * mp.log(v) - t * (v - 1)  # noqa: E731
        else:
            points = [mp.mpf(0)] + [1 - o for o in reversed(offsets) if o < 1] + [mp.mpf(1)]
            exponent = lambda v: (a - 1) * mp.log(v) + t * (1 - v)  # noqa: E731
        integral = mp.quad(lambda v: mp.exp(exponent(v)), points)
        return float(a * mp.log(t) - t - mp.loggamma(a) + mp.log(integral))


_stored_gamma_tail = read_or_run("stats_bands_gamma_tail", _log_gamma_tail_oracle)


@pytest.mark.parametrize("upper", [False, True], ids=["lower", "upper"])
def test_deep_gamma_tails_hold_their_log_from_shape_ten_to_a_hundred_million(upper):
    """Each incomplete gamma tail at shape ``a`` below float64's range, the chi-square's on
    ``2a`` degrees, read at ``t / a`` across the transition (``a (lambda - 1 - log lambda)``
    from 720 to ``3a``), matches the quadrature to 32 ``u`` of its log; measured, at most 3.1.
    Mutation check: the 200-term series read the lower tail 0.63 low at ``a = 10^8`` and
    ``4.7e-4`` low at ``10^6``, and the plain prefix ``a log t - t - log Gamma(a)`` put the
    tails ``5e-12`` and ``1e-11`` off at ``a = 10^4``, past the tolerance, and ``2e-7`` at
    ``10^8``."""
    checked = 0
    for a in (10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8):
        for depth in sorted({720.0, 2000.0, 0.45 * a, 0.55 * a, 3.0 * a}):
            if depth < 720.0:
                continue
            # lambda = e^s solves a (lambda - 1 - log lambda) = depth on the tail's side of 1.
            gap = lambda s: a * (math.expm1(s) - s) - depth  # noqa: B023, E731
            bracket = (1e-17, 700.0) if upper else (-700.0, -1e-17)
            t = a * math.exp(optimize.brentq(gap, *bracket, xtol=1e-300, rtol=1e-15))
            tails = bands._log_chi2_tails(2.0 * t, 2.0 * a)
            assert (special.gammaincc if upper else special.gammainc)(a, t) < bands._LOG_BELOW
            exact = _stored_gamma_tail(a, t, upper)
            assert tails[int(upper)] == pytest.approx(exact, rel=32 * 2.0**-53, abs=0)
            checked += 1
    assert checked >= 30


def test_an_sd_at_a_hundred_million_rows_keeps_its_side_of_a_log_cut():
    """At ``10^8`` rows the SD's deep tails lie within 0.4% of ``t = a``, where the series
    needs about 5700 terms. Capped at 200 it read the SD 0.997337999298786's log level as
    -714.220, where the quadrature reads -713.801, and at log cut -714 put that SD outside its
    band. Now the level matches the quadrature, the SD lies inside, each edge's own tail is the
    cut, and an SD a part in ``10^7`` either side of the lower edge takes that side. Mutation
    check: with the 200-term series every one of these fails."""
    n, sd = 100_000_000, 0.997337999298786
    k = n - 1.0
    (level,) = normal_moment_levels([n], [0.0], [sd], [np.nan], log=True)
    exact = _log_gamma_tail_oracle(k / 2.0, k * sd**2 / 2.0, upper=False)
    assert exact == pytest.approx(-713.80135662, abs=1e-8)
    assert level == pytest.approx(exact, rel=32 * 2.0**-53, abs=0)
    band = normal_moment_bands([n], cut=-714.0, log=True)
    assert band.sd_lower[0] < sd < band.sd_upper[0]
    for edge, upper in ((band.sd_lower[0], False), (band.sd_upper[0], True)):
        # The log tail moves by about 5e5 times the SD's relative change here, so the edge's
        # bisection and rounding move it by well under 1e-6.
        assert _log_gamma_tail_oracle(k / 2.0, k * edge**2 / 2.0, upper) == pytest.approx(
            -714.0, abs=1e-6
        )
    near = band.sd_lower[0] * np.array([1.0 - 1e-7, 1.0 + 1e-7])
    levels = normal_moment_levels([n, n], [0.0, 0.0], near, [np.nan, np.nan], log=True)
    assert levels[0] < -714.0 < levels[1]


def _log_sd_tail_oracle(n: int, sd: float) -> tuple[float, float]:
    """The lesser log chi-square tail of ``(n - 1) sd^2`` on ``n - 1`` degrees at 40 digits, and
    ``log t``, ``t = (n - 1) sd^2 / 2``. mpmath's exponent range holds the square of every float64
    SD, and a log below float64's range converts to ``-inf``."""
    with mp.workdps(40):
        k = mp.mpf(n - 1)
        t = k * mp.mpf(sd) ** 2 / 2
        lower = mp.gammainc(k / 2, 0, t, regularized=True)
        upper = mp.gammainc(k / 2, t, mp.inf, regularized=True)
        return float(mp.log(min(lower, upper))), float(mp.log(t))


_stored_sd_tail = read_or_run("stats_bands_sd_tail", _log_sd_tail_oracle)


def test_an_sd_whose_square_leaves_float64s_range_keeps_its_tail():
    """At 8 rows an SD of ``1e160`` has a square float64 cannot hold, and an upper tail whose log,
    about ``-3.5e320``, lies below float64's range: its level is ``-inf``, 0 as a probability. At
    2 rows an SD of ``1e-200`` has the lower tail ``7.97885e-201``, log ``-460.74281``. Mutation
    check: with the square formed directly, the first cell read only its mean's tail, ``log 1/2``,
    and the second read 0, ``-inf`` in logs."""
    (overflow,) = normal_moment_levels([8], [0.0], [1e160], [0.0], log=True)
    assert overflow == -math.inf
    assert normal_moment_levels([8], [0.0], [1e160], [0.0])[0] == 0.0
    exact, _ = _log_sd_tail_oracle(2, 1e-200)
    assert exact == pytest.approx(-460.74281, abs=1e-5)
    (level,) = normal_moment_levels([2], [np.nan], [1e-200], [np.nan], log=True)
    assert level == pytest.approx(exact, rel=8 * 2.0**-53, abs=0)
    # The probability is the exponential of its log, which keeps the log's absolute error.
    (tail,) = normal_moment_levels([2], [np.nan], [1e-200], [np.nan])
    assert tail == pytest.approx(math.exp(exact), rel=8 * 2.0**-53 * abs(exact), abs=0)


@pytest.mark.parametrize("n", [2, 3, 8, 1000])
def test_every_finite_sd_has_its_tail_from_1e_minus_300_to_1e300(n):
    """SDs from ``3e-300`` to ``3e300`` a decade apart, the lower tail the lesser below the bulk
    and the upper above it, and four beside ``sqrt(2^1024 / (n - 1))``, where ``(n - 1) sd^2``
    overflows while the upper tail's log, about ``-t``, may not: each level's log is mpmath's,
    and ``-inf`` exactly where mpmath's lies below float64's range. ``log q`` carries an absolute
    error of a few ``u |log t|``, which a tail's log keeps in proportion, so each is held to ``4 u
    (1 + |log t|)`` of its own; measured, at most ``0.67``. Mutation check: with the square formed
    directly every SD up to ``3e-170`` read ``-inf``, ``3e-160`` was a relative ``1.5e-8`` off,
    and every SD whose square overflows had no tail at all; without the fraction's first
    convergent past ``t + 1 - a = 2^1022``, the SDs beside the overflow at 3 rows raised."""
    sds = np.concatenate(
        [3.0 * 10.0 ** np.arange(-300, 301, 10), [9.5e153, 1.1e154, 1.4e154, 1.9e154]]
    )
    nothing = np.full(sds.shape, np.nan)
    levels = normal_moment_levels(np.full(sds.shape, n), nothing, sds, nothing, log=True)
    for sd, level in zip(sds, levels, strict=True):
        exact, log_t = _stored_sd_tail(n, float(sd))
        if math.isinf(exact):
            assert level == -math.inf, sd
        else:
            assert level == pytest.approx(exact, rel=4 * 2.0**-53 * (1.0 + abs(log_t)), abs=0), sd


def test_an_sd_edge_whose_square_float64_cannot_hold_keeps_its_side_of_a_cut():
    """The bands and the levels agree on each side of an SD edge whose chi-square quantile ``(n -
    1) edge^2`` lies outside float64's range: at 2 rows and log cut -460 the lower edge, about
    ``2.1e-200``; at 3 rows and log cut ``-1.2e308`` the upper edge, about ``1.1e154``; and at 2
    rows and a cut of ``1e-200`` given as a probability the lower edge, about ``1.25e-200``. Each
    edge's own log tail is the cut, and an SD a part in a million either side of it lies on that
    side in both. An edge read as ``exp`` of a log keeps about ``u |log q|`` of relative error,
    which its tail's log keeps in proportion, so the cut is held to ``1e-12``. Mutation check: with
    the quantile formed before its square root, the two lower edges were 0 and the upper edge
    inf, and with the square formed directly the cells beside the upper edge had no tail."""
    for n, cut, log, side in ((2, -460.0, True, 0), (3, -1.2e308, True, 1), (2, 1e-200, False, 0)):
        band = normal_moment_bands([n], cut=cut, log=log)
        edge = float((band.sd_lower, band.sd_upper)[side][0])
        log_cut = cut if log else math.log(cut)
        with mp.workdps(40):
            q = (n - 1) * mp.mpf(edge) ** 2
            assert not np.finfo(np.float64).tiny <= q <= np.finfo(np.float64).max
            a, t = mp.mpf(n - 1) / 2, q / 2
            tail = mp.gammainc(a, t, mp.inf) if side else mp.gammainc(a, 0, t)
            assert float(mp.log(tail / mp.gamma(a))) == pytest.approx(log_cut, rel=1e-12)
        near = edge * np.array([1.0 - 1e-6, 1.0 + 1e-6])
        levels = normal_moment_levels([n, n], [np.nan] * 2, near, [np.nan] * 2, log=log)
        outside = (near < band.sd_lower[0]) | (near > band.sd_upper[0])
        assert outside.tolist() == ([True, False] if side == 0 else [False, True])
        np.testing.assert_array_equal(levels < cut, outside)


def test_an_incomplete_gamma_form_that_has_not_converged_raises(monkeypatch):
    """The series and the fraction raise rather than return a truncated tail: the series at
    ``a = 5e7`` within 0.6% of the mean, where it needs thousands of terms, and the fraction
    when held to two terms. The tails read the first point by the uniform expansion. Mutation
    check: the 200-term series returned a log tail 0.354 too low there, without a word."""
    a, t = np.array([5e7]), np.array([5e7 * 0.994])
    with pytest.raises(FloatingPointError, match="did not converge"):
        bands._log_gamma_series(a, t)
    monkeypatch.setattr(bands, "_GAMMA_TERMS", 2)
    with pytest.raises(FloatingPointError, match="did not converge"):
        bands._log_gamma_fraction(np.array([50.0]), np.array([400.0]))
    assert np.isfinite(bands._log_chi2_tails(2.0 * t, 2.0 * a)[0][0])


def test_an_sd_keeps_its_side_of_an_ordinary_cut_up_to_a_hundred_million_rows():
    """At ``10^8`` rows the SD 0.9996463840855315 has the lower tail ``2.8497357477e-7`` by the
    quadrature, so a band at cut ``2.5e-7`` holds it. From 1,000 to ``10^8`` rows at cuts 0.02,
    ``2.5e-7`` and ``1e-100``, each SD edge's own tail is the cut, the level at each edge is the
    quadrature's, and an SD a part in ``10^8`` either side of an edge takes that side in the band
    and the level, with and without logs. The log tail moves by up to about ``3e5`` times a relative
    change in the SD here, so an edge and a level a few ``u`` off hold the log within ``1e-8``.
    Mutation check: with SciPy's lower tail and quantile at every shape, the level read
    ``2.2182782803e-7`` and put that SD outside its band, and the lower edge's log tail missed the
    cut ``2.5e-7`` by 0.0064 at ``10^7`` rows and 0.25 at ``10^8``."""
    n, sd, cut = 100_000_000, 0.9996463840855315, 2.5e-7
    k = n - 1.0
    exact = _log_gamma_tail_oracle(k / 2.0, k * sd * sd / 2.0, upper=False)
    assert math.exp(exact) == pytest.approx(2.8497357477e-7, rel=1e-10)
    (level,) = normal_moment_levels([n], [0.0], [sd], [np.nan])
    assert math.log(level) == pytest.approx(exact, rel=0, abs=1e-9)
    band = normal_moment_bands([n], cut=cut)
    assert band.sd_lower[0] < sd < band.sd_upper[0]
    nothing = [np.nan] * 4
    for n in (1_000, 100_000, 200_001, 1_000_000, 10_000_000, 100_000_000):
        k = n - 1.0
        for cut in (0.02, 2.5e-7, 1e-100):
            for log in (False, True):
                given = math.log(cut) if log else cut
                band = normal_moment_bands([n], cut=given, log=log)
                lower, upper = band.sd_lower[0], band.sd_upper[0]
                near = np.array([lower, lower, upper, upper]) * (
                    1.0 + 1e-8 * np.array([-1, 1, -1, 1])
                )
                outside = (near < lower) | (near > upper)
                assert outside.tolist() == [True, False, False, True]
                levels = normal_moment_levels(np.full(4, n), nothing, near, nothing, log=log)
                np.testing.assert_array_equal(levels < given, outside)
            for edge, side in ((lower, False), (upper, True)):
                # 25-digit quadrature is well past the 1e-8 tolerance below.
                exact = _log_gamma_tail_oracle(k / 2.0, k * edge * edge / 2.0, side, dps=25)
                assert exact == pytest.approx(math.log(cut), rel=0, abs=1e-8), (n, cut, side)
                (level,) = normal_moment_levels([n], [np.nan], [edge], [np.nan], log=True)
                assert level == pytest.approx(exact, rel=0, abs=1e-8), (n, cut, side)


def test_a_moment_probability_below_float64s_normal_range_keeps_its_subnormal_value():
    """``normal_moment_levels(100, 3.8, 1, 0)`` is the mean's tail ``Phi(-38)``,
    ``2.88542835e-316``, and a band at cut ``1e-318`` holds all three moments, its mean half-width
    3.8149. Each moment's probability from ``1e-300`` to ``1e-320`` at 100 rows, and the SD's at 3,
    is mpmath's to ``1e-11`` of itself or one subnormal spacing: a tail near ``Phi(-38)`` moves by
    ``38^2`` times a relative change in its argument, which a few roundings make about ``1e-12``.
    At cut ``1e-318`` a moment a part in a million either side of its edge takes that side in the
    band and the level. Mutation check: with a probability below the least normal float floored to
    0, Sol's cell read 0, outside the band, and so did every tail here below ``2.2e-308``."""
    spacing = 2.0**-1074

    def close(level: float, exact: float) -> bool:
        return abs(level - exact) <= max(spacing, 1e-11 * exact)

    with mp.workdps(40):
        assert close(normal_moment_levels(100, 3.8, 1.0, 0.0), float(mp.ncdf(-38)))
    band = normal_moment_bands([100], cut=1e-318)
    assert band.mean_half[0] == pytest.approx(3.814868137, abs=1e-9)
    assert band.sd_lower[0] < 1.0 < band.sd_upper[0] and band.skew_half[0] > 0.0
    assert normal_moment_levels(100, 3.8, 1.0, 0.0) >= 1e-318
    log_cuts = -np.log(10.0) * np.array([300.0, 307.0, 308.0, 310.0, 315.0, 320.0])
    scale, delta, alpha_d = (float(v[0]) for v in bands._dagostino(np.array([100.0])))
    for log_cut in log_cuts:
        mean = -special.ndtri_exp(log_cut) / 10.0
        skew = float(normal_moment_bands([100], cut=log_cut, log=True).skew_half[0])
        mean_level, skew_level = normal_moment_levels(
            [100, 100], [mean, np.nan], [np.nan] * 2, [np.nan, skew]
        )
        with mp.workdps(40):
            assert close(mean_level, float(mp.ncdf(-mp.mpf(mean) * 10)))
            z = delta * mp.asinh(mp.mpf(skew) * scale / alpha_d)
            assert close(skew_level, float(mp.ncdf(-z)))
        for n, side in ((100, 0), (100, 1), (3, 0)):
            edges = normal_moment_bands([n], cut=log_cut, log=True)
            sd = float((edges.sd_lower, edges.sd_upper)[side][0])
            (level,) = normal_moment_levels([n], [np.nan], [sd], [np.nan])
            with mp.workdps(40):
                a, t = mp.mpf(n - 1) / 2, mp.mpf(n - 1) * mp.mpf(sd) ** 2 / 2
                tail = mp.gammainc(a, t, mp.inf) if side else mp.gammainc(a, 0, t)
                assert close(level, float(tail / mp.gamma(a))), (log_cut, n, side)
    cut, step = 1e-318, np.array([1.0 - 1e-6, 1.0 + 1e-6])
    for column, edge, outside in (
        (0, band.mean_half[0], [False, True]),
        (1, band.sd_lower[0], [True, False]),
        (1, band.sd_upper[0], [False, True]),
        (2, band.skew_half[0], [False, True]),
    ):
        moments = np.full((3, 2), np.nan)
        moments[column] = edge * step
        levels = normal_moment_levels([100, 100], *moments)
        assert (levels < cut).tolist() == outside, column
