"""Simultaneous bands: a check that flags a plot when any one point leaves its band.

A band drawn point by point at level ``alpha`` is left somewhere far more often
than ``alpha`` when there are many points. The two bands here hold for every
point at once.

``equal_local_levels_band`` is the band for a Q-Q or P-P plot of ``n`` values.
On the probability scale the ``i``-th of ``n`` sorted iid uniform values is
``Beta(i, n + 1 - i)``. Each order statistic is tested at one local level
``eta``, between its ``eta / 2`` and ``1 - eta / 2`` quantiles, and ``eta`` is
set so that the chance that any of the ``n`` leaves its interval is the global
level ``alpha``. This is the equal local levels test (Berk and Jones 1979,
*Z. Wahrscheinlichkeitstheorie verw. Gebiete* 47(1)), the "tail-sensitive"
band of Aldor-Noiman, Brown, Buja, Rolke and Stine (2013), *The American
Statistician* 67(4), 249-260, and the two-sided band of Weine, McPeek and
Abney (2023), *Journal of Statistical Software* 106(10), sections 2.2 to 2.4.
Unlike a Kolmogorov-Smirnov band it is as sensitive in the tails as in the
middle. The local level depends on ``n`` and ``alpha`` only:

* one point is tested at the global level, ``eta = alpha``;
* from 2 to 249 points, ``eta`` is found by searching for the local level whose
  exact global level is ``alpha`` (Weine et al., section 2.3), the global level
  of a band coming from the recursion of their appendix A. The band's level is
  ``alpha`` to a relative ``1e-7``; measured, it is within ``3e-10`` at every
  ``n`` from 2 to 249 and each of the three levels;
* from 250 points, the asymptotic local level of Gontscharuk and Finner
  (2017), *Communications in Statistics - Theory and Methods* 46(5),
  2332-2342, with its second-order correction. Gontscharuk and Finner chose its
  constant as 1.6, 1.3 and 1.1 at ``alpha`` = 0.01, 0.05 and 0.1; Weine et al.
  (section 2.4) replaced 1.6 by 1.591 and confirmed 1.3. The band takes 1.591,
  1.3 and 1.1, and accepts only those three levels. Its global level runs about
  1.6% of ``alpha`` high at 250 points (4.5% at 0.01) and falls toward
  ``alpha`` as ``n`` grows.

``bonferroni_binomial_band`` bounds the counts of ``m`` cells, each
``Binomial(trials, probability)``, by the ``alpha / (2 m)`` and
``1 - alpha / (2 m)`` quantiles of its own law. By Bonferroni's inequality
(Bonferroni 1936, *Pubbl. R. Ist. Sup. Sci. Econ. Comm. Firenze* 8, 1-62) the
chance that any cell leaves is at most ``alpha`` whatever the dependence
between cells, so the band holds for the multinomial bins of a histogram too.

Both assume iid continuous values on the probability scale from a law whose
parameters are known, and that is where their level holds. With parameters
fitted to the same rows the fit absorbs part of the noise, so the bands are
conservative (Durbin 1973, *Ann. Statist.* 1(2), 279-290): for a normal Q-Q
band at 5%, Weine et al. (section 2.6, table 1) measure 0.11%, 0.35% and
1.11% at 100, 500 and 10,000 rows with the sample mean and standard
deviation. On rows held out from the fit the fitting noise is added to every
row at once, so the bands are anti-conservative, by an amount set by the ratio
of held-out to fitted rows rather than by either count (West 1996,
*Econometrica* 64(5), 1067-1084).

There the level is calibrated by simulation: replicate the held-out rows from
the fit's posterior, score each replicate as the rows are scored, and read the
level off the replicates' statistics by Barnard's Monte Carlo rule (Barnard
1963, as Myllymaki, Mrkvicka, Grabarnik, Seijo and Hahn 2017, *JRSS B* 79(2),
section 4, describe it): with ``B`` replicates and ``k = floor(alpha (B + 1))``,
an observed statistic beyond the ``k``-th most extreme replicate has chance
``k / (B + 1)`` under the null. This is the holdout predictive check of Moran,
Blei and Ranganath (2024), *JRSS B*, also the single split predictive check of
Li and Huggins (2024). Each band has one statistic for it:

* ``order_statistic_level``, the least two-sided Beta tail over the order
  statistics, which falls below ``eta`` exactly when the sample leaves the
  equal-local-levels band at ``eta``; ``band_at_level`` draws that band;
* ``binomial_cell_level``, the least one-sided binomial tail over the cells,
  which falls below ``cut`` exactly when a count leaves
  ``bonferroni_binomial_band(..., cut=cut)``;

and ``monte_carlo_level`` reads the level from replicates of either.

With many rows far from their law these tails fall below float64's range, about ``1e-308``,
and SciPy returns 0 for them, which would tie every such replicate at a level no point can
fall below. So each statistic and band also takes ``log=True`` and works with natural logs.
A tail SciPy returns below the least normal float is read in logs: the prefix
``x^a (1 - x)^b / B(a, b)`` in logs over the continued fraction of DiDonato and Morris (1992,
*ACM TOMS* 18(3), Algorithm 708), which converges within a few terms that far below the mean.
So is a normal tail SciPy formed from a float64 power below that range, which kept only an
absolute error: for whole ``a`` and ``b < 40`` Boost.Math's ``ibeta``, which SciPy calls, sums
the tail's binomial terms from one whose powers ``x^(a+1) (1 - x)^(b-2)`` can be subnormal
while the tail is not. Each band reads its tails that way, with or without ``log``.
A band edge at such a level comes from Newton's method on the concave log tail (Bagnoli and
Bergstrom 2005, *Economic Theory* 26, theorem 1).

``normal_moment_bands`` bounds the mean, standard deviation and skewness of cells of iid
``N(0, 1)`` values, as quantile residuals are under a model with known parameters (Dunn and
Smyth 1996, *JCGS* 5(3)). Their null laws are known, so no resample is drawn: a cell's mean is
``N(0, 1 / n)``, ``(n - 1) sd^2`` is chi-square on ``n - 1`` degrees of freedom, and its
skewness enters through the transform of D'Agostino, Belanger and D'Agostino (1990, *Am.
Stat.* 44(4), 316-321) that ``scipy.stats.skewtest`` computes, whose ``Z`` is close to
``N(0, 1)`` from 8 rows. ``normal_moment_levels`` is the statistic each cell leaves its band by.
"""

from __future__ import annotations

import functools
import math
import operator
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: The global levels whose large-sample correction constant ``c`` is published.
_CORRECTION = {0.01: 1.591, 0.05: 1.3, 0.1: 1.1}
#: From this many points on, the local level is the asymptotic approximation: below it the exact
#: search's first call costs at most about 0.2 s on one core, and its cost grows faster than n.
_ASYMPTOTIC_FROM = 250
#: The exact search stops once ``eta`` is known to this relative tolerance.
_SEARCH_RTOL = 1e-9
#: The least global level ``bonferroni_binomial_band`` and ``monte_carlo_level`` accept.
_LEAST_ALPHA = 1e-12


@dataclass(frozen=True)
class UniformBand:
    """A ``1 - alpha`` band for the ``n`` sorted values of a uniform sample, held at once.

    ``lower``, ``upper`` and ``median`` are read-only arrays of length ``n`` on the
    probability scale, ascending: the ``local_level / 2``, ``1 - local_level / 2`` and
    ``1 / 2`` quantiles of ``Beta(i, n + 1 - i)``, the law of the ``i``-th order statistic.
    Map them through a law's quantile function to draw the band on that law's scale.
    """

    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    median: NDArray[np.float64]
    local_level: float
    alpha: float


def _bounds(
    n: int, eta: float, *, repair: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The ``eta / 2`` and ``1 - eta / 2`` quantiles of ``Beta(i, n + 1 - i)``, ``i = 1..n``.

    Deep in a tail SciPy's inverse can miss at a level float64 still holds, with NaN or a far
    finite edge. So with ``repair``, below ``1 / e``, where each quantile lies below its mean,
    a lower edge whose own tail misses ``eta / 2`` by more than ``_tail_slack`` is found in
    logs by ``_log_beta_quantile``. SciPy's upper edge of rank ``i`` is one minus its lower edge
    of rank ``n + 1 - i``, so it is replaced where that one is.
    """
    import scipy.linalg
    from scipy import special

    i = np.arange(1, n + 1, dtype=np.float64)
    b = n + 1.0 - i
    lower = special.betaincinv(i, b, eta / 2.0)
    upper = special.betainccinv(i, b, eta / 2.0)
    if repair and 0.0 < eta / 2.0 < math.exp(-1.0):
        log_p = math.log(eta / 2.0)
        # A NaN edge compares false, so it is missed too.
        missed = ~(np.abs(_log_lower_tail(i, b, lower) - log_p) <= _tail_slack(i, b, lower, log_p))
        log_lower = np.full(n, np.nan)
        log_lower[missed] = _log_beta_quantile(i[missed], b[missed], log_p)
        lower[missed] = np.exp(log_lower[missed])
        mirrored = missed[::-1]
        upper[mirrored] = -np.expm1(log_lower[::-1][mirrored])
    return lower, upper


def _log_lower_tail(a: NDArray, b: NDArray, x: NDArray) -> NDArray[np.float64]:
    """``log I_x(a, b)`` for ``x`` below the mean: SciPy's tail as ``_betainc`` reads it, in logs
    by ``_log_fraction`` below ``_LOG_BELOW``; NaN where ``x`` is."""

    def deep_log(deep: NDArray[np.bool_]) -> NDArray:
        xd = x[deep]
        return _log_fraction(a[deep], b[deep], xd, 1.0 - xd, np.log(xd), np.log1p(-xd))[0]

    return _logs(_betainc(a, b, x), deep_log)


def _tail_slack(a: NDArray, b: NDArray, x: NDArray, log_p: float) -> NDArray[np.float64]:
    """How far a log tail read at an edge ``x`` may sit from ``log_p`` and still be its quantile:
    ``2^10 u`` times the log tail's rounding scale, ``a |log x| + b |log y| + (a + b) log(a + b)
    + |log p|``. A rounding of ``x`` moves the log tail by about ``a`` times its relative size,
    within that scale; a missed inverse moves it by orders more."""
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (
            a * np.maximum(1.0, np.abs(np.log(x)))
            + b * np.abs(np.log1p(-x))
            + (a + b) * np.log(a + b)
            + abs(log_p)
        )
    return 2.0**10 * _U * scale


def _global_level(lower: NDArray[np.float64], upper: NDArray[np.float64]) -> float:
    """The chance that some order statistic of ``n`` iid uniforms leaves ``(lower_i, upper_i)``.

    Weine et al. (2023), appendix A. With ``N(t)`` the count of values at or below ``t``, the
    ``i``-th order statistic lies above ``lower_i`` when ``N(lower_i) <= i - 1`` and below
    ``upper_i`` when ``N(upper_i) >= i``. Given ``N(s) = m`` the other ``n - m`` values are iid
    uniform on ``(s, 1)``, so at the next bound ``t`` the count is ``m`` plus a
    ``Binomial(n - m, (t - s) / (1 - s))``. Walking the ``2 n`` bounds in order carries the law of
    ``N`` over the counts between ``#{upper_i <= t}`` and ``#{lower_i < t}``: a count outside
    breaks a bound already passed or, since ``N`` only grows, one still ahead.
    """
    import scipy.linalg
    from scipy import special

    n = lower.size
    t = np.sort(np.concatenate([lower, upper]))
    least = np.searchsorted(upper, t, side="right")
    most = np.searchsorted(lower, t, side="left")
    if np.any(least > most):
        return 1.0
    log_factorial = special.gammaln(np.arange(n + 1, dtype=np.float64) + 1.0)
    law, first, s = np.ones(1), 0, 0.0
    for k in range(2 * n):
        q = min(1.0, (t[k] - s) / (1.0 - s))
        m = np.arange(first, first + law.size)[:, None]
        j = np.arange(least[k], most[k] + 1)[None, :]
        step = j - m
        reachable = step >= 0
        step = np.where(reachable, step, 0)
        log_pmf = (
            log_factorial[n - m]
            - log_factorial[step]
            - log_factorial[n - j]
            + special.xlogy(step, q)
            + special.xlog1py(n - j, -q)
        )
        law = law @ np.where(reachable, np.exp(log_pmf), 0.0)
        first, s = int(least[k]), float(t[k])
    return 1.0 - float(law.sum())


def _local_level(n: int, alpha: float) -> float:
    """The two-sided level ``eta`` at which each of ``n`` order statistics is tested."""
    if n == 1:
        return alpha
    if n >= _ASYMPTOTIC_FROM:
        log_n = math.log(n)
        loglog_n = math.log(log_n)
        leading = -math.log1p(-alpha) / (2.0 * loglog_n * log_n)
        return leading * (1.0 - _CORRECTION[alpha] * math.log(loglog_n) / loglog_n)
    from scipy import optimize

    # The global level rises with eta, from at most alpha at the Bonferroni level alpha / n to at
    # least alpha at alpha, where the first order statistic alone leaves with chance alpha.
    return float(
        optimize.brentq(
            lambda eta: _global_level(*_bounds(n, eta)) - alpha,
            alpha / n,
            alpha,
            xtol=1e-3 * _SEARCH_RTOL * alpha / n,
            rtol=_SEARCH_RTOL,
        )
    )


# The cache belongs to this module and lives for the process. Its key is the validated
# ``(points, level)``, the whole input: no model state enters the band, so nothing invalidates an
# entry. It holds bytes, which no caller can reach or change; each call reads new arrays over
# them. 32 bands at the residual sampler's cap of 100,000 rows hold under 80 MB.
@functools.lru_cache(maxsize=32)
def _stored_band(points: int, level: float) -> tuple[bytes, bytes, bytes, float]:
    """The band's lower and upper bounds and medians as bytes, and its local level."""
    eta = float(_local_level(points, level))
    lower, upper = _bounds(points, eta)
    return lower.tobytes(), upper.tobytes(), _stored_median(points), eta


# Owned and keyed like ``_stored_band``: the medians depend on the number of points alone.
@functools.lru_cache(maxsize=32)
def _stored_median(points: int) -> bytes:
    """The medians of ``Beta(i, points + 1 - i)``, ``i = 1..points``, as bytes."""
    import scipy.linalg
    from scipy import special

    i = np.arange(1, points + 1, dtype=np.float64)
    return special.betaincinv(i, points + 1 - i, 0.5).tobytes()


def _frozen(stored: bytes) -> NDArray[np.float64]:
    """A new array over immutable bytes: read-only, and no caller can make it writeable."""
    return np.frombuffer(stored, dtype=np.float64)


def equal_local_levels_band(n: int, *, alpha: float = 0.05) -> UniformBand:
    """Return the equal-local-levels band for ``n`` order statistics at global level ``alpha``.

    Under iid uniform values the chance that any order statistic leaves its interval is
    ``alpha``: to a relative ``1e-7`` below 250 points, and from 250 to the accuracy of the
    asymptotic local level (about 1.6% of ``alpha`` high at 250 points, 4.5% at 0.01). The
    band depends on ``n`` and ``alpha`` alone and is cached for the process, so a redraw
    costs nothing. Its arrays are read-only and the caller's own.

    Raises
    ------
    ValueError
        If ``n`` is below one, or ``alpha`` is not 0.01, 0.05 or 0.1.
    """
    points = operator.index(n)
    if points < 1:
        raise ValueError(f"equal_local_levels_band needs at least one point; got n={points}")
    level = float(alpha)
    if level not in _CORRECTION:
        raise ValueError(
            "equal_local_levels_band: alpha must be 0.01, 0.05 or 0.1, the levels whose "
            f"large-sample local level is published; got alpha={alpha!r}"
        )
    lower, upper, median, eta = _stored_band(points, level)
    return UniformBand(
        lower=_frozen(lower),
        upper=_frozen(upper),
        median=_frozen(median),
        local_level=eta,
        alpha=level,
    )


def band_at_level(
    n: int, local_level: float, *, alpha: float = 0.05, log: bool = False
) -> UniformBand:
    """Return the equal-local-levels band for ``n`` order statistics at local level ``local_level``.

    Each order statistic lies between the ``local_level / 2`` and ``1 - local_level / 2``
    quantiles of ``Beta(i, n + 1 - i)``. ``equal_local_levels_band`` sets the local level from
    ``n`` and ``alpha`` for a law with known parameters; this band takes it as given, as
    ``monte_carlo_level`` reads it from replicates, and records ``alpha`` as the global level it
    stands for. At ``equal_local_levels_band(n, alpha=alpha).local_level`` it is that band.

    With ``log``, ``local_level`` is the natural log of the local level, as Barnard's rule
    reads it from ``order_statistic_level(..., log=True)``. Below twice the least normal float,
    given either way, each edge is found in logs, by Newton's method on the log tail. The band's
    arrays and its ``local_level`` are then float64's roundings: an edge closer to 0 or 1 than
    float64 resolves reads 0 or 1, and a level below its range reads 0.

    Raises
    ------
    ValueError
        If ``n`` is below one, ``local_level`` lies outside ``[0, 1]`` (with ``log``, outside
        ``[-inf, 0]``), or ``alpha`` outside ``(0, 1)``.
    """
    points = operator.index(n)
    if points < 1:
        raise ValueError(f"band_at_level needs at least one point; got n={points}")
    eta, level = float(local_level), float(alpha)
    if log and not -math.inf <= eta <= 0.0:
        raise ValueError(
            f"band_at_level: a log local_level must lie in [-inf, 0]; got {local_level!r}"
        )
    if not log and not 0.0 <= eta <= 1.0:
        raise ValueError(f"band_at_level: local_level must lie in [0, 1]; got {local_level!r}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"band_at_level: alpha must lie in (0, 1); got {alpha!r}")
    # A level below twice the least normal float has a half float64 cannot hold, so it is read
    # in logs however it is given.
    deep = eta if log else (math.log(eta) if 0.0 < eta < _LOG_BELOW else 0.0)
    if deep < math.log(_LOG_BELOW):
        log_lower = _log_band_lower(points, deep)
        lower, upper = np.exp(log_lower), -np.expm1(log_lower[::-1])
    else:
        lower, upper = _bounds(points, math.exp(eta) if log else eta)
    eta = math.exp(eta) if log else eta
    lower.setflags(write=False)
    upper.setflags(write=False)
    return UniformBand(
        lower=lower,
        upper=upper,
        median=_frozen(_stored_median(points)),
        local_level=eta,
        alpha=level,
    )


def _beta_tail_levels(
    u: NDArray[np.float64], i: NDArray[np.float64], n: int, q: NDArray[np.float64] | None = None
) -> NDArray:
    """``2 min(I_u(i, n + 1 - i), 1 - I_u(i, n + 1 - i))``, each tail read from its own side.

    With ``q``, each value's ``1 - u`` given apart, the upper tail is ``I_q(n + 1 - i, i)``, so
    a value whose ``u`` rounds to 1 keeps the tail float64 holds on the survival side.
    """
    b = n + 1.0 - i
    upper = _betaincc(i, b, u) if q is None else _betainc(b, i, q)
    return 2.0 * np.minimum(_betainc(i, b, u), upper)


def _edge_levels(
    lower: NDArray[np.float64], upper: NDArray[np.float64], i: NDArray[np.float64], n: int
) -> NDArray[np.float64]:
    """``2 min(I_lower(i, n + 1 - i), 1 - I_upper(i, n + 1 - i))``, the least two-sided tail
    of any value between a band's edges, each tail read at its own edge."""
    b = n + 1.0 - i
    return 2.0 * np.minimum(_betainc(i, b, lower), _betaincc(i, b, upper))


#: Order statistics per replicate whose tails an upper bound on its level reads.
_SCREEN_POINTS = 8
#: Replicates screened at once, so the standardised deviations stay a small block.
_SCREEN_BLOCK = 16
#: Trust an edge whose level is at least this times the target: half the factor two, in logs.
_EDGE_MARGIN = math.sqrt(2.0)
#: The least positive normal float64. Below it SciPy's tails carry an absolute error.
_LEAST_NORMAL = float(np.finfo(np.float64).tiny)
#: A tail or level below this is read and carried in logs: half of it, the tail a Q-Q band's
#: edge sits at, is still a normal float.
_LOG_BELOW = 2.0 * _LEAST_NORMAL
#: Boost.Math's ``ibeta``, which SciPy's tails call, sums the binomial terms of ``I_x(a, b)`` for
#: whole ``a`` and ``b`` below this.
_FINITE_SUM_B = 40.0
_EPS = float(np.finfo(np.float64).eps)
#: The unit roundoff ``u``, the relative error of one rounding.
_U = _EPS / 2.0
#: Terms of the continued fraction at most. Below the mean it converges within about 80 terms
#: in float64 (Boost.Math's measurement); below float64's range, within a handful.
_FRACTION_TERMS = 100
#: Newton steps of a log band edge at most: measured, at most 8 up to a million order statistics,
#: and 3 for a lower SD edge from ``2e5`` to ``9e15`` degrees.
_NEWTON_STEPS = 16
#: Terms of the deviance's series at most: each is below ``1/100`` of the one before.
_DEVIANCE_TERMS = 16


def _log_fraction(
    a: NDArray, b: NDArray, x: NDArray, y: NDArray, log_x: NDArray, log_y: NDArray
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``log I_x(a, b)`` for whole ``a, b >= 1`` and ``x`` below the mean ``a / (a + b)``, with
    ``y = 1 - x`` and both logs given, and the continued fraction's value ``F``.

    ``I_x(a, b) = x^a y^b / (B(a, b) F)`` with ``F = beta_1 + alpha_2 / (beta_2 + ...)``, the
    fraction of DiDonato and Morris (1992, ACM TOMS 18(3), Algorithm 708) as Boost.Math's
    ``ibeta`` uses it, evaluated by the modified Lentz method (Thompson and Barnett 1986). Below
    the mean every ``alpha`` is nonnegative and every ``beta`` positive, so no partial
    denominator vanishes, and the fraction ends at ``b`` terms. The prefix is
    ``_log_beta_prefix``, in logs, where it neither underflows nor cancels.
    """
    f = a * (a * y - b * x + 1.0) / (a + 1.0)
    c, d = f.copy(), np.zeros_like(f)
    live = np.arange(f.size)
    for m in range(1, _FRACTION_TERMS + 1):
        am, bm, xm = a[live], b[live], x[live]
        denom = am + 2.0 * m - 1.0
        alpha = (m * (am + m - 1.0) / denom) * ((am + bm + m - 1.0) / denom) * (bm - m) * xm * xm
        beta = (
            m
            + m * (bm - m) * xm / denom
            + (am + m) * (am * y[live] - bm * xm + 1.0 + m * (2.0 - xm)) / (am + 2.0 * m + 1.0)
        )
        d[live] = 1.0 / (beta + alpha * d[live])
        c[live] = beta + alpha / c[live]
        step = c[live] * d[live]
        f[live] *= step
        live = live[np.abs(step - 1.0) > _EPS]
        if not live.size:
            break
    with np.errstate(invalid="ignore"):
        return _log_beta_prefix(a, b, x, y, log_x, log_y) - np.log(f), f


def _log_beta_prefix(
    a: NDArray, b: NDArray, x: NDArray, y: NDArray, log_x: NDArray, log_y: NDArray
) -> NDArray[np.float64]:
    """``log(x^a y^b / B(a, b))`` for whole ``a, b >= 1``, which is ``a y`` times the
    ``Binomial(a + b - 1, x)`` probability of ``a``. That log is read in the form of Loader
    (2000, *Fast and Accurate Computation of Binomial Probabilities*), from Stirling's errors and
    the deviance ``bd0``, so the large terms of ``a log x + b log y - log B(a, b)`` never cancel:
    its error is a few ``u`` times the log, at any count of trials."""
    n, k = a + b - 1.0, a
    with np.errstate(divide="ignore", invalid="ignore"):
        log_n, log_k, log_rest = np.log(n), np.log(k), np.log(n - k)
        density = (
            _stirling_error(n)
            - _stirling_error(k)
            - _stirling_error(n - k)
            - _deviance(k, n * x, log_n + log_x)
            - _deviance(n - k, n * y, log_n + log_y)
            + 0.5 * (log_n - log_k - log_rest)
            - 0.5 * math.log(2.0 * math.pi)
        )
    # With b = 1 the probability is x^a itself, and the prefix a x^a y.
    return np.log(a) + log_y + np.where(b == 1.0, a * log_x, density)


def _stirling_error(m: NDArray) -> NDArray[np.float64]:
    """``log m! - (m + 1/2) log m + m - log(2 pi) / 2`` for whole ``m``: from ``gammaln`` below
    15, where no term is large, and above it the Stirling series to ``m^-9``, whose next term is
    below ``u`` (Loader 2000, section 2). Zero at ``m = 0``, where it is not used."""
    import scipy.linalg
    from scipy import special

    m = np.asarray(m, dtype=np.float64)
    small = m < 15.0
    out = np.zeros_like(m)
    ms = m[small & (m > 0.0)]
    out[small & (m > 0.0)] = (
        special.gammaln(ms + 1.0) - (ms + 0.5) * np.log(ms) + ms - 0.5 * math.log(2.0 * math.pi)
    )
    ml = m[~small]
    r = 1.0 / (ml * ml)
    out[~small] = (1.0 / 12 - r * (1.0 / 360 - r * (1.0 / 1260 - r * (1.0 / 1680 - r / 1188)))) / ml
    return out


def _deviance(x: NDArray, mean: NDArray, log_mean: NDArray) -> NDArray[np.float64]:
    """``x log(x / mean) + mean - x``, Loader's ``bd0``. Near ``x = mean``, where that form
    cancels, it is ``(x - mean) v + 2 x sum_j v^(2j + 1) / (2j + 1)``, ``v = (x - mean) /
    (x + mean)``, whose terms fall by ``v^2 < 1/100`` each."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = x * (np.log(x) - log_mean) + mean - x
    near = np.abs(x - mean) < 0.1 * (x + mean)
    if np.any(near):
        xn, d = x[near], x[near] - mean[near]
        v = d / (xn + mean[near])
        total, term, v2 = d * v, 2.0 * xn * v, v * v
        for j in range(1, _DEVIANCE_TERMS + 1):
            term = term * v2
            step = term / (2 * j + 1)
            total = total + step
            if np.all(np.abs(step) <= _EPS * np.abs(total)):
                break
        out[near] = total
    return out


def _logs(tails: NDArray, deep_log: Callable[[NDArray[np.bool_]], NDArray]) -> NDArray:
    """The natural log of ``tails``; each below ``_LOG_BELOW`` is ``deep_log`` of its mask."""
    tails = np.asarray(tails, dtype=np.float64)
    logs = np.empty_like(tails)
    with np.errstate(divide="ignore"):
        np.log(tails, out=logs)
    deep = tails < _LOG_BELOW
    if np.any(deep):
        logs[deep] = deep_log(deep)
    return logs


def _lost_digits(a: NDArray, b: NDArray, log_x: NDArray, log_y: NDArray) -> NDArray[np.bool_]:
    """Where SciPy's ``I_x(a, b)``, ``a`` and ``b`` whole, may be wrong though it is normal.

    Below ``_FINITE_SUM_B`` Boost.Math sums ``P(Binomial(a + b - 1, x) >= a)`` term by term.
    Once its last term ``x^(a + b - 1)`` underflows it starts from the term of ``x^(a + 1)``,
    forming ``x^(a + 1) y^(b - 2)`` in float64 before the binomial coefficient. A product below
    the least normal float keeps an absolute error of ``2^-1075``, so the tail's relative error
    is up to ``2^-1075 / (x^(a + 1) y^(b - 2))``. Each ``x`` marked lies below the mean
    ``a / (a + b)``, where ``_log_fraction`` reads the tail: at or above it, with ``b < 40``,
    ``x^(a + b - 1)`` is normal.
    """
    least = math.log(_LEAST_NORMAL)
    with np.errstate(invalid="ignore"):
        return (
            (a >= 1.0)
            & (b >= 1.0)
            & (b < _FINITE_SUM_B)
            & ((a + b - 1.0) * log_x < least)
            & ((a + 1.0) * log_x + (b - 2.0) * log_y < least)
        )


def _repaired(
    tails: ArrayLike,
    a: ArrayLike,
    b: ArrayLike,
    x: ArrayLike,
    y: ArrayLike,
    log_x: ArrayLike,
    log_y: ArrayLike,
) -> NDArray[np.float64]:
    """SciPy's ``tails``, each ``I_x(a, b)`` with ``y = 1 - x``: every one ``_lost_digits`` marks
    is read again as the ``exp`` of ``_log_fraction``, and the others are SciPy's to the bit."""
    tails, *side = np.broadcast_arrays(
        *(np.asarray(v, dtype=np.float64) for v in (tails, a, b, x, y, log_x, log_y))
    )
    lost = _lost_digits(side[0], side[1], side[4], side[5])
    if not np.any(lost):
        return tails
    out = tails.copy()
    out[lost] = np.exp(_log_fraction(*(v[lost] for v in side))[0])
    return out


def _betainc(a: ArrayLike, b: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """SciPy's ``I_x(a, b)`` for whole ``a`` and ``b``, ``_repaired``."""
    import scipy.linalg
    from scipy import special

    x = np.asarray(x, dtype=np.float64)
    with np.errstate(divide="ignore"):
        log_x, log_y = np.log(x), np.log1p(-x)
    return _repaired(special.betainc(a, b, x), a, b, x, 1.0 - x, log_x, log_y)


def _betaincc(a: ArrayLike, b: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """SciPy's ``1 - I_x(a, b) = I_{1-x}(b, a)`` for whole ``a`` and ``b``, ``_repaired`` as
    that tail."""
    import scipy.linalg
    from scipy import special

    x = np.asarray(x, dtype=np.float64)
    with np.errstate(divide="ignore"):
        log_x, log_y = np.log(x), np.log1p(-x)
    return _repaired(special.betaincc(a, b, x), b, a, 1.0 - x, x, log_y, log_x)


def _binomial_cdf(k: ArrayLike, trials: ArrayLike, p: ArrayLike) -> NDArray[np.float64]:
    """SciPy's ``P(X <= k) = I_{1-p}(trials - k, k + 1)``, ``_repaired`` as that tail."""
    import scipy.spatial
    from scipy import stats

    tails = stats.binom.cdf(k, trials, p)
    k, p = np.asarray(k, dtype=np.float64), np.asarray(p, dtype=np.float64)
    with np.errstate(divide="ignore"):
        log_p, log_q = np.log(p), np.log1p(-p)
    return _repaired(tails, np.subtract(trials, k), k + 1.0, 1.0 - p, p, log_q, log_p)


def _binomial_sf(k: ArrayLike, trials: ArrayLike, p: ArrayLike) -> NDArray[np.float64]:
    """SciPy's ``P(X > k) = I_p(k + 1, trials - k)``, ``_repaired`` as that tail."""
    import scipy.spatial
    from scipy import stats

    tails = stats.binom.sf(k, trials, p)
    k, p = np.asarray(k, dtype=np.float64), np.asarray(p, dtype=np.float64)
    with np.errstate(divide="ignore"):
        log_p, log_q = np.log(p), np.log1p(-p)
    return _repaired(tails, k + 1.0, np.subtract(trials, k), p, 1.0 - p, log_p, log_q)


def _log_beta_tail_levels(
    u: NDArray[np.float64],
    i: NDArray[np.float64],
    n: int,
    log_q: NDArray[np.float64] | None = None,
    log_p: NDArray[np.float64] | None = None,
) -> NDArray:
    """The natural log of ``_beta_tail_levels``.

    A level below ``_LOG_BELOW`` is read again by ``_log_fraction``. Its lesser tail lies on
    ``u``'s side of the mean ``i / (n + 1)``: ``Beta(i, n + 1 - i)`` is log-concave, so each
    side of its mean has chance at least ``1 / e`` (Grünbaum 1960). With ``log_q``, each
    value's ``log(1 - u)`` given apart, the upper tail is read from it, as
    ``_beta_tail_levels`` reads ``q``: a value whose ``u`` rounds to 1 keeps a finite log. With
    ``log_p``, each ``log u``, the lower tail is read from it: a ``u`` float64 holds only as a
    subnormal, or as 0, keeps its log.
    """
    levels = _beta_tail_levels(u, i, n, None if log_q is None else np.exp(log_q))
    u, i = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(i, dtype=np.float64))
    given = None if log_q is None else np.broadcast_to(np.asarray(log_q, dtype=np.float64), u.shape)
    given_p = (
        None if log_p is None else np.broadcast_to(np.asarray(log_p, dtype=np.float64), u.shape)
    )

    def deep_log(deep: NDArray[np.bool_]) -> NDArray:
        ud, id_ = u[deep], i[deep]
        below = ud <= id_ / (n + 1.0)
        with np.errstate(divide="ignore"):
            log_u = np.log(ud) if given_p is None else given_p[deep]
            log1m_u = np.log1p(-ud) if given is None else given[deep]
        qd = 1.0 - ud if given is None else np.exp(log1m_u)
        side = (
            np.where(below, id_, n + 1.0 - id_),
            np.where(below, n + 1.0 - id_, id_),
            np.where(below, ud, qd),
            np.where(below, qd, ud),
            np.where(below, log_u, log1m_u),
            np.where(below, log1m_u, log_u),
        )
        return math.log(2.0) + _log_fraction(*side)[0]

    return _logs(levels, deep_log)


def _log_beta_quantile(a: NDArray, b: NDArray, log_p: float) -> NDArray[np.float64]:
    """``log x`` with ``log I_x(a, b) = log_p``, for a quantile below the mean of ``Beta(a, b)``.

    Newton's method in ``t = log x``. ``log X`` has a log-concave density, so ``log I_{e^t}`` is
    concave (Bagnoli and Bergstrom 2005, theorem 1), with slope ``F / y``, ``F`` the continued
    fraction. ``I_x(a, b) <= x^a / (a B(a, b))``, so the first step starts at or below the root
    and every later one rises to it. A step below ``sqrt(eps)`` relative leaves an error of
    about its square.
    """
    import scipy.linalg
    from scipy import special

    t = (log_p + np.log(a) + special.betaln(a, b)) / a
    live = np.flatnonzero(np.isfinite(t))
    for _ in range(_NEWTON_STEPS):
        if not live.size:
            break
        start = t[live]
        y = -np.expm1(start)
        log_tail, fraction = _log_fraction(a[live], b[live], np.exp(start), y, start, np.log(y))
        step = (log_p - log_tail) * y / fraction
        t[live] = start + step
        live = live[np.abs(step) > math.sqrt(_EPS) * np.maximum(1.0, np.abs(start))]
    return t


def _log_band_lower(n: int, log_level: float) -> NDArray[np.float64]:
    """The natural log of each lower edge of the band at local level ``exp(log_level)``: the
    ``exp(log_level) / 2`` quantile of ``Beta(i, n + 1 - i)``, ``i = 1..n``. The upper edges are
    one minus the lower ones reversed, ``1 - lower_{n + 1 - i}``.
    """
    i = np.arange(1, n + 1, dtype=np.float64)
    return _log_beta_quantile(i, n + 1.0 - i, log_level - math.log(2.0))


def _order_statistic_levels(
    u_sorted: NDArray[np.float64],
    *,
    resolve: int,
    log: bool = False,
    log_q: NDArray[np.float64] | None = None,
    log_p: NDArray[np.float64] | None = None,
) -> NDArray:
    """Each ``(replicates, n)`` ascending row's level, exact for its ``resolve`` smallest (in
    logs with ``log``, exact below float64's range too). A screen of end points and the
    ``_SCREEN_POINTS`` largest standardised deviations bounds each level; ``t`` is the
    ``resolve``-th smallest bound. Every point outside the band at ``2 t``, or whose edge level
    is below ``_EDGE_MARGIN t`` or not finite, is read, so a level at most ``t`` is exact and any
    other returns the next float above ``t``. Below the least normal float every point is read;
    with ``log``, those outside the band at ``2 t`` in logs (Newton edges good to ``1e-10``).
    With ``log_q`` (each ``log(1 - u)``), upper tails and edges are read on that side, the upper
    edge of rank ``i`` being one less the lower edge of rank ``n + 1 - i``: a ``u`` that rounds
    to 1 keeps its tail. With ``log_p`` (each ``log u``), lower tails and edges in logs are read
    from it: a ``u`` float64 holds only as a subnormal, or as 0, keeps its tail.
    """
    count, n = u_sorted.shape
    i = np.arange(1, n + 1, dtype=np.float64)
    side = None if log_q is None else np.asarray(log_q, dtype=np.float64)
    lower_side = None if log_p is None else np.asarray(log_p, dtype=np.float64)

    def tails(values: NDArray, ranks: NDArray, logs: NDArray | None, lows: NDArray | None):
        if logs is None and lows is None:
            return (_log_beta_tail_levels if log else _beta_tail_levels)(values, ranks, n)
        if log:
            return _log_beta_tail_levels(values, ranks, n, logs, lows)
        return _beta_tail_levels(values, ranks, n, None if logs is None else np.exp(logs))

    def part(values: NDArray | None, start: int) -> NDArray | None:
        return None if values is None else values[start : start + _SCREEN_BLOCK]

    def pick(values: NDArray | None, points: NDArray) -> NDArray | None:
        return None if values is None else np.take_along_axis(values, points, axis=1)

    def block_of(start: int) -> tuple[NDArray, NDArray | None, NDArray | None]:
        block = u_sorted[start : start + _SCREEN_BLOCK]
        return block, part(side, start), part(lower_side, start)

    def every_point(start: int) -> NDArray:
        block, logs, lows = block_of(start)
        return np.min(tails(block, i, logs, lows), axis=1)

    if n <= 2 + _SCREEN_POINTS:
        return np.min(tails(u_sorted, i, side, lower_side), axis=1)
    mean = i / (n + 1.0)
    sd = np.sqrt(i * (n + 1.0 - i) / ((n + 1.0) ** 2 * (n + 2.0)))
    bounds = np.empty(count)
    for start in range(0, count, _SCREEN_BLOCK):
        block, logs, lows = block_of(start)
        deviation = np.abs(block - mean) / sd
        largest = np.argpartition(-deviation, _SCREEN_POINTS - 1, axis=1)[:, :_SCREEN_POINTS]
        ends = np.broadcast_to([0, n - 1], (len(block), 2))
        points = np.concatenate([ends, largest], axis=1)
        values = np.take_along_axis(block, points, axis=1)
        found = tails(values, i[points], pick(logs, points), pick(lows, points))
        bounds[start : start + len(block)] = np.min(found, axis=1)
    target = float(np.partition(bounds, min(resolve, count) - 1)[min(resolve, count) - 1])
    if not (target > -math.inf if log else target >= _LEAST_NORMAL):
        return np.concatenate([every_point(start) for start in range(0, count, _SCREEN_BLOCK)])
    if log and target < math.log(_LEAST_NORMAL):
        log_lower = _log_band_lower(n, target + math.log(2.0))

        def inside(block: NDArray, logs: NDArray | None, lows: NDArray | None) -> NDArray:
            with np.errstate(divide="ignore"):
                upper_side = np.log1p(-block) if logs is None else logs
                lower_tail = np.log(block) if lows is None else lows
                return (lower_tail >= log_lower) & (upper_side >= log_lower[::-1])

    else:
        cut = math.exp(target) if log else target
        # An edge is trusted only by its own tail, so a missed inverse costs a read, not a level.
        lower, upper = _bounds(n, min(1.0, 2.0 * cut), repair=False)
        if side is None:
            trusted = _edge_levels(lower, upper, i, n) >= _EDGE_MARGIN * cut
        else:
            lower_tail = _betainc(i, n + 1.0 - i, lower)
            trusted = 2.0 * np.minimum(lower_tail, lower_tail[::-1]) >= _EDGE_MARGIN * cut
            with np.errstate(divide="ignore", invalid="ignore"):
                log_mirror = np.log(lower[::-1])

        def inside(block: NDArray, logs: NDArray | None, lows: NDArray | None) -> NDArray:
            upper_side = block <= upper if logs is None else logs >= log_mirror
            return (block >= lower) & upper_side & trusted

    levels = np.full(count, np.nextafter(target, np.inf))
    for start in range(0, count, _SCREEN_BLOCK):
        block, logs, lows = block_of(start)
        rows, columns = np.nonzero(~inside(block, logs, lows))
        least = np.full(len(block), np.inf)
        read = (None if v is None else v[rows, columns] for v in (logs, lows))
        np.minimum.at(least, rows, tails(block[rows, columns], i[columns], *read))
        exact = least <= target
        levels[start : start + len(block)][exact] = least[exact]
    return levels


def order_statistic_level(u_sorted: ArrayLike, *, log: bool = False) -> float:
    """Return the equal-local-levels statistic of ``n`` values sorted ascending.

    It is ``min_i 2 min(I_u(i, n + 1 - i), 1 - I_u(i, n + 1 - i))`` with ``I`` the
    regularised incomplete beta function: the least two-sided tail of any order statistic
    under its ``Beta(i, n + 1 - i)`` law. A sample leaves ``band_at_level(n, eta)`` exactly
    when this is below ``eta``, the decision Berk and Jones (1979) and Aldor-Noiman et al.
    (2013) make point by point. It is exact: every point whose tail could be the least is read
    (``_order_statistic_levels``).

    With ``log`` it is the statistic's natural log. That stays exact where the statistic itself
    falls below float64's range and returns 0, as it does for a few thousand values far from
    their law. A tail below the least normal float is then read in logs, through DiDonato and
    Morris's continued fraction (1992, Algorithm 708).

    Raises
    ------
    ValueError
        If the values are not one or more finite numbers in ``[0, 1]`` sorted ascending.
    """
    values = np.asarray(u_sorted, dtype=np.float64)
    if values.ndim != 1 or values.size < 1:
        raise ValueError("order_statistic_level needs a one-dimensional sample of one or more")
    if not np.all(np.isfinite(values) & (values >= 0.0) & (values <= 1.0)):
        raise ValueError("order_statistic_level: each value must be a probability in [0, 1]")
    if np.any(np.diff(values) < 0.0):
        raise ValueError("order_statistic_level: the values must be sorted ascending")
    return float(_order_statistic_levels(values[None, :], resolve=1, log=log)[0])


def _monte_carlo_rank(replicates: int, alpha: float) -> int:
    """Barnard's ``k = floor(alpha (B + 1))``; ``alpha (B + 1)`` one rounding below a whole
    number still counts as that number."""
    return math.floor(alpha * (replicates + 1) * (1.0 + 4.0 * 2.0**-53))


def _least_replicates(alpha: float) -> int:
    """The fewest replicates whose Barnard rank at ``alpha`` is 1 or more."""
    least = max(1, math.ceil(1.0 / alpha) - 1)
    while _monte_carlo_rank(least, alpha) < 1:
        least += 1
    return least


def monte_carlo_level(
    null_levels: ArrayLike, *, alpha: float, larger_is_extreme: bool = False
) -> float:
    """Return the level of a Monte Carlo test from ``B`` replicate statistics of its null.

    With ``k = floor(alpha (B + 1))`` it is the ``k``-th smallest replicate statistic, or the
    ``k``-th largest when ``larger_is_extreme``. An observed statistic exchangeable with the
    replicates falls strictly beyond it (below, or above) with chance ``k / (B + 1)``, at most
    ``alpha`` and exactly ``alpha`` when ``alpha (B + 1)`` is a whole number and the statistic
    has no ties (Barnard 1963). Tied with it, an observed statistic is not beyond it, so ties
    only make the test conservative. It reads ranks alone, so the statistics may be the natural
    logs ``log=True`` gives, which keep their order below float64's range; the level is then
    the log of the level. At 99 replicates and 5% it is the 5th. ``alpha`` lies in
    ``[1e-12, 0.5]``: from the least level ``bonferroni_binomial_band`` takes to one half, so
    the rank is at most ``(B + 1) / 2`` and names a replicate.

    Raises
    ------
    ValueError
        If the statistics are not a one-dimensional array without NaN, ``alpha`` lies outside
        ``[1e-12, 0.5]``, or there are too few replicates for any rank at ``alpha``.
    """
    values = np.asarray(null_levels, dtype=np.float64)
    level = float(alpha)
    if values.ndim != 1 or np.any(np.isnan(values)):
        raise ValueError("monte_carlo_level needs a one-dimensional array of statistics")
    if not _LEAST_ALPHA <= level <= 0.5:
        raise ValueError(f"monte_carlo_level: alpha must lie in [1e-12, 0.5]; got {alpha!r}")
    rank = _monte_carlo_rank(values.size, level)
    if rank < 1:
        raise ValueError(
            f"monte_carlo_level at alpha={level!r} needs at least {_least_replicates(level)} "
            f"replicates; got {values.size}"
        )
    ordered = np.sort(values)
    return float(ordered[-rank] if larger_is_extreme else ordered[rank - 1])


def _monte_carlo_order_statistic_level(
    u_sorted: NDArray[np.float64],
    *,
    alpha: float,
    log: bool = False,
    log_q: NDArray[np.float64] | None = None,
    log_p: NDArray[np.float64] | None = None,
) -> float:
    """``monte_carlo_level`` of the equal-local-levels statistics of a ``(replicates, n)`` block,
    each row one replicate's values sorted ascending; with ``log``, of their natural logs; with
    ``log_q``, each value's ``log(1 - u)``, the upper tails read from it, and with ``log_p``, each
    ``log u``, the lower tails in logs.

    It is exact: ``_order_statistic_levels`` resolves the rank Barnard's rule reads, and each
    row it leaves at a floor stands above every resolved one.
    """
    rank = _monte_carlo_rank(len(u_sorted), alpha)
    levels = _order_statistic_levels(
        u_sorted, resolve=max(rank, 1), log=log, log_q=log_q, log_p=log_p
    )
    return monte_carlo_level(levels, alpha=alpha)


def _least_count(
    trials: NDArray[np.float64], holds: Callable[[NDArray[np.int64]], NDArray[np.bool_]]
) -> NDArray[np.float64]:
    """The least count ``k`` in ``[0, trials]`` at which ``holds(k)``, cell by cell.

    ``holds`` is monotone in ``k`` and true at ``trials``. The bisection runs in integers: its
    midpoint ``low + (high - low) // 2`` lies below ``high`` while the interval is open, so
    every step shrinks it, and at most ``log2(trials) + 1`` steps end it, one probability per
    cell each.
    """
    low = np.zeros(trials.shape, dtype=np.int64)
    high = trials.astype(np.int64)
    while np.any(low < high):
        middle = low + (high - low) // 2
        met = holds(middle)
        high = np.where(met, middle, high)
        low = np.where(met, low, middle + 1)
    return low.astype(np.float64)


def _binomial_law(
    caller: str, trials: ArrayLike, probability: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``trials`` and ``probability`` broadcast together as float64, once they name binomial laws.

    Raises ``ValueError``, naming ``caller``, if a count of trials is not a whole number from 0
    to ``2**53 - 1`` or a probability lies outside ``[0, 1]``.
    """
    n_trials, p = np.broadcast_arrays(
        np.asarray(trials, dtype=np.float64), np.asarray(probability, dtype=np.float64)
    )
    whole = np.isfinite(n_trials) & (n_trials == np.floor(n_trials))
    if not np.all(whole & (n_trials >= 0) & (n_trials < 2.0**53)):
        raise ValueError(f"{caller}: trials must be whole numbers from 0 to 2**53 - 1")
    if not np.all((p >= 0.0) & (p <= 1.0)):
        raise ValueError(f"{caller}: each probability must lie in [0, 1]")
    return n_trials, p


def bonferroni_binomial_band(
    trials: ArrayLike,
    probability: ArrayLike,
    *,
    alpha: float = 0.05,
    cut: float | None = None,
    log: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return count bounds for ``m`` binomial cells that hold for all cells at once.

    Cell ``k``'s count is ``Binomial(trials[k], probability[k])``, and with
    ``cut = alpha / (2 m)`` its bounds are the ``cut`` and ``1 - cut`` quantiles of that law,
    each decided in its own tail: ``lower`` is the least count with ``P(X <= lower) >= cut``,
    so ``P(X < lower) < cut``, and ``upper`` the least with ``P(X > upper) <= cut``. So any
    cell leaves with chance at most ``alpha``, whatever the dependence between cells. Each
    tail is computed and compared with the cut in float64, so a tail equal to the cut to the
    last bit is decided in float64. ``trials`` and ``probability`` broadcast together, and the
    bounds take their shape.

    A given ``cut``, such as ``monte_carlo_level`` reads from replicates of
    ``binomial_cell_level``, replaces ``alpha / (2 m)``, and the band holds exactly the counts
    whose level reaches it: ``P(X <= k) >= cut`` and ``P(X >= k) >= cut``. So ``upper`` is
    then the least count with ``P(X > upper) < cut``, and a count leaves the band exactly when
    its ``binomial_cell_level`` is below ``cut``.

    With ``log``, ``cut`` is the natural log of the cut, as Barnard's rule reads it from
    ``binomial_cell_level(..., log=True)``, and each tail is compared with it in logs, so a cut
    below float64's range still decides every count.

    Raises
    ------
    ValueError
        If a count of trials is not a whole number from 0 to ``2**53 - 1``, a probability
        lies outside ``[0, 1]``, ``alpha`` is below ``1e-12`` or not below 1, ``cut`` lies
        outside ``[0, 1]`` (with ``log``, outside ``[-inf, 0]``), or ``log`` has no ``cut``.
    """
    level = float(alpha)
    if not _LEAST_ALPHA <= level < 1.0:
        raise ValueError(
            f"bonferroni_binomial_band: alpha must be at least 1e-12 and below 1; got {alpha!r}"
        )
    n_trials, p = _binomial_law("bonferroni_binomial_band", trials, probability)
    if log and (cut is None or not -math.inf <= float(cut) <= 0.0):
        raise ValueError(
            f"bonferroni_binomial_band: a log cut must lie in [-inf, 0]; got cut={cut!r}"
        )
    if not log and cut is not None and not 0.0 <= float(cut) <= 1.0:
        raise ValueError(f"bonferroni_binomial_band: cut must lie in [0, 1]; got {cut!r}")
    if n_trials.size == 0:
        return np.zeros(n_trials.shape), np.zeros(n_trials.shape)
    if cut is None:
        tail = level / (2.0 * n_trials.size)
        lower = _least_count(n_trials, lambda k: _binomial_cdf(k, n_trials, p) >= tail)
        upper = _least_count(n_trials, lambda k: _binomial_sf(k, n_trials, p) <= tail)
        return lower, upper
    given = float(cut)
    at_most, above = (
        (_log_binomial_at_most, _log_binomial_above) if log else (_binomial_cdf, _binomial_sf)
    )
    lower = _least_count(n_trials, lambda k: at_most(k, n_trials, p) >= given)
    # ``P(X > k) < cut`` holds at ``trials`` for any positive cut; at cut 0 every count is in.
    upper = _least_count(n_trials, lambda k: (above(k, n_trials, p) < given) | (k >= n_trials))
    return lower, upper


def _log_binomial_at_most(k: ArrayLike, trials: ArrayLike, p: ArrayLike) -> NDArray[np.float64]:
    """``log P(X <= k)`` for ``X ~ Binomial(trials, p)``: SciPy's tail, and below
    ``_LOG_BELOW`` the continued fraction of ``I_{1-p}(trials - k, k + 1)``, its lower tail."""
    k, trials, p = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (k, trials, p)))

    def deep_log(deep: NDArray[np.bool_]) -> NDArray:
        kd, nd, pd = k[deep], trials[deep], p[deep]
        with np.errstate(divide="ignore"):
            return _log_fraction(nd - kd, kd + 1.0, 1.0 - pd, pd, np.log1p(-pd), np.log(pd))[0]

    return _logs(_binomial_cdf(k, trials, p), deep_log)


def _log_binomial_at_least(k: ArrayLike, trials: ArrayLike, p: ArrayLike) -> NDArray[np.float64]:
    """``log P(X >= k)`` for ``X ~ Binomial(trials, p)``: SciPy's tail, and below
    ``_LOG_BELOW`` the continued fraction of ``I_p(k, trials - k + 1)``; above ``trials`` the
    chance is 0."""
    k, trials, p = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (k, trials, p)))

    def deep_log(deep: NDArray[np.bool_]) -> NDArray:
        nd, pd = trials[deep], p[deep]
        kd = np.minimum(k[deep], nd)
        with np.errstate(divide="ignore"):
            logs = _log_fraction(kd, nd - kd + 1.0, pd, 1.0 - pd, np.log(pd), np.log1p(-pd))[0]
        return np.where(k[deep] > nd, -np.inf, logs)

    return _logs(_binomial_sf(k - 1.0, trials, p), deep_log)


def _log_binomial_above(k: ArrayLike, trials: ArrayLike, p: ArrayLike) -> NDArray[np.float64]:
    """``log P(X > k) = log P(X >= k + 1)``."""
    return _log_binomial_at_least(np.asarray(k, dtype=np.float64) + 1.0, trials, p)


def _binomial_cell_levels(
    counts: ArrayLike, trials: ArrayLike, probability: ArrayLike, *, log: bool = False
) -> NDArray[np.float64]:
    """``min(P(X <= k), P(X >= k))`` of every count, its least over the last axis; with
    ``log``, its natural log, exact below float64's range too."""
    k = np.asarray(counts, dtype=np.float64)
    if log:
        tails = np.minimum(
            _log_binomial_at_most(k, trials, probability),
            _log_binomial_at_least(k, trials, probability),
        )
    else:
        tails = np.minimum(
            _binomial_cdf(k, trials, probability), _binomial_sf(k - 1.0, trials, probability)
        )
    return np.min(tails, axis=-1)


def binomial_cell_level(
    counts: ArrayLike, trials: ArrayLike, probability: ArrayLike, *, log: bool = False
) -> float:
    """Return the least one-sided binomial tail of ``m`` cell counts.

    Cell ``k``'s count is read against ``Binomial(trials[k], probability[k])`` by the lesser of
    ``P(X <= count)`` and ``P(X >= count)``; the statistic is the least over cells. A count
    leaves ``bonferroni_binomial_band(trials, probability, cut=c)`` exactly when its level is
    below ``c``, and with ``c = alpha / (2 m)`` that is the Bonferroni band's level.

    With ``log`` it is the statistic's natural log. That stays exact where the statistic itself
    falls below float64's range and returns 0, as it does for counts of a few thousand far from
    their law, and it reaches ``bonferroni_binomial_band(..., cut=c, log=True)`` the same way.

    Raises
    ------
    ValueError
        If there is no cell, a count of trials or a probability is one
        ``bonferroni_binomial_band`` refuses, or a count is not a whole number from 0 to its
        trials.
    """
    n_trials, p = _binomial_law("binomial_cell_level", trials, probability)
    k, n_trials, p = np.broadcast_arrays(np.asarray(counts, dtype=np.float64), n_trials, p)
    if k.size < 1:
        raise ValueError("binomial_cell_level needs at least one cell")
    if not np.all(np.isfinite(k) & (k == np.floor(k)) & (k >= 0.0) & (k <= n_trials)):
        raise ValueError(
            "binomial_cell_level: each count must be a whole number from 0 to its trials"
        )
    return float(np.min(_binomial_cell_levels(k.ravel(), n_trials.ravel(), p.ravel(), log=log)))


#: Rows a cell needs for its skewness band: D'Agostino's transform is stated from 8 rows.
MOMENT_MIN_ROWS = 8
#: Terms of the incomplete gamma's series or continued fraction at most. Where they are read,
#: below float64's range or from shape ``_OWN_LOWER_FROM`` and outside the uniform expansion's
#: region, each series term is at most 0.3 of the one before, so the series ends within 31 terms,
#: and the fraction within 6 (measured); one that has not converged by this many raises.
_GAMMA_TERMS = 200
#: Where the incomplete gamma's deep tails are read by the uniform expansion, and the terms of
#: its series in ``eta``: from shape 12 for ``0.3 <= t / a <= 2.35``, where ``|eta|`` is at most
#: about 1, Gil, Segura and Temme's (2012, section 2.5 and figure 2.1) region, in which they give
#: 25 terms for float64 accuracy.
_UNIFORM_FROM = 12.0
_UNIFORM_RATIOS = (0.3, 2.35)
_UNIFORM_TERMS = 25
#: The least shape at which the series' and the fraction's prefix is read in the ``Gamma*``
#: form, and the first five coefficients of Stirling's series ``log Gamma*(a) = sum_k B_2k /
#: (2k (2k - 1) a^(2k - 1))`` (DLMF 5.11.1), whose first omitted term is below ``1e-24`` there.
#: Below it the plain form's terms in a deep tail are at most 3 times the tail's log (measured).
_PREFIX_FROM = 100.0
_STIRLING = (1 / 12, -1 / 360, 1 / 1260, -1 / 1680, 1 / 1188)
#: Bisection steps of a chi-square edge in logs: 80 halvings narrow a bracket of ``log q`` a
#: million wide below ``1e-18``.
_EDGE_STEPS = 80
#: From shape ``_OWN_LOWER_FROM``, more than ``_OWN_LOWER_SDS`` standard deviations below the
#: mean, the lower incomplete gamma tail is ``_log_gamma_tail``'s, not SciPy's, and from that shape
#: so is every lower chi-square quantile. Against 40 digits SciPy 1.18's lower tail holds its log
#: to ``5e-15`` from 4.49 SDs below the mean up, at every shape from ``1e5`` to ``1e12``. Below 4.51
#: SDs it holds ``1.4e-14`` up to shape ``2e5`` and loses digits from ``2.5e5``: a relative
#: ``3e-8`` at ``5e5``, 25% at ``5e7`` and about a factor of 100 at ``1e12``, as its quantile does
#: (measured). ``_log_gamma_tail`` holds within ``3e-13`` across all of it. SciPy's upper tail and
#: upper quantile hold at every shape.
_OWN_LOWER_FROM = 1e5
_OWN_LOWER_SDS = 4.0


@dataclass(frozen=True)
class MomentBands:
    """Where the mean, SD and skewness of each cell's ``n`` iid ``N(0, 1)`` values lie.

    Each edge holds its own tail at ``cut``: ``|mean| <= mean_half``, ``sd_lower <= sd <=
    sd_upper`` and ``|skew| <= skew_half`` each fail on either side with chance ``cut`` (the
    skewness's to the accuracy of D'Agostino's transform). ``sd`` is the sample SD, with the
    ``n - 1`` divisor, and ``skew`` the moment ratio ``m3 / m2^(3/2)`` that
    ``scipy.stats.skew`` computes. An edge is NaN where its moment is not read: the mean below
    one row, the SD below two, the skewness below ``MOMENT_MIN_ROWS``. ``cut`` is float64's
    rounding of the per-tail level and ``log_cut`` its natural log, exact when the cut was given
    in logs. The arrays are read-only.
    """

    n: NDArray[np.int64]
    cut: float
    mean_half: NDArray[np.float64]
    sd_lower: NDArray[np.float64]
    sd_upper: NDArray[np.float64]
    skew_half: NDArray[np.float64]
    log_cut: float


def _moment_rows(caller: str, n: ArrayLike) -> NDArray[np.float64]:
    """``n`` as float64, once it names whole numbers of rows from 0 to ``2**53 - 1``."""
    rows = np.asarray(n, dtype=np.float64)
    whole = np.isfinite(rows) & (rows == np.floor(rows))
    if not np.all(whole & (rows >= 0.0) & (rows < 2.0**53)):
        raise ValueError(f"{caller}: n must be whole numbers of rows from 0 to 2**53 - 1")
    return rows


def _dagostino(n: NDArray[np.float64]) -> tuple[NDArray, NDArray, NDArray]:
    """The constants of D'Agostino's skewness transform at ``n`` rows, NaN below
    ``MOMENT_MIN_ROWS``: ``Z = delta asinh(g1 scale / alpha)``, with ``scale``, ``delta`` and
    ``alpha`` as ``scipy.stats.skewtest`` forms them (D'Agostino et al. 1990)."""
    m = np.where(n >= MOMENT_MIN_ROWS, n, np.nan)
    with np.errstate(invalid="ignore"):
        scale = np.sqrt((m + 1.0) * (m + 3.0) / (6.0 * (m - 2.0)))
        beta2 = (
            3.0
            * (m**2 + 27.0 * m - 70.0)
            * (m + 1.0)
            * (m + 3.0)
            / ((m - 2.0) * (m + 5.0) * (m + 7.0) * (m + 9.0))
        )
        w2 = np.sqrt(2.0 * (beta2 - 1.0)) - 1.0
        delta = 1.0 / np.sqrt(0.5 * np.log(w2))
        alpha = np.sqrt(2.0 / (w2 - 1.0))
    return scale, delta, alpha


def _log_gamma_series(a: NDArray, t: NDArray) -> NDArray[np.float64]:
    """``log P(a, t)`` less its prefix ``log(t^a e^-t / Gamma(a))``: the log of the regularised
    lower incomplete gamma's series ``sum_j t^j / (a (a + 1) ... (a + j))`` (DLMF 8.7.1; Press et
    al., *Numerical Recipes*, section 6.2), for ``t`` below ``a``, where each term falls by ``t /
    (a + j)``.

    Raises
    ------
    FloatingPointError
        If the series has not converged within ``_GAMMA_TERMS`` terms.
    """
    term = 1.0 / a
    total = term.copy()
    live = np.arange(a.size)
    for j in range(1, _GAMMA_TERMS + 1):
        term[live] *= t[live] / (a[live] + j)
        total[live] += term[live]
        live = live[term[live] > _EPS * total[live]]
        if not live.size:
            break
    else:
        raise FloatingPointError(
            f"log P(a, t): the series did not converge in {_GAMMA_TERMS} terms at "
            f"a={a[live[0]]!r}, t={t[live[0]]!r}"
        )
    return np.log(total)


def _log_gamma_fraction(a: NDArray, t: NDArray) -> NDArray[np.float64]:
    """``log Q(a, t)`` less its prefix ``log(t^a e^-t / Gamma(a))``: the log of Legendre's continued
    fraction ``1 / (t + 1 - a - 1 (1 - a) / (t + 3 - a - 2 (2 - a) / ...))`` (DLMF 8.9.2), by the
    modified Lentz method (*Numerical Recipes*, section 6.2), for ``t`` above ``a``, where it
    converges within a few terms. From ``t + 1 - a = 1 / _LEAST_NORMAL`` on, where Lentz's ``1 /
    b`` would be subnormal, it is its first convergent ``1 / (t + 1 - a)``, whose relative error
    ``|1 - a| / (t + 1 - a)^2`` is far below ``u``. It raises ``FloatingPointError`` if the
    fraction has not converged within ``_GAMMA_TERMS`` terms.
    """
    floor = _LEAST_NORMAL / _EPS
    b = t + 1.0 - a
    c = np.full(a.shape, 1.0 / floor)
    d = 1.0 / b
    h = d.copy()
    live = np.flatnonzero(b < 1.0 / _LEAST_NORMAL)
    for i in range(1, _GAMMA_TERMS + 1):
        an = -i * (i - a[live])
        b[live] += 2.0
        dl = an * d[live] + b[live]
        cl = b[live] + an / c[live]
        d[live] = 1.0 / np.where(np.abs(dl) < floor, floor, dl)
        c[live] = np.where(np.abs(cl) < floor, floor, cl)
        step = d[live] * c[live]
        h[live] *= step
        live = live[np.abs(step - 1.0) > _EPS]
        if not live.size:
            break
    else:
        raise FloatingPointError(
            f"log Q(a, t): the continued fraction did not converge in {_GAMMA_TERMS} terms at "
            f"a={a[live[0]]!r}, t={t[live[0]]!r}"
        )
    return np.log(h)


def _log_gamma_prefix(a: NDArray, t: NDArray, log_t: NDArray) -> NDArray[np.float64]:
    """``log(t^a e^-t / Gamma(a))``, the series' and the fraction's prefix, ``log_t`` the log of
    ``t``. From shape ``_PREFIX_FROM`` it is ``log(a / (2 pi)) / 2 - a eta^2 / 2 - log
    Gamma*(a)`` (Gil, Segura and Temme 2012, eq. 2.4), with ``a eta^2 / 2 = _gamma_exponent(a, t,
    log_t)`` and ``log Gamma*(a)`` by ``_STIRLING``: the plain form's terms are near ``a log a``
    there, and their cancellation to the tail's log loses about ``u a log a``."""
    import scipy.linalg
    from scipy import special

    large = a >= _PREFIX_FROM
    if np.all(large):
        inverse = 1.0 / a
        square = inverse * inverse
        stirling = np.full(a.shape, _STIRLING[-1])
        for coefficient in reversed(_STIRLING[:-1]):
            stirling = stirling * square + coefficient
        return 0.5 * np.log(a / (2.0 * np.pi)) - _gamma_exponent(a, t, log_t) - stirling * inverse
    out = a * log_t - t - special.gammaln(a)
    if np.any(large):
        out[large] = _log_gamma_prefix(a[large], t[large], log_t[large])
    return out


@functools.cache
def _uniform_coefficients() -> NDArray[np.float64]:
    """``d_0, ..., d_(N+1)`` at ``N = _UNIFORM_TERMS``, the coefficients of ``eta / (lambda - 1)
    = sum_n d_n eta^n`` (Gil, Segura and Temme 2012, eq. 2.36), ``eta`` as in
    ``_gamma_exponent``.

    With ``lambda - 1 = sum_n alpha_n eta^n`` (DLMF 8.12.13), ``d_0 = 1``, ``d_1 = -1/3`` and
    ``d_n = (n + 1) alpha_(n+1)`` from ``n = 2`` (DLMF 8.12.12, whose ``d_(0,n)`` is ``d_(n+1)``
    here). ``(lambda - 1) d lambda / d eta = eta lambda`` (DLMF 8.12.2) gives the ``alpha_n`` term
    by term from ``alpha_1 = 1``: ``(n + 1) alpha_n = alpha_(n-1) - sum_(i=2)^(n-1) (n + 1 - i)
    alpha_i alpha_(n+1-i)``.
    """
    alpha = [0.0, 1.0]
    for n in range(2, _UNIFORM_TERMS + 3):
        rest = sum((n + 1 - i) * alpha[i] * alpha[n + 1 - i] for i in range(2, n))
        alpha.append((alpha[n - 1] - rest) / (n + 1))
    return np.array(
        [1.0, -1.0 / 3.0] + [(n + 1) * alpha[n + 1] for n in range(2, _UNIFORM_TERMS + 2)]
    )


def _gamma_exponent(a: NDArray, t: NDArray, log_t: NDArray) -> NDArray[np.float64]:
    """``a (lambda - 1 - log lambda)`` at ``lambda = t / a``, which is ``a eta^2 / 2`` (DLMF
    8.12.1), ``log_t`` the log of ``t``: Loader's deviance ``_deviance(a, t)`` near ``t = a``,
    where the direct form cancels, and ``a (sigma - log lambda)``, ``sigma = (t - a) / a``, away
    from it. There ``log lambda`` is ``log1p(sigma)`` from ``lambda = 1/2``, and below it ``log(t
    / a)``, or ``log t - log a`` where ``t / a`` is not a normal float, so ``lambda`` keeps its
    digits; each form is within a few roundings of exact."""
    sigma = (t - a) / a
    ratio = t / a
    with np.errstate(divide="ignore", invalid="ignore"):
        below = np.where(ratio >= _LEAST_NORMAL, np.log(ratio), log_t - np.log(a))
        out = a * (sigma - np.where(sigma >= -0.5, np.log1p(sigma), below))
    near = np.abs(t - a) < 0.1 * (t + a)
    if np.any(near):
        out[near] = _deviance(a[near], t[near], log_t[near])
    return out


def _log_gamma_uniform(
    a: NDArray, t: NDArray, exponent: NDArray, upper: bool
) -> NDArray[np.float64]:
    """``log Q(a, t)`` when ``upper``, else ``log P(a, t)``, by Temme's uniform expansion in its
    region (``_UNIFORM_FROM``), with ``exponent = _gamma_exponent(a, t)``.

    ``Q = erfc(eta sqrt(a / 2)) / 2 + e^(-a eta^2 / 2) S_a(eta) / sqrt(2 pi a)`` (DLMF 8.12.3-8.12.7;
    Temme 1979), so ``log Q = -a eta^2 / 2 - log(2 pi a) / 2 + log(sqrt(pi a / 2) erfcx(eta
    sqrt(a / 2)) + S_a)``, and ``log P`` the same with ``-eta`` and ``-S_a``. ``S_a`` is Gil,
    Segura and Temme's (2012, section 2.5) series ``sum_n beta_n eta^n / Gamma*(a)``, with
    ``beta_n = (n + 2) beta_(n+2) / a + d_(n+1)`` backward from zero and ``Gamma*(a) = 1 + beta_1
    / a``. Below the transition both terms are positive; above it they differ by a factor of
    about ``(lambda - 1) / eta``, at most 1.36, so the sum does not cancel.
    """
    import scipy.linalg
    from scipy import special

    eta = np.sign(t - a) * np.sqrt(2.0 * exponent / a)
    d = _uniform_coefficients()
    later, last, total = np.zeros(a.shape), np.zeros(a.shape), np.zeros(a.shape)
    for n in range(_UNIFORM_TERMS, -1, -1):
        beta = (n + 2) * later / a + d[n + 1]
        total = total * eta + beta
        later, last = last, beta
    # The recursion ends with ``last = beta_0`` and ``later = beta_1``.
    series = a / (a + later) * total
    sign = 1.0 if upper else -1.0
    head = np.sqrt(0.5 * np.pi * a) * special.erfcx(sign * eta * np.sqrt(0.5 * a))
    return -exponent - 0.5 * np.log(2.0 * np.pi * a) + np.log(head + sign * series)


def _log_gamma_tail(a: NDArray, t: NDArray, log_t: NDArray, upper: bool) -> NDArray[np.float64]:
    """``log Q(a, t)`` when ``upper``, else ``log P(a, t)``, for a tail below float64's range or a
    lower tail below the mean from shape ``_OWN_LOWER_FROM``, ``log_t`` the log of ``t``, by Gil,
    Segura and Temme's (2012) choice of method: the uniform
    expansion in its region (``_UNIFORM_FROM``), and the fraction or the series elsewhere. Near
    ``t = a`` the series needs terms in proportion to ``sqrt(a)``. At ``t = inf``, past
    float64's range, the upper tail's log is ``-inf``."""
    low, high = _UNIFORM_RATIOS
    ratio = t / a
    uniform = (a >= _UNIFORM_FROM) & (ratio >= low) & (ratio <= high)
    out = np.full(a.shape, -np.inf)
    if np.any(uniform):
        au, tu = a[uniform], t[uniform]
        out[uniform] = _log_gamma_uniform(au, tu, _gamma_exponent(au, tu, log_t[uniform]), upper)
    if np.any(other := ~uniform & np.isfinite(t)):
        form = _log_gamma_fraction if upper else _log_gamma_series
        prefix = _log_gamma_prefix(a[other], t[other], log_t[other])
        out[other] = prefix + form(a[other], t[other])
    return out


def _log_chi2_tails(
    q: ArrayLike, k: ArrayLike, log_q: ArrayLike | None = None
) -> tuple[NDArray, NDArray]:
    """``log P(X <= q)`` and ``log P(X >= q)`` for ``X`` chi-square on ``k`` degrees: SciPy's
    tails, and each below ``_LOG_BELOW`` read again in logs by ``_log_gamma_tail``, at ``a = k /
    2`` and ``t = q / 2``. A tail that small lies on its own side of the mean, where its form
    converges. From shape ``_OWN_LOWER_FROM``, more than ``_OWN_LOWER_SDS`` SDs below the mean,
    the lower tail is ``_log_gamma_tail``'s at every size, and the upper tail, near 1 there, its
    complement.

    ``log_q``, where given, is ``log q``, and gives ``t`` wherever ``q / 2`` is not a normal
    float, as when ``q`` was formed from an SD whose square leaves float64's range: ``log t =
    log_q - log 2`` and ``t = exp(log t)``. A ``t`` below the least normal float has its lower
    tail read in logs, from ``log t``, and one past float64's range an upper tail of 0.
    """
    import scipy.linalg
    from scipy import special

    q, k = np.broadcast_arrays(np.asarray(q, dtype=np.float64), np.asarray(k, dtype=np.float64))
    a, t = k / 2.0, q / 2.0
    with np.errstate(divide="ignore"):
        log_t = np.log(t)
    if log_q is not None:
        lost = (t < _LEAST_NORMAL) | np.isinf(t)
        log_t = np.where(lost, np.asarray(log_q, dtype=np.float64) - math.log(2.0), log_t)
        with np.errstate(over="ignore"):
            t = np.where(lost, np.exp(log_t), t)

    def lower(deep: NDArray[np.bool_]) -> NDArray:
        return _log_gamma_tail(a[deep], t[deep], log_t[deep], upper=False)

    def upper(deep: NDArray[np.bool_]) -> NDArray:
        return _log_gamma_tail(a[deep], t[deep], log_t[deep], upper=True)

    own = (a >= _OWN_LOWER_FROM) & (t < a - _OWN_LOWER_SDS * np.sqrt(a))
    scipy_read = ~own
    lower_read = scipy_read & ~(t < _LEAST_NORMAL)
    # A lower tail of 0 is read in logs; an upper tail of 1 is not, and is its complement here.
    below, above = np.zeros(a.shape), np.ones(a.shape)
    below[lower_read] = special.gammainc(a[lower_read], t[lower_read])
    above[scipy_read] = special.gammaincc(a[scipy_read], t[scipy_read])
    log_below, log_above = _logs(below, lower), _logs(above, upper)
    log_above[own] = np.log(-np.expm1(log_below[own]))
    return log_below, log_above


def _log_chi2_lower_quantile(k: NDArray, log_cut: float) -> NDArray[np.float64]:
    """``log q`` at which ``_log_chi2_tails``'s lower tail on ``k`` degrees is ``log_cut``, for a
    cut float64 holds as a normal float, at most 1/2, and ``k / 2`` from ``_OWN_LOWER_FROM``, by
    Newton's method in ``log q``.

    The log of a chi-square variable has a log-concave density, so its log CDF is concave in
    ``log q`` (Bagnoli and Bergstrom 2005, theorem 1): each Newton step lands at or below the root,
    and from there the steps rise to it. The start is Wilson and Hilferty's (1931) cube-root
    normal approximation, positive at these degrees for every such cut, and the slope is ``d log
    P / d log t = t^a e^-t / (Gamma(a) P)``, the prefix over the tail. Gil, Segura and Temme
    (2012, section 3) invert from a close start the same way.
    """
    import scipy.linalg
    from scipy import special

    a, h = k / 2.0, 2.0 / (9.0 * k)
    s = np.log(k) + 3.0 * np.log1p(special.ndtri_exp(log_cut) * np.sqrt(h) - h)
    for _ in range(_NEWTON_STEPS):
        log_t = s - math.log(2.0)
        log_p = _log_chi2_tails(np.exp(s), k, s)[0]
        step = (log_cut - log_p) * np.exp(log_p - _log_gamma_prefix(a, np.exp(log_t), log_t))
        s = s + step
        if np.all(np.abs(step) <= _EPS * np.abs(s)):
            break
    return s


def _sd_edges(k: NDArray[np.float64], cut: float, log_cut: float) -> tuple[NDArray, NDArray]:
    """The SD's edges ``sqrt(q / k)``, ``q`` the ``cut`` and ``1 - cut`` quantiles of chi-square
    on each ``k`` degrees and ``log_cut`` the cut's natural log: from SciPy's inverse while the
    cut and ``q`` are normal floats, and otherwise ``exp((log q - log k) / 2)``, ``log q`` found
    by bisection on ``_log_chi2_tails``, as float64 can hold an edge whose ``q`` it cannot; at cut
    0 they are 0 and inf. From shape ``k / 2 = _OWN_LOWER_FROM`` a lower edge at a normal cut is
    ``_log_chi2_lower_quantile``'s. Each bracket holds its root. ``P(a, t) <= t^a / Gamma(a + 1)`` puts the lower edge above
    ``t = (cut Gamma(a + 1))^(1 / a)``, and a cut below 1/2 puts it below the median, so below
    ``4 k``. Below ``_LOG_BELOW`` ``k / 4`` lies below the upper edge, and ``q = 4 (k + |log
    cut|)`` above that, as ``log Q(a, t) <= log cut`` there. The upper bracket still doubles
    until its tail holds the cut.
    """
    import scipy.linalg
    import scipy.spatial
    from scipy import special, stats

    def edge(start: NDArray, stop: NDArray, side: int, rows=slice(None)) -> NDArray:
        for _ in range(_EDGE_STEPS):
            middle = 0.5 * start + 0.5 * stop
            with np.errstate(over="ignore"):
                tail = _log_chi2_tails(np.exp(middle), k[rows], middle)[side]
            # The lower tail rises with q, the upper falls: each keeps the half that holds the cut.
            past = tail > log_cut if side == 0 else tail < log_cut
            start, stop = np.where(past, start, middle), np.where(past, middle, stop)
        return np.exp(0.5 * (0.5 * start + 0.5 * stop - np.log(k[rows])))

    if log_cut == -math.inf:
        return np.zeros(k.shape), np.full(k.shape, np.inf)
    a = k / 2.0
    # A bracket below float64's range is -inf, where the edge is 0.
    with np.errstate(over="ignore"):
        low = math.log(2.0) + (log_cut + special.gammaln(a + 1.0)) / a
    if cut >= _LOG_BELOW:
        own = k >= 2.0 * _OWN_LOWER_FROM
        q = np.zeros(k.shape)
        q[~own] = stats.chi2.ppf(cut, k[~own])
        lower = np.sqrt(q / k)
        if np.any(lost := ~own & (q < _LEAST_NORMAL)):
            lower[lost] = edge(low[lost], np.log(4.0 * k[lost]), 0, lost)
        if np.any(own):
            log_q = _log_chi2_lower_quantile(k[own], log_cut)
            lower[own] = np.exp(0.5 * (log_q - np.log(k[own])))
        return lower, np.sqrt(stats.chi2.isf(cut, k) / k)
    high = math.log(4.0) + np.log(k - log_cut)
    with np.errstate(over="ignore"):
        while np.any(stuck := _log_chi2_tails(np.exp(high), k, high)[1] > log_cut):
            high = np.where(stuck, high + math.log(2.0), high)
    return edge(low, np.log(4.0 * k), 0), edge(np.log(k / 4.0), high, 1)


def normal_moment_bands(
    n: ArrayLike,
    *,
    alpha: float = 0.05,
    cells: int | None = None,
    cut: float | None = None,
    log: bool = False,
) -> MomentBands:
    """Return the null bands of the mean, SD and skewness of cells of iid ``N(0, 1)`` values.

    Cell ``k`` holds ``n[k]`` values. Each edge is its moment's ``cut`` quantile on either side:
    the mean's ``Phi^{-1}(1 - cut) / sqrt(n)``, the SD's ``sqrt(q / (n - 1))`` at the ``cut`` and
    ``1 - cut`` quantiles ``q`` of chi-square on ``n - 1`` degrees, and the skewness's
    ``alpha_d sinh(z / delta) / scale`` at ``z = Phi^{-1}(1 - cut)``, D'Agostino's transform
    inverted. ``cut`` defaults to ``alpha / (2 cells 3)``, Bonferroni over three moments in each
    of ``cells`` cells (``n``'s size by default), so a view of them all is left with chance at
    most ``alpha``. A given ``cut``, such as ``monte_carlo_level`` reads from replicates of
    ``normal_moment_levels``, replaces it; a moment then leaves its band exactly when its level
    is below ``cut``. With ``log``, ``cut`` is the cut's natural log, and below twice the least
    normal float each SD edge is found in logs, as is any SD edge whose chi-square quantile
    float64 cannot hold as a normal float, and the lower SD edge from 200,001 rows, where SciPy's
    chi-square quantile loses digits.

    Raises
    ------
    ValueError
        If ``n`` is not whole numbers of rows, ``alpha`` lies outside ``[1e-12, 1)``, ``cells``
        is below one, ``cut`` lies outside ``[0, 0.5]`` (with ``log``, its log outside
        ``[-inf, log 0.5]``), or ``log`` has no ``cut``.
    """
    import scipy.linalg
    from scipy import special

    rows = _moment_rows("normal_moment_bands", n)
    level = float(alpha)
    if not _LEAST_ALPHA <= level < 1.0:
        raise ValueError(f"normal_moment_bands: alpha must lie in [1e-12, 1); got {alpha!r}")
    if cut is None:
        if log:
            raise ValueError("normal_moment_bands: log needs a cut")
        count = rows.size if cells is None else operator.index(cells)
        if count < 1:
            raise ValueError(f"normal_moment_bands needs at least one cell; got cells={cells!r}")
        value = level / (2.0 * count * 3.0)
        log_cut = math.log(value)
    else:
        given = float(cut)
        bounds = (-math.inf, math.log(0.5)) if log else (0.0, 0.5)
        if not bounds[0] <= given <= bounds[1]:
            raise ValueError(
                f"normal_moment_bands: cut must lie in [0, 0.5], with log its log; got {cut!r}"
            )
        with np.errstate(divide="ignore"):
            log_cut = given if log else float(np.log(given))
        value = math.exp(given) if log else given
    # A cut float64 holds as a normal float is read as given; below that, from its log.
    z = -special.ndtri(value) if value >= _LOG_BELOW else -special.ndtri_exp(log_cut)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_half = np.where(rows >= 1.0, z / np.sqrt(rows), np.nan)
        k = np.where(rows >= 2.0, rows - 1.0, np.nan)
        read = np.isfinite(k)
        sd_lower, sd_upper = np.full(rows.shape, np.nan), np.full(rows.shape, np.nan)
        if np.any(read):
            sd_lower[read], sd_upper[read] = _sd_edges(k[read], value, log_cut)
        scale, delta, alpha_d = _dagostino(rows)
        skew_half = alpha_d * np.sinh(z / delta) / scale
    counts = rows.astype(np.int64)
    for array in (counts, mean_half, sd_lower, sd_upper, skew_half):
        array.setflags(write=False)
    return MomentBands(
        n=counts,
        cut=value,
        mean_half=mean_half,
        sd_lower=sd_lower,
        sd_upper=sd_upper,
        skew_half=skew_half,
        log_cut=log_cut,
    )


def normal_moment_levels(
    n: ArrayLike, mean: ArrayLike, sd: ArrayLike, skew: ArrayLike, *, log: bool = False
) -> NDArray[np.float64]:
    """Return each cell's least one-sided tail over its mean, SD and skewness, under iid N(0, 1).

    The tails are ``Phi(-|mean| sqrt(n))``, the lesser chi-square tail of ``(n - 1) sd^2`` on
    ``n - 1`` degrees, and ``Phi(-|Z|)`` of the skewness's D'Agostino ``Z``. A moment
    ``normal_moment_bands`` does not read (too few rows, or a NaN moment) has no tail, and a cell
    without one is 1. A moment leaves ``normal_moment_bands(n, cut=c)`` exactly when its tail is
    below ``c``, so the least over a view's cells is the statistic whose replicates Barnard's rule
    reads a view's cut from. The arrays broadcast together; the result takes their shape.

    With ``log`` it is the natural log of each, exact below float64's range: ``log_ndtr`` for
    the mean and the skewness, and the chi-square's tails read in logs for the SD. Without it
    each level is its log's exponential, so a level below float64's normal range keeps the value
    float64 holds, subnormal ones included. Either way, where ``(n - 1) sd^2`` leaves float64's
    normal range its log carries it, so every finite SD has its tail, which is 0, ``-inf`` in
    logs, only where it lies below float64's range.
    """
    import scipy.linalg
    from scipy import special

    rows = _moment_rows("normal_moment_levels", n)
    rows, mean, sd, skew = np.broadcast_arrays(
        rows, *(np.asarray(value, dtype=np.float64) for value in (mean, sd, skew))
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        tails = [np.where(rows >= 1.0, special.log_ndtr(-np.abs(mean) * np.sqrt(rows)), np.nan)]
        k = np.where(rows >= 2.0, rows - 1.0, np.nan)
        read = np.isfinite(k) & np.isfinite(sd)
        spread = np.full(rows.shape, np.nan)
        # (n - 1) sd^2 as (k sd) sd keeps its digits wherever it is a normal float, and its log,
        # read where it is not, holds every finite SD.
        q = k[read] * sd[read] * sd[read]
        log_q = np.log(k[read]) + 2.0 * np.log(np.abs(sd[read]))
        spread[read] = np.minimum(*_log_chi2_tails(q, k[read], log_q))
        tails.append(spread)
        scale, delta, alpha_d = _dagostino(rows)
        tails.append(special.log_ndtr(-np.abs(delta * np.arcsinh(skew * scale / alpha_d))))
    stacked = np.stack(tails)
    # A moment with no tail is not read; a cell with none at all has level 1.
    least = np.min(np.where(np.isnan(stacked), np.inf, stacked), axis=0)
    least = np.where(np.isinf(least) & (least > 0), 0.0, least)
    return least if log else np.exp(least)


__all__ = [
    "MOMENT_MIN_ROWS",
    "MomentBands",
    "UniformBand",
    "band_at_level",
    "binomial_cell_level",
    "bonferroni_binomial_band",
    "equal_local_levels_band",
    "monte_carlo_level",
    "normal_moment_bands",
    "normal_moment_levels",
    "order_statistic_level",
]
