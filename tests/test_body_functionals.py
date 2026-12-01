"""Body functionals owned by the severity families, against the splice and independent quadrature."""

from __future__ import annotations

import math

import mpmath
import numpy as np
import pytest
from scipy import integrate, stats

from superglm import GammaLS, GeneralizedGammaLSS, LogNormalLS
from superglm.distributional import splice
from superglm.distributional.kernels.generalized_gamma import (
    GeneralizedGammaDomainError,
    GeneralizedGammaMeanDomainError,
)

U = 100.0


def _assert_bitwise(actual, expected):
    actual, expected = (np.asarray(value, dtype=np.float64) for value in (actual, expected))
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


# Rows exercise the ordinary laws, the deep left (Gamma CDF below float64 at u), a shifted
# mean that overflows, a heavy coefficient of variation and a nearly degenerate law.
_BITWISE_CASES = {
    "gamma": (
        GammaLS(),
        [[60.0, 1 / math.sqrt(3)], [0.2, 1 / math.sqrt(2)], [1000.0, 1 / math.sqrt(1000)]]
        + [[1e308, 2.0], [5.0, 3.0], [100.0, 1e-3]],
    ),
    "log-normal mean": (LogNormalLS(), [[1.0, 0.1], [50.0, 1.0], [1e20, 1.0], [99.0, 0.02]]),
    "log-normal location": (
        LogNormalLS(parametrisation="location"),
        [[0.0, 0.1], [np.log(50.0), 1.0], [np.log(U) + 42, 1.0], [np.log(99.0), 0.02]],
    ),
}


@pytest.mark.parametrize("case", list(_BITWISE_CASES))
def test_gamma_and_log_normal_functionals_equal_the_splice_routines_bitwise(case):
    family, rows = _BITWISE_CASES[case]
    theta = np.array(rows)
    n = len(theta)
    mean = family.default_prediction(theta)
    # The whole body, a narrow layer at the mean, the far tail and the deep left.
    windows = [
        (0.0, U),
        (mean * (1 - 1e-9), mean * (1 + 1e-9)),
        (np.minimum(mean, 1e298) * 30, np.minimum(mean, 1e298) * 60),
        (np.minimum(mean, U) * 1e-6, np.minimum(mean, U) * 2e-6),
        (np.full(n, 0.9), np.full(n, 0.9 + 1e-10)),
    ]
    for lower, upper in windows:
        _assert_bitwise(
            family.log_partial_moment(lower, upper, theta),
            splice._log_body_moment(family, lower, upper, theta),
        )

    log_norm = splice._log_window(family, 0.0, U, theta)
    levels = [np.log(r) + log_norm for r in (1e-300, 1e-12, 0.3, 0.5, 0.999999, 1.0)]
    levels += [np.full(n, v) for v in (-1e5, -2000.0, -800.0, -700.0, -0.5, -1e-20)]
    for log_p in levels:
        _assert_bitwise(
            family.quantile_from_log_probability(log_p, theta, U),
            splice._body_quantile(family, log_p, theta, U),
        )

    # Narrow windows at the mean, in the deep left and beside u, as the splice's fallback reads.
    starts = np.concatenate(
        [mean * (1 - 1e-6), np.full(n, 0.9), np.full(n, 25.0), np.full(n, 68.0)]
    )
    widths = np.repeat([1e-6, 1e-10, 3e-7, 5e-5], n) * np.concatenate([mean, np.ones(3 * n)])
    params = np.tile(theta, (4, 1))
    got = family.log_window_mean_excess(starts, widths, params)
    expected = [
        splice._log_ramp_mean(family, float(a), float(w), row)
        for a, w, row in zip(starts, widths, params, strict=True)
    ]
    _assert_bitwise(got, expected)


def _log_pdf(y, mu, sigma, q):
    """Prentice generalized gamma log density in location coordinates (``q = 0`` log-normal)."""
    w = (mpmath.log(y) - mu) / sigma
    if q == 0:
        return -w * w / 2 - mpmath.log(sigma * y) - mpmath.log(2 * mpmath.pi) / 2
    k = 1 / q**2
    return (
        mpmath.log(abs(q))
        + k * mpmath.log(k)
        - mpmath.loggamma(k)
        + k * (q * w - mpmath.exp(q * w))
        - mpmath.log(sigma * y)
    )


def _log_mean(mu, sigma, q):
    if q == 0:
        return mu + sigma**2 / 2
    k = 1 / q**2
    return mu - sigma / q * mpmath.log(k) + mpmath.loggamma(k + sigma / q) - mpmath.loggamma(k)


def _log_slope(s, mu, sigma, q):
    """``d/ds log(y^2 f(y))`` at ``s = log y``, where ``y f(y) dy = y^2 f(y) ds``."""
    w = (s - mu) / sigma
    return 1 - w / sigma * (mpmath.expm1(q * w) / (q * w) if q * w else 1)


def _panels(a, b, mu, sigma, q):
    """Quadrature panels on ``s = log y`` for the window ``(a, b]``.

    They grow by fours from each end, starting at the width the integrand's log slope sets
    there, so a far-tail window, whose mass sits in a sliver at one end, is resolved.  The
    law's centre and spread inside the window are panel ends too.  ``a = 0`` starts 60 scales
    below the centre, where no tested law keeps 1e-15 of its mean.
    """
    lo = mpmath.log(a) if a > 0 else mpmath.mpf(mu - 60 * sigma)
    hi = mpmath.log(b)
    inside = (mu + sigma * z for z in (-12, -6, -3, -1, 0, 1, 3, 6))
    points = {lo, hi, *(mpmath.mpf(t) for t in inside if lo < t < hi)}
    for end, inward in ((lo, 1), (hi, -1)):
        step = 1 / max(abs(_log_slope(end, mu, sigma, q)), 1)
        while step < hi - lo:
            points.add(end + inward * step)
            step *= 4
    return sorted(points)


def _quad_log_moment(a, b, mu, sigma, q):
    """``log`` of the integral of ``y f(y)`` over ``(a, b]``, by mpmath quadrature in ``log y``.

    mpmath stops on an absolute error, so the integrand is scaled to 1 at its largest panel end.
    """
    panels = _panels(a, b, mu, sigma, q)
    log_integrand = lambda s: 2 * s + _log_pdf(mpmath.exp(s), mu, sigma, q)  # noqa: E731
    shift = max(log_integrand(s) for s in panels)
    scaled = mpmath.quad(lambda s: mpmath.exp(log_integrand(s) - shift), panels)
    return shift + mpmath.log(scaled)


def _tolerance(log_value, relative, a, b, mu, sigma, q):
    """``relative`` error in a moment, plus rounding of its log and of the law's location.

    Shifting the law by ``d`` in ``log y`` moves the log moment by ``(g(a) - g(b)) d / M``,
    ``g`` the integrand in ``log y``; far in a tail that factor is large.  The location carries
    a rounding of about ``u (1 + |mu|)``.
    """
    log_g = lambda s: 2 * s + _log_pdf(mpmath.exp(s), mu, sigma, q) - log_value  # noqa: E731
    reach = mpmath.fsum(
        sign * mpmath.exp(log_g(mpmath.log(end)))
        for sign, end in ((1, a), (-1, b))
        if 0 < end < math.inf
    )
    return relative + 2.0**-53 * (64 * abs(log_value) + 16 * (1 + abs(mu)) * abs(float(reach)))


# Each law in Prentice location coordinates (mu, sigma, Q): the gamma is Q = sigma, mean e^mu;
# the log-normal is Q = 0.
_LAWS = {
    "gamma": (GammaLS(), (math.log(60.0), 0.5, 0.5)),
    "gamma narrow": (GammaLS(), (math.log(60.0), 0.03, 0.03)),
    "log-normal mean": (LogNormalLS(), (math.log(50.0), 0.8, 0.0)),
    "log-normal location": (LogNormalLS(parametrisation="location"), (math.log(50.0), 0.2, 0.0)),
    "gg right-skew": (GeneralizedGammaLSS(), (math.log(50.0), 0.5, 0.3)),
    "gg heavy": (GeneralizedGammaLSS(), (math.log(50.0), 0.8, -1.2)),
    "gg log-normal": (GeneralizedGammaLSS(), (math.log(50.0), 0.5, 0.0)),
    "gg weibull": (GeneralizedGammaLSS(), (math.log(5.0), 1.0, 1.0)),
    "gg sharp": (GeneralizedGammaLSS(), (math.log(50.0), 0.05, 2.0)),
    "gg large shape": (GeneralizedGammaLSS(), (math.log(50.0), 0.3, 0.005)),
}


def _theta(family, mu, sigma, q):
    """The family's natural parameters for the law ``(mu, sigma, Q)``."""
    if isinstance(family, GammaLS):
        return np.array([[math.exp(mu), sigma]])
    if family.parametrisation == "location":
        return np.array([[mu, sigma]])
    with mpmath.workdps(30):
        mean = float(mpmath.exp(_log_mean(mpmath.mpf(mu), mpmath.mpf(sigma), mpmath.mpf(q))))
    return np.array(
        [[mean, sigma, q] if isinstance(family, GeneralizedGammaLSS) else [mean, sigma]]
    )


def _windows(mu, sigma):
    centre = math.exp(mu)
    return [
        (0.0, U),
        (centre * (1 - 1e-9), centre * (1 + 1e-9)),
        (centre * 0.7, centre * 1.4),
        (math.exp(mu + 7 * sigma), math.exp(mu + 9 * sigma)),
        (math.exp(mu - 7 * sigma), math.exp(mu - 6 * sigma)),
    ]


@pytest.mark.parametrize("case", list(_LAWS))
def test_log_partial_moment_equals_quadrature_of_y_density(case):
    family, (mu, sigma, q) = _LAWS[case]
    theta = _theta(family, mu, sigma, q)
    with mpmath.workdps(40):
        for a, b in _windows(mu, sigma):
            expected = float(_quad_log_moment(mpmath.mpf(a), mpmath.mpf(b), mu, sigma, q))
            got = family.log_partial_moment(np.array([a]), np.array([b]), theta)[0]
            # An absolute error in the log is that relative error in the moment.
            tolerance = _tolerance(expected, 1e-12, a, b, mu, sigma, q)
            assert got == pytest.approx(expected, rel=0, abs=tolerance), (a, b)


def _stacy(mu, sigma, q):
    """SciPy ``gengamma(a, c, scale)`` for Prentice ``(mu, sigma, Q)``, ``Q != 0``.

    ``Y = e^mu (Q^2 G)^(sigma/Q)`` with ``G ~ Gamma(1/Q^2)``, and SciPy's ``(Y/scale)^c`` is
    ``Gamma(a)``. So ``a = 1/Q^2``, ``c = Q/sigma`` (negative for ``Q < 0``, which SciPy takes)
    and ``scale = exp(mu + (sigma/Q) log(Q^2))``.
    """
    return stats.gengamma(1 / q**2, q / sigma, scale=math.exp(mu + sigma / q * math.log(q * q)))


@pytest.mark.parametrize("case", [c for c in _LAWS if c.startswith("gg") and _LAWS[c][1][2]])
def test_generalized_gamma_partial_moment_equals_scipy_gengamma_quadrature(case):
    family, (mu, sigma, q) = _LAWS[case]
    law = _stacy(mu, sigma, q)
    theta = _theta(family, mu, sigma, q)
    for a, b in _windows(mu, sigma):
        # In y, from the exact window ends; panel ends from the log-y panels.
        with mpmath.workdps(30):
            points = [float(mpmath.exp(t)) for t in _panels(a, b, mu, sigma, q)[1:-1]]
        log_ys = np.log([y for y in (a, *points, b) if y > 0])
        shift = np.max(log_ys + law.logpdf(np.exp(log_ys)))
        moment = integrate.quad(
            lambda y: np.exp(np.log(y) + law.logpdf(y) - shift) if y > 0 else 0.0,
            a,
            b,
            points=points or None,
            epsabs=0,
            # SciPy's gengamma log density carries about 5e-11 at gamma shape 4e4.
            epsrel=1e-11,
            limit=500,
        )[0]
        expected = shift + np.log(moment)
        got = family.log_partial_moment(np.array([a]), np.array([b]), theta)[0]
        with mpmath.workdps(30):
            tolerance = _tolerance(expected, 1e-10, a, b, mu, sigma, q)
        assert got == pytest.approx(expected, rel=0, abs=tolerance), (a, b)


def _log_cdf(y, mu, sigma, q):
    """``log F(y)``, read as ``log1p(-S)`` above the median so that it keeps ``S``."""
    w = (mpmath.log(y) - mu) / sigma
    if q == 0:
        lower, upper = mpmath.ncdf(w), mpmath.ncdf(-w)
    else:
        k = 1 / q**2
        x = k * mpmath.exp(q * w)
        below = mpmath.gammainc(k, 0, x, regularized=True)
        above = mpmath.gammainc(k, x, mpmath.inf, regularized=True)
        lower, upper = (below, above) if q > 0 else (above, below)
    return mpmath.log(lower) if lower < upper else mpmath.log1p(-upper)


@pytest.mark.parametrize("case", [c for c in _LAWS if c.startswith("gg")])
def test_generalized_gamma_quantile_from_log_probability(case):
    family, (mu, sigma, q) = _LAWS[case]
    theta = _theta(family, mu, sigma, q)
    with mpmath.workdps(40):
        mp = [mpmath.mpf(v) for v in (mu, sigma, q)]
        # Roots at the centre, in the upper tail, and deep in the left tail, where p is below
        # the smallest float64 for most laws.
        for y in (math.exp(mu), math.exp(mu + 3 * sigma), math.exp(mu - 60 * sigma)):
            log_p = float(_log_cdf(mpmath.mpf(y), *mp))
            got = family.quantile_from_log_probability(log_p, theta, 1e300)[0]
            assert got == pytest.approx(y, rel=1e-11), y
        # S(y) = 1e-14 at the root: p is 1 to rounding, so only the upper tail resolves it.
        log_p = float(mpmath.log1p(-(mpmath.mpf(10) ** -14)))
        got = family.quantile_from_log_probability(log_p, theta, 1e300)[0]
        root = mpmath.findroot(
            lambda t: mpmath.log(-mpmath.expm1(_log_cdf(mpmath.exp(t), *mp))) + 14 * math.log(10),
            mpmath.log(got),
        )
        assert got == pytest.approx(float(mpmath.exp(root)), rel=1e-11)
    assert family.quantile_from_log_probability(0.0, theta, U)[0] == U
    if q >= 0:
        # The log CDF at 2^-1075 is far above -1e9, so the root lies below every float64.
        assert family.quantile_from_log_probability(-1e9, theta, U)[0] == 0.0


def _window_mean_excess(a, w, mu, sigma, q):
    """``log E[Y - a | a < Y <= a + w]`` by mpmath quadrature, the density scaled to 1 at ``a``."""
    lo, hi = mpmath.mpf(a), mpmath.mpf(a) + mpmath.mpf(w)
    shift = _log_pdf(lo, mu, sigma, q)
    density = lambda y: mpmath.exp(_log_pdf(y, mu, sigma, q) - shift)  # noqa: E731
    ramp = mpmath.quad(lambda y: (y - lo) * density(y), [lo, hi])
    return mpmath.log(ramp / mpmath.quad(density, [lo, hi]))


@pytest.mark.parametrize("case", list(_LAWS))
def test_window_mean_excess_on_narrow_windows(case):
    family, (mu, sigma, q) = _LAWS[case]
    theta = _theta(family, mu, sigma, q)
    centre = math.exp(mu)
    # At the centre, in the far right tail, deep in the left and a window 1% wide.
    windows = [
        (centre, centre * 1e-9),
        (math.exp(mu + 6 * sigma), centre * 1e-7),
        (math.exp(mu - 8 * sigma), math.exp(mu - 8 * sigma) * 1e-5),
        (centre * 0.9, centre * 0.009),
    ]
    with mpmath.workdps(40):
        for a, w in windows:
            expected = _window_mean_excess(a, w, mu, sigma, q)
            got = family.log_window_mean_excess(np.array([a]), np.array([w]), theta)[0]
            assert got == pytest.approx(float(expected), rel=0, abs=2e-10), (a, w)


@pytest.mark.parametrize(
    "call",
    [
        lambda family, theta: family.log_partial_moment(0.0, U, theta),
        lambda family, theta: family.quantile_from_log_probability(-1.0, theta, U),
        lambda family, theta: family.log_window_mean_excess(1.0, 0.1, theta),
    ],
    ids=["log_partial_moment", "quantile_from_log_probability", "log_window_mean_excess"],
)
def test_generalized_gamma_body_functionals_need_a_mean(call):
    location = GeneralizedGammaLSS(parametrisation="location")
    with pytest.raises(GeneralizedGammaDomainError, match="location form the mean may not exist"):
        call(location, np.array([[math.log(50.0), 0.5, 0.3]]))
    with pytest.raises(GeneralizedGammaMeanDomainError, match="mean does not exist"):
        call(GeneralizedGammaLSS(), np.array([[50.0, 2.0, -1.0]]))


def test_body_functional_inputs_are_checked():
    family, theta = GammaLS(), np.array([[60.0, 0.5]])
    with pytest.raises(ValueError, match="log probabilities must be at most 0"):
        family.quantile_from_log_probability(0.1, theta, U)
    with pytest.raises(ValueError, match="quantile cap must be a positive, finite number"):
        family.quantile_from_log_probability(-1.0, theta, np.inf)
    with pytest.raises(ValueError, match="window starts and widths must be positive"):
        family.log_window_mean_excess(0.0, 1.0, theta)
