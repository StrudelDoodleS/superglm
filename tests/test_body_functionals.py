"""Body functionals owned by the severity families, against the splice's pins and quadrature."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mpmath
import numpy as np
import pytest
from scipy import integrate, stats

from superglm import GammaLS, GeneralizedGammaLSS, LogNormalLS
from superglm.distributional.kernels.generalized_gamma import (
    GeneralizedGammaDomainError,
    GeneralizedGammaMeanDomainError,
)
from tests._generalized_gamma_lss_oracles import (
    mp_log_mean_loading,
    mp_tail,
    near_boundary_shapes,
)

U = 100.0
PINS = json.loads(
    (Path(__file__).parent / "fixtures" / "splice_body_pins.json").read_text(encoding="utf-8")
)["functionals"]
_PINNED = {
    "gamma": GammaLS(),
    "log-normal mean": LogNormalLS(),
    "log-normal location": LogNormalLS(parametrisation="location"),
}
_NUDGE = 4 * np.finfo(np.float64).eps
_UNIT_ROUNDOFF = 2.0**-53


def _assert_holds_pin(evaluate, inputs, pinned, floor):
    """``evaluate(*inputs)`` equals its pins to the spread that nudging the inputs makes.

    The pins are this machine's float64. Another platform's exp, log and incomplete gamma
    round differently in the last bit, which moves an ill-conditioned answer, such as the
    moment of a window 2e-9 wide, by far more than an ulp. So each answer may move by four
    times how far it moves when every input moves by a few ulps (alternately up and down, so
    a window's two ends move apart), on the platform running the test, plus 64 u of its size.
    """
    got = evaluate(*inputs)
    spread = np.zeros(len(got))
    for sign in (1.0, -1.0):
        moved = [x * (1.0 + sign * (-1.0) ** k * _NUDGE) for k, x in enumerate(inputs)]
        with np.errstate(invalid="ignore"):
            spread = np.fmax(spread, np.abs(evaluate(*moved) - got))
    pinned = np.asarray(pinned)
    tolerance = 4.0 * spread + 64 * _UNIT_ROUNDOFF * (floor + np.abs(pinned))
    assert np.all(np.abs(got - pinned) <= tolerance), (got, pinned)


@pytest.mark.parametrize("case", list(_PINNED))
def test_gamma_and_log_normal_functionals_keep_the_splice_routines_pinned_values(case):
    """The splice's own routines' answers, pinned before it read them from the families.

    The pinned inputs are the whole body, a narrow layer at the mean, the far tail, the deep
    left (the Gamma CDF below float64 at u), shifted means that overflow, quantile levels
    down to -1e5 (the brentq route) and the narrow windows the splice's fallback reads.
    The splice read two windows of the gamma at mean 1e308 as NaN; their pins are the values
    :func:`test_gamma_partial_moment_where_the_weighted_mean_overflows` checks against mpmath.
    """
    family, pin = _PINNED[case], PINS[case]
    theta = np.reshape(pin["theta"], (-1, 2))
    for (lower, upper), pinned in zip(pin["windows"], pin["log_partial_moment"], strict=True):
        _assert_holds_pin(
            family.log_partial_moment, (np.array(lower), np.array(upper), theta), pinned, 1.0
        )
    for log_p, pinned in zip(pin["log_p"], pin["quantile"], strict=True):
        _assert_holds_pin(
            lambda lp, t: family.quantile_from_log_probability(lp, t, U),
            (np.array(log_p), theta),
            pinned,
            0.0,
        )
    _assert_holds_pin(
        family.log_window_mean_excess,
        (np.array(pin["starts"]), np.array(pin["widths"]), np.tile(theta, (4, 1))),
        pin["log_window_mean_excess"],
        1.0,
    )


def _log_density(mu, sigma, q):
    if q == 0:
        constant = -mpmath.log(sigma) - mpmath.log(2 * mpmath.pi) / 2
        return lambda s: constant - ((s - mu) / sigma) ** 2 / 2
    k = 1 / q**2
    constant = mpmath.log(abs(q)) - mpmath.log(sigma) + k * mpmath.log(k) - mpmath.loggamma(k)

    def density(s):
        z = q * ((s - mu) / sigma)
        return constant + k * (z - mpmath.exp(z))

    return density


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
    log_density = _log_density(mu, sigma, q)

    def log_integrand(s):
        return s + log_density(s)

    shift = max(log_integrand(s) for s in panels)
    scaled = mpmath.quadgl(lambda s: mpmath.exp(log_integrand(s) - shift), panels)
    return shift + mpmath.log(scaled)


def _tolerance(log_value, relative, a, b, mu, sigma, q):
    """``relative`` error in a moment, plus rounding of its log and of the law's location.

    Shifting the law by ``d`` in ``log y`` moves the log moment by ``(g(a) - g(b)) d / M``,
    ``g`` the integrand in ``log y``; far in a tail that factor is large.  The location carries
    a rounding of about ``u (1 + |mu|)``.
    """
    log_density = _log_density(mu, sigma, q)

    def log_g(s):
        return s + log_density(s) - log_value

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


def _gamma_log_partial_moment(mean, cv, lower, upper):
    """``log(m (P(k + 1, b/s) - P(k + 1, a/s)))``, ``k = 1/cv^2``, ``s = m cv^2``, at 50 digits."""
    with mpmath.workdps(50):
        k, scale = 1 / mpmath.mpf(cv) ** 2, mpmath.mpf(mean) * mpmath.mpf(cv) ** 2
        end = mpmath.inf if upper == math.inf else upper / scale
        mass = mpmath.gammainc(k + 1, lower / scale, end, regularized=True)
        return float(mpmath.log(mean) + mpmath.log(mass))


@pytest.mark.parametrize(
    ("mean", "cv", "lower", "upper"),
    [
        (1e308, 2.0, 1e-4, 2e-4),
        (1e308, 2.0, 0.9, 0.9000000001),
        (1e308, 2.0, 1.0, 2.0),
        (1.7e308, 0.5, 1e-4, 2e-4),
    ],
)
def test_gamma_partial_moment_where_the_weighted_mean_overflows(mean, cv, lower, upper):
    """The law weighted by ``y`` has mean ``m (1 + cv^2)``, past the float64 maximum here.

    Below ``a = 11`` the window's ratio to the weighted law's mean is also subnormal.
    """
    theta = np.array([[mean, cv]])
    expected = _gamma_log_partial_moment(mean, cv, lower, upper)

    got = GammaLS().log_partial_moment(np.array([lower]), np.array([upper]), theta)[0]

    assert got == pytest.approx(expected, rel=64 * _UNIT_ROUNDOFF, abs=0)


@pytest.mark.parametrize(
    ("mean", "cv", "lower", "upper"),
    [
        (6.78e299, 1.0, 6.78e-21, 1.36e-20),
        (1e300, 100.0, 1e-20, 1e-5),
        (1.0, 30.0, 0.0, 1e-320),
    ],
)
def test_gamma_partial_moment_where_the_window_ratio_lies_below_the_smallest_normal(
    mean, cv, lower, upper
):
    """A window end whose ratio to the weighted law's mean ``m (1 + cv^2)`` is subnormal."""
    theta = np.array([[mean, cv]])
    expected = _gamma_log_partial_moment(mean, cv, lower, upper)

    got = GammaLS().log_partial_moment(np.array([lower]), np.array([upper]), theta)[0]

    assert got == pytest.approx(expected, rel=64 * _UNIT_ROUNDOFF, abs=0)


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


@pytest.mark.parametrize("sigma", [0.05, 0.8, 4.0])
def test_generalized_gamma_partial_moment_toward_the_finite_mean_boundary(sigma):
    """``sigma |Q| = 1 - 10^-j``, ``j = 2..14``, mean ``1e3``: the log partial moment over
    ``(0, b]`` and ``(b, c]``, with ``Q w`` 0 at ``b`` and -1 at ``c``.

    The reference is the size-biased law's closed form (Stacy 1962) in mpmath at 50 digits:
    the moment is ``m (F*(c) - F*(b))``.  The weighted law's gamma shape is
    ``k (1 + sigma Q)``, and ``1 + fl(sigma Q)`` is 1% off at ``j = 14``.  The tolerance is
    256 ``u`` times the magnitudes the answer is conditioned by: ``k``, the size of the
    mean loading's terms, and ``|Q/sigma| |log y|``, which a location's rounding is scaled by.
    """
    family = GeneralizedGammaLSS()
    mean = 1e3
    for j, q in near_boundary_shapes(sigma):
        with mpmath.workdps(50):
            mu = mpmath.log(mean) - mp_log_mean_loading(sigma, q)
            ends = [float(mpmath.exp(mu + sigma * t / mpmath.mpf(q))) for t in (0, -1)]
            tilted = [mp_tail(2, end, mu, sigma, q) for end in ends]
            expected = [
                float(mpmath.log(mean * moment)) for moment in (tilted[0], tilted[1] - tilted[0])
            ]
        got = family.log_partial_moment(
            np.array([0.0, ends[0]]), np.array(ends), np.tile([mean, sigma, q], (2, 1))
        )
        scale = 1.0 + 1.0 / q**2 + abs(q / sigma) * abs(math.log(ends[1]))
        np.testing.assert_allclose(
            got, expected, rtol=0, atol=256 * _UNIT_ROUNDOFF * scale, err_msg=f"j = {j}"
        )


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


def _gamma_root_quantile(log_lower, mu, sigma, q):
    """The ``y`` whose gamma variate ``g = k e^(Q w)``, ``k = 1/Q^2``, has ``log P(k, g)`` given.

    The root is solved on ``log g`` against the exact regularised incomplete gamma in mpmath.
    """
    mu, sigma, q = map(mpmath.mpf, (mu, sigma, q))
    k = 1 / q**2
    log_g = mpmath.findroot(
        lambda s: mpmath.log(mpmath.gammainc(k, 0, mpmath.exp(s), regularized=True)) - log_lower,
        (-3000, 0),
        solver="illinois",
    )
    return float(mpmath.exp(mu + sigma / q * (log_g - mpmath.log(k))))


# Laws (mu, sigma, Q) with levels at which the root of the gamma variate's lower tail (p for
# Q > 0, 1 - p for Q < 0) runs from above the smallest normal float64, 2.2e-308, to below
# the smallest subnormal, while the quantile itself stays a normal number.
_BAND = (1e-155, 1e-158, 1e-160, 1e-161, 1e-162)
_SMALL_ROOTS = {
    "gamma shape 1/2": (GammaLS(), (math.log(1e18), math.sqrt(2.0), math.sqrt(2.0)), _BAND),
    "gg shape 1/2": (GeneralizedGammaLSS(), (math.log(50.0), 0.5, 1.414), _BAND),
    "gg shape 1/36 upper tail": (
        GeneralizedGammaLSS(),
        (math.log(10.0), 0.1, -6.0),
        (1 - 1e-8, 1 - 2e-9, 1 - 1e-9, 1 - 1e-12),
    ),
}


@pytest.mark.parametrize("case", list(_SMALL_ROOTS))
def test_quantiles_whose_gamma_root_lies_below_float64_normals(case):
    """The family's quantile and its quantile from a log probability (the splice body's route).

    A root of 1e-320 is a multiple of the smallest subnormal with about 11 significant bits,
    so a quantile read from it is off by up to 1e-3, and a root below 2^-1075 reads as 0.
    One rounding of the gamma shape moves ``log g`` by about ``|log g| u``, 2e-13.
    """
    family, (mu, sigma, q), levels = _SMALL_ROOTS[case]
    p = np.array(levels)
    theta = np.tile(_theta(family, mu, sigma, q), (len(p), 1))
    with mpmath.workdps(40):
        lower = [mpmath.mpf(level) if q > 0 else 1 - mpmath.mpf(level) for level in p]
        expected = [_gamma_root_quantile(mpmath.log(t), mu, sigma, q) for t in lower]
    np.testing.assert_allclose(family.quantile(p, theta), expected, rtol=1e-12)
    from_log = family.quantile_from_log_probability(np.log(p), theta, 1e300)
    np.testing.assert_allclose(from_log, expected, rtol=1e-12)


@pytest.mark.parametrize(
    ("mean", "cv", "weight", "level"),
    [
        pytest.param(1e308, 2.0, 1.0, 1e-100, id="2.0-1e-100"),
        pytest.param(1e308, 2.0, 1.0, 0.1, id="2.0-0.1"),
        pytest.param(1e308, 2.0, 1.0, 0.5, id="2.0-0.5"),
        pytest.param(1e308, 5.0, 1.0, 1e-15, id="5.0-1e-15"),
        pytest.param(1e308, 1.0, 0.5, 0.5, id="weight-0.5-0.5"),
        pytest.param(1e308, 1.0, 0.5, 0.1, id="weight-0.5-0.1"),
        pytest.param(5e307, 1.5, 0.25, 0.5, id="weight-0.25-0.5"),
        pytest.param(1e307, 1.0, 100.0, 0.5, id="weight-100-0.5"),
    ],
)
def test_gamma_quantile_and_cdf_where_the_gamma_scale_overflows(mean, cv, weight, level):
    """At mean 1e308 the gamma scale ``mean cv^2`` passes the float64 maximum while the
    quantile does not (at ``1e-100`` and ``1e-15`` its standardised root is also below the
    smallest normal).  A prior weight below one does the same to the scale ``mean cv^2 / w``,
    and one above one to the point's ``w y``.  The distribution function at the quantile is
    checked as well; the law is the generalised gamma ``sigma = Q = cv / sqrt(w)``."""
    family = GammaLS()
    theta = np.array([[mean, cv]])
    weights = np.array([weight])
    with mpmath.workdps(40):
        q = mpmath.mpf(cv) / mpmath.sqrt(weight)
        expected = _gamma_root_quantile(mpmath.log(level), math.log(mean), q, q)

    got = family.quantile_prior_weighted(np.array([level]), theta, weights)[0]
    assert got == pytest.approx(expected, rel=1e-12, abs=0.0)
    cdf = family.cdf_prior_weighted(np.array([expected]), theta, weights)[0]
    assert cdf == pytest.approx(level, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(("mean", "cv"), [(0.5, 20.0), (400.0, 0.3)])
def test_gamma_partial_moment_up_to_a_huge_limit(mean, cv):
    """``log E[Y; Y <= 1e300]``, a limit written as a huge number, against mpmath: the weighted
    law's point there lies far past ``2^54``, where its upper tail was NaN on these laws."""
    expected = _gamma_log_partial_moment(mean, cv, 0.0, 1e300)

    got = GammaLS().log_partial_moment(np.array([0.0]), np.array([1e300]), np.array([[mean, cv]]))

    assert got[0] == pytest.approx(expected, rel=64 * _UNIT_ROUNDOFF, abs=0)


@pytest.mark.parametrize(("mean", "cv"), [(30.0, 0.1), (400.0, 0.3)])
def test_gamma_quantile_below_the_float_range_under_a_huge_cap(mean, cv):
    """``log p = -800`` is solved on ``log y`` up to the cap ``1e300``; the solver's steps read
    the window probability at points far past ``2^54``, where it was NaN and the call raised."""
    with mpmath.workdps(40):
        expected = _gamma_root_quantile(mpmath.mpf(-800), math.log(mean), cv, cv)

    got = GammaLS().quantile_from_log_probability(np.array([-800.0]), np.array([[mean, cv]]), 1e300)

    assert got[0] == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize(
    ("mean", "cv", "y", "weight"),
    [
        (1.0, 10.0, 1e-315, 1.0),
        (1.0, 30.0, 1e-320, 1.0),
        (1.0, 30.0, 1e-320, 0.5),
        (1.3486876622297386e-202, 0.2256613360029412, 9.7e-322, 0.01),
        (1.1553477381108367e-292, 0.35853439034580564, 1.93815323e-316, 0.01),
        (1e-300, 1e-5, 1e-300, 5e-7),
    ],
)
def test_gamma_cdf_where_the_point_lies_below_the_smallest_normal(mean, cv, y, weight):
    """``P(k, k y/mean)``, ``k = weight/cv^2``, against mpmath at 50 digits, at a subnormal point.

    In the last three rows the point is normal, but a factor rounds to fewer bits below the
    smallest normal: ``weight y`` at a subnormal claim (3.98e-3 and 8.3e-8 off relative), and
    ``mean cv^2`` at shape 5000 (1.7e3 u off)."""
    theta = np.array([[mean, cv]])
    with mpmath.workdps(50):
        k = weight / mpmath.mpf(cv) ** 2
        expected = float(mpmath.gammainc(k, 0, k * mpmath.mpf(y) / mean, regularized=True))

    got = GammaLS().cdf_prior_weighted(np.array([y]), theta, np.array([weight]))[0]

    assert got == pytest.approx(expected, rel=64 * _UNIT_ROUNDOFF, abs=0)


def _window_mean_excess(a, w, mu, sigma, q):
    """``log E[Y - a | a < Y <= a + w]`` by mpmath quadrature, the density scaled to 1 at ``a``."""
    lo, hi = mpmath.mpf(a), mpmath.mpf(a) + mpmath.mpf(w)
    log_density = _log_density(mu, sigma, q)
    shift = log_density(mpmath.log(lo))

    def density(y):
        return mpmath.exp(log_density(mpmath.log(y)) - shift) * (lo / y)

    ramp = mpmath.quadgl(lambda y: (y - lo) * density(y), [lo, hi])
    return mpmath.log(ramp / mpmath.quadgl(density, [lo, hi]))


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


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("read", ["quantile", "window"])
def test_gamma_rows_on_the_worker_pool_keep_each_rows_bits(read):
    """Pins that the gamma quantile from a log probability and the gamma window, run in row
    blocks on the worker pool from ``PARALLEL_MIN_ROWS`` rows, give each row the bits it has
    alone: one call on 12,000 rows at four workers and at one equals the same rows read in
    calls of 3,000, each below the pool's floor. The windows mix open, two-sided and narrow
    ones, so every route a row can take is read in a block."""
    from superglm._parallel import parallel_config

    rng = np.random.default_rng(5)
    n = 12_000
    theta = np.column_stack((rng.uniform(2.0, 80.0, n), rng.uniform(0.2, 3.0, n)))
    family = GammaLS()
    if read == "quantile":
        log_p = np.log(rng.uniform(1e-12, 1.0, n))

        def call(rows):
            return family.quantile_from_log_probability(log_p[rows], theta[rows], U)
    else:
        kind = rng.integers(0, 4, n)
        lower = np.where(kind == 0, 0.0, rng.uniform(1.0, 80.0, n))
        width = np.where(kind == 3, lower * 1e-7, rng.uniform(0.5, 50.0, n))
        upper = np.where(kind == 1, np.inf, lower + width)

        def call(rows):
            return family.log_window_probability(lower[rows], upper[rows], theta[rows])

    alone = np.concatenate([call(np.arange(k, k + 3_000)) for k in range(0, n, 3_000)])
    for workers in (1, 4):
        with parallel_config(n_jobs=workers):
            pooled = call(np.arange(n))
        assert np.array_equal(pooled.view(np.uint64), alone.view(np.uint64))


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("windows", [1, 2])
def test_a_gamma_window_the_rows_share_is_evaluated_once_on_the_pool(windows, monkeypatch):
    """Pins that rows sharing a window are found across the whole batch before any blocks are
    formed: 120,017 rows with one or two distinct windows, at four workers, evaluate one row per
    distinct window, and every row reads the bits its window has alone."""
    from superglm._parallel import parallel_config
    from superglm.distributional.kernels import _declared_bounds

    original = _declared_bounds._gamma_window_jets
    evaluated: list[int] = []

    def counted(lower, upper, theta, weight, **options):
        evaluated.append(len(lower))
        return original(lower, upper, theta, weight, **options)

    monkeypatch.setattr(_declared_bounds, "_gamma_window_jets", counted)
    distinct = np.array([(5.1, 0.4), (7.3, 1.2)])[:windows]
    theta = np.tile(distinct, (-(-120_017 // windows), 1))[:120_017]
    family = GammaLS()
    with parallel_config(n_jobs=4):
        values = family.log_window_probability(0.0, 1.7, theta)
    assert evaluated == [windows]
    evaluated.clear()
    alone = family.log_window_probability(0.0, 1.7, distinct)
    expected = np.tile(alone, -(-120_017 // windows))[:120_017]
    assert np.array_equal(values.view(np.uint64), expected.view(np.uint64))
