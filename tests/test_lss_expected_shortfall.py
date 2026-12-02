"""Certified family-owned upper expected-shortfall functionals."""

from __future__ import annotations

import warnings
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy import special

from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.gaussian import GaussianLS
from superglm.distributional.families.generalized_gamma import (
    GeneralizedGammaLSS,
)
from superglm.distributional.families.generalized_pareto import GeneralizedParetoLSS
from superglm.distributional.families.log_normal import LogNormalLS
from superglm.distributional.families.negative_binomial import NegativeBinomialLS
from superglm.distributional.families.tweedie import TweedieLSS
from superglm.distributional.families.two_piece import (
    TwoPieceLogNormalLSS,
    TwoPieceNormalLSS,
)
from superglm.distributional.posterior import resolve_quantity
from tests import _generalized_gamma_lss_oracles as oracles
from tests._generalized_gamma_lss_oracles import mp_expected_shortfall
from tests._oracle_store import OracleStore

_EPS = np.finfo(np.float64).eps
_DECIMAL_PI = Decimal("3.1415926535897932384626433832795028841971693993751")


def _expected_shortfall_reference(p, mu, sigma, shape):
    """``mp_expected_shortfall``'s pair at its own 30 digits, rounded to float64."""
    import mpmath as mp

    # The oracle works at the larger of 30 digits and the global precision,
    # which other test modules raise; the stored answers are its own 30.
    with mp.workdps(15):
        return tuple(float(v) for v in mp_expected_shortfall(p, mu, sigma, shape))


# The density-quadrature oracle's answers are stored (``tests/_oracle_store.py``):
# its ``mp.quad`` and Newton solve were nearly all of the near-zero-shape tests' time.
EXPECTED_SHORTFALL_REFERENCE = OracleStore(
    "generalized_gamma_expected_shortfall",
    _expected_shortfall_reference,
    depends=(mp_expected_shortfall,),
    module="tests/test_lss_expected_shortfall.py",
)


def test_the_stored_oracle_answers_are_current():
    pytest.importorskip("mpmath")
    EXPECTED_SHORTFALL_REFERENCE.verify()


def _gamma_shape_plus_one_tail_ratio_oracle(shape: float, p: float) -> float:
    """Q(shape+1, x)/(1-p) via an independent high-precision recurrence."""
    survival = 1.0 - p
    threshold = special.gammainccinv(shape, survival)
    with localcontext() as context:
        context.prec = 80
        a = Decimal.from_float(shape)
        x = Decimal.from_float(float(threshold))
        s = Decimal.from_float(survival)
        t = x / a - 1
        deviance = t - (1 + t).ln()
        inverse = 1 / a
        stirling_remainder = inverse / 12 - inverse**3 / 360 + inverse**5 / 1260 - inverse**7 / 1680
        log_increment = -a * deviance - (2 * _DECIMAL_PI * a).ln() / 2 - stirling_remainder
        return float(1 + log_increment.exp() / s)


def _generalized_gamma_tail_fraction(p: float, sigma: float, shape: float) -> float:
    """Upper first-moment share divided by upper probability, from the gamma law."""
    survival = 1.0 - p
    if shape == 0.0:
        return float(special.ndtr(sigma - special.ndtri(p)) / survival)
    kappa = 1.0 / (shape * shape)
    shifted_shape = kappa + sigma / shape
    if shifted_shape <= 0.0:
        return np.inf
    if shape > 0.0:
        threshold = special.gammainccinv(kappa, survival)
        moment_share = special.gammaincc(shifted_shape, threshold)
    else:
        threshold = special.gammaincinv(kappa, survival)
        moment_share = special.gammainc(shifted_shape, threshold)
    return float(moment_share / survival)


def _generalized_gamma_location_mean(mu: float, sigma: float, shape: float) -> float:
    if shape == 0.0:
        return float(np.exp(mu + 0.5 * sigma * sigma))
    kappa = 1.0 / (shape * shape)
    shifted_shape = kappa + sigma / shape
    if shifted_shape <= 0.0:
        return np.inf
    log_loading = (
        (sigma / shape) * np.log(shape * shape)
        + special.gammaln(shifted_shape)
        - special.gammaln(kappa)
    )
    return float(np.exp(mu + log_loading))


def test_gaussian_expected_shortfall_is_exact_at_the_last_probability_below_one():
    family = GaussianLS()
    p = np.nextafter(1.0, 0.0)
    theta = np.array([[1.25, 0.75]])

    z = special.ndtri(p)
    want = theta[0, 0] + theta[0, 1] * np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * (1.0 - p))
    got = family.expected_shortfall(np.array([p]), theta)

    assert got[0] == pytest.approx(want, rel=16.0 * _EPS)
    assert not got.flags.writeable


def test_gaussian_prior_weighted_expected_shortfall_uses_the_scaled_row_law():
    family = GaussianLS()
    p = np.array([0.9, 0.995])
    theta = np.array([[1.0, 2.0], [-0.5, 0.75]])
    weights = np.array([0.25, 4.0])
    scale = theta[:, 1] / np.sqrt(weights)
    z = special.ndtri(p)
    want = theta[:, 0] + scale * np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * (1.0 - p))

    np.testing.assert_allclose(
        family.expected_shortfall_prior_weighted(p, theta, weights),
        want,
        rtol=16.0 * _EPS,
        atol=0.0,
    )


def test_gamma_expected_shortfall_uses_the_exact_upper_gamma_recurrence():
    family = GammaLS()
    p = np.array([0.9, np.nextafter(1.0, 0.0)])
    theta = np.array([[2.0, 0.5], [7.0, 1.2]])
    shape = 1.0 / theta[:, 1] ** 2
    survival = 1.0 - p
    x = special.gammainccinv(shape, survival)
    log_increment = shape * np.log(x) - x - special.gammaln(shape + 1.0)
    want = theta[:, 0] * (1.0 + np.exp(log_increment) / survival)

    np.testing.assert_allclose(family.expected_shortfall(p, theta), want, rtol=64.0 * _EPS)


def test_gamma_expected_shortfall_preserves_a_subnormal_exponential_tail():
    family = GammaLS()
    p = np.nextafter(1.0, 0.0)
    mean = 1.0e-310
    theta = np.array([[mean, 1.0]])
    log_survival = np.log1p(-p)
    # Shape one is exponential, so memorylessness gives ES = q_p + mean.
    want = mean * (1.0 - log_survival)

    got = family.expected_shortfall(np.array([p]), theta)[0]
    quantile = family.quantile(np.array([p]), theta)[0]

    assert got >= quantile
    assert got == pytest.approx(want, rel=64.0 * _EPS, abs=0.0)


def _mp_gamma_log_root(k, log_p):
    """``log g`` with ``P(k, g) = p`` in mpmath, bracketed about the series' leading term."""
    import mpmath as mp

    start = (log_p + mp.loggamma(k + 1)) / k
    return mp.findroot(
        lambda t: mp.log(mp.gammainc(k, 0, mp.exp(t), regularized=True)) - log_p,
        (start - 1, start + 1),
        solver="anderson",
    )


def _mp_gamma_expected_shortfall(p, mean, shape):
    """``E[Y | Y > y_p]`` of a gamma at its mean and shape: ``mean Q(shape + 1, g)/(1 - p)``,
    ``P(shape, g) = p``, in mpmath at 50 digits."""
    import mpmath as mp

    with mp.workdps(50):
        k, level = mp.mpf(shape), mp.mpf(p)
        g = mp.exp(_mp_gamma_log_root(k, mp.log(level)))
        return float(mp.mpf(mean) * mp.gammainc(k + 1, g, mp.inf, regularized=True) / (1 - level))


@pytest.mark.parametrize(("p", "cv"), [(0.9, 100.0), (1.0e-15, 5.0), (1.0e-8, 10.0)])
def test_gamma_expected_shortfall_reads_a_root_below_the_smallest_normal(p, cv):
    """At shape ``1/cv^2`` the root of ``P(shape, g) = p`` lies below the smallest normal
    float64 while ``1 - p`` is below one; the incomplete gamma inverse returns 0 there."""
    pytest.importorskip("mpmath")
    family = GammaLS()
    theta = np.array([[3.0, cv]])
    shape = 1.0 / cv**2
    assert special.gammainccinv(shape, 1.0 - p) < np.finfo(np.float64).tiny

    got = family.expected_shortfall(np.array([p]), theta)[0]

    want = _mp_gamma_expected_shortfall(p, 3.0, shape)
    assert got == pytest.approx(want, rel=64.0 * _EPS, abs=0.0)
    assert got >= family.quantile(np.array([p]), theta)[0]


def test_gamma_prior_weighted_expected_shortfall_reads_a_root_below_the_smallest_normal():
    """A prior weight of ``1e-4`` makes the shape ``1e-4``, so the root at ``p = 0.9`` is near
    ``e^-1054``."""
    pytest.importorskip("mpmath")
    family = GammaLS()
    p = 0.9
    theta = np.array([[3.0, 1.0]])
    weights = np.array([1.0e-4])
    assert special.gammainccinv(weights[0], 1.0 - p) == 0.0

    got = family.expected_shortfall_prior_weighted(np.array([p]), theta, weights)[0]

    want = _mp_gamma_expected_shortfall(p, 3.0, weights[0])
    assert got == pytest.approx(want, rel=64.0 * _EPS, abs=0.0)


def test_gamma_prior_weighted_expected_shortfall_uses_the_weighted_shape():
    family = GammaLS()
    p = np.array([0.9, 0.995])
    theta = np.array([[2.0, 0.5], [7.0, 1.2]])
    weights = np.array([0.25, 3.0])
    shape = weights / theta[:, 1] ** 2
    survival = 1.0 - p
    x = special.gammainccinv(shape, survival)
    want = theta[:, 0] * special.gammaincc(shape + 1.0, x) / survival

    np.testing.assert_allclose(
        family.expected_shortfall_prior_weighted(p, theta, weights),
        want,
        rtol=16.0 * _EPS,
    )


def test_gamma_expected_shortfall_refuses_an_uncertifiable_weighted_shape():
    family = GammaLS()
    theta = np.array([[2.0, 0.5]])
    p = np.array([0.99])
    weights = np.array([1.0e32])
    assert family.quantile_prior_weighted(p, theta, weights)[0] >= theta[0, 0]

    with pytest.raises(ValueError, match="expected shortfall cannot be certified"):
        family.expected_shortfall_prior_weighted(p, theta, weights)


@pytest.mark.parametrize(
    "weight",
    [
        2_499_999_999_999_999.0,
        2_499_999_999_999_999.5,
        2_500_000_000_000_000.0,
        2_500_000_000_000_000.5,
    ],
)
def test_gamma_expected_shortfall_uses_the_exact_recurrence_across_float_parity(weight):
    family = GammaLS()
    p = 0.9
    theta = np.array([[1.0, 0.5]])
    weights = np.array([weight])
    shape = float(weight / theta[0, 1] ** 2)
    want = _gamma_shape_plus_one_tail_ratio_oracle(shape, p)

    got = family.expected_shortfall_prior_weighted(np.array([p]), theta, weights)[0]
    quantile = family.quantile_prior_weighted(np.array([p]), theta, weights)[0]

    assert got >= quantile
    assert got == pytest.approx(want, rel=16.0 * _EPS)


@pytest.mark.parametrize(
    ("parametrisation", "theta", "mean"),
    [
        ("mean", np.array([[2.5, 0.8]]), 2.5),
        ("location", np.array([[0.2, 0.8]]), float(np.exp(0.2 + 0.5 * 0.8**2))),
    ],
)
def test_log_normal_expected_shortfall_uses_its_stable_normal_tail(parametrisation, theta, mean):
    family = LogNormalLS(parametrisation=parametrisation)
    p = 0.999
    z = special.ndtri(p)
    want = mean * special.ndtr(theta[0, 1] - z) / (1.0 - p)

    got = family.expected_shortfall(np.array([p]), theta)[0]

    assert got == pytest.approx(want, rel=16.0 * _EPS)


@pytest.mark.parametrize(
    ("family", "theta"),
    [
        (LogNormalLS(parametrisation="mean"), np.array([[2.0, 1.0e8]])),
        (GeneralizedGammaLSS(parametrisation="mean"), np.array([[2.0, 1.0e8, 0.0]])),
    ],
)
def test_mean_parametrisations_use_the_supplied_mean_without_location_cancellation(family, theta):
    p = 0.9
    # At this scale Phi(sigma-z_p) rounds to one, so the exact row-law answer
    # is the supplied mean divided by the represented upper probability.
    want = theta[0, 0] / (1.0 - p)

    got = family.expected_shortfall(np.array([p]), theta)[0]

    assert got == pytest.approx(want, rel=16.0 * _EPS)


@pytest.mark.parametrize(
    ("family", "theta"),
    [
        (LogNormalLS(parametrisation="mean", scale_floor=0.0), np.array([[1.0, 1.0e-16]])),
        (LogNormalLS(parametrisation="location", scale_floor=0.0), np.array([[0.0, 1.0e-16]])),
        (
            GeneralizedGammaLSS(parametrisation="mean", scale_floor=0.0),
            np.array([[1.0, 1.0e-16, 0.0]]),
        ),
        (
            GeneralizedGammaLSS(parametrisation="location", scale_floor=0.0),
            np.array([[0.0, 1.0e-16, 0.0]]),
        ),
    ],
)
def test_log_normal_limits_preserve_tail_dominance_when_the_gap_rounds_to_zero(family, theta):
    p = np.nextafter(1.0, 0.0)
    sigma = theta[0, 1]
    z = special.ndtri(p)
    # The inverse-Mills bound makes the positive mathematical log(ES/q) gap
    # smaller than one float64 ulp for this fixture.
    assert sigma / z < _EPS

    got = family.expected_shortfall(np.array([p]), theta)[0]
    quantile = family.quantile(np.array([p]), theta)[0]

    assert got >= quantile
    assert got == quantile


def test_generalized_pareto_expected_shortfall_stays_certified_near_shape_one():
    family = GeneralizedParetoLSS()
    p = 0.99
    scale = 2.0
    shape = 1.0 - 1.0e-8
    theta = np.array([[scale, shape]])
    quantile = scale * np.expm1(-shape * np.log1p(-p)) / shape
    want = (quantile + scale) / (1.0 - shape)

    got = family.expected_shortfall(np.array([p]), theta)[0]

    assert got == pytest.approx(want, rel=128.0 * _EPS)


def test_generalized_gamma_expected_shortfall_covers_both_gamma_tails_and_zero_shape():
    family = GeneralizedGammaLSS(parametrisation="location")
    p = 0.99
    theta = np.array(
        [
            [0.2, 0.8, 0.7],
            [-0.3, 0.6, 0.0],
            [0.1, 0.8, -0.5],
        ]
    )
    want = np.array(
        [
            _generalized_gamma_location_mean(mu, sigma, shape)
            * _generalized_gamma_tail_fraction(p, sigma, shape)
            for mu, sigma, shape in theta
        ]
    )

    np.testing.assert_allclose(
        family.expected_shortfall(np.full(len(theta), p), theta),
        want,
        rtol=1024.0 * _EPS,
    )


def test_generalized_gamma_mean_parametrisation_preserves_the_given_mean():
    family = GeneralizedGammaLSS(parametrisation="mean")
    p = 0.99
    theta = np.array(
        [
            [2.5, 0.8, 0.7],
            [2.5, 0.6, 0.0],
            [2.5, 0.8, -0.5],
        ]
    )
    want = theta[:, 0] * np.array(
        [_generalized_gamma_tail_fraction(p, sigma, shape) for _, sigma, shape in theta]
    )

    np.testing.assert_allclose(
        family.expected_shortfall(np.full(len(theta), p), theta),
        want,
        rtol=1024.0 * _EPS,
    )


def test_generalized_gamma_returns_positive_infinity_when_the_upper_first_moment_diverges():
    family = GeneralizedGammaLSS(parametrisation="location")
    theta = np.array([[0.1, 1.5, -0.8]])

    got = family.expected_shortfall(np.array([0.9]), theta)

    assert np.isposinf(got[0])
    assert np.isposinf(resolve_quantity(family, ("expected_shortfall", 0.9))(theta)[0])


def test_generalized_gamma_checks_moment_existence_before_the_zero_shape_limit():
    family = GeneralizedGammaLSS(parametrisation="location")
    theta = np.array([[-4.5e16, 3.0e8, -5.0e-9]])
    assert theta[0, 1] * abs(theta[0, 2]) > 1.0

    got = family.expected_shortfall(np.array([0.9]), theta)

    assert np.isposinf(got[0])


_NEAR_ZERO_SHAPES = [
    sign * magnitude
    for magnitude in (
        1.0e-12,
        1.0e-10,
        1.0e-9,
        1.0e-8,
        np.nextafter(1.0e-8, np.inf),
        1.0e-6,
        1.0e-3,
        3.0e-3,
        1.0e-2,
        0.1,
        0.2887,
    )
    for sign in (1.0, -1.0)
]


@pytest.mark.parametrize(("shape", "sigma"), [(-0.2, 4.9), (-0.01, 99.0)])
def test_expected_shortfall_where_sigma_q_nears_minus_one(shape, sigma):
    """The size-biased law's shape ``Q/sqrt(1 + sigma Q)`` grows as ``sigma Q -> -1``.

    In the first case it leaves the uniform domain; in the second it stays inside.
    Both read the fitted law.

    The reference is closed form. With ``G ~ Gamma(k, 1)``, ``k = Q^-2`` and
    ``s = sigma/Q < 0``, the variable is ``Y = e^mu (Q^2 G)^s``. Then
    ``E[Y 1{Y > y_p}] = e^mu Q^(2s) Gamma(k + s)/Gamma(k) P(k + s, g_p)``, where
    ``g_p`` is ``G``'s upper ``p`` point. A density quadrature loses this tail:
    it read 6.8% low at ``sigma Q = -0.98``.
    """
    mp = pytest.importorskip("mpmath")
    mu = 0.2
    p = np.array([0.5, 0.9])
    with mp.workdps(60):
        k, s = 1 / mp.mpf(shape) ** 2, mp.mpf(sigma) / mp.mpf(shape)
        scale = mp.e ** mp.mpf(mu) * (1 / k) ** s * mp.gamma(k + s) / mp.gamma(k)
        reference = []
        for level in p:
            upper = mp.findroot(lambda t: mp.gammainc(k, t, mp.inf, regularized=True) - level, k)
            tail = scale * mp.gammainc(k + s, 0, upper, regularized=True)
            reference.append(float(tail / (1 - mp.mpf(level))))
    reference = np.array(reference)
    family = GeneralizedGammaLSS(parametrisation="location")
    theta = np.column_stack([np.full(2, mu), np.full(2, sigma), np.full(2, shape)])
    got = family.expected_shortfall(p, theta)
    np.testing.assert_allclose(got, reference, rtol=256.0 * _EPS, atol=0.0)


@pytest.mark.parametrize("sigma", [0.05, 0.8, 4.0])
def test_location_form_expected_shortfall_toward_the_finite_mean_boundary(sigma):
    """``E[Y | Y > y_p] = e^mu C S*(y_p)/(1 - p)`` at ``sigma |Q| = 1 - 10^-j``, ``j = 2..14``,
    ``mu = 0.3``, ``p`` 0.1 and 0.5, against the closed form in mpmath at 50 digits.

    ``C`` holds ``Gamma(k (1 + sigma Q))``, 1% off at ``j = 14`` from ``1 + fl(sigma Q)``.  The
    mean form is given ``E[Y]`` and reads only ``S*(y_p)``, which is ``1 - O(k (1 + sigma Q))``
    there, so it does not move.
    """
    mp = pytest.importorskip("mpmath")
    family = GeneralizedGammaLSS(parametrisation="location")
    p = np.array([0.1, 0.5])
    for j, q in oracles.near_boundary_shapes(sigma):
        with mp.workdps(50):
            mean = mp.exp(mp.mpf(0.3) + oracles.mp_log_mean_loading(sigma, q))
            expected = []
            for level in p:
                quantile = oracles.mp_negative_shape_quantile(level, 0.3, sigma, q)
                tilted_survival = oracles.mp_size_biased_tails(quantile, 0.3, sigma, q)[3]
                expected.append(float(mean * tilted_survival / (1 - mp.mpf(level))))
        got = family.expected_shortfall(p, np.tile([0.3, sigma, q], (2, 1)))
        # 256 u times k = Q^-2 and log E[Y], the magnitudes of the mean loading's terms.
        tolerance = 256 * _EPS / 2 * (1.0 + 1.0 / q**2 + abs(np.log(expected[0])))
        np.testing.assert_allclose(got, expected, rtol=tolerance, atol=0, err_msg=f"j = {j}")


@pytest.mark.parametrize("shape", _NEAR_ZERO_SHAPES)
def test_generalized_gamma_expected_shortfall_reads_the_fitted_law_near_zero_shape(shape):
    """Both forms agree with the density quadrature to float64 accuracy through
    ``Q = 0``, on both sides of the ``1e-8`` switch and the uniform domain's edge.

    The log-normal limit below ``|Q| = 1e-8`` drops the ``O(Q)`` term, about
    ``1e-7`` relative at ``|Q| = 1e-8``, and the incomplete gamma at
    ``kappa = Q^-2`` loses about ``u/|Q|`` just above it, where it also refused.
    """
    pytest.importorskip("mpmath")
    mu, mean = 0.2, 3.0
    rows = [(0.01, 2.0), (0.5, 0.3), (0.999999, 2.0)]
    p = np.array([row[0] for row in rows])
    sigma = np.array([row[1] for row in rows])
    q = np.full(len(rows), shape)
    reference = np.array(
        [EXPECTED_SHORTFALL_REFERENCE(row[0], mu, row[1], float(shape)) for row in rows]
    )

    location = GeneralizedGammaLSS(parametrisation="location")
    location_theta = np.column_stack([np.full(len(rows), mu), sigma, q])
    got = location.expected_shortfall(p, location_theta)
    np.testing.assert_allclose(got, reference[:, 0], rtol=256.0 * _EPS, atol=0.0)
    assert np.all(got >= location.quantile(p, location_theta))

    mean_family = GeneralizedGammaLSS(parametrisation="mean")
    mean_theta = np.column_stack([np.full(len(rows), mean), sigma, q])
    got = mean_family.expected_shortfall(p, mean_theta)
    np.testing.assert_allclose(got, mean * reference[:, 1], rtol=256.0 * _EPS, atol=0.0)
    assert np.all(got >= mean_family.quantile(p, mean_theta))


def test_generalized_gamma_resolves_an_extreme_negative_near_zero_tail():
    family = GeneralizedGammaLSS(parametrisation="location")
    p = np.nextafter(1.0, 0.0)
    theta = np.array([[0.2, 0.8, -1.0e-6]])
    quantile = family.quantile(np.array([p]), theta)[0]
    # The mpmath root of the law's survival integral at 2^-53.
    assert quantile == pytest.approx(869.2564353170133, rel=64.0 * _EPS)
    pytest.importorskip("mpmath")
    want = EXPECTED_SHORTFALL_REFERENCE(p, 0.2, 0.8, -1.0e-6)[0]

    got = family.expected_shortfall(np.array([p]), theta)[0]

    assert got == pytest.approx(want, rel=256.0 * _EPS)
    assert got >= quantile


@pytest.mark.parametrize("shape", [1.0e-8, np.nextafter(1.0e-8, np.inf)])
def test_generalized_gamma_unit_shift_uses_the_exact_recurrence_across_float_parity(shape):
    family = GeneralizedGammaLSS(parametrisation="mean", scale_floor=0.0)
    p = 0.9
    theta = np.array([[1.0, shape, shape]])
    kappa = float(1.0 / (shape * shape))
    want = _gamma_shape_plus_one_tail_ratio_oracle(kappa, p)

    got = family.expected_shortfall(np.array([p]), theta)[0]
    quantile = family.quantile(np.array([p]), theta)[0]

    assert got >= quantile
    assert got == pytest.approx(want, rel=16.0 * _EPS)


def test_generalized_gamma_reads_an_unrepresented_shape_increment_through_the_uniform_tail():
    """``kappa + sigma/Q`` does not represent the increment here, which the
    incomplete-gamma route refuses; the uniform tail never forms ``kappa``."""
    family = GeneralizedGammaLSS(parametrisation="mean", scale_floor=0.0)
    shape = 1.0e-8
    sigma = 1.5e-8
    kappa = 1.0 / (shape * shape)
    shift = sigma / shape
    assert (kappa + shift) - kappa != shift
    pytest.importorskip("mpmath")
    want = EXPECTED_SHORTFALL_REFERENCE(0.9, 0.0, sigma, shape)[1]

    got = family.expected_shortfall(np.array([0.9]), np.array([[1.0, sigma, shape]]))[0]

    assert got == pytest.approx(want, rel=64.0 * _EPS)


def test_generalized_gamma_far_negative_tail_uses_a_resolved_log_quantile_ratio():
    family = GeneralizedGammaLSS(parametrisation="location")
    p = np.nextafter(1.0, 0.0)
    theta = np.array([[0.0, 0.5, -1.2]])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = family.expected_shortfall(np.array([p]), theta)[0]
    quantile = family.quantile(np.array([p]), theta)[0]

    assert quantile == pytest.approx(3_404_344_115.451713, rel=64.0 * _EPS)
    assert got == pytest.approx(8_510_860_288.629291, rel=64.0 * _EPS)
    assert got >= quantile


@pytest.mark.parametrize(
    ("parametrisation", "theta"),
    [
        ("mean", np.array([[1.0, 0.8, -0.5]])),
        ("mean", np.array([[1.0, 0.8, 0.5]])),
        ("mean", np.array([[1.0, 0.5, 2.0]])),
        ("location", np.array([[0.0, 0.8, -0.5]])),
        ("location", np.array([[0.0, 0.8, 0.5]])),
        ("location", np.array([[0.0, 0.5, 2.0]])),
    ],
)
def test_generalized_gamma_survival_one_boundary_rounds_expected_shortfall_to_mean(
    parametrisation, theta
):
    family = GeneralizedGammaLSS(parametrisation=parametrisation)
    p = np.nextafter(0.0, 1.0)
    expected_mean = family.default_prediction(theta)[0]
    if parametrisation == "location":
        assert expected_mean == pytest.approx(
            _generalized_gamma_location_mean(*theta[0]), rel=16.0 * _EPS
        )

    got = family.expected_shortfall(np.array([p]), theta)[0]
    quantile = family.quantile(np.array([p]), theta)[0]

    # At shape 2 the quantile is a subnormal near e^-742, read from the gamma root's
    # leading term; it is positive at every shape here.
    assert quantile > 0.0
    assert got == expected_mean
    assert got >= quantile


@pytest.mark.parametrize(
    ("parametrisation", "p", "sigma", "shape"),
    [
        ("mean", 1.0e-15, 0.5, 5.0),
        ("mean", 1.0e-8, 0.1, 8.0),
        ("location", 1.0e-12, 0.5, 8.0),
        ("mean", 1.0 - 1.0e-15, 0.1, -5.0),
        ("location", 1.0 - 1.0e-8, 0.1, -8.0),
        ("mean", 0.999, 0.9999999 / 12.0, -12.0),
    ],
)
def test_generalized_gamma_reads_a_gamma_root_below_the_smallest_normal(
    parametrisation, p, sigma, shape
):
    """At gamma shape ``k = Q^-2 < 0.05`` the root of the gamma's lower tail, ``p`` for
    ``Q > 0`` and ``1 - p`` for ``Q < 0``, lies below the smallest normal float64 while
    ``1 - p`` is still below one; the incomplete gamma inverse returns 0 there.  The last row
    sits beside the mean's pole, ``1 + sigma Q = 1e-7``, where ``sigma Q`` rounds.

    Closed form against mpmath at 50 digits: with ``r = sigma/Q`` the shortfall over the mean
    is ``Q(k + r, g)/(1 - p)`` for ``Q > 0`` and ``P(k + r, g)/(1 - p)`` for ``Q < 0``, and the
    location form's mean is ``e^mu k^-r Gamma(k + r)/Gamma(k)``.
    """
    mp = pytest.importorskip("mpmath")
    family = GeneralizedGammaLSS(parametrisation=parametrisation)
    first = 2.0 if parametrisation == "mean" else 0.3
    theta = np.array([[first, sigma, shape]])
    with mp.workdps(50):
        k, r, level = 1 / mp.mpf(shape) ** 2, mp.mpf(sigma) / mp.mpf(shape), mp.mpf(p)
        mean = (
            mp.mpf(first)
            if parametrisation == "mean"
            else mp.exp(first) * k**-r * mp.gamma(k + r) / mp.gamma(k)
        )
        lower = level if shape > 0 else 1 - level
        g = mp.exp(_mp_gamma_log_root(k, mp.log(lower)))
        assert g < np.finfo(np.float64).tiny
        share = (
            mp.gammainc(k + r, g, mp.inf, regularized=True)
            if shape > 0
            else mp.gammainc(k + r, 0, g, regularized=True)
        )
        want = float(mean * share / (1 - level))

    got = family.expected_shortfall(np.array([p]), theta)[0]

    assert got == pytest.approx(want, rel=256.0 * _EPS, abs=0.0)
    assert got >= family.quantile(np.array([p]), theta)[0]


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(("p", "shape"), [(0.5453591617143729, -30.0), (0.25, -50.0), (0.45, 30.0)])
def test_generalized_gamma_shortfall_answers_a_concentrated_law_in_the_band(p, shape):
    """Pins the concentrated-law answer the band route broke: master answers these rows, and
    the band route, which reads a gamma root below the smallest normal, refused them.

    At ``sigma = 1e-18`` the shortfall's gap to the quantile is ``O(sigma)``, far below the
    rounding of either log ratio formed on its own, so both ratios must come from shared
    terms for the shortfall to dominate.  Both round to the mean; the shortfall is checked
    against mpmath at 50 digits, as in the test above.
    """
    mp = pytest.importorskip("mpmath")
    sigma = 1.0e-18
    family = GeneralizedGammaLSS(parametrisation="mean", scale_floor=0.0)
    theta = np.array([[2.0, sigma, shape]])
    with mp.workdps(50):
        k, r, level = 1 / mp.mpf(shape) ** 2, mp.mpf(sigma) / mp.mpf(shape), mp.mpf(p)
        lower = level if shape > 0 else 1 - level
        g = mp.exp(_mp_gamma_log_root(k, mp.log(lower)))
        assert g < np.finfo(np.float64).tiny
        share = (
            mp.gammainc(k + r, g, mp.inf, regularized=True)
            if shape > 0
            else mp.gammainc(k + r, 0, g, regularized=True)
        )
        want = float(2 * share / (1 - level))

    got = family.expected_shortfall(np.array([p]), theta)[0]

    assert got == pytest.approx(want, rel=16.0 * _EPS, abs=0.0)
    assert got >= family.quantile(np.array([p]), theta)[0]


@pytest.mark.parametrize("shape", [-2.0e-8, -5.0e-9, 0.0, 5.0e-9, 2.0e-8])
def test_generalized_gamma_tail_dominates_its_quantile_across_the_zero_shape_threshold(shape):
    family = GeneralizedGammaLSS(parametrisation="location")
    p = 0.9
    mu = 0.2
    sigma = 0.8
    theta = np.array([[mu, sigma, shape]])
    lognormal_limit = (
        np.exp(mu + 0.5 * sigma * sigma) * special.ndtr(sigma - special.ndtri(p)) / (1.0 - p)
    )

    got = family.expected_shortfall(np.array([p]), theta)[0]
    quantile = family.quantile(np.array([p]), theta)[0]

    assert got >= quantile
    assert got == pytest.approx(
        lognormal_limit,
        rel=64.0 * max(abs(shape), _EPS),
    )


@pytest.mark.parametrize(
    "family",
    [TweedieLSS(), TwoPieceNormalLSS(), TwoPieceLogNormalLSS(), NegativeBinomialLS()],
)
def test_uncertified_families_refuse_expected_shortfall(family):
    with pytest.raises(NotImplementedError, match="expected shortfall"):
        resolve_quantity(family, ("expected_shortfall", 0.9))


def test_unit_prior_weights_take_the_bit_identical_unit_expected_shortfall_path():
    cases = (
        (GaussianLS(), np.array([[1.0, 2.0], [-0.5, 0.75]])),
        (GammaLS(), np.array([[2.0, 0.5], [7.0, 1.2]])),
    )
    for family, theta in cases:
        unit = resolve_quantity(family, ("expected_shortfall", 0.995))(theta)
        weighted = resolve_quantity(
            family, ("expected_shortfall", 0.995), weights=np.ones(len(theta))
        )(theta)
        assert np.array_equal(weighted, unit), type(family).__name__


def test_non_unit_weights_refuse_an_unweighted_only_expected_shortfall_family():
    family = LogNormalLS()
    with pytest.raises(NotImplementedError, match="prior-weighted expected shortfall"):
        resolve_quantity(
            family,
            ("expected_shortfall", 0.9),
            weights=np.array([0.5]),
        )


@pytest.mark.parametrize(
    ("family", "theta"),
    [
        (GaussianLS(), np.array([[0.0, 1.0]])),
        (GammaLS(), np.array([[1.0, 0.5]])),
        (LogNormalLS(), np.array([[1.0, 0.5]])),
        (GeneralizedParetoLSS(), np.array([[1.0, 0.5]])),
        (GeneralizedGammaLSS(), np.array([[1.0, 0.5, 0.2]])),
    ],
)
def test_family_expected_shortfall_requires_an_interior_probability(family, theta):
    with pytest.raises(ValueError, match="strictly inside"):
        family.expected_shortfall(np.array([1.0]), theta)
