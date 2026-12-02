"""Exact coefficient-working-row regressions for direct GLM fitting."""

from __future__ import annotations

import numpy as np
import pytest

from superglm._tweedie import tweedie_logpdf
from superglm.distributions import Binomial, Gamma, Gaussian, Poisson, Tweedie
from superglm.links import IdentityLink, LogitLink, LogLink, SqrtLink
from superglm.solvers.working_rows import (
    _gamma_log_observed_rows,
    _tweedie_log_observed_rows,
    coefficient_initial_intercept,
    coefficient_working_rows,
)


@pytest.mark.parametrize("quantity", ["step", "weight", "score", "first", "second"])
def test_binomial_log_lower_tail_fisher_rows(quantity):
    from superglm.distributions import clip_mu
    from superglm.reml.w_derivatives import compute_d2W_deta2, compute_dW_deta

    family, link = Binomial(), LogLink()
    eta = np.array([-20.0, -80.0, -20.0, -80.0, -80.0])
    y = np.array([0.0, 0.0, 1.0, 0.25, 1.0])
    w = np.array([2.0, 3.0, 0.5, 4.0, 0.0])
    p = np.exp(eta)
    mu = clip_mu(p, family)
    rows = coefficient_working_rows(
        distribution=family, link=link, y=y, mu=mu, eta=eta, sample_weight=w, prefer_observed=False
    )
    step = rows.response - eta
    actual, expected = {
        "step": (step, np.where(w > 0, y / p - 1, 0)),
        "weight": (rows.weights, w * p / (1 - p)),
        "score": (rows.weights * step, w * (y - p) / (1 - p)),
        "first": (compute_dW_deta(link, family, mu, eta, w), w * p / (1 - p) ** 2),
        "second": (compute_d2W_deta2(link, family, mu, eta, w), w * p * (1 + p) / (1 - p) ** 3),
    }[quantity]
    np.testing.assert_allclose(actual, expected, rtol=8 * np.finfo(float).eps, atol=0)


def test_gaussian_identity_preserves_exact_constant_working_rows() -> None:
    y = np.array([1.0, -3.0, 7.5])
    eta = np.array([1.0e16, -1.0e16, 3.0])
    sample_weight = np.array([0.5, 2.0, 4.0])

    rows = coefficient_working_rows(
        distribution=Gaussian(),
        link=IdentityLink(),
        y=y,
        mu=eta,
        eta=eta,
        sample_weight=sample_weight,
        prefer_observed=False,
    )

    np.testing.assert_array_equal(rows.response, y)
    np.testing.assert_array_equal(rows.weights, sample_weight)
    assert not np.shares_memory(rows.response, y)
    assert not np.shares_memory(rows.weights, sample_weight)


def test_gamma_log_uses_exact_observed_newton_rows() -> None:
    y = np.array([0.25, 1.5, 8.0, 3.0])
    mu = np.array([0.5, 1.0, 4.0, 6.0])
    eta = np.log(mu)
    sample_weight = np.array([2.0, 0.5, 3.0, 0.0])

    rows = coefficient_working_rows(
        distribution=Gamma(),
        link=LogLink(),
        y=y,
        mu=mu,
        eta=eta,
        sample_weight=sample_weight,
        prefer_observed=True,
    )

    assert rows.curvature_source == "observed"
    np.testing.assert_allclose(
        rows.weights,
        sample_weight * y / mu,
        rtol=0.0,
        atol=0.0,
    )
    expected_z = eta.copy()
    active = sample_weight > 0.0
    expected_z[active] += (y[active] - mu[active]) / y[active]
    np.testing.assert_allclose(rows.response, expected_z, rtol=2e-16, atol=2e-16)


EPS = np.finfo(np.float64).eps
# Zero rows included: Tweedie/log curvature is positive at y = 0.
TWEEDIE_Y = np.array([0.0, 0.0, 1.0e-9, 0.3, 1.0, 4.0, 25.0])
TWEEDIE_MU = np.array([0.05, 3.0, 0.9, 1.0, 1.0, 2.0, 0.5])
TWEEDIE_W = np.array([1.0, 2.5, 1.0, 0.5, 1.0, 3.0, 1.0])


def _tweedie_log_rows(p: float):
    return coefficient_working_rows(
        distribution=Tweedie(p),
        link=LogLink(),
        y=TWEEDIE_Y,
        mu=TWEEDIE_MU,
        eta=np.log(TWEEDIE_MU),
        sample_weight=TWEEDIE_W,
        prefer_observed=True,
    )


@pytest.mark.parametrize("p", [1.1, 1.5, 1.8, 1.95])
def test_tweedie_log_observed_rows_are_the_exact_newton_model(p: float) -> None:
    """W = -d2l/deta2 and z = eta + (dl/deta) / W for l = log f at phi = 1."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50
    rows = _tweedie_log_rows(p)
    assert rows.curvature_source == "observed"
    eta = np.log(TWEEDIE_MU)
    for i, (y, mu, w) in enumerate(zip(TWEEDIE_Y, TWEEDIE_MU, TWEEDIE_W, strict=True)):
        # tweedie_logpdf depends on the mean only through -w d(y, mu) / 2, whose
        # eta-dependent part is this closed form; mpmath differentiates it.
        P, Y, W = mp.mpf(p), mp.mpf(y), mp.mpf(w)

        def loglik(t, P=P, Y=Y, W=W):
            return W * (Y * mp.exp((1 - P) * t) / (1 - P) - mp.exp((2 - P) * t) / (2 - P))

        at = mp.log(mp.mpf(mu))
        score, curvature = mp.diff(loglik, at, 1), -mp.diff(loglik, at, 2)
        # W: c = (2-p)mu + (p-1)y adds two non-negative products (3u), one pow
        # within an ulp (2u) and two products (2u): 7u.
        assert abs(float(mp.mpf(rows.weights[i]) / curvature - 1)) <= 7 * EPS / 2
        # z: y - mu (u), the quotient by c (3u + u), then the sum with eta (u);
        # 1e-40 covers the 50-digit differentiation itself where z is zero.
        step = float(score / curvature)
        expected = mp.mpf(eta[i]) + score / curvature
        bound = (EPS / 2) * (6 * abs(step) + abs(eta[i])) + 1e-40
        assert abs(float(mp.mpf(rows.response[i]) - expected)) <= bound


@pytest.mark.parametrize("p", [1.1, 1.5, 1.8, 1.95])
def test_tweedie_log_observed_rows_differentiate_tweedie_logpdf(p: float) -> None:
    """Central differences of the package's own density recover W and W (z - eta)."""
    rows = _tweedie_log_rows(p)
    eta = np.log(TWEEDIE_MU)

    def logpdf(shift):
        return tweedie_logpdf(TWEEDIE_Y, np.exp(eta + shift), 1.0, p, weights=TWEEDIE_W)

    centre = logpdf(0.0)
    # |d^k l / deta^k| <= M e^h for every k (|1-p|, |2-p| < 1), and each density
    # value is within delta = 64 eps max(1, |l|). Steps minimise truncation plus
    # round-off: h^2 M / 6 + delta / h for the score, h^2 M / 12 + 4 delta / h^2
    # for the curvature.
    bound_m = TWEEDIE_W * (TWEEDIE_Y * TWEEDIE_MU ** (1 - p) + TWEEDIE_MU ** (2 - p)) * np.e
    delta = 64 * EPS * np.maximum(1.0, np.abs(centre))
    h1 = np.cbrt(3 * delta / bound_m)
    h2 = (48 * delta / bound_m) ** 0.25
    score = (logpdf(h1) - logpdf(-h1)) / (2 * h1)
    curvature = -(logpdf(h2) - 2 * centre + logpdf(-h2)) / h2**2
    np.testing.assert_array_less(
        np.abs(rows.weights * (rows.response - eta) - score),
        h1**2 * bound_m / 6 + delta / h1,
    )
    np.testing.assert_array_less(
        np.abs(rows.weights - curvature),
        h2**2 * bound_m / 12 + 4 * delta / h2**2,
    )


def test_tweedie_log_observed_rows_reduce_to_gamma_at_p_two() -> None:
    """At p = 2, c = y: W = w y / mu and z = eta + (y - mu) / y, the Gamma/log rows."""
    y = TWEEDIE_Y[2:]
    mu = TWEEDIE_MU[2:]
    w = TWEEDIE_W[2:]
    eta = np.log(mu)
    tweedie_w, tweedie_z = _tweedie_log_observed_rows(2.0, y=y, mu=mu, eta=eta, sample_weight=w)
    gamma_w, gamma_z = _gamma_log_observed_rows(
        y=y, mu=mu, eta=eta, sample_weight=w, active=w > 0.0
    )
    # 0 * mu + 1 * y is exactly y, so the responses take identical operations;
    # the weights differ by one pow (2u) and the order of two products (2u each).
    np.testing.assert_array_equal(tweedie_z, gamma_z)
    np.testing.assert_allclose(tweedie_w, gamma_w, rtol=3 * EPS, atol=0.0)


def test_observed_newton_can_be_disabled_for_fisher_controller() -> None:
    y = np.array([0.5, 2.0, 4.0])
    mu = np.array([1.0, 1.5, 3.0])
    eta = np.log(mu)
    sample_weight = np.array([1.0, 2.0, 0.5])

    rows = coefficient_working_rows(
        distribution=Gamma(),
        link=LogLink(),
        y=y,
        mu=mu,
        eta=eta,
        sample_weight=sample_weight,
        prefer_observed=False,
    )

    assert rows.curvature_source == "fisher"
    np.testing.assert_allclose(rows.weights, sample_weight, rtol=2e-16, atol=2e-16)
    np.testing.assert_allclose(rows.response, eta + (y - mu) / mu)


def test_unapproved_family_link_pairs_retain_fisher_scoring() -> None:
    y = np.array([0.0, 1.0, 3.0])
    mu = np.array([0.5, 1.5, 2.5])
    sample_weight = np.array([1.0, 2.0, 0.5])

    poisson = coefficient_working_rows(
        distribution=Poisson(),
        link=LogLink(),
        y=y,
        mu=mu,
        eta=np.log(mu),
        sample_weight=sample_weight,
        prefer_observed=True,
    )
    gamma_identity = coefficient_working_rows(
        distribution=Gamma(),
        link=IdentityLink(),
        y=np.maximum(y, 0.25),
        mu=mu,
        eta=mu,
        sample_weight=sample_weight,
        prefer_observed=True,
    )

    assert poisson.curvature_source == "fisher"
    assert gamma_identity.curvature_source == "fisher"


def test_non_finite_observed_rows_keep_their_curvature_and_reject_the_step() -> None:
    """One-engine design §3.11: the curvature is the pair's declaration, so an
    unrepresentable observed row marks the rows for rejection rather than swap
    in Fisher rows."""
    y = np.array([2.0, 1.0])
    mu = np.ones(2)
    eta = np.log(mu)
    sample_weight = np.array([1.0e308, 1.0])

    rows = coefficient_working_rows(
        distribution=Gamma(),
        link=LogLink(),
        y=y,
        mu=mu,
        eta=eta,
        sample_weight=sample_weight,
        prefer_observed=True,
    )

    assert rows.curvature_source == "observed"
    assert rows.rejection_reason == "nonfinite_observed_rows"
    assert not np.all(np.isfinite(rows.weights))


def test_zero_observed_rows_are_a_valid_newton_model() -> None:
    """The ``> 0`` condition is gone: an observed row that underflows to zero
    keeps the observed model, with no rejection (design §3.11)."""
    # w y / mu = 5e-324 * 2 / 4 rounds to zero
    rows = coefficient_working_rows(
        distribution=Gamma(),
        link=LogLink(),
        y=np.array([2.0, 2.0]),
        mu=np.array([4.0, 1.0]),
        eta=np.log(np.array([4.0, 1.0])),
        sample_weight=np.array([5.0e-324, 1.0]),
        prefer_observed=True,
    )
    assert rows.weights[0] == 0.0
    assert rows.curvature_source == "observed"
    assert rows.rejection_reason is None


def test_nb2_observed_rows_keep_a_score_their_curvature_cannot_hold() -> None:
    """At ``y = 0`` NB2's observed information is ``theta^2 mu / (mu + theta)^2``
    and its score ``-theta mu / (mu + theta)``: at ``theta = 1e-300`` float64
    holds the score and not the curvature.  Every row keeps its score; the one
    whose curvature underflowed carries it on its Fisher curvature."""
    from superglm.distributions import NegativeBinomial

    theta = 1e-300
    y = np.array([0.0, 1.0, 2.0, 4.0])
    mu = np.full(4, 1.75)
    eta = np.log(mu)
    rows = {
        observed: coefficient_working_rows(
            distribution=NegativeBinomial(theta=theta),
            link=LogLink(),
            y=y,
            mu=mu,
            eta=eta,
            sample_weight=np.ones(4),
            prefer_observed=observed,
        )
        for observed in (True, False)
    }
    newton, fisher = rows[True], rows[False]
    assert newton.curvature_source == "observed" and newton.rejection_reason is None
    score = (y - mu) * theta / (mu + theta)
    np.testing.assert_allclose(
        newton.weights * (newton.response - eta), score, rtol=64 * np.finfo(float).eps
    )
    assert newton.weights[0] == fisher.weights[0] > 0.0
    # the rows float64 holds keep the observed information
    np.testing.assert_allclose(
        newton.weights[1:],
        mu[1:] * theta * (y[1:] + theta) / (mu[1:] + theta) ** 2,
        rtol=64 * np.finfo(float).eps,
    )


def test_poisson_sqrt_exact_zero_uses_structural_fisher_limit() -> None:
    y = np.array([0.0, 1.0e-30, 1.0e-16, 100.0, 1.0e12])
    eta = np.array([0.0, -0.0, 0.0, -0.0, 0.0])
    sample_weight = np.array([0.5, 1.0, 2.0, 3.0, 4.0])

    rows = coefficient_working_rows(
        distribution=Poisson(),
        link=SqrtLink(),
        y=y,
        mu=np.full_like(y, 1.0e-50),
        eta=eta,
        sample_weight=sample_weight,
        prefer_observed=False,
    )

    np.testing.assert_allclose(
        rows.weights,
        4.0 * sample_weight,
        rtol=2.0e-16,
        atol=0.0,
    )
    np.testing.assert_array_equal(
        rows.response,
        np.copysign(np.sqrt(y), eta),
    )


def test_poisson_sqrt_tiny_nonzero_predictor_keeps_fisher_row() -> None:
    eta = np.array([1.0e-6, -1.0e-4, 1.0e-60, -1.0e-150])
    y = eta**2
    numerically_floored_mu = np.maximum(y, 1.0e-50)

    rows = coefficient_working_rows(
        distribution=Poisson(),
        link=SqrtLink(),
        y=y,
        mu=numerically_floored_mu,
        eta=eta,
        sample_weight=np.ones_like(y),
        prefer_observed=False,
    )

    np.testing.assert_array_equal(rows.weights, np.full_like(y, 4.0))
    np.testing.assert_allclose(rows.response, eta, rtol=2.0e-16, atol=0.0)


@pytest.mark.parametrize(
    "eta",
    [
        np.array([np.nextafter(0.0, 1.0), -1.0e-307]),
        np.array([1.0e-305] * 20),
    ],
)
def test_poisson_sqrt_unrepresentable_fisher_system_uses_finite_trust_response(
    eta: np.ndarray,
) -> None:
    y = np.full_like(eta, 100.0)

    rows = coefficient_working_rows(
        distribution=Poisson(),
        link=SqrtLink(),
        y=y,
        mu=eta**2,
        eta=eta,
        sample_weight=np.ones_like(y),
        prefer_observed=False,
    )

    np.testing.assert_array_equal(rows.weights, np.full_like(y, 4.0))
    np.testing.assert_array_equal(
        rows.response,
        np.copysign(np.sqrt(y), eta),
    )
    assert np.all(np.isfinite(rows.response))


def test_poisson_sqrt_representable_large_fisher_system_is_unchanged() -> None:
    eta = np.array([1.0e-300, -1.0e-300])
    y = np.full_like(eta, 100.0)

    rows = coefficient_working_rows(
        distribution=Poisson(),
        link=SqrtLink(),
        y=y,
        mu=eta**2,
        eta=eta,
        sample_weight=np.ones_like(y),
        prefer_observed=False,
    )

    expected = 0.5 * (eta + y / eta)
    np.testing.assert_array_equal(rows.response, expected)


def test_poisson_sqrt_initial_intercept_preserves_tiny_response_mean() -> None:
    y = np.array([1.0e-30, 4.0e-30])
    weights = np.array([1.0, 3.0])

    intercept = coefficient_initial_intercept(
        distribution=Poisson(),
        link=SqrtLink(),
        y=y,
        sample_weight=weights,
    )

    assert intercept**2 == pytest.approx(
        np.average(y, weights=weights),
        rel=2.0e-16,
    )


def test_a_zero_weight_fisher_row_contributes_exact_zeros_at_a_sqrt_cusp() -> None:
    """Tweedie/sqrt at ``eta = 0`` has ``h' = 0``: its Fisher weight is 0 and the
    textbook response ``eta + (y - mu) / h'`` is infinite, so ``W z`` was NaN and
    poisoned every normal-equations sum (the chain's solve then refused the
    iterate and ``auto`` refit it on gram).  The row carries no information,
    and its score ``w (y - mu) h' / V`` is exactly zero, so ``W z`` and ``W (z -
    eta)`` must be too (Wood, Pya & Saefken 2016, §3.3: only ``w z`` is needed).
    """
    eta = np.array([0.0, 0.0, 0.5])
    mu = np.maximum(eta**2, 1e-50)
    rows = coefficient_working_rows(
        distribution=Tweedie(p=1.75),
        link=SqrtLink(),
        y=np.array([0.0, 2.0, 1.0]),
        mu=mu,
        eta=eta,
        sample_weight=np.ones(3),
        prefer_observed=False,
    )
    assert np.array_equal(rows.weights[:2], [0.0, 0.0])
    assert np.all(np.isfinite(rows.response))
    np.testing.assert_array_equal((rows.weights * rows.response)[:2], [0.0, 0.0])
    np.testing.assert_array_equal((rows.weights * (rows.response - eta))[:2], [0.0, 0.0])
    assert rows.response[2] == eta[2] + (1.0 - mu[2]) / (2.0 * eta[2])


def _null_mode_rows(family: str, link: str, n: int = 400):
    """A response, prior weights and an offset the pair's mean space accepts."""
    rng = np.random.default_rng(20261030)
    if family == "rare binomial":
        # Two events in 10,000 unit-weight rows and no offset: a mean of 2e-4.
        y = np.zeros(10_000)
        y[[17, 5003]] = 1.0
        return y, np.ones(10_000), np.zeros(10_000)
    weights = rng.uniform(0.5, 2.0, n)
    if link in ("identity", "inverse"):
        offset = rng.uniform(0.0, 10.0, n)
        mean = 1.0 / (2.0 + offset) if link == "inverse" else 2.0 + offset
    elif link == "log":
        offset = np.log(rng.uniform(0.05, 1.0, n))
        mean = np.exp(0.5 + offset)
    else:
        offset = rng.uniform(-2.0, 1.0, n)
        mean = 1.0 / (1.0 + np.exp(0.5 - offset))
    y = {
        "gaussian": lambda: mean + rng.normal(0.0, 0.3, n),
        "poisson": lambda: rng.poisson(mean).astype(float),
        "gamma": lambda: rng.gamma(5.0, mean / 5.0),
        "tweedie": lambda: rng.gamma(2.0, 0.5, n) * rng.poisson(mean),
        "nb2": lambda: rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float),
        "binomial": lambda: (rng.uniform(size=n) < mean).astype(float),
    }[family]()
    return y, weights, offset


@pytest.mark.parametrize(
    "family, link",
    [
        ("gaussian", "identity"),
        ("gaussian", "log"),
        ("poisson", "log"),
        ("poisson", "identity"),
        ("gamma", "log"),
        ("gamma", "inverse"),
        ("tweedie", "log"),
        ("binomial", "logit"),
        ("binomial", "probit"),
        ("binomial", "cloglog"),
        ("nb2", "log"),
        ("rare binomial", "logit"),
    ],
)
def test_the_null_mode_given_an_offset_solves_the_intercept_score(family, link) -> None:
    """``null_fit_eta`` is the intercept-only maximum-likelihood fit given the
    offset, for every pair: its score ``s = sum w (y - mu) mu' / V`` vanishes
    to the null fit's stop.  Where no closed form exists, the fit stops on a
    relative deviance change ``r = 1e-10`` after a Fisher step, whose
    deviance change is ``s**2 / I`` to second order (``I`` the intercept's
    information) and which leaves a smaller score, so ``|s| <= sqrt(r D I)``
    for the deviance ``D``, doubled for the second-order terms.  Mutation:
    4767b8a7 placed the offset-free intercept against the offset for every
    pair but a log link with a power variance: on the Gamma/inverse and
    Poisson/identity pairs rows fell on the clips, and the Gaussian/identity,
    binomial and NB2 scores were of order ``sqrt(D I)``; a87b1ac4 placed a
    binomial mean of 2e-4 with no offset at the start's clamp 1e-3, a score of
    -8.
    """
    from superglm.distributions import Binomial, NegativeBinomial, resolve_distribution
    from superglm.links import resolve_link
    from superglm.solvers.working_rows import null_fit_eta

    distribution = {
        "tweedie": Tweedie(p=1.5),
        "nb2": NegativeBinomial(theta=2.0),
        "rare binomial": Binomial(),
    }.get(family) or resolve_distribution(family)
    link_ = resolve_link(link, distribution)
    y, weights, offset = _null_mode_rows(family, link)

    eta = null_fit_eta(
        distribution=distribution,
        link=link_,
        y=y,
        sample_weight=weights,
        offset=offset,
        weight_semantics="prior",
    )

    assert eta is not None
    mu = link_.inverse(eta)
    dmu = link_.deriv_inverse(eta)
    variance = distribution.variance(mu)
    score = float(np.sum(weights * (y - mu) * dmu / variance))
    information = float(np.sum(weights * dmu**2 / variance))
    deviance = float(np.sum(weights * distribution.deviance_unit(y, mu)))
    assert abs(score) <= 2.0 * np.sqrt(1e-10 * deviance * information), (score, information)


@pytest.mark.parametrize("varying_offset", [False, True])
@pytest.mark.parametrize("y_value", [0.0, 1.0])
def test_a_binomial_mean_of_zero_or_one_has_no_null_mode(y_value, varying_offset) -> None:
    """An all-zero or all-one binomial response has no finite intercept under
    any offset, so there is no mode to seed from, whatever the logit link's
    own clamp of the mean to ``[1e-15, 1 - 1e-15]`` would make of it.
    Mutation: reading the link at the clamped mean, or fitting the intercept
    given a varying offset, returns a mode held at the tail, whose weight
    seeds every random effect at the lambda floor.
    """
    from superglm.solvers.working_rows import null_fit_eta

    eta = null_fit_eta(
        distribution=Binomial(),
        link=LogitLink(),
        y=np.full(50, y_value),
        sample_weight=np.ones(50),
        offset=np.linspace(-1.0, 0.0, 50) if varying_offset else np.zeros(50),
        weight_semantics="prior",
    )

    assert eta is None


def test_a_null_mode_on_a_clip_that_cannot_raise_its_weight_is_returned() -> None:
    """Poisson's Fisher weight under the square-root link is ``4 w`` at every
    ``eta``.  An all-zero response has the intercept-only mode ``eta = 0``,
    whose mean ``clip_mu`` floors at 1e-50; the floor cannot raise that
    weight, so the mode is returned as it is.  The weight's slope bracket
    there, ``2 mu'' - mu'**2 V' / V = 4 - 4``, cancels only to rounding.
    Mutation: a87b1ac4 refused every clipped row, and deciding the bracket's
    sign with no rounding band refuses this one.
    """
    from superglm.solvers.working_rows import null_fit_eta

    eta = null_fit_eta(
        distribution=Poisson(),
        link=SqrtLink(),
        y=np.zeros(50),
        sample_weight=np.ones(50),
        offset=np.zeros(50),
        weight_semantics="prior",
    )

    assert eta is not None
    assert np.array_equal(eta, np.zeros(50))
