"""A continuous family's fit with dispersion 0 (#829): its law is the point mass at each mean.

Its likelihood has no upper bound, so log-likelihood and information criteria are reported as
unavailable (``NaN``). References: the randomised PIT of Dunn and Smyth (1996, *JCGS* 5(3)) at a
point mass (uniform where the response equals its mean, 0 below, 1 above), and SciPy's laws for a
fit with spread.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from superglm import Numeric, Spline, SuperGLM, families
from superglm.inference import checks

U = 2.0**-53
CLIP = (1e-10, 1.0 - 1e-10)
N = 20
SEED = 7

FAMILIES = {
    "gaussian": lambda: "gaussian",
    "gamma": lambda: "gamma",
    "tweedie": lambda: families.tweedie(p=1.5),
}
# (weight contract, prior weights): unit, prior-weighted, frequency, and a weight unit the
# solver lifts (its dispersion is then read in the solver's unit).
CONTRACTS = {
    "unit": ("prior", None),
    "prior": ("prior", np.linspace(1.0, 3.0, N)),
    "frequency": ("frequency", None),
    "lifted": ("prior", np.full(N, 2.0**-700)),
}


def _exact_fit(family: str, contract: str):
    """``y = 1`` on ``x = 0``: the fit is exact and its dispersion is 0."""
    semantics, weights = CONTRACTS[contract]
    X = pd.DataFrame({"x": np.zeros(N)})
    y = np.ones(N)
    model = SuperGLM(
        family=FAMILIES[family](),
        features={"x": Numeric()},
        selection_penalty=0.0,
        weight_semantics=semantics,
    ).fit(X, y, sample_weight=weights)
    return model, X, y, weights


@pytest.mark.parametrize("contract", list(CONTRACTS))
@pytest.mark.parametrize("family", list(FAMILIES))
def test_an_exact_fit_has_no_likelihood_to_report(family, contract):
    """A user inspecting an exact fit (zero dispersion) would see arbitrary floored log-likelihood and AIC values instead of ``NaN`` in ``metrics()`` and ``unavailable`` in ``summary()``."""
    model, X, y, weights = _exact_fit(family, contract)
    assert model.result.phi == 0.0
    summary, metrics = model.summary(), model.metrics(X, y, weights)
    for name in ("log_likelihood", "aic", "bic"):
        assert math.isnan(summary._info[name]) and math.isnan(getattr(metrics, name))
    assert str(summary).count("unavailable") >= 3


@pytest.mark.parametrize("value", [0.0, 3.0, 300.0])
def test_a_constant_response_has_no_likelihood_under_reml(value):
    """A user running ``fit_reml()`` on a constant Gaussian response would see arbitrary shift-dependent log-likelihood and AIC values (13,609 at 3 versus 11,767 at 300) from rounding-sized dispersion."""
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 100)})
    model = SuperGLM(family="gaussian", features={"x": Spline(k=6)}).fit_reml(
        X, np.full(100, value)
    )
    summary, metrics = model.summary(), model.metrics(X, np.full(100, value))
    for name in ("log_likelihood", "aic", "aicc"):
        assert math.isnan(summary._info[name]) and math.isnan(getattr(metrics, name))


@pytest.mark.parametrize("contract", list(CONTRACTS))
@pytest.mark.parametrize("family", list(FAMILIES))
def test_point_mass_residual_is_uniform_at_the_mean(family, contract):
    """At a response equal to its mean the PIT is the seed's uniform draw (Dunn and Smyth's
    jump ``[0, 1]``); doubled it is 1, halved 0, each read through the residual's clip."""
    model, X, y, weights = _exact_fit(family, contract)
    metrics = model.metrics(X, y, weights)
    draw = np.random.default_rng(SEED).uniform(size=N)
    np.testing.assert_array_equal(
        metrics.residuals("quantile", seed=SEED), stats.norm.ppf(np.clip(draw, *CLIP))
    )
    above = model.metrics(X, 2.0 * y, weights).residuals("quantile", seed=SEED)
    below = model.metrics(X, 0.5 * y, weights).residuals("quantile", seed=SEED)
    np.testing.assert_array_equal(above, np.full(N, stats.norm.ppf(CLIP[1])))
    np.testing.assert_array_equal(below, np.full(N, stats.norm.ppf(CLIP[0])))


@pytest.mark.parametrize("family", list(FAMILIES))
def test_point_mass_tie_tolerance_is_in_units_of_roundoff(family):
    """A response an ulp from its mean is tied (``64 u`` of the two values' size); one
    ``2**-40`` above it is not."""
    model, X, y, _ = _exact_fit(family, "unit")
    draw = np.random.default_rng(SEED).uniform(size=N)
    near = model.metrics(X, y + 4.0 * U, None).residuals("quantile", seed=SEED)
    np.testing.assert_array_equal(near, stats.norm.ppf(np.clip(draw, *CLIP)))
    off = model.metrics(X, y + 2.0**-40, None).residuals("quantile", seed=SEED)
    np.testing.assert_array_equal(off, np.full(N, stats.norm.ppf(CLIP[1])))


def _flags(model, X, y, weights, *, replicated: bool) -> dict[str, bool]:
    rows = checks.glm_residual_rows(model, X, y, sample_weight=weights)
    replicates = checks.glm_null_replicates(model, X, rows, n_draws=19) if replicated else None
    return {
        "qq": checks.qq_check(rows, replicates=replicates).flagged,
        "pit": checks.pit_check(rows, replicates=replicates).flagged,
        "bins": checks.residual_bins(
            rows, np.zeros(rows.n_rows), name="x", replicates=replicates
        ).flagged,
        "ae": checks.actual_expected_table(
            model, X, y, sample_weight=weights, replicates=replicates
        ).flagged,
    }


@pytest.mark.parametrize("replicated", [False, True], ids=["known", "replicates"])
@pytest.mark.parametrize("contract", ["unit", "prior", "frequency"])
@pytest.mark.parametrize("family", list(FAMILIES))
def test_glm_checks_are_calm_on_an_exact_fit_and_flag_a_response_off_its_mean(
    family, contract, replicated
):
    """Every GLM check reads the point-mass rows like any other: calm where the fit is exact,
    flagged where the response is doubled, with and without null replicates."""
    model, X, y, weights = _exact_fit(family, contract)
    assert _flags(model, X, y, weights, replicated=replicated) == dict.fromkeys(
        ("qq", "pit", "bins", "ae"), False
    )
    assert _flags(model, X, 2.0 * y, weights, replicated=replicated) == dict.fromkeys(
        ("qq", "pit", "bins", "ae"), True
    )


@pytest.mark.parametrize("family", list(FAMILIES))
def test_null_replicates_draw_the_point_mass(family):
    """A replicate of an exact fit draws each row at its mean, so every replicate residual is a
    tied row's uniform draw: finite and strictly inside the clip."""
    model, X, y, _ = _exact_fit(family, "prior")
    rows = checks.glm_residual_rows(model, X, y)
    replicates = checks.glm_null_replicates(model, X, rows, n_draws=5)
    assert np.all(np.abs(replicates.quantile) < stats.norm.ppf(CLIP[1]))


def _spread_book(family: str):
    rng = np.random.default_rng(3)
    n = 200
    x = rng.uniform(-1.0, 1.0, n)
    mu = np.exp(0.3 + 0.5 * x)
    if family == "gaussian":
        y = mu + rng.normal(0.0, 0.3, n)
    elif family == "gamma":
        y = rng.gamma(4.0, mu / 4.0)
    else:
        y = np.where(rng.uniform(size=n) < 0.3, 0.0, rng.gamma(2.0, mu / 2.0))
    weights = rng.uniform(0.5, 3.0, n)
    model = SuperGLM(
        family=FAMILIES[family](), features={"x": Numeric()}, selection_penalty=0.0
    ).fit(pd.DataFrame({"x": x}), y, sample_weight=weights)
    return model, pd.DataFrame({"x": x}), y, weights


def _tweedie_pit(y, mu, phi, w, p, rng):
    """The compound Poisson-gamma CDF of Dunn and Smyth's series, a zero response at its
    seeded uniform point of ``[0, P(Y = 0)]``, summed in the residual's own order; above its
    median a row reads one less its survival, ``sum P(N = k) Q(k a, y / scale)`` over 200
    claims. Also returns which rows read the survival."""
    lam = w * np.power(mu, 2 - p) / ((2 - p) * phi)
    scale = phi * (p - 1) * np.power(mu, p - 1) / w
    p_zero = np.exp(-lam)
    pit = np.empty_like(y)
    zero = y == 0
    pit[zero] = rng.uniform(0.0, p_zero[zero])
    lam_p, scale_p, cdf = lam[~zero], scale[~zero], p_zero[~zero].copy()
    k_max = max(int(float(np.max(lam_p)) + 6 * np.sqrt(max(float(np.max(lam_p)), 1))) + 1, 5)
    for k in range(1, k_max + 1):
        cdf += stats.poisson.pmf(k, lam_p) * stats.gamma.cdf(
            y[~zero], a=k * (2 - p) / (p - 1), scale=scale_p
        )
    above = cdf > 0.5
    survival = sum(
        stats.poisson.pmf(k, lam_p[above])
        * stats.gamma.sf(y[~zero][above], a=k * (2 - p) / (p - 1), scale=scale_p[above])
        for k in range(1, 201)
    )
    cdf[above] = 1.0 - survival
    pit[~zero] = cdf
    upper = np.zeros(len(y), dtype=bool)
    upper[np.flatnonzero(~zero)[above]] = True
    return pit, upper


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("family", list(FAMILIES))
def test_a_fit_with_spread_keeps_its_residuals_bit_for_bit(family):
    """Pins master's residuals of a prior-weighted fit with spread in every row: SciPy's CDF at
    ``phi / w`` (the Tweedie series), drawn on the method's own stream, bit for bit. A Tweedie
    row above its median reads its survival in its own right, which the truncated series misses
    by up to the Poisson mass it leaves out: there the residual is one less a 200-claim survival
    series', to rounding (master's moved by up to 3.9e-8 on this book)."""
    model, X, y, w = _spread_book(family)
    metrics = model.metrics(X, y, w)
    mu, phi = metrics._mu, metrics.phi_likelihood
    assert phi > 0.0
    upper = np.zeros(len(y), dtype=bool)
    if family == "gaussian":
        pit = stats.norm.cdf(y, loc=mu, scale=np.sqrt(phi / w))
    elif family == "gamma":
        pit = stats.gamma.cdf(y, a=w / phi, scale=mu * phi / w)
    else:
        pit, upper = _tweedie_pit(y, mu, phi, w, 1.5, np.random.default_rng(SEED))
    found = metrics.residuals("quantile", seed=SEED)
    expected = stats.norm.ppf(np.clip(pit, *CLIP))
    np.testing.assert_array_equal(found[~upper], expected[~upper])
    np.testing.assert_allclose(found[upper], expected[upper], rtol=1e-12, atol=1e-12)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_a_positive_subnormal_dispersion_is_the_laws_own(semantics):
    """Pins master's likelihood at a positive subnormal dispersion, which the zero-dispersion
    floor must not touch: only exactly 0 is floored. At ``phi = 1e-310`` a Tweedie row of weight
    ``1e-310`` has dispersion ``phi / w = 1``; its log-likelihood is the evaluator's own at that
    ``phi`` under either weight contract (the prior one is -1.02861522 at ``y = mu = 1``,
    ``p = 1.5``: the reviewers' case on #830).

    Mutation check: flooring every ``phi`` below the smallest normal float (``max(phi, tiny)``)
    reads -9.44156277 under the prior contract.
    """
    from superglm._tweedie import tweedie_logpdf
    from superglm.distributions import weighted_log_likelihood

    phi, y, mu, w = 1e-310, np.array([1.0]), np.array([1.0]), np.array([1e-310])
    family = families.tweedie(p=1.5)
    got = weighted_log_likelihood(family, y, mu, w, phi, weight_semantics=semantics)
    if semantics == "prior":
        expected = float(np.sum(tweedie_logpdf(y, mu, phi, 1.5, weights=w)))
        assert expected == pytest.approx(-1.02861522, rel=1e-8, abs=0)
    else:
        expected = float(np.sum(w * tweedie_logpdf(y, mu, phi, 1.5, weights=np.ones(1))))
    assert got == pytest.approx(expected, rel=64 * 2.0**-53, abs=0)
