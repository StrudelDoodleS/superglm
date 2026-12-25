"""GLM quantile residuals far in either tail, read from each row's log tails.

Past the clip ``[1e-10, 1 - 1e-10]`` a row's PIT keeps few digits of its upper tail, or none,
so its residual is read from its two tails, each on its own side. Each family's far rows are
checked here against SciPy's own tails of the row's law, drawn on the residual's own stream
(``numpy.random.default_rng(seed)``), or against mpmath's for the Tweedie series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from superglm import Numeric, SuperGLM
from superglm.distributions import Gamma, NegativeBinomial, Tweedie
from tests._beta_tail_oracle import mp

SEED = 11


def _book(family, draw, n: int = 300):
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n)})
    mean = np.exp(0.2 + 0.3 * X["x"].to_numpy())
    model = SuperGLM(family=family, features={"x": Numeric()}).fit(X, draw(rng, mean))
    return model, X, draw(rng, mean)


def test_far_gamma_rows_read_each_tail_on_its_own_side():
    """Rows at 40 times and ``1e-12`` times their mean under a gamma of shape about 4: their
    tails, near ``1e-64`` and ``1e-47``, are SciPy's ``sf`` and ``cdf`` at shape ``1 / phi`` and
    scale ``mu phi``, and each residual is ``Phi^-1`` of its own tail, about 17 and -14.5.
    Demonstration: at f16f470f5 both stopped at 6.36 and -6.36. Mutation check: reading the rows
    past the clip as their clipped ``ndtri`` again does the same."""
    model, X, y = _book(Gamma(), lambda rng, mean: rng.gamma(4.0, mean / 4.0))
    metrics = model.metrics(X, y)
    mu, phi = metrics._mu, metrics.phi_likelihood
    y[:2] = mu[:2] * np.array([40.0, 1e-12])
    found = model.metrics(X, y).residuals("quantile", seed=SEED)
    upper = stats.gamma.sf(y[0], a=1.0 / phi, scale=mu[0] * phi)
    lower = stats.gamma.cdf(y[1], a=1.0 / phi, scale=mu[1] * phi)
    assert 0.0 < upper < 1e-50 and 0.0 < lower < 1e-40
    assert found[0] == pytest.approx(-special.ndtri(upper), rel=1e-12)
    assert found[1] == pytest.approx(special.ndtri(lower), rel=1e-12)


@pytest.mark.parametrize("family", ["poisson", "negative_binomial"])
def test_a_far_count_is_drawn_on_its_survival_side(family):
    """Counts of 30 and 40 at a mean near 1.4: a randomised PIT on ``[F(y - 1), F(y)]``, whose
    upper tail is ``P(Y >= y) (1 - r) + P(Y > y) r`` at the row's own draw ``r``, each tail
    SciPy's ``sf``, and the residual is ``-Phi^-1`` of it. A count whose tails lie below
    float64's range (400, or 4,000 for the negative binomial) is drawn at the farthest residual
    float64 holds, ``-Phi^-1(2**-1074)``.
    Demonstration: at f16f470f5 each stopped at 6.36. Mutation checks: reading the rows past the
    clip as their clipped ``ndtri`` again does the same; without the floor the last is
    infinite."""
    if family == "poisson":
        model, X, y = _book("poisson", lambda rng, mean: rng.poisson(mean).astype(float))
    else:
        model, X, y = _book(
            NegativeBinomial(theta=3.0),
            lambda rng, mean: rng.negative_binomial(3.0, 3.0 / (3.0 + mean)).astype(float),
        )
    y[:3] = [30.0, 40.0, 400.0 if family == "poisson" else 4000.0]
    metrics = model.metrics(X, y)
    found = metrics.residuals("quantile", seed=SEED)
    r = np.random.default_rng(SEED).random(len(y))[:2]
    mu, k = metrics._mu[:2], y[:2]
    if family == "poisson":
        at_or_above, above = stats.poisson.sf(k - 1, mu), stats.poisson.sf(k, mu)
    else:
        p = 3.0 / (3.0 + mu)
        at_or_above, above = stats.nbinom.sf(k - 1, 3.0, p), stats.nbinom.sf(k, 3.0, p)
    tail = at_or_above * (1.0 - r) + above * r
    assert np.all((0.0 < tail) & (tail < 1e-12))
    np.testing.assert_allclose(found[:2], -special.ndtri(tail), rtol=1e-12)
    assert found[2] == -special.ndtri(2.0**-1074)


def test_a_far_tweedie_row_reads_the_survival_series():
    """A Tweedie row (``p = 1.5``) 150 times a mean whose claim rate is near 1: its survival is
    ``sum P(N = k) Q(k, y / scale)``, summed here by mpmath at 40 digits over 300 claims, and the
    residual is ``-Phi^-1`` of it. The truncated distribution function's series leaves out about
    ``1e-6`` of Poisson mass at that rate, so one less it never reaches a tail this small.
    Demonstration: at f16f470f5 the residual stopped near 4.7. Mutation check: reading the row
    from the truncated series again does the same."""
    model, X, y = _book(
        Tweedie(p=1.5),
        lambda rng, mean: np.where(rng.uniform(size=len(mean)) < 0.4, 0.0, rng.gamma(2.0, mean)),
    )
    metrics = model.metrics(X, y)
    mu, phi = metrics._mu[0], metrics.phi_likelihood
    y[0] = 150.0 * mu
    found = model.metrics(X, y).residuals("quantile", seed=SEED)[0]
    rate, scale = mu**0.5 / (0.5 * phi), 0.5 * phi * mu**0.5
    with mp.workdps(40):
        lam, x = mp.mpf(float(rate)), mp.mpf(float(y[0] / scale))
        survival = mp.fsum(
            mp.exp(-lam) * lam**k / mp.factorial(k) * mp.gammainc(k, x, mp.inf, regularized=True)
            for k in range(1, 301)
        )
        start = -special.ndtri(float(survival))
        expected = mp.findroot(lambda z: mp.log(mp.ncdf(-z)) - mp.log(survival), start)
    assert float(survival) < 1e-20
    assert found == pytest.approx(float(expected), rel=1e-12)


def test_a_count_far_above_a_tiny_negative_binomial_mean_reads_its_small_tail():
    """A count of 1 at size 3 and a held-out mean near ``2.7e-22`` (offset -50 on the log link):
    ``theta / (mu + theta)`` rounds to 1, so SciPy's ``nbinom.sf`` at it reads 0, yet the row's
    upper tail at its draw is ``P(K >= 1) (1 - r) + P(K >= 2) r``, about ``mu (1 - r)``. Its
    reference is the closed form ``P(K >= 1) = 1 - (theta / (mu + theta))^theta`` and ``P(K = 1)
    = theta (theta / (mu + theta))^theta mu / (mu + theta)``, at 50 digits, and the residual,
    about 9.79, is ``-Phi^-1`` of it.

    Demonstration: at 3205a31ff both SciPy tails were 0 and the row read the floor, 38.47.
    Mutation check: reading the tails from ``nbinom.sf`` at ``p = theta / (mu + theta)`` again
    does the same.
    """
    model, X, y = _book(
        NegativeBinomial(theta=3.0),
        lambda rng, mean: rng.negative_binomial(3.0, 3.0 / (3.0 + mean)).astype(float),
    )
    offset = np.zeros(len(y))
    offset[0], y[0] = -50.0, 1.0
    metrics = model.metrics(X, y, offset=offset)
    found = metrics.residuals("quantile", seed=SEED)[0]
    r = np.random.default_rng(SEED).random(len(y))[0]
    with mp.workdps(50):
        mu, theta = mp.mpf(float(metrics._mu[0])), mp.mpf(3)
        zero = (theta / (mu + theta)) ** theta
        at_least_one = 1 - zero
        at_least_two = at_least_one - theta * zero * mu / (mu + theta)
        tail = at_least_one * (1 - mp.mpf(float(r))) + at_least_two * mp.mpf(float(r))
    assert 1e-23 < float(metrics._mu[0]) < 1e-21
    assert found == pytest.approx(-special.ndtri(float(tail)), rel=1e-12)
    assert 9.0 < found < 10.5


@pytest.mark.pins_behaviour
def test_a_client_without_a_claim_where_hundreds_are_expected_reads_its_lower_tail():
    """Pins the lower-tail quantile residual for a zero count at a large negative binomial mean.

    At mean near 500 (size 50, offset 6), nothing lies below 0 so ``P(N >= 0) = 1`` and the
    residual (about -15) equals ``Phi^-1`` of the uniform draw inside ``P(N = 0)``. Mutation
    check: treating ``P(N > -1)`` as 0 clips the residual to +38.47 instead.
    """
    size = 50.0
    model, X, y = _book(
        NegativeBinomial(theta=size),
        lambda rng, mean: rng.negative_binomial(size, size / (size + mean)).astype(float),
    )
    offset = np.zeros(len(y))
    offset[0], y[0] = 6.0, 0.0
    metrics = model.metrics(X, y, offset=offset)
    r = np.random.default_rng(SEED).random(len(y))[0]
    want = special.ndtri_exp(np.log(r) - size * np.log1p(metrics._mu[0] / size))
    assert metrics.residuals("quantile", seed=SEED)[0] == pytest.approx(want, rel=1e-12)


def test_a_held_non_event_reads_its_stored_log_tail():
    """A binomial row 740 logits up (an offset) with response 0: its draw lies on
    ``[0, 1 - p]``, so its log lower tail is ``log(1 - p) + log r``, with ``log(1 - p)``
    SciPy's ``log_expit(-eta)`` at the row's unclipped predictor, about -740, where ``1 - p``
    is a subnormal float64 keeps three digits of. The residual is ``ndtri_exp`` of it.

    Demonstration: at 3205a31ff the row read ``log(exp(log(1 - p)))``, the subnormal's log, and
    its residual moved in the fifth digit. Mutation check: patching the non-event chance in as
    ``exp`` of the stored log tail again does the same.
    """
    from superglm.distributions import Binomial

    X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 20)})
    model = SuperGLM(family=Binomial(), features={"x": Numeric()})
    model.fit(X, np.tile([0.0, 1.0], 10))
    offset = np.zeros(20)
    offset[0] = 740.0
    y = np.tile([0.0, 1.0], 10)
    metrics = model.metrics(X, y, offset=offset)
    eta = float(special.logit(model.predict(X.iloc[:1])[0])) + 740.0
    log_non_event = special.log_expit(-eta)
    r = np.random.default_rng(SEED).random()
    assert -744.0 < log_non_event + np.log(r) < -738.0
    expected = special.ndtri_exp(log_non_event + np.log(r))
    assert metrics.residuals("quantile", seed=SEED)[0] == pytest.approx(expected, rel=1e-12)


def test_the_tweedie_survival_reads_its_terms_about_the_poisson_mode(monkeypatch):
    """One row at a claim rate of 100,000 (jump shape 1, scale 1) and response 100,200, near its
    median: its survival ``sum P(N = k) Q(k, y)`` is summed from the Poisson mode outward, each
    direction stopping once the terms left are below ``u`` of the sum, as Dunn and Smyth (2005)
    sum the density. The incomplete gamma functions it evaluates are counted, and are far fewer
    than the rate; the sum matches SciPy's terms summed over 8,000 orders about the mode
    (``k`` from 96,000), outside which the Poisson mass is below ``1e-30``, to ``1e-9``: SciPy's
    Poisson mass at this rate is a difference of logs near ``1e6``, good to about ``1e-10``.

    Demonstration: at 3205a31ff the series ran from order 1 and evaluated about 102,650 of them.
    Mutation check: starting the sum at order 1 does the same.
    """
    from scipy.special import gammaincc

    from superglm.inference.metrics import _compound_survival

    rate, y = 100_000.0, 100_200.0
    counted = 0
    real = special.gammaincc

    def counting(a, x):
        nonlocal counted
        counted += np.size(a)
        return real(a, x)

    k = np.arange(96_000, 104_000)
    expected = np.sum(stats.poisson.pmf(k, rate) * gammaincc(k, y))
    monkeypatch.setattr(special, "gammaincc", counting)
    found = _compound_survival(np.array([y]), np.array([rate]), 1.0, np.ones(1))[0]
    assert found == pytest.approx(expected, rel=1e-9)
    assert counted < 20.0 * np.sqrt(rate)
