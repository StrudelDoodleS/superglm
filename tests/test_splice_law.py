"""A fitted splice read as one family over stacked parameters (``splice_law``), for the checks.

Each quantity is checked against the splice's own public answers, which the reading must give
bit for bit since it runs the same functions, and against an independent rebuild of each row's
law with SciPy: the gamma body (shape ``1 / s^2``, scale ``mu s^2``) truncated at the threshold
in the split method and whole in the layer method, the generalized Pareto excess, and ``q`` from
the exceedance model through SciPy's inverse link, or ``1 - F_body(u)``. Held-out draws are
rebuilt piece by piece, each on its own stream of ``SeedSequence(seed).spawn(3)``.
"""

from __future__ import annotations

import dataclasses
import importlib
import sys
import threading
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import superglm as sg
from superglm import GammaLS, Splice, cat
from superglm.distributional.checks.calibration import calibration_payload
from superglm.distributional.checks.pit import pit_payload
from superglm.distributional.family import (
    AtomFamily,
    DefaultPredictionFamily,
    DistributionFunctionFamily,
    ResponseWindowFamily,
    VarianceFamily,
)
from superglm.distributional.posterior import (
    _frame_designs,
    posterior_draws,
    posterior_parameters,
)
from superglm.distributional.residuals import compute_residuals
from superglm.distributional.splice import _advance, _restore_splice, _revision
from superglm.distributional.splice_law import SplicedFit
from superglm.evaluation._law import row_law
from superglm.inference.checks import _coefficient_shifts

THRESHOLD = 8000.0
LEVELS = ["a", "b", "c"]
#: Each link's map from the chance to the linear predictor and back, and its complement, by SciPy.
LINKS = {
    "logit": (special.logit, special.expit, lambda eta: special.expit(-eta)),
    "probit": (special.ndtri, special.ndtr, lambda eta: special.ndtr(-eta)),
}


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _book(n=3000, seed=20261204):
    """A gamma body truncated at the threshold, a generalized Pareto excess above it (shape
    0.25), and a chance above, body mean and tail scale that move with one input of 3 levels;
    ``age`` moves nothing and is fitted as a slope."""
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 3, n)
    above = rng.uniform(size=n) < np.array([0.06, 0.10, 0.15])[g]
    scale = 2000.0 * np.array([1.0, 1.3, 1.7])[g]
    excess = scale * np.expm1(-0.25 * np.log(rng.uniform(size=n))) / 0.25
    mean = 1500.0 * np.array([1.0, 1.2, 1.4])[g]
    shape = 1.0 / 0.8**2
    law = stats.gamma(shape, scale=mean / shape)
    body = law.ppf(rng.uniform(size=n) * law.cdf(THRESHOLD))
    X = pd.DataFrame(
        {
            "g": pd.Categorical(np.asarray(LEVELS)[g], categories=LEVELS),
            "age": rng.uniform(18.0, 80.0, n),
        }
    )
    return X, np.where(above, THRESHOLD + excess, body)


def _splice(kind: str, X, y) -> Splice:
    """``kind`` is the method, or ``"probit"`` for the split method under a probit link."""
    if kind == "probit":
        body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
        model = Splice.from_models(
            body=sg.SuperLSS(body, body.mean(cat("g"), "age"), body.scale()),
            tail=sg.SuperLSS(tail, tail.scale(cat("g")), tail.shape()),
            exceedance=sg.SuperGLM(family="binomial", link="probit", terms=[cat("g"), "age"]),
            threshold=THRESHOLD,
        )
    else:
        model = Splice(GammaLS(), threshold=THRESHOLD, terms=[cat("g"), "age"], method=kind)
    return _quiet(model.fit, X, y)


@pytest.fixture(scope="module")
def book():
    return _book()


@pytest.fixture(scope="module")
def held():
    return _book(n=600, seed=99)


@pytest.fixture(scope="module", params=["split", "probit", "layer"])
def case(request, book):
    X, y = book
    return request.param, _splice(request.param, X, y)


def _link_name(kind: str) -> str:
    return "probit" if kind == "probit" else "logit"


def _scipy_rows(splice: Splice, X) -> dict[str, np.ndarray]:
    """Each row's pieces from the pieces' own predictions, and its law's parts by SciPy."""
    mean, cv = splice.body_.predict_parameters(X).to_numpy().T
    sigma, xi = splice.tail_.predict_parameters(X).to_numpy().T
    k = 1.0 / cv**2
    body = stats.gamma(k, scale=mean / k)
    u = THRESHOLD
    if splice.method == "layer":
        q = body.sf(u)
    else:
        q = splice.exceedance_.predict(X)
    return {"mean": mean, "k": k, "sigma": sigma, "xi": xi, "q": q, "body": body, "Gu": body.cdf(u)}


def _scipy_cdf(parts, y, layer: bool) -> np.ndarray:
    u, q, Gu = THRESHOLD, parts["q"], parts["Gu"]
    below = parts["body"].cdf(np.minimum(y, u)) * (1.0 if layer else (1.0 - q) / Gu)
    above = 1.0 - q * stats.genpareto.sf(y - u, parts["xi"], scale=parts["sigma"])
    return np.where(y <= u, below, above)


def _scipy_quantile(parts, p, layer: bool) -> np.ndarray:
    u, q, Gu = THRESHOLD, parts["q"], parts["Gu"]
    inner = p if layer else p * Gu / (1.0 - q)
    below = parts["body"].ppf(np.minimum(inner, Gu))
    above = u + stats.genpareto.ppf(1.0 - (1.0 - p) / q, parts["xi"], scale=parts["sigma"])
    return np.where(p <= 1.0 - q, below, above)


def _scipy_moments(parts, layer: bool) -> tuple[np.ndarray, np.ndarray]:
    """The mean and variance: the body's partial moments ``E[Y^j; Y <= u] = mu^j (k+1)...(k+j-1)
    / k^(j-1) P(k + j, u k / mu)`` and the tail's ``u + Z``, ``Z`` generalized Pareto."""
    u, q, k, mean = THRESHOLD, parts["q"], parts["k"], parts["mean"]
    x = u * k / mean
    first = mean * special.gammainc(k + 1.0, x)
    second = mean**2 * (k + 1.0) / k * special.gammainc(k + 2.0, x)
    weight = 1.0 if layer else (1.0 - q) / parts["Gu"]
    sigma, xi = parts["sigma"], parts["xi"]
    tail_first = u + sigma / (1.0 - xi)
    tail_second = (
        u**2 + 2.0 * u * sigma / (1.0 - xi) + 2.0 * sigma**2 / ((1.0 - xi) * (1.0 - 2.0 * xi))
    )
    expected = weight * first + q * tail_first
    return expected, weight * second + q * tail_second - expected**2


# --------------------------------------------------------------------------- #
# The law
# --------------------------------------------------------------------------- #


def test_the_law_answers_as_the_splice_does(case, held):
    """The same functions run on the same numbers, so every answer is the splice's, bit for bit."""
    _, splice = case
    X, y = held
    reading = SplicedFit.of(splice)
    family = reading.family
    theta = reading.predict_eta(X)
    np.testing.assert_array_equal(family.cdf(y, theta), splice.predict_cdf(X, y))
    for p in (1e-9, 0.3, 0.9, 0.999, 1.0 - 1e-9):
        np.testing.assert_array_equal(family.quantile(p, theta), splice.predict_quantile(X, p))
    np.testing.assert_array_equal(family.default_prediction(theta), splice.predict(X))
    table = splice.actual_expected(X, y, np.zeros(len(X)))
    total = np.sqrt(np.sum(family.variance(theta))) / np.sum(splice.predict(X))
    assert table.ratio_se[0] == pytest.approx(total, rel=1e-12, abs=0)
    for kind in (DistributionFunctionFamily, DefaultPredictionFamily, VarianceFamily):
        assert isinstance(family, kind)
    assert isinstance(family, ResponseWindowFamily)
    assert not isinstance(family, AtomFamily)


def test_a_quantile_asked_again_of_one_theta_reads_its_body_window_once(case, held, monkeypatch):
    """A redraw asks the quantile of one ``theta`` many times: the body's window from 0 to the
    threshold is read once for it, a ``theta`` changed in place is read again, and each answer is
    the splice's own quantile of that law, bit for bit."""
    from superglm.distributional.splice import _law_quantile

    _, splice = case
    X, _ = held
    law_of = SplicedFit.of(splice).family
    theta = SplicedFit.of(splice).predict_eta(X).copy()
    u = law_of.threshold
    reads = []
    window = GammaLS.log_window_probability

    def counted(self, a, b, *args, **kwargs):
        if np.all(np.asarray(a) == 0.0) and np.all(np.asarray(b) == u):
            reads.append(1)
        return window(self, a, b, *args, **kwargs)

    monkeypatch.setattr(GammaLS, "log_window_probability", counted)
    original = theta.copy()
    levels = (0.1, 0.5, 0.9, 0.99)
    answers = [law_of.quantile(p, theta) for p in levels]
    assert len(reads) == 1
    theta[:, 0] += 0.01
    moved = law_of.quantile(0.5, theta)
    assert len(reads) == 2
    monkeypatch.setattr(GammaLS, "log_window_probability", window)
    n = len(theta)
    for p, answer in zip(levels, answers, strict=True):
        expected = _law_quantile(u, np.full(n, p), law_of.law(original))
        np.testing.assert_array_equal(answer, expected)
    np.testing.assert_array_equal(moved, _law_quantile(u, np.full(n, 0.5), law_of.law(theta)))


def test_the_law_against_scipy(case, held):
    """Distribution function, quantile, mean, variance and windows against SciPy's laws: in the
    layer method the body below the threshold is the whole body's, never rescaled."""
    _, splice = case
    X, _ = held
    layer = splice.method == "layer"
    reading = SplicedFit.of(splice)
    family, theta = reading.family, reading.predict_eta(X)
    parts = _scipy_rows(splice, X)
    u = THRESHOLD
    for amount in (0.05 * u, 0.6 * u, u, 1.3 * u, 6.0 * u):
        y = np.full(len(X), amount)
        expected = _scipy_cdf(parts, y, layer)
        assert family.cdf(y, theta) == pytest.approx(expected, rel=1e-10, abs=0)
        survival = np.exp(family.log_window_probability(y, np.full(len(X), np.inf), theta))
        assert survival == pytest.approx(1.0 - expected, rel=1e-10, abs=0)
    window = family.log_window_probability(
        np.full(len(X), 0.2 * u), np.full(len(X), 2.0 * u), theta
    )
    between = _scipy_cdf(parts, np.full(len(X), 2.0 * u), layer) - _scipy_cdf(
        parts, np.full(len(X), 0.2 * u), layer
    )
    assert np.exp(window) == pytest.approx(between, rel=1e-10, abs=0)
    assert np.all(family.log_window_probability(-np.inf, np.inf, theta) == 0.0)
    with pytest.raises(ValueError, match="counts or case weights, not prior weights"):
        family.log_window_probability(0.0, np.inf, theta, np.ones(len(X)))
    for p in (0.01, 0.5, 0.9, 0.99, 0.9999):
        level = np.full(len(X), p)
        assert family.quantile(level, theta) == pytest.approx(
            _scipy_quantile(parts, level, layer), rel=1e-10, abs=0
        )
    mean, variance = _scipy_moments(parts, layer)
    assert family.default_prediction(theta) == pytest.approx(mean, rel=1e-10, abs=0)
    assert family.variance(theta) == pytest.approx(variance, rel=1e-9, abs=0)
    assert theta[:, 4] == pytest.approx(parts["q"], rel=1e-10, abs=0)


def _mp_log_window(row, a: float, b: float, layer: bool) -> float:
    """``log P(a < Y <= b)`` of one row's stacked law, by mpmath at 60 digits: the gamma body's
    regularized incomplete gamma window, scaled by ``mass`` over its window from 0 to ``u`` in
    the split method and whole in the layer method, plus ``q`` times the generalized Pareto
    excess's window. The layer method's ``q`` is the body's own survival at ``u``."""
    mp = pytest.importorskip("mpmath")
    with mp.workdps(60):
        mean, cv, sigma, xi, q, mass = (mp.mpf(float(value)) for value in row)
        k, u, lo, hi = 1 / cv**2, mp.mpf(THRESHOLD), mp.mpf(a), mp.mpf(b)

        def body(left, right):
            return mp.gammainc(k, left * k / mean, right * k / mean, regularized=True)

        def excess(x):
            return (1 + xi * x / sigma) ** (-1 / xi)

        below = body(max(lo, 0), min(hi, u)) if max(lo, 0) < min(hi, u) else mp.mpf(0)
        if layer:
            q = body(u, mp.inf)
        else:
            below = mass * below / body(0, u)
        above = q * (excess(max(lo, u) - u) - excess(hi - u)) if hi > u else mp.mpf(0)
        return float(mp.log(below + above))


def _log_close(actual, expected) -> None:
    """A log probability's error is its probability's relative error plus the log's own
    rounding, ``u |log P|``; a few tens of ``u`` cover each piece's window kernel and their
    sum."""
    tolerance = 2.0**6 * 2.0**-53 * (1.0 + np.abs(expected))
    np.testing.assert_array_less(np.abs(np.asarray(actual) - expected), tolerance)


def test_windows_at_the_join_and_near_zero_keep_their_mass(case, held):
    """A window narrower than its ends' survivals can tell apart: one float either side of the
    threshold, 2e-6 to one side, and (0, 1e-6] at the body's lower end. Each piece's own window
    added in log space keeps its mass, against mpmath; a difference of survivals loses it."""
    _, splice = case
    X, _ = held
    reading = SplicedFit.of(splice)
    theta = reading.predict_eta(X.iloc[:12])
    u = THRESHOLD
    windows = [
        (u - 0.1, u + 0.1),
        (u - 2e-6, u),
        (u, u + 2e-6),
        (np.nextafter(u, -np.inf), np.nextafter(u, np.inf)),
        (0.0, 1e-6),
    ]
    for a, b in windows:
        actual = reading.family.log_window_probability(a, b, theta)
        layer = splice.method == "layer"
        _log_close(actual, np.array([_mp_log_window(row, a, b, layer) for row in theta]))


@pytest.mark.parametrize("case", ["layer"], indirect=True)
def test_layer_survival_keeps_its_log_below_float64(case, held):
    """The body's mean 8 lower on the link scale puts the layer method's chance above the
    threshold near ``exp(-9779)``, which rounds to zero in the stacked ``q``. The log survival
    below, at and above the threshold is the body's own, from its parameters, against mpmath."""
    _, splice = case
    X = held[0].iloc[:1]
    reading = SplicedFit.of(splice)
    theta = reading.predict_eta(X, offsets={"body.mean": np.array([-8.0])})
    assert theta[0, 4] == 0.0
    for v in (0.5 * THRESHOLD, THRESHOLD, 1.5 * THRESHOLD):
        actual = reading.family.log_window_probability(v, np.inf, theta)
        expected = _mp_log_window(theta[0], v, np.inf, layer=True)
        assert expected < -1000.0
        _log_close(actual, np.array([expected]))


def _mp_log_tail_window(row, u: float, a: float, b: float) -> float:
    """``log(q (S(a - u) - S(b - u)))`` of one row's stacked law, a window above ``u``, by
    mpmath at 80 digits on the exact float ends: ``S(z) = exp(-log1p(xi z / sigma) / xi)``,
    the generalized Pareto excess survival, read through ``log1p`` so a shape far below the
    working precision keeps its exponential limit."""
    mp = pytest.importorskip("mpmath")
    with mp.workdps(80):
        sigma, xi, q = (mp.mpf(float(value)) for value in row[2:5])

        def survival(x):
            if x == mp.inf:
                return mp.mpf(0)
            return mp.exp(-mp.log1p(xi * x / sigma) / xi)

        lo, hi = mp.mpf(a) - mp.mpf(u), mp.mpf(b) - mp.mpf(u)
        return float(mp.log(q) + mp.log(survival(lo) - survival(hi)))


def test_a_tail_window_keeps_its_width_off_the_thresholds_grid(book):
    """A threshold two floats above 8000 sits off the grid of amounts near 28000, so the two
    ends of a window one float wide there each round on their way to the excess: they meet, or
    lie two floats apart. Read from its start and its width in the original amounts, the window
    keeps its mass, against mpmath at 80 digits, at the fitted shape, next to the lower wall at
    zero (the exponential limit: the least positive float, whose product with a narrow width
    underflows to zero, 1e-300, 1e-12 and 1e-9) and next to the upper wall at one."""
    X, y = book
    u = THRESHOLD + 2.0 * np.spacing(THRESHOLD)
    splice = _quiet(Splice(GammaLS(), threshold=u, terms=[cat("g"), "age"]).fit, X, y)
    reading = SplicedFit.of(splice)
    fitted = reading.predict_eta(X.iloc[:3])
    shapes = (None, 5e-324, 1e-300, 1e-12, 1e-9, 1.0 - 1e-9)
    theta = np.vstack(
        [
            fitted if xi is None else np.c_[fitted[:, :3], np.full(3, xi), fitted[:, 4:]]
            for xi in shapes
        ]
    )
    a = np.nextafter(28000.0, np.inf)
    b = np.nextafter(a, np.inf)
    c = np.nextafter(b, np.inf)
    windows = [
        (a, b),
        (b, c),
        (u, np.nextafter(u, np.inf)),
        (u + 1.0, u + 1.0 + 1e-6),
        (28000.0, 1e7),
        (5e4, np.inf),
    ]
    for lower, upper in windows:
        actual = reading.family.log_window_probability(lower, upper, theta)
        expected = np.array([_mp_log_tail_window(row, u, lower, upper) for row in theta])
        _log_close(actual, expected)


def test_a_tail_window_wider_than_its_scale_can_hold_is_the_open_window(book):
    """A finite window whose width over the scale at its start overflows float64, here the tail
    scale 0.028 and an upper end of 1e308, holds the whole tail above its start: it reads as the
    open window and as mpmath at 80 digits. Demonstration: at 421daa55c the overflowed ratio
    gave ``inf / inf`` and the window read NaN."""
    X, y = book
    splice = _quiet(Splice(GammaLS(), threshold=THRESHOLD, terms=[cat("g"), "age"]).fit, X, y)
    reading = SplicedFit.of(splice)
    theta = reading.predict_eta(X.iloc[:3]).copy()
    theta[:, 2], theta[:, 3] = 0.027984619134605156, 0.05417990163839148
    finite = reading.family.log_window_probability(THRESHOLD, 1e308, theta)
    open_ = reading.family.log_window_probability(THRESHOLD, np.inf, theta)
    assert np.all(np.isfinite(finite))
    np.testing.assert_array_equal(finite, open_)
    expected = np.array([_mp_log_tail_window(row, THRESHOLD, THRESHOLD, 1e308) for row in theta])
    _log_close(finite, expected)


def test_residuals_of_the_reading_are_the_splices(case, book):
    """The library's residuals read through the reading give the splice's own PIT, clipped as
    both clip it, on the rows of positive count."""
    _, splice = case
    X, y = book
    counts = np.random.default_rng(5).integers(0, 3, len(X)).astype(float)
    reading = SplicedFit.of(splice)
    residuals = compute_residuals(reading, X, y, sample_weight=counts)
    pit = splice.residuals(X, y, kind="pit", sample_weight=counts)
    np.testing.assert_array_equal(residuals.pit, np.clip(pit, 1e-12, 1.0 - 1e-12))
    np.testing.assert_array_equal(residuals.weights, counts[counts > 0])
    assert residuals.randomised_rows == 0


def test_calibration_and_pit_payloads_read_the_splice(case, held):
    """The calibration tables of the reading count what the splice's quantiles and survival say."""
    _, splice = case
    X, y = held
    reading = SplicedFit.of(splice)
    payload = calibration_payload(reading, X, y, thresholds=(THRESHOLD,), quantile_grid=(0.5, 0.9))
    assert payload.calibration_law == "response"
    quantiles = payload.quantiles
    assert quantiles["p"].tolist() == [0.5, 0.9]
    for p, realised in zip(quantiles["p"], quantiles["realised_exceedance"], strict=True):
        assert realised == pytest.approx(np.mean(y > splice.predict_quantile(X, p)), abs=1e-15)
    tail = payload.tails[payload.tails["group"] == "all"].iloc[0]
    assert tail["expected"] == pytest.approx(
        splice.predict_survival(X, THRESHOLD).sum(), rel=1e-12, abs=0
    )
    histogram = pit_payload(compute_residuals(reading, X, y))
    pit = splice.residuals(X, y, kind="pit")
    counted = np.histogram(np.clip(pit, 1e-12, 1.0 - 1e-12), bins=20, range=(0.0, 1.0))[0]
    np.testing.assert_array_equal(histogram.counts, counted)


@pytest.mark.parametrize("case", ["split"], indirect=True)
def test_calibration_tails_keep_a_chance_below_rounding(case, held):
    """The exceedance model's predictor 40 lower puts each row's chance above the threshold near
    ``e^-42``, below float64's spacing at one. The tail table's expected count, its standard
    error and the reliability curve read it from the law's upper window, as SciPy's inverse
    logit gives it; one minus the distribution function rounds every chance to zero."""
    _, splice = case
    X, y = held
    shift = np.full(len(X), -40.0)
    payload = calibration_payload(
        SplicedFit.of(splice), X, y, offsets={"exceedance": shift}, thresholds=(THRESHOLD,)
    )
    q = special.expit(special.logit(splice.exceedance_.predict(X)) + shift)
    tail = payload.tails[payload.tails["group"] == "all"].iloc[0]
    assert tail["expected"] == pytest.approx(q.sum(), rel=1e-12, abs=0)
    assert tail["se"] == pytest.approx(np.sqrt(np.sum(q * (1.0 - q))), rel=1e-12, abs=0)
    assert tail["realised"] == np.sum(y > THRESHOLD)
    curve = payload.reliability[THRESHOLD]
    assert curve.x.min() == pytest.approx(q.min(), rel=1e-12, abs=0)
    assert curve.x.max() == pytest.approx(q.max(), rel=1e-12, abs=0)


@pytest.mark.parametrize("case", ["split"], indirect=True)
def test_a_near_certain_chance_stays_at_most_one(case, held):
    """The exceedance predictor shifted from 0 to 40 over 2,000 rows rounds the chance above the
    threshold to exactly one on the rows past 36.7, while the body keeps a positive mass, so the
    two pieces add to more than one. Above a cutoff of 0.001 the law's log chance is still at
    most zero, and the tail table counts each row's chance, ``1 - mass F(t) / F(u)`` by SciPy,
    at most one."""
    _, splice = case
    X, y = held
    rows = np.arange(2000) % len(X)
    Xn, yn = X.iloc[rows].reset_index(drop=True), y[rows]
    shift = np.linspace(0.0, 40.0, len(rows))
    reading = SplicedFit.of(splice)
    theta = reading.predict_eta(Xn, offsets={"exceedance": shift})
    assert np.any((theta[:, 4] == 1.0) & (theta[:, 5] > 0.0))
    cutoff = 1e-3
    assert np.all(reading.family.log_window_probability(cutoff, np.inf, theta) <= 0.0)
    payload = calibration_payload(
        reading, Xn, yn, offsets={"exceedance": shift}, thresholds=(cutoff,)
    )
    mean, cv = theta[:, 0], theta[:, 1]
    body = stats.gamma(cv**-2, scale=mean * cv**2)
    chance = np.minimum(1.0 - theta[:, 5] * body.cdf(cutoff) / body.cdf(THRESHOLD), 1.0)
    tail = payload.tails[payload.tails["group"] == "all"].iloc[0]
    assert tail["expected"] == pytest.approx(chance.sum(), rel=1e-12, abs=0)
    assert payload.reliability[cutoff].x.max() <= 1.0


def test_calibration_refuses_a_nan_threshold(case, held):
    """No row lies above NaN or below it, so a NaN threshold is refused before anything is
    counted, as every law's table refused it before."""
    _, splice = case
    X, y = held
    with pytest.raises(ValueError, match="thresholds must not be NaN"):
        calibration_payload(SplicedFit.of(splice), X.iloc[:20], y[:20], thresholds=(np.nan,))


def test_row_law_of_the_reading_is_the_splices(case, held):
    """Proper scores read the reading as its splice."""
    _, splice = case
    X, y = held
    counts = np.random.default_rng(2).integers(0, 3, len(X)).astype(float)
    a = row_law(SplicedFit.of(splice), X, y, sample_weight=counts)
    b = row_law(splice, X, y, sample_weight=counts)
    np.testing.assert_array_equal(a.positions, b.positions)
    np.testing.assert_array_equal(a.log_score(), b.log_score())
    np.testing.assert_array_equal(a.crps(), b.crps())
    rows = np.arange(len(a.positions))
    for z in (500.0, THRESHOLD, 3.0 * THRESHOLD):
        np.testing.assert_array_equal(a.cdf(z, rows), b.cdf(z, rows))


def test_a_generalized_gamma_body_without_a_mean_has_no_law(book, held):
    """A mean-form generalized gamma's mean is finite only for ``Q > 0`` or ``sigma |Q| < 1``,
    so a row past that has no law, as the splice reads it; the other rows are the splice's."""
    X, y = book
    model = Splice(sg.GeneralizedGammaLSS(), threshold=THRESHOLD, terms=[cat("g")])
    splice = _quiet(model.fit, X, y)
    Xh, yh = held[0].iloc[:30].reset_index(drop=True), held[1][:30]
    reading = SplicedFit.of(splice)
    theta = reading.predict_eta(Xh)
    family = reading.family
    np.testing.assert_array_equal(family.cdf(yh, theta), splice.predict_cdf(Xh, yh))
    np.testing.assert_array_equal(family.default_prediction(theta), splice.predict(Xh))
    forged = theta.copy()
    forged[0, 2] = -2.0 / forged[0, 1]
    assert not family.law(forged)[-1][0] and family.law(forged)[-1][1:].all()
    assert np.isnan(family.cdf(yh, forged)[0]) and np.isnan(family.default_prediction(forged)[0])
    np.testing.assert_array_equal(family.cdf(yh, forged)[1:], splice.predict_cdf(Xh, yh)[1:])


# --------------------------------------------------------------------------- #
# Offsets
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module", params=["split", "layer"])
def offset_case(request, book):
    """An array offset on the body's mean, a column offset on the tail's scale."""
    X, y = book
    X = X.assign(log_index=np.linspace(-0.2, 0.3, len(X)))
    body, tail = GammaLS(), sg.GeneralizedParetoLSS()
    shift = np.linspace(-0.3, 0.3, len(X))
    model = Splice(
        body,
        body.mean(cat("g"), offset=shift),
        tail.scale(cat("g"), offset="log_index"),
        tail=tail,
        threshold=THRESHOLD,
        method=request.param,
        **({"exceedance_terms": [cat("g")]} if request.param == "split" else {}),
    )
    return _quiet(model.fit, X, y), X, y


def test_offsets_reach_each_piece_as_the_splice_reads_them(offset_case):
    splice, X, y = offset_case
    rows = np.arange(0, len(X), 7)
    Xh, yh = X.iloc[rows].reset_index(drop=True), y[rows]
    new = {"body.mean": np.full(len(rows), 0.25)}
    reading = SplicedFit.of(splice)
    theta = reading.predict_eta(Xh, offsets=new)
    np.testing.assert_array_equal(
        reading.family.cdf(yh, theta), splice.predict_cdf(Xh, yh, offsets=new)
    )
    residuals = compute_residuals(reading, Xh, yh, offsets=new)
    pit = splice.residuals(Xh, yh, kind="pit", offsets=new)
    np.testing.assert_array_equal(residuals.pit, np.clip(pit, 1e-12, 1.0 - 1e-12))
    draws = posterior_draws(reading, 5, seed=3)
    drawn = np.concatenate(
        [block for _, block in posterior_parameters(reading, Xh, draws, offsets=new)], axis=1
    )
    body = splice.body_._require_fitted()
    own = dataclasses.replace(
        draws,
        coefficients=draws.coefficients[:, : len(body.layout.coefficient_names)],
        coefficient_names=tuple(body.layout.coefficient_names),
        provenance=None,
    )
    expected = np.concatenate(
        [b for _, b in posterior_parameters(body, Xh, own, offsets={"mean": new["body.mean"]})],
        axis=1,
    )
    np.testing.assert_array_equal(drawn[..., :2], expected)


def test_offsets_the_splice_refuses_are_refused(offset_case):
    """New rows need the array offset; a column offset takes no replacement."""
    splice, X, y = offset_case
    Xh, yh = X.iloc[:40].reset_index(drop=True), y[:40]
    reading = SplicedFit.of(splice)
    with pytest.raises(ValueError, match="body.mean"):
        compute_residuals(reading, Xh, yh)
    given = {"body.mean": np.zeros(40), "tail.scale": np.ones(40)}
    with pytest.raises(ValueError, match="duplicates its declared column sources"):
        compute_residuals(reading, Xh, yh, offsets=given)
    with pytest.raises(ValueError, match="unknown offset predictor name"):
        compute_residuals(reading, Xh, yh, offsets={"body.mean": np.zeros(40), "body.cv": 0})
    draws = posterior_draws(reading, 3, seed=1)
    with pytest.raises(ValueError, match="body.mean"):
        next(posterior_parameters(reading, Xh, draws))


# --------------------------------------------------------------------------- #
# Held-out draws
# --------------------------------------------------------------------------- #


def _seeds(seed: int) -> list[int]:
    return [int(child.generate_state(1)[0]) for child in np.random.SeedSequence(seed).spawn(3)]


def _drawn(reading, X, draws, **kwargs) -> np.ndarray:
    blocks = posterior_parameters(reading, X, draws, name_levels=False, **kwargs)
    return np.concatenate([block for _, block in blocks], axis=1)


def _piece_draws(model, X, count: int, seed: int) -> np.ndarray:
    fitted = model._require_fitted()
    draws = posterior_draws(fitted, count, seed=seed)
    blocks = posterior_parameters(fitted, X, draws, name_levels=False)
    return np.concatenate([block for _, block in blocks], axis=1)


def test_held_out_draws_are_each_pieces_own(case, held):
    """Each piece's draws on its own stream, the exceedance model's linear predictor shifted and
    read back by SciPy's inverse link of its own kind; in the layer method ``q`` and the body's
    mass are the body draw's own, by SciPy's gamma."""
    kind, splice = case
    X, _ = held
    count = 11
    reading = SplicedFit.of(splice)
    theta = _drawn(reading, X, posterior_draws(reading, count, seed=17))
    body_seed, tail_seed, exceedance_seed = _seeds(17)
    body = _piece_draws(splice.body_, X, count, body_seed)
    np.testing.assert_array_equal(theta[..., :2], body)
    np.testing.assert_array_equal(theta[..., 2:4], _piece_draws(splice.tail_, X, count, tail_seed))
    if splice.method == "layer":
        k = 1.0 / body[..., 1] ** 2
        law = stats.gamma(k, scale=body[..., 0] / k)
        q, mass = law.sf(THRESHOLD), law.cdf(THRESHOLD)
    else:
        predictor, inverse, complement = LINKS[_link_name(kind)]
        rng = np.random.default_rng(exceedance_seed)
        shifts = _coefficient_shifts(splice.exceedance_, X, count, rng)
        eta = predictor(splice.exceedance_.predict(X)) + shifts
        q, mass = inverse(eta), complement(eta)
    assert theta[..., 4] == pytest.approx(q, rel=1e-12, abs=0)
    assert theta[..., 5] == pytest.approx(mass, rel=1e-12, abs=0)
    # The draws move the chance: a band from them is wider than the fitted chance's.
    assert np.ptp(theta[..., 4], axis=0).min() > 0.0


def test_a_level_never_seen_is_drawn_apart_in_each_piece(held):
    """An unseen random-effect level shared by body and tail in a ``Splice`` must receive independent between-level draws in each piece."""
    X, y = held
    X = X.assign(broker=np.arange(len(X)) % 8)
    body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
    broker = sg.re("broker", lambda_policy=sg.LambdaPolicy.fixed(4.0))
    splice = Splice.from_models(
        body=sg.SuperLSS(body, body.mean(), body.scale(broker)),
        tail=sg.SuperLSS(tail, tail.scale(broker), tail.shape()),
        threshold=THRESHOLD,
        method="layer",
    )
    _quiet(splice.fit, X, y)
    reading, quotes, count = SplicedFit.of(splice), X.head(3).assign(broker=99), 400
    theta = _drawn(reading, quotes, posterior_draws(reading, count, seed=17))
    for piece, own, seed in zip((splice.body_, splice.tail_), (0, 2), _seeds(17), strict=False):
        its = _piece_draws(piece, quotes, count, seed)
        np.testing.assert_array_equal(theta[..., own : own + 2], its)
    cv, sigma = np.log(theta[:, 0, 1]), np.log(theta[:, 0, 2])
    assert min(cv.std(), sigma.std()) > 0.4  # Expected between-level SD is 1 / sqrt(4) = 0.5.
    assert abs(np.corrcoef(cv, sigma)[0, 1]) < 4.5 / np.sqrt(count)


def test_draws_do_not_depend_on_chunks_or_held_designs(case, held):
    _, splice = case
    X, _ = held
    reading = SplicedFit.of(splice)
    draws = posterior_draws(reading, 6, seed=4)
    whole = _drawn(reading, X, draws)
    assert _drawn(reading, X, draws, chunk_rows=7) == pytest.approx(whole, rel=1e-12, abs=0)
    designs = _frame_designs(reading, X)
    assert _drawn(reading, X, draws, designs=designs) == pytest.approx(whole, rel=1e-12, abs=0)
    subset = dataclasses.replace(draws, coefficients=draws.coefficients[2:5])
    assert _drawn(reading, X, subset, designs=designs) == pytest.approx(
        whole[2:5], rel=1e-12, abs=0
    )


def _with_body(splice: Splice, body) -> Splice:
    """``splice`` with its body replaced, restored as an unpickled splice is."""
    config = splice._config
    settings = (
        config.method,
        config.threshold,
        config.body,
        config.tail,
        config.exceedance,
        config.exceedance_offset.offset,
    )
    edited = _restore_splice(1, settings, None)
    state = splice._state
    revisions = (_revision(body), *state.revisions[1:])
    _advance(edited, "restore", dataclasses.replace(state, body=body, revisions=revisions))
    return edited


def _edited_body(splice: Splice):
    body = splice.body_
    coefficients = np.fromiter(body.coef_.values(), dtype=np.float64)
    coefficients[body._model.layout.term_slices["mean:g"]] += 0.2
    return body._with_revised_coefficients(
        coefficients, edited_terms=["mean:g"], refresh_training_rows=False
    )


def test_an_edited_splice_draws_around_its_edit(case, held):
    """The same streams, moved by exactly the edit; the other pieces' draws are unchanged, and
    draws of the fit are refused by the edit."""
    _, splice = case
    X, _ = held
    edited = _with_body(splice, _edited_body(splice))
    opened_reading, edited_reading = SplicedFit.of(splice), SplicedFit.of(edited)
    opened = posterior_draws(opened_reading, 8, seed=9)
    moved = posterior_draws(edited_reading, 8, seed=9)
    width = len(splice.body_._require_fitted().layout.coefficient_names)
    edit = (
        edited.body_._require_fitted().prediction_coefficients
        - splice.body_._require_fitted().prediction_coefficients
    )
    assert np.count_nonzero(edit) > 0
    gap = moved.coefficients[:, :width] - opened.coefficients[:, :width]
    scale = np.abs(opened.coefficients[:, :width]).max()
    np.testing.assert_allclose(gap, np.broadcast_to(edit, gap.shape), rtol=0, atol=8e-16 * scale)
    np.testing.assert_array_equal(moved.coefficients[:, width:], opened.coefficients[:, width:])
    assert opened_reading.signature() != edited_reading.signature()
    with pytest.raises(ValueError, match="different fit or revision"):
        next(posterior_parameters(edited_reading, X, opened))
    # The edited body's draws are its own posterior's, centred on the edit.
    theta = _drawn(edited_reading, X, moved)
    body_seed = _seeds(9)[0]
    np.testing.assert_array_equal(theta[..., :2], _piece_draws(edited.body_, X, 8, body_seed))


def test_draws_refuse_what_they_cannot_carry(case, held):
    _, splice = case
    X, _ = held
    reading = SplicedFit.of(splice)
    with pytest.raises(ValueError, match="covariance='fixed'"):
        posterior_draws(reading, 4, covariance="corrected")
    draws = posterior_draws(reading, 4, seed=1)
    with pytest.raises(ValueError, match="take no shift"):
        next(posterior_parameters(reading, X, draws, shift=np.zeros((len(X), 6))))
    renamed = dataclasses.replace(draws, coefficient_names=("x",) * draws.coefficients.shape[1])
    with pytest.raises(ValueError, match="names do not match"):
        next(posterior_parameters(reading, X, renamed))


# --------------------------------------------------------------------------- #
# One reading per published fit
# --------------------------------------------------------------------------- #


def test_one_reading_per_fit_and_none_across_a_refit(book):
    X, y = book
    splice = _splice("split", X, y)
    reading = SplicedFit.of(splice)
    assert SplicedFit.of(splice) is reading
    assert reading.signature() == SplicedFit.of(splice).signature()
    _quiet(splice.fit, X, y)
    with pytest.raises(ValueError, match="refitted after this reading"):
        reading.predict_eta(X)
    with pytest.raises(ValueError, match="refitted after this reading"):
        row_law(reading, X, y)
    again = SplicedFit.of(splice)
    assert again is not reading
    np.testing.assert_array_equal(again.predict_eta(X)[:, 4], splice.predict_survival(X, THRESHOLD))
    # A piece refitted outside the splice: the library's own sentence, for the reading too.
    body = splice.body_
    _quiet(body.fit, X, np.minimum(y, THRESHOLD))
    with pytest.raises(ValueError, match="body was refitted outside the splice"):
        SplicedFit.of(splice)
    with pytest.raises(ValueError, match="body was refitted outside the splice"):
        again.predict_eta(X)
    with pytest.raises(TypeError, match="reads a fitted Splice"):
        SplicedFit.of(body)


def test_a_reading_refuses_once_a_piece_is_refitted_outside(book, held):
    """The exceedance model refitted in place, outside the splice, keeps the splice's published
    fit but changes the piece under it. The splice refuses, and so does every answer of a
    reading taken before, so draws from the old fit are never pushed through the new model."""
    X, y = book
    splice = _splice("split", X, y)
    Xh = held[0].iloc[:10]
    reading = SplicedFit.of(splice)
    draws = posterior_draws(reading, 4, seed=2)
    _drawn(reading, Xh, draws)
    _quiet(splice.exceedance_.fit, X, (X["age"].to_numpy() > 50.0).astype(float))
    sentence = "exceedance was refitted outside the splice"
    with pytest.raises(ValueError, match=sentence):
        splice.predict_survival(Xh, THRESHOLD)
    with pytest.raises(ValueError, match=sentence):
        next(posterior_parameters(reading, Xh, draws))
    with pytest.raises(ValueError, match=sentence):
        posterior_draws(reading, 4, seed=2)
    with pytest.raises(ValueError, match=sentence):
        _frame_designs(reading, Xh)
    with pytest.raises(ValueError, match=sentence):
        reading.signature()
    with pytest.raises(ValueError, match=sentence):
        SplicedFit.of(splice)


@pytest.mark.parametrize(("kind", "piece"), [("split", "exceedance"), ("layer", "body")])
def test_a_suspended_stream_refuses_its_next_block_once_a_piece_is_refitted(
    book, held, kind, piece
):
    """A posterior stream that yielded its first block, then waited while a piece was refitted
    outside the splice, refuses its next block rather than push the old draws through the new
    piece."""
    X, y = book
    splice = _splice(kind, X, y)
    reading = SplicedFit.of(splice)
    draws = posterior_draws(reading, 4, seed=2)
    stream = posterior_parameters(reading, held[0].iloc[:10], draws, chunk_rows=2)
    assert next(stream)[0] == slice(0, 2)
    if piece == "exceedance":
        _quiet(splice.exceedance_.fit, X, (X["age"].to_numpy() > 50.0).astype(float))
    else:
        _quiet(splice.body_.fit, X, y)
    with pytest.raises(ValueError, match=f"{piece} was refitted outside the splice"):
        next(stream)


def test_a_stream_ends_as_usual_when_a_piece_is_refitted_after_its_last_block(book, held):
    """A stream whose last block is given out, then resumed after a piece was refitted outside
    the splice, ends as usual: it reads no piece again. Demonstration: at 421daa55c the check
    ran before learning the stream was done and raised the refit sentence."""
    X, y = book
    splice = _splice("split", X, y)
    reading = SplicedFit.of(splice)
    draws = posterior_draws(reading, 4, seed=2)
    stream = posterior_parameters(reading, held[0].iloc[:2], draws, chunk_rows=2)
    assert next(stream)[0] == slice(0, 2)
    _quiet(splice.exceedance_.fit, X, (X["age"].to_numpy() > 50.0).astype(float))
    with pytest.raises(StopIteration):
        next(stream)


# --------------------------------------------------------------------------- #
# Dispatch while the module loads
# --------------------------------------------------------------------------- #


def test_a_posterior_call_during_the_first_import_of_the_splice_law(held):
    """Python lists a module in ``sys.modules`` before running its body. A thread is held at the
    start of ``splice_law``'s body, its first import, while a SuperLSS's posterior is drawn on
    another: the draw is the SuperLSS's own, as before and after the import."""
    name = "superglm.distributional.splice_law"
    X = held[0].iloc[:200]
    y = np.random.default_rng(92).gamma(2.0, 1000.0, len(X))
    family = GammaLS()
    fitted = _quiet(sg.SuperLSS(family, family.mean("age"), family.scale()).fit, X, y)
    core = fitted._require_fitted()
    expected = posterior_draws(core, 3, seed=4).coefficients
    loaded = sys.modules.pop(name)
    parent = sys.modules["superglm.distributional"]
    attribute = parent.__dict__.get("splice_law")
    entered, proceed = threading.Event(), threading.Event()

    def hold(frame, event, _arg):
        if event == "call" and frame.f_code.co_name == "<module>":
            if frame.f_code.co_filename == loaded.__file__:
                entered.set()
                proceed.wait(60)

    def load():
        sys.setprofile(hold)
        try:
            importlib.import_module(name)
        finally:
            sys.setprofile(None)

    worker = threading.Thread(target=load)
    try:
        worker.start()
        assert entered.wait(60)
        assert not hasattr(sys.modules[name], "SplicedFit")
        during = posterior_draws(core, 3, seed=4).coefficients
    finally:
        proceed.set()
        worker.join()
        sys.modules[name] = loaded
        if attribute is None:
            parent.__dict__.pop("splice_law", None)
        else:
            parent.splice_law = attribute
    np.testing.assert_array_equal(during, expected)


def test_a_chunk_of_rows_without_a_body_law_reads_nan():
    """Layer-splice posterior draws read NaN even when a missing row fills an entire chunk.

    With ``chunk_rows=1``, the overflowing ``body.scale`` row occupies a chunk on
    its own and must read NaN without failing. Mutation: the body family was asked
    to evaluate a zero-row law and refused the chunk.
    """
    X = pd.DataFrame({"x": np.arange(600.0)})
    y = np.random.default_rng(42).lognormal(size=600)
    offsets = {"body.scale": np.zeros(600)}
    reading = SplicedFit.of(
        Splice(sg.LogNormalLS(), threshold=2.0, method="layer", offsets=offsets).fit(X, y)
    )
    draws, lost = posterior_draws(reading, 12, seed=41), {"body.scale": np.array([0.0, 800.0])}
    blocks = posterior_parameters(reading, X[:2], draws, offsets=lost, chunk_rows=1)
    whole, gone = (theta for _, theta in blocks)
    assert np.isfinite(whole).all() and np.isnan(gone[..., 1]).all()
