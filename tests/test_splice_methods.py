"""Splice in both methods against hand fits, quadrature and pinned answers.

The book is simulated Burr XII claims with a covariate and policy limits on a fifth
of the rows. The references are the pieces fitted by hand and joined by the docs'
formulas, SciPy quadrature of the joined survival, and the answers ``SplitSplice``
gave before ``Splice`` replaced it (``tests/fixtures/split_splice_pins.json``).
"""

from __future__ import annotations

import copy
import inspect
import json
import pickle
import warnings
from pathlib import Path

import joblib
import mpmath
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

import superglm
from superglm import (
    FactorSmooth,
    GammaLS,
    GaussianLS,
    GeneralizedGammaLSS,
    GeneralizedParetoLSS,
    LogNormalLS,
    Numeric,
    OrderedCategorical,
    Polynomial,
    Splice,
    Spline,
    SuperGLM,
    SuperLSS,
    cat,
    interaction,
    re,
    s,
    term,
)
from superglm.distributional.splice import MOVES, _advance
from superglm.distributional.weights import LikelihoodWeightError
from superglm.features.grouping import collapse_levels
from superglm.model import fit_method
from tests._generalized_gamma_lss_oracles import mp_log_mean_loading, mp_size_biased_tails

pytestmark = pytest.mark.filterwarnings("ignore::superglm.ExperimentalWarning")

PINS = json.loads(
    (Path(__file__).parent / "fixtures" / "split_splice_pins.json").read_text(encoding="utf-8")
)
FREQUENCY = {"weight_semantics": "frequency"}
# Two REML searches from different starts, run to reml_tol=1e-8, stop near one
# optimum: their answers agree to about 1e-5 relative here, and holding the starts
# fixed instead moves them by far more than this.
RTOL_REML = 1e-4


def _book(n=3000, seed=20261201, low_limits=False):
    """Burr XII losses whose scale moves with ``x``; a fifth of the rows carry a limit."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    burr = (rng.uniform(size=n) ** (-1.0 / 1.3) - 1.0) ** 0.5
    loss = 1000.0 * np.exp(0.4 * x) * burr
    u = float(np.quantile(loss, 0.9))
    limits = np.array([0.5 * u, 3.0 * u]) if low_limits else np.array([3.0 * u])
    limit = np.where(rng.uniform(size=n) < 0.2, rng.choice(limits, n), np.inf)
    X = pd.DataFrame(
        {
            "x": x,
            "region": rng.choice(["a", "b", "c"], n),
            "power": rng.uniform(0.0, 1.0, n),
            "log_index": 0.1 * rng.standard_normal(n),
        }
    )
    return X, np.minimum(loss, limit), loss > limit, u


ROWS = pd.DataFrame(
    {"x": [0.05, 0.5, 0.95], "region": ["a", "b", "c"], "power": 0.5, "log_index": 0.0}
)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _hand_layer(X, y, censored, u, sample_weight=None, terms=("x",)):
    """The layer method by hand: the body on min(y, u), censored at u and at its limits."""
    large = (y > u) | (censored & (y >= u))
    bf, tf = LogNormalLS(), GeneralizedParetoLSS()
    body = SuperLSS(bf, bf.mean(*terms), bf.scale(), **FREQUENCY)
    tail = SuperLSS(tf, tf.scale(*terms), tf.shape(), **FREQUENCY)
    w = None if sample_weight is None else np.asarray(sample_weight)
    _quiet(body.fit, X, np.minimum(y, u), w, censored=large | censored)
    _quiet(
        tail.fit,
        X.loc[large],
        y[large] - u,
        None if w is None else w[large],
        censored=censored[large],
    )
    return body, tail


@pytest.fixture(scope="module")
def book():
    return _book()


@pytest.fixture(scope="module")
def layer(book):
    X, y, censored, u = book
    splice = Splice(LogNormalLS(), threshold=u, terms=["x"], method="layer")
    return _quiet(splice.fit, X, y, censored=censored)


@pytest.fixture(scope="module")
def split(book):
    X, y, censored, u = book
    return _quiet(Splice(LogNormalLS(), threshold=u, terms=["x"]).fit, X, y, censored=censored)


@pytest.fixture(scope="module")
def gg_layer(book):
    X, y, censored, u = book
    splice = Splice(GeneralizedGammaLSS(), threshold=u, terms=["x"], method="layer")
    return _quiet(splice.fit, X, y, censored=censored)


@pytest.fixture(scope="module")
def gg_split(book):
    X, y, censored, u = book
    splice = Splice(GeneralizedGammaLSS(), threshold=u, terms=["x"])
    return _quiet(splice.fit, X, y, censored=censored)


def _hand_survival(body, tail, u):
    q = 1.0 - body.predict_cdf(ROWS, u)

    def survival(t):
        if t <= u:
            return 1.0 - body.predict_cdf(ROWS, t)
        return q * (1.0 - tail.predict_cdf(ROWS, t - u))

    return q, survival


def _integral(survival, a, b, u):
    cuts = [a, *([u] if a < u < b else []), b]
    return np.array(
        [
            sum(
                integrate.quad(lambda t: survival(t)[i], lo, hi, epsabs=0, epsrel=1e-13, limit=200)[
                    0
                ]
                for lo, hi in zip(cuts, cuts[1:], strict=False)
            )
            for i in range(len(ROWS))
        ]
    )


# --------------------------------------------------------------------------- #
# Row 1 and 2: the layer method is two hand fits joined by the docs' formulas
# --------------------------------------------------------------------------- #


def test_layer_answers_are_the_hand_fits_joined_by_formula(book, layer):
    X, y, censored, u = book
    body, tail = _hand_layer(X, y, censored, u)
    q, survival = _hand_survival(body, tail, u)
    for t in (0.3 * u, u, 2.0 * u):
        expected_cdf = body.predict_cdf(ROWS, t) if t <= u else 1.0 - survival(t)
        np.testing.assert_allclose(layer.predict_cdf(ROWS, t), expected_cdf, rtol=1e-10)
        np.testing.assert_allclose(layer.predict_survival(ROWS, t), survival(t), rtol=1e-10)
        pdf = body.predict_pdf(ROWS, t) if t <= u else q * tail.predict_pdf(ROWS, t - u)
        np.testing.assert_allclose(layer.predict_pdf(ROWS, t), pdf, rtol=1e-10)
    for p in (0.2, 0.85, 0.95, 0.999):
        below = p <= 1.0 - q
        expected = np.where(
            below,
            body.predict_quantile(ROWS, np.where(below, p, 0.5)),
            u + tail.predict_quantile(ROWS, np.where(below, 0.5, 1.0 - (1.0 - p) / q)),
        )
        np.testing.assert_allclose(layer.predict_quantile(ROWS, p), expected, rtol=1e-10)
    tail_mean = tail.predict(ROWS)
    mean = _integral(survival, 0.0, u, u) + q * tail_mean
    np.testing.assert_allclose(layer.predict(ROWS), mean, rtol=1e-10)
    below = (_integral(survival, 0.5 * u, u, u) + q * tail_mean) / survival(0.5 * u)
    np.testing.assert_allclose(layer.predict_mean_excess(ROWS, 0.5 * u), below, rtol=1e-10)
    above = tail.predict_mean_excess(ROWS, u)
    np.testing.assert_allclose(layer.predict_mean_excess(ROWS, 2.0 * u), above, rtol=1e-10)
    for a, w in ((0.5 * u, u), (0.9 * u, 0.2 * u), (2.0 * u, 5.0 * u), (0.0, 0.5 * u)):
        np.testing.assert_allclose(
            layer.predict_layer(ROWS, a, w), _integral(survival, a, a + w, u), rtol=1e-10
        )


def test_layer_pieces_are_the_hand_fits_bit_for_bit(book):
    X, y, censored, u = book
    splice = Splice(LogNormalLS(), threshold=u, terms=[s("x", k=5)], method="layer")
    _quiet(splice.fit_reml, X, y, censored=censored)
    large = (y > u) | censored
    bf, tf = LogNormalLS(), GeneralizedParetoLSS()
    body = SuperLSS(bf, bf.mean(s("x", k=5)), bf.scale(), **FREQUENCY)
    tail = SuperLSS(tf, tf.scale(s("x", k=5)), tf.shape(), **FREQUENCY)
    _quiet(body.fit_reml, X, np.minimum(y, u), censored=large)
    _quiet(tail.fit_reml, X.loc[large], y[large] - u, censored=censored[large])
    assert splice.exceedance_ is None
    for piece, hand in ((splice.body_, body), (splice.tail_, tail)):
        assert dict(piece.coef_) == dict(hand.coef_)
        assert dict(piece.smoothing_parameters_) == dict(hand.smoothing_parameters_)
    assert splice.lambdas_ == {
        **{f"body.{k}": v for k, v in body.smoothing_parameters_.items()},
        **{f"tail.{k}": v for k, v in tail.smoothing_parameters_.items()},
    }


# --------------------------------------------------------------------------- #
# Row 3: the split method keeps SplitSplice's answers
# --------------------------------------------------------------------------- #


def _pinned_answers(splice, rows, u):
    y = np.array([0.5 * u, u, 3.0 * u])
    curve = splice.distribution_curve(rows.iloc[[0]], kind="density", n_points=12)
    return {
        "predict_cdf": splice.predict_cdf(rows, y),
        "predict_survival": splice.predict_survival(rows, y),
        "predict_survival_far": splice.predict_survival(rows, 1e3 * u),
        "predict_quantile": splice.predict_quantile(rows, np.array([0.5, 0.9, 0.995])),
        "predict": splice.predict(rows),
        "predict_pdf": splice.predict_pdf(rows, y),
        "predict_mean_excess": splice.predict_mean_excess(rows, np.array([0.5, 1.0, 2.0]) * u),
        "predict_layer": splice.predict_layer(
            rows, np.array([0.5, 0.9, 2.0]) * u, np.array([1.0, 0.2, 5.0]) * u
        ),
        "curve_y": curve.y,
        "curve_density": curve.values,
    }


def _frame(n):
    return pd.DataFrame({"x": np.linspace(-1, 1, n)}, index=10 + np.arange(n) // 2)


def _check_pins(answers, pins, *, reml=False):
    # The pins are this machine's float64 fit; another BLAS build rounds the fit's
    # solves differently, at about 1e-11 in each parameter. The far-tail survival is
    # the parameters' power, about 1/shape times more sensitive. A REML search ends
    # near its optimum rather than at it, where its steps decide (``RTOL_REML``).
    for name, expected in pins.items():
        rtol = 1e-6 if name == "predict_survival_far" else 1e-8
        np.testing.assert_allclose(
            answers[name], expected, rtol=RTOL_REML if reml else rtol, atol=0, err_msg=name
        )


def test_split_answers_equal_split_splice_on_seed_544():
    pinned = PINS["seed544_gamma_fit"]
    a, scale = 1 / 1.2**2, 5000 * 1.2**2
    # The pins were fitted at this threshold. SciPy's ppf rounds differently in the
    # last bit on other builds (12574.420377193388 on ARM64), so fit at the pin.
    u = pinned["threshold"]
    assert u == pytest.approx(stats.gamma(a, scale=scale).ppf(0.9), rel=1e-12, abs=0)
    y = np.random.default_rng(544).gamma(a, scale, 200_000)
    X = _frame(len(y))
    splice = _quiet(Splice(GammaLS(), threshold=u).fit, X, y)
    _check_pins(_pinned_answers(splice, X.iloc[:3], u), pinned["answers"])


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.pins_behaviour
def test_split_answers_equal_split_splice_with_terms_censoring_and_counts():
    """Pins a split splice's answers under REML, with terms, censoring and counts, as
    ``SplitSplice`` gave them, to the distance two REML searches stop apart."""
    pinned = PINS["seed570_lognormal_fit_reml"]
    rng = np.random.default_rng(570)
    n, u = 4000, 100.0
    large = rng.random(n) < 0.25
    y = stats.gamma.ppf(rng.random(n) * stats.gamma.cdf(100, 3, scale=20), 3, scale=20)
    y[large] = 100 + stats.genpareto.rvs(0.25, scale=35, size=large.sum(), random_state=rng)
    y *= np.exp(0.3 * np.linspace(-1, 1, n))
    X = _frame(n)
    right = y > u + 60
    y = np.minimum(y, u + 60)
    count = np.resize(np.array([1, 2, 1, 3, 0]), n).astype(float)
    lf, tf = LogNormalLS(), GeneralizedParetoLSS()
    splice = Splice(
        lf,
        lf.mean(s("x", k=5)),
        tf.scale("x"),
        tail=tf,
        threshold=u,
        exceedance_terms=[s("x", k=5)],
    )
    _quiet(splice.fit_reml, X, y, count, censored=right)
    _check_pins(_pinned_answers(splice, X.iloc[[0, 1999, 3999]], u), pinned["answers"], reml=True)


# --------------------------------------------------------------------------- #
# Row 24: the body functionals moved to the families with every answer unchanged
# --------------------------------------------------------------------------- #

BODY_PINS = json.loads(
    (Path(__file__).parent / "fixtures" / "splice_body_pins.json").read_text(encoding="utf-8")
)["splices"]
_BODIES = {
    "gamma": GammaLS,
    "lognormal": LogNormalLS,
    "lognormal_location": lambda: LogNormalLS(parametrisation="location"),
}


def _every_answer(splice, rows, u):
    """``_pinned_answers`` plus deep quantiles, layers narrow enough for the fallback, and
    the survival and mean excess curves."""
    answers = _pinned_answers(splice, rows, u)
    answers["curve_density_y"] = answers.pop("curve_y")
    answers["predict_quantile_deep"] = splice.predict_quantile(
        rows, np.array([1e-300, 1e-12, 1e-3])
    )
    answers["predict_layer_narrow"] = splice.predict_layer(
        rows, np.array([0.5, 0.9, 0.999]) * u, np.array([1e-9, 1e-6, 1e-3]) * u
    )
    for kind in ("survival", "mean_excess"):
        curve = splice.distribution_curve(rows.iloc[[0]], kind=kind, n_points=12)
        answers[f"curve_{kind}_y"], answers[f"curve_{kind}"] = curve.y, curve.values
    return answers


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.pins_behaviour
@pytest.mark.parametrize("key", sorted(BODY_PINS))
def test_gamma_and_log_normal_answers_keep_their_values_from_before_the_move(key):
    """Pins every answer of gamma and log-normal splices, in both methods, as they were
    before the splice read its body functionals from the families: on this machine the
    move left them bit for bit equal. Those of a REML fit are held to the distance two
    REML searches stop apart."""
    setup, body, method = key.split("/")
    pinned = BODY_PINS[key]
    u = pinned["threshold"]
    if setup == "seed544":
        y = np.random.default_rng(544).gamma(1 / 1.2**2, 5000 * 1.2**2, 200_000)
        X = _frame(len(y))
        splice = _quiet(Splice(_BODIES[body](), threshold=u, method=method).fit, X, y)
        rows = X.iloc[:3]
    else:
        rng = np.random.default_rng(570)
        n = 4000
        large = rng.random(n) < 0.25
        y = stats.gamma.ppf(rng.random(n) * stats.gamma.cdf(100, 3, scale=20), 3, scale=20)
        y[large] = 100 + stats.genpareto.rvs(0.25, scale=35, size=large.sum(), random_state=rng)
        y *= np.exp(0.3 * np.linspace(-1, 1, n))
        X = _frame(n)
        right = y > u + 60
        count = np.resize(np.array([1, 2, 1, 3, 0]), n).astype(float)
        bf, tf = _BODIES[body](), GeneralizedParetoLSS()
        exceedance = {"exceedance_terms": [s("x", k=5)]} if method == "split" else {}
        splice = Splice(
            bf,
            bf.mean(s("x", k=5)),
            tf.scale("x"),
            tail=tf,
            threshold=u,
            method=method,
            **exceedance,
        )
        _quiet(splice.fit_reml, X, np.minimum(y, u + 60), count, censored=right)
        rows = X.iloc[[0, 1999, 3999]]
    _check_pins(_every_answer(splice, rows, u), pinned["answers"], reml=setup == "seed570")


# --------------------------------------------------------------------------- #
# Row 25: a generalized gamma body, joined as in rows 1, 3 and 17
# --------------------------------------------------------------------------- #


def _hand_generalized_gamma(book, method):
    """The pieces fitted by hand, and the docs' survival that joins them.

    The layer method fits the body to ``min(y, u)`` censored at ``u`` and reads
    ``q = 1 - F_b(u)``; the split method fits it to the losses at or below ``u``,
    truncated at ``u``, takes ``q`` from a binomial GLM, and scales the body's
    conditional survival by ``1 - q``.
    """
    X, y, censored, u = book
    large = (y > u) | censored
    gf, tf = GeneralizedGammaLSS(), GeneralizedParetoLSS()
    body = SuperLSS(gf, gf.mean("x"), gf.scale(), gf.shape(), **FREQUENCY)
    tail = SuperLSS(tf, tf.scale("x"), tf.shape(), **FREQUENCY)
    _quiet(tail.fit, X.loc[large], y[large] - u, censored=censored[large])
    if method == "layer":
        _quiet(body.fit, X, np.minimum(y, u), censored=large)
        q = 1.0 - body.predict_cdf(ROWS, u)
    else:
        _quiet(body.fit, X.loc[~large], y[~large], truncation=(None, u))
        exceedance = SuperGLM(family="binomial", terms=["x"], **FREQUENCY)
        q = _quiet(exceedance.fit, X, large.astype(float)).predict(ROWS)
    body_u = body.predict_cdf(ROWS, u)

    def survival(t):
        if t <= u:
            return q + (1.0 - q) * (body_u - body.predict_cdf(ROWS, t)) / body_u
        return q * (1.0 - tail.predict_cdf(ROWS, t - u))

    return body, tail, q, body_u, survival


@pytest.mark.parametrize("method", ["layer", "split"])
def test_a_generalized_gamma_body_is_the_hand_fits_joined_by_formula(book, request, method):
    _, _, _, u = book
    splice = request.getfixturevalue(f"gg_{method}")
    body, tail, q, body_u, survival = _hand_generalized_gamma(book, method)
    for piece, hand in ((splice.body_, body), (splice.tail_, tail)):
        assert dict(piece.coef_) == dict(hand.coef_)
    mass = 1.0 - q
    for t in (0.3 * u, u, 2.0 * u):
        np.testing.assert_allclose(splice.predict_survival(ROWS, t), survival(t), rtol=1e-10)
        np.testing.assert_allclose(splice.predict_cdf(ROWS, t), 1.0 - survival(t), rtol=1e-10)
        below = mass * _quiet(body.predict_pdf, ROWS, t) / body_u
        above = q * _quiet(tail.predict_pdf, ROWS, t - u)
        np.testing.assert_allclose(
            splice.predict_pdf(ROWS, t), below if t <= u else above, rtol=1e-10
        )
    for p in (1e-12, 0.2, 0.85, 0.95, 0.999):
        inside = p <= mass
        expected = np.where(
            inside,
            body.predict_quantile(ROWS, np.where(inside, p * body_u / mass, 0.5)),
            u + tail.predict_quantile(ROWS, np.where(inside, 0.5, 1.0 - (1.0 - p) / q)),
        )
        np.testing.assert_allclose(splice.predict_quantile(ROWS, p), expected, rtol=1e-10)
    tail_mean = tail.predict(ROWS)
    mean = _integral(survival, 0.0, u, u) + q * tail_mean
    np.testing.assert_allclose(splice.predict(ROWS), mean, rtol=1e-10)
    excess = (_integral(survival, 0.5 * u, u, u) + q * tail_mean) / survival(0.5 * u)
    np.testing.assert_allclose(splice.predict_mean_excess(ROWS, 0.5 * u), excess, rtol=1e-10)
    # (0.5u, u) straddles u: the body's integral to u plus the tail's above it.
    for a, w in ((0.5 * u, u), (0.9 * u, 0.2 * u), (2.0 * u, 5.0 * u), (0.0, 0.5 * u)):
        np.testing.assert_allclose(
            splice.predict_layer(ROWS, a, w), _integral(survival, a, a + w, u), rtol=1e-10
        )
    # A layer narrow enough for the quadrature fallback, integrated over its width so
    # that a + w is never rounded.
    a, w = 0.5 * u, 1e-7 * u
    narrow = [
        w * integrate.quad(lambda t: survival(a + w * t)[i], 0, 1, epsabs=0, epsrel=1e-13)[0]
        for i in range(len(ROWS))
    ]
    np.testing.assert_allclose(splice.predict_layer(ROWS, a, w), narrow, rtol=1e-12)


@pytest.mark.parametrize("method", ["layer", "split"])
def test_a_generalized_gamma_row_without_a_mean_reads_as_an_invalid_prediction(
    request, monkeypatch, method
):
    """A mean-form row with ``Q < 0`` and ``scale |Q| >= 1`` has no mean, so no law.

    Its answers are NaN, as for any invalid piece prediction, and the other rows
    keep theirs.
    """
    splice = request.getfixturevalue(f"gg_{method}")
    u = splice.threshold
    answers = {
        "cdf": lambda: splice.predict_cdf(ROWS, 0.5 * u),
        "survival": lambda: splice.predict_survival(ROWS, 2.0 * u),
        "quantile": lambda: splice.predict_quantile(ROWS, 0.5),
        "mean": lambda: splice.predict(ROWS),
        "pdf": lambda: splice.predict_pdf(ROWS, 0.5 * u),
        "mean excess": lambda: splice.predict_mean_excess(ROWS, 0.5 * u),
        "layer": lambda: splice.predict_layer(ROWS, 0.5 * u, u),
    }
    before = {name: answer() for name, answer in answers.items()}
    theta = splice.body_.predict_parameters(ROWS).to_numpy().copy()
    theta[1, 1:] = [2.0, -1.0]
    monkeypatch.setattr(
        splice.body_, "predict_parameters", lambda X, **kw: pd.DataFrame(theta[: len(X)])
    )
    for name, answer in answers.items():
        got = answer()
        assert np.isnan(got[1]), name
        np.testing.assert_array_equal(got[[0, 2]], before[name][[0, 2]], err_msg=name)


@pytest.mark.parametrize(
    ("fixture", "lawless"),
    [
        ("layer", "not finite"),
        ("split", "not finite"),
        ("gg_layer", "no mean"),
        ("gg_split", "no mean"),
    ],
)
def test_a_book_whose_rows_all_lack_a_law_reads_nan_or_says_so(
    request, monkeypatch, fixture, lawless
):
    """No row's predicted body gives a law: body parameters that are not finite, or a
    mean-form generalized gamma with ``Q < 0`` and ``scale |Q| >= 1``, which has no mean.

    Every per-row answer is NaN, as on one such row among others, the residuals and
    scores included. A curve drawn over the row's own range has no NaN to give, so it says
    the row has no law.
    """
    splice = request.getfixturevalue(fixture)
    u = splice.threshold
    theta = splice.body_.predict_parameters(ROWS).to_numpy().copy()
    if lawless == "not finite":
        theta[:] = np.nan
    else:
        theta[:, 1:] = [2.0, -1.0]
    # Through the instance's dict, so undoing it leaves the shared fixture as it was.
    monkeypatch.setitem(
        vars(splice.body_), "predict_parameters", lambda X, **kw: pd.DataFrame(theta[: len(X)])
    )
    answers = {
        "cdf": lambda: splice.predict_cdf(ROWS, 0.5 * u),
        "survival": lambda: splice.predict_survival(ROWS, 2.0 * u),
        "quantile": lambda: splice.predict_quantile(ROWS, 0.5),
        "mean": lambda: splice.predict(ROWS),
        "pdf": lambda: splice.predict_pdf(ROWS, 0.5 * u),
        "mean excess below u": lambda: splice.predict_mean_excess(ROWS, 0.5 * u),
        "mean excess above u": lambda: splice.predict_mean_excess(ROWS, 2.0 * u),
        "layer": lambda: splice.predict_layer(ROWS, 0.5 * u, u),
        "curve at amounts": lambda: (
            splice.distribution_curve(ROWS.iloc[[0]], y=[0.5 * u, 2.0 * u]).values
        ),
    }
    y = [0.5 * u, u, 2.0 * u]
    answers["quantile residuals"] = lambda: splice.residuals(ROWS, y)
    answers["pit residuals"] = lambda: splice.residuals(ROWS, y, kind="pit")
    answers["scores"] = lambda: splice.scores(ROWS, y, thresholds=(u,)).to_numpy()
    for name, answer in answers.items():
        assert np.all(np.isnan(answer())), name
    with pytest.raises(ValueError, match="no valid predicted law .* no range of amounts to draw"):
        splice.distribution_curve(ROWS.iloc[[0]])


@pytest.mark.parametrize("fixture", ["layer", "split"])
def test_a_row_without_a_law_reads_nan_in_residuals_and_scores_and_the_others_keep_theirs(
    request, monkeypatch, fixture
):
    """Row 1's body parameters are not finite. Its residuals and scores are NaN, the other
    rows' are what they were, and ``actual_expected``, an aggregate over the rows, says
    which row has no law.
    """
    splice = request.getfixturevalue(fixture)
    u = splice.threshold
    y = np.array([0.5 * u, u, 2.0 * u])
    censored = np.array([False, False, True])
    answers = {
        "quantile residuals": lambda: splice.residuals(ROWS, y, censored=censored),
        "pit residuals": lambda: splice.residuals(ROWS, y, kind="pit", censored=censored),
        "scores": lambda: splice.scores(ROWS, y, which=("log",), censored=censored).to_numpy()[
            :, 0
        ],
        "crps": lambda: splice.scores(ROWS, y, thresholds=(u,)).to_numpy(),
    }
    before = {name: answer() for name, answer in answers.items()}
    theta = splice.body_.predict_parameters(ROWS).to_numpy().copy()
    theta[1] = np.nan
    # Through the instance's dict, so undoing it leaves the shared fixture as it was.
    monkeypatch.setitem(
        vars(splice.body_), "predict_parameters", lambda X, **kw: pd.DataFrame(theta[: len(X)])
    )
    for name, answer in answers.items():
        got = answer()
        assert np.all(np.isnan(got[1])), name
        np.testing.assert_array_equal(got[[0, 2]], before[name][[0, 2]], err_msg=name)
    with pytest.raises(ValueError, match=r"actual_expected: rows \[1\] have no valid predicted"):
        splice.actual_expected(ROWS, y, "x")


def test_a_generalized_gamma_body_quantile_whose_gamma_root_is_below_float64_normals(
    gg_split, monkeypatch
):
    """Body ``(mean, scale, shape) = (u, 0.1, 20)`` with ``q = 0.2``, at ``p = 0.216...``.

    The body's gamma variate has shape 1/400, and its root here is about 1e-323, below the
    smallest normal float64, while the quantile is an ordinary 0.0729 u.  The reference
    solves ``(1 - q) F(y) / F(u) = p`` on the exact CDF in mpmath.
    """
    u = gg_split.threshold
    mean, sigma, shape, q, p = u, 0.1, 20.0, 0.2, 0.21601339733446775
    monkeypatch.setattr(
        gg_split.body_,
        "predict_parameters",
        lambda X, **kw: pd.DataFrame(np.tile([mean, sigma, shape], (len(X), 1))),
    )
    monkeypatch.setattr(
        gg_split.exceedance_,
        "_predict_with_complement",
        lambda X, **kw: (np.full(len(X), q), np.full(len(X), 1.0 - q)),
    )
    with mpmath.workdps(50):
        s, shp = mpmath.mpf(sigma), mpmath.mpf(shape)
        k = 1 / shp**2
        mu = mpmath.log(mean) - 2 * s / shp * mpmath.log(shp)
        mu += mpmath.loggamma(k) - mpmath.loggamma(k + s / shp)

        def log_cdf(log_y):
            x = k * mpmath.exp(shp * (log_y - mu) / s)
            return mpmath.log(mpmath.gammainc(k, 0, x, regularized=True))

        target = mpmath.log(mpmath.mpf(p) / (1 - mpmath.mpf(q))) + log_cdf(mpmath.log(u))
        root = mpmath.findroot(
            lambda t: log_cdf(t) - target, (np.log(u) - 5, np.log(u)), solver="illinois"
        )
        expected = float(mpmath.exp(root))
    np.testing.assert_allclose(gg_split.predict_quantile(ROWS, p), expected, rtol=1e-10)


def test_a_generalized_gamma_body_at_the_finite_mean_boundary_keeps_its_mean(gg_split, monkeypatch):
    """Body ``(mean, scale, shape) = (1e14, 0.8, -1.2499999999999873)``, tail ``(10, 0.2)``,
    ``q = 0.2``, at threshold 100, here in units of ``u/100``.

    ``1 + scale shape`` is ``1.007e-14``.  The reference is the size-biased law's closed form
    in mpmath at 50 digits: the body's mean below ``u`` is ``m F*(u)/F(u)``, which agrees
    with mpmath quadrature of ``y f(y)`` to 15 digits.
    """
    u = gg_split.threshold
    unit = u / 100.0
    mean, sigma, shape, q = 1e14 * unit, 0.8, -1.2499999999999873, 0.2
    monkeypatch.setattr(
        gg_split.body_,
        "predict_parameters",
        lambda X, **kw: pd.DataFrame(np.tile([mean, sigma, shape], (len(X), 1))),
    )
    monkeypatch.setattr(
        gg_split.tail_,
        "predict_parameters",
        lambda X, **kw: pd.DataFrame(np.tile([10.0 * unit, 0.2], (len(X), 1))),
    )
    monkeypatch.setattr(
        gg_split.exceedance_,
        "_predict_with_complement",
        lambda X, **kw: (np.full(len(X), q), np.full(len(X), 1.0 - q)),
    )
    with mpmath.workdps(50):
        mu = mpmath.log(mean) - mp_log_mean_loading(sigma, shape)
        below, _, tilted_below, _ = mp_size_biased_tails(u, mu, sigma, shape)
        layer = (1 - mpmath.mpf(q)) * mean * tilted_below / below + q * u
        expected_layer = float(layer)
        expected_mean = float(layer + q * 10.0 * unit / (1 - mpmath.mpf(0.2)))
    np.testing.assert_allclose(gg_split.predict(ROWS), expected_mean, rtol=1e-12)
    np.testing.assert_allclose(gg_split.predict_layer(ROWS, 0.0, u), expected_layer, rtol=1e-12)


# --------------------------------------------------------------------------- #
# Row 4: separate fits are the joint maximum likelihood
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("method", ["layer", "split"])
def test_the_splice_log_likelihood_is_the_pieces_log_likelihoods(method):
    X, y, censored, u = _book(low_limits=method == "layer")
    counts = np.random.default_rng(4).integers(1, 4, len(y)).astype(float)
    splice = Splice(LogNormalLS(), threshold=u, terms=["x"], method=method)
    _quiet(splice.fit, X, y, counts, censored=censored)
    log_law = np.where(
        censored, np.log(splice.predict_survival(X, y)), np.log(splice.predict_pdf(X, y))
    )
    pieces = splice.body_.result_.log_likelihood + splice.tail_.result_.log_likelihood
    if method == "split":
        q = splice.exceedance_.predict(X)
        above = (y > u) | censored
        pieces += np.sum(counts * np.where(above, np.log(q), np.log1p(-q)))
    assert np.sum(counts * log_law) == pytest.approx(pieces, rel=1e-10)


# --------------------------------------------------------------------------- #
# Rows 5 and 6: pickling, and the lifecycle with its refit guard
# --------------------------------------------------------------------------- #


def _answers(splice, u):
    return np.concatenate(
        [
            splice.predict_cdf(ROWS, 0.5 * u),
            splice.predict_survival(ROWS, 2.0 * u),
            splice.predict_quantile(ROWS, 0.95),
            splice.predict(ROWS),
            splice.predict_layer(ROWS, 0.5 * u, u),
        ]
    )


@pytest.mark.parametrize("which", ["layer", "split"])
def test_a_round_trip_keeps_the_method_threshold_and_answers(book, layer, split, tmp_path, which):
    _, _, _, u = book
    splice = layer if which == "layer" else split
    expected = _answers(splice, u)
    joblib.dump(splice, tmp_path / "splice.joblib")
    copies = (
        pickle.loads(pickle.dumps(splice)),
        joblib.load(tmp_path / "splice.joblib"),
        copy.deepcopy(splice),
    )
    for restored in copies:
        assert (restored.method, restored.threshold) == (which, u)
        np.testing.assert_array_equal(_answers(restored, u), expected)
    unfitted = pickle.loads(pickle.dumps(Splice(GammaLS(), threshold=7.5, method="layer")))
    assert (unfitted.method, unfitted.threshold) == ("layer", 7.5)
    with pytest.raises(RuntimeError, match="not fitted"):
        unfitted.predict(ROWS)


def test_the_lifecycle_table_and_the_refit_guard(book):
    X, y, censored, u = book
    assert dict(MOVES) == {
        ("unfitted", "fit"): "fitted",
        ("fitted", "fit"): "fitted",
        ("unfitted", "restore"): "fitted",
    }
    splice = Splice(LogNormalLS(), threshold=u, terms=["x"])
    assert splice._state.tag == "unfitted"
    with pytest.raises(RuntimeError, match=r"Call fit\(X, y\) or fit_reml\(X, y\)"):
        splice.predict(ROWS)
    _quiet(splice.fit, X, y, censored=censored)  # unfitted -> fitted
    first = splice._state
    _quiet(splice.fit, X, y, censored=censored)  # fitted -> fitted
    assert splice._state.tag == "fitted" and splice._state is not first
    with pytest.raises(ValueError, match="a fitted splice has no 'restore' move"):
        _advance(splice, "restore", splice._state)
    small = X.iloc[:500]
    refits = {
        "body": lambda: splice.body_.fit(small, np.minimum(y[:500], u)),
        "tail": lambda: splice.tail_.fit(small, y[:500]),
        "exceedance": lambda: splice.exceedance_.fit(small, (y[:500] > u).astype(float)),
    }
    for role, refit in refits.items():
        _quiet(refit)  # a piece refitted outside the splice
        for answer in (
            lambda: splice.predict(ROWS),
            lambda: splice.predict_cdf(ROWS, u),
            lambda: splice.predict_layer(ROWS, u, u),
            lambda: splice.lambdas_,
            lambda: pickle.dumps(splice),
        ):
            with pytest.raises(ValueError, match=f"{role} was refitted.*refit the splice"):
                answer()
        _quiet(splice.fit_reml, X, y, censored=censored)  # refit -> fitted
        assert np.all(np.isfinite(splice.predict(ROWS)))
    restored = pickle.loads(pickle.dumps(splice))  # unpickle -> fitted
    assert restored._state.tag == "fitted"
    _quiet(restored.body_.fit, small, np.minimum(y[:500], u))
    with pytest.raises(ValueError, match="body was refitted.*refit the splice"):
        restored.predict(ROWS)


# --------------------------------------------------------------------------- #
# Rows 7 and 8: one fit vocabulary
# --------------------------------------------------------------------------- #


def test_no_reml_flag_and_no_fit_options_anywhere():
    names = {
        name
        for method in (Splice.__init__, Splice.from_models, Splice.fit, Splice.fit_reml)
        for name in inspect.signature(method).parameters
    }
    names |= {
        name
        for attr in dir(Splice)
        if not attr.startswith("_") and callable(getattr(Splice, attr))
        for name in inspect.signature(getattr(Splice, attr)).parameters
    }
    assert "reml" not in names
    assert not [name for name in names if name.endswith("fit_options")]
    assert "SplitSplice" not in superglm.__all__ and not hasattr(superglm, "SplitSplice")


@pytest.mark.parametrize("method", ["layer", "split"])
def test_fit_and_fit_reml_reach_every_piece(book, method):
    X, y, censored, u = book
    splice = Splice(LogNormalLS(), threshold=u, terms=["x"], method=method)
    for entry in ("fit", "fit_reml"):
        _quiet(getattr(splice, entry), X, y, censored=censored)
        assert splice.body_._fit_settings["method"] == entry
        assert splice.tail_._fit_settings["method"] == entry
        if method == "split":
            assert fit_method.method_of(splice.exceedance_) == entry


# --------------------------------------------------------------------------- #
# Rows 9 to 12: terms once, overrides, the exceedance spec and from_models
# --------------------------------------------------------------------------- #


def _features(model):
    return [sorted(p.features) for p in model.predictors_]


def test_terms_are_stated_once_and_land_on_each_main_parameter(book):
    X, y, censored, u = book
    terms = [s("x", k=5), cat("region")]
    splice = Splice(GammaLS(), threshold=u, terms=terms)
    _quiet(splice.fit_reml, X, y, censored=censored)
    assert _features(splice.body_) == [["region", "x"], []]
    assert _features(splice.tail_) == [["region", "x"], []]
    assert sorted(splice.exceedance_._specs) == ["region", "x"]
    gf, tf = GammaLS(), GeneralizedParetoLSS()
    by_hand = Splice.from_models(
        body=SuperLSS(gf, gf.mean(s("x", k=5), cat("region")), gf.scale()),
        tail=SuperLSS(tf, tf.scale(s("x", k=5), cat("region")), tf.shape()),
        exceedance=SuperGLM(family="binomial", terms=[s("x", k=5), cat("region")]),
        threshold=u,
    )
    _quiet(by_hand.fit_reml, X, y, censored=censored)
    np.testing.assert_array_equal(_answers(splice, u), _answers(by_hand, u))


def test_a_declaration_replaces_only_its_parameter(book):
    X, y, censored, u = book
    body, tail = LogNormalLS(), GeneralizedParetoLSS()
    splice = Splice(
        body,
        body.scale(cat("region")),
        tail.scale(s("power", k=5)),
        tail=tail,
        threshold=u,
        terms=["x"],
    )
    _quiet(splice.fit_reml, X, y, censored=censored)
    assert _features(splice.body_) == [["x"], ["region"]]
    assert _features(splice.tail_) == [["power"], []]
    assert sorted(splice.exceedance_._specs) == ["x"]
    with pytest.raises(ValueError, match="'scale' comes from a family instance that is neither"):
        Splice(body, LogNormalLS().scale(), threshold=u)
    with pytest.raises(ValueError, match="two declarations for the body's 'scale'"):
        Splice(body, body.scale(), body.scale("x"), threshold=u)


def test_the_exceedance_spec_belongs_to_the_split_method(book):
    X, y, censored, u = book
    splice = Splice(LogNormalLS(), threshold=u, terms=["x"], exceedance_terms=[cat("region")])
    _quiet(splice.fit, X, y, censored=censored)
    assert sorted(splice.exceedance_._specs) == ["region"]
    assert _features(splice.body_)[0] == ["x"]
    for given in ({"exceedance_terms": ["x"]}, {"exceedance_offset": "log_index"}):
        with pytest.raises(ValueError, match=r"the layer method reads P\(Y > u\) from the body"):
            Splice(LogNormalLS(), threshold=u, method="layer", **given)
    with pytest.raises(ValueError, match=r"the layer method reads P\(Y > u\) from the body"):
        Splice.from_models(
            body=_lss(LogNormalLS()),
            tail=_lss(GeneralizedParetoLSS()),
            exceedance=SuperGLM(family="binomial", features={}),
            threshold=u,
            method="layer",
        )


def _lss(family, *terms, **settings):
    first, second = family.parameters
    return SuperLSS(
        family,
        getattr(family, first.name)(*terms),
        getattr(family, second.name)(),
        **settings,
    )


def test_from_models_copies_and_matches_the_constructor(book):
    X, y, censored, u = book
    body = _lss(LogNormalLS(), "x")
    tail = _lss(GeneralizedParetoLSS(), "x")
    exceedance = SuperGLM(family="binomial", terms=["x"])
    before = [dict(vars(model)) for model in (body, tail, exceedance)]
    splice = Splice.from_models(body=body, tail=tail, exceedance=exceedance, threshold=u)
    _quiet(splice.fit, X, y, np.full(len(y), 2.0), censored=censored)
    assert body._model is None and tail._model is None
    assert exceedance._fit_revision == 0
    for model, attributes in zip((body, tail, exceedance), before, strict=True):
        assert vars(model).keys() == attributes.keys()
    assert body.weight_semantics == "prior" and splice.body_.weight_semantics == "frequency"
    constructed = Splice(LogNormalLS(), threshold=u, terms=["x"])
    _quiet(constructed.fit, X, y, np.full(len(y), 2.0), censored=censored)
    np.testing.assert_array_equal(_answers(splice, u), _answers(constructed, u))
    # A fitted model is configuration: the splice refits a copy of it.
    _quiet(body.fit, X, np.minimum(y, u))
    again = Splice.from_models(body=body, tail=tail, exceedance=exceedance, threshold=u)
    _quiet(again.fit, X, y, censored=censored)
    assert again.body_ is not body and body._model.fit_state.revision == 1


def test_from_models_keeps_no_fit_of_a_fitted_exceedance_model(book):
    """A fitted exceedance is read as configuration, so a saved splice carries none of its fit."""
    X, y, censored, u = book
    rng = np.random.default_rng(1)
    other = pd.DataFrame({"x": rng.uniform(size=20_000)})
    fitted = SuperGLM(family="binomial", terms=[s("x", k=6)])
    _quiet(fitted.fit_reml, other, (rng.uniform(size=len(other)) < 0.5).astype(float))

    def splice(exceedance):
        return Splice.from_models(
            body=_lss(LogNormalLS(), "x"),
            tail=_lss(GeneralizedParetoLSS(), "x"),
            exceedance=exceedance,
            threshold=u,
        )

    given, fresh = splice(fitted), splice(SuperGLM(family="binomial", terms=[s("x", k=6)]))
    assert len(pickle.dumps(given)) == len(pickle.dumps(fresh))
    _quiet(given.fit, X, y, censored=censored)
    _quiet(fresh.fit, X, y, censored=censored)
    assert len(pickle.dumps(given)) == len(pickle.dumps(fresh))
    np.testing.assert_array_equal(_answers(given, u), _answers(fresh, u))
    assert fitted._fit_revision == 1


@pytest.mark.parametrize("fit", ["fit", "fit_reml"])
@pytest.mark.parametrize("terms", [[], [s("x", k=5)]], ids=["intercept", "smooth"])
def test_an_exceedance_that_releases_its_fit_state_fits_and_stays_released(book, fit, terms):
    """``retain_fit_state=False`` on the exceedance holds on its fitted copy, answers unchanged."""
    X, y, censored, u = book

    def splice(retain):
        exceedance = SuperGLM(
            family="binomial", terms=copy.deepcopy(terms), retain_fit_state=retain
        )
        built = Splice.from_models(
            body=_lss(LogNormalLS(), "x"),
            tail=_lss(GeneralizedParetoLSS(), "x"),
            exceedance=exceedance,
            threshold=u,
        )
        return _quiet(getattr(built, fit), X, y, censored=censored)

    released, retained = splice(False), splice(True)
    with pytest.raises(RuntimeError, match="retain_fit_state=False discarded the fitted design"):
        released.exceedance_.design_summary()
    np.testing.assert_array_equal(_answers(released, u), _answers(retained, u))
    assert released.lambdas_ == retained.lambdas_
    assert str(_quiet(released.summary).tables["exceedance"]) == str(
        _quiet(retained.summary).tables["exceedance"]
    )


# --------------------------------------------------------------------------- #
# Row 13: fixed smoothing strengths under piece-qualified names
# --------------------------------------------------------------------------- #


@pytest.mark.pins_behaviour
def test_lambdas_reproduce_a_fit_and_unknown_names_are_refused(book):
    """Pins that ``lambdas_`` refits every piece at its strengths and rejects unknown names.

    Because the unpenalised tail shape and body scale come from the penalised likelihood in
    ``fit`` and from LAML in ``fit_reml``, the predictions match closely rather than
    identically.
    """
    X, y, censored, u = book

    def splice():
        return Splice(LogNormalLS(), threshold=u, terms=[s("x", k=5), s("power", k=5)])

    chosen = {
        "body.mean:x#wiggle": 3.0,
        "body.mean:power#wiggle": 4.0,
        "tail.scale:x#wiggle": 10.0,
        "tail.scale:power#wiggle": 20.0,
        "exceedance.x": 2.0,
        "exceedance.power": 0.5,
    }
    other = _quiet(splice().fit, X, y, censored=censored, lambdas=chosen)
    assert other.lambdas_ == chosen
    by_hand = SuperGLM(
        family="binomial",
        terms=[s("x", k=5), s("power", k=5)],
        spline_penalty={"x": 2.0, "power": 0.5},
        **FREQUENCY,
    )
    _quiet(by_hand.fit, X, ((y > u) | censored).astype(float))
    np.testing.assert_array_equal(other.exceedance_.result.beta, by_hand.result.beta)
    reml = _quiet(splice().fit_reml, X, y, censored=censored)
    again = _quiet(splice().fit, X, y, censored=censored, lambdas=reml.lambdas_)
    assert again.lambdas_ == reml.lambdas_
    np.testing.assert_allclose(again.body_.predict(X), reml.body_.predict(X), rtol=1e-2)
    np.testing.assert_allclose(_answers(again, u), _answers(reml, u), rtol=5e-3)

    def refused(names, match):
        with pytest.raises(ValueError, match=match):
            _quiet(splice().fit, X, y, censored=censored, lambdas=names)

    refused({"bogus.x": 1.0}, "'bogus.x' names no piece.*'exceedance.<name>'")
    refused(
        {**chosen, "exceedance.bogus": 1.0},
        "exceedance names the exceedance model does not have: exceedance.bogus. "
        "Its names are exceedance.power, exceedance.x",
    )
    refused(
        {k: v for k, v in chosen.items() if k != "exceedance.power"},
        "exceedance fixed, and lambdas lacks exceedance.power",
    )
    refused(
        {**chosen, "body.mean:bogus#wiggle": 1.0},
        "body names the body does not have: body.mean:bogus#wiggle",
    )
    refused(
        {k: v for k, v in chosen.items() if k != "tail.scale:power#wiggle"},
        "the tail fixed, and lambdas lacks tail.scale:power#wiggle.*or call fit_reml",
    )


def test_fit_reml_reads_lambdas_as_starting_strengths(book):
    """``fit_reml(lambdas=)`` starts each piece's search, as ``SuperLSS.fit_reml`` does.

    Starts far from the optimum, on a subset of the names, end where a cold search
    ends; a name of a parameter its piece lacks is refused rather than started
    on another piece.
    """
    X, y, censored, u = book

    def splice():
        return Splice(LogNormalLS(), threshold=u, terms=[s("x", k=5), s("power", k=5)])

    cold = _quiet(splice().fit_reml, X, y, censored=censored, reml_tol=1e-8)
    starts = {
        "body.mean:x#wiggle": 1.0,
        "tail.scale:x#wiggle": 30.0 * cold.lambdas_["tail.scale:x#wiggle"],
        "tail.scale:power#wiggle": 30.0 * cold.lambdas_["tail.scale:power#wiggle"],
        "exceedance.power": 30.0 * cold.lambdas_["exceedance.power"],
    }
    warm = _quiet(splice().fit_reml, X, y, censored=censored, lambdas=starts, reml_tol=1e-8)
    np.testing.assert_allclose(_answers(warm, u), _answers(cold, u), rtol=RTOL_REML)
    assert warm.lambdas_.keys() == cold.lambdas_.keys()

    for names, match in (
        ({"tail.mean:x#wiggle": 1.0}, "tail names the tail does not have: tail.mean:x#wiggle"),
        (
            {"exceedance.bogus": 1.0},
            "exceedance names the exceedance model does not have: exceedance.bogus",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            _quiet(splice().fit_reml, X, y, censored=censored, lambdas=names)


# --------------------------------------------------------------------------- #
# Rows 14 to 16: censoring, counts and offsets
# --------------------------------------------------------------------------- #


def test_limits_below_the_threshold_censor_the_layer_body_and_refuse_a_split():
    X, y, censored, u = _book(low_limits=True)
    assert np.any(censored & (y < u))
    splice = Splice(LogNormalLS(), threshold=u, terms=["x"], method="layer")
    _quiet(splice.fit, X, y, censored=censored)
    body, tail = _hand_layer(X, y, censored, u)
    assert dict(splice.body_.coef_) == dict(body.coef_)
    assert dict(splice.tail_.coef_) == dict(tail.coef_)
    with pytest.raises(ValueError, match="tail membership is unknown.*method='layer'"):
        Splice(LogNormalLS(), threshold=u, terms=["x"]).fit(X, y, censored=censored)


@pytest.mark.parametrize("method", ["layer", "split"])
def test_counts_are_replicated_rows(method):
    X, y, censored, u = _book(n=1500)
    counts = np.random.default_rng(15).integers(0, 4, len(y))
    repeat = np.repeat(np.arange(len(y)), counts)
    counted = Splice(LogNormalLS(), threshold=u, terms=["x"], method=method)
    _quiet(counted.fit, X, y, counts.astype(float), censored=censored)
    replicated = Splice(LogNormalLS(), threshold=u, terms=["x"], method=method)
    _quiet(
        replicated.fit,
        X.iloc[repeat].reset_index(drop=True),
        y[repeat],
        censored=censored[repeat],
    )
    for piece in ("body_", "tail_"):
        np.testing.assert_allclose(
            list(getattr(counted, piece).coef_.values()),
            list(getattr(replicated, piece).coef_.values()),
            rtol=1e-8,
        )
    np.testing.assert_allclose(_answers(counted, u), _answers(replicated, u), rtol=1e-8)
    with pytest.raises(LikelihoodWeightError, match="integers"):
        counted.fit(X, y, np.full(len(y), 1.5), censored=censored)
    # A zero-count row is dropped before its values are read.
    broken = y.copy()
    broken[counts == 0] = np.nan
    dropped = Splice(LogNormalLS(), threshold=u, terms=["x"], method=method)
    _quiet(dropped.fit, X, broken, counts.astype(float), censored=censored)
    np.testing.assert_array_equal(_answers(dropped, u), _answers(counted, u))


@pytest.mark.parametrize("method", ["layer", "split"])
def test_offsets_are_read_on_each_pieces_rows(book, method):
    X, y, censored, u = book
    exceedance = {"exceedance_offset": "log_index"} if method == "split" else {}

    def splice(source, **extra):
        body, tail = LogNormalLS(), GeneralizedParetoLSS()
        return Splice(
            body,
            body.mean("x", offset=source),
            tail.scale("x", offset=source),
            tail=tail,
            threshold=u,
            method=method,
            **({"exceedance_terms": ["x"]} if method == "split" else {}),
            **extra,
        )

    columns = _quiet(splice("log_index", **exceedance).fit, X, y, censored=censored)
    large = (y > u) | censored
    bf, tf = LogNormalLS(), GeneralizedParetoLSS()
    tail = SuperLSS(tf, tf.scale("x", offset="log_index"), tf.shape(), **FREQUENCY)
    _quiet(tail.fit, X.loc[large], y[large] - u, censored=censored[large])
    assert dict(columns.tail_.coef_) == dict(tail.coef_)
    body = SuperLSS(bf, bf.mean("x", offset="log_index"), bf.scale(), **FREQUENCY)
    if method == "split":
        _quiet(body.fit, X.loc[~large], y[~large], truncation=(None, u))
        glm = SuperGLM(family="binomial", terms=["x"], **FREQUENCY)
        _quiet(glm.fit, X, large.astype(float), offset=X["log_index"].to_numpy())
        np.testing.assert_array_equal(columns.exceedance_.result.beta, glm.result.beta)
    else:
        _quiet(body.fit, X, np.minimum(y, u), censored=large)
    assert dict(columns.body_.coef_) == dict(body.coef_)

    rows = X.iloc[:5]
    array = X["log_index"].to_numpy()
    arrays = _quiet(
        splice(array, **({"exceedance_offset": array} if method == "split" else {})).fit,
        X,
        y,
        censored=censored,
    )
    new = rows["log_index"].to_numpy()
    offsets = {"body.mean": new, "tail.scale": new}
    offsets |= {"exceedance": new} if method == "split" else {}
    np.testing.assert_array_equal(
        arrays.predict_layer(rows, 0.5 * u, u, offsets=offsets),
        columns.predict_layer(rows, 0.5 * u, u),
    )
    accepted = "body.mean, body.scale, tail.scale, tail.shape" + (
        ", exceedance" if method == "split" else ""
    )
    with pytest.raises(ValueError, match=f"offsets needs tail.scale.*Accepted keys are {accepted}"):
        arrays.predict(rows, offsets={k: v for k, v in offsets.items() if k != "tail.scale"})
    with pytest.raises(ValueError, match=f"tail.mean. Accepted keys are {accepted}"):
        arrays.predict(rows, offsets={**offsets, "tail.mean": new})


# --------------------------------------------------------------------------- #
# Rows 17 to 19: a straddling layer, the far tail, and the curve
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("which", ["layer", "split", "gg_layer", "gg_split"])
def test_a_layer_straddling_the_threshold_is_body_part_plus_tail_part(book, request, which):
    _, _, _, u = book
    splice = request.getfixturevalue(which)

    def part(lo, hi):
        return np.array(
            [
                integrate.quad(
                    lambda t: splice.predict_survival(ROWS.iloc[[i]], t)[0],
                    lo,
                    hi,
                    epsabs=0,
                    epsrel=1e-13,
                )[0]
                for i in range(len(ROWS))
            ]
        )

    body_part, tail_part = part(0.5 * u, u), part(u, 1.5 * u)
    np.testing.assert_allclose(
        splice.predict_layer(ROWS, 0.5 * u, u), body_part + tail_part, rtol=1e-10
    )


@pytest.mark.parametrize("which", ["layer", "split"])
def test_far_tail_survival_is_q_times_the_tail_survival(book, layer, split, which):
    _, _, _, u = book
    splice = layer if which == "layer" else split
    scale, shape = splice.tail_.predict_parameters(ROWS).to_numpy().T
    if which == "layer":
        q = np.exp(stats.lognorm.logsf(u, *_lognormal(splice.body_)))
    else:
        q = splice.exceedance_.predict(ROWS)
    for amount in (1e3 * u, 1e8 * u):
        expected = q * np.exp(stats.genpareto.logsf(amount - u, shape, scale=scale))
        np.testing.assert_allclose(splice.predict_survival(ROWS, amount), expected, rtol=1e-12)


def _lognormal(body):
    mean, sigma = body.predict_parameters(ROWS).to_numpy().T
    return sigma, 0.0, mean * np.exp(-0.5 * sigma**2)


def test_the_layer_curve_steps_from_the_body_density_to_q_times_the_tail_density(layer, book):
    _, _, _, u = book
    row = ROWS.iloc[[1]]
    curve = layer.distribution_curve(row, kind="density", n_points=20)
    assert curve.family == "Splice(LogNormalLS, GeneralizedParetoLSS, layer)"
    assert list(curve.parameters) == [
        "body_mean",
        "body_scale",
        "exceedance",
        "tail_scale",
        "tail_shape",
    ]
    q = 1.0 - layer.body_.predict_cdf(row, u)[0]
    assert curve.parameters["exceedance"] == pytest.approx(q, rel=1e-12)
    left, right = curve.values[9], curve.values[10]
    assert curve.y[9] == curve.y[10] == u
    assert left == pytest.approx(_quiet(layer.body_.predict_pdf, row, u)[0], rel=1e-12)
    assert right == pytest.approx(q * _quiet(layer.tail_.predict_pdf, row, 0.0)[0], rel=1e-12)


def test_the_layer_density_is_the_body_density_where_its_mass_below_u_underflows():
    """At u = 1e-100 and location -198.28, F_body(u) is below float64 but f_body(u) is not."""
    rng = np.random.default_rng(5)
    u = 1e-100
    X = pd.DataFrame({"shift": np.zeros(2000)})
    y = u * np.exp(-1.0 + 0.83 * rng.standard_normal(len(X)))
    body = LogNormalLS(parametrisation="location")
    splice = Splice(body, body.location(offset="shift"), threshold=u, method="layer")
    _quiet(splice.fit, X, y)
    fitted = splice.body_.predict_parameters(X.iloc[:1]).to_numpy()[0, 0]
    row = pd.DataFrame({"shift": [-198.28 - fitted]})
    mu, sigma = splice.body_.predict_parameters(row).to_numpy()[0]
    assert splice.predict_cdf(row, u)[0] == 0.0  # the control: F_body(u) underflows
    amounts = np.array([0.5 * u, u])
    # The log-normal density in logs; SciPy's lognorm.pdf passes through a subnormal here.
    expected = np.exp(stats.norm.logpdf(np.log(amounts), mu, sigma) - np.log(amounts))
    assert np.all(expected > 1e-260)
    rows = pd.concat([row] * 2, ignore_index=True)
    np.testing.assert_allclose(_quiet(splice.predict_pdf, rows, amounts), expected, rtol=1e-12)
    curve = _quiet(splice.distribution_curve, row, kind="density", n_points=10)
    in_body = np.array(curve.piece) == "body"
    grid = curve.y[in_body]
    reference = np.exp(stats.norm.logpdf(np.log(grid), mu, sigma) - np.log(grid))
    np.testing.assert_allclose(curve.values[in_body], reference, rtol=1e-12)


@pytest.mark.parametrize("engine", ["matplotlib", "plotly"])
def test_both_renderers_draw_a_layer_splice(layer, engine):
    if engine == "matplotlib":
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure
    else:
        Figure = pytest.importorskip("plotly.graph_objects").Figure
    assert isinstance(layer.plot_distribution(ROWS.iloc[[1]], engine=engine, n_points=20), Figure)


# --------------------------------------------------------------------------- #
# Row 20: summary()
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("which", ["layer", "split"])
def test_summary_reports_the_fit_and_each_pieces_own_table(book, layer, split, which):
    X, y, censored, u = book
    splice = layer if which == "layer" else split
    report = _quiet(splice.summary)
    if which == "layer":
        is_tail = (y > u) | (censored & (y >= u))
        q = 1.0 - splice.body_.predict_cdf(X, u)
        counts = {"body": (len(y), int(np.sum(is_tail | censored)))}
        source = "q from the body, 1 - F_body(u)"
    else:
        is_tail = (y > u) | censored
        q = splice.exceedance_.predict(X)
        counts = {"body": (int(np.sum(~is_tail)), 0), "exceedance": (len(y), 0)}
        source = "q from the exceedance model"
    counts["tail"] = (int(np.sum(is_tail)), int(np.sum(censored[is_tail])))
    assert report.threshold == u and report.method == which
    assert report.family == f"Splice(LogNormalLS, GeneralizedParetoLSS, {which})"
    assert report.observed_share == pytest.approx(np.mean(is_tail), rel=1e-12)
    assert report.fitted_share == pytest.approx(np.mean(q), rel=1e-12)
    for role, (rows, censored_rows) in counts.items():
        assert report.pieces.loc[role, ["rows", "censored rows"]].tolist() == [rows, censored_rows]
        assert report.pieces.loc[role, "claims"] == rows
        assert report.pieces.loc[role, "fit"] == "fit" and report.pieces.loc[role, "converged"]
    assert report.pieces.loc["body", "terms"] == "mean: x; scale: intercept only"
    assert report.pieces.loc["tail", "terms"] == "scale: x; shape: intercept only"
    pd.testing.assert_frame_equal(report.tables["body"], _quiet(splice.body_.summary))
    pd.testing.assert_frame_equal(report.tables["tail"], _quiet(splice.tail_.summary))
    if which == "split":
        assert report.pieces.loc["exceedance", "terms"] == "x"
        assert str(report.tables["exceedance"]) == str(splice.exceedance_.summary())
    text = str(report)
    # Body and tail summaries print as full SuperLSS reports.
    assert text.count("SuperLSS Results") == 2
    assert f"Splice(LogNormalLS, GeneralizedParetoLSS, {which}) at threshold u = " in text
    observed = f"observed (Kaplan-Meier) {np.mean(is_tail):.4f}"
    assert f"{observed}, fitted mean of q {np.mean(q):.4f} ({source})" in text

    restored = pickle.loads(pickle.dumps(splice))
    with pytest.raises(RuntimeError, match="restored by pickle or joblib.*Pass X_train="):
        restored.summary()
    with pytest.raises(ValueError, match="X_train has 10 rows, and the splice was fitted on"):
        restored.summary(X_train=X.iloc[:10])
    again = _quiet(restored.summary, X_train=X)
    pd.testing.assert_frame_equal(again.pieces, report.pieces)
    for role, table in report.tables.items():
        if isinstance(table, pd.DataFrame):
            pd.testing.assert_frame_equal(again.tables[role], table)
    # A pickled SpliceSummary falls back to printing plain DataFrame tables.
    filed = str(pickle.loads(pickle.dumps(report)))
    assert "SuperLSS Results" not in filed
    assert pd.DataFrame(report.tables["body"]).to_string() in filed


def _claims_missing_above(regions):
    """Generate 900 synthetic observations where none of ``regions`` exceeds 2,000."""
    rng = np.random.default_rng(20261227)
    X = pd.DataFrame({"x": rng.uniform(size=900), "region": rng.choice(["a", "b", "c"], 900)})
    large = ~X["region"].isin(regions).to_numpy() & (rng.uniform(size=900) < 0.35)
    small = np.minimum(rng.gamma(2.0, 500.0, 900), 1999.0)
    return X, np.where(large, 2000.0 + 1500.0 * rng.pareto(3.0, 900), small)


def _crossed(method, *declared, **settings):
    x, region = term("x", Numeric()), cat("region")
    terms = [x, region, interaction(x, region)]
    return Splice(GammaLS(), *declared, threshold=2000.0, terms=terms, method=method, **settings)


@pytest.mark.parametrize("method", ["layer", "split"])
def test_a_trained_level_with_no_large_claim_reads_the_tails_reference_level(method):
    """A trained level absent above the threshold uses the tail's reference level and warns at fit time.

    If this fails, predicting or scoring a trained level with no tail rows breaks or diverges from
    a category-typed column, or an unseen level is silently accepted instead of raising. Mutation
    check: on ``617a73092`` ``predict`` rejects region ``'c'``.
    """
    X, y = _claims_missing_above(["c"])
    splice = _crossed(method)
    with pytest.warns(UserWarning, match=r"tail \(scale\): column 'region' .*\['c'\].* 'b'"):
        splice.fit(X, y)
    named = X.astype({"region": "category"})
    reference = _quiet(_crossed(method).fit, named, y)
    for made in (splice, pickle.loads(pickle.dumps(splice))):
        np.testing.assert_array_equal(_quiet(made.predict, X), _quiet(reference.predict, named))
        expected = _quiet(reference.scores, named, y)
        pd.testing.assert_frame_equal(_quiet(made.scores, X, y), expected)
    tail = splice.tail_.predict_parameters(ROWS.assign(x=0.5))
    assert tail.iloc[2].tolist() == tail.iloc[1].tolist() != tail.iloc[0].tolist()
    with pytest.raises(ValueError, match=r"unseen categorical levels.*\['d'\]"):
        splice.predict(ROWS.assign(region="d"))


@pytest.mark.parametrize("method", ["layer", "split"])
def test_a_factor_with_one_level_above_the_threshold_is_left_out_of_the_tail(method):
    """A factor with one level above the threshold is omitted from the tail with its interactions.

    If this fails, fitting stops when every large observation sits in one level, or refitting the
    same splice on richer data fails to restore the omitted terms. Mutation check: on ``617a73092``
    fitting raises ``"Categorical needs >= 2 levels, got 1"``.
    """
    X, y = _claims_missing_above(["b", "c"])
    splice, tail = _crossed(method), GeneralizedParetoLSS()
    with pytest.warns(
        UserWarning, match=r"tail \(scale\): column 'region' .*'a'.* region, x:region"
    ):
        splice.fit(X, y)
    without = _quiet(_crossed(method, tail.scale(term("x", Numeric())), tail=tail).fit, X, y)
    np.testing.assert_array_equal(_quiet(splice.predict, X), _quiet(without.predict, X))
    every = _claims_missing_above([])
    np.testing.assert_array_equal(
        _quiet(splice.fit, *every).predict(ROWS), _quiet(_crossed(method).fit, *every).predict(ROWS)
    )


@pytest.mark.parametrize("kind", ["blank", "curve"])
@pytest.mark.parametrize("method", ["layer", "split"])
def test_a_tail_says_when_it_no_longer_reads_the_column_of_a_factor_it_leaves_out(method, kind):
    """Omitting a single-level factor works with body-only blanks and reports whether the column stays read.

    If this fails, fitting stops when only blanks appear in another level below the threshold, or
    the omission warning falsely claims the column is unread beside a per-level smooth. Mutation
    check: on ``617a73092`` both cases stop; on ``de19179d2`` the blank case stops.
    """
    X, y = _claims_missing_above(["b"])
    curves = interaction(FactorSmooth("x", group="region", basis="fs"))
    other = None if kind == "blank" else "b"
    X["region"] = X["region"].map({"a": "a", "b": other, "c": "a"})
    region = cat("region", missing="level" if kind == "blank" else "error")
    rest, tail = [] if kind == "blank" else [curves], GeneralizedParetoLSS()

    def fitted(*terms):
        declared = tail.scale(*terms)
        splice = Splice(GammaLS(), declared, tail=tail, threshold=2000.0, method=method)
        return splice.fit_reml(X, y)

    with pytest.warns(UserWarning, match=r"only one level \('a'\)") as said:
        splice = fitted(region, *rest)
    text = next(str(w.message) for w in said if "only one level" in str(w.message))
    assert ("does not read this column" in text) == (kind == "blank")
    np.testing.assert_array_equal(splice.predict(X), _quiet(fitted, *rest).predict(X))


@pytest.mark.parametrize("grouped, dates", [("effect", False), ("curve", False), ("curve", True)])
def test_a_trained_group_with_no_large_claim_reads_the_tails_population_value(grouped, dates):
    """Random effects and factor smooths score absent trained levels at the tail's population value.

    If this fails, predicting a trained group that has no tail rows raises an unseen-level error,
    or a level absent from all training rows is accepted instead of raising. Mutation check: on
    ``617a73092`` ``predict`` rejects region ``'c'``.
    """
    X, y = _claims_missing_above(["c"])
    new = pd.Timestamp("2023-01-01") if dates else "d"
    if dates:
        years = X["region"].map({"a": "2020", "b": "2021", "c": "2022"})
        X["region"] = pd.to_datetime(years).astype("datetime64[ns]")

    def fitted(unseen):
        curve = FactorSmooth("x", group="region", basis="sz", unseen=unseen)
        terms = (
            [re("region", unseen=unseen)] if grouped == "effect" else [s("x"), interaction(curve)]
        )
        return _quiet(Splice(GammaLS(), threshold=2000.0, terms=terms).fit_reml, X, y)

    splice = fitted("error")
    np.testing.assert_array_equal(
        _quiet(splice.predict, X), _quiet(fitted("population").predict, X)
    )
    with pytest.raises(ValueError, match=r"unseen .* levels: \[(datetime.*2023.*|'d')\]"):
        splice.predict(ROWS.assign(region=new))


_BLANKS_AND_C = collapse_levels(list("abc") + ["(missing)"], groups={"other": ["c", "(missing)"]})
_NUMBERED = collapse_levels(list("123"), groups={"one": ["1"], "two": ["2"]})
_CURVE, _PAIR, _FIRST = s("x", kind="ps", k=6), cat("region"), cat("region", base="first")
_RULE = superglm.Constraint.fit.increasing_differences
_ORDERED = OrderedCategorical(order=["a", "b", "c"], basis=Spline(kind="ps", k=5))


@pytest.mark.parametrize("method", ["layer", "split"])
@pytest.mark.parametrize(
    "absent, codes, terms",
    [
        pytest.param("a", "acb", [_CURVE, _FIRST, interaction(_CURVE, _FIRST)], id="first"),
        pytest.param(
            "a",
            "abc",
            [_CURVE, _PAIR, interaction(_CURVE, _PAIR, constraint=_RULE)],
            id="rule on two levels",
        ),
        pytest.param(
            "a",
            ["a", "b", None],
            [cat("region", grouping=_BLANKS_AND_C, missing="level")],
            id="blanks in a group",
        ),
        pytest.param(
            "a",
            ["a", "b", None],
            [cat("region", grouping=_BLANKS_AND_C, missing="average")],
            id="averaged blanks in a group",
        ),
        pytest.param(
            "a",
            [1.0, 2.0, 3.0],
            [cat("region", grouping=_NUMBERED, missing="level")],
            id="numbers as floats",
        ),
        pytest.param(
            "a",
            "abc",
            [cat("region", levels=["c", "b"], unseen="base")],
            id="declared levels",
        ),
        pytest.param(
            "ab",
            "abc",
            [term("region", _ORDERED)],
            id="one level on a curve",
        ),
    ],
)
def test_a_tail_is_the_fit_of_its_own_rows_alone(method, absent, codes, terms):
    """A splice tail matches fitting the same tail alone on its rows across term declarations.

    If this fails, a level present only in the body stops the tail fit or moves its fitted values,
    standard errors or smoothing parameters. Mutation check: on ``de19179d2`` every case fails; on
    ``617a73092`` all but the last two fail when ``predict`` rejects region ``'a'``.
    """
    X, y = _claims_missing_above(list(absent))
    X["region"] = X["region"].map(dict(zip("abc", codes, strict=True)))
    large, tail = y > 2000.0, GeneralizedParetoLSS()
    splice = Splice(GammaLS(), tail.scale(*terms), tail=tail, threshold=2000.0, method=method)
    alone = SuperLSS(tail, tail.scale(*terms), **FREQUENCY)
    _quiet(splice.fit_reml, X, y)
    _quiet(alone.fit_reml, X[large], y[large] - 2000.0)
    for ours, theirs in zip(
        *(_quiet(m.predict_link, X[large], se_fit=True) for m in (splice.tail_, alone)), strict=True
    ):
        np.testing.assert_array_equal(ours, theirs)
    assert splice.tail_.smoothing_parameters_ == alone.smoothing_parameters_
    assert np.isfinite(_quiet(splice.predict, X)).all()


@pytest.mark.parametrize("method", ["layer", "split"])
def test_a_named_reference_level_with_no_large_claim_falls_back(method):
    """A named ``base=`` absent from the tail falls back to the tail's default reference level and warns.

    If this fails, naming a body-only reference level stops the splice fit or diverges from
    leaving ``base=`` unset, or a base absent from all training rows is accepted instead of
    raising. Mutation check: on ``617a73092`` the fit stops with ``"Base 'a' not found in levels"``.
    """
    X, y = _claims_missing_above(["a"])

    def fitted(**base):
        region = cat("region", **base)
        terms = [_CURVE, region, interaction(_CURVE, region)]
        tail = GeneralizedParetoLSS()
        splice = Splice(GammaLS(), tail.scale(*terms), tail=tail, threshold=2000.0, method=method)
        return splice.fit_reml(X, y)

    with pytest.warns(UserWarning, match=r"levels \['a'\]\. They use the tail's reference level"):
        splice = fitted(base="a")
    np.testing.assert_array_equal(splice.predict(X), _quiet(fitted).predict(X))
    with pytest.raises(ValueError, match="Base 'd' not found"):
        fitted(base="d")


@pytest.mark.pins_behaviour
def test_the_declared_levels_of_a_tail_term_stand():
    """Pin that a tail term's explicit ``levels=`` declaration keeps its levels and their order.

    If this fails, fitting a splice widens a user-declared ``levels=`` list with body-only levels
    or reorders the declared levels.
    """
    X, y = _claims_missing_above(["a"])
    tail = GeneralizedParetoLSS()
    region = cat("region", levels=["c", "b"])
    splice = _quiet(Splice(GammaLS(), tail.scale(region), tail=tail, threshold=2000.0).fit, X, y)
    with pytest.raises(ValueError, match=r"unseen categorical levels.*\['a'\]"):
        splice.predict(X)
    (scale, _) = splice.tail_._require_fitted().compiled_predictors
    assert scale.compiled.specs["region"]._levels == ["c", "b"]


@pytest.mark.parametrize("dtype", ["object", "category"])
def test_a_level_a_tails_grouping_leaves_out_is_named_at_the_fit(dtype):
    """Fitting a splice warns with the column and level when a tail grouping leaves out a body-only level, and prediction refuses that level."""
    X, y = _claims_missing_above(["a"])
    tail, named = GeneralizedParetoLSS(), X.astype({"region": dtype})
    region = cat("region", grouping=collapse_levels(["b", "c"], groups={"one": ["c"]}))
    splice = Splice(GammaLS(), tail.scale(region), tail=tail, threshold=2000.0)
    with pytest.warns(
        UserWarning, match=r"tail \(scale\): .*'region' has levels \['a'\].*grouping"
    ):
        splice.fit(named, y)
    assert np.isfinite(splice.predict(named[X["region"] != "a"])).all()
    with pytest.raises(ValueError, match=r"unseen categorical levels.*\['a'\]"):
        splice.predict(named)


@pytest.mark.parametrize("uncovered", ["one", "every row"])
def test_a_raw_level_named_like_a_group_and_a_tail_of_uncovered_rows_are_named(uncovered):
    """A raw level sharing a group's name and a tail containing only an uncovered level are both named in the splice fit warning."""
    if uncovered == "one":
        X, y = _claims_missing_above(["a"])
        X, match = X.replace({"region": {"a": "one"}}), r"has levels \['one'\].*grouping"
    else:
        X, y = _claims_missing_above(["b", "c"])
        match = r"only one level \('a'\).*grouping does not cover \['a'\]"
    tail = GeneralizedParetoLSS()
    region = cat("region", grouping=collapse_levels(["b", "c", "d"], groups={"one": ["c", "d"]}))
    with pytest.warns(UserWarning, match=match):
        Splice(GammaLS(), tail.scale(region), tail=tail, threshold=2000.0).fit(X, y)


@pytest.mark.parametrize("elsewhere", [True, False])
@pytest.mark.parametrize("method", ["layer", "split"])
def test_a_tail_lowers_a_polynomial_its_levels_cannot_identify(method, elsewhere):
    """An ordered polynomial whose degree exceeds what the tail's observed curve levels can identify is lowered with a warning and matches a plain factor on those levels."""
    X, y = _claims_missing_above(["c"])
    if not elsewhere:
        X, y = X[X["region"] != "c"], y[X["region"] != "c"]

    def fitted(spec):
        return Splice(GammaLS(), threshold=2000.0, terms=[spec], method=method).fit(X, y)

    ordered = OrderedCategorical(order=["a", "b", "c"], basis=Polynomial(degree=2))
    with pytest.warns(
        UserWarning, match=r"'region' has rows for 2 curve levels.*Polynomial\(degree=1\)"
    ):
        lowered = fitted(term("region", ordered))
    free = _quiet(fitted, cat("region"))
    met = ROWS[:2]
    np.testing.assert_allclose(lowered.predict(met), free.predict(met), rtol=1e-6)
    assert np.isfinite(lowered.predict(ROWS)).all()


def _crossed_tail(**region):
    """A splice whose tail scale has a curve of ``x`` for each region but the reference."""
    tail, x, by = GeneralizedParetoLSS(), s("x", kind="cr", k=5), cat("region", **region)
    scale = tail.scale(x, by, interaction(x, by))
    return Splice(GammaLS(), scale, tail=tail, threshold=2000.0)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("fit", ["fit", "fit_reml"])
def test_held_strengths_do_not_move_a_reference_level_the_caller_named(fit):
    """Pins that an explicit observed base level stands and incompatible held smoothing strengths fitted against another base are refused."""
    X, y = _claims_missing_above(["c"])
    held = {"tail.scale:x#wiggle": 2.0, "tail.scale:x:region[b]#wiggle": 6.0}
    with pytest.raises(ValueError, match=r"names the tail does not have: .*\[b\]#wiggle"):
        _quiet(getattr(_crossed_tail(base="b"), fit), X, y, lambdas=held)


def test_held_strengths_whose_reference_level_has_no_large_claim_take_another():
    """When the reference level implied by held smoothing strengths has no tail rows, the most common tail level becomes the reference and its strength is dropped, while truly unknown names are still refused."""
    X, y = _claims_missing_above(["a"])
    X["region"] = np.where((X["region"] == "b") & (X["x"] < 0.7) & (y > 2000.0), "c", X["region"])
    held = {f"tail.scale:x{at}#wiggle": 3.0 for at in ("", ":region[b]", ":region[c]")}
    splice = _quiet(_crossed_tail(base="a").fit, X, y, lambdas=held)
    assert "tail.scale:x:region[c]#wiggle" not in splice.lambdas_
    by_hand = _quiet(_crossed_tail(base="c").fit, X, y, lambdas=splice.lambdas_)
    np.testing.assert_array_equal(_quiet(splice.predict, X), _quiet(by_hand.predict, X))
    with pytest.raises(ValueError, match=r"names the tail does not have: .*\[z\]#wiggle"):
        _quiet(splice.fit, X, y, lambdas={**held, "tail.scale:x:region[z]#wiggle": 1.0})


def test_an_ordered_level_with_no_large_claim_is_named_and_read_on_the_tails_curve():
    """An ordered factor warns when a trained level has no tail rows and follows the tail's fitted curve.

    If this fails, an ordered level extrapolated along a polynomial tail receives no fit warning
    or leaves the fitted curve. Mutation check: ``617a73092`` gives the same prediction silently.
    """
    region = term("region", OrderedCategorical(order=["a", "b", "c"], basis=Polynomial(degree=1)))
    splice = Splice(GammaLS(), threshold=2000.0, terms=[region])
    with pytest.warns(UserWarning, match=r"tail \(scale\): column 'region' .*\['c'\].* place on"):
        splice.fit(*_claims_missing_above(["c"]))
    a, b, c = np.log(splice.tail_.predict_parameters(ROWS)["scale"])
    assert c - b == pytest.approx(b - a, rel=1e-9)


def test_the_observed_share_is_kaplan_meier_under_limits_below_u():
    """A correct body with limits at u/2 on 30% of rows: observed and fitted shares agree.

    Counting the capped claims as below ``u`` read 0.069 here against a true and fitted
    0.100. The Kaplan-Meier standard error is 0.0024 (Greenwood), so the tolerance of
    0.01 is about four of them.
    """
    rng = np.random.default_rng(7)
    n = 20_000
    X = pd.DataFrame({"x": rng.uniform(size=n)})
    loss = np.exp(7 + 0.4 * X["x"].to_numpy() + rng.standard_normal(n))
    u = float(np.quantile(loss, 0.9))
    limit = np.where(rng.uniform(size=n) < 0.3, 0.5 * u, np.inf)
    y, censored = np.minimum(loss, limit), loss > limit
    layer = Splice(LogNormalLS(), threshold=u, terms=["x"], method="layer")
    report = _quiet(_quiet(layer.fit, X, y, censored=censored).summary)
    assert report.observed_share == pytest.approx(np.mean(loss > u), abs=0.01)
    assert report.observed_share == pytest.approx(report.fitted_share, abs=0.01)
    # The product limit by hand: deaths over the claims at risk at each complete loss.
    complete = np.sort(y[~censored & (y <= u)])
    times, deaths = np.unique(complete, return_counts=True)
    at_risk = n - np.searchsorted(np.sort(y), times, side="left")
    assert report.observed_share == pytest.approx(np.prod(1 - deaths / at_risk), rel=1e-12)
    # Counts are claims: a count of 2 is the row twice.
    counts = rng.integers(1, 4, n)
    counted = Splice(LogNormalLS(), threshold=u, terms=["x"], method="layer")
    _quiet(counted.fit, X, y, counts, censored=censored)
    repeated = Splice(LogNormalLS(), threshold=u, terms=["x"], method="layer")
    rows = np.repeat(np.arange(n), counts)
    _quiet(repeated.fit, X.iloc[rows], y[rows], censored=censored[rows])
    assert _quiet(counted.summary).observed_share == pytest.approx(
        _quiet(repeated.summary).observed_share, rel=1e-12
    )
    # With no limit below u, as the split method requires, it is the plain share.
    high = np.where(censored, u, y)
    split = Splice(LogNormalLS(), threshold=u, terms=["x"])
    _quiet(split.fit, X, high, counts, censored=censored)
    plain = counts[(high > u) | censored].sum() / counts.sum()
    assert _quiet(split.summary).observed_share == pytest.approx(plain, rel=1e-12)


def test_a_restored_splice_reads_each_pieces_rows_from_x_train(book):
    """A smooth term's statistic reads its piece's rows, so the rows must be that piece's."""
    X, y, censored, u = book
    splice = _quiet(
        Splice(LogNormalLS(), threshold=u, terms=[s("x", k=5)]).fit_reml, X, y, censored=censored
    )
    report = _quiet(splice.summary)
    again = _quiet(pickle.loads(pickle.dumps(splice)).summary, X_train=X)
    for role in ("body", "tail"):
        pd.testing.assert_frame_equal(again.tables[role], report.tables[role], rtol=1e-10)


def test_summary_reports_an_unfinished_smoothing_search_as_not_converged(book):
    """Each piece's column reads as that piece's own summary, smoothing search included."""
    X, y, censored, u = book
    terms = [s("x", k=6)]
    splice = Splice(LogNormalLS(), threshold=u, terms=terms, exceedance_terms=terms)
    _quiet(splice.fit_reml, X, y, censored=censored, max_reml_iter=1)
    converged = _quiet(splice.summary).pieces["converged"].to_dict()
    assert converged == {"body": False, "tail": False, "exceedance": False}
    # Every piece's public ``converged`` flag includes its smoothing search.
    for piece in (splice.body_, splice.tail_):
        assert piece.smoothing_convergence_reason_ == "max_iterations"
        assert not piece.result_.converged
    assert not splice.exceedance_.result.converged
    assert "False (" in str(splice.exceedance_.summary())
    finished = _quiet(
        Splice(LogNormalLS(), threshold=u, terms=terms).fit_reml, X, y, censored=censored
    )
    assert _quiet(finished.summary).pieces["converged"].all()


def test_summary_names_a_piece_fitted_with_intercepts_only(book):
    """Overrides with no ``terms=`` leave the exceedance and the tail intercept-only."""
    X, y, censored, u = book
    body = LogNormalLS()
    splice = _quiet(Splice(body, body.mean("x"), threshold=u).fit, X, y, censored=censored)
    report = _quiet(splice.summary)
    assert report.pieces["terms"].to_dict() == {
        "body": "mean: x; scale: intercept only",
        "tail": "intercept only",
        "exceedance": "intercept only",
    }


# --------------------------------------------------------------------------- #
# Row 21: refusals say what is wrong, where, and what to do
# --------------------------------------------------------------------------- #


def test_refusals_read_as_sentences(book):
    X, y, censored, u = book
    with pytest.raises(
        TypeError,
        match=r"GammaLS, LogNormalLS or GeneralizedGammaLSS body family.*got GaussianLS\.",
    ):
        Splice(GaussianLS(), threshold=u)
    location = GeneralizedGammaLSS(parametrisation="location")
    mean_form = r"GeneralizedGammaLSS body in its mean parametrisation only: in the location form "
    mean_form += r"the mean may not exist.*Use GeneralizedGammaLSS\(\), the mean form\."
    with pytest.raises(ValueError, match=mean_form):
        Splice(location, threshold=u)
    declarations = (location.location(), location.scale(), location.shape())
    with pytest.raises(ValueError, match=mean_form):
        Splice.from_models(
            body=SuperLSS(location, *declarations),
            tail=_lss(GeneralizedParetoLSS()),
            threshold=u,
            method="layer",
        )
    with pytest.raises(TypeError, match=r"tail must be a GeneralizedParetoLSS.*Leave tail= unset"):
        Splice(LogNormalLS(), threshold=u, tail=GammaLS())
    with pytest.raises(ValueError, match=r"method must be 'split' or 'layer'; got 'both'\."):
        Splice(LogNormalLS(), threshold=u, method="both")
    for bad in (0.0, -1.0, np.inf, np.nan, "u", True):
        with pytest.raises(ValueError, match=r"threshold must be a finite positive amount; got"):
            Splice(LogNormalLS(), threshold=bad)
    with pytest.raises(TypeError, match=r"from_models takes body=SuperLSS"):
        Splice.from_models(body=LogNormalLS(), tail=_lss(GeneralizedParetoLSS()), threshold=u)
    with pytest.raises(TypeError, match=r"split method takes exceedance=SuperGLM.*method='layer'"):
        Splice.from_models(body=_lss(LogNormalLS()), tail=_lss(GeneralizedParetoLSS()), threshold=u)
    low = censored.copy()
    low[np.flatnonzero(y < u)[:2]] = True
    with pytest.raises(
        ValueError,
        match=r"Rows \[\d+, \d+\] are censored at a limit below the threshold .* "
        r"Fit with method='layer'",
    ):
        Splice(LogNormalLS(), threshold=u).fit(X, y, censored=low)
