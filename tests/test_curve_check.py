"""Tests for ``SuperGLM.curve_check`` and ``SuperLSS.curve_check``.

Verifies reported savings, standard errors, remedies and caveats against refits
on synthetic data with known true means, linear smoother matrices and external
reference refits.
"""

from __future__ import annotations

import json
import pickle
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import gamma, nbinom, norm, poisson
from sklearn.model_selection import KFold

import superglm as sg
from superglm import (
    Categorical,
    Constraint,
    FactorSmooth,
    GammaLS,
    GaussianLS,
    LambdaPolicy,
    LogNormalLS,
    NegativeBinomialLS,
    OrderedCategorical,
    PolynomialRange,
    RandomEffect,
    Spline,
    SuperGLM,
    SuperLSS,
    _blas_threads,
    curve_diagnostics,
)
from superglm._group_matrix._group_matrix_bins import discretize_positive_support, one_value_a_bin
from superglm._group_matrix._group_matrix_discretized import DiscretizedSCOPGroupMatrix
from superglm.editor import edit
from superglm.model import reml_execute
from superglm.sklearn import SuperGLMClassifier, SuperGLMRegressor
from superglm.solvers import constrained_qp

INCREASING = Constraint.fit.increasing


def _ages(seed, n, log_rate):
    """Simulate Poisson counts over integer ages 18 to 85 with a uniform covariate and true means."""
    rng = np.random.default_rng(seed)
    age = np.clip(np.round(rng.normal(45, 14, n)), 18, 85)
    X = pd.DataFrame({"age": age, "z": rng.random(n)})
    mean = np.exp(-1.5 + log_rate(age) + 0.4 * X["z"].to_numpy())
    return X, rng.poisson(mean).astype(float), mean


def _wave(age):
    return 0.35 * np.sin(2 * np.pi * age / 11)


def _fit(X, y, *, discrete=True, **features):
    model = SuperGLM(family="poisson", features={"z": Spline(k=10)} | features, discrete=discrete)
    return model.fit_reml(X, y)


def _row(table, term):
    return table.set_index("term").loc[term]


def _saved(mean, small, big):
    """Return the Poisson deviance ``big`` saves over ``small`` on fresh rows with true mean ``mean``."""
    return 2.0 * float(np.sum(mean * np.log(big / small) - (big - small)))


def _held_off(row, X, term):
    """Build the text column and ``OrderedCategorical`` spec implied by a ``specials=`` entry in ``row["try"]``."""
    text = X[term].map("{:.10g}".format)
    values = {value: float(value) for value in pd.unique(text)}
    spec = eval(
        f"OrderedCategorical(values=values, basis=Spline(k=10), {row['try']})", globals(), locals()
    )
    return X.assign(**{term: text}), spec


# ── Saving and standard-error estimates ───────────────────────────


@pytest.mark.parametrize("rule", [None, INCREASING], ids=["free", "under a rule"])
def test_a_size_is_priced_as_two_linear_smoothers_are(rule):
    """A user checking a Gaussian curve (free or monotone) would see wrong ``saves`` or ``saves_se`` if the formula disagreed with finite-difference smoother matrices.

    Compares against ``|r1|^2 - |r2|^2 - 2 [tr(H2 diag r2^2) - tr(H1 diag r1^2)]``
    (intercept omitted) and ``se^2 = 4 [d' O d + tr((D O)^2)]`` with ``D = H2 - H1``
    and ``O = diag r2^2``, using a small step under a shape rule to stay on the active face.
    """
    rng = np.random.default_rng(0)
    x = np.repeat(np.arange(30.0), 20)
    y = 0.1 * x + np.sin(x / 1.5) + rng.normal(0.0, np.where(x < 15, 0.3, 0.8))
    X, ages = pd.DataFrame({"x": x}), pd.DataFrame({"x": np.arange(30.0)})
    little = 1.0 if rule is None else 1e-3

    def model(k, response):
        features = {"x": Spline(k=k, constraint=rule)}
        made = SuperGLM(
            family="gaussian", features=features, spline_penalty=0.5, selection_penalty=0
        )
        return made.fit(X, response)

    def smoother(k):
        curve = model(k, y).predict(ages)
        one_row = [y + little * (np.arange(len(y)) == 20 * age) for age in range(30)]
        H = np.column_stack([(model(k, moved).predict(ages) - curve) / little for moved in one_row])
        return curve, H - 1 / len(y), np.bincount(x.astype(int), (y - curve[x.astype(int)]) ** 2)

    (f1, H1, r1), (f2, H2, r2) = smoother(8), smoother(20)
    noise = np.diag(H2) @ r2 - np.diag(H1) @ r1
    D = (H2 - H1) * r2
    row = model(8, y).curve_check(k=20).iloc[0]
    assert row["try"] == "Spline(k=20)"
    near = 1e-6 if rule is None else 1e-3
    assert row["saves"] == pytest.approx(r1.sum() - r2.sum() - 2 * noise, rel=near)
    variance = 4 * (r2 @ (f2 - f1) ** 2 + np.sum(D * D.T))
    assert row["saves_se"] == pytest.approx(np.sqrt(variance), rel=near)


def _by_formula(n, *parameters, law=poisson):
    """Generate deterministic quantiles from ``law`` at quasi-uniform probabilities."""
    return law.ppf((0.5 + np.arange(n) * 0.7548776662466927) % 1, *parameters)


def test_where_reml_has_two_minima_the_one_a_refit_stops_in_is_read():
    """Read the stiff minimum's saving for a wavy Poisson curve where a second search wins.

    A refit at k=28 runs a second search and ends in the stiff minimum (0.29 lower in REML
    criterion), so curve_check() reports its saving rather than the wavy minimum's 36.

    Reference: mgcv 1.9-5 REML started from the stiff side drops AIC by 0.3284 from k=10 to k=28.
    """
    x = (np.arange(2_000) + 0.5) / 2_000
    y = _by_formula(2_000, np.exp(0.4 + 0.5 * np.sin(3 * x) + 0.18 * np.sin(14 * np.pi * x)))
    model = SuperGLM(family="poisson", features={"x": Spline(k=10)})
    row = model.fit_reml(pd.DataFrame({"x": x}), y).curve_check(k=28).iloc[0]
    assert y.sum() == 4_235
    assert row["saves"] == pytest.approx(0.3284, abs=row["saves_se"] / 4) and row["saves_se"] < 1


@pytest.mark.filterwarnings("ignore::superglm.ExperimentalWarning")
def test_each_class_is_read_in_the_minimum_its_own_refit_stops_in():
    """A user checking SuperGLM, SuperLSS, NegativeBinomialLS or fit_ncv under bimodal smoothing would see a saving that disagrees with their own refit.

    Compares against each refit's change in ``-2 * log_likelihood + 2 * effective_df``.
    """
    x = (np.arange(2_000) + 0.5) / 2_000
    slow, waves = 0.4 + 0.5 * np.sin(3 * x), np.sin(14 * np.pi * x)
    X, y = pd.DataFrame({"x": x}), _by_formula(2_000, slow + 0.26 * waves, law=norm)
    share = 4 / (4 + np.exp(slow + 0.22 * waves))
    claims = _by_formula(2_000, 4, share, law=nbinom)
    # fit_ncv's lower minimum is the smoother curve at wave 0.14 and the wigglier one at 0.18.
    weak, strong = (_by_formula(2_000, slow + wave * waves, law=norm) for wave in (0.14, 0.18))

    def glm(k):
        model = SuperGLM(family="gaussian", features={"x": Spline(k=k)}).fit_reml(X, y)
        return model, -model.result.deviance, model.result.effective_df

    def lss(k):
        law = GaussianLS()
        model = SuperLSS(law, law.location(sg.s("x", k=k)), law.scale(), discrete=True)
        fitted = model.fit_reml(X, y)
        fits = 2 * float(np.sum(np.log(fitted.predict_pdf(X, y))))
        return fitted, fits, fitted.result_.total_effective_df

    def counts(k):
        law = NegativeBinomialLS()
        model = SuperLSS(law, law.mean(sg.s("x", k=k)), law.theta(), discrete=True)
        fitted = model.fit_reml(X, claims)
        mean, size = fitted.predict_parameters(X)[["mean", "theta"]].to_numpy().T
        fits = 2 * float(np.sum(nbinom.logpmf(claims, size, size / (size + mean))))
        return fitted, fits, fitted.result_.total_effective_df

    def held_out(k, response=weak):
        model = SuperGLM(family="gaussian", features={"x": Spline(k=k)}).fit_ncv(X, response)
        return model, -model.result.deviance, model.result.effective_df

    def held_out_strong(k):
        return held_out(k, strong)

    ways = ((glm, False), (lss, False), (counts, True), (held_out, False), (held_out_strong, True))
    for fit, wavy in ways:
        (model, before, small), (_, after, big) = fit(10), fit(28)
        row = model.curve_check(k=28).iloc[0]
        assert (big > 15) is wavy
        judged = after - before - 2 * (big - small)
        assert row["saves"] == pytest.approx(judged, abs=0.1 + row["saves_se"] / 4)


def _saves_what_its_refit_saves(fit, wavy):
    """Assert that ``curve_check(k=28)`` matches the ``k=28`` refit's saving and regime."""
    (model, before, small), (_, after, big) = fit(10), fit(28)
    row = model.curve_check(k=28).iloc[0]
    assert (big > 15) is wavy
    judged = after - before - 2 * (big - small)
    assert row["saves"] == pytest.approx(judged, abs=0.1 + row["saves_se"] / 4)


@pytest.mark.filterwarnings("ignore::superglm.ExperimentalWarning")
@pytest.mark.parametrize(
    ("wave", "start", "cut", "wavy"),
    [
        (0.3, {"initial_lambda": 0.1}, False, True),
        (0.3, {"lambdas": {"location:x#wiggle": 0.1}}, False, True),
        pytest.param(
            0.26, {"initial_lambda": 100.0}, False, False, marks=pytest.mark.pins_behaviour
        ),
        pytest.param(
            0.3,
            {"initial_lambda": 0.1, "lambdas": {"location:x#wiggle": 1e3}},
            False,
            False,
            marks=pytest.mark.pins_behaviour,
        ),
        (0.26, {}, True, False),
        pytest.param(0.26, {"initial_lambda": 0.1}, True, True, marks=pytest.mark.pins_behaviour),
    ],
    ids=[
        "common start",
        "own start",
        "start beside a maximum",
        "own over common",
        "cut at a limit",
        "cut, from one side",
    ],
)
def test_a_superlss_curve_is_read_where_its_refit_ends(wave, start, cut, wavy):
    """Check ``SuperLSS.curve_check`` against refits under caller starts and right censoring.

    Cases marked ``pins_behaviour`` are controls: ``start beside a maximum`` pins that a caller
    start stays on its own side of a local maximum, ``own over common`` pins that ``lambdas``
    takes precedence over ``initial_lambda``, and ``cut, from one side`` pins that censored fits
    with a caller start run one search rather than two.
    """
    x = (np.arange(2_000) + 0.5) / 2_000
    y = _by_formula(2_000, 0.4 + 0.5 * np.sin(3 * x) + wave * np.sin(14 * np.pi * x), law=norm)
    X, limit = pd.DataFrame({"x": x}), np.quantile(y, 0.9) if cut else np.inf
    rows = {"censored": y > limit} if cut else {}

    def fit(k):
        law = GaussianLS()
        model = SuperLSS(law, law.location(sg.s("x", k=k)), law.scale(), discrete=True)
        fitted = model.fit_reml(X, np.minimum(y, limit), **rows, **start)
        density = np.log(fitted.predict_pdf(X, np.minimum(y, limit)))
        beyond = np.log1p(-fitted.predict_cdf(X, np.full(2_000, limit))) if cut else density
        fits = 2 * float(np.sum(np.where(y > limit, beyond, density)))
        return fitted, fits, fitted.result_.total_effective_df

    _saves_what_its_refit_saves(fit, wavy)


@pytest.mark.parametrize("tied", [False, True], ids=["alone", "with an interaction"])
def test_a_refit_too_wide_for_a_second_search_is_read_where_its_one_search_ends(monkeypatch, tied):
    """Check that ``SuperGLM.curve_check`` decides the second search from the refit's width."""
    x = (np.arange(2_000) + 0.5) / 2_000
    y = _by_formula(2_000, 0.4 + 0.5 * np.sin(3 * x) + 0.26 * np.sin(14 * np.pi * x), law=norm)
    X = pd.DataFrame({"x": x, "z": np.random.default_rng(970).uniform(size=2_000)})
    beside = [sg.s("z", k=5), sg.ti("x", "z")] if tied else []

    def fit(k):
        model = SuperGLM(family="gaussian", terms=[sg.s("x", k=k), *beside]).fit_reml(X, y)
        return model, -model.result.deviance, model.result.effective_df

    widths = [fit(k)[0]._dm.p for k in (10, 28)]
    # With the interaction, the curve's own 18 extra coefficients still fit under the limit,
    # so only the interaction's growth pushes the refit past it.
    monkeypatch.setattr(reml_execute, "_SECOND_SEARCH_MAX_COEFFICIENTS", widths[0] + 18 * tied)
    _saves_what_its_refit_saves(fit, True)


@pytest.mark.parametrize(
    ("method", "start", "wavy"),
    [
        ("fit_reml", 0.1, True),
        pytest.param("fit_reml", 1e3, False, marks=pytest.mark.pins_behaviour),
        ("fit_ncv", 1e3, False),
    ],
)
def test_a_named_start_leaves_a_refit_one_search(method, start, wavy):
    """Check that ``lambda2_init`` starts select the refit's single-search minimum.

    The ``pins_behaviour`` control pins that a stiff ``lambda2_init`` start in ``fit_reml``
    reaches the smooth minimum.
    """
    x = (np.arange(2_000) + 0.5) / 2_000
    y = _by_formula(2_000, 0.4 + 0.5 * np.sin(3 * x) + 0.26 * np.sin(14 * np.pi * x), law=norm)
    X = pd.DataFrame({"x": x})

    def fit(k):
        model = SuperGLM(family="gaussian", terms=[sg.s("x", k=k)])
        getattr(model, method)(X, y, lambda2_init={"x": start})
        return model, -model.result.deviance, model.result.effective_df

    _saves_what_its_refit_saves(fit, wavy)


@pytest.mark.pins_behaviour
def test_an_interaction_with_its_own_knots_does_not_widen_with_the_curve():
    """Pin that a tensor with explicit ``n_knots=`` keeps its width so the refit searches twice."""
    x = (np.arange(2_000) + 0.5) / 2_000
    y = _by_formula(2_000, 0.4 + 0.5 * np.sin(3 * x) + 0.26 * np.sin(14 * np.pi * x), law=norm)
    X = pd.DataFrame({"x": x, "z": np.random.default_rng(970).uniform(size=2_000)})

    def fit(k):
        terms = [sg.s("x", k=k), sg.s("z", k=5), sg.ti("x", "z", n_knots=(9, 9))]
        model = SuperGLM(family="gaussian", terms=terms).fit_reml(X, y)
        return model, -model.result.deviance, model.result.effective_df

    _saves_what_its_refit_saves(fit, False)


@pytest.mark.parametrize(
    ("beside", "starts", "wavy"),
    [
        pytest.param("fs", None, False, marks=pytest.mark.pins_behaviour),
        pytest.param("lone fs", None, False, marks=pytest.mark.pins_behaviour),
        pytest.param("fixed", {"z": 1.0}, False, marks=pytest.mark.pins_behaviour),
        ("none", {"x": 50.0}, True),
    ],
)
def test_what_leaves_a_refit_its_second_search(beside, starts, wavy):
    """Check width counting, omitted named starts and a start just below a local maximum.

    Pins behaviour on the three ``pins_behaviour`` controls: a factor smooth
    keeps its own width rather than inflating the curve's refit width, and a
    ``lambda2_init`` entry for a fixed-policy term starts nothing, so all three
    keep the refit's second search. The fourth case starts ``x`` just below a
    local maximum and must descend on its own side.
    """
    rng = np.random.default_rng(970)
    x = (np.arange(2_000) + 0.5) / 2_000
    y = _by_formula(2_000, 0.4 + 0.5 * np.sin(3 * x) + 0.26 * np.sin(14 * np.pi * x), law=norm)
    X = pd.DataFrame({"x": x, "z": rng.uniform(size=2_000)})
    for name, levels in (("g", 15), ("h", 15), ("few", 10)):
        X[name] = pd.Categorical([f"{name}{i % levels}" for i in range(2_000)])
    held = sg.s("z", k=5, lambda_policy=LambdaPolicy.fixed(1.0))
    others = {
        "fs": [sg.interaction(FactorSmooth("x", group=g, basis="fs", k=6)) for g in ("g", "h")],
        "lone fs": [sg.interaction(FactorSmooth("x", group="few", basis="fs", k=6))],
        "fixed": [held],
        "none": [],
    }[beside]

    def fit(k):
        model = SuperGLM(family="gaussian", terms=[sg.s("x", k=k), *others])
        model.fit_reml(X, y, lambda2_init=starts)
        return model, -model.result.deviance, model.result.effective_df

    _saves_what_its_refit_saves(fit, wavy)


@pytest.mark.parametrize(
    ("levels", "rule"),
    [
        (35, None),
        (80, None),
        (80, INCREASING),
        (0, INCREASING.below(sg.change_point(within=(0.2, 0.8)))),
    ],
    ids=["35 levels", "80 levels", "a rule beside 80 levels", "a rule with a change point"],
)
def test_a_refit_with_one_search_is_read_where_it_ends(levels, rule):
    """Match a single-search refit wherever ``fit_reml()`` omits its second smoothing search.

    Covers a compact random effect, a fit-time shape rule set aside during that search, and a
    fit-time rule with a change point to find.
    """
    x = (np.arange(2_000) + 0.5) / 2_000
    y = _by_formula(2_000, 0.4 + 0.5 * np.sin(3 * x) + 0.26 * np.sin(14 * np.pi * x), law=norm)
    X = pd.DataFrame({"x": x, "z": np.random.default_rng(970).uniform(size=2_000)})
    beside = []
    if levels:
        X["g"] = pd.Categorical([f"g{i % levels}" for i in range(2_000)])
        beside.append(sg.re("g"))
    if rule is not None:
        y = y + 0.8 * np.minimum(X["z"].to_numpy(), 0.5)
        beside.append(sg.s("z", k=10, constraint=rule))

    def fit(k):
        terms = [sg.s("x", k=k), *beside]
        model = SuperGLM(family="gaussian", terms=terms).fit_reml(X, y)
        return model, -model.result.deviance, model.result.effective_df

    _saves_what_its_refit_saves(fit, True)


@pytest.mark.parametrize("smoothed", [True, False], ids=["REML in mgcv", "statsmodels"])
def test_the_figure_is_made_of_two_refits_outside(smoothed):
    """A user asking for k=28 on a Poisson model would get biased savings if they disagreed with mgcv 1.9-5 REML or unpenalised statsmodels GLM refits.

    Compares against the difference of deviance plus twice the empirical degrees of freedom (intercept omitted).
    """
    i = np.arange(4_000)
    age, exposure = 18.0 + (31 * i) % 73, 0.25 + 0.75 * ((i * 0.6180339887498949) % 1)
    rate = np.exp(-0.3 + 0.35 * np.cos((age - 18) / 18) + np.exp(-(((age - 23) / 2.5) ** 2)))
    y, offset = _by_formula(4_000, exposure * rate), np.log(exposure)

    def refit(k):
        sm, patsy = pytest.importorskip("statsmodels.api"), pytest.importorskip("patsy")
        knots = np.linspace(18, 90, k)[1:-1]
        M = np.asarray(patsy.cr(age, knots=knots, lower_bound=18, upper_bound=90))
        fit = sm.GLM(y, M, family=sm.families.Poisson(), offset=offset).fit(tol=1e-14, maxiter=100)
        square = (y - fit.mu) ** 2
        count = np.sum(fit.normalized_cov_params * (M.T @ (M * square[:, None])))
        return fit.deviance + 2 * (count - square.sum() / fit.mu.sum())

    outside = (
        (3809.44307 + 2 * 7.59350) - (3750.33338 + 2 * 13.76203)
        if smoothed
        else refit(10) - refit(28)
    )
    model = SuperGLM(
        family="poisson",
        features={"age": Spline(k=10)},
        **({} if smoothed else {"spline_penalty": 0.0}),
    )
    fit = model.fit_reml if smoothed else model.fit
    row = fit(pd.DataFrame({"age": age}), y, offset=offset).curve_check(k=28).iloc[0]
    assert row["saves"] == pytest.approx(outside, abs=row["saves_se"] / (10 if smoothed else 100))


def test_a_wave_is_told_a_size_that_saves_what_a_refit_saves():
    """A user with a smooth wave too tight for k=10 would miss a larger Spline or get a saving out of line with a refit."""
    # High count intensity ensures most ages sit more than four SEs off the fitted k=10 curve.
    X, y, mean = _ages(1, 30_000, lambda age: 2 + _wave(age))
    model = _fit(X, y, age=Spline(k=10))
    table = model.curve_check()
    row = table.iloc[0]
    assert row["term"] == "age" and row["k"] == 10 and row["values"] == ""
    bigger = _fit(X, y, age=eval(row["try"]))
    assert bigger._specs["age"].n_knots > model._specs["age"].n_knots
    saved = _saved(mean, model.predict(X), bigger.predict(X))
    assert saved > 100
    assert abs(row["saves"] - saved) < 2 * row["saves_se"] < saved
    # The linear covariate z needs no larger basis.
    assert table["try"].tolist() == [row["try"], ""]
    exact = _fit(X, y, discrete=False, age=Spline(k=10)).curve_check()
    assert exact["try"].tolist() == [row["try"], ""]
    assert exact["saves"][0] == pytest.approx(row["saves"], rel=0.01)
    null = 2 * np.sum(np.where(y > 0, y * np.log(np.maximum(y, 1) / y.mean()), 0))
    assert table.attrs["explained"] == pytest.approx(null - model.result.deviance, rel=1e-6)


def test_one_age_apart_is_told_by_name_and_holding_it_off_saves_what_is_said():
    """A user with one displaced value would miss its name, its actual-to-expected ratio, or a matching refit saving."""
    # Large spike pulls the curve onto neighbouring ages so only studentised residuals isolate age 40.
    X, y, mean = _ages(0, 30_000, lambda age: 3 + 2.0 * (age == 40))
    model = _fit(X, y, age=Spline(k=10))
    row = model.curve_check().iloc[0]
    assert (row["term"], row["try"]) == ("age", 'specials=["40"]')
    odd = X["age"] == 40
    actual = y[odd].sum() / model.predict(X)[odd].sum()
    assert row["values"] == f"40 ({actual:.2f})"
    typed, spec = _held_off(row, X, "age")
    saved = _saved(mean, model.predict(X), _fit(typed, y, age=spec).predict(typed))
    assert abs(row["saves"] - saved) < 2 * row["saves_se"] < saved


def test_a_value_of_amounts_is_said_by_its_totals_and_one_of_a_parameter_by_its_side():
    """A user reading ``values`` on weighted Gamma severity or a SuperLSS parameter would see wrong ratios or wrong ``above``/``below`` signs."""
    x, large = np.repeat(np.arange(40.0), 100), np.arange(4_000) % 2 == 0
    odd, X = x == 20, pd.DataFrame({"x": x, "large": large.astype(str)})
    mean = np.where(large, 5_000.0, 500.0) * np.where(odd, np.where(large, 0.6, 2.4), 1.0)
    y, claims = mean * _by_formula(4_000, 6, law=gamma) / 6, np.where(large, 1.0, 2.0)
    features = {"x": Spline(k=6), "large": Categorical()}
    model = SuperGLM(family="gamma", link="log", features=features, discrete=True)
    expected = model.fit_reml(X, y, sample_weight=claims).predict(X)
    total = (claims * y)[odd].sum() / (claims * expected)[odd].sum()
    row = model.curve_check().iloc[0]
    assert y[odd].sum() / expected[odd].sum() < 0.8 < total < 0.9 < (y / expected)[odd].mean()
    assert (row["try"], row["values"]) == ('specials=["20"]', f"20 ({total:.2f})")
    # Check both increasing (log) and decreasing (inverse) links on a SuperLSS scale curve.
    x, law = np.repeat(np.arange(30.0), 200), GammaLS()
    shape = np.where(x == 12, 0.8, np.where(x == 20, 12.0, 4.0))
    X, y = pd.DataFrame({"x": x}), 100 * _by_formula(6_000, shape, law=gamma) / shape
    for link in ("log", "inverse"):
        model = SuperLSS(law, law.mean(), law.scale(sg.s("x", k=6), link=link), discrete=True)
        row = model.fit_reml(X, y).curve_check().iloc[0]
        assert (row["try"], row["values"]) == ('specials=["12", "20"]', "12 (above), 20 (below)")


def test_an_odd_first_value_is_named_and_not_the_one_beside_it():
    """A user with a displaced boundary value holding many rows would be told the innocent neighbour instead if leverage were ignored."""
    rng = np.random.default_rng(0)
    age = np.where(rng.random(60_000) < 0.03, 0, np.minimum(rng.exponential(9, 60_000), 30) // 1)
    X = pd.DataFrame({"age": age, "z": rng.random(len(age))})
    mean = np.exp(-2.2 - 0.03 * age + 0.7 * (age == 0))
    y = rng.poisson(mean).astype(float)
    model = _fit(X, y, age=Spline(k=10))
    left, code = y - model.predict(X), age.astype(int)
    distance = np.abs(np.bincount(code, left)) / np.sqrt(np.bincount(code, left**2))
    assert distance[1] > max(4, distance[0])
    row = _row(model.curve_check(), "age")
    assert row["try"] == 'specials=["0"]'
    typed, spec = _held_off(row, X, "age")
    saved = _saved(mean, model.predict(X), _fit(typed, y, age=spec).predict(typed))
    assert abs(row["saves"] - saved) < 2 * row["saves_se"] < saved


def test_a_steep_start_is_told_a_size_and_not_its_first_value():
    """A user with a steep smooth curve at the lower boundary would be told ``specials=`` instead of a larger ``Spline``."""
    X, y, _ = _ages(0, 30_000, lambda age: 1 + np.exp((18 - age) / 2.5))
    row = _row(_fit(X, y, age=Spline(k=10)).curve_check(), "age")
    assert row["try"].startswith("Spline(k=20")


def test_a_value_held_off_is_judged_by_its_settled_error():
    """A user checking an identity-link curve with a displaced value would get an inflated ``saves_se`` or wrong mean difference in ``values``."""
    rng = np.random.default_rng(0)
    x = 12_345 + np.repeat(np.arange(40.0), 25)
    y, odd = rng.normal(size=len(x)), x == 12_365
    y[odd] += 1.6 - y[odd].mean()
    X = pd.DataFrame({"x": x})
    model = SuperGLM(family="gaussian", features={"x": Spline(k=6)}).fit_reml(X, y)
    row = model.curve_check().iloc[0]
    assert row["try"] == 'specials=["12365"]'
    # A level at shift d saves d^2 * n with SE equal to 2 * d times the within-cell residual norm.
    distance = 1.6 - model.predict(X)[odd][0]
    assert row["values"] == f"12365 ({distance:+.3g})"
    error = 2 * distance * np.sqrt(np.sum((y[odd] - 1.6) ** 2))
    assert row["saves_se"] == pytest.approx(error, rel=0.1)


def test_a_value_is_named_only_where_it_stands_off_at_the_fit():
    """A user with several high-weight displaced values would see ordinary values pulled into ``specials=`` once heavy values are removed."""
    rng = np.random.default_rng(42)
    rows, level = np.maximum(rng.lognormal(6.3, 1.2, 24), 30).astype(int), np.zeros(24)
    level[rng.choice(24, 6, replace=False)] = rng.uniform(0.5, 1.0, 6)
    x = np.repeat(np.arange(24.0), rows)
    X = pd.DataFrame({"x": x, "z": rng.random(len(x))})
    y = rng.poisson(np.exp(level[x.astype(int)])).astype(float)
    model = _fit(X, y, x=Spline(k=8))
    told = _row(model.curve_check(), "x")["try"]
    left = y - model.predict(X)
    distance = np.bincount(x.astype(int), left) / np.sqrt(np.bincount(x.astype(int), left**2))
    named = [int(value) for value in eval(told.removeprefix("specials="))]
    assert len(named) > 4 and np.abs(distance[named]).min() > 4


def test_one_mistyped_value_does_not_carry_the_curve_away():
    """A user with one extreme covariate value would get a diverging or wrong saving estimate without step clamping."""
    rng = np.random.default_rng(0)
    value = np.round(np.clip(rng.normal(22_000, 7_000, 50_000), 3_000, 45_000), -2)
    mean = 0.1 * np.exp(0.35 * np.sin(2 * np.pi * value / 42_000))
    y = rng.poisson(mean).astype(float)
    value[np.flatnonzero(y == 0)[0]] = 900_000.0
    X = pd.DataFrame({"value": value, "z": rng.random(len(value))})
    model = _fit(X, y, value=Spline(k=10))
    row = _row(model.curve_check(), "value")
    bigger = _fit(X, y, value=eval(row["try"]))
    saved = _saved(mean, model.predict(X), bigger.predict(X))
    assert abs(row["saves"] - saved) < 2 * row["saves_se"] < saved


def test_a_curve_far_from_the_fitted_one_is_said_with_its_place():
    """A user whose larger curve drifts more than tenfold in a sparse tail would get no warning naming the range and row count."""
    x = np.concatenate([np.repeat(np.arange(50.0), 400), np.arange(95.0, 100.0)])
    mean = np.exp(0.5 + 0.9 * np.sin(2 * np.pi * x / 9)) * (x < 50)
    model = _curve(x, mean, Spline(k=10))
    row = model.curve_check().iloc[0]
    assert row["note"] == curve_diagnostics._FAR_OFF.format("95 to 99 (5 rows)")
    end = pd.DataFrame({"x": np.arange(95.0, 100.0)})
    assert (_curve(x, mean, eval(row["try"])).predict(end) < 0.1 * model.predict(end)).all()


def test_a_closed_curve_is_told_a_size_that_stays_closed_and_its_join_by_both_ends():
    """A user checking a closed spline would get the wrong knot count or miss one side of the join in ``specials=`` and ``values``."""
    hour = np.random.default_rng(3).beta(2, 5, 20_000).round(4) * 24
    mean = np.exp(1 + 0.4 * np.sin(2 * np.pi * hour / 3))
    model = _curve(hour, mean, Spline(k=8, period=24))
    row = model.curve_check().iloc[0]
    assert (row["k"], row["try"]) == (8, "Spline(k=32)")
    saved = model.result.deviance - _curve(hour, mean, Spline(k=32, period=24)).result.deviance
    assert row["saves"] == pytest.approx(saved, rel=0.02)
    hour = np.repeat(np.arange(24.0), 200)
    model = _curve(hour, np.exp(1 + 0.9 * (hour == 0)), Spline(k=8, period=24))
    row = model.curve_check().iloc[0]
    assert row["try"] == 'specials=["0", "24"]' and row["values"].startswith("0 or 24 (")


def test_a_factor_cut_from_the_same_column_moves_along():
    """A user who also puts banded age as a categorical factor would get a sharply understated curve saving if that factor were held fixed."""
    X, _, mean = _ages(3, 30_000, lambda age: 2 + 0.9 * np.exp((18 - age) / 2.5))
    X["band"] = np.array(list("abcdef"))[np.digitize(X["age"], [21, 25, 35, 50, 65])]
    # Include an unrelated factor ahead of band to confirm selection uses explained variance, not column order.
    X["agent"] = np.random.default_rng(3).choice(list("pqrs"), len(X))
    factors = {"agent": Categorical(), "band": Categorical()}
    model = _fit(X, mean, age=Spline(k=10), **factors)
    row = _row(model.curve_check(), "age")
    bigger = _fit(X, mean, age=eval(row["try"]), **factors)
    saved = model.result.deviance - bigger.result.deviance
    assert row["saves"] == pytest.approx(saved, rel=0.02)


def test_a_factor_that_explains_the_column_by_chance_does_not_move_along(prices, monkeypatch):
    """A user with a high-cardinality unrelated factor would suffer slow or noisy profiling if chance variance were not subtracted."""
    X, y, _ = _ages(2, 6_000, _wave)
    X["agent"] = np.random.default_rng(2).integers(0, 200, len(X)).astype(str)
    X["band"] = np.digitize(X["age"], [30, 50]).astype(str)
    # Between two correlated factors, choose the one explaining more column variance regardless of order.
    X["retired"] = (X["age"] > 60).astype(str)
    for factors, levels in ((["agent"], 1), (["agent", "retired", "band"], 3)):
        model = _fit(X, y, age=Spline(k=10), **{name: Categorical() for name in factors})
        model.curve_check(k=20)
        assert prices[-1].curve.levels == levels
    # Skip profiling when the (cell, level) table would exceed _MOST_PAIRS.
    monkeypatch.setattr(curve_diagnostics, "_MOST_PAIRS", 100)
    model.curve_check(k=20)
    assert prices[-1].curve.levels == 1


def test_towns_are_said_to_be_places_and_rows_that_belong_together_nothing():
    """A user with one covariate value per town would be told to overfit the towns with a larger spline instead of seeing the RandomEffect note or silence under ``cluster=``."""
    rng = np.random.default_rng(1)
    size = rng.gamma(0.7, 1, 400) + 0.02
    town = rng.choice(400, 40_000, p=size / size.sum())
    density, level = rng.uniform(0, 10, 400), rng.normal(0, 0.3, 400)
    X = pd.DataFrame({"density": density[town], "z": rng.random(len(town))})
    y = rng.poisson(0.22 * np.exp(0.08 * density[town] + level[town])).astype(float)
    model = _fit(X, y, density=Spline(k=10), discrete=False)
    alone, together = model.curve_check(), model.curve_check(cluster=town)
    assert _row(alone, "density")["try"] == ""
    assert "RandomEffect()" in _row(alone, "density")["note"]
    assert (together["try"] == "").all()
    # A curve that already carries specials= is not treated as a list of places.
    typed, spec = _held_off({"try": f'specials=["{density[0]:.10g}"]'}, X, "density")
    row = _row(_fit(typed, y, density=spec, discrete=False).curve_check(), "density")
    assert "RandomEffect()" not in row["try"] + row["note"]


@pytest.mark.parametrize("seed", [0, 1], ids=["a third by name", "a few by name"])
def test_a_level_for_nearly_every_town_is_said_and_not_told(seed):
    """A user with many rows per town would be told to list individual towns in ``specials=`` instead of seeing the settled saving and RandomEffect note."""
    rng = np.random.default_rng(seed)
    town = np.repeat(np.arange(60), 400)
    density, level = rng.uniform(0, 10, 60), rng.normal(0, 0.4, 60)
    X = pd.DataFrame({"density": density[town], "z": rng.random(len(town))})
    y = rng.poisson(0.3 * np.exp(0.03 * density[town] + level[town])).astype(float)
    model = _fit(X, y, density=Spline(k=10))
    row = _row(model.curve_check(), "density")
    assert row["try"] == "" and "RandomEffect()" in row["note"]
    # The saving displayed beside the RandomEffect note must be settled too, matching a refit within 1%.
    best = _fit(X, y, density=Spline(k=61, knot_strategy="quantile_tempered"))
    before, after = (m.result.deviance + 2 * m.result.effective_df for m in (model, best))
    assert row["saves"] == pytest.approx(before - after, rel=0.01)


def test_what_there_is_to_type_stands_in_the_first_row():
    """A user printing row 0's ``try`` would see an empty string while a later row has a remedy if rows were sorted only by ``saves``."""
    rng = np.random.default_rng([1, 11])
    density, level = np.log(np.sort(rng.lognormal(4, 1.2, 400))), rng.normal(0, 0.45, 400)
    town, wave = rng.integers(0, 400, 40_000), rng.random(40_000)
    X = pd.DataFrame({"density": density[town], "z": wave})
    mean = 0.3 * np.exp(level[town] + 0.2 * np.sin(2 * np.pi * 9 * wave))
    claims = rng.poisson(mean).astype(float)
    table = _fit(X, claims, density=Spline(k=10)).curve_check()
    assert list(table["term"]) == ["z", "density"]
    assert table["try"][0].startswith("Spline(k=") and table["try"][1] == ""
    assert table["saves"][1] > 1.3 * table["saves"][0]


def test_a_size_through_every_town_is_held_against_levels_by_settled_figures():
    """A user with 45 noisy towns would be told a curve through every town if first-step savings were compared instead of settled ones."""
    rng = np.random.default_rng([45, 30, 8, 10])
    density, level = rng.uniform(0, 10, 45), rng.normal(0, 0.8, 45)
    claims = rng.poisson(np.repeat(0.3 * np.exp(0.03 * density + level), 30))
    row = _curve(np.repeat(density, 30), claims, Spline(k=10)).curve_check().iloc[0]
    assert row["try"] == "" and "RandomEffect()" in row["note"]


def test_a_short_wave_is_told_a_size_though_levels_save_nearly_as_much():
    """A user with a genuine short wave over 24 values would be wrongly deflected to the RandomEffect note instead of ``Spline(k=20)``."""
    value = np.repeat(np.arange(24.0), 400)
    noise = np.random.default_rng([24, 400, 1]).normal(size=len(value))
    model = _curve(value, 0.5 * np.sin(2 * np.pi * value / 6) + noise, Spline(k=10), "gaussian")
    row = model.curve_check().iloc[0]
    assert (row["try"], row["note"]) == ("Spline(k=20)", "")


def test_a_rule_is_kept_in_what_is_said():
    """A user with a monotone or flat-range curve would be told sizes that ignore the rule, a RandomEffect note, or silent specials that break the rule."""
    bumps = lambda age: 0.3 * np.sin(2 * np.pi * (age - 18) / 50)  # noqa: E731
    step = lambda age: 0.8 / (1 + np.exp(-2 * (age - 45)))  # noqa: E731
    rising, flat = {"constraint": INCREASING}, {"polynomial_ranges": [PolynomialRange(50, 85, 0)]}
    for log_rate, rule, told in ((bumps, rising, False), (step, rising, True), (_wave, flat, True)):
        X, y, mean = _ages(5, 60_000, log_rate)
        model = _fit(X, y, age=Spline(k=10, **rule))
        row = _row(model.curve_check(), "age")
        assert row["try"].startswith("Spline(k=") is told and bool(row["try"]) is told
        assert "RandomEffect()" not in row["note"]
        if told:
            change = eval(f"dict({row['try'].removeprefix('Spline(')}")
            bigger = _fit(X, y, age=Spline(**change, **rule))
            saved = _saved(mean, model.predict(X), bigger.predict(X))
            assert abs(row["saves"] - saved) < 2 * row["saves_se"]
    X, y, _ = _ages(5, 60_000, lambda age: 0.01 * age + 0.7 * (age == 40))
    row = _row(_fit(X, y, age=Spline(k=10, constraint=INCREASING)).curve_check(), "age")
    assert (row["try"], row["note"]) == ('specials=["40"]', curve_diagnostics._OFF_RULE)


# ── Starting basis and candidate remedies ─────────────────────────

BANDS = [str(band) for band in range(1, 21)]
PATHS = {
    "bs": (Spline(kind="bs", k=10), {}),
    "exact": (Spline(k=10), {"discrete": False}),
    "natural": (Spline(kind="ns", k=10), {}),
    "tempered": (Spline(k=10, knot_strategy="quantile_tempered"), {}),
    "typed": (Spline(knots=[25, 40, 52]), {}),
    "a line, without a penalty": (Spline(k=10, polynomial_ranges=[PolynomialRange(18, 85, 1)]), {}),
    "closed": (Spline(k=10, period=68), {}),
    "select": (Spline(k=10, select=True), {}),
    "two penalties": (Spline(kind="ps", k=10, m=(1, 2)), {}),
    "ordered, some off the curve": (
        OrderedCategorical(order=BANDS, basis=Spline(k=6), specials=["3", "9"]),
        {},
    ),
}


@pytest.fixture
def prices(monkeypatch):
    """Capture every ``_Prices`` instance created during a ``curve_check`` call."""
    made = []

    class Kept(curve_diagnostics._Prices):
        def __init__(self, *args):
            super().__init__(*args)
            made.append(self)

    monkeypatch.setattr(curve_diagnostics, "_Prices", Kept)
    return made


@pytest.mark.parametrize("path", PATHS)
def test_the_fitted_size_solved_again_is_the_fits_own_curve(path, prices):
    """A user checking any spline kind, knot layout, period, select or multi-order penalty would get biased savings if the check's baseline solve disagreed with the fitted curve."""
    spec, how = PATHS[path]
    X, y, _ = _ages(6, 20_000, _wave)
    X["group"] = np.random.default_rng(6).choice(list("abc"), len(X))
    if path.startswith("ordered"):
        X["age"] = (1 + (X["age"] - 18) // 3.5).astype(int).astype(str)
    model = _fit(X, y, age=spec, group=Categorical(), **how)
    model.curve_check()
    assert [made.curve.term for made in prices] == ["z", "age"]
    for made in prices:
        w = made.first.weight
        again, own = (f - np.average(f, weights=w) for f in (made.start.cells, made.curve.height))
        apart = np.sqrt(w @ (again - own) ** 2 / (w @ own**2))
        assert apart < (1e-6 if made.curve.whole or model._discrete else 2e-3)


def test_typed_knots_are_kept_and_new_ones_put_between():
    """A user who supplied explicit knots would lose their chosen knot locations or get wrong savings when the check inserts knots between them."""
    X, y, mean = _ages(7, 30_000, _wave)
    model = _fit(X, y, age=Spline(knots=[25, 40, 52]))
    row = _row(model.curve_check(), "age")
    spec = eval(row["try"])
    assert {25, 40, 52} < set(spec._explicit_knots)
    saved = _saved(mean, model.predict(X), _fit(X, y, age=spec).predict(X))
    assert abs(row["saves"] - saved) < 2 * row["saves_se"] < saved
    # Halving each interval places the new knot near that interval's weighted median.
    halved = _row(model.curve_check(k=9), "age")
    beyond = X["age"][X["age"] > 52]
    assert max(eval(halved["try"])._explicit_knots) == pytest.approx(beyond.median(), abs=2)
    # Requesting a size no larger than the fitted spline keeps the explicit knots unchanged.
    fewer = _row(model.curve_check(k=3), "age")
    assert set(eval(fewer["try"])._explicit_knots) == {25, 40, 52}


def test_the_last_bit_of_a_value_moves_no_knot(prices):
    """A user on another BLAS kernel would get different explicit knots if last-bit rounding in reconstructed cell values placed a knot row inside an interval."""
    X, y, _ = _ages(7, 4_000, _wave)
    _fit(X, y, age=Spline(knots=[25, 30, 40, 50, 60, 70])).curve_check(k=17)
    curve, told = prices[1].curve, []
    x = curve.x
    for to in (-np.inf, np.inf):
        curve.x = np.nextafter(x, to)
        told.append(curve_diagnostics._between(curve, 2))
    assert told[0] == told[1]


def test_the_number_of_values_does_not_cap_the_size():
    """A user with few skewed distinct values would be blocked from asking for k=40 or hit a singular solve on unpenalised fits."""
    rng = np.random.default_rng(0)
    excess = [0, 50, 100, 150, 200, 250, 300, 500, 750, 1000, 2500, 5000]
    share = [0.08, 0.05, 0.16, 0.1, 0.1, 0.2, 0.06, 0.12, 0.04, 0.06, 0.02, 0.01]
    X = pd.DataFrame({"excess": rng.choice(excess, 60_000, p=share) * 1.0, "z": rng.random(60_000)})
    mean = 0.135 * np.exp(0.7 * np.exp(-X["excess"] / 120)).to_numpy()
    y = rng.poisson(mean).astype(float)
    model = _fit(X, y, excess=Spline())
    told, asked = (_row(model.curve_check(k=k), "excess") for k in (None, 40))
    assert told["k"] == len(excess) and asked["try"] == "Spline(k=40)"
    for row in (told, asked):
        saved = _saved(mean, model.predict(X), _fit(X, y, excess=eval(row["try"])).predict(X))
        assert abs(row["saves"] - saved) < 2 * row["saves_se"] < saved

    def bare(k):
        features, none = {"excess": Spline(k=k)}, {"spline_penalty": 0.0, "selection_penalty": 0.0}
        return SuperGLM(family="poisson", features=features, discrete=True, **none).fit(X, mean)

    # An unpenalised 20-function spline on 12 distinct values is rank-deficient; whitening keeps its saving accurate.
    model = bare(6)
    saved = model.result.deviance - bare(20).result.deviance
    assert model.curve_check(k=20)["saves"][0] == pytest.approx(saved, rel=1e-3)


def test_values_that_alternate_are_told_a_size():
    """A user with alternating high/low values would hit a build error instead of receiving a larger ``Spline``."""
    x = np.repeat(np.arange(12.0), 2_000)
    mean = np.exp(1 + 0.3 * np.where(x % 2 == 0, 1, -1))
    model = _curve(x, mean, Spline(k=8))
    row = model.curve_check().iloc[0]
    assert row["try"] == "Spline(k=13)"
    saved = model.result.deviance - _curve(x, mean, Spline(k=13)).result.deviance
    assert row["saves"] == pytest.approx(saved, rel=0.02)


def test_a_bin_of_several_values_is_not_taken_for_one():
    """A user whose binned column collapses edges into fewer cells than ``n_bins`` would have multi-value bins mistaken for single values."""
    rng = np.random.default_rng(0)
    miles = 100.0 * np.where(rng.random(40_000) < 0.2, 50, rng.integers(1, 601, 40_000))
    decimals = np.sort(rng.uniform(0, 100, 150))[rng.integers(0, 150, 40_000)]
    ages = np.round(rng.normal(45, 14, 40_000))
    used = np.where(rng.random(40_000) < 0.5, 1.0, 0.0)
    fewer = 0
    for column in (miles, miles % 25_000, ages, decimals, rng.random(40_000)):
        for knots in ([10_000, 20_000, 30_000], [30, 60]):
            for bins, weight in ((100, None), (256, None), (256, used)):
                support, index = discretize_positive_support(
                    column, bins, weight, np.array(knots, dtype=float)
                )
                some = column if weight is None else column[weight > 0]
                whole = len(np.unique(some)) <= bins
                assert one_value_a_bin(column, support, index, bins, weight) == whole
                fewer += len(support) < bins and not whole
    assert fewer


def test_no_value_is_named_where_a_bin_holds_several():
    """A user with 600 distinct values compressed into 100 bins would be told synthetic bin centres in ``specials=``."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"miles": 100.0 * rng.integers(1, 601, 40_000), "z": rng.random(40_000)})
    y = rng.poisson(0.3 * np.exp(1.5 * X["miles"].between(30_000, 30_400))).astype(float)
    model = SuperGLM(family="poisson", features={"miles": Spline(k=10)}, discrete=True, n_bins=100)
    told = model.fit_reml(X, y).curve_check()["try"].iloc[0]
    assert told and "specials" not in told


def test_a_size_asked_for_is_priced_though_nothing_is_worth_doing():
    """A user calling ``curve_check(k=...)`` on adequate curves would get missing values, a spurious note on silent curves, or miss the 60-bin and 256-function caps."""
    X, y, _ = _ages(8, 5_000, lambda age: 0.01 * age)
    X[["fine", "many", "line"]] = np.random.default_rng(8).random((len(X), 3))
    X["line"] = (60 * X["line"]).round()
    # A 60-bin compressed column caps at k=20; a silent curve must not carry that cap note.
    fine, many = Spline(kind="ns", k=10, n_bins=60), Spline(k=10, n_bins=4_096)
    # A curve pinned to a straight line across its whole range must settle at 0 ± 0.
    line = Spline(k=10, polynomial_ranges=[PolynomialRange(0, 60, 1)])
    model = _fit(X, y, age=Spline(k=10), fine=fine, many=many, line=line)
    silent = model.curve_check()
    assert (silent["try"] + silent["note"] == "").all()
    asked = model.curve_check(k=40)
    assert _row(asked, "age")["try"] == "Spline(k=40)"
    assert np.isfinite(asked["saves"]).all()
    # Compressed 60-bin columns cap at 20 functions with a note; 256 is the hard cap without a bin note.
    assert _row(asked, "fine")["try"] == "Spline(k=20)"
    assert "60 bins" in _row(asked, "fine")["note"]
    most = model.curve_check(k=400).set_index("term").loc[["age", "many"], ["try", "note"]]
    assert (most == ["Spline(k=256)", ""]).all(axis=None)


def test_a_curve_that_does_not_settle_has_no_figure(monkeypatch):
    """A user whose saving fails to settle or hits non-finite values would see an unreliable number instead of NaN and ``_NOT_SETTLED``."""
    X, y, _ = _ages(1, 30_000, _wave)
    model = _fit(X, y, age=Spline(k=10))
    read = curve_diagnostics._GlmRows.read

    def lost(self, rows, predictor=0, shift=None):
        parts, deviance = read(self, rows, predictor, shift)
        gone = 1.0 if shift is None else np.nan
        return [(score * gone, information) for score, information in parts], deviance * gone

    # Test both exhausting the pass budget and encountering non-finite row totals.
    for target, name, value in (
        (curve_diagnostics, "_READINGS", 1),
        (curve_diagnostics._GlmRows, "read", lost),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, value)
            row = _row(model.curve_check(k=40), "age")
        assert np.isnan(row["saves"]) and np.isnan(row["saves_se"])
        assert row["note"] == curve_diagnostics._NOT_SETTLED


def test_a_curve_between_two_minima_settles_where_its_refit_does():
    """A user checking a curve near two smoothing minima would get NaN if each row pass restarted the smoothing search from scratch."""
    rng = np.random.default_rng(23)
    x = np.floor(rng.uniform(0, 60, 3_000))
    y = rng.poisson(np.exp(0.3 + 0.13 * np.sin(2 * np.pi * x / 8))).astype(float)
    model = _curve(x, y, Spline(k=10))
    small, big = model.result, _curve(x, y, Spline(k=40)).result
    judged = small.deviance - big.deviance - 2 * (big.effective_df - small.effective_df)
    assert model.curve_check(k=40)["saves"][0] == pytest.approx(judged, abs=0.1)


def test_a_normal_response_in_pounds_or_in_thousands_is_told_the_same():
    """A user rescaling a Gaussian response or its weights would get different ``try`` text or notes if step clamps or variance grids were unit-dependent."""
    rng = np.random.default_rng(13)
    x, year, town = (np.tile(np.arange(60.0), 200)[rng.permutation(12_000)] for _ in range(3))
    X = pd.DataFrame({"x": x, "year": year, "town": town})
    pounds = 800 + 300 * np.sin(2 * np.pi * x / 12) + 400 * (year == 25)
    pounds = pounds + rng.normal(0, 300, 60)[town.astype(int)] + rng.normal(0, 400, len(X))

    def told(y, weight):
        features = {name: Spline(k=10) for name in X}
        model = SuperGLM(family="gaussian", features=features, discrete=True)
        table = model.fit_reml(X, y, sample_weight=np.full(len(X), weight)).curve_check()
        return table.set_index("term").loc[["x", "year", "town"]]

    in_pounds, in_thousands = told(pounds, 1.0), told(pounds / 1000, 1e-8)
    assert in_pounds["try"].str[:12].tolist() == ["Spline(k=20)", 'specials=["2', ""]
    assert "RandomEffect()" in in_pounds["note"]["town"]
    assert in_pounds["try"].equals(in_thousands["try"])
    for figure in ("saves", "saves_se"):
        np.testing.assert_allclose(in_pounds[figure], 1e14 * in_thousands[figure], rtol=1e-3)


# ── Table structure, API surfaces and errors ──────────────────────


def test_every_smooth_term_is_a_row_with_a_figure_or_its_reason():
    """A user with mixed splines, random effects and smooth interactions would miss rows, get wrong ordering, or see blank notes on unchecked terms."""
    rng = np.random.default_rng(9)
    X, y, _ = _ages(9, 8_000, _wave)
    X["group"], X["agent"] = rng.choice(list("abc"), len(X)), rng.choice(list("pqrst"), len(X))
    X["band"], X["town"], X["u"] = rng.choice(BANDS, len(X)), X["agent"], rng.random(len(X))
    X["fuel"] = rng.choice(["diesel", "petrol"], len(X))
    capped = Constraint.fit.cap(0.5, 2.0)
    z, group, fuel = sg.s("z", k=6), sg.term("group", Categorical()), sg.term("fuel", Categorical())
    model = SuperGLM(
        family="poisson",
        terms=[
            sg.s("age", k=10).jump(at=40),
            z,
            sg.term("band", OrderedCategorical(order=BANDS, basis=Spline(k=5, constraint=capped))),
            group,
            fuel,
            sg.term("town", RandomEffect()),
            sg.interaction(group, fuel),
            sg.interaction(z, group),
            sg.interaction(FactorSmooth("u", group="agent", k=5)),
        ],
        discrete=True,
    )
    table = model.fit_reml(X, y).curve_check()
    assert set(table.columns) == {"term", "k", "try", "saves", "saves_se", "values", "note"}
    figure = table.set_index("term")["saves"].notna()
    assert figure[["age", "z"]].all()
    unread = table[table["saves"].isna()]
    assert {"band", "town", "z:group"} < set(unread["term"]) and len(unread) == 4
    assert (unread["note"] != "").all() and (unread["try"] == "").all()
    # Evaluated rows come first (largest saving first), unchecked rows last.
    assert figure.tolist() == [True, True, False, False, False, False]
    assert "z:group" in table.set_index("term")["note"]["z"] or table["try"].iloc[1] == ""


def test_what_a_remedy_does_to_an_interaction_is_said():
    """A user whose smooth parents a categorical or numeric interaction would not be told that changing ``k`` also changes those interactions."""
    X, y, mean = _ages(5, 40_000, lambda age: 0.9 * np.isin(age, [35, 60]))
    X["group"] = np.random.default_rng(5).choice(list("abc"), len(X))

    def fit(X, y, **features):
        features = {"age": Spline(k=10), "z": Spline(k=5), "group": Categorical()} | features
        pairs = [("age", "group"), ("z", "group")]
        model = SuperGLM(family="poisson", features=features, interactions=pairs, discrete=True)
        return model.fit_reml(X, y)

    model = fit(X, y)
    row = _row(model.curve_check(), "age")
    assert row["try"] == 'specials=["35", "60"]' and row["note"] == ""
    # Adding a factor beside the unchanged spline keeps parented interactions intact and matches the stated saving.
    label = X["age"].map("{:.10g}".format)
    typed = X.assign(apart=label.where(label.isin(["35", "60"]), "other"))
    beside = fit(typed, y, apart=Categorical(base="other"))
    saved = _saved(mean, model.predict(X), beside.predict(typed))
    assert abs(row["saves"] - saved) < 2 * row["saves_se"] < saved
    assert _row(beside.curve_check(), "age")["try"] == ""
    X, y, _ = _ages(1, 30_000, _wave)
    X["group"] = np.random.default_rng(5).choice(list("abc"), len(X))
    row = _row(fit(X, y).curve_check(), "age")
    assert row["try"].startswith("Spline(")
    assert row["note"] == f"{curve_diagnostics._PAIRS_FOLLOW}: age:group"
    # Numeric varying-slope interactions also list the curve as a parent.
    X["year"] = np.random.default_rng(6).integers(0, 5, len(X)) * 1.0
    age, year = sg.s("age", k=10), sg.term("year", sg.Numeric())
    trend = SuperGLM(family="poisson", terms=[age, year, sg.interaction(age, year)], discrete=True)
    row = _row(trend.fit_reml(X, y).curve_check(), "age")
    assert row["note"] == f"{curve_diagnostics._PAIRS_FOLLOW}: age:year"


def test_the_same_rows_said_two_ways_give_one_table():
    """A user reordering rows, replicating via frequency weights, or switching between prior rate weights and log offsets would get different savings."""
    X, _, mean = _ages(10, 12_000, _wave)
    rng = np.random.default_rng(10)
    y = rng.poisson(mean * np.exp(0.5 * np.sin(9 * X["z"]))).astype(float)
    times, order = rng.integers(1, 4, len(X)), rng.permutation(len(X))
    index = np.repeat(np.arange(len(X)), times)
    years = times / 4

    def table(rows, response, weight_semantics="prior", **kwargs):
        features = {"age": Spline(k=10), "z": Spline(k=10)}
        model = SuperGLM(family="poisson", features=features, weight_semantics=weight_semantics)
        numbers = model.fit_reml(rows, response, **kwargs, reml_tol=1e-12).curve_check()
        return numbers.set_index("term")[["saves", "saves_se"]].loc[["age", "z"]].to_numpy()

    weighted = table(X, y / years, sample_weight=years)
    for one, other in (
        (table(X, y), table(X.iloc[order], y[order])),
        (table(X, y, "frequency", sample_weight=1.0 * times), table(X.iloc[index], y[index])),
        (table(X, y, offset=np.log(years)), weighted),
        # Fractional frequency weights (< 1) count as one row; only integer-valued age shares identical cell placement.
        (table(X, y / years, "frequency", sample_weight=years)[:1], weighted[:1]),
    ):
        np.testing.assert_allclose(one, other, rtol=1e-6, atol=1e-6)


def test_the_groups_an_ncv_fit_held_out_are_its_clusters():
    """A user calling ``curve_check()`` after ``fit_ncv(groups=...)`` would get unclustered errors instead of reusing the held-out groups."""
    rng = np.random.default_rng(13)
    town = rng.integers(0, 60, 3_000)
    X = pd.DataFrame({"density": rng.uniform(0, 10, 60)[town], "z": rng.random(len(town))})
    y = rng.poisson(np.exp(0.2 + rng.normal(0, 0.6, 60)[town])).astype(float)
    features = {"density": Spline(k=10), "z": Spline(k=5)}
    model = SuperGLM(family="poisson", features=features)
    held = model.fit_ncv(X, y, groups=town).curve_check()
    pd.testing.assert_frame_equal(held, model.curve_check(cluster=town))
    assert (held["try"] + held["note"] == "").all()
    assert "RandomEffect()" in _row(model.fit_reml(X, y).curve_check(), "density")["note"]


def test_rows_held_out_by_a_splitter_are_said_to_be_taken_as_independent():
    """A user calling ``curve_check()`` after ``fit_ncv(cv=...)`` would not be warned that rows are treated as independent unless ``cluster=`` is passed."""
    X, y, _ = _ages(1, 4_000, _wave)
    model = SuperGLM(family="poisson", features={"age": Spline(k=10)})
    noted = model.fit_ncv(X, y, cv=KFold(5)).curve_check()["note"][0]
    assert curve_diagnostics._ROWS_INDEPENDENT in noted
    assert curve_diagnostics._ROWS_INDEPENDENT not in model.fit_ncv(X, y).curve_check()["note"][0]


def test_a_saved_model_gives_the_same_table():
    """A user reloading a pickled SuperGLM would get a different curve-check table or an error."""
    X, y, _ = _ages(1, 20_000, _wave)
    model = _fit(X, y, age=Spline(k=10))
    pd.testing.assert_frame_equal(
        pickle.loads(pickle.dumps(model)).curve_check(), model.curve_check()
    )


def test_a_model_the_check_cannot_read_says_why():
    """A user calling ``curve_check()`` on an unfitted, unretained, invalid-k, hand-edited, rescored or selection-penalised model would get silent wrong output instead of a clear error."""
    X, y, _ = _ages(1, 2_000, _wave)
    model = SuperGLM(family="poisson", features={"age": Spline(k=10)}, retain_fit_state=False)
    with pytest.raises(RuntimeError, match="fitted before"):
        model.curve_check()
    with pytest.raises(RuntimeError, match="retain_fit_state=True"):
        model.fit_reml(X, y).curve_check()
    kept = _fit(X, y, age=Spline(k=10))
    with pytest.raises(ValueError, match="at least 3"):
        kept.curve_check(k=2)
    # Rescoring on a different response via the editor invalidates fit scores while leaving the design intact.
    rescored = edit(kept, train_data=(X, y)).to_model(X=X, y=y[::-1])
    # Older saved models without a fit geometry guard must still run.
    kept._fit_geometry_guard = None
    assert len(kept.curve_check()) == 2
    kept._editor_inference_stale = True
    for changed in (rescored, kept):
        with pytest.raises(RuntimeError, match="edited by hand or rescored on other rows"):
            changed.curve_check()
    # Active selection penalties shrink the larger curve too; point callers to refit_unpenalised().
    shrunk = SuperGLM(family="poisson", features={"age": Spline(k=10)}, selection_penalty=100)
    with pytest.raises(RuntimeError, match="refit_unpenalised"):
        shrunk.fit(X, y).curve_check()
    assert np.isfinite(shrunk.refit_unpenalised(X, y).curve_check()["saves"]).all()


@pytest.mark.parametrize("estimator", [SuperGLMRegressor, SuperGLMClassifier])
def test_the_scikit_learn_estimators_have_the_check(estimator):
    """A scikit-learn wrapper user would lack ``curve_check`` or get results differing from the underlying ``SuperGLM``."""
    X, y, _ = _ages(1, 6_000, _wave)
    how = {} if estimator is SuperGLMClassifier else {"family": "poisson"}
    model = estimator(spline_features=["age", "z"], **how)
    model.fit(X, (y > 0).astype(float) if estimator is SuperGLMClassifier else y)
    table = model.curve_check(k=30)
    assert set(table["term"]) == {"age", "z"} and (table["try"] == "Spline(k=30)").all()
    pd.testing.assert_frame_equal(table, model._model.curve_check(k=30))
    pairs = np.arange(len(X)) // 2
    grouped = model.curve_check(k=30, cluster=pairs)
    pd.testing.assert_frame_equal(grouped, model._model.curve_check(k=30, cluster=pairs))
    assert not grouped["saves_se"].equals(table["saves_se"])


# ── SuperLSS distributional checks ────────────────────────────────


def _amounts(seed, n=20_000):
    """Simulate two independent Gamma responses with a linear mean in ``z`` and a wavy shape in ``x``."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": np.round(rng.random(n), 3), "z": rng.random(n)})
    shape = np.exp(0.7 + 0.8 * np.sin(8 * np.pi * X["x"]))
    draws = [np.exp(5 + X["z"]) * rng.gamma(shape, 1 / shape) for _ in range(2)]
    return X, *(draw.to_numpy() for draw in draws)


def _fit_lss(X, y, *mean, scale, **kwargs):
    family = GammaLS()
    model = SuperLSS(family, family.mean(*mean), family.scale(*scale), discrete=True)
    return model.fit_reml(X, y, **kwargs)


@pytest.mark.filterwarnings("ignore::superglm.ExperimentalWarning")
def test_the_parameter_whose_curve_moves_faster_is_named():
    """A SuperLSS user whose scale curve misses a wave would miss the ``scale:x`` remedy or get savings misaligned with fresh log-likelihood."""
    X, y, fresh = _amounts(1)
    mean = sg.s("x", k=10), sg.s("z", k=10)
    model = _fit_lss(X, y, *mean, scale=[sg.s("x", k=8)])
    table = model.curve_check()
    assert list(zip(table["parameter"], table["term"], table["try"] != "")) == [
        ("scale", "x", True),
        *(
            (parameter, term, False)
            for parameter, term in zip(table["parameter"][1:], table["term"][1:])
        ),
    ]
    assert set(table["parameter"] + ":" + table["term"]) == {"scale:x", "mean:x", "mean:z"}
    flat = _fit_lss(X, y, scale=[])
    explained = 2 * np.sum(np.log(model.predict_pdf(X, y) / flat.predict_pdf(X, y)))
    assert table.attrs["explained"] == pytest.approx(explained, rel=1e-3)
    row = table.iloc[0]
    bigger = _fit_lss(X, y, *mean, scale=[sg.term("x", eval(row["try"]))])
    # Compare against twice the log-likelihood gain on an independent draw from the same law.
    saved = 2 * float(np.sum(np.log(bigger.predict_pdf(X, fresh) / model.predict_pdf(X, fresh))))
    assert abs(row["saves"] - saved) < 3 * row["saves_se"] < saved


@pytest.mark.pins_behaviour
def test_every_smooth_term_of_every_parameter_is_a_row(prices):
    """Pins the curve-check rows and baseline-solve tolerances for a ``SuperLSS`` model with ``select=True``, ``OrderedCategorical`` and numeric terms.

    A user with those terms would see missing rows or a misaligned baseline curve if this check failed.
    """
    X, y, _ = _amounts(2, 8_000)
    X["band"] = np.random.default_rng(2).choice(BANDS, len(X))
    band = sg.term("band", OrderedCategorical(order=BANDS, basis=Spline(k=6)))
    model = _fit_lss(
        X, y, sg.s("x", k=10, select=True), band, sg.term("z", sg.Numeric()), scale=[sg.s("x", k=9)]
    )
    table = model.curve_check()
    found = table[["parameter", "term"]].agg(":".join, axis=1)
    assert sorted(found) == ["mean:band", "mean:x", "scale:x"]
    assert (table["saves"].notna() | (table["note"] != "")).all()
    assert table["saves"][found == "mean:x"].notna().all()  # select=True retains its estimate.
    # Every term's internal baseline solve must reproduce the fitted curve; a scale curve agrees
    # less closely because its level comes from the smoothing criterion, whereas the solve uses
    # the likelihood.
    for made in prices:
        w, near = made.first.weight, 5e-4 if made.curve.part.index else 1e-4
        again, own = (f - np.average(f, weights=w) for f in (made.start.cells, made.curve.height))
        assert np.sqrt(w @ (again - own) ** 2) < near * np.sqrt(w @ own**2 + 1.0)


def _wave_in_one_parameter(case):
    """Return a law, its terms, 1,000 rows and fit settings whose search leaves the three-wave curve of ``x`` straight."""
    rng = np.random.default_rng(10 if case == "zeros" else 16)
    x, z = rng.uniform(size=(2, 1_000))
    X, wave = pd.DataFrame({"x": x, "z": z}), np.sin(6 * np.pi * x)
    if case != "zeros":
        y = np.sin(6 * z) + np.exp(0.22 * wave) * rng.normal(size=len(x))
        terms = {"location": [sg.s("z", k=10)], "scale": [sg.s("x", k=12)]}
        if (
            case == "hour"
        ):  # A closed curve has no line to fall back on, so the search leaves it flat.
            terms["scale"] = [sg.s("x", k=12, period=1.0)]
        return GaussianLS(), terms, X, y, {}
    claims = 1.0 + rng.poisson(np.exp(0.5 + 0.3 * np.sin(6 * z)))
    y = np.where(rng.uniform(size=len(x)) < 0.4 + 0.16 * wave, 0.0, claims)
    terms = {"mean": [sg.s("z", k=10)], "zero": [sg.s("x", k=12)]}
    given = {"initial_lambda": 1e6, "lambdas": {"mean:z#wiggle": 5.0}}
    return sg.Hurdle(sg.PoissonLS()), terms, X, y, given


@pytest.mark.parametrize(
    ("case", "curve"), [("spread", "scale:x"), ("zeros", "zero:x"), ("hour", "scale:x")]
)
def test_a_superlss_curve_lost_to_a_straight_line_is_named_with_the_refit_that_finds_it(
    case, curve, monkeypatch
):
    """Verify ``SuperLSS.curve_check`` names a curve left straight with a confirmed ``fit_reml``.

    Checks that the printed ``lambdas`` preserves caller-supplied starts, reproduces the noted REML
    criterion drop, recovers the wave, and stays silent when the confirming refit fails to improve.
    """
    from superglm.distributional.smoothing import loop

    law, terms, X, y, given = _wave_in_one_parameter(case)
    fitted = SuperLSS(law, **terms).fit_reml(X, y, **given)
    assert fitted.result_.converged
    table = fitted.curve_check()
    parameter, term = curve.split(":")
    row = table.iloc[0]
    assert (row["parameter"], row["term"]) == (parameter, term)
    assert row["try"].startswith("fit_reml(X, y, lambdas={")
    assert (table["try"] != "").sum() == 1

    # The printed call, beside the user's own settings, gives the fit the row promises.
    lambdas = json.loads(row["try"].split("lambdas=")[1].removesuffix(")"))
    assert lambdas.keys() == {*given.get("lambdas", {}), f"{curve}#wiggle"}
    refit = SuperLSS(law, **terms).fit_reml(X, y, **{**given, "lambdas": lambdas})
    criterion = [model._require_fitted().fit_state.smoothing.objective for model in (fitted, refit)]
    assert refit.result_.converged
    assert f"{criterion[0] - criterion[1]:,.1f}" in row["note"]
    grid = pd.DataFrame({"x": np.linspace(0.02, 0.98, 97), "z": 0.5})
    wave = np.sin(6 * np.pi * grid["x"].to_numpy())
    followed = [
        np.corrcoef(model.predict_link(grid)[parameter], wave)[0, 1] for model in (fitted, refit)
    ]
    assert abs(followed[0]) < 0.5 < 0.9 < followed[1]
    assert (refit.curve_check()["try"] == "").all()

    # Without a refit that confirms it, the curve is not named.
    search = fitted._require_fitted().fit_state.smoothing
    monkeypatch.setattr(loop, "fit_distributional_efs", lambda *_, **__: search)
    assert not fitted.curve_check()["try"].str.startswith("fit_reml").any()


def test_a_straight_curve_over_few_values_is_told_apart_from_places_that_differ():
    """A user with a 15-step rating would be sent to ``RandomEffect()``, or one with 80 places to a curve through them."""

    def checked(seed, values, log_scale, **start):
        rng = np.random.default_rng(seed)
        log_scale = log_scale(rng)
        at = rng.integers(0, len(values), 2_000)
        X = pd.DataFrame({"x": values[at], "z": rng.uniform(size=len(at))})
        y = np.sin(4 * X["z"]) + np.exp(log_scale[at]) * rng.normal(size=len(at))
        terms = {"location": [sg.s("z", k=10)], "scale": [sg.s("x", k=12)]}
        table = SuperLSS(GaussianLS(), **terms).fit_reml(X, y, **start).curve_check()
        return table[table["parameter"] == "scale"].iloc[0]

    steps = np.arange(1.0, 16.0)
    wave = checked(0, steps, lambda _: 0.17 * np.sin(6 * np.pi * (steps - 0.5) / 15))
    assert wave["try"].startswith("fit_reml(X, y, lambdas={")
    assert "RandomEffect()" not in wave["note"]

    shifts, start = lambda rng: rng.normal(0.0, 0.45, 80), {"initial_lambda": 1e6}
    places = checked(4009, np.linspace(0.0, 1.0, 80), shifts, **start)
    assert places["try"] == ""
    assert "RandomEffect()" in places["note"]


def test_a_superlss_check_reads_the_rows_that_were_fitted():
    """A SuperLSS user pickling a model, dropping zero-weight rows with ``cluster=``, setting ``retain_rows=False``, or hand-editing coefficients would hit wrong results or missing errors."""
    X, y, _ = _amounts(3, 6_000)
    terms, scale = [sg.s("x", k=8), sg.s("z", k=8)], [sg.s("x", k=8)]
    model = _fit_lss(X, y, *terms, scale=scale)
    table = model.curve_check()
    pd.testing.assert_frame_equal(pickle.loads(pickle.dumps(model)).curve_check(), table)
    assert (model.curve_check(k=20)["try"] == "Spline(k=20)").all()
    # Zero-weight rows are excluded while caller cluster labels still align with the original input rows.
    pair, extra = np.arange(len(X)) // 2, 50
    more = pd.concat([X.iloc[:extra], X], ignore_index=True)
    padded = _fit_lss(
        more,
        np.concatenate([y[:extra], y]),
        *terms,
        scale=scale,
        sample_weight=np.repeat([0.0, 1.0], [extra, len(X)]),
    )
    one = model.curve_check(cluster=pair)
    other = padded.curve_check(cluster=np.concatenate([np.full(extra, 0), pair]))
    for column in ("saves", "saves_se"):
        np.testing.assert_allclose(other[column], one[column], rtol=1e-3, atol=1e-3)
    assert not np.allclose(one["saves_se"], table["saves_se"], rtol=1e-3)
    with pytest.raises(RuntimeError, match="retain_rows=True"):
        _fit_lss(X, y, *terms, scale=scale, retain_rows=False).curve_check()
    beta = 1.1 * model._require_fitted().coefficients
    edited = model._with_revised_coefficients(
        beta, edited_terms=["mean:x", "mean:z", "scale:x"], X_train=X
    )
    with pytest.raises(RuntimeError, match="edited by hand"):
        edited.curve_check()


# ── Chunking, smoothing, thresholds and edge paths ────────────────


def _same(one, other):
    pd.testing.assert_frame_equal(one, other, rtol=1e-6, atol=1e-3, check_exact=False)


def test_rows_read_in_blocks_give_the_table_one_reading_gives(monkeypatch):
    """A user fitting more rows than one streaming block would get different results across block boundaries for GLM, clustered GLM or SuperLSS."""
    X, y, _ = _ages(1, 6_000, _wave)
    X["band"] = np.digitize(X["age"], [30, 50, 65]).astype(str)
    model, trips = _fit(X, y, age=Spline(k=10), band=Categorical()), np.arange(len(X)) // 3
    parts, weight = [sg.s("x", k=8)], 1.0 + np.arange(3_000) % 3
    amounts = _fit_lss(*_amounts(1, 3_000)[:2], *parts, scale=parts, sample_weight=weight)

    def tables():
        return [
            model.curve_check(k=20),
            model.curve_check(k=20, cluster=trips),
            amounts.curve_check(k=20),
        ]

    whole = tables()
    # One cluster per row must match unclustered estimates.
    _same(model.curve_check(k=20, cluster=np.arange(len(X))), whole[0])
    monkeypatch.setattr(curve_diagnostics, "_BLOCK", 1_000)
    for one, other in zip(tables(), whole, strict=True):
        _same(one, other)


def test_the_rows_are_read_once_for_all_curves_and_again_for_the_one_told(monkeypatch):
    """A user checking a multi-curve model would pay redundant row passes on silent curves or spawn extra BLAS threads."""
    monkeypatch.delenv("SUPERGLM_BLAS_THREADS", raising=False)
    capped, read = [], curve_diagnostics._GlmRows.read

    def counted(self, *args):
        capped.append(_blas_threads._active_scopes > 0)
        return read(self, *args)

    monkeypatch.setattr(curve_diagnostics._GlmRows, "read", counted)
    X, y, _ = _ages(1, 30_000, _wave)
    others = np.random.default_rng(1).random((len(X), 5))
    X = X.join(pd.DataFrame(others, columns=list("abcde")))
    model = _fit(X, y, age=Spline(k=10), **{name: Spline(k=10) for name in "abcde"})
    assert (model.curve_check()["try"] != "").sum() == 1
    assert len(capped) <= 5
    # Every row read runs inside the solver_blas_threads scope.
    assert all(capped)


@pytest.mark.parametrize(
    ("family", "how"),
    [
        ("poisson", {"kind": "cr_cardinal"}),
        ("poisson", {"select": True}),
        ("poisson", {"lambda_policy": LambdaPolicy.fixed(10.0)}),
        (sg.families.tweedie(1.5), {}),
        (sg.families.nb2(2.0), {}),
    ],
    ids=["cr_cardinal", "select", "smoothing fixed", "Tweedie", "negative binomial"],
)
def test_a_size_saves_what_a_refit_takes_off_its_own_rows(family, how):
    """A user checking cardinal splines, ``select=True``, fixed lambda, Tweedie or NB2 would get savings disagreeing with refit deviance drops."""
    X, _, mean = _ages(3, 3_000, lambda age: 2 + _wave(age))

    def fit(k):
        features = {"z": Spline(k=10), "age": Spline(k=k, **how)}
        return SuperGLM(family=family, features=features, discrete=True).fit_reml(X, mean)

    model, bigger = fit(10), fit(25)
    row = _row(model.curve_check(k=25), "age")
    assert (row["k"], row["try"]) == (10, "Spline(k=25)")
    saved = model.result.deviance - bigger.result.deviance
    assert row["saves"] == pytest.approx(saved, rel=0.03)


@pytest.mark.parametrize("missing", ["level", "average"])
def test_a_blank_row_has_no_place_on_the_curve(missing):
    """``curve_check()`` evaluates deviance savings without treating averaged blank rows as points on the curve.

    Includes ``select=True``, where the curve's average basis row is non-zero and corresponds to no column value.
    """
    X, _, mean = _ages(3, 3_000, lambda age: 2 + _wave(age))
    blank = np.random.default_rng(4).random(len(X)) < 0.15
    mean[blank] *= 2.0
    X.loc[blank, "age"] = np.nan

    def fit(k):
        features = {"z": Spline(k=10), "age": Spline(k=k, select=True, missing=missing)}
        return SuperGLM(family="poisson", features=features, discrete=True).fit_reml(X, mean)

    model, bigger = fit(10), fit(25)
    saved = model.result.deviance - bigger.result.deviance
    assert _row(model.curve_check(k=25), "age")["saves"] == pytest.approx(saved, rel=0.03)


def test_blank_rows_far_from_the_average_do_not_change_what_to_type():
    """Averaged blank rows with elevated claims do not mislead ``curve_check()`` into recommending a per-value random level instead of a larger spline."""
    X, _, mean = _ages(3, 12_000, lambda age: 0.5 * np.exp(-0.5 * ((age - 47) / 2.5) ** 2))
    blank = np.random.default_rng(4).random(len(X)) < 0.15
    claims = np.random.default_rng(5).poisson(np.where(blank, 3.0 * mean, mean)).astype(float)

    def advice(rows, **missing):
        frame = X.assign(age=X["age"].where(~blank))[rows]
        features = {"z": Spline(k=10), "age": Spline(k=6, **missing)}
        model = SuperGLM(family="poisson", features=features, discrete=True)
        return _row(model.fit_reml(frame, claims[rows]).curve_check(), "age")["try"]

    asked = advice(~blank)
    assert asked.startswith("Spline(k=")
    assert advice(np.full(len(X), True), missing="average") == asked


@pytest.mark.parametrize(
    ("fit", "how"),
    [
        ("fit_reml", {"kind": "ps", "m": (1, 2)}),
        ("fit_reml", {"kind": "ps", "m": (1, 2, 3)}),
        ("fit_ncv", {}),
    ],
    ids=["two penalties", "three penalties", "fit_ncv"],
)
def test_a_size_is_smoothed_as_its_refit_is(fit, how):
    """A user checking multi-order P-splines or ``fit_ncv`` fits on noisy data would get savings that disagree with how the refit smooths."""
    X, y, _ = _ages(2, 6_000, lambda age: 1.5 + 3 / 7 * _wave(age))

    def made(k):
        spec = Spline(k=k, **how)
        model = SuperGLM(family="poisson", features={"age": spec}, discrete=fit == "fit_reml")
        return getattr(model, fit)(X[["age"]], y)

    model = made(10)
    small, big = model.result, made(25).result
    saved = small.deviance - big.deviance - 2 * (big.effective_df - small.effective_df)
    assert model.curve_check(k=25)["saves"][0] == pytest.approx(saved, rel=0.05)


def test_values_are_told_strongest_first_after_those_held_off_already():
    """A user who already held off one value would lose it from ``specials=`` or get remaining values out of strength order."""
    X, y, _ = _ages(0, 30_000, lambda age: 2 + 0.5 * np.isin(age, [35, 45]) + 1.8 * (age == 60))
    typed, spec = _held_off({"try": 'specials=["35"]'}, X, "age")
    row = _row(_fit(typed, y, age=spec).curve_check(), "age")
    assert row["try"] == 'specials=["35", "60", "45"]'


def test_bands_are_told_by_their_labels_and_a_size_they_can_carry():
    """A user with an ``OrderedCategorical`` whose labels do not sort alphabetically would see misordered values or a basis size above its level count."""
    rng = np.random.default_rng(3)
    names = [f"band {i}" for i in range(20)]
    X = pd.DataFrame({"band": rng.integers(0, 20, 20_000), "z": rng.random(20_000)})
    typed = X.assign(band=np.array(names)[X["band"]])

    def fit(log_rate, k):
        spec = OrderedCategorical(order=names, basis=Spline(k=k))
        return _fit(typed, np.exp(log_rate), band=spec)

    odd = fit(1 + 0.6 * (X["band"] == 7), 6)
    assert _row(odd.curve_check(), "band")["try"] == 'specials=["band 7"]'
    wave = 1 + 0.4 * np.sin(2 * np.pi * X["band"] / 5)
    model = fit(wave, 6)
    # Ordered positions follow ``order=``, not lexicographical label order.
    assert _row(model.curve_check(), "band")["try"] == "Spline(k=12)"
    row = _row(model.curve_check(k=60), "band")
    # Twenty ordered levels carry at most 19 interior knots (k=21); larger k requests clamp cleanly.
    assert row["try"] == "Spline(k=21)"
    saved = model.result.deviance - fit(wave, 21).result.deviance
    assert row["saves"] == pytest.approx(saved, rel=0.05)


def test_a_curve_without_a_figure_says_why(monkeypatch):
    """A user with an unchecked curve (legacy basis, multi-order SuperLSS, capped bins, linked rule, absorbed column, repaired shape, flat curve or failed QP) would get a crash or blank note instead of the reason."""
    X, y, _ = _ages(1, 8_000, _wave)
    X["each"] = X["age"].astype(int).astype(str)
    beside = _fit(X, y, age=Spline(k=10), each=Categorical())
    repaired = _fit(X, y, age=Spline(k=10, constraint=Constraint.postfit.increasing))
    repaired = repaired.apply_shape_postfit(X)
    rising = sg.s("age", k=10, constraint=INCREASING).jump(at=40)
    over_a_jump = SuperGLM(family="poisson", terms=[rising], discrete=True)
    falling = _curve(X["age"], np.exp(2 - 0.02 * X["age"]), Spline(k=10, constraint=INCREASING))
    most = Spline(k=20, n_bins=60, knot_strategy="quantile_tempered")
    X["fine"] = X["age"] + X["z"]
    full = _fit(X.drop(columns="age").rename(columns={"fine": "age"}), y, age=most)
    # Simulate a legacy saved model whose discretized matrix stores no B_unique basis.
    old = _fit(X, y, age=Spline(k=10))
    blocks, own = list(old._dm.group_matrices), [g.feature_name for g in old._groups].index("age")
    blocks[own] = DiscretizedSCOPGroupMatrix(
        blocks[own].B_unique @ blocks[own].R_inv, blocks[own].bin_idx
    )
    old._dm.group_matrices = tuple(blocks)
    # Multi-order SuperLSS splines are left unchecked when REML chooses smoothing.
    orders = _fit_lss(X, y + 1.0, sg.s("age", kind="ps", k=10, m=(1, 2)), scale=[])
    for model, why in (
        (old, curve_diagnostics._UNREAD),
        (orders, curve_diagnostics._ORDERS),
        (full, curve_diagnostics._NO_SIZE),
        (over_a_jump.fit_reml(X, y), curve_diagnostics._LINKED),
        (beside, curve_diagnostics._EXPLAINED),
        (repaired, curve_diagnostics._REPAIRED),
        (falling, curve_diagnostics._LEFT_OUT),
    ):
        row = model.curve_check().set_index("term").loc["x" if model is falling else "age"]
        assert np.isnan(row["saves"]) and row["note"].startswith(why)
    # Fixed lambdas need no smoothing search, so multi-order SuperLSS curves still evaluate.
    given = orders.fit(X, y + 1.0, lambdas=orders._require_fitted().lambdas)
    assert np.isfinite(given.curve_check()["saves"][0])
    # A non-convergent constrained QP reports _FAILED rather than aborting the whole table.
    solve = constrained_qp.solve_constrained_qp
    monkeypatch.setattr(
        constrained_qp, "solve_constrained_qp", lambda *a: replace(solve(*a), converged=False)
    )
    model = _curve(X["age"], np.exp(0.02 * X["age"]), Spline(k=10, constraint=INCREASING))
    assert model.curve_check()["note"][0].startswith(curve_diagnostics._FAILED)


@pytest.mark.parametrize(("spread", "noted"), [(1.0, True), (0.2, True), (0.14, False)])
def test_levels_are_said_in_the_note_with_what_a_refit_with_them_saves(
    spread, noted, prices, monkeypatch
):
    """A user seeing the RandomEffect note would get an inaccurate saving or see the note when random levels fail the two-SE threshold."""
    monkeypatch.setattr(curve_diagnostics, "_PLACES", "{}|{}")
    rng = np.random.default_rng(1)
    town = np.repeat(np.arange(600), 33)
    X = pd.DataFrame({"density": rng.uniform(0, 10, 600)[town], "z": rng.random(len(town))})
    level = rng.normal(0, spread, 600)[town]
    y = rng.poisson(0.3 * np.exp(0.03 * X["density"] + level)).astype(float)
    model = _fit(X, y, density=Spline(k=10), discrete=False)
    row = _row(model.curve_check(), "density")
    assert row["try"] == ""
    if noted:
        levels = {"density": Spline(k=10), "town": RandomEffect()}
        refit = _fit(X.assign(town=town.astype(str)), y, **levels).result
        saved = model.result.deviance - refit.deviance
        saved -= 2 * (refit.effective_df - model.result.effective_df)
        assert float(row["note"].split("|")[1]) == pytest.approx(saved, rel=0.03)
    else:
        # Above ten dispersions, but still under two standard errors.
        each = prices[-1].one_step("", prices[-1].level_each)[0]
        assert row["note"] == "" and 10 < each.saving < 2 * each.error


def test_a_value_is_not_named_because_its_few_rows_hold_no_large_count():
    """A user with heavy-tailed counts or amounts would get false ``specials=`` alarms on sparse cells that happen to contain no large value."""
    x, y = np.repeat(np.arange(60.0), 100), np.tile(np.repeat([19.0, 0.0, 1.0], [10, 72, 18]), 60)
    few = (x != 30) | (np.arange(len(x)) % 100 >= 60)
    assert _curve(x[few], y[few], Spline(k=10)).curve_check()["try"][0] == ""
    # Same noise floor check on heavy-tailed SuperLSS Gamma amounts.
    x, y = np.repeat(np.arange(40.0), 100), np.tile(np.repeat([40.0, 1.0], [10, 90]), 40)
    few = (x != 20) | (np.arange(len(x)) % 100 >= 60)
    amounts = _fit_lss(pd.DataFrame({"x": x[few]}), y[few], sg.s("x", k=8), scale=[])
    assert amounts.curve_check()["try"][0] == ""


@pytest.mark.parametrize(
    ("level", "wave", "spread", "weight", "why_not"),
    [
        (0.27, 0.01, 0.0, 400.0, "ten dispersions"),
        (0.27, 0.01, 0.0, 1_000.0, None),
        (0.27, 0.01, 1.0, 3_000.0, "a share of the deviance"),
        (0.27, 0.01, 0.3, 3_000.0, None),
        (4.0, 0.13, 0.5, 1.0, "two errors"),
        (4.0, 0.3, 0.5, 1.0, None),
    ],
)
def test_a_gain_is_told_past_ten_dispersions_and_the_other_two_rules(
    level, wave, spread, weight, why_not
):
    """A user would see trivial or noisy ``try`` entries if any of the three thresholds (10 dispersions, 0.01% of deviance, 2 SEs) were skipped."""
    age = np.clip(np.round(np.random.default_rng(3).normal(45, 14, 600)), 18, 85)
    X, side = pd.DataFrame({"age": np.tile(age, 2)}), np.repeat([-1.0, 1.0], 600)
    mean = level * np.exp(wave * np.sin(2 * np.pi * X["age"] / 11))
    model = SuperGLM(
        family="poisson",
        features={"age": Spline(k=10)},
        weight_semantics="frequency",
        spline_penalty=1e-6,
        selection_penalty=0,
        discrete=True,
    )
    model.fit(X, mean * (1 + spread * side), sample_weight=np.full(len(X), weight))
    row = model.curve_check().iloc[0]
    needed = {
        "ten dispersions": 10,
        "a share of the deviance": 1e-4 * model.result.deviance,
        "two errors": 2 * row["saves_se"],
    }
    short_of = [rule for rule, least in needed.items() if row["saves"] < least]
    assert short_of == ([why_not] if why_not else [])
    assert bool(row["try"]) is (why_not is None)


def test_a_value_whose_settled_figure_is_below_the_floor_is_not_told(prices):
    """A user would be told to hold off a sparse value whose first-step saving exceeds 10 dispersions even though its settled saving falls below 10."""
    x = np.repeat(np.arange(40.0), 40)
    model = _curve(x, np.where(x == 20, 0.055, 0.0025), Spline(k=6))
    assert model.curve_check()["try"][0] == ""
    assert prices[-1].held_off()[0].saving > 20


@pytest.mark.parametrize(("period", "k"), [(9, 80), (27, 40)])
def test_the_fewest_functions_near_the_best_refit_are_told(period, k):
    """A user would be told an unnecessarily large basis size if the check did not pick the smallest ``k`` reaching 90% of the best size's saving."""
    X = pd.DataFrame({"x": np.random.default_rng(3).integers(0, 240, 4_000) * 1.0})
    mean = np.exp(0.5 + 0.5 * np.sin(2 * np.pi * X["x"].to_numpy() / period))

    def fit(k):
        model = SuperGLM(family="poisson", features={"x": Spline(k=k)}, discrete=True)
        return model.fit_reml(X, mean)

    model = fit(10)
    half, enough, most = (
        model.result.deviance - fit(size).result.deviance for size in (k // 2, k, 160)
    )
    assert half < 0.9 * most < enough
    row = model.curve_check().iloc[0]
    assert row["try"] == f"Spline(k={k})"
    assert row["saves"] == pytest.approx(enough, rel=0.03)


@pytest.mark.parametrize(
    ("step", "told", "other"),
    [(0.5, 'specials=["31"]', "Spline(k=40)"), (0.4, "Spline(k=20)", "")],
    ids=["near what a size saves", "far from it"],
)
def test_values_come_first_only_near_what_a_size_saves(monkeypatch, step, told, other):
    """A user with both a wave and a displaced value would get ``specials=`` ahead of a much stronger size, miss the competing-size note, or fail to fall back when ``specials=`` does not settle."""
    monkeypatch.setattr(curve_diagnostics, "_OTHER", "{}|{}|{}")
    x = np.repeat(np.arange(60.0), 200)
    mean = np.exp(1 + 0.12 * np.sin(2 * np.pi * x / 12) + step * (x == 31))
    model = _curve(x, mean, Spline(k=10))
    row = model.curve_check().iloc[0]
    text, *figure = row["note"].split("|")
    assert (row["try"], text) == (told, other)
    if other:
        saved = model.result.deviance - _curve(x, mean, eval(other)).result.deviance
        assert float(figure[0]) == pytest.approx(saved, rel=0.05) and saved > row["saves"]
        # Fall back to the larger basis size when the held-off remedy fails to settle.
        prices = curve_diagnostics._Prices
        carried, lost = prices.carried, {"saving": np.nan, "error": np.nan}
        monkeypatch.setattr(
            prices, "carried", lambda *a: replace(carried(*a), **lost if a[1].values else {})
        )
        assert model.curve_check()["try"][0] == other


@pytest.mark.filterwarnings("ignore::superglm.ExperimentalWarning")
def test_a_superlss_check_reads_weights_fixed_smoothing_and_claims_cut_at_a_limit(monkeypatch):
    """A SuperLSS user with frequency weights, fixed ``lambdas=``, bin caps or right-censored responses would get mismatched savings or wrong observed information."""
    X, y, fresh = _amounts(1, 6_000)
    X["x"] = X["x"].round(2)
    family, times = GammaLS(), np.random.default_rng(1).integers(1, 4, len(X))

    def model(k=8, **how):
        parts = family.mean(sg.s("z", k=5)), family.scale(sg.s("x", k=k))
        return SuperLSS(family, *parts, discrete=True, **how)

    def scale(fitted, k=25):
        return fitted.curve_check(k=k).set_index("parameter").loc["scale", ["saves", "saves_se"]]

    # Frequency weight 3 must match three replicated rows.
    index = np.repeat(np.arange(len(X)), times)
    weighted = model(weight_semantics="frequency").fit_reml(X, y, sample_weight=1.0 * times)
    repeated = model().fit_reml(X.iloc[index].reset_index(drop=True), y[index])
    np.testing.assert_allclose(scale(weighted), scale(repeated), rtol=1e-3)

    # Fixed lambdas keep the wave heavily smoothed instead of re-optimising smoothing.
    free = model(n_bins=60).fit_reml(X, y)
    heavy = {name: 1e6 * value for name, value in free._require_fitted().lambdas.items()}
    assert scale(model().fit(X, y, lambdas=heavy))["saves"] < 20 < scale(free)["saves"]
    # Candidate sizes cap at one-third of n_bins, and the floor scales with likelihood row count.
    assert (free.curve_check(k=60)["try"] == "Spline(k=20)").all()
    assert (free.curve_check()["try"] != "").any()
    with monkeypatch.context() as patch:
        patch.setattr(curve_diagnostics, "_DEVIANCE_SHARE", 1.0)
        assert (free.curve_check()["try"] == "").all()

    # Right-censored fits lack expected Fisher information and use observed negative Hessian instead.
    limit = np.quantile(y, 0.8)

    def cut(k):
        return model(k).fit_reml(X, np.minimum(y, limit), censored=y > limit)

    def fits(fitted):
        whole = np.log(fitted.predict_pdf(X, np.minimum(fresh, limit)))
        return np.where(
            fresh > limit, np.log1p(-fitted.predict_cdf(X, np.full(len(X), limit))), whole
        )

    small = cut(8)
    said, saved = scale(small), 2 * float(np.sum(fits(cut(25)) - fits(small)))
    # Combine estimate SE with fresh-draw log-likelihood variance (roughly 4 * saving).
    assert abs(said["saves"] - saved) < 2 * np.hypot(said["saves_se"], 2 * np.sqrt(saved)) < saved
    # Verify observed working information equals minus the central-difference derivative of the score.
    rows, step = curve_diagnostics._LssRows(small._require_fitted()), 1e-4
    for index in (0, 1):
        below, here, above = (
            rows.read(slice(0, len(X)), index, np.full(len(X), shift))[0][index]
            for shift in (-step, 0.0, step)
        )
        falls = (below[0] - above[0]) / (2 * step)
        np.testing.assert_allclose(here[1], falls, rtol=1e-5, atol=1e-5)


def test_amounts_above_a_deductible_are_read_though_a_cell_can_have_negative_information():
    """A SuperLSS user fitting left-truncated severity data would get NumPy warnings or non-finite savings where observed cell information turns negative."""
    rng = np.random.default_rng(1)
    x, chance = rng.random(4_500).round(3), rng.normal(size=4_500)
    scale = np.exp(-0.3 + 0.4 * np.sin(8 * np.pi * x))
    y, law = np.exp(5 + 0.3 * np.sin(6 * x) + scale * chance), LogNormalLS()
    paid = np.flatnonzero(y > 120)[:1_500]
    model = SuperLSS(law, law.mean(sg.s("x", k=8)), law.scale(sg.s("x", k=8)), discrete=True)
    model.fit_reml(pd.DataFrame({"x": x[paid]}), y[paid], truncation=(120.0, None))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(model.curve_check()["saves"]).all()


def test_amounts_are_held_against_their_own_dispersion():
    """A user fitting heteroscedastic Gaussian amounts would get a false ``specials=`` call on a low-variance region if the saving were not floored at 10 dispersions."""
    x, side = np.tile(np.repeat(np.arange(30.0), 20), 2), np.repeat([-1.0, 1.0], 600)
    X = pd.DataFrame({"x": x})
    y = 800 + 60 * (x == 5) + side * np.where(x < 15, 30, 400)
    model = SuperGLM(family="gaussian", features={"x": Spline(k=8)}).fit_reml(X, y)
    assert 40 * 60**2 < 2 * model.result.phi and not model.curve_check()["try"][0]
    assert curve_diagnostics._glm_book(model, None).floor == 10 * model.result.phi


def test_amounts_are_smoothed_against_the_scale_their_refit_uses():
    """A user checking a Gamma model on heavy-tailed amounts would get savings out of line with a refit if REML used Pearson dispersion instead of the REML scale."""
    x = np.repeat(np.arange(40.0), 200)
    y = np.exp(0.2 * np.sin(2 * np.pi * x / 10) + 1.5 * _by_formula(8_000, 0, law=norm))
    small, big = (_curve(x, 1_000 * y, Spline(k=k), family="gamma") for k in (10, 25))
    cost = 2 * small.result.phi * (big.result.effective_df - small.result.effective_df)
    row = small.curve_check(k=25).iloc[0]
    judged = small.result.deviance - big.result.deviance - cost
    assert row["saves"] == pytest.approx(judged, abs=row["saves_se"] / 4)


@pytest.mark.parametrize("cut", [40, 2_000], ids=["one value a bin", "several"])
def test_a_skewed_column_is_told_knots_where_its_rows_are(cut):
    """A user with a skewed column would be told ``quantile_tempered`` on compressed bins (whose refit knots differ) instead of explicit rounded ``knots=``."""
    rng = np.random.default_rng(1)
    each = np.round(np.exp(rng.normal(10, 1.4, cut)), -2)
    X = pd.DataFrame({"sum": each[rng.integers(0, cut, 5_000)], "z": 0.5 * (np.arange(5_000) % 2)})
    mean = np.exp(1 + 0.4 * np.sin(1.5 * np.log(X["sum"])))
    model = _fit(X, mean, sum=Spline(k=10))
    row = _row(model.curve_check(), "sum")
    if cut == 40:
        assert row["try"] == 'Spline(k=10, knot_strategy="quantile_tempered")'
    else:
        knots = np.array(eval(row["try"])._explicit_knots)
        assert len(knots) == 8 and np.array_equal(knots, np.round(knots, -1))
    saved = model.result.deviance - _fit(X, mean, sum=eval(row["try"])).result.deviance
    assert row["saves"] == pytest.approx(saved, rel=0.05)


# ── Output syntax for values, knots and spline kinds ──────────────


def _curve(x, y, spec, family="poisson", **fit):
    """Fit a single-curve ``SuperGLM`` on column ``x``."""
    model = SuperGLM(family=family, features={"x": spec}, discrete=True)
    return model.fit_reml(pd.DataFrame({"x": x}), y, **fit)


@pytest.mark.parametrize("kind", ["decimals", "ordered by number", "ordered by text"])
def test_values_are_told_as_the_column_holds_them(kind):
    """A user copying ``specials=`` for decimals, integer-labelled or text-labelled ordered columns would hit a build error if labels were formatted wrongly."""
    at = np.repeat(np.arange(150), 40)
    mean = np.exp(1 + 0.8 * np.isin(at, [30, 100]))
    decimals, odd = np.sort(np.random.default_rng(5).uniform(0, 10, 150)), [30, 100]
    labels = {"decimals": decimals, "ordered by number": np.arange(150)}.get(
        kind, np.arange(150).astype(str)
    )
    values = {label: float(place) for place, label in enumerate(labels.tolist())}
    spec = (
        Spline(k=10)
        if kind == "decimals"
        else OrderedCategorical(values=values, basis=Spline(k=10))
    )
    X = pd.DataFrame({"x": labels[at], "z": 0.5 * (np.arange(len(at)) % 2)})
    model = _fit(X, mean, x=spec)
    row = _row(model.curve_check(), "x")
    named = (
        [f"{decimals[place]:.10g}" for place in odd] if kind == "decimals" else labels[odd].tolist()
    )
    told = eval(row["try"].removeprefix("specials="))
    assert sorted(told, key=str) == sorted(named, key=str)
    if kind == "decimals":
        typed, spec = _held_off(row, X, "x")
    else:
        typed, spec = X, OrderedCategorical(values=values, basis=Spline(k=10), specials=told)
    saved = model.result.deviance - _fit(typed, mean, x=spec).result.deviance
    assert row["saves"] == pytest.approx(saved, rel=0.05)


def test_knots_between_typed_ones_are_rounded_to_their_gaps():
    """A user with explicit knots on a large offset scale (1,000,000 to 1,000,059) would see new knots collapse onto one point if rounded to six significant figures."""
    x = 1_000_000 + np.repeat(np.arange(60.0), 100)
    mean = np.exp(1 + 0.5 * np.sin(2 * np.pi * x / 12))
    model = _curve(x, mean, Spline(knots=[1_000_015, 1_000_030, 1_000_045]))
    row = model.curve_check().iloc[0]
    saved = model.result.deviance - _curve(x, mean, eval(row["try"])).result.deviance
    assert row["saves"] == pytest.approx(saved, rel=0.05) and row["saves"] > 100


@pytest.mark.parametrize("kind", ["ns", "ps"])
def test_a_penalty_for_even_knots_is_told_no_other(kind):
    """A user with a natural spline or a P-spline whose penalty order exceeds its degree would be told uneven knots that refitting refuses."""
    x = np.exp(np.random.default_rng(11).normal(0, 0.6, 6_000)).round(2)
    mean = np.exp(1 + 0.35 * np.sin(3 * np.log(x)))
    assert "knots=" in _curve(x, mean, Spline(k=10)).curve_check()["try"][0]
    how = {"kind": kind} | ({"degree": 1, "m": 2} if kind == "ps" else {})
    model = _curve(x, mean, Spline(k=10, **how))
    row = model.curve_check().iloc[0]
    assert row["try"].startswith("Spline(k=") and "knot" not in row["try"]
    bigger = _curve(x, mean, Spline(**eval(f"dict({row['try'].removeprefix('Spline(')}"), **how))
    saved = model.result.deviance - bigger.result.deviance
    assert row["saves"] == pytest.approx(saved, rel=0.05)


def test_a_curve_that_would_follow_half_its_clusters_has_no_figure():
    """A user passing ``cluster=`` with 40 clusters and ``k=40`` would get a wildly overstated saving instead of NaN and ``_FEW_CLUSTERS``."""
    rng = np.random.default_rng(501)

    def model(clusters, rows):
        x = np.repeat(np.arange(float(clusters)), rows)
        level = np.repeat(rng.normal(size=clusters), rows)
        return x, _curve(x, 1 + level + rng.normal(size=len(x)), Spline(k=6), family="gaussian")

    for clusters, rows, figure in ((40, 100, False), (1_200, 5, True)):
        x, fitted = model(clusters, rows)
        row = fitted.curve_check(k=40, cluster=x).iloc[0]
        assert np.isfinite(row["saves"]) == figure
        assert (row["note"] == curve_diagnostics._FEW_CLUSTERS) != figure

    # The limit holds where the curve settles (10.1 degrees of freedom), not one step from the fit (9.9).
    rng = np.random.default_rng(16)
    x, z = rng.uniform(size=(2, 1_000))
    X = pd.DataFrame({"x": x, "z": z})
    y = np.sin(6 * z) + np.exp(0.4 * np.sin(6 * np.pi * x)) * rng.normal(size=len(x))
    spread = SuperLSS(GaussianLS(), location=[sg.s("z", k=10)], scale=[sg.s("x", k=5)])
    spread.fit_reml(X, y, initial_lambda=1.0)
    table = spread.curve_check(k=12, cluster=np.arange(len(x)) % 20).set_index("parameter")
    assert table.loc["scale", "note"] == curve_diagnostics._FEW_CLUSTERS
