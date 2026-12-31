"""Tests for AIC, AICc, BIC, EBIC and the parameter counts behind them.

Checks the smoothing's part against independent references with no superglm
formula: closed-form balanced designs, mgcv's ``bam()``
(``tests/oracles/aic_count_reference.R``) and finite-difference refits. Checks
the criteria and whole parameter count on a deterministic formula book against
glmmTMB, MASS, gamlss and mgcv's ``gam()``, including per-row refits
(``tests/oracles/aic_engines_reference.R``).
"""

from __future__ import annotations

import copy
import gc
import html
import lzma
import pickle
import re
import warnings
import weakref
from functools import partialmethod
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    Constraint,
    LambdaPolicy,
    NegativeBinomial,
    Numeric,
    OrderedCategorical,
    RandomEffect,
    SeparationWarning,
    Spline,
    SuperGLM,
    Tweedie,
)
from superglm.editor import EditorSession
from superglm.editor.evaluation import EvaluationDataset
from superglm.editor.metrics import compute_dataset_metrics
from superglm.editor.summaries import summary_payload
from superglm.export.summary import build_summary_export_payload
from superglm.inference.information import (
    CountedParameters,
    _formed_shares,
    counted_parameters,
    ebic_term,
    information_criteria,
)
from superglm.inference.summary import ModelSummary, information_notes
from superglm.model.fit_state import fitted_lambda2
from superglm.model.telemetry_ops import edf_by_term, metrics_for_logging
from superglm.stats.model_tests import vuong_test

BOOKS = Path(__file__).parent / "fixtures" / "aic_count_books.npz"
TIGHT = {"reml_tol": 1e-10, "pirls_tol": 1e-12, "max_reml_iter": 300}


def _book(name: str) -> pd.DataFrame:
    with np.load(BOOKS) as stored:
        book = {
            key.removeprefix(f"{name}_"): stored[key].astype(np.float64)
            for key in stored.files
            if key.startswith(f"{name}_")
        }
    return pd.DataFrame(book | ({"g": book["g"].astype(int).astype(str)} if "g" in book else {}))


def _smoothing(model) -> float:
    return sum(counted_parameters(model).smoothing.values())


def _age_curve():
    return Spline(kind="cr", knots=[27, 33, 40, 48, 57, 66], boundary=(20, 78))


def _made_book() -> pd.DataFrame:
    """Build 24 driver ages across 10 regions deterministically with no random draw."""
    age, region = np.divmod(np.arange(240), 10)
    age, row = 20.0 + 58.0 * age / 23.0, np.arange(240)
    one, two = np.sqrt(2) * np.sin(2.3 * row**2 + row), np.sqrt(2) * np.sin(1.7 * row**2 + 3 * row)
    exposure, effect = 6.0 + 7 * row % 11, 0.35 * np.sin(2.1 * region + 0.4)
    curve = 0.9 * np.exp(-(age - 20.0) / 9.0) + 0.25 * np.cos(age / 9.0)
    mean = exposure * np.exp(-1.1 + curve + effect)
    claims = np.maximum(np.round(mean + np.sqrt(mean) * one), 0.0)
    size = np.exp(7.0 + 0.4 * curve + 0.5 * effect + 0.55 * two)
    columns = {
        "age": age,
        "region": np.char.add("r", region.astype(str)),
        "exposure": exposure,
        "claims": claims,
        "claims_free": np.where(region >= 8, 0.0, claims),
        "spread_claims": np.round(mean * np.exp(0.7 * two - 0.2)),
        "size": np.round(size, 4),
        "cost": np.round(np.where(claims > 1, (claims - 1) * size / 1000.0, 0.0), 4),
    }
    return pd.DataFrame(columns)


def test_the_formulas_at_counts_worked_by_hand():
    """AIC, BIC, AICc and EBIC must match hand-worked formulas, with AICc ``inf`` at ``n <= aic_df + 1``."""
    line = CountedParameters(2.0, {}, ("dispersion",))
    by_hand = {"aic": 93.2, "bic": 87.2 + 3 * np.log(60), "aicc": 93.2 + 24 / 56}
    assert information_criteria(-43.6, line, 60) == pytest.approx(by_hand, rel=1e-14)
    curves = CountedParameters(2.5, {"x": 0.75, "z": -0.25}, ("dispersion", "p"))
    assert (curves.aic_df, curves.bic_df) == (5.0, 4.5)
    assert information_criteria(-1.0, CountedParameters(4.0), 5)["aicc"] == np.inf
    # Spare room within sqrt(eps) * n counts as zero (inf); genuine room (0.001) stays finite.
    rounded, room = CountedParameters(4.0 - 4e-14), CountedParameters(3.999)
    assert information_criteria(-1.0, rounded, 5)["aicc"] == np.inf
    by_hand = 2.0 + 2 * 3.999 + 2 * 3.999 * 4.999 / 0.001
    assert information_criteria(-1.0, room, 5)["aicc"] == pytest.approx(by_hand, rel=1e-9)
    assert ebic_term(10, 3) == pytest.approx(np.log(120), rel=1e-12)


def test_a_straight_line_has_the_textbook_aicc():
    """An unpenalised Gaussian straight line must match textbook AICc counting variance as a parameter."""
    n, x = 60, np.linspace(0.0, 1.0, 60)
    y = 1.0 + 2.0 * x + np.sin(2.4 * np.arange(n))
    rss = np.sum((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2)
    textbook = n * (np.log(2 * np.pi * rss / n) + 1) + 2 * 3 + 2 * 3 * 4 / (n - 3 - 1)
    X = pd.DataFrame({"x": x, "z": x**2})
    model = SuperGLM(family="gaussian", features={"x": Numeric()}).fit(X, y)
    assert model.metrics(X, y).aicc == pytest.approx(textbook, abs=1e-9)
    assert model.summary()._info["aicc"] == pytest.approx(textbook, abs=1e-9)
    # Three coefficients plus dispersion (4 parameters): 5 rows leave denom 0, 4 rows leave -1.
    for step in (14, 15):
        few, small = X.iloc[::step], y[::step]
        model = SuperGLM(family="gaussian", features={"x": Numeric(), "z": Numeric()})
        assert model.fit(few, small).metrics(few, small).aicc == np.inf
        assert model.summary()._info["aicc"] == np.inf


@pytest.mark.parametrize(("Z", "tol"), [(0.75, 1e-6), (0.05, 1e-5)], ids=["clear", "barely there"])
def test_a_balanced_gaussian_effect_worked_by_hand(Z, tol):
    """A balanced Gaussian random effect must match its closed-form smoothing cost ``2(1 - Z)(1 + 3/16)``.

    Here ``Z`` is ``1 - MSW/MSB`` (``0.75`` and ``0.05``); the factor ``1 + 3/16``
    accounts for estimating the dispersion alongside smoothing across 4 levels of 5 rows.
    """
    within = np.tile(np.sqrt(2.0) * np.array([1.0, -1.0, 0.0, 0.0, 0.0]), 4)
    between = np.repeat(np.sqrt(0.15 / (1 - Z)) * np.array([1.0, 1.0, -1.0, -1.0]), 5)
    X = pd.DataFrame({"g": np.repeat(list("abcd"), 5)})
    model = SuperGLM(family="gaussian", features={"g": RandomEffect()})
    counted = counted_parameters(model.fit_reml(X, 3.0 + between + within, **TIGHT))
    cost = 2 * (1 - Z) * (1 + 3 / 16)
    assert counted.fit == pytest.approx(1 + 3 * Z, abs=tol)
    assert dict(counted.smoothing) == {"g": pytest.approx(cost, abs=10 * tol)}
    assert counted.family == ("dispersion",)


@pytest.mark.parametrize(
    ("rows", "smoothing", "cost"),
    [(1, 0.1, 11 * 0.1 / 1.1), (1, 10.0, 11 * 10 / 11), (50, 50.0, 2 * 599 / 293.5)],
)
def test_the_smoothing_cannot_take_every_row_from_the_dispersion(rows, smoothing, cost):
    """Estimating dispersion with one row per level or an extreme smoothing must not divide by zero.

    With 12 levels and one row each, REML is flat and levels count as 12 free
    parameters; with 50 rows each at a fixed far-off smoothing, the absorbed rows
    are capped halfway between coefficients and rows so the count stays finite.
    """
    levels = np.repeat(np.arange(12), rows)
    y = 10 * np.sin(2.4 * levels) + 0.01 * np.cos(np.arange(12 * rows))
    X = pd.DataFrame({"g": np.char.add("L", levels.astype(str))})
    effect = RandomEffect(lambda_policy=LambdaPolicy.fixed(smoothing))
    model = SuperGLM(family="gaussian", features={"g": effect}).fit_reml(X, y)
    assert _formed_shares(model, {"g"}) == {"g": pytest.approx(cost, abs=1e-6)}


def test_a_poisson_effect_worked_by_hand():
    """A balanced one-row-per-level Poisson random effect must match its closed-form EDF and smoothing cost."""
    claims = np.array([31.0, 38.0, 44.0, 47.0, 50.0, 56.0, 61.0, 73.0])
    X = pd.DataFrame({"g": list("abcdefgh")})
    model = SuperGLM(family="poisson", features={"g": RandomEffect()}).fit_reml(X, claims, **TIGHT)
    lam, W = model.reml_diagnostics()["lambdas"]["g"], model.predict(X)
    b, Z = np.log(W) - model.result.intercept, W / (W + lam)
    m, t = np.sum(Z * b) / np.sum(Z), np.sum(Z**2) / np.sum(Z)
    moved = np.sum(W * (1 - Z) ** 2 * (b - m) ** 2)
    settled = lam / 2 * (np.sum((2 * Z - 1) * b**2) - 2 * m**2 * np.sum(Z)) + 0.5 * (
        np.sum(Z * (1 - Z)) + t - 2 * np.sum((1 - Z) * Z**2) / np.sum(Z) - t**2
    )
    counted = counted_parameters(model)
    assert counted.fit == pytest.approx(1 + np.sum(Z) - t, abs=1e-6)
    assert dict(counted.smoothing) == {"g": pytest.approx(moved / settled, abs=1e-6)}
    assert counted.family == ()


@pytest.mark.parametrize(
    ("name", "family", "bam"),
    [
        ("gaussian", "gaussian", 0.3059),
        ("poisson", "poisson", 0.5967),
        ("nb", NegativeBinomial(theta=1.0), 0.5884),
        ("gamma", "gamma", 0.1553),
        ("tweedie", Tweedie(p=1.5), 0.7502),
        ("binomial", "binomial", 0.9671),
    ],
)
def test_the_smoothing_costs_what_bam_says(name, family, bam):
    """Smoothing cost for a line plus 40 random-effect levels must match mgcv 1.9-5 ``bam()`` across six families."""
    book = _book("six")
    model = SuperGLM(
        family=family,
        link="log" if name in ("gamma", "tweedie") else None,
        features={"x": Numeric(), "g": RandomEffect()},
    ).fit_reml(book, book[name])
    assert _smoothing(model) == pytest.approx(bam, abs=0.02)


@pytest.mark.parametrize(
    ("column", "family", "aic", "bic"),
    [
        # Pinned against glmmTMB 1.1.15.2 and gamlss 5.5-5.
        ("size", "gamma", 3825.952816, 3867.720483),
        # Pinned against glmmTMB 1.1.15.2, gamlss 5.5-5 and MASS 7.3-65.
        ("spread_claims", NegativeBinomial(theta="auto"), 1181.833255, 1223.600922),
        # Pinned against glmmTMB 1.1.15.2.
        ("cost", Tweedie(p=1.5), 1291.688715, 1336.937021),
    ],
)
def test_other_engines_give_the_same_aic_and_bic_with_nothing_smoothed(column, family, aic, bic):
    """Unsmoothed Gamma, auto-NB and profiled Tweedie AIC and BIC must match external ML engines."""
    book = _made_book()
    X, y = book[["age", "region"]], book[column]
    model = SuperGLM(
        family=family,
        link="log",
        features={"age": Numeric(), "region": Categorical(base="first")},
    )
    rows = {} if column == "size" else {"offset": np.log(book["exposure"])}
    if column == "cost":
        model.estimate_p(X, y, **rows)
    else:
        model.fit(X, y, **rows)
    metrics = model.metrics(X, y, **rows)
    assert (metrics.aic, metrics.bic) == pytest.approx((aic, bic), abs=1e-3)


@pytest.mark.parametrize("discrete", [False, True])
def test_the_whole_count_is_what_refits_of_another_engine_say(discrete):
    """Total ``aic_df`` and ``effective_df`` (exact and binned) must match mgcv 1.9-5 refit perturbations.

    Refitting mgcv 1.9-5 ``gam()`` under per-row perturbations gives 14.2794 total
    degrees of freedom (13.7904 at fixed smoothing).
    """
    book = _made_book()
    X, y, offset = book[["age", "region"]], book["claims"], np.log(book["exposure"])
    model = SuperGLM(
        family="poisson",
        features={"age": _age_curve(), "region": RandomEffect()},
        discrete=discrete,
    ).fit_reml(X, y, offset=offset)
    metrics = model.metrics(X, y, offset=offset)
    assert metrics.effective_df == pytest.approx(13.790435, abs=0.02 if discrete else 1e-3)
    assert metrics.aic_df == pytest.approx(14.2794, abs=0.02)


def test_levels_without_a_claim_are_counted_as_another_engine_counts_them():
    """A REML fit with two claim-free regions out of ten must match mgcv 1.9-5 ``sum(edf)`` (14.693792)."""
    book = _made_book()
    X, y, offset = book[["age", "region"]], book["claims_free"], np.log(book["exposure"])
    features = {"age": _age_curve(), "region": Categorical(base="first")}
    with pytest.warns(SeparationWarning):
        model = SuperGLM(family="poisson", features=features).fit_reml(X, y, offset=offset)
    assert model.result.effective_df == pytest.approx(14.693792, abs=1e-3)


def _cost_by_refits(family, X, y, given):
    """Estimate smoothing cost by finite-difference refits perturbing ``y`` along each log-lambda move."""
    log = np.log if family == "poisson" else np.asarray

    def model(**smoothing):
        curve = Spline(k=7, lambda_policy=given if not smoothing else None)
        features = {"x": curve, "z": Spline(k=7), "a": Categorical()}
        return SuperGLM(family=family, features=features, interactions=[("x", "a")], **smoothing)

    def searched(y):
        fitted = model().fit_reml(X, y, **TIGHT)
        return fitted, fitted.reml_diagnostics()["lambdas"]

    fitted, chosen = searched(y)
    values = {name.removesuffix(":wiggle"): value for name, value in chosen.items()}
    slope, cost = (fitted.predict(X) if family == "poisson" else 1.0), 0.0
    for name in counted_parameters(fitted).smoothing:
        up, down = (
            log(
                model(spline_penalty={**values, name: values[name] * np.exp(step)})
                .fit(X, y, tol=1e-12, max_iter=200)
                .predict(X)
            )
            for step in (0.05, -0.05)
        )
        push = slope * (up - down) / 0.1
        if np.max(np.abs(push)) > 1e-6:
            more, less = (np.log(searched(y + step * push)[1][name]) for step in (0.02, -0.02))
            cost += (more - less) / 0.04
    return fitted, cost


@pytest.mark.parametrize(
    ("family", "seed", "given", "within"),
    [
        ("poisson", 6, None, 0.02),
        ("gaussian", 3, None, 0.01),
        ("gaussian", 3, LambdaPolicy.fixed(5.0), 0.01),
    ],
    ids=["poisson", "gaussian", "one smoothing given"],
)
def test_the_smoothing_costs_what_refits_say(family, seed, given, within):
    """Coupled multi-term smoothing costs must agree with finite-difference refits (with or without fixed terms).

    In Poisson, holding working weights fixed leaves a small gap that stays within 0.02.
    """
    rng, n = np.random.default_rng(seed), 2000
    X = pd.DataFrame(
        {
            "x": rng.uniform(size=n).round(2),
            "z": rng.uniform(size=n).round(2),
            "a": rng.choice(list("ABC"), n),
        }
    )
    eta = 1.0 + X["a"].map({"A": 0.0, "B": 0.25, "C": -0.25}) * np.sin(6 * X["x"])
    eta += 0.2 * np.sin(5 * X["x"]) + 0.1 * np.cos(4 * X["z"])
    y = eta + rng.normal(0, 0.6, n) if family == "gaussian" else rng.poisson(np.exp(eta)) + 1.0
    model, cost = _cost_by_refits(family, X, np.asarray(y), given)
    assert cost > 1.5
    assert _smoothing(model) == pytest.approx(cost, abs=within)


def test_a_smoothing_a_little_past_its_best_value_is_still_paid_for():
    """A weak curve stopped slightly past its REML optimum must keep its smoothing cost instead of dropping to 0.

    Fixes ``x`` at its REML optimum and varies ``z`` at multiples of its optimum
    so the check does not depend on where an optimiser stops.
    """
    rng, n = np.random.default_rng(70153), 800
    z, x = rng.uniform(size=n).round(3), rng.uniform(18, 80, n).round(0)
    mean = 0.3 - 0.4 * np.minimum((x - 18) / 25, 1) + 0.2 * z
    mean += rng.uniform(0, 0.15) * np.sin(5 * z)
    X, y = pd.DataFrame({"x": x, "z": z}), mean + rng.normal(size=n)

    def cost(times):
        values = {"x": 6.68e7, "z": 6390.0 * times}  # ``times=1`` is the REML optimum.
        features = {k: Spline(k=8, lambda_policy=LambdaPolicy.fixed(v)) for k, v in values.items()}
        model = SuperGLM(family="gaussian", features=features).fit_reml(X, y, **TIGHT)
        return _formed_shares(model, {"z:wiggle"})["z:wiggle"]

    best = cost(1.0)
    assert best == pytest.approx(1.74, abs=0.01)
    assert cost(3.0) >= best


@pytest.mark.parametrize(
    ("book", "reads"),
    [("ruled", 0.506), ("ruled1", 0.809), ("ruled0", 0.404), ("ruled3", 0.889)],
)
def test_a_rising_curve_is_counted_at_the_fit_with_the_rule(book, reads):
    """A constrained increasing curve must read its smoothing cost on the constrained active face.

    Documents the stated approximation against per-row refit totals
    (0.518, 0.709, 0.411 and 1.270 across the four books).
    """
    rows = _book(book)
    rising = Spline(kind="cr", k=8, constraint=Constraint.fit.increasing)
    features = (
        {"x": rising, "g": RandomEffect()}
        if "g" in rows
        else {"x": Spline(kind="cr", k=8), "z": rising}
    )
    model = SuperGLM(family="poisson", features=features).fit_reml(rows, rows["y"], **TIGHT)
    assert _smoothing(model) == pytest.approx(reads, abs=0.02)


@pytest.mark.parametrize(("folds", "cost"), [(10, 0.853), (100, 1.058)])
def test_a_cross_validated_smoothing_is_counted_by_the_same_function(folds, cost):
    """A ``fit_ncv`` fit must compute smoothing shares with the same formula (roughly half the refit cost).

    By direct refits these two fits cost 1.699 and 2.156 degrees of freedom.
    """
    rows = _book("curves")
    model = SuperGLM(family="poisson", features={"x": Spline(k=10), "z": Spline(k=10)}).fit_ncv(
        rows,
        rows["y"],
        groups=np.arange(len(rows)) % folds,
        ncv_tol=1e-10,
        pirls_tol=1e-12,
        max_ncv_iter=300,
    )
    counted = counted_parameters(model)
    assert set(counted.smoothing) == {"x", "z"}
    assert _smoothing(model) == pytest.approx(cost, abs=0.005)


def test_the_count_does_not_read_the_units_or_the_order():
    """Smoothing costs must be invariant to weight rescaling, feature order and rate-versus-offset form."""
    rows = _book("six").iloc[:900]
    weight = 0.5 + rows["x"].to_numpy()

    def cost(family, terms, y, **fit):
        features = {name: Spline(k=7) if name == "x" else RandomEffect() for name in terms}
        model = SuperGLM(family=family, link="log", features=features)
        return dict(counted_parameters(model.fit_reml(rows, y, **fit, **TIGHT)).smoothing)

    amounts = cost("gamma", "xg", rows["gamma"], sample_weight=weight)
    assert sum(amounts.values()) > 0.1
    assert cost("gamma", "xg", rows["gamma"], sample_weight=1000 * weight) == pytest.approx(
        amounts, abs=1e-6
    )
    assert cost("gamma", "gx", rows["gamma"], sample_weight=weight) == pytest.approx(
        amounts, abs=1e-6
    )
    claims = cost("poisson", "xg", rows["poisson"], offset=np.log(weight))
    assert sum(claims.values()) > 0.1
    assert cost("poisson", "xg", rows["poisson"] / weight, sample_weight=weight) == pytest.approx(
        claims, abs=1e-6
    )


def _many_terms(**settings):
    rows = _book("six").iloc[:1500]
    x = rows["x"].to_numpy()
    rows = rows.assign(z=np.roll(x, 7), w=np.roll(x, 11), a=rows["g"].str[:1])
    features = {
        "x": Spline(k=6),
        "z": Spline(k=6),
        "w": Spline(k=6, select=True),
        "a": Categorical(),
        "g": RandomEffect(),
    }
    interactions = [("x", "z"), ("x", "a")]
    model = SuperGLM(family="poisson", features=features, interactions=interactions, **settings)
    # Loose tolerance suffices; these tests check parameter-counting bookkeeping, not tight REML.
    return model.fit_reml(rows, rows["poisson"], reml_tol=1e-2), rows


@pytest.fixture(scope="module")
def many_terms():
    return _many_terms()


def test_the_shares_are_named_as_the_smoothing_parameters_and_add_up(many_terms):
    model, rows = many_terms
    counted, metrics = counted_parameters(model), model.metrics(rows, rows["poisson"])
    assert set(counted.smoothing) == set(model.reml_diagnostics()["lambdas"])
    assert {"x", "w:wiggle", "w:null", "g", "x:z:margin_x", "x:a[2]"} < set(counted.smoothing)
    spent = (metrics.aic + 2 * metrics.log_likelihood) / 2 - metrics.effective_df
    assert sum(counted.smoothing.values()) == pytest.approx(spent, abs=1e-9)
    assert spent > 0.5


def test_the_count_is_formed_once_after_the_fit_and_kept(many_terms, monkeypatch):
    """Smoothing cost must be computed once per fit without reading rows and reused across copies and edits.

    Ensures a released model matches a retained one, pickling/copying does not
    recompute shares, and repeated editor edits reuse the single computed count.
    """
    import superglm.reml.smoothing_cost as smoothing_cost

    formed, form = [], smoothing_cost.smoothing_shares

    def counting(*args, **kwargs):
        formed.append(1)
        return form(*args, **kwargs)

    monkeypatch.setattr(smoothing_cost, "smoothing_shares", counting)
    model, rows = _many_terms(retain_fit_state=False)
    assert formed == []
    assert model._dm is None
    counted = counted_parameters(model)
    metrics = model.metrics(rows, rows["poisson"])
    assert metrics.aic == metrics.summary()._info["aic"]
    for other in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model)):
        assert counted_parameters(other) == counted
    assert len(formed) == 1
    retained = counted_parameters(many_terms[0]).smoothing
    assert dict(counted.smoothing) == pytest.approx(dict(retained), abs=1e-9)
    model._reml_result.smoothing_shares = None
    formed.clear()
    session = EditorSession.from_model(model, terms=["x"], train_data=(rows, rows["poisson"]))
    session.select_indices("x", [20, 21])
    for _ in range(2):
        session.shift("x", 0.1)
        assert counted_parameters(session.to_model()).smoothing == counted.smoothing
    assert len(formed) == 1


@pytest.mark.parametrize("family", ["gaussian", "gamma", "tweedie", "poisson", "binomial", "nb"])
def test_a_dispersion_the_fit_estimates_is_a_parameter(family):
    rows = _book("six").iloc[:400]
    given = {"tweedie": Tweedie(p=1.5), "nb": NegativeBinomial(theta=1.0)}.get(family, family)
    model = SuperGLM(family=given, features={"x": Numeric()}).fit(rows, rows[family])
    metrics = model.metrics(rows, rows[family])
    one = 1.0 if family in ("gaussian", "gamma", "tweedie") else 0.0
    deviance = -2 * metrics.log_likelihood
    assert metrics.effective_df == pytest.approx(2.0, abs=1e-9)
    assert metrics.aic == pytest.approx(deviance + 2 * (metrics.effective_df + one), abs=1e-9)
    assert metrics.bic == pytest.approx(
        deviance + np.log(400) * (metrics.effective_df + one), abs=1e-9
    )


def test_a_size_or_power_is_counted_by_the_fit_that_estimated_it():
    """An estimated NB size or Tweedie power must add 1 only on the fit that estimated it, not on a new model given that value."""
    rows = _book("six").iloc[:1200]
    claims, premium = rows["nb"], rows["tweedie"]
    sizes = SuperGLM(family=NegativeBinomial(theta="auto"), features={"x": Spline(k=6)})
    sizes.fit_reml(rows, claims)
    assert counted_parameters(sizes).family == ("theta",)
    again = SuperGLM(family=NegativeBinomial(theta=1.0), features={"x": Numeric()})
    again.fit(rows, claims)
    assert counted_parameters(again).family == ()
    again.estimate_theta(rows, claims)
    assert counted_parameters(again).family == ("theta",)
    powers = SuperGLM(family=Tweedie(p=1.4), features={"x": Spline(k=6)})
    powers.estimate_p(rows, premium, fit_mode="reml")
    counted = counted_parameters(powers)
    assert counted.family == ("dispersion", "p")
    assert counted.bic_df == counted.fit + 2
    for family, y in (
        (sizes.distribution_, claims),
        (again.family, claims),
        (powers.family, premium),
    ):
        given = SuperGLM(family=family, features={"x": Numeric()}).fit(rows, y)
        assert set(counted_parameters(given).family) <= {"dispersion"}


@pytest.mark.pins_behaviour
def test_ebic_charges_for_the_terms_the_selection_chose_among():
    """Pins EBIC after moving its formula: keeping 1 of 3 groups adds ``log(3)`` to BIC."""
    rows = _book("six").iloc[:900]
    X = rows[["x"]].assign(z=np.roll(rows["x"], 7), w=np.roll(rows["x"], 11))
    features = {name: Numeric() for name in X}
    model = SuperGLM(family="poisson", selection_penalty=10.0, features=features)
    metrics = model.fit(X, rows["poisson"]).metrics(X, rows["poisson"])
    assert metrics.n_active_groups == 1
    for ebic in (metrics.ebic(), model.summary()._info["ebic"], metrics.ebic(1.0) - np.log(3)):
        assert ebic - metrics.bic == pytest.approx(np.log(3), abs=1e-9)


def test_vuong_s_corrections_are_the_differences_in_the_counts(many_terms):
    larger, rows = many_terms
    y, n = rows["poisson"].to_numpy(), len(rows)
    smaller = SuperGLM(family="poisson", features={"x": Spline(k=6)}).fit_reml(rows, y)
    a, b = counted_parameters(larger), counted_parameters(smaller)
    raw, aic, bic = (
        vuong_test(larger, smaller, rows, y, correction=correction).mean_diff
        for correction in ("none", "aic", "bic")
    )
    assert raw - aic == pytest.approx((a.aic_df - b.aic_df) / n, abs=1e-12)
    assert raw - bic == pytest.approx((a.bic_df - b.bic_df) * np.log(n) / (2 * n), abs=1e-12)
    assert a.aic_df - b.aic_df > a.bic_df - b.bic_df + 0.5


@pytest.fixture(scope="module")
def searched():
    """Shared REML negative binomial fit with two curves (one post-fit monotone) and estimated ``theta``."""
    rng, n = np.random.default_rng(11), 1500
    X = pd.DataFrame(
        {
            "x": rng.uniform(size=n).round(2),
            "z": rng.uniform(size=n).round(2),
            "a": rng.choice(list("1234"), n),
        }
    )
    eta = 0.5 + 0.8 * X["x"] ** 2 + 0.3 * np.cos(4 * X["z"])
    eta += X["a"].map({"1": 0.0, "2": 0.2, "3": 0.3, "4": -0.2})
    y = pd.Series(rng.negative_binomial(2.0, 2.0 / (2.0 + np.exp(eta))).astype(float))
    features = {
        "x": Spline(k=6, constraint=Constraint.postfit.increasing),
        "z": Spline(k=6),
        "a": Categorical(),
    }
    model = SuperGLM(family=NegativeBinomial(theta="auto"), features=features)
    return model.fit_reml(X, y, **TIGHT), X, y


class _Quiet:
    """No-op job progress/cancellation context for running editor Final fit synchronously."""

    def check(self):
        return None

    def progress(self, phase, **details):
        return None


def _session(model, X, y, **data) -> EditorSession:
    return EditorSession.from_model(model, terms=["x", "z", "a"], train_data=(X, y), **data)


def _moved(model, X, y):
    session = _session(model, X, y)
    session.select_indices("z", [20, 21])
    session.shift("z", 0.5)
    return session.to_model()


def _repaired(model, X, y):
    return pickle.loads(pickle.dumps(model)).monotonize(X)


def _unpenalised(model, X, y):
    return model.refit_unpenalised(X, y)


def _typed(model, X, y, factor=1.0):
    """Refit with term ``x`` fixed at ``factor`` times its fitted smoothing parameter."""
    session = _session(model, X, y)
    value = factor * fitted_lambda2(model)["x"]
    change = {"component": "x", "mode": "fixed", "value": value}
    session.stage_structural("smoothing", "x", change)
    session.refit_pending()
    return session.model


def _merged(model, X, y):
    session = _session(model, X, y)
    session.stage_structural("collapse", "a", {"levels": ["2", "3"]})
    session.refit_pending()
    return session.model


def _reprofiled(model, X, y):
    session = _session(model, X, y)
    session.reprofile_distribution("nb2_theta")
    return session.model


def _final(model, X, y):
    from superglm.editor.cv import capture_final_fit, run_final_fit

    session = _session(model, X.iloc[:900], y.iloc[:900], validation_data=(X[900:], y[900:]))
    return run_final_fit(capture_final_fit(session), _Quiet()).model


def _plain(model) -> dict[str, float]:
    """Normalise smoothing share keys by stripping ``:wiggle`` added by fixed policies."""
    return {
        name.removesuffix(":wiggle"): share
        for name, share in counted_parameters(model).smoothing.items()
    }


@pytest.mark.parametrize(
    ("route", "held"),
    [
        (_moved, "xz"),
        (_repaired, "xz"),
        (_unpenalised, "xz"),
        (_typed, "x"),
        (_merged, ""),
        (_reprofiled, ""),
        (_final, ""),
        (lambda *fit: _moved(_typed(*fit), *fit[1:]), "x"),
        (lambda *fit: _merged(_typed(*fit), *fit[1:]), "x"),
        (lambda *fit: _reprofiled(_typed(*fit), *fit[1:]), "x"),
        (lambda *fit: _typed(_unpenalised(*fit), *fit[1:]), "xz"),
    ],
    ids=[
        "moved by hand",
        "repaired",
        "refit_unpenalised",
        "smoothing typed",
        "levels merged",
        "size estimated again",
        "final fit",
        "typed, then moved",
        "typed, then merged",
        "typed, then the size again",
        "unpenalised, then typed",
    ],
)
def test_a_fit_the_library_remakes_pays_for_what_its_source_estimated(searched, route, held):
    """Library-remade fits must keep carried smoothing and size costs without double-counting."""
    source, remade = _plain(searched[0]), route(*searched)
    assert min(source.values()) > 0.3
    assert counted_parameters(remade).family == ("theta",)
    shares = _plain(remade)
    assert shares == pytest.approx(source, abs=0.15)
    assert {name: shares[name] for name in held} == {name: source[name] for name in held}


def test_a_smoothing_searched_again_costs_what_the_new_search_says(searched):
    """Re-searched terms after merging levels in the editor must use the new search's smoothing shares."""
    _, X, y = searched

    def model(X):
        features = {"x": Spline(k=6), "z": Spline(k=6, select=True), "a": Categorical()}
        return SuperGLM(family="poisson", features=features).fit_reml(X, y)

    source, anew = model(X), model(X.assign(a=X["a"].replace("3", "2")))
    before, merged, right = (
        dict(counted_parameters(fitted).smoothing)
        for fitted in (source, _merged(source, X, y), anew)
    )
    assert merged == pytest.approx(right, abs=1e-3)
    assert before != pytest.approx(right, abs=1e-2)


@pytest.mark.pins_behaviour
def test_aic_moves_with_the_fit_and_not_with_who_holds_the_smoothing(searched):
    """Pins that hand edits, post-fit repairs and typed smoothing move AIC only via deviance and ``effective_df``."""
    source, X, y = searched

    def read(model):
        metrics = model.metrics(X, y)
        return metrics.aic, -2 * metrics.log_likelihood, 2 * metrics.effective_df

    aic, *parts = read(source)
    for change in (_moved, _repaired):
        moved = read(change(*searched))
        assert moved[0] - aic == pytest.approx(sum(moved[1:]) - sum(parts), abs=1e-9)
        assert moved[0] - aic > 0.2
    assert read(_unpenalised(*searched))[0] == pytest.approx(aic, abs=1e-6)
    assert read(_typed(*searched))[0] == pytest.approx(aic, abs=1e-6)
    for factor in (0.8, 1.25):
        typed = read(_typed(*searched, factor=factor))
        assert typed[0] - aic == pytest.approx(sum(typed[1:]) - sum(parts), abs=0.02)


def test_an_editor_s_refit_of_a_cross_validated_fit_holds_every_share(searched):
    """Editor refits of ``fit_ncv`` models must carry smoothing shares and report ``None`` if an older save omitted them."""
    _, X, y = searched
    features = {"x": Spline(k=6), "z": Spline(k=6), "a": Categorical()}
    source = SuperGLM(family="poisson", features=features).fit_ncv(
        X, y, groups=np.arange(1500) % 10
    )
    refit = _merged(source, X, y)
    assert counted_parameters(refit).smoothing == counted_parameters(source).smoothing
    del refit._last_fit_meta["estimated"]
    assert counted_parameters(refit).smoothing is None


def test_a_smoothing_of_nothing_costs_nothing(searched):
    """``refit_unpenalised(keep_smoothing=False)`` must drop smoothing costs while keeping estimated family parameters."""
    source, X, y = searched
    counted = counted_parameters(source.refit_unpenalised(X, y, keep_smoothing=False))
    assert dict(counted.smoothing) == {}
    assert counted.family == ("theta",)


def test_a_smoothing_the_fit_no_longer_has_costs_nothing(searched):
    """Removing a smoothing penalty in the editor (disabling ``select`` or setting lambda to 0) must drop its cost."""
    _, X, y = searched
    X = X.assign(z=np.roll(X["z"], 1))

    def curves(**settings):
        features = {"x": Spline(k=6), "z": Spline(k=6, select=True), "a": Categorical()}
        return SuperGLM(family="poisson", features=features, **settings).fit_reml(X, y)

    source = curves()
    shares = counted_parameters(source).smoothing
    assert shares["z:null"] > 0.3
    switched, typed = _session(source, X, y), _session(source, X, y)
    switched.replace_with_basis("z", {"select": False})
    assert set(counted_parameters(switched.model).smoothing) == {"x", "z"}
    for name, value in (("z:wiggle", fitted_lambda2(source)["z:wiggle"]), ("z:null", 0.0)):
        change = {"component": name, "mode": "fixed", "value": value}
        typed.stage_structural("smoothing", "z", change)
    typed.refit_pending()
    held = counted_parameters(typed.model).smoothing
    assert (set(held), held["z:wiggle"]) == ({"x", "z:wiggle"}, shares["z:wiggle"])
    # A released refit still carries all smoothing shares from the source fit.
    released = curves(retain_fit_state=False).refit_unpenalised(X, y)
    assert dict(counted_parameters(released).smoothing) == pytest.approx(dict(shares), abs=1e-6)


def test_a_refit_on_other_rows_counts_what_it_estimated_on_them(searched):
    """Refitting on different rows must clear carried estimates, while extending the same rows (Final fit) keeps them."""
    source, X, y = searched
    held = {"component": "x", "mode": "fixed", "value": fitted_lambda2(source)["x"]}
    more = np.r_[np.arange(1500), np.arange(300)]
    for rows, shares, family in ((more, {"x:wiggle", "z"}, ("theta",)), (more[:900], {"z"}, ())):
        here = {name: data.iloc[rows].reset_index(drop=True) for name, data in (("X", X), ("y", y))}
        session = _session(source, X, y)
        session.stage_structural("smoothing", "x", held)
        session.refit_pending(**here)
        counted = counted_parameters(session.model)
        assert (set(counted.smoothing), counted.family) == (shares, family)
    session.reprofile_distribution("nb2_theta", **here)
    counted = counted_parameters(session.model)
    assert (set(counted.smoothing), counted.family) == ({"z"}, ("theta",))


def test_a_constant_response_has_no_smoothing_to_pay_for():
    """A user running ``fit_ncv()`` on a constant Gaussian response would see nonzero smoothing cost or a finite AIC even though an exact fit has no finite likelihood."""
    X = pd.DataFrame({"x": np.linspace(0, 1, 100)})
    model = SuperGLM(family="gaussian", features={"x": Spline(k=6)})
    model.fit_ncv(X, np.ones(100), groups=np.arange(100) % 5)
    assert model.result.phi == 0.0
    assert dict(counted_parameters(model).smoothing) == {"x": 0.0}
    assert np.isnan(model.summary()._info["aic"])


@pytest.mark.pins_behaviour
def test_an_earlier_metrics_object_keeps_its_own_fit(searched):
    """Pins that an earlier ``metrics()`` object keeps its own fit's AIC after refitting, releases refitted arrays, and unpickles older saves."""
    source, X, y = searched
    model = pickle.loads(pickle.dumps(source))
    # Watch ``_fit_null_mu`` because the estimated-theta profile retains ``_fit_mu`` for its interval.
    metrics, fitted = model.metrics(X, y), weakref.ref(model._fit_null_mu)
    old = pickle.loads(pickle.dumps(metrics))
    model.fit(X, y)
    assert metrics.aic == source.metrics(X, y).aic
    gc.collect()
    assert fitted() is None
    del old.__dict__["_counted"]  # Simulate a ModelMetrics pickled by an earlier release.
    assert old.aic == metrics.aic


@pytest.mark.pins_behaviour
def test_an_earlier_metrics_object_keeps_its_terms_degrees_of_freedom():
    """Pins that an earlier ``metrics().summary()`` retains its own per-term EDF after the model is refitted."""
    x = np.linspace(0.0, 1.0, 200)
    X, noise = pd.DataFrame({"x": x}), 0.3 * np.sin(2.4 * np.arange(200))
    wave, line = np.sin(6 * x) + noise, x + noise
    model = SuperGLM(family="gaussian", features={"x": Spline(k=8)})
    earlier = model.fit_reml(X, wave).metrics(X, wave)
    first = [row.edf for row in model.summary()._coef_rows]
    model.fit_reml(X, line)
    assert [row.edf for row in earlier.summary()._coef_rows] == first
    assert [row.edf for row in model.summary()._coef_rows] != first


@pytest.mark.parametrize(
    ("file", "family", "readable"),
    [
        ("saved_v0_17_0/spline_cat.pkl", (), True),
        ("saved_v0_35_0/nb_estimate_theta_reml.pkl", ("theta",), True),
        ("saved_v0_35_0/tweedie_estimate_p_reml.pkl", ("dispersion", "p"), True),
        # Retired structured factor class whose training rows were released.
        ("saved_v0_35_0/fs_gaussian_released.pkl", ("dispersion",), False),
    ],
)
def test_a_model_saved_by_an_earlier_release_is_counted(file, family, readable):
    with open(BOOKS.parent / file, "rb") as handle:
        model = pickle.load(handle)["model"]
    counted = counted_parameters(model)
    assert counted.family == family
    assert counted.fit == model.result.effective_df
    if readable:
        assert set(counted.smoothing) == set(model._reml_lambdas)
        assert counted.aic_df > counted.bic_df + 0.1
    else:
        assert counted.smoothing is None
        assert counted.aic_df == counted.bic_df


def test_the_claim_free_levels_of_a_file_of_0_45_are_counted():
    """Loading a 0.45.0 REML save must count claim-free levels once across total EDF, terms and drop1, and warn on Refit offsets.

    Fixture written by ``scripts/make_saved_v045_claim_free_levels_fixture.py``.
    """
    with lzma.open(BOOKS.parent / "saved_v0_45_0" / "claim_free_levels.pkl.xz", "rb") as handle:
        saved = pickle.load(handle)
    X, y, refit = pd.DataFrame(saved["columns"]), saved["y"], saved["refit"]
    kept = pickle.loads(pickle.dumps(saved["kept"]))  # Re-pickling must not double-count levels.
    features = {"x": Spline(k=6), "z": Spline(k=6), "a": Categorical()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        now = SuperGLM(family="poisson", features=features).fit_reml(X, y, **TIGHT)
        dropped = [_dropped(model, X, y) for model in (kept, now)]
    assert len(now.result.held_level_columns) == 2
    pd.testing.assert_frame_equal(*dropped, atol=1e-4)
    read = [
        [model.summary()["information_criteria"][name] for name in ("aic", "bic")]
        + [edf_by_term(model)["by_feature"][term] for term in "xza"]
        for model in (kept, now)
    ]
    assert read[0] == pytest.approx(read[1], abs=1e-4)
    parts = edf_by_term(refit)["by_feature"]
    assert parts["a"] == pytest.approx(5.0, abs=1e-6)
    assert refit.result.effective_df == pytest.approx(1 + sum(parts.values()), abs=1e-6)
    counted = counted_parameters(refit)
    assert (counted.held, set(counted.smoothing)) == (None, {"x"})
    notes = information_notes(refit.summary()._info)
    assert ["BIC" in note for style, note in notes if style == "warning"] == [True]


def test_a_summary_cached_by_an_earlier_release_is_made_again(searched):
    source, X, y = searched
    model = pickle.loads(pickle.dumps(source))
    cached = model.summary()
    del cached._info["aic_df"]
    cached._info["aic"] = -1.0
    loaded = pickle.loads(pickle.dumps(model))
    assert loaded.summary()._info["aic"] == pytest.approx(source.metrics(X, y).aic, abs=1e-9)


def test_an_edit_saved_by_an_earlier_release_has_no_share_to_read(searched):
    """An earlier-release hand edit must omit unreadable smoothing shares, blank ``delta_aic`` and recover on refit."""
    source, X, y = searched
    edited = pickle.loads(pickle.dumps(_moved(source, X, y)))
    del edited._last_fit_meta["estimated"]
    edited._reml_result.smoothing_shares = None
    counted = counted_parameters(edited)
    assert counted.smoothing is None
    assert counted.aic_df == counted.bic_df
    assert _plain(_merged(edited, X, y)) == pytest.approx(_plain(source), abs=0.15)
    assert counted_parameters(_typed(edited, X, y)).smoothing is None
    table = _dropped(edited, X, y)
    assert table["delta_aic"].isna().all() and table["delta_bic"].notna().all()


def test_every_reader_gives_one_aic_and_one_count(searched):
    source, X, y = searched
    model = pickle.loads(pickle.dumps(source))
    metrics, session = model.metrics(X, y), _session(model, X, y)
    tile = summary_payload(SimpleNamespace(session=session), "in_force")["compact"]["model"]
    sheet = build_summary_export_payload(model).overview
    sheet = [row.value for row in sheet if row.section == "Information Criteria"]
    logged = metrics_for_logging(model)
    assert metrics.aic_df == counted_parameters(source).aic_df > metrics.effective_df + 1.5
    for df in (
        metrics.summary()._info["aic_df"],
        model.summary()._info["aic_df"],
        tile["aic_df"],
        sheet[-1],
        logged["train.aic_df"],
        model.training_telemetry()["fit"]["aic_df"],
    ):
        assert df == pytest.approx(metrics.aic_df, abs=1e-9)
    for aic in (
        metrics.summary()["information_criteria"]["aic"],
        model.summary()["information_criteria"]["aic"],
        model.summary()._info["aic"],
        tile["aic"],
        sheet[1],
        compute_dataset_metrics(model, EvaluationDataset("train", "Train", X, y))["aic"],
        -2 * logged["train.log_likelihood"] + 2 * logged["train.aic_df"],
    ):
        assert aic == pytest.approx(metrics.aic, rel=1e-9)


def test_the_text_says_what_it_gives_that_the_model_estimated(searched):
    """``to_python()`` must emit a header comment with the omitted df whenever fixed outputs replace estimated terms."""
    source, X, y = searched
    curves = SuperGLM(family="poisson", features={"x": Spline(k=6), "a": Categorical()})
    in_offset = source._group_edf["x"] + counted_parameters(source).smoothing["x"]
    for model, given in (
        (source, 1.0),
        (_unpenalised(*searched), 1.0 + _smoothing(source)),
        (_session(*searched).refit_with_edited_offset("x"), 1.0 + in_offset),
        (curves.fit_reml(X, y), 0.0),
    ):
        exec(text := model.to_python(), run := {"X": X, "y": y, "offset": model._fit_offset})
        less = counted_parameters(model).aic_df - counted_parameters(run["model"]).aic_df
        assert less == pytest.approx(given, abs=1e-3)
        said = re.findall(r"^# .* counts ([\d.]+) df", text, flags=re.MULTILINE)
        assert [float(df) for df in said] == ([pytest.approx(given, rel=1e-3)] if given else [])


def _notes(model, X, y) -> dict[str, list[str]]:
    """Return summary information notes grouped by style after verifying text, HTML, workbook and editor all show each note once."""
    model._summary_cache = None
    summary, session = model.summary(), _session(model, X, y)
    readers = {
        "text": str(summary),
        "html": html.unescape(summary._repr_html_()),
        "workbook": "  ".join(build_summary_export_payload(model).notes),
        "editor": summary_payload(SimpleNamespace(session=session), "in_force")["note"],
    }
    notes: dict[str, list[str]] = {}
    for style, note in information_notes(summary._info):
        notes.setdefault(style, []).append(note)
        for reader, text in readers.items():
            assert " ".join(text.split()).count(note) == 1, reader
    return notes


def _as_printed(model) -> str:
    return next(line for line in str(model.summary()).splitlines() if "Log-Likelihood:" in line)


def test_the_parts_of_the_count_are_shown_beside_the_aic(searched):
    model, X, y = searched
    counted, number = counted_parameters(model), ModelSummary._fmt_scalar
    [note] = _notes(model, X, y).pop("count")
    parts = [counted.aic_df, counted.fit, sum(counted.smoothing.values())]
    assert [note.count(f" {number(part)} ") for part in parts] == [1, 1, 1]
    assert note.count(" 1 ") == 1  # Estimated negative binomial size.
    assert f"({number(counted.aic_df)} df)" in _as_printed(model)
    assert f"({number(counted.aic_df)} df)" in model.summary()._repr_html_()


@pytest.mark.pins_behaviour
def test_a_fit_that_estimated_nothing_else_is_shown_as_before():
    """Pins that a plain fit whose AIC counts ``effective_df`` alone shows no extra df label or footer note."""
    rows = _book("six").iloc[:400]
    X, y = rows[["x"]].assign(z=np.roll(rows["x"], 7), a=rows["g"].str[:1]), rows["poisson"]
    features = {"x": Numeric(), "z": Numeric(), "a": Categorical()}
    model = SuperGLM(family="poisson", features=features).fit(X, y)
    assert model.metrics(X, y).aic_df == model.result.effective_df
    assert _notes(model, X, y) == {}
    assert " df)" not in _as_printed(model)


@pytest.mark.parametrize("spread", [None, 1.0], ids=["gamma amounts", "lognormal amounts"])
def test_amounts_the_likelihood_does_not_fit_are_named_beside_the_aic(spread):
    """Overdispersed lognormal responses in a Gamma fit must trigger the AIC scale-ratio warning; Gamma responses must not."""
    rng, n = np.random.default_rng(4), 2000
    X = pd.DataFrame({name: rng.uniform(size=n) for name in ("x", "z")})
    X["a"] = rng.choice(list("123"), n)
    noise = rng.gamma(2.0, 0.5, n) if spread is None else rng.lognormal(0.0, spread, n)
    y = pd.Series(1000 * np.exp(0.5 * X["x"]) * noise)
    features = {"x": Spline(k=6), "z": Numeric(), "a": Categorical()}
    model = SuperGLM(family="gamma", link="log", features=features).fit_reml(X, y)
    ratio = model.result.phi / model.result.phi_likelihood
    warnings = _notes(model, X, y).get("warning", [])
    assert [f" {ratio:.1f} times " in note for note in warnings] == ([True] if spread else [])
    assert ratio > 1.6 if spread else ratio < 1.15
    info = model.summary()._info
    del info["likelihood_size"]  # Simulate a summary dict pickled by an earlier release.
    assert "warning" not in dict(information_notes(info))


@pytest.mark.parametrize("family", ["gaussian", "gamma"])
def test_a_small_table_the_likelihood_fits_is_not_warned_of(family):
    """Small well-specified Gaussian and Gamma tables must not trigger the overdispersion AIC warning.

    Ensures the warning compares Pearson and ML dispersion on a common denominator
    and never fires for Gaussian fits.
    """
    cells = pd.MultiIndex.from_product([list("abcdef"), list("stuvwxyz")], names=["a", "b"])
    X, rng = cells.to_frame(index=False), np.random.default_rng(4)
    y = 100 * rng.gamma(4.0, 0.25, 48) + (1000 if family == "gaussian" else 0)
    free = RandomEffect(lambda_policy=LambdaPolicy.fixed(1e-6))  # Effectively unpenalised.
    features = dict.fromkeys("ab", free if family == "gaussian" else Categorical())
    model = SuperGLM(family=family, link="log", features=features)
    model = model.fit_reml(X, y) if family == "gaussian" else model.fit(X, y)
    assert model.result.phi / model.result.phi_likelihood > 1.3
    assert "warning" not in {style for style, _ in information_notes(model.summary()._info)}


def test_a_part_that_cannot_be_read_is_named_beside_the_aic(searched):
    source, X, y = searched
    assert "warning" not in _notes(source, X, y)
    edited = _moved(source, X, y)
    del edited._last_fit_meta["estimated"]
    edited._reml_result.smoothing_shares = None
    assert len(_notes(edited, X, y)["warning"]) == 1


@pytest.fixture
def converged(monkeypatch):
    """Tighten ``drop1`` inner refits to match the tight reference fits they are compared against."""
    monkeypatch.setattr(SuperGLM, "fit", partialmethod(SuperGLM.fit, tol=1e-12, max_iter=200))


def _dropped(model, X, y, **data) -> pd.DataFrame:
    return model.term_drop_diagnostics(X, y, **data).set_index("feature")


@pytest.mark.parametrize(
    ("family", "contract"),
    [("poisson", "prior"), ("gamma", "prior"), ("tweedie", "prior"), ("gaussian", "frequency")],
)
def test_dropping_a_term_moves_aic_and_bic_as_a_refit_does(converged, family, contract):
    """``term_drop_diagnostics()`` ``delta_aic`` and ``delta_bic`` must match fixed-smoothing refits across families, weights and lists."""
    rows, weight = _book("six").iloc[:900], np.tile([1.0, 2.0, 3.0], 300)
    X = pd.DataFrame({"x": rows["x"], "z": np.roll(rows["x"], 7), "a": rows["g"].str[:1]})
    y, data = rows[family], {"sample_weight": weight}

    def model(terms, smoothing=None, **settings):
        policy = {name: LambdaPolicy.fixed(value) for name, value in (smoothing or {}).items()}
        features = {
            name: Categorical() if name == "a" else Spline(k=7, lambda_policy=policy.get(name))
            for name in terms
        }
        law = Tweedie(p=1.5) if family == "tweedie" else family
        made = SuperGLM(family=law, features=features, weight_semantics=contract, **settings)
        return made.fit_reml(X, y, **data, **TIGHT)

    full = model("xza")
    shares, was = counted_parameters(full).smoothing, full.metrics(X, y, **data)
    table = _dropped(full, X, y, **data)
    for name in "xza":
        held = {other: full._reml_lambdas[other] for other in "xz" if other != name}
        now = model([term for term in "xza" if term != name], held).metrics(X, y, **data)
        aic = now.aic + 2 * sum(shares[other] for other in held) - was.aic
        assert table.loc[name, "delta_aic"] == pytest.approx(aic, abs=1e-6)
        assert table.loc[name, "delta_bic"] == pytest.approx(now.bic - was.bic, abs=1e-6)
    plain = full.drop1(X, y, **data).set_index("feature")
    pd.testing.assert_frame_equal(table[plain.columns], plain)
    assert list(table.columns) == [*plain.columns, "delta_aic", "delta_bic"]
    # Check release on gamma (estimated dispersion) and frequency weights (BIC observation count).
    if family == "gamma" or contract == "frequency":
        released = model("xza", retain_fit_state=False)
        pd.testing.assert_frame_equal(_dropped(released, X, y, **data), table)
    if family == "gamma":
        listed = _dropped(full, X, y.tolist(), sample_weight=weight.tolist())
        pd.testing.assert_frame_equal(listed, table)


@pytest.mark.pins_behaviour
def test_the_drop_table_names_a_level_without_a_claim_once():
    """Pins that ``term_drop_diagnostics()`` emits ``SeparationWarning`` once for the table rather than per reduced fit."""
    rows = _book("six").iloc[:900]
    X = pd.DataFrame({"x": rows["x"], "z": np.roll(rows["x"], 7), "a": rows["g"].str[:1]})
    y = rows["poisson"].where(X["a"] != "3", 0.0)
    features = {"x": Numeric(), "z": Numeric(), "a": Categorical()}
    with pytest.warns(SeparationWarning):
        model = SuperGLM(family="poisson", features=features).fit(X, y)
    with pytest.warns(SeparationWarning) as caught:
        model.term_drop_diagnostics(X, y)
    assert sum(issubclass(warning.category, SeparationWarning) for warning in caught) == 1


@pytest.mark.parametrize("vector", ["offset", "sample_weight"])
def test_the_drop_table_compares_fits_of_the_same_data_only(vector):
    """``term_drop_diagnostics()`` must blank ``delta_aic`` and ``delta_bic`` with one warning when data vectors do not match the fit."""
    rows, given = _book("six").iloc[:600], np.tile([0.5, 1.0, 2.0], 200)
    X, y = rows[["x"]].assign(z=np.roll(rows["x"], 7)), rows["poisson"]
    model = SuperGLM(family="poisson", features={"x": Numeric(), "z": Numeric()})
    model.fit(X, y, **{vector: given})
    table = _dropped(model, X, y, **{vector: given})
    assert table[["delta_aic", "delta_bic"]].notna().all(axis=None)
    again = _dropped(model, X.copy(), y.tolist(), **{vector: given.tolist()})
    pd.testing.assert_frame_equal(again, table)
    for some, data in (
        (slice(None), {}),
        (slice(None), {vector: np.roll(given, 1)}),
        (slice(300), {vector: given[:300]}),
    ):
        with pytest.warns(UserWarning, match="sample_weight and offset") as caught:
            other = _dropped(model, X[some], y[some], **data)
        assert len(caught) == 1
        assert other[["delta_aic", "delta_bic"]].isna().all(axis=None)
        plain = model.drop1(X[some], y[some], **data).set_index("feature")
        pd.testing.assert_frame_equal(other[plain.columns], plain)


def test_dropping_a_factor_drops_the_shares_of_its_curves(converged):
    """Dropping a factor must remove its interaction curves' smoothing shares while keeping remaining shares and estimated size."""
    rng, n = np.random.default_rng(2), 1200
    X = pd.DataFrame({"x": rng.uniform(size=n).round(2), "a": rng.choice(list("ABC"), n)})
    eta = 1.0 + X["a"].map({"A": 0.5, "B": 1.0, "C": -0.4}) * np.sin(6 * X["x"])
    y = rng.negative_binomial(3.0, 3.0 / (3.0 + np.exp(eta))).astype(float)

    def table(retain):
        model = SuperGLM(
            family=NegativeBinomial(theta="auto"),
            features={"x": Spline(k=7), "a": Categorical()},
            interactions=[("x", "a")],
            retain_fit_state=retain,
        ).fit_reml(X, y, **TIGHT)
        return model, _dropped(model, X, y)

    model, dropped = table(True)
    counted, was = counted_parameters(model), model.metrics(X, y)
    assert min(counted.smoothing.values()) > 0.1 and len(counted.smoothing) == 3
    curve = SuperGLM(
        family=NegativeBinomial(theta=model.distribution_.theta),
        features={"x": Spline(k=7)},
        spline_penalty={"x": model._reml_lambdas["x"]},
    ).fit(X, y)
    now = curve.metrics(X, y)
    # Keep the main curve's share and estimated size; drop the interaction level shares with ``a``.
    aic = now.aic + 2 * (counted.smoothing["x"] + 1) - was.aic
    assert dropped.loc["a", "delta_aic"] == pytest.approx(aic, abs=1e-6)
    assert dropped.loc["a", "delta_bic"] == pytest.approx(now.bic + np.log(n) - was.bic, abs=1e-6)
    pd.testing.assert_frame_equal(table(False)[1], dropped)


def test_a_curve_held_in_the_offset_keeps_its_place_in_the_count(searched):
    """Editor Refit offsets must keep offset-held terms' EDF and smoothing shares on the same rows and reset them on other rows."""
    source, X, y = searched
    session = _session(source, X, y)
    session.select_indices("z", [20, 21])
    session.shift("z", 0.5)
    refit, edf = session.refit_with_edited_offset("z"), source._group_edf
    counted, before = counted_parameters(refit), counted_parameters(source)
    assert set(counted.smoothing) == {"x", "z"}
    assert counted.smoothing["z"] == before.smoothing["z"]
    assert (counted.held, counted.family) == (edf["z"], ("theta",))
    assert refit.result.effective_df < source.result.effective_df - 2
    assert counted.aic_df == pytest.approx(before.aic_df, abs=0.1)
    [(_, note)] = information_notes(refit.summary()._info)
    assert f" {ModelSummary._fmt_scalar(edf['z'])} " in note
    data = (X, y, None, refit._fit_offset)
    second = EditorSession.from_model(refit, terms=["x", "a"], train_data=data)
    again = counted_parameters(second.refit_with_edited_offset("x"))
    assert again.held == edf["z"] + refit._group_edf["x"]
    assert dict(again.smoothing) == dict(counted.smoothing)
    few = {"X": X[:900], "y": y[:900]}
    for elsewhere, searched_here in (
        (session.refit_with_edited_offset("z", **few), {"x"}),
        (second.refit_with_edited_offset("x", offset=refit._fit_offset[:900], **few), set()),
    ):
        own = counted_parameters(elsewhere)
        assert (set(own.smoothing), own.family, own.held) == (searched_here, (), 0)


def test_a_held_term_of_two_parts_counts_both(searched):
    """Holding a multi-group ordered factor (curve plus special level) in Refit offsets must count both groups' EDF."""
    _, X, y = searched
    X = X.assign(band=X["a"].where(X["x"] > 0.1, "?"))
    band = OrderedCategorical(order=list("1234"), specials=["?"], basis=Spline(kind="ps", k=5))
    features = {"band": band, "z": Spline(k=6)}
    model = SuperGLM(family="poisson", features=features).fit_reml(X, y)
    parts = [model._group_edf[g.name] for g in model._groups if g.feature_name == "band"]
    session = EditorSession.from_model(model, terms=["band", "z"], train_data=(X, y))
    counted = counted_parameters(session.refit_with_edited_offset("band"))
    assert len(parts) == 2 and min(parts) > 0.5
    assert counted.held == pytest.approx(sum(parts), abs=1e-12)
