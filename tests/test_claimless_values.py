"""Regression tests for separated numeric values, slopes and joint sets (``model.reml_level_hold``).

Verifies that other rows keep the predictions, standard errors and smoothing of the book
without the separated rows, while affected predictions stay bounded and properly disclosed.
"""

from __future__ import annotations

import pickle
import re
import warnings
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm
from superglm import (
    Categorical,
    Constraint,
    Numeric,
    OrderedCategorical,
    Piecewise,
    Polynomial,
    RandomEffect,
    SeparationError,
    SeparationWarning,
    Spline,
    SuperGLM,
    collapse_levels,
)
from superglm.families import tweedie
from superglm.penalties import GroupLasso

from ._prediction_reference import said_by


def _book(seed, n=2000, brokers=16):
    """Return ``(rng, X, linear_predictor)`` for a book with an age spline, four regions and brokers."""
    rng = np.random.default_rng(seed)
    code = rng.integers(0, brokers, n)
    X = pd.DataFrame(
        {
            "age": rng.integers(18, 80, n).astype(float),
            "region": rng.choice(list("NSEW"), n),
            "broker": np.char.add("b", code.astype(str)),
        }
    )
    link = -1.0 + 0.3 * np.sin(X["age"].to_numpy() / 9) + rng.normal(0, 0.4, brokers)[code]
    return rng, X, link


def _claims(rng, link, family="poisson"):
    if family == "binomial":
        return rng.binomial(1, 1 / (1 + np.exp(-link))).astype(float)
    count = rng.poisson(np.exp(link))
    return count.astype(float) if family == "poisson" else rng.gamma(2.0 * count, 0.5)


def _terms(*names, **others):
    known = {
        "age": lambda: Spline(kind="cr", k=7),
        "region": lambda: Categorical(base="N"),
        "broker": RandomEffect,
    }
    return {name: known.get(name, Numeric)() for name in names} | others


def _fit(X, y, terms, *, family="poisson", weight=None, offset=None, tol=1e-10, **options):
    """Fit a ``SuperGLM`` by REML and return ``(model, caught_warnings)``."""
    family = tweedie(p=1.5) if family == "tweedie" else family
    model = SuperGLM(family=family, features=terms, **options)
    data = {"sample_weight": weight, "offset": offset}
    _, said = said_by(lambda: model.fit_reml(X, y, reml_tol=tol, max_reml_iter=60, **data))
    return model, said


def _leaves_the_others_alone(model, others, X, y, gone, *, held=1, weight=None):
    """Assert every retained row matches ``others`` in predictions, SEs, dispersion and EDF.

    ``held`` is the expected count of independent held directions added to ``effective_df``.
    """
    rest = X[~gone]
    (prices, reference), _ = said_by(lambda: (model.predict(X), others.predict(rest)))
    np.testing.assert_allclose(prices[~gone], reference, rtol=1e-6)
    assert said_by(lambda: model.predict(rest))[1] == []
    ((_, error), (_, own)), _ = said_by(
        lambda: (model.predict_link(X, se_fit=True), others.predict_link(rest, se_fit=True))
    )
    np.testing.assert_allclose(error[~gone], own, rtol=1e-6)
    assert np.isnan(error[gone]).all()
    assert model._reml_result.converged and model.result.converged
    assert model.result.phi == pytest.approx(others.result.phi, rel=1e-6)
    assert model.result.effective_df == pytest.approx(others.result.effective_df + held, abs=1e-4)
    scored = model.metrics(X, y, sample_weight=weight)
    assert scored.deviance == pytest.approx(model.result.deviance, rel=1e-10)
    assert scored.aic == pytest.approx(model.summary()._info["aic"], rel=1e-10)
    if model.link is None and type(model._distribution).__name__ in ("Poisson", "Binomial"):
        weight = np.ones(len(y)) if weight is None else weight
        assert weight @ prices == pytest.approx(weight @ y, rel=1e-5)
    np.testing.assert_array_equal(model.result.separated_rows, np.flatnonzero(gone))
    return prices


@pytest.mark.parametrize(
    "family, options",
    [
        ("poisson", {}),
        ("tweedie", {}),
        ("binomial", {}),
        ("poisson", {"direct_solve": "gram"}),
        ("poisson", {"direct_solve": "structured"}),
        ("poisson", {"discrete": True}),
    ],
)
def test_a_flag_without_a_claim_moves_nobody_else(family, options):
    """A claim-free numeric flag must leave all other rows' predictions, SEs and dispersion matching the book without those rows across families and solver routes."""
    rng, X, link = _book(1)
    y = _claims(rng, link, family)
    gone = rng.random(len(X)) < 0.03
    X["telematics"], y[gone] = gone.astype(float), 0.0
    names = ("age", "region", "broker")
    model, said = _fit(X, y, _terms(*names, "telematics"), family=family, **options)
    others, _ = _fit(X[~gone], y[~gone], _terms(*names), family=family, **options)
    prices = _leaves_the_others_alone(model, others, X, y, gone)
    assert 0 < prices[gone].max() < 1e-3 * prices[~gone].min()
    assert [type(message) for message in said] == [SeparationWarning]
    assert "'telematics'" in str(said[0])
    row = next(row for row in model.summary()._coef_rows if row.name == "telematics")
    assert row.se is None and row.p is None
    whole, own = (
        m.metrics(X[rows], y[rows]).coefficient_se
        for m, rows in ((model, np.ones_like(gone)), (others, ~gone))
    )
    for name in ("region", "broker"):
        assert np.isfinite(own[name]).all()
        np.testing.assert_allclose(whole[name], own[name], rtol=1e-6)


def _errors(model, **how):
    """Return non-missing summary standard errors indexed by coefficient name, excluding Intercept."""
    rows = [row for row in model.summary(**how)._coef_rows if row.se is not None]
    rows = [row for row in rows if row.se == row.se and row.name != "Intercept"]
    return pd.Series({row.name: row.se for row in rows})


def test_a_quarter_of_the_book_without_a_claim_leaves_the_other_errors():
    """With a claim-free region making up a quarter of a Tweedie book, other regions' SEs, Cook's distances and F-test p-values would shrink if residual df still counted those rows."""
    rng, X, link = _book(5)
    y = _claims(rng, link, "tweedie")
    X["noise"] = rng.integers(0, 2, len(X)).astype(float)
    gone = (X["region"] == "W").to_numpy()
    y[gone] = 0.0
    names, rest = ("age", "region", "noise"), X[~gone]
    model, _ = _fit(X, y, _terms(*names), family="tweedie")
    others, _ = _fit(rest, y[~gone], _terms(*names), family="tweedie")
    _leaves_the_others_alone(model, others, X, y, gone)
    errors = _errors(others)
    pd.testing.assert_series_equal(_errors(model)[errors.index], errors, rtol=1e-6)
    whole, own = model.metrics(X, y), others.metrics(rest, y[~gone])
    region = whole.coefficient_se["region"][:2]
    np.testing.assert_allclose(region, own.coefficient_se["region"], rtol=1e-6)
    np.testing.assert_allclose(whole.cooks_distance[~gone], own.cooks_distance, rtol=1e-6)
    p, expected = (
        [row.wald_p for row in m.summary()._coef_rows if row.name == "age"] for m in (model, others)
    )
    assert p == pytest.approx(expected, rel=1e-6)
    tables, _ = said_by(
        lambda: (model.drop1(X, y, test="F"), others.drop1(rest, y[~gone], test="F"))
    )
    p, expected = (table.set_index("feature")["p_value"][["age", "noise"]] for table in tables)
    np.testing.assert_allclose(p, expected, rtol=1e-4)


def test_a_base_region_without_a_claim_moves_nobody_else():
    """When the base region has no claims and every region has its own numeric slope, other regions would lose their predictions or SEs if the base and its slope were not held."""
    rng, X, link = _book(6)
    X["bonus"] = rng.integers(50, 121, len(X)).astype(float)
    y = _claims(rng, link + 0.01 * (X["bonus"].to_numpy() - 50))
    gone = (X["region"] == "N").to_numpy()
    y[gone] = 0.0

    def terms(base):
        return _terms("age", "broker", "bonus", region=Categorical(base=base))

    model, _ = _fit(X, y, terms("N"), interactions=[("bonus", "region")])
    others, _ = _fit(X[~gone], y[~gone], terms("S"), interactions=[("bonus", "region")])
    prices = _leaves_the_others_alone(model, others, X, y, gone, held=2)
    assert prices[gone].max() < prices[~gone].min()


@pytest.mark.parametrize("at, step", [(0, 1), (0, -1), (20251201, 1), (0, 1e-6)])
def test_a_number_with_claims_at_one_end_only(at, step):
    """A numeric column whose claims all sit at one endpoint must be detected regardless of origin, sign or scale, leaving other rows' predictions and SEs unchanged."""
    rng, X, link = _book(7)
    step_of = rng.choice([0.0, 0.37, 1.0], len(X), p=[0.9, 0.05, 0.05])
    X["code"] = at + step * step_of
    y, gone = _claims(rng, link), step_of > 0
    y[gone] = 0.0
    model, said = _fit(X, y, _terms("age", "region", "broker", "code"))
    others, _ = _fit(X[~gone], y[~gone], _terms("age", "region", "broker"))
    prices = _leaves_the_others_alone(model, others, X, y, gone)
    assert prices[step_of == 1.0].max() < prices[step_of == 0.37].max() < prices[~gone].min()
    assert [type(message) for message in said] == [SeparationWarning]


@pytest.mark.parametrize("option", ["level", "average"])
def test_a_flag_that_is_blank_for_some(option):
    """A claim-free numeric flag with blanks must still be held under ``missing='level'`` or ``'average'``, with blanks scored at the claim-bearing value."""
    rng, X, link = _book(1)
    y, known = _claims(rng, link), rng.random(len(X)) > 0.05
    gone = known & (rng.random(len(X)) < 0.03)
    X["flag"], X["blank"], y[gone] = np.where(known, gone, np.nan), ~known * 1.0, 0.0
    names = ("age", "region", "broker")
    model, said = _fit(X, y, _terms(*names, flag=Numeric(missing=option)))
    own = _terms(*names, "blank") if option == "level" else _terms(*names)
    others, _ = _fit(X[~gone], y[~gone], own)
    prices = _leaves_the_others_alone(model, others, X, y, gone)
    assert prices[gone].max() < 1e-3 * prices[~gone].min()
    assert [type(message) for message in said] == [SeparationWarning]
    assert "'flag' value 1: " in str(said[0])


@pytest.mark.parametrize("held", [object, str, "datetime64[s]"])
def test_a_number_held_as_objects_or_text(held):
    """A separated ``Numeric`` stored as objects, strings or datetimes must produce the same predictions and warning as a numeric column."""
    rng, X, link = _book(1)
    y, gone = _claims(rng, link), rng.random(len(X)) < 0.03
    X["flag"], y[gone] = gone.astype(int), 0.0
    plain, _ = _fit(X, y, _terms("region", "broker", "flag"))
    X["flag"] = X["flag"].astype(held)
    model, said = _fit(X, y, _terms("region", "broker", "flag"))
    (prices, reference), _ = said_by(lambda: (model.predict(X), plain.predict(X)))
    np.testing.assert_array_equal(prices, reference)
    assert [type(message) for message in said] == [SeparationWarning]


def test_a_count_that_splits_yes_from_no():
    """When a binomial count has all 0s below 2 and all 1s above 2, rows at 2 must fix all other predictions while both tails move towards their respective boundaries."""
    rng, X, link = _book(8, 4000)
    X["count"] = rng.integers(0, 5, len(X)).astype(float)
    y = _claims(rng, link, "binomial")
    low, high = (X["count"] < 2).to_numpy(), (X["count"] > 2).to_numpy()
    y[low], y[high] = 0.0, 1.0
    model, said = _fit(X, y, _terms("age", "region", "count"), family="binomial")
    others, _ = _fit(X[~low & ~high], y[~low & ~high], _terms("age", "region"), family="binomial")
    prices = _leaves_the_others_alone(model, others, X, y, low | high)
    assert prices[low].max() < 1e-3 and prices[high].min() > 1 - 1e-3
    assert "value 0 to 1:" in str(said[0]) and "value 3 to 4:" in str(said[0])


@pytest.mark.parametrize("brokers", [False, True])
def test_a_flag_that_is_the_outcome(brokers):
    """When a binomial flag coincides with the outcome and no mixed rows remain, the fit must still converge and predict within 0.001 of each outcome."""
    rng, X, _ = _book(9)
    y = X["flag"] = (rng.random(len(X)) < 0.1).astype(float)
    names = ("age", "region", "flag", "broker")[: 4 if brokers else 3]
    model, said = _fit(X, y, _terms(*names), family="binomial")
    assert model._reml_result.converged and model.result.converged
    assert [type(message) for message in said] == [SeparationWarning]
    (prices, _) = said_by(lambda: model.predict(X))
    np.testing.assert_allclose(prices, y, atol=1e-3)


def test_frequency_weights_are_the_policies_written_out():
    """Under frequency weights, zero-weight claim rows must not anchor a separated flag, and other predictions and SEs must match expanded rows."""
    rng, X, link = _book(11, 1500)
    y, weight = _claims(rng, link, "tweedie"), rng.integers(0, 4, 1500).astype(float)
    X["telematics"] = (rng.random(1500) < 0.06).astype(float)
    flag = X["telematics"].to_numpy() == 1.0
    weight[flag & (y > 0)] = 0.0
    names, how = ("age", "region", "broker"), {"family": "tweedie", "weight_semantics": "frequency"}
    model, _ = _fit(X, y, _terms(*names, "telematics"), weight=weight, **how)
    out = np.repeat(np.arange(1500), np.where(flag, 0, weight).astype(int))
    others, _ = _fit(X.iloc[out], y[out], _terms(*names), **how)
    keep = np.unique(out)
    (prices, reference), _ = said_by(lambda: (model.predict(X), others.predict(X.iloc[keep])))
    np.testing.assert_allclose(prices[keep], reference, rtol=1e-6)
    np.testing.assert_array_equal(model.result.separated_rows, np.flatnonzero(flag & (weight > 0)))
    errors = _errors(others)
    pd.testing.assert_series_equal(_errors(model)[errors.index], errors, rtol=1e-6)


@pytest.mark.parametrize("counted_from", [0, 1])
def test_two_covers_of_which_nobody_with_both_has_a_claim(counted_from):
    """When two numeric indicators separate only jointly, neither may show a model or robust SE, and the intercept keeps its SE only when shifting removes its coupling."""
    rng, X, link = _book(17)
    cover = rng.choice(["home", "work", "both"], len(X), p=[0.5, 0.45, 0.05])
    X["home"], X["work"] = (cover != "work") * 1.0, (cover != "home") * 1.0 - counted_from
    y, gone = _claims(rng, link), cover == "both"
    y[gone] = 0.0
    model, _ = _fit(X, y, _terms("region", "broker", "home", "work"))
    others, _ = _fit(X[~gone], y[~gone], _terms("region", "broker", "home"))
    _leaves_the_others_alone(model, others, X, y, gone)
    scored, own = model.metrics(X, y), others.metrics(X[~gone], y[~gone])
    for name in ("home", "work"):
        assert np.isnan(scored.feature_se(name)["se_coef"])
    robust, reference = model.sandwich_covariance(), others.sandwich_covariance()
    assert not {"home", "work"} & set(_errors(model, covariance=robust).index)
    printed = np.float64(model.summary(covariance=robust)._coef_rows[0].se)
    for error, expected in (
        (scored.intercept_se, own.intercept_se),
        (robust.se[0], reference.se[0]),
        (printed, reference.se[0]),
    ):
        expected = expected if counted_from else np.nan
        assert error == pytest.approx(expected, rel=1e-6, nan_ok=True)


@pytest.mark.parametrize("ages, held", [([38.0], 1), ([38.0, 52.0], 2)])
def test_a_curve_lost_with_its_policies_counts_what_they_could_tell(ages, held):
    """A spline-by-flag curve emptied by the hold must add 1 df when its rows share one age and 2 df when they span two or more ages."""
    rng, X, link = _book(18)
    gone, y = np.arange(len(X)) < 8, _claims(rng, link)
    X.loc[gone, "age"], X["flag"], y[gone] = np.resize(ages, 8), gone * 1.0, 0.0
    age = Spline(kind="cr", knots=[30, 45, 60], boundary=(18.0, 80.0))
    model, _ = _fit(X, y, _terms("region", "flag", age=age), interactions=[("age", "flag")])
    others, _ = _fit(X[~gone], y[~gone], _terms("region", age=age))
    _leaves_the_others_alone(model, others, X, y, gone, held=held)


@pytest.mark.parametrize(
    "cells, family, link",
    [
        (["N agent"], "poisson", None),
        (["N agent", "S web"], "poisson", None),
        (["N web", "S agent"], "poisson", None),
        (["N agent", "S web"], "binomial", "log"),
    ],
)
def test_a_crossed_cell_without_a_claim_leaves_and_is_named_once(cells, family, link):
    """Separated crossed cells — including the base-by-base cell — must leave the fit beside other factors and be counted and named once."""
    rng, X, predictor = _book(19, 3000)
    X["channel"] = rng.choice(["agent", "phone", "web"], len(X), p=[0.5, 0.3, 0.2])
    X["cell"] = X["region"] + " " + X["channel"]
    y, gone = _claims(rng, predictor, family), X["cell"].isin(cells).to_numpy()
    y[gone] = 0.0
    how, terms = {"family": family, "link": link}, _terms("region", "broker")
    terms["channel"] = Categorical(base="agent")
    model, (notice,) = _fit(X, y, terms, interactions=[("region", "channel")], **how)
    others, _ = _fit(X[~gone], y[~gone], _terms("broker", cell=Categorical()), **how)
    _leaves_the_others_alone(model, others, X, y, gone, held=len(cells))
    lines = [line for line in str(notice).splitlines() if line.startswith("  ")]
    assert str(notice).startswith(f"{len(cells)} crossed cell")
    named = ["'{}' x '{}'".format(*cell.split()) for cell in cells]
    assert [sum(name in line for line in lines) for name in named] == [1] * len(lines)


@pytest.mark.pins_behaviour
def test_a_flag_on_top_of_its_region_is_priced_the_same_in_either_order():
    """Control: pins that a claim-free region and a coincident numeric flag give identical predictions regardless of feature order."""
    rng, X, link = _book(24)
    y, gone = _claims(rng, link), X["region"].eq("S").to_numpy()
    X["pilot"], y[gone] = gone * 1.0, 0.0
    orders = ("age", "region", "pilot"), ("age", "pilot", "region")
    models = [_fit(X, y, _terms(*names))[0] for names in orders]
    np.testing.assert_allclose(*said_by(lambda: [m.predict(X) for m in models])[0], rtol=1e-6)


def test_a_searched_power_says_what_the_fit_says():
    """``estimate_p(fit_mode='reml')`` must emit only the separation warning, and ``screen_interactions`` must estimate dispersion without the excluded rows."""
    rng, X, link = _book(25)
    y, gone = _claims(rng, link, "tweedie"), X["region"].eq("S").to_numpy()
    y[gone] = 0.0
    model = SuperGLM(family=tweedie(p=1.5), features=_terms("age", "region", "broker"))
    _, said = said_by(lambda: model.estimate_p(X, y, fit_mode="reml"))
    assert [type(message) for message in said] == [SeparationWarning]
    screened, _ = said_by(lambda: model.screen_interactions(X, y))
    rest = SuperGLM(family=model._distribution, features=_terms("age", "region", "broker"))
    said_by(lambda: rest.fit_reml(X[~gone], y[~gone]))
    assert screened.attrs["phi"] == pytest.approx(rest.result.phi, rel=1e-4)


def test_robust_errors_read_the_policies_with_a_say():
    """Observation-level and clustered ``sandwich_covariance()`` must match the book without separated rows rather than shrinking SEs."""
    rng, X, link = _book(12)
    gone, y = rng.random(len(X)) < 0.1, _claims(rng, link)
    X["telematics"], y[gone] = gone.astype(float), 0.0
    model, _ = _fit(X, y, _terms("age", "region", "telematics"))
    others, _ = _fit(X[~gone], y[~gone], _terms("age", "region"))
    for cluster in (None, "broker"):
        labels = None if cluster is None else X[cluster].to_numpy()
        whole = model.sandwich_covariance(labels)
        rest = others.sandwich_covariance(None if labels is None else labels[~gone])
        at = next(g.sl for g in model._groups if g.name == "region")
        own = next(g.sl for g in others._groups if g.name == "region")
        np.testing.assert_allclose(whole.se[1:][at], rest.se[1:][own], rtol=1e-6)
        assert (whole.n_units, whole.n_clusters) == (rest.n_units, rest.n_clusters)


@pytest.mark.parametrize("base", ["N", "S"])
def test_robust_errors_do_not_warn_of_an_error_that_is_not_there(base):
    """Clustered sandwich covariance must not emit a few-cluster warning for a separated level whose SE is already blank."""
    rng, X, link = _book(12)
    y, office = _claims(rng, link), rng.integers(1, 12, len(X))
    y[X["region"] == "S"], office[X["region"] == "S"] = 0.0, 0
    model = SuperGLM(
        family="poisson", features=_terms("age", "region") | {"region": Categorical(base=base)}
    )
    said_by(lambda: model.fit(X, y))
    assert said_by(lambda: model.sandwich_covariance(office))[1] == []
    office[X["region"] == "W"] = 1
    said = said_by(lambda: model.sandwich_covariance(office))[1]
    assert len(said) == (base == "N") and all("1 of the 3" in str(one) for one in said)


def test_a_plain_fit_names_the_number_and_prints_no_error_for_it():
    """A plain ``fit()`` with a claim-free numeric flag must warn once, blank the flag's SEs, and keep SEs on other curves."""
    rng, X, link = _book(13)
    X["age"] = np.where(rng.random(len(X)) < 0.998, rng.uniform(18, 45, len(X)), 85.0)
    gone, y = rng.random(len(X)) < 0.03, _claims(rng, link)
    X["telematics"], y[gone] = gone.astype(float), 0.0
    terms = _terms("region", "telematics", age=Spline(kind="ps", k=14))
    model = SuperGLM(family="poisson", features=terms, spline_penalty=1.0)
    _, said = said_by(lambda: model.fit(X, y))
    assert [type(message) for message in said] == [SeparationWarning]
    assert "'telematics' value 1:" in str(said[0])
    assert "telematics" not in _errors(model).index
    tables = model.relativities(with_se=True)
    assert [np.isnan(tables[name]["se_log_relativity"]).any() for name in terms] == [0, 1, 0]
    assert "number: drop the column" in str(model.summary())
    for ask in (model.predict, lambda rows: model.predict_link(rows, se_fit=True)):
        told = [len(said_by(lambda: ask(X[rows]))[1]) for rows in (~gone, gone)]
        assert told == [0, 1]
    (_, error), _ = said_by(lambda: model.predict_link(X, se_fit=True))
    np.testing.assert_array_equal(np.isnan(error), gone)


@pytest.mark.parametrize("claims_at, moves", [(0, False), (2024, True)])
def test_the_effect_of_blank_years_has_an_error_unless_the_slope_moves_it(claims_at, moves):
    """After ``fit()``, a blank-row level on a separated numeric term must keep its SE when claims sit at 0 and blank it when coupled to a non-zero origin."""
    rng, X, link = _book(13)
    y, blank, gone = _claims(rng, link), rng.random(len(X)) < 0.1, rng.random(len(X)) < 0.05
    y[gone] = 0.0
    X["year"] = np.where(blank & ~gone, np.nan, claims_at - 1.0 * gone)
    model = SuperGLM(family="poisson", features=_terms("region", year=Numeric(missing="level")))
    said_by(lambda: model.fit(X, y))
    rows = {row.name: row.se for row in model.summary()._coef_rows}
    assert rows["year"] is None and np.isnan(rows["year[(missing)]"]) == moves


@pytest.mark.parametrize(
    "base, moved",
    [
        ("N", "region[S] bonus:region[S]"),
        (
            "S",
            "Intercept region[E] region[N] region[W] bonus "
            "bonus:region[E] bonus:region[N] bonus:region[W]",
        ),
    ],
)
def test_a_plain_fit_prints_no_error_that_moves_with_a_level_s_slope(base, moved):
    """A plain ``fit()`` with a separated per-level slope must warn once and blank SEs for every coefficient coupled to that slope."""
    X, y, _, terms, pairs = _separated_book("slope")
    terms = {"region": Categorical(base=base), "bonus": terms["bonus"]}
    model = SuperGLM(family="poisson", features=terms, interactions=pairs)
    _, said = said_by(lambda: model.fit(X, y))
    assert ["'bonus:region' level 'S'" in str(message) for message in said] == [True]
    rows = {row.name: row for row in model.summary()._coef_rows}
    assert {name for name, row in rows.items() if row.separated} == set(moved.split())
    assert {name for name, row in rows.items() if row.se is None} == set(moved.split())
    table = model.relativities(with_se=True, centering="mean")["region"].set_index("level")
    blank = table.index[table["se_log_relativity"].isna()]
    assert list(blank) == (["S"] if base == "N" else list(table.index))
    assert table["log_relativity"].drop("S").mean() == pytest.approx(0.0, abs=1e-9)
    for spec in (Numeric(), Polynomial(degree=2)):  # the base's slope is the number's own
        model = SuperGLM(family="poisson", features=terms | {"bonus": spec}, interactions=pairs)
        said_by(lambda: model.fit(X, y))
        errors = model.relativities(with_se=True)["bonus"]["se_log_relativity"]
        assert (np.isnan(errors) if base == "S" else np.isfinite(errors)).all()


def _slopes_found(model, y, read=None):
    """Run ``separated_slopes`` on ``model``'s design, optionally recording row counts read per call."""
    from superglm.diagnostics.separation import response_boundaries, separated_slopes

    class Column(np.ndarray):
        def __getitem__(self, rows):
            read.append(np.size(rows))
            return np.asarray(self)[rows]

    for matrix in model._dm.group_matrices if read is not None else ():
        matrix.M = matrix.M.view(Column)
    return separated_slopes(
        model._specs,
        {},
        model._groups,
        model._dm,
        y,
        np.ones(len(y)),
        response_boundaries(model._distribution, model._link),
        np.zeros(1 + model._dm.p, dtype=bool),
        together=True,
    )


def test_a_number_is_settled_by_the_first_policies_that_settle_it():
    """A non-separated numeric column in a large book must be settled by the initial stratified sample without scanning all rows."""
    rng, read = np.random.default_rng(14), []
    X = pd.DataFrame({"x": rng.integers(0, 5, 20000).astype(float)})
    y = rng.poisson(0.2, 20000).astype(float)
    model = SuperGLM(family="poisson", features={"x": Numeric()}).fit(X, y)
    assert _slopes_found(model, y, read) == [] and len(read) == 1 and read[0] <= 8192
    # Still settled in one pass even when a regular stride of rows has zero claims.
    y[::5] = 0.0
    read.clear()
    assert _slopes_found(model, y, read) == [] and len(read) == 1 and read[0] <= 8192


@pytest.mark.parametrize("family", ["poisson", "binomial"])
def test_numbers_together_are_settled_by_the_first_policies_that_settle_them(monkeypatch, family):
    """Multiple non-separated numeric columns must settle on the initial sample, skipping the LP on Poisson counts when positive rows span all directions."""
    import scipy.optimize

    programs, solve = [], scipy.optimize.linprog
    monkeypatch.setattr(
        scipy.optimize, "linprog", lambda *a, **k: programs.append(1) or solve(*a, **k)
    )
    rng, read = np.random.default_rng(15), []
    X = pd.DataFrame(rng.random((20000, 3)), columns=["a", "b", "c"])
    y = _claims(rng, np.full(20000, -1.5), family)
    model = SuperGLM(family=family, features=_terms("a", "b", "c")).fit(X, y)
    assert _slopes_found(model, y, read) == [] and len(set(read)) == 1 and read[0] <= 8192
    assert bool(programs) == (family == "binomial")


@pytest.mark.parametrize(
    "family, start, step",
    [
        ("poisson", 0, 1),
        ("binomial", 0, 1),
        ("poisson", 20251201, 1),
        ("poisson", 0, 1e15),
    ],
)
def test_two_columns_that_need_each_other(family, start, step, monkeypatch):
    """Two numeric columns that separate only jointly must be caught regardless of origin or scale, blanking both SEs and leaving other predictions unchanged."""
    monkeypatch.setattr("superglm.diagnostics.separation._FIRST_ROWS", 500, raising=False)
    rng, X, link = _book(20, 5000)
    count = rng.choice([0, 1, 2, 3], 5000, p=[0.84, 0.1, 0.04, 0.02])
    count[7] = 9  # Place the maximum outside the initial sample to verify full-book rescaling.
    X["convicted"], X["convictions"] = np.minimum(count, 1.0), start + step * count.astype(float)
    y, gone = _claims(rng, link, family), count > 1
    y[gone] = 0.0
    names = ("age", "region", "broker", "convicted")
    model, said = _fit(X, y, _terms(*names, "convictions"), family=family)
    others, _ = _fit(X[~gone], y[~gone], _terms(*names), family=family)
    prices = _leaves_the_others_alone(model, others, X, y, gone)
    assert 0 < prices[gone].max() < 1e-3 * prices[~gone].min()
    assert not {"convicted", "convictions"} & set(_errors(model).index)
    scored = model.metrics(X, y)
    for name in ("convicted", "convictions"):
        assert np.isnan(scored.feature_se(name)["se_coef"])
    marked = {row.name for row in model.summary()._coef_rows if row.separated}
    assert {"convicted", "convictions"} <= marked
    assert [type(message) for message in said] == [SeparationWarning]
    assert "'convicted' with 'convictions'" in str(said[0])


def _claims_at_the_lowest_bonus_only(lowest):
    """Return ``(X, y, gone)`` where region S has claims only at ``bonus == lowest``."""
    rng, X, link = _book(23, 3000)
    X["bonus"] = lowest + rng.integers(1, 101, 3000).astype(float)
    south = X["region"].eq("S").to_numpy()
    gone = south & (rng.random(3000) < 0.8)
    X.loc[south & ~gone, "bonus"] = lowest
    y = _claims(rng, link)
    y[gone] = 0.0
    return X, y, gone


def test_a_claim_without_weight_holds_no_slope_back():
    """A zero-weight row with a positive response must not prevent a separated per-level slope from being detected and held."""
    X, y, gone = _claims_at_the_lowest_bonus_only(0)
    one, weight = np.flatnonzero(gone)[0], np.ones(len(y))
    y[one], weight[one] = 1.0, 0.0
    terms, pairs = _terms("age", "region", "broker", "bonus"), [("bonus", "region")]
    model, said = _fit(X, y, terms, weight=weight, interactions=pairs)
    assert [type(message) for message in said] == [SeparationWarning]
    np.testing.assert_array_equal(model.result.separated_rows, np.flatnonzero(gone)[1:])


@pytest.mark.parametrize("lowest, reaches, leave", [(0, 0, 1), (0, 1, 0), (50, 0, 0)])
def test_a_cap_that_stops_a_slope_keeps_its_policies(lowest, reaches, leave):
    """A relativity cap reaching a per-level slope (or bounding its coupled level) gives a finite estimate, so its rows must stay in the fit with no warning."""
    X, y, gone = _claims_at_the_lowest_bonus_only(lowest)
    cap = Constraint.fit.cap(0.5, 2.0)
    region = Categorical(base="N", constraint=cap.with_interactions if reaches else cap)
    terms = _terms("age", "broker", "bonus", region=region)
    model, said = _fit(X, y, terms, interactions=[("bonus", "region")])
    assert len(model.result.held_level_columns) == leave
    if leave:
        np.testing.assert_array_equal(model.result.separated_rows, np.flatnonzero(gone))
    assert sum(isinstance(message, SeparationWarning) for message in said) == leave


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("base", ["N", "S"])
def test_a_penalty_that_stops_a_slope_leaves_nothing_to_name(base):
    """Control: pins that a selection penalty on per-level slopes keeps estimates finite and emits no separation warning."""
    X, y, _ = _claims_at_the_lowest_bonus_only(0)
    terms, pair = _terms("bonus", region=Categorical(base=base)), [("bonus", "region")]
    penalty = GroupLasso(lambda1=5.0, features={"bonus:region"})
    model = SuperGLM(family="poisson", penalty=penalty, features=terms, interactions=pair)
    assert said_by(lambda: model.fit(X.assign(bonus=X["bonus"] / 100), y))[1] == []


@pytest.mark.parametrize("alone", [True, False])
def test_a_product_of_two_numbers_without_a_claim(alone):
    """A claim-free product of two numeric indicators must be held and warned of, whether alone or alongside a claim-free parent."""
    rng, X, link = _book(41)
    X["young"], X["sport"] = rng.integers(0, 2, 2000), (rng.random(2000) < 0.1).astype(float)
    gone, y = (X["sport"] * (X["young"] if alone else 1) == 1).to_numpy(), _claims(rng, link)
    y[gone] = 0.0
    terms = _terms("age", "region", "broker", "young", "sport")
    model, said = _fit(X, y, terms, interactions=[("young", "sport")])
    if not alone:
        del terms["sport"]
    others, _ = _fit(X[~gone], y[~gone], terms)
    prices = _leaves_the_others_alone(model, others, X, y, gone, held=1 if alone else 2)
    assert 0 < prices[gone].max() < 1e-3 * prices[~gone].min()
    assert [type(message) for message in said] == [SeparationWarning]
    assert ("'young:sport'" if alone else "'sport'") in str(said[0])


@pytest.mark.parametrize("base", ["N", "S"])
def test_two_slopes_of_a_region_that_need_each_other(base):
    """Two per-level slopes that separate only jointly on one region must be caught together, leaving all other predictions unchanged."""
    rng, X, link = _book(21, 3000)
    new, two = rng.integers(0, 2, (2, 3000)).astype(float)
    south = rng.random(3000) < 0.12
    X["region"] = np.where(south, "S", X["region"].replace("S", "N"))
    X["new"], X["two"] = np.where(south & (two == 0), 0.0, new), two
    gone = south & (X["new"] < two).to_numpy()
    y = _claims(rng, link)
    y[gone] = 0.0
    terms = _terms("age", "broker", "new", "two", region=Categorical(base=base))
    how = {"interactions": [("new", "region"), ("two", "region")]}
    model, said = _fit(X, y, terms, **how)
    others, _ = _fit(X, y, terms, weight=(~gone).astype(float), **how)
    prices = _leaves_the_others_alone(model, others, X, y, gone)
    assert 0 < prices[gone].max() < 1e-3 * prices[~gone].min()
    assert all("'new:region'" in str(m) and "'two:region'" in str(m) for m in said) and said


@pytest.mark.parametrize(
    "kind, values",
    [("years", "'age' 79 to 89"), ("days", "'age' 78.0"), ("polynomial", "'earlier' 1 to 3")],
)
def test_a_line_in_pieces_or_a_polynomial_that_runs_off(kind, values):
    """Claim-free stretches of a ``Piecewise`` term (dense or sparse) and claim-free values of a ``Polynomial`` must leave the solve without moving other rows."""
    rng, X, link = _book(22, 3000)
    y, terms = _claims(rng, link), _terms("region", "broker")
    if kind != "polynomial":
        ages = rng.uniform(18, 90, 3000)
        X["age"] = np.floor(ages) if kind == "years" else ages
        gone, held = (X["age"] > 78).to_numpy(), 1
        whole = terms | {"age": Piecewise(breaks=[30, 45, 60, 78])}
        rest = terms | {"age": Piecewise(breaks=[30, 45, 60])}
    else:
        X["earlier"] = rng.choice([0.0, 1.0, 2.0, 3.0], 3000, p=[0.9, 0.05, 0.03, 0.02])
        gone, held = (X["earlier"] > 0).to_numpy(), 2
        whole, rest = terms | {"earlier": Polynomial(degree=2)}, terms
    y[gone] = 0.0
    model, said = _fit(X, y, whole)
    others, _ = _fit(X[~gone], y[~gone], rest)
    _leaves_the_others_alone(model, others, X, y, gone, held=held)
    assert [type(message) for message in said] == [SeparationWarning]
    assert values in str(said[0])


def _runs_off(kind, family="poisson", side=0.0, extra=False):
    """Return ``(X, y, gone, term, rest)`` for a curve whose upper end answers ``side`` only.

    ``rest`` is the matching curve fitted when the boundary-only rows ``gone`` are omitted.
    """
    rng = np.random.default_rng(6)
    X = pd.DataFrame({"age": rng.integers(18, 90, 3000).astype(float)})
    X["band"] = np.array(list("abcde"), dtype=object)[np.digitize(X["age"], [30, 45, 60, 79])]
    y, gone = _claims(rng, -0.6 + 0.01 * X["age"].to_numpy(), family), (X["age"] > 78).to_numpy()
    if extra:  # A special level and blank rows, each with responses of its own.
        at = rng.random(3000)
        X.loc[at < 0.2, "band"] = "none"
        X.loc[at < 0.1, "band"] = None
        gone = gone & (at >= 0.2)
    y[gone] = side
    order, more = list("abcde"), {"specials": ["none"], "missing": "level"} if extra else {}
    lines = {
        "range": lambda whole: Piecewise(breaks=[30.0, 60.0, 78.0][: 2 + whole]),
        "pieces": lambda whole: Piecewise(breaks=order[1 : 3 + whole]),
        "powers": lambda whole: Polynomial(degree=3 + whole),
    }
    own, rest = (
        lines[kind](whole)
        if kind == "range"
        else OrderedCategorical(
            order=order[: 4 + whole], base="b", basis=lines[kind](whole), **more
        )
        for whole in (True, False)
    )
    return X, y, gone, own, rest


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize(
    "kind, family, side, extra",
    [
        ("range", "poisson", 0.0, False),
        ("range", "binomial", 1.0, False),
        ("pieces", "poisson", 0.0, False),
        ("pieces", "poisson", 0.0, True),
        ("powers", "binomial", 0.0, False),
        ("powers", "binomial", 1.0, True),
    ],
)
def test_a_curve_without_a_penalty_leaves_out_its_end_without_responses(
    kind, family, side, extra, method
):
    """An unpenalised curve's boundary-only end must warn, blank its SE, and leave the centre alone.

    Otherwise the runaway end silently distorts predictions, errors and every other level's
    mean-centred relativity.
    """
    X, y, gone, own, rest = _runs_off(kind, family, side, extra)
    name = "age" if kind == "range" else "band"
    model = SuperGLM(family=family, features={name: own}, selection_penalty=0.0)
    others = SuperGLM(family=family, features={name: rest}, selection_penalty=0.0)
    _, said = said_by(lambda: getattr(model, method)(X, y))
    said_by(lambda: getattr(others, method)(X[~gone], y[~gone]))
    named = "'age' 79 to 89" if kind == "range" else "'band' level 'e'"
    assert [type(told) for told in said] == [SeparationWarning] and named in str(said[0])
    for rows, times in ((gone, 1), (~gone, 0)):
        told = said_by(lambda rows=rows: model.predict(X[rows]))[1]
        assert [type(one) for one in told] == [SeparationWarning] * times
        assert all(named.replace("level 'e'", "levels e") in str(one) for one in told)
    np.testing.assert_allclose(model.predict(X[~gone]), others.predict(X[~gone]), rtol=1e-6)
    (_, error), _ = said_by(lambda: model.predict_link(X, se_fit=True))
    np.testing.assert_array_equal(np.isnan(error), gone)
    table, reference = (
        m.relativities(with_se=True, centering="mean")[name] for m in (model, others)
    )
    kept = ~table["separated"].to_numpy()
    assert kept.sum() == len(table) - 1 and np.isnan(table["se_log_relativity"][~kept]).all()
    for column in ("log_relativity", "se_log_relativity"):
        np.testing.assert_allclose(table[column][kept], reference[column], atol=2e-6)
    report = model.term_inference(name, centering="mean")
    np.testing.assert_allclose(report.log_relativity, table["log_relativity"])
    np.testing.assert_allclose(report.se_log_relativity, table["se_log_relativity"])
    refused = SuperGLM(
        family=family, features={name: own}, selection_penalty=0.0, separation="error"
    )
    with pytest.raises(SeparationError):
        getattr(refused, method)(X, y)


@pytest.mark.parametrize("kind", ["range", "pieces", "powers"])
def test_the_rating_table_names_a_curve_s_end_without_claims(kind):
    """Rating-table export must not fail on a clipped claimless end, and its note must mark it."""
    X, y, _, own, _ = _runs_off(kind)
    name, marked = ("age", "89") if kind == "range" else ("band", "e")
    model = SuperGLM(family="poisson", features={name: own}, selection_penalty=0.0)
    payload, _ = said_by(lambda: model.fit(X, y).rating_table_payload(X, y))
    (block,) = [b for b in payload.main_effects if b.name == name]
    assert block.note is not None and block.note.startswith(f"Not estimates: {marked}. ")


@pytest.mark.parametrize("kind", ["range", "pieces", "powers"])
def test_a_distributional_fit_names_a_curve_s_end_without_claims(kind):
    """SuperLSS must warn at fit and predict, and blank SEs, for a curve's claimless end."""
    from superglm import SuperLSS
    from superglm.distributional import PoissonLS

    X, y, gone, own, _ = _runs_off(kind)
    name = "age" if kind == "range" else "band"
    model = SuperLSS(PoissonLS(), mean={name: own})
    _, said = said_by(lambda: model.fit(X, y))
    named = "'mean:age' 79 to 89" if kind == "range" else "'mean:band' level 'e'"
    assert [named in str(told) for told in said if type(told) is SeparationWarning] == [True]
    told = [said_by(lambda rows=rows: model.predict(X[rows]))[1] for rows in (gone, ~gone)]
    assert [[type(one) for one in each] for each in told] == [[SeparationWarning], []]
    (_, error), _ = said_by(lambda: model.predict_link(X, se_fit=True))
    np.testing.assert_array_equal(np.isnan(np.ravel(error)), gone)


def _by_engine(engine, name, term, X, y):
    """Fit one Poisson term with ``engine`` and return the model and its separation warnings."""
    from superglm import SuperLSS
    from superglm.distributional import PoissonLS

    if engine == "SuperGLM":
        model = SuperGLM(family="poisson", features={name: term}, selection_penalty=0.0)
    else:
        model = SuperLSS(PoissonLS(), mean={name: term})
    said = said_by(lambda: model.fit(X, y))[1]
    return model, [told for told in said if type(told) is SeparationWarning]


def _set_by_hand(model, level, X, y):
    """Return ``model`` with one level or knot of its single term hand-edited to 0.9."""
    from superglm.editor import EditorSession

    session = EditorSession.from_model(model, train_data=(X, y))
    ((name, term),) = session._terms.items()
    session.set_values(name, [list(term.levels or term.x).index(level)], [np.log(0.9)])
    return said_by(session.to_model)[0]


@pytest.mark.parametrize("engine", ["SuperGLM", "SuperLSS"])
def test_two_ends_of_a_curve_are_two_ranges(engine):
    """Two claimless ends of a curve must be named separately across fit, predict, save and export.

    Hand-editing one end must clear only that end's warning, leaving the other named.
    """
    X, y, high, own, _ = _runs_off("range")
    low = (X["age"] < 30).to_numpy()
    y[low] = 0.0
    model, said = _by_engine(engine, "age", own, X, y)
    ends = {"age' 18 to 29": low, "age' 79 to 89": high}
    assert [all(end in str(told) for end in ends) for told in said] == [True]
    saved, edited = pickle.loads(pickle.dumps(model)), _set_by_hand(model, 89.0, X, y)
    for fitted, left in ((model, [*ends]), (saved, [*ends]), (edited, [*ends][:1])):
        for rows in (low, high, ~low & ~high):
            told = " ".join(str(one) for one in said_by(lambda r=rows: fitted.predict(X[r]))[1])
            assert [end for end in ends if end in told] == [e for e in left if ends[e] is rows]
            assert bool(told) == any(ends[end] is rows for end in left)
    if engine == "SuperGLM":
        payload, _ = said_by(lambda: model.rating_table_payload(X, y))
        assert payload.main_effects[0].note.startswith("Not estimates: 18, 89. ")


def test_neighbours_that_leave_opposite_ways_are_two_ends():
    """Adjacent all-0 and all-1 ends must be recorded separately so each warns on its own rows.

    Hand-editing the all-0 end must leave the all-1 end named on its predictions.
    """
    X = pd.DataFrame({"age": np.tile(np.arange(5.0), 60)})
    y = (np.repeat(np.arange(60), 5) < np.tile([0, 60, 24, 30, 36], 60)).astype(float)
    curve = Piecewise([1.0, 2.0, 3.0], base=2.0)
    model = SuperGLM(family="binomial", features={"age": curve}, selection_penalty=0.0)
    said_by(lambda: model.fit(X, y))
    for fitted, left in ((model, (0, 1)), (_set_by_hand(model, 0.0, X, y), (1,))):
        for at in (0, 1, 2):
            told = said_by(lambda at=at: fitted.predict(X[at : at + 1]))[1]
            named = [age for age in (0, 1) if any(f"'age' {age}." in str(one) for one in told)]
            assert named == [age for age in left if age == at] and len(told) == len(named)


@pytest.mark.parametrize("engine", ["SuperGLM", "SuperLSS"])
@pytest.mark.parametrize("dead", [("none",), ("e", "none")])
def test_a_level_set_by_hand_leaves_the_others_as_they_were(dead, engine):
    """Hand-editing one claimless ordered or special level must keep warnings on the others.

    Both on-curve ("e") and special ("none") levels must keep their warning and blank SE until set.
    """
    X, y, _, _, _ = _runs_off("pieces")
    X.loc[::5, "band"] = "none"
    band, basis = X["band"].to_numpy(), Piecewise(breaks=list("bcd"))
    y = np.where(np.isin(band, dead), 0.0, y + 1.0)
    own = OrderedCategorical(order=list("abcde"), base="b", specials=["none"], basis=basis)
    model, _ = _by_engine(engine, "band", own, X, y)
    for level in dead:
        edited = _set_by_hand(model, level, X, y)
        for other in ("a", "e", "none"):
            rows = X[band == other]
            told = said_by(lambda rows=rows: edited.predict(rows))[1]
            (_, error), _ = said_by(lambda rows=rows: edited.predict_link(rows, se_fit=True))
            left = other in dead and other != level
            assert [type(one) for one in told] == [SeparationWarning] * left
            assert np.isnan(np.ravel(error)).all() == left


def test_blank_rows_are_read_from_the_centre_of_the_table():
    """A blank-row level must be centred on the same non-separated knots as the main table.

    Blank rows and age 2 both average two claims, so they must show identical relativities and SEs.
    """
    X = pd.DataFrame({"age": np.tile([0.0, 1.0, 2.0, 3.0, 4.0, np.nan], 60)})
    y = np.tile([1.0, 1.0, 2.0, 4.0, 0.0, 2.0], 60)
    own = Piecewise([1.0, 2.0, 3.0], base=2.0, missing="level")
    model = SuperGLM(family="poisson", features={"age": own}, selection_penalty=0.0)
    said_by(lambda: model.fit(X, y))
    report = model.term_inference("age", centering="mean")
    table = model.relativities(with_se=True, centering="mean")["age"]
    blank = report.missing.relativity, report.missing.se_log_relativity
    of_table = [table[column].iloc[5] for column in ("relativity", "se_log_relativity")]
    np.testing.assert_allclose(blank, of_table)
    np.testing.assert_allclose([blank[0], report.relativity[2]], 2 / 8**0.25, rtol=1e-6)


@pytest.mark.parametrize("rule, runs", [("decreasing", True), ("increasing", False)])
def test_a_distributional_fit_reads_the_rules_of_a_curve(rule, runs):
    """SuperLSS must name a claimless end only when its fit-time shape rule lets that end fall."""
    X, y, gone, _, _ = _runs_off("range")
    own = Piecewise(breaks=[30.0, 60.0, 78.0], constraint=getattr(Constraint.fit, rule))
    model, said = _by_engine("SuperLSS", "age", own, X, y)
    assert ["'mean:age' 79 to 89" in str(told) for told in said] == [True] * runs
    assert (model.predict(X[gone]).max() < 1e-3) == runs


@pytest.mark.parametrize(
    "family, parameter, bounds, runs",
    [
        ("Hurdle", "zero", "increasing", True),
        ("Hurdle", "zero", "decreasing", False),
        ("ZIP", "extra_zero", "increasing", True),
        ("ZIP", "extra_zero", "decreasing", False),
        ("TweedieLSS", "dispersion", (0.5, None), True),
        ("TweedieLSS", "dispersion", (None, 2.0), False),
        ("Hurdle", "mean", "increasing", True),
        ("BetaLSS", "mean", (0.5, 2.0), True),
    ],
)
def test_a_rule_stops_an_end_without_claims_on_the_side_its_parameter_runs_to(
    family, parameter, bounds, runs
):
    """SuperLSS must check fit-time rules against the direction zero responses drive each parameter.

    Zeros push zero-probability and dispersion parameters up, while hurdle and beta amount
    parameters ignore zeros and cannot be bounded by a rule at a claimless end.
    """
    from superglm import SuperLSS
    from superglm.distributional import ZIP, BetaLSS, GammaLS, Hurdle, TweedieLSS

    laws = {
        "Hurdle": Hurdle(GammaLS()),
        "ZIP": ZIP(),
        "TweedieLSS": TweedieLSS(),
        "BetaLSS": BetaLSS(zeros=True),
    }
    rng = np.random.default_rng(1)
    age = rng.uniform(18, 90, 500)
    X, gone = pd.DataFrame({"age": age}), age > 78
    y = np.where(gone, 0.0, rng.poisson(2.0, 500))
    if family == "BetaLSS":
        y = np.where(y == 0.0, 0.0, rng.beta(2.0, 3.0, 500))
    fit = Constraint.fit
    rule = getattr(fit, bounds) if isinstance(bounds, str) else fit.cap(*bounds)
    own = Piecewise([30.0, 60.0, 78.0], base=60.0, constraint=rule)
    model = SuperLSS(laws[family], **{parameter: {"age": own}})
    told = [one for one in said_by(lambda: model.fit(X, y))[1] if type(one) is SeparationWarning]
    assert [f"'{parameter}:age'" in str(one) for one in told] == [True] * runs
    (_, error), _ = said_by(lambda: model.predict_link(X, se_fit=True))
    np.testing.assert_array_equal(np.isnan(error[parameter]), gone & runs)


@pytest.mark.parametrize("link, falls", [("logit", "no zero"), ("cloglog", "zeros")])
def test_a_rule_stops_either_end_of_a_zero_part_on_the_side_its_link_runs_to(link, falls):
    """Pin link-aware shape-rule blocking at both ends of a hurdle's standalone zero part.

    On logit, zeros push the predictor upwards and never-zero rows downwards (the reverse on
    cloglog); without this, bounded ends warn falsely or unbounded ends go unnamed.
    """
    from superglm import SuperLSS
    from superglm.distributional import Hurdle, PoissonLS

    rng, family = np.random.default_rng(1), Hurdle(PoissonLS())
    age = rng.uniform(18, 90, 500)
    X, gone, mixed = pd.DataFrame({"age": age}), age > 78, rng.poisson(2.0, 500)
    for end, y in (("zeros", np.where(gone, 0, mixed)), ("no zero", np.where(gone, 1, mixed))):
        for rule in ("decreasing", "increasing"):
            own = Piecewise([30.0, 60.0, 78.0], base=60.0, constraint=getattr(Constraint.fit, rule))
            model = SuperLSS(family, family.mean(), family.zero({"age": own}, link=link))
            told = [str(one) for one in said_by(lambda: model.fit(X, y.astype(float)))[1]]
            runs = (end == falls) == (rule == "decreasing")
            assert any("'zero:age'" in one for one in told) == runs


def test_the_intercept_s_note_names_the_term_whose_base_has_no_claims():
    X, y, _, _, _ = _runs_off("pieces")
    own = OrderedCategorical(order=list("abcde"), base="e", basis=Piecewise(breaks=list("bcd")))
    model, _ = _by_engine("SuperLSS", "band", own, X, y)
    assert "The intercept depends on separated 'band' e." in str(model.summary())


@pytest.mark.parametrize("where, named", [("base", "'age' 0"), ("set", "a[B] x b[P], a[A] x b[P]")])
def test_the_intercept_s_note_names_a_base_or_a_set_without_claims(where, named):
    """SuperLSS summary must name the claimless curve base or joint set moving the intercept."""
    X = pd.DataFrame({"age": np.tile(np.arange(5.0), 80)})
    X["a"], X["b"] = np.tile(list("AABBC"), 80), np.tile(list("PQPQP"), 80)
    if where == "base":
        terms, dead = {"age": Piecewise([1.0, 2.0, 3.0], base=0.0)}, X["age"].eq(0)
    else:
        terms = {"a": Categorical(base="A"), "b": Categorical(base="P")}
        dead = X["age"].isin([0, 2])
    from superglm import SuperLSS
    from superglm.distributional import PoissonLS

    model = SuperLSS(PoissonLS(), mean=terms)
    said_by(lambda: model.fit(X, np.where(dead, 0.0, 2.0)))
    assert f"The intercept depends on separated {named}." in str(model.summary())


def _one_group_beside(base, bounds, method):
    """Return mean-centred inference and warnings for ``g`` capped at ``bounds`` beside ``h``.

    Level "z" of ``g`` has claims only beside level "A" of ``h``, where no other level appears.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"g": np.tile([*"1234", "z", "z"], 200)})
    X["h"], X["x"] = np.repeat(np.tile(list("1234"), 50), 6), rng.uniform(size=1200)
    X.loc[X.index % 6 == 5, "h"] = "A"
    y = rng.poisson(np.tile([1.0, 2.0, 3.0, 4.0, 0.0, 4.0], 200)).astype(float)
    y[:6] = [1.0, 2.0, 3.0, 4.0, 0.0, 4.0]
    rule = None if bounds is None else Constraint.fit.cap(*bounds)
    g = Categorical(base=base, constraint=rule)
    features = {"g": g, "h": Categorical(base="1"), "x": Spline(kind="cr", k=5)}
    model = SuperGLM(family="poisson", features=features, selection_penalty=0.0)
    said = said_by(lambda: getattr(model, method)(X, y))[1]
    return model.term_inference("g", centering="mean"), said


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize(
    "base, bounds, runs",
    [
        ("2", (None, 10.0), True),
        ("2", (0.05, None), False),
        ("z", (0.05, None), True),
        ("z", (None, 10.0), False),
    ],
)
def test_a_cap_with_one_side_stops_only_that_side(base, bounds, runs, method):
    """A one-sided relativity cap must stop divergence only on the side it bounds.

    An unbounded side must warn and match the uncapped fit; a bounded side must hold at the cap
    with finite SEs and no warning.
    """
    table, said = _one_group_beside(base, bounds, method)
    assert [type(told) for told in said] == [SeparationWarning] * runs
    if runs:
        free, _ = _one_group_beside(base, None, method)
        np.testing.assert_array_equal(table.separated, free.separated)
        np.testing.assert_allclose(table.log_relativity[:4], free.log_relativity[:4], atol=1e-5)
    else:
        assert table.separated is None and np.isfinite(table.se_log_relativity).all()
        against, highest = table.relativity[4], table.relativity[3]
        ratio = highest / against if base == "z" else against / table.relativity[1]
        assert ratio == pytest.approx(bounds[base == "z"], rel=1e-5)


@pytest.mark.pins_behaviour
def test_a_ceiling_on_a_level_already_named_asks_for_no_full_search(monkeypatch):
    """Control: pins that the cheap screen settles a book whose claimless level is already named.

    A ceiling alone leaves that level free to fall, which must not trigger a dense joint search.
    """
    from superglm.diagnostics import separation

    X = pd.DataFrame({"g": np.tile(list("abcz"), 100), "h": np.repeat(list("uv"), 200)})
    y = np.where(X["g"].eq("z"), 0.0, 1.0)
    y[X["g"].eq("a") & X["h"].eq("u")] = 0.0  # A cell at 0, so that the search has a question.
    monkeypatch.setattr(separation, "_unmoved", lambda _: pytest.fail("a full search"))
    g = Categorical(base="b", constraint=Constraint.fit.cap(None, 5.0))
    model = SuperGLM(family="poisson", features={"g": g, "h": Categorical(base="u")})
    assert ["'g' level 'z'" in str(told) for told in said_by(lambda: model.fit(X, y))[1]] == [True]


@pytest.mark.parametrize("base_claims", [True, False])
@pytest.mark.parametrize("bounds", [None, (None, 5.0), (0.2, None)])
def test_a_joint_set_is_searched_apart_from_the_levels_it_does_not_reach(
    bounds, base_claims, monkeypatch
):
    """Joint separation over two levels of a 300-level factor must search only the connected part.

    Passing all 300 columns into the cubic-cost dense search would make wide factors slow.
    """
    from superglm.diagnostics import separation

    g = np.arange(300).repeat(3)
    X = pd.DataFrame({"g": np.char.add("g", g.astype(str)), "h": np.tile(list("uvv"), 300)})
    alone = np.isin(g, [7, 8])
    X.loc[alone, "h"] = np.tile(list("uvw"), 2)
    y = np.where(alone & X["h"].ne("w"), 0.0, 1.0)
    y[0] = float(base_claims)
    widths, search = [0], separation._moved_cells
    monkeypatch.setattr(
        separation, "_moved_cells", lambda X, side: widths.append(X.shape[1]) or search(X, side)
    )
    rule = None if bounds is None else Constraint.fit.cap(*bounds)
    features = {"g": Categorical(base="g0", constraint=rule), "h": Categorical(base="u")}
    model = SuperGLM(family="poisson", features=features, selection_penalty=0.0)
    _, said = said_by(lambda: model.fit(X, y))
    assert ["g[g7] x h[u]" in str(told) for told in said] == [True] * (bounds != (0.2, None))
    assert max(widths) <= 5


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_the_centre_is_the_same_whichever_level_is_the_base(method):
    """Choosing a jointly separated base must leave mean-centred relativities and SEs unchanged."""
    (table, _), (other, _) = (_one_group_beside(base, None, method) for base in ("z", "2"))
    np.testing.assert_array_equal(table.separated, [False] * 4 + [True])
    np.testing.assert_allclose(table.log_relativity[:4], other.log_relativity[:4], atol=1e-5)
    np.testing.assert_allclose(table.se_log_relativity, other.se_log_relativity, rtol=1e-4)


def test_a_curve_without_claims_leaves_the_centre_to_the_levels_that_have_some():
    """Mean-centring must use the largest comparable group when the curve and a special separate.

    Only specials A and B (1 and 4 claims) remain comparable, giving relativities 0.5 and 2.
    """
    order = list("12345")
    X = pd.DataFrame({"g": np.tile([*order, *"ABCC"], 50), "h": np.repeat(order * 10, 9)})
    X.loc[X.index % 9 == 8, "h"] = "D"
    y = np.tile([0.0] * 5 + [1.0, 4.0, 0.0, 4.0], 50)
    g = OrderedCategorical(order=order, specials=list("ABC"), basis=Spline(kind="ps", k=5))
    h = OrderedCategorical(order=order, specials=["D"], basis=Polynomial(degree=1))
    model = SuperGLM(family="poisson", features={"g": g, "h": h}, selection_penalty=0.0)
    said_by(lambda: model.fit(X, y))
    table = model.term_inference("g", centering="mean")
    np.testing.assert_allclose(table.relativity[5:7], [0.5, 2.0], rtol=1e-5)


@pytest.mark.parametrize(
    "without, rules, runs",
    [
        (("A", "Q"), {"a": (0.25, None)}, True),
        (("A", "Q"), {"a": (None, 4.0)}, False),
        (("B", "Q"), {"a:b": (0.25, None)}, False),
        (("B", "P"), {"a:b": (None, 4.0)}, False),
    ],
)
def test_a_crossed_cell_without_a_claim_is_named_where_the_rules_let_it_run(without, rules, runs):
    """A claimless crossed cell must warn and fall to zero only where fit-time caps leave it free.

    Where a reaching parent cap or an interaction cap bounds the cell, it stays finite and silent.
    """
    X = pd.DataFrame([(a, b) for a in "AB" for b in "PQ" for _ in range(40)], columns=["a", "b"])
    y = np.repeat([1.0, 2.0, 3.0, 4.0], 40)
    gone = (X["a"].eq(without[0]) & X["b"].eq(without[1])).to_numpy()
    y[gone] = 0.0
    caps = {name: Constraint.fit.cap(*bounds) for name, bounds in rules.items()}
    a = superglm.cat("a", base="A", constraint=caps["a"].with_interactions if "a" in caps else None)
    b = superglm.cat("b", base="P")
    pair = superglm.interaction(a, b, constraint=caps.get("a:b"))
    model = SuperGLM(family="poisson", terms=[a, b, pair], selection_penalty=0.0)
    _, said = said_by(lambda: model.fit(X, y))
    assert [type(told) for told in said] == [SeparationWarning] * runs
    price = model.predict(X)
    assert (price[gone].max() < 1e-5) if runs else (price[gone].min() > 0.1)


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("rule, runs", [("decreasing", True), ("increasing", False)])
def test_a_shape_rule_stops_an_end_without_claims_only_against_its_direction(rule, runs, method):
    """A fit-time shape rule must stop a claimless upper end only when it forbids falling there.

    A decreasing curve still runs off and warns above 78; an increasing curve stays finite and
    silent.
    """
    X, y, gone, _, _ = _runs_off("range")
    own = Piecewise(breaks=[30.0, 60.0, 78.0], constraint=getattr(Constraint.fit, rule))
    model = SuperGLM(family="poisson", features={"age": own}, selection_penalty=0.0)
    _, said = said_by(lambda: getattr(model, method)(X, y))
    assert ["'age' 79 to 89" in str(told) for told in said] == [True] * runs
    assert (model.predict(X[gone]).max() < 1e-3) == runs


def _claims_by_cell(*claims):
    """Return ``(z, y)`` for 120 rows per cell carrying ``claims`` concentrated at low ``z``."""
    at = [(120 * (np.arange(0.5, n) / max(n, 1)) ** 2).astype(int) for n in claims]
    y = np.column_stack([np.bincount(own, minlength=120) for own in at])
    return np.repeat(np.arange(120) / 120, len(claims)), y.ravel().astype(float)


@pytest.mark.parametrize("base", [0.0, 2.0])
@pytest.mark.parametrize(
    "rule, means",
    [("increasing", [0, *[950 / 480] * 4]), ("decreasing", [*[819 / 360] * 3, 131 / 120, 0])],
)
def test_a_shape_rule_beside_claimless_ends_charges_the_claims_there_are(rule, means, base):
    """Constrained REML with claimless ends must still match total observed claims and pool means.

    With claims only at 1 to 3, increasing pools 1 to 4 and decreasing pools 0 to 2 while the
    unconstrained end runs off.
    """
    z, y = _claims_by_cell(0, 282, 537, 131, 0)
    X = pd.DataFrame({"age": np.tile(np.arange(5.0), 120), "z": z})
    own = Piecewise([1.0, 2.0, 3.0], base=base, constraint=getattr(Constraint.fit, rule))
    terms = {"age": own, "z": Spline(kind="cr", k=5)}
    model = SuperGLM(family="poisson", features=terms, selection_penalty=0.0)
    said_by(lambda: model.fit_reml(X, y))
    price = model.predict(X)
    assert model.result.converged and price.sum() == pytest.approx(950.0, rel=1e-6)
    np.testing.assert_allclose(price.reshape(120, 5).mean(axis=0), means, atol=1e-4)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("base", ["P", "Q"])
def test_a_floor_that_reaches_cells_without_a_claim_charges_the_claims_there_are(base):
    """Control: pins that a reaching floor beside claimless cells matches total observed claims.

    Nobody at P has a claim, and at Q B's 141 claims against A's 419 hit the 0.8 floor, so A
    predicts 560 / 216 per row regardless of which level is the base.
    """
    z, y = _claims_by_cell(0, 419, 0, 141)
    X = pd.DataFrame({"a": np.tile(list("AABB"), 120), "b": np.tile(list("PQPQ"), 120), "z": z})
    a = superglm.cat("a", base="A", constraint=Constraint.fit.cap(0.8, None).with_interactions)
    b = superglm.cat("b", base=base)
    terms = [a, b, superglm.interaction(a, b), superglm.s("z", k=5, kind="cr")]
    model = SuperGLM(family="poisson", terms=terms, selection_penalty=0.0)
    said_by(lambda: model.fit_reml(X, y))
    means = model.predict(X).reshape(120, 4).mean(axis=0)
    np.testing.assert_allclose(means, np.array([0.0, 1.0, 0.0, 0.8]) * 560 / 216, atol=1e-4)


@pytest.mark.parametrize("base", ["N", "S"])
def test_a_polynomial_by_region_loses_the_policies_without_a_claim_only(base):
    """When one band of a cubic polynomial-by-region term has no claims, only those rows must leave while other bands keep their predictions and SEs."""
    rng, X, link = _book(3, 2400)
    X["band"] = rng.permutation(np.arange(2400) % 5).astype(float)
    south = (rng.random(2400) < 0.1) & (X["band"] < 4).to_numpy()
    X["region"], y = np.where(south, "S", "N"), _claims(rng, link)
    gone = south & (X["band"] == 0).to_numpy()
    y[gone] = 0.0
    assert all(y[south & (X["band"] == band)].sum() > 0 for band in (1, 2, 3))
    terms = _terms("broker", region=Categorical(base=base), band=Polynomial(degree=3))
    model, _ = _fit(X, y, terms, interactions=[("band", "region")])
    # Without them S has claims in three bands: two slopes beside its level.
    rest = X[~gone].assign(one=south * (X["band"] - 1.0), two=south * (X["band"] - 1.0) ** 2)
    others, _ = _fit(
        rest, y[~gone], _terms("broker", "one", "two", "region", band=Polynomial(degree=3))
    )
    X = X.assign(one=0.0, two=0.0)
    X.loc[~gone, ["one", "two"]] = rest[["one", "two"]]
    _leaves_the_others_alone(model, others, X, y, gone)


@pytest.mark.parametrize("by_year", [False, True])
@pytest.mark.parametrize("first", [0, 2024])
def test_a_row_that_left_no_longer_holds_a_number_back(first, by_year):
    """Once separated per-level rows leave, a numeric term that separates only afterwards must be caught, clamped in interactions, and held."""
    rng, X, link = _book(10, 3000)
    new = rng.random(3000) < 0.05
    X["region"] = np.where(new, "S", "N")
    X["year"] = first + rng.integers(0, 2, 3000).astype(float)
    late = new & (X["year"] > first).to_numpy()
    none = ~new & (rng.random(3000) < 0.04)
    X["discount"] = 1.0 - none + late
    y = _claims(rng, link)
    gone = late | none
    y[gone] = 0.0
    assert y[new].sum() > 0
    pairs = [("year", "region"), ("discount", "year")][: 1 + by_year]
    model, said = _fit(X, y, _terms("broker", "region", "year", "discount"), interactions=pairs)
    others, _ = _fit(X[~gone], y[~gone], _terms("broker", "region", "year"))
    prices = _leaves_the_others_alone(model, others, X, y, gone, held=2 + by_year)
    assert prices[gone].max() < prices[~gone].min()
    assert any("'discount'" in str(message) for message in said)


@pytest.mark.parametrize(
    "how, pairs", [("fit", []), ("fit_reml", []), ("fit_reml", ["age", "region"])]
)
@pytest.mark.parametrize("has, none, past", [(1, 2, 0), (2, 1, 5)])
def test_a_quote_past_the_claims_costs_what_the_last_of_them_does(how, pairs, has, none, past):
    """Values past a separated numeric term's single claim-bearing value must clamp to it across predictions, intervals, saved models, interactions and rating tables."""
    rng, X, link = _book(31)
    gone, y = rng.random(len(X)) < 0.02, _claims(rng, link)
    X["code"], y[gone] = np.where(gone, none, has), 0.0
    terms, pairs = _terms("age", "region", "code"), [(name, "code") for name in pairs]
    model = SuperGLM(family="poisson", features=terms, interactions=pairs)
    said_by(lambda: getattr(model, how)(X, y))
    now, later = (X[~gone].iloc[:3].assign(code=code) for code in (has, past))
    for priced in (model, pickle.loads(pickle.dumps(model))):
        price, said = said_by(lambda: priced.predict(now))
        assert said == []
        quote, said = said_by(lambda: priced.predict(later))
        np.testing.assert_array_equal(quote, price)
        assert [type(message) for message in said] == [SeparationWarning]
        assert f"'code': 3 {'above' if past > has else 'below'} {has}" in str(said[0])
        for ask in (priced.predict_link, priced.mean_interval):
            own, said = said_by(lambda: ask(now))
            assert said == []
            there, said = said_by(lambda: ask(later))
            np.testing.assert_array_equal(there, own)
            assert [
                "past the last with responses off the boundary" in str(message) for message in said
            ] == [True]
    tables = said_by(lambda: model.rating_table_payload(X, y))[0]
    note = {block.name: str(block.note) for block in (*tables.main_effects, *tables.interactions)}
    assert not any("as given" in said for said in note.values())
    assert f"take code as {'at most' if past > has else 'at least'} {has}" in note["code"]
    assert (f"separated value {none} of 'code' is 0" in note["region"]) == bool(pairs)


@pytest.mark.pins_behaviour
def test_a_refit_on_another_book_forgets_where_the_first_had_its_claims():
    """Control: pins that ``refit_unpenalised`` clears a prior fit's numeric separation record so clamping and warnings do not leak onto a healthy book."""
    rng, X, link = _book(31)
    X["code"], y = rng.choice([1, 2], len(X)), _claims(rng, link)
    rows, prices = pd.concat([X, X.assign(code=0)], ignore_index=True), []
    for first in (np.where(X["code"] == 2, 0.0, y), y):
        model, _ = _fit(X, first, _terms("region", "code"))
        again, _ = said_by(lambda: model.refit_unpenalised(X, y))
        price, said = said_by(lambda: again.predict(rows))
        prices.append(price)
        assert said == []
    np.testing.assert_allclose(*prices, rtol=1e-8)


@pytest.mark.parametrize("first", [0, 1])
def test_the_rating_table_names_the_slope_that_moves_a_factor(first):
    """When a non-zero origin couples a region's main factor to its separated per-level slope, the rating table must mark that level as not an estimate."""
    rng, X, link = _book(10, 3000)
    X["year"], y = first + rng.integers(0, 2, 3000), _claims(rng, link)
    y[X["region"].eq("S") & X["year"].gt(first)] = 0.0
    terms, pairs = _terms("region", "year"), [("year", "region")]
    model = SuperGLM(family="poisson", features=terms, interactions=pairs)
    said_by(lambda: model.fit(X, y))
    tables = said_by(lambda: model.rating_table_payload(X, y))[0].main_effects
    (note,) = (str(block.note) for block in tables if block.name == "region")
    assert ("Not estimates: S. " in note) == (first > 0)
    assert ("level S of 'year:region' beyond its non-boundary values is 0" in note) == (first > 0)


_ORDER = ["N", "E", "W", "S"]  # nobody in S, at the end of the order, has a claim
_VALUES = {"N": 1.0, "E": 2.0, "W": 3.0, "S": 4.0}


def _separated_book(kind, n=3000):
    """Return ``(X, y, gone, terms, pairs)`` for a book with separated rows of ``kind``."""
    what, _, others = kind.partition(", ")
    rng, X, link = _book(1, n)
    X["bonus"], pairs = rng.integers(50, 151, n).astype(float), []
    terms = _terms("age", "region", "broker", "bonus")
    if what in ("flag", "without", "year"):
        gone = rng.random(n) < 0.03
        years = np.where(gone, rng.integers(2019, 2024, n), 2024)
        X[what] = {"flag": gone * 1, "without": ~gone * 1, "year": years}[what]
        terms, by = terms | {what: Numeric()}, what
    else:
        gone, by = (X["region"] == "S").to_numpy(), "region"
        if what == "base":
            terms["region"] = Categorical(base="S")
        if what in ("order", "values"):  # a curve through every region, and nothing to hold its end
            across = dict(order=_ORDER) if what == "order" else dict(values=_VALUES)
            terms["region"] = OrderedCategorical(**across, basis=Polynomial(degree=len(_ORDER) - 1))
    if what == "cell":
        X["channel"] = rng.choice(["agent", "phone", "web"], n, p=[0.5, 0.3, 0.2])
        gone, terms["channel"] = (
            gone & (X["channel"] == "web").to_numpy(),
            Categorical(base="agent"),
        )
        pairs.append(("region", "channel"))
    elif what == "slope":  # region S has claims, all of them at one bonus
        gone = gone & (X["bonus"] > 60).to_numpy()
        X.loc[X["region"].eq("S") & ~gone, "bonus"] = 60.0
        pairs.append(("bonus", "region"))
    elif what == "bridge":  # two blocks of regions and channels only these policies join
        X["channel"] = rng.choice([1, 2], n) + 2 * X["region"].isin(["S", "W"]).to_numpy()
        gone = (X["region"] == "E").to_numpy() & (rng.random(n) < 0.1)
        X.loc[gone, "channel"], terms["channel"] = 3, Categorical(base=1)
    elif what == "columns":  # two yes/no columns for a class of three, the third without a claim
        old = rng.random(n) < 0.5
        gone = rng.random(n) < 0.03
        X["old"], X["new"] = old & ~gone, ~old & ~gone
        X[["old", "new"]] = X[["old", "new"]].astype(int)
        terms |= {"old": Numeric(), "new": Numeric()}
    pairs += [(name, by) for name in ("age", "bonus", "region") if name in others]
    if "months" in others:  # the same number twice: the data tell neither from the other
        X["months"], terms["months"] = 12 * X["bonus"], Numeric()
    y = _claims(rng, link)
    y[gone] = 0.0
    return X, y, gone, terms, pairs


def _without_the_value(kind, X, gone, terms, pairs):
    """Return ``(X, terms, pairs)`` dropping terms unique to ``gone`` while preserving spline knots."""
    X, terms = X.copy(), dict(terms)
    what = kind.partition(",")[0]
    if own := {"flag": what, "without": what, "year": what, "columns": "new"}.get(what):
        del terms[own]
        return X, terms, [pair for pair in pairs if own not in pair]
    if what == "slope":  # the slopes of the regions with claims at more than one bonus
        from_average = X["bonus"] - X["bonus"].mean()  # Regions are reported at the average bonus.
        for name in ("bonus:region[E]", "bonus:region[W]"):
            X[name], terms[name] = from_average * X["region"].eq(name[-2]), Numeric()
        return X, terms, []
    X.loc[gone, "region"] = "N"
    if what == "base":
        terms["region"] = Categorical(base="N")
    if what == "bridge":
        X["channel"] = X["channel"].mask(gone, 1).replace(3, 1)
    return X, terms, pairs


@pytest.mark.parametrize("direct_solve", ["gram", "structured"])
@pytest.mark.parametrize(
    "kind, moved",
    [
        ("flag", "flag"),
        ("flag, bonus", "flag bonus:flag"),
        ("flag, age", "flag"),
        ("flag, months", "Intercept flag bonus months"),
        ("without, age", "Intercept without"),
        ("year", "Intercept year"),
        ("level", "region[S]"),
        ("level, bonus", "region[S] bonus:region[S]"),
        ("level, age", "region[S]"),
        ("base", "Intercept region[E] region[N] region[W]"),
        ("cell", "region:channel[S:web]"),
        ("slope", "region[S] bonus:region[S]"),
        ("columns", "Intercept old new"),
        ("bridge", "region[S] region[W] channel[3] channel[4]"),
    ],
)
def test_only_what_moves_with_the_value_has_no_error(kind, moved, direct_solve):
    """Across every separation kind, only coefficients coupled to a held direction may have blank SEs; every other SE and prediction must match the book without those rows."""
    X, y, gone, terms, pairs = _separated_book(kind)
    model, _ = _fit(X, y, terms, interactions=pairs, direct_solve=direct_solve)
    X_rest, terms, pairs = _without_the_value(kind, X, gone, terms, pairs)
    offset = np.where(gone, -40.0, 0.0)
    others, _ = _fit(X_rest, y, terms, interactions=pairs, direct_solve=direct_solve, offset=offset)
    shown, reference = (
        {row.name: row.se for row in m.summary()._coef_rows if row.coef is not None}
        for m in (model, others)
    )
    blank = {name for name, se in shown.items() if se is None or np.isnan(se)}
    assert blank == set(moved.split())
    for name in shown.keys() - blank:
        assert shown[name] == pytest.approx(reference[name], rel=1e-6)
    if "months" not in kind:  # there no data settle a level of the brokers
        assert np.isfinite(model.metrics(X, y).coefficient_se["broker"]).all()
    (quotes, errors), (own, own_errors) = (
        said_by(lambda: m.predict_link(data[~gone], se_fit=True))[0]
        for m, data in ((model, X), (others, X_rest))
    )
    np.testing.assert_allclose(quotes, own, atol=1e-6)
    np.testing.assert_allclose(errors, own_errors, rtol=1e-6)
    (_, unknown), _ = said_by(lambda: model.predict_link(X[gone][:40], se_fit=True))
    assert np.isnan(unknown).all()
    # A spline-by-flag pair centres on the claim-bearing value so the main curve matches the book without it.
    curves = [m.term_inference("age").se_log_relativity for m in (model, others)]
    np.testing.assert_allclose(*curves, rtol=1e-6)


def test_the_others_have_mgcvs_predictions_and_errors():
    """Retained-row link predictions, SEs and EDF must match mgcv 1.9-5 fitted on the retained rows alone (``oracles/claimless_mgcv_reference.R``)."""
    d = pd.read_csv(Path(__file__).parent / "fixtures" / "outside_pins" / "policies.csv")
    d["flag"] = (np.arange(1, len(d) + 1) % 8 == 0).astype(int)
    y = d["claims"].where(d["region"].ne("C") & d["flag"].eq(0), 0)
    age = Spline(kind="cr", knots=[26, 36, 50, 65], boundary=(18.0, 80.0))
    terms = {"age": age, "region": Categorical(base="C"), "flag": Numeric()}
    model, _ = _fit(d, y, terms, offset=np.log(d["months"] / 12))
    quotes = pd.DataFrame({"region": ["A", "B", "A"], "age": [30, 45, 72], "flag": 0})
    predictor, error = model.predict_link(quotes, se_fit=True)
    mgcv = [0.1342465207, 0.6283767652, -0.5385027321], [0.1400112649, 0.1072752303, 0.1674031213]
    np.testing.assert_allclose(predictor, mgcv[0], rtol=1e-6)
    np.testing.assert_allclose(error, mgcv[1], rtol=1e-6)
    assert model.result.effective_df == pytest.approx(3.476130032 + 2, abs=1e-3)


@pytest.mark.parametrize("others", ["", ", bonus", ", age", ", age and bonus"])
@pytest.mark.parametrize("what", ["flag", "level", "base"])
def test_one_notice_at_the_fit_and_one_for_a_quote(what, others):
    """A separated value must emit one fit warning (with a working Python warning filter, never ``separation='ignore'``) and warn on ``predict`` only when reached."""
    kind = what + (", region" if (what, others) == ("flag", ", bonus") else others)
    X, y, gone, terms, pairs = _separated_book(kind, n=500)
    model, said = _fit(X, y, terms, interactions=pairs)
    assert [type(message) for message in said] == [SeparationWarning]
    text = str(said[0])
    (line,) = (line for line in text.splitlines() if line.startswith("  "))
    assert (
        "'flag' value 1: " if what == "flag" else "'region' level 'S': "
    ) + f"{gone.sum()} rows" in line
    assert "separation='ignore'" not in text
    (call,) = re.findall(r"warnings\.filterwarnings\([^)]*\)", text)
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        eval(call, {"warnings": warnings, "superglm": superglm})
        quiet = SuperGLM(family="poisson", features=terms, interactions=pairs)
        quiet.fit_reml(X, y, reml_tol=1e-10, max_reml_iter=60)
    assert heard == []
    np.testing.assert_array_equal(quiet.result.beta, model.result.beta)
    for rows, times in ((~gone, 0), (gone, 1), (np.ones_like(gone), 1)):
        assert len(said_by(lambda: model.predict(X[rows]))[1]) == times


@pytest.mark.parametrize("kind", ["flag", "cell", "curve", "slope"])
def test_a_refusal_names_the_setting_that_fits(kind):
    """Under ``separation='error'``, refusals must suggest ``separation='warn'`` and never mention ``ignore``."""
    X, y, _, terms, pairs = _separated_book("flag" if kind == "curve" else kind)
    if kind == "curve":  # region S has claims up to age 40 only
        X, terms, pairs = X.drop(columns="flag"), _terms("age", "region"), [("age", "region")]
        y = np.where(X["region"].eq("S") & (X["age"] > 40), 0.0, y)
    model = SuperGLM(family="poisson", features=terms, interactions=pairs, separation="error")
    with pytest.raises(SeparationError, match="Pass separation='warn'") as refusal:
        model.fit_reml(X, y)
    assert "ignore" not in str(refusal.value)


@pytest.mark.parametrize("what", ["flag", "year", "level", "flag, in money"])
def test_the_notice_gives_the_claims_the_others_would_have_had(what):
    """The separation warning must report the expected total at the base or claim-bearing value and include the count-total guidance only on known-scale families."""
    what, _, money = what.partition(", ")
    X, y, gone, terms, _ = _separated_book(what)
    exposure = np.random.default_rng(2).uniform(0.2, 1.0, len(y))
    model = SuperGLM(family=tweedie(p=1.5) if money else "poisson", features=terms)
    _, (notice,) = said_by(lambda: model.fit_reml(X, y, offset=np.log(exposure)))
    name, at = {"flag": ("flag", 0), "year": ("year", 2024), "level": ("region", "N")}[what]
    there = model.predict(X[gone].assign(**{name: at}), offset=np.log(exposure[gone])).sum()
    ((expected, said),) = re.findall(
        r"([\d.]+) expected in total at the rate of (.*?),", str(notice)
    )
    assert float(expected) == pytest.approx(there, rel=5e-3)  # Formatted to 3 significant digits.
    assert said == ("base level 'N'" if what == "level" else f"value {at}")
    assert ("leave them out until the data are complete" in str(notice)) != bool(money)


_BOUND = Constraint.fit.cap(0.5, 2.0)
_GROUPING = (
    r"(Ordered)?Categorical\((order=\[...\], |values=\{...\}, )?"
    r"grouping=collapse_levels\(X\[[^\]]*\], groups=\{[^}]*\}\)\)"
)
_FOR_A_LEVEL = [
    ("group it with a similar level (Categorical(", "as printed"),
    ("fit the term as a RandomEffect", {"region": RandomEffect()}),
    (
        "bound it with Constraint.fit.cap(...).with_interactions against a base with responses off the boundary",
        {"region": Categorical(base="N", constraint=_BOUND.with_interactions)},
    ),
]
_FOR_A_VALUE = "enter it as a Categorical with Constraint.fit.cap"
_FOR_A_CELL = "bound one of its two terms with Constraint.fit.cap(...).with_interactions"


_REMEDIES = [
    ("flag", "drop the column", {"flag": None}),
    ("flag", _FOR_A_VALUE, {"flag": Categorical(base=0, constraint=_BOUND)}),
    *(("level", *remedy) for remedy in _FOR_A_LEVEL),
    *(("base", *remedy) for remedy in _FOR_A_LEVEL),
    ("cell", "drop the interaction", {}),
    ("cell", "group one of its levels with a similar one", "E and S"),
    (
        "cell",
        _FOR_A_CELL,
        {"channel": Categorical(base="agent", constraint=_BOUND.with_interactions)},
    ),
    ("order", "group it with a similar level (OrderedCategorical(order=[...], ", "as printed"),
    ("values", "group it with a similar level (OrderedCategorical(values={...}, ", "as printed"),
    ("order", "fit the term as a RandomEffect", {"region": RandomEffect()}),
    ("slope", "drop the interaction", {}),
    ("slope", "group the level with a similar one", "E and S"),
    ("columns", "drop one of the terms that carry it", {"new": None}),
    ("bridge", "drop one of the terms that carry it", {"channel": None}),
]


@cache
def _before_remedy(kind, family):
    X, y, gone, terms, pairs = _separated_book(kind)
    y = np.minimum(y, 1.0) if family == "binomial" else y
    model, (notice,) = _fit(X, y, terms, family=family, interactions=pairs)
    return str(notice), said_by(lambda: model.predict(X[gone]))[0].sum()


@pytest.mark.parametrize(
    "kind, words, instead, family",
    [
        *((*remedy, "poisson") for remedy in _REMEDIES),
        *((*remedy, "binomial") for remedy in (_REMEDIES[0], _REMEDIES[2])),
        *((*remedy, "binomial") for remedy in _REMEDIES if "cap" in remedy[1]),
    ],
)
def test_each_remedy_gives_the_policies_an_estimate(kind, words, instead, family):
    """Every printed separation remedy produces a converged, warning-free fit with finite estimates.

    Pins that caps are suggested on both Poisson and binomial links (excluding ordered levels);
    without this, separation advice either omits valid non-log caps or offers broken remedies.
    """
    X, y, gone, terms, pairs = _separated_book(kind)
    y = np.minimum(y, 1.0) if family == "binomial" else y
    notice, left = _before_remedy(kind, family)
    assert words in notice
    assert kind not in ("order", "values") or "Constraint" not in notice
    if instead == "as printed":
        known = {spec.__name__: spec for spec in (Categorical, OrderedCategorical, collapse_levels)}
        call = re.search(_GROUPING, notice).group(0)
        call = call.replace("[...]", repr(_ORDER)).replace("{...}", repr(_VALUES))
        instead = {"region": eval(call, known | {"X": X})}
    elif instead == "E and S":
        both = collapse_levels(X["region"], groups={"E+S": ["E", "S"]})
        instead = {"region": Categorical(base="N", grouping=both)}
    terms = {name: spec for name, spec in (terms | instead).items() if spec is not None}
    pairs = [] if words == "drop the interaction" else pairs
    model, said = _fit(X, y, terms, family=family, interactions=pairs)
    price, more = said_by(lambda: model.predict(X[gone]))
    assert said == more == [] and model._reml_result.converged
    assert 100 * left < price.sum() < gone.sum()


@pytest.mark.parametrize(
    "kind, marked, words",
    [
        ("level", "region", "group it with a similar level (collapse_levels)"),
        ("cell", "region:channel", "drop the interaction"),
        ("flag", "flag", "drop the column"),
        ("columns", "old new", "drop one of the terms that carry it"),
        ("base, bonus", "", None),
    ],
)
def test_a_rating_table_says_what_gives_its_factors_an_estimate(kind, marked, words):
    """Rating-table notes must flag every separated factor with its matching remedy, while omitting clamp notes on a base-level interaction block."""
    X, y, _, terms, pairs = _separated_book(kind)
    del terms["broker"]
    model, _ = _fit(X, y, terms, interactions=pairs)
    tables = said_by(lambda: model.rating_table_payload(X, y))[0]
    if words is None:
        (block,) = tables.interactions
        assert "limit" not in block.note
        return
    notes = {block.name: str(block.note) for block in (*tables.main_effects, *tables.interactions)}
    assert {name for name in notes if "Not estimates: " in notes[name]} == set(marked.split())
    assert all(words in notes[name] for name in marked.split())


@pytest.mark.parametrize("what", ["flag", "level"])
def test_a_price_set_by_hand_is_the_users(what):
    """Editing a separated flag or level in the editor must clear its warning on both the edited model and final fit while keeping other predictions unchanged."""
    from superglm.editor import EditorSession
    from superglm.editor.cv import capture_final_fit, run_final_fit

    X, y, gone, terms, _ = _separated_book(what)
    model, _ = _fit(X, y, terms)
    session = EditorSession.from_model(model, train_data=(X, y))
    job = SimpleNamespace(check=lambda: None, progress=lambda *_, **__: None)

    def edited():
        return session.to_model(), run_final_fit(capture_final_fit(session), job).model

    session.set_values("bonus", [0], [0.001])
    (_, final), said = said_by(edited)
    assert len(said) == 2 and f"{gone.sum()} rows" in str(said[1])
    assert len(said_by(lambda: final.predict(X[gone]))[1]) == 1
    session.set_values("bonus", [0], session.terms["bonus"].original_log_effect)
    name, at = ("flag", 0) if what == "flag" else ("region", "N")
    index = 0 if what == "flag" else session.terms[name].levels.index("S")
    session.set_values(name, [index], [np.log(0.9)])
    models, said = said_by(edited)
    assert said == []
    (before, rate), _ = said_by(lambda: (model.predict(X), model.predict(X.assign(**{name: at}))))
    for priced in models:
        price, said = said_by(lambda: priced.predict(X))
        assert said == []
        np.testing.assert_allclose(price[gone], 0.9 * rate[gone], rtol=1e-6)
        np.testing.assert_allclose(price[~gone], before[~gone], rtol=1e-6)
    assert len(said_by(lambda: model.predict(X))[1]) == 1


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("kind", ["range", "pieces"])
def test_a_curve_s_end_set_by_hand_is_the_users(kind, method):
    """Hand-editing a claimless curve end must clear its warning and restore finite SEs.

    Editing another point on the same curve must leave the claimless end warned with blank SEs.
    """
    from superglm.editor import EditorSession

    X, y, gone, own, _ = _runs_off(kind)
    name = "age" if kind == "range" else "band"
    X["z"] = np.random.default_rng(1).uniform(size=len(X))
    terms = {name: own, "z": Spline(kind="cr", k=5)}
    model = SuperGLM(family="poisson", features=terms, selection_penalty=0.0)
    said_by(lambda: getattr(model, method)(X, y))
    for index, times in ((0, 1), (4, 0)):
        session = EditorSession.from_model(model, train_data=(X, y))
        session.set_values(name, [index], [np.log(0.9)])
        edited, _ = said_by(session.to_model)
        assert len(said_by(lambda edited=edited: edited.predict(X[gone]))[1]) == times
        (_, error), _ = said_by(lambda edited=edited: edited.predict_link(X[gone], se_fit=True))
        assert np.isnan(error).all() == np.isnan(error).any() == bool(times)


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_level_nobody_has_beside_an_end_without_claims_is_told_too(method):
    """An empty ordered level beside a claimless end must still warn and blank its SE on predict.

    Recording the named claimless neighbour "e" must not silence an unseen level "f" beside it.
    """
    X, y, _, _, _ = _runs_off("pieces")
    X["z"] = np.random.default_rng(1).uniform(size=len(X))
    own = OrderedCategorical(order=list("abcdef"), base="b", basis=Piecewise(list("bcd")))
    terms = {"band": own, "z": Spline(kind="cr", k=5)}
    model = SuperGLM(family="poisson", features=terms, selection_penalty=0.0)
    said_by(lambda: getattr(model, method)(X, y))
    quote = X[:1].assign(band="f")
    assert len(said_by(lambda: model.predict(quote))[1]) == 1
    assert np.isnan(said_by(lambda: model.predict_link(quote, se_fit=True))[0][1]).all()


@pytest.mark.parametrize("then", ["", "undo", "reset", "refit", "carry", "save"])
def test_an_edit_that_the_rules_spread_sets_one_value_by_hand(then):
    """Rule projection moving other curve points must not mark a claimless end as hand-edited.

    The untouched end must keep its warning and blank SE through undo, reset, refit, carry and
    save until edited directly.
    """
    from superglm import SuperLSS
    from superglm.distributional import PoissonLS
    from superglm.editor import EditorSession

    X, y, gone, _, _ = _runs_off("range")
    own = Piecewise(breaks=[30.0, 60.0, 78.0], constraint=Constraint.fit.decreasing)
    X["area"] = np.resize(list("NSE"), len(X))
    model = SuperLSS(PoissonLS(), mean={"age": own, "area": Categorical(base="N")})
    said_by(lambda: model.fit(X, y))
    session, name = EditorSession.from_model(model, train_data=(X, y)), "mean:age"

    def move(end, by):
        curve = session.terms[name].edited_log_effect
        session.set_values(name, [end % len(curve)], [curve[end] + by])

    def told():
        edited, _ = said_by(session.to_model)
        said = said_by(lambda: edited.predict(X[gone]))[1]
        (_, error), _ = said_by(lambda: edited.predict_link(X[gone], se_fit=True))
        assert np.isnan(error["mean"]).all() == bool(said)
        return ["'mean:age' 79 to 89" in str(one) for one in said]

    if then in ("undo", "reset"):
        move(-1, -0.2)
        assert told() == []
        getattr(session, then)(*[name] * (then == "reset"))
    move(0, 0.1)
    if then == "refit":
        said_by(lambda: model.fit(X, y))
    elif then == "carry":
        session.stage_structural("collapse", "mean:area", {"levels": ["E", "S"]})
        said_by(session.refit_pending)
    elif then == "save":
        edited, _ = said_by(session.to_model)
        session = EditorSession.from_model(pickle.loads(pickle.dumps(edited)), train_data=(X, y))
        move(0, 0.1)
    assert told() == [True]
    move(-1, -0.2)
    assert told() == []


def test_a_level_that_a_cap_moves_with_the_base_is_not_set_by_hand():
    """Hand-editing the base must not clear the warning on a claimless level shifted by its cap."""
    from superglm import SuperLSS
    from superglm.distributional import PoissonLS
    from superglm.editor import EditorSession

    X, y, gone, _, _ = _runs_off("pieces")
    model = SuperLSS(
        PoissonLS(), mean={"band": Categorical(base="b", constraint=Constraint.fit.cap(0.05, 5.0))}
    )
    said_by(lambda: model.fit(X, y))
    session = EditorSession.from_model(model, train_data=(X, y))
    term = session.terms["mean:band"]
    base = term.levels.index("b")
    session.set_values("mean:band", [base], [term.original_log_effect[base] + 0.1])
    assert term.edited_log_effect[4] != term.original_log_effect[4]
    edited, _ = said_by(session.to_model)
    assert len(said_by(lambda: edited.predict(X[gone]))[1]) == 1


@pytest.mark.pins_behaviour
def test_a_year_set_by_hand_says_nothing_of_the_regions_slopes():
    """Control: pins that hand-editing a separated numeric year clears its clamping and emits no slope warnings."""
    from superglm.editor import EditorSession

    X, y, gone, terms, pairs = _separated_book("year, region")
    X["year"] -= 2024
    model, _ = _fit(X, y, terms, interactions=pairs)
    session = EditorSession.from_model(model, train_data=(X, y))
    session.set_values("year", [0], [np.log(0.9)])
    edited, said = said_by(session.to_model)
    assert said == []
    quotes = X.iloc[[0, 0, 0]].assign(region="N", year=[-2, 0, 2])
    price, said = said_by(lambda: edited.predict(quotes))
    assert said == [] and price / price[1] == pytest.approx([0.9**-2, 1.0, 0.9**2])
    np.testing.assert_allclose(edited.predict(X[~gone]), model.predict(X[~gone]), rtol=1e-6)


@pytest.mark.parametrize("grouped", [False, True])
def test_a_price_set_by_hand_says_nothing_of_another_region(grouped):
    """Hand-editing one of two separated levels in the editor must clear warnings only for the edited level (or both when grouped together)."""
    from superglm.editor import EditorSession
    from superglm.editor.cv import capture_final_fit, run_final_fit

    (X, y, gone), (later, later_y, _) = ((*_separated_book("level")[:3],) for _ in range(2))
    for data, claims in ((X, y), (later, later_y)):
        claims[data["region"].eq("W")] = 0.0
    both = collapse_levels(X["region"], groups={"S+W": ["S", "W"]}) if grouped else None
    model, _ = _fit(X, y, _terms("age", "broker", region=Categorical(base="N", grouping=both)))
    session = EditorSession.from_model(model, train_data=(X, y), validation_data=(later, later_y))
    priced = [session.terms["region"].levels.index(r) for r in ("SW" if grouped else "S")]
    session.set_values("region", priced, [np.log(0.9)] * len(priced))
    job = SimpleNamespace(check=lambda: None, progress=lambda *_, **__: None)
    models, _ = said_by(
        lambda: (session.to_model(), run_final_fit(capture_final_fit(session), job).model)
    )
    for final in models:
        for region in "SW":
            quotes = X[X["region"].eq(region)]
            named = said_by(lambda: final.predict(quotes))[1]
            assert len(named) == (region == "W" and not grouped)


@pytest.mark.parametrize("rule", [None, "increasing", (None, 2.0)])
def test_policies_without_an_event_go_to_nothing_beside_some_that_all_have_one(rule):
    """Under a log-link binomial, all-0 rows must predict near zero even beside an all-1 end.

    An all-1 end stops the first REML fit at the mean-space wall, so without pushing all-0 rows
    down they would stay well above zero and inflate total predicted events.
    """
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"age": np.tile(np.arange(5.0), 120), "z": rng.uniform(size=600)})
    age = X["age"].to_numpy()
    y = np.where(age == 0, 0.0, np.where(age == 4, 1.0, rng.binomial(1, 0.4 + 0.025 * age)))
    if isinstance(rule, str):
        rule = getattr(Constraint.fit, rule)
    elif rule is not None:
        rule = Constraint.fit.cap(*rule)
    own = Piecewise([1.0, 2.0, 3.0], base=2.0, constraint=rule)
    options = dict(family="binomial", link="log", selection_penalty=0.0)
    terms = {"age": own, "z": Spline(kind="cr", k=5)}
    model, same = (SuperGLM(features=terms, **options) for _ in range(2))
    said_by(lambda: model.fit_reml(X, y))
    same.lambda2 = dict(model._reml_lambdas)
    said_by(lambda: same.fit(X, y))
    chance, _ = said_by(lambda: model.predict(X))
    assert chance[age == 0].max() < 1e-6
    # ``fit`` stops a little short of nothing itself, so it may only be the worse of the two.
    assert model.result.deviance <= same.result.deviance + 1e-3
    np.testing.assert_allclose(chance[age > 0], same.predict(X)[age > 0], atol=2e-3)
