"""Tests for ``SuperLSS`` term contributions, row differences, mean intervals, unseen-level draws, and blanks.

Independent references use ``term_inference``, rating-table payloads, two ``predict_link``
calls, empty declared levels, and dense ``covariance_`` products against unit-coefficient designs.
"""

from __future__ import annotations

import dataclasses
import hashlib
import pickle
import warnings
from functools import cache

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, ndtri

import superglm as sg
from superglm import (
    Categorical,
    FactorSmooth,
    Numeric,
    RandomEffect,
    Spline,
    SuperLSS,
)
from superglm.distributional import Predictor
from superglm.distributional.link_predictors import _NewLevels
from superglm.distributional.posterior import posterior_draws, posterior_parameters
from superglm.distributional.prediction_design import DesignRows
from superglm.distributional.solver import chunks
from superglm.features.interaction import CategoricalInteraction
from superglm.links import PowerLink, SqrtLink
from superglm.solvers._structured.arrow import ArrowInverse, kept

from ._prediction_reference import blocks_of, designs_by_predict, errors_of, said_by
from .bound_predictor_fixtures import model_from_templates

REGIONS, FUELS, BROKERS = list("ABCD"), ["petrol", "diesel"], [f"b{i}" for i in range(12)]
Q95 = 1.959963984540054


def _book(n=3000, seed=31):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "region": rng.choice(REGIONS, n),
            "fuel": rng.choice(FUELS, n),
            "age": rng.uniform(18.0, 75.0, n),
            "broker": rng.choice(BROKERS, n),
            "term": np.log(rng.uniform(0.2, 1.0, n)),
        }
    )
    broker = X.broker.str[1:].astype(int).to_numpy()
    mean = 5.0 + 0.4 * (X.region == "B") + 0.01 * X.age + rng.normal(0.0, 0.3, 12)[broker]
    cv = np.exp(-0.7 + 0.3 * (X.region == "C") + rng.normal(0.0, 0.2, 12)[broker])
    shape = (cv**-2).to_numpy()
    return X, rng.gamma(shape, np.exp(mean + X.term) / shape), rng


@cache
def _amounts(declared=(), curves=False):
    """Fit a Gamma ``SuperLSS`` model with broker random effects (or ``fs`` curves) and a declared offset column."""
    X, y, _ = _book()
    levels = [*BROKERS, *declared] if declared else None
    broker = {} if curves else {"broker": RandomEffect(levels=levels)}
    crossed = {"region:fuel": CategoricalInteraction("region", "fuel")}
    if curves:
        crossed["age:broker"] = FactorSmooth("age", group="broker", basis="fs", k=5, levels=levels)
    region, fuel = Categorical(base="A"), Categorical(base="petrol")
    model = model_from_templates(
        family=sg.GammaLS(),
        predictors=(
            Predictor(
                "mean",
                {"region": region, "fuel": fuel, "age": Spline("cr", k=6), **broker},
                interaction_specs=crossed,
                offset="term",
            ),
            Predictor("scale", {"region": region, "broker": RandomEffect(levels=levels)}),
        ),
    )
    names = ["mean:age#wiggle", "mean:broker#wiggle", "scale:broker#wiggle"]
    if curves:
        names[1:2] = [f"mean:age:broker#{part}" for part in _CURVE_PARTS]
    return model.fit(X, y, lambdas=dict(zip(names, (3.0, 12.0, 25.0, 40.0, 60.0)))), X


_CURVE_PARTS = ("wiggle", "null_0", "null_1")


def _quotes(X, **columns):
    return X.iloc[:40].assign(**columns)


@pytest.mark.parametrize("parameter", ["mean", "scale"])
def test_parts_are_the_tables_factors_and_add_up(parameter):
    model, X = _amounts()
    quotes = _quotes(X)
    parts, errors = model.term_contributions(quotes, reference=None, se_fit=True)
    link = model.predict_link(quotes)[parameter]
    np.testing.assert_allclose(parts[parameter].sum(axis=1), link, rtol=1e-12)
    levels = {"mean": ["region", "fuel", "broker"], "scale": ["region", "broker"]}[parameter]
    for term in levels:
        table = model.term_inference(parameter, term, simultaneous=False)
        at = pd.Index(table.levels).get_indexer(quotes[term])
        np.testing.assert_allclose(parts[parameter, term], table.effect[at], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(errors[parameter, term], table.se[at], rtol=1e-7, atol=1e-12)
    summary = model.summary().set_index(["parameter", "term"])
    intercept = summary.loc[(parameter, "(intercept)")]
    np.testing.assert_allclose(parts[parameter, "Intercept"], intercept["estimate"], rtol=1e-12)
    np.testing.assert_allclose(errors[parameter, "Intercept"], intercept["se"], rtol=1e-7)
    if parameter == "scale":
        return
    np.testing.assert_array_equal(parts["mean", "Offset"], quotes.term)
    assert not errors["mean", "Offset"].any() and ("scale", "Offset") not in parts
    curve = model.term_inference("mean", "age", simultaneous=False)
    along = X.iloc[np.zeros(len(curve.x), dtype=int)].assign(age=curve.x)
    parts, errors = model.term_contributions(along, reference=None, se_fit=True)
    np.testing.assert_allclose(parts["mean", "age"], curve.effect, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(errors["mean", "age"], curve.se, rtol=1e-7, atol=1e-12)


def test_a_pairs_part_is_its_cell_of_the_rating_table():
    model, X = _amounts()
    part = model.term_contributions(X.head(60), reference=None)["mean", "region:fuel"]
    table = model.rating_table_payload(X).blocks()["mean:region:fuel"].table
    table = table.set_index(table.columns[0])
    want = [table.loc[region, fuel] for region, fuel in zip(X.region[:60], X.fuel[:60])]
    np.testing.assert_allclose(np.exp(part), np.array(want, dtype=float), rtol=1e-9)


def test_a_difference_is_one_prediction_less_the_other_with_that_differences_error():
    """Row differences and per-term differences must match ``predict_link(X) - predict_link(ref)`` and dense SEs across offset forms."""
    model, X = _amounts()
    quotes, typical = _quotes(X), X.iloc[77]
    link, its = model.predict_link(quotes), model.predict_link(X.iloc[[77]])
    change, error = model.predict_link(quotes, reference=typical, se_fit=True)
    np.testing.assert_allclose(change, link - its.iloc[0], atol=1e-12)
    designs, blocks = designs_by_predict(model, X.iloc[:78]), blocks_of(model)
    for name, rows in designs.items():
        want = errors_of(rows[:40] - rows[77], blocks[name])
        np.testing.assert_allclose(error[name], want, rtol=1e-9)
    parts, errors = model.term_contributions(quotes, reference=typical, se_fit=True)
    assert ("mean", "Intercept") not in parts
    np.testing.assert_allclose(parts["mean", "Offset"], quotes.term - typical.term, atol=1e-15)
    for name in ("mean", "scale"):
        np.testing.assert_allclose(parts[name].sum(axis=1), change[name], atol=1e-12)
        same = (quotes.region == typical.region).to_numpy()
        assert same.any() and not parts[name, "region"][same].any()
        assert not errors[name, "region"][same].any() and errors[name, "region"][~same].all()
    without = typical.drop("term").to_dict()
    at_theirs = quotes.assign(**without)
    change = model.predict_link(quotes, reference=without)
    np.testing.assert_allclose(change, link - model.predict_link(at_theirs), atol=1e-12)
    assert ("mean", "Offset") not in model.term_contributions(quotes, reference=without)
    last_year = quotes.assign(age=quotes.age - 1.0, broker="b3")
    change = model.predict_link(quotes, reference=last_year)
    np.testing.assert_allclose(change, link - model.predict_link(last_year), atol=1e-12)


def test_a_row_compared_with_itself_has_no_difference_and_no_error(monkeypatch):
    """A row equal to its reference would show a non-zero difference or standard error.

    Even when the reference's design columns round by one step, the matching row gives 0
    with standard error 0 in every term, while rows with different inputs stay unchanged.
    """
    model, X = _amounts()
    quotes = _quotes(X)
    want, its_errors = model.term_contributions(quotes, reference=quotes.iloc[0], se_fit=True)
    subtract = DesignRows.minus

    def one_step_off(self, other):
        return subtract(self, dataclasses.replace(other, dense=np.nextafter(other.dense, np.inf)))

    monkeypatch.setattr(DesignRows, "minus", one_step_off)
    parts, errors = model.term_contributions(quotes, reference=quotes.iloc[0], se_fit=True)
    assert not parts.iloc[0].any() and (errors.iloc[0] == 0.0).all()
    np.testing.assert_allclose(parts, want, atol=1e-12)
    np.testing.assert_allclose(errors, its_errors, atol=1e-12)


def test_a_reference_takes_its_own_offsets_a_parameter():
    X, y, _ = _book(600)
    family = sg.GammaLS()
    exposure = X.term.to_numpy()
    model = SuperLSS(
        family, family.mean("age", offset=exposure), family.scale("age", offset=0.1 * exposure)
    ).fit(X, y)
    quotes, other = X.iloc[:5], X.iloc[5:10].reset_index(drop=True)
    own = {"mean": exposure[:5], "scale": np.linspace(0.0, 1.0, 5)}
    link = model.predict_link(quotes, offsets=own)
    same = model.predict_link(quotes, offsets=own, reference=other.iloc[0])
    at_x = other.iloc[[0] * 5].set_axis(quotes.index)
    np.testing.assert_allclose(same, link - model.predict_link(at_x, offsets=own), atol=1e-12)
    its = {"mean": np.full(5, 0.25), "scale": own["scale"]}
    change = model.predict_link(
        quotes, offsets=own, reference=other.iloc[0], reference_offsets={"mean": 0.25}
    )
    np.testing.assert_allclose(change, link - model.predict_link(at_x, offsets=its), atol=1e-12)
    parts = model.term_contributions(
        quotes, offsets=own, reference=other.iloc[0], reference_offsets={"mean": 0.25}
    )
    np.testing.assert_allclose(parts["mean", "Offset"], own["mean"] - 0.25, atol=1e-15)
    assert ("scale", "Offset") not in parts
    with pytest.raises(ValueError, match="reference"):
        model.predict_link(quotes, offsets=own, reference_offsets={"mean": 0.25})
    with pytest.raises(ValueError, match="unknown offset predictor name: cv"):
        model.predict_link(
            quotes, offsets=own, reference=other.iloc[0], reference_offsets={"cv": 1}
        )


def test_a_references_own_offset_stands_in_the_place_of_its_declared_column():
    """Explicit ``reference_offsets`` must override a declared offset column whether or not ``reference`` carries it, and reject non-mappings."""
    model, X = _amounts()
    quotes, typical = _quotes(X), X.iloc[[77]]
    want = model.predict_link(quotes, reference=typical.assign(term=0.25))
    for reference in (typical, typical.drop(columns="term")):
        asked = {"reference": reference, "reference_offsets": {"mean": 0.25}}
        np.testing.assert_allclose(model.predict_link(quotes, **asked), want, atol=1e-12)
        parts = model.term_contributions(quotes, **asked)
        np.testing.assert_allclose(parts["mean", "Offset"], quotes.term - 0.25, atol=1e-15)
    with pytest.raises(TypeError, match="reference_offsets"):
        model.predict_link(quotes, reference=typical, reference_offsets=0.0)


@pytest.mark.parametrize("curves", [False, True], ids=["random effect", "curve by group"])
def test_a_level_never_seen_has_the_error_of_that_level_declared_without_rows(curves):
    model, X = _amounts(curves=curves)
    declared, _ = _amounts(("new", "newer"), curves=curves)
    new, newer = _quotes(X, broker="new"), _quotes(X, broker="newer", age=30.0)
    calls = {
        "row": lambda m: m.predict_link(new, se_fit=True),
        "two new": lambda m: m.predict_link(new, reference=newer.iloc[0], se_fit=True),
        "same new": lambda m: m.predict_link(new, reference=new.iloc[3], se_fit=True),
        "new against known": lambda m: m.predict_link(new, reference=X.iloc[7], se_fit=True),
        "parts": lambda m: m.term_contributions(new, reference=None, se_fit=True),
    }
    for name, call in calls.items():
        (own, error), said = said_by(lambda: call(model))
        (its, want), silent = said_by(lambda: call(declared))
        np.testing.assert_allclose(own, its, atol=1e-7, err_msg=name)
        np.testing.assert_allclose(error, want, rtol=1e-6, atol=1e-9, err_msg=name)
        assert not silent and len(said) == (0 if name == "same new" and not curves else 1), name
        assert all("'new'" in str(notice) for notice in said), name


def test_a_new_level_where_the_fit_found_no_spread_is_said_to_have_too_small_an_error():
    X, y, _ = _book(300)
    X, y = (
        pd.concat([X] * 5, ignore_index=True),
        np.tile(y, 5),
    )  # Five identical agents so spread collapses.
    X["agent"] = np.repeat(np.arange(5), 300)
    family = sg.GammaLS()
    model = SuperLSS(family, family.mean("age", sg.re("agent")), family.scale()).fit_reml(X, y)
    rows = X.head(3).assign(agent=9)
    _, said = said_by(lambda: model.predict_link(rows, se_fit=True))
    assert len(said) == 1 and "found no spread between levels" in str(said[0])
    for draw in (model.posterior_predictive, model.portfolio):
        _, said = said_by(lambda: draw(rows, n_draws=5))
        assert len(said) == 1 and "mean: 'agent' 9 (3 rows)" in str(said[0])
        assert "found no spread between levels" in str(said[0]) and "NaN" not in str(said[0])
    _, said = said_by(lambda: model.predict_link(rows, reference=X.iloc[0]))  # No SEs requested.
    assert len(said) == 1 and "'agent' 9 (3 rows)" in str(said[0]) and "error" not in str(said[0])
    given = pickle.loads(pickle.dumps(model)).fit(X, y, lambdas=_lambdas(model))
    _, said = said_by(lambda: given.predict_link(rows, se_fit=True))  # Fixed lambda, not estimated.
    assert len(said) == 1 and "found no spread" not in str(said[0])


def test_draws_at_a_level_never_seen_are_one_effect_a_level_from_the_spread_between_levels():
    """Posterior draws for an unseen level must sample one shared between-level effect independent of frame order, chunking, and refits."""
    model, X = _amounts()
    rows = pd.concat([_quotes(X), _quotes(X, broker="new"), _quotes(X, broker="other")])
    n = 4000

    def drawn(quotes, fitted=model, seed=5, **blocks):
        core = fitted._require_fitted()
        draws = fitted.posterior_draws(n, seed=seed)
        pieces = posterior_parameters(core, quotes, draws, **blocks)
        theta = np.log(np.concatenate([block for _, block in pieces], axis=1))
        designs = designs_by_predict(fitted, quotes)
        for index, state in enumerate(core.layout.predictors):
            theta[:, :, index] -= (
                draws.coefficients[:, state.coefficient_slice] @ designs[state.name].T
            )
        theta[:, :, 0] -= quotes.term.to_numpy()
        return theta

    effect = drawn(rows)
    assert np.abs(effect[:, :40]).max() < 1e-12  # Known levels receive only coefficient draws.
    effects = {}
    for index, name in enumerate(model.parameter_names_):
        spread = model.smoothing_parameters_[f"{name}:broker#wiggle"] ** -0.5
        for first, level in ((40, "new"), (80, "other")):
            own = effect[:, first : first + 40, index]
            np.testing.assert_allclose(own, np.repeat(own[:, :1], 40, axis=1), atol=1e-12)
            effects[name, level] = own[:, 0]
            assert abs(own[:, 0].std() / spread - 1.0) < 4.5 / np.sqrt(2 * n)
    apart = np.corrcoef(np.array(list(effects.values()))) - np.eye(4)
    assert np.abs(apart).max() < 4.5 / np.sqrt(n)
    alone, other_seed = (drawn(rows.iloc[[45]], seed=seed)[:, 0] for seed in (5, 6))
    np.testing.assert_allclose(alone, effect[:, 45], atol=1e-12)
    assert abs(np.corrcoef(alone[:, 0], other_seed[:, 0])[0, 1]) < 4.5 / np.sqrt(n)
    backwards = drawn(rows.iloc[::-1], chunk_rows=7)[:, ::-1]
    np.testing.assert_allclose(backwards, effect, atol=1e-12)
    again = pickle.loads(pickle.dumps(model)).fit(X, _book()[1], lambdas=_lambdas(model))
    np.testing.assert_allclose(drawn(rows.iloc[[45]], again)[:, 0], alone, atol=1e-12)


def _lambdas(model):
    return dict(model.smoothing_parameters_)


def test_a_new_levels_draw_is_the_same_in_every_process():
    """Unseen-level RNG seeding must be portable across processes, row positions, and equivalent numeric label types."""

    def drawn(label, at=0):
        labels = np.array(["other"] * at + [label], dtype=object)
        new = _NewLevels(
            ("mean", "broker"), np.eye(1), np.arange(at + 1), labels, np.ones((at + 1, 1))
        )
        eta = np.zeros((at + 1, 3))
        new.add(eta, slice(0, at + 1), 17)
        return eta[at].tolist()

    assert drawn(5) == drawn(5.0) == drawn(np.int64(5)) and drawn("new", at=3) == drawn("new")
    digest = hashlib.blake2b(b"(17, 'mean', 'broker', 'new')").digest()
    rng = np.random.default_rng(int.from_bytes(digest, "little"))
    assert drawn("new") == rng.standard_normal(3).tolist()


@pytest.mark.parametrize("curves", [False, True], ids=["random effect", "curve by group"])
def test_bounds_and_the_books_total_hold_the_spread_of_a_new_level(curves):
    model, X = _amounts(curves=curves)
    quotes = _quotes(X, broker="new")
    exact, said = said_by(lambda: model.mean_interval(quotes))
    assert len(said) == 1 and "scale" not in str(
        said[0]
    )  # Mean depends on the mean parameter alone.
    link = said_by(lambda: model.predict_link(quotes, se_fit=True))[0][1]["mean"]
    np.testing.assert_array_equal(exact["mean"], model.predict(quotes))
    width = np.log(exact.mean_upper / exact.mean_lower) / (2.0 * Q95)
    np.testing.assert_allclose(width, link, rtol=1e-12)
    drawn, its = said_by(lambda: model.posterior_bounds(quotes, "mean", n_draws=20_000, level=0.95))
    assert [str(notice) for notice in its] == [str(notice) for notice in said]
    for end in ("lower", "upper"):
        off = np.log(drawn[end] / exact[f"mean_{end}"]) / (Q95 * link)
        assert np.abs(off).max() < 0.05
    if curves:
        return
    many = X.iloc[np.arange(1500) % len(X)].assign(broker=[f"new{i % 300}" for i in range(1500)])
    total = model.portfolio(many, n_draws=300, seed=1)
    between = 1.0 / model.smoothing_parameters_["mean:broker#wiggle"]
    assert total.total_mean / model.predict(many).sum() == pytest.approx(
        np.exp(between / 2), rel=0.03
    )


#: Data-gap cases: ``(zero_response_expr, terms, blank_rows_expr, expected_notice_label)``.
_HOLES = {
    "region": ("region == 'D'", ("region", "fuel"), "region == 'D'", "'region' 'D'"),
    "region of theta too": ("region == 'D'", ("region", "fuel"), "region == 'D'", "'region' 'D'"),
    "cell": (
        "region == 'C' and fuel == 'petrol'",
        ("region", "fuel", "region:fuel"),
        "region == 'C' and fuel == 'petrol'",
        "'region:fuel' ('C', 'petrol')",
    ),
    "base cell": (
        "region == 'A' and fuel == 'diesel'",
        ("region", "fuel", "region:fuel"),
        "region == 'A' and fuel == 'diesel'",
        "'region:fuel' ('A', 'diesel')",
    ),
    "number": ("petrol == 1", ("region", "petrol"), "petrol == 1", "'petrol'"),
    "town": (None, ("town", "county"), "(town < 'w') != (county == 'N')", "'town', 'county'"),
    "level read as the base": (None, ("region", "fuel"), "region == 'Z'", "'region' 'Z'"),
    "level read as a base without a claim": (
        "region == 'A'",
        ("region", "fuel"),
        "region in ('A', 'Z')",
        "'region' 'Z'",
    ),
}


@pytest.mark.parametrize("hole", list(_HOLES))
def test_the_rows_the_training_rows_leave_open_are_blank_for_every_reader(hole):
    """Undetermined rows must be blanked consistently across link SEs, mean intervals, and posterior bounds without corrupting determined rows.

    The ``1e-8`` tolerance reflects covariance-rounding amplification on near-singular
    separated fits.
    """
    claimless, terms, opened, named = _HOLES[hole]
    rng = np.random.default_rng(8)
    n = 4000
    X = pd.DataFrame({"region": rng.choice(REGIONS, n), "fuel": rng.choice(FUELS, n)})
    X["age"], X["town"] = rng.uniform(18.0, 75.0, n), rng.choice(list("tuvwxy"), n)
    X["county"], X["petrol"] = np.where(X.town < "w", "N", "S"), X.fuel.eq("petrol") * 1.0
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + np.exp(-0.5 + 0.01 * X.age))).astype(float)
    if claimless is not None:
        y[X.eval(claimless).to_numpy()] = 0.0
    specs = {name: Categorical(base="first") for name in terms if ":" not in name}
    specs = {**specs, "age": Numeric()} | ({"petrol": Numeric()} if hole == "number" else {})
    if "read as" in hole:
        specs["region"] = Categorical(base="first", unseen="base")
    crossed = {"region:fuel": CategoricalInteraction("region", "fuel")}
    model = model_from_templates(
        family=sg.NegativeBinomialLS(),
        predictors=(
            Predictor("mean", specs, interaction_specs=crossed if "region:fuel" in terms else {}),
            Predictor("theta", {"region": specs["region"]} if "theta" in hole else {}),
        ),
    )
    model = said_by(lambda: model.fit(X, y))[0]
    quotes = X.head(300).assign(county=rng.choice(["N", "S"], 300))
    if "read as" in hole:
        quotes.loc[quotes.index[:20], "region"] = "Z"
    blank = quotes.eval(opened).to_numpy()
    assert 0 < blank.sum() < 300
    readers = {
        "errors": lambda q: model.predict_link(q, se_fit=True)[1]["mean"].to_numpy(),
        "interval": lambda q: model.mean_interval(q)["mean_upper"].to_numpy(),
        "bounds": lambda q: model.posterior_bounds(q, "mean", n_draws=200)["upper"].to_numpy(),
        "draws": lambda q: drawn(q, "mean"),
        "a function's draws": lambda q: drawn(q, lambda theta: theta[..., 0]),
    }

    def drawn(q, quantity):
        return model.posterior_bounds(q, quantity, n_draws=200, return_draws=True)[1].max(axis=0)

    for name, read in readers.items():
        found, said = said_by(lambda: read(quotes))
        np.testing.assert_array_equal(np.isnan(found), blank, err_msg=name)
        assert len(said) == 1 and named in str(said[0]) and f"{blank.sum()} rows" in str(said[0])
        its, silent = said_by(lambda: read(quotes[~blank]))
        np.testing.assert_allclose(found[~blank], its, rtol=1e-8, err_msg=name)
        assert not silent, name
    rows, V = designs_by_predict(model, quotes)["mean"], blocks_of(model)["mean"]
    np.testing.assert_allclose(
        readers["errors"](quotes[~blank]), errors_of(rows[~blank], V), rtol=1e-8
    )
    older = quotes.assign(age=quotes.age + 1.0)
    (_, change), said = said_by(lambda: model.predict_link(older, reference=quotes, se_fit=True))
    assert np.isfinite(change).all(axis=None) and not said
    if hole == "base cell":
        summary = model.summary().set_index(["parameter", "term"])
        assert named in summary.loc[("mean", "(intercept)"), "note"]

    # Whole-frame posterior draws hold all-zero levels in ``mean`` and ``theta`` at their fitted
    # values while drawing other undetermined rows, so ``portfolio()`` answers the book.
    fitted, held = model._require_fitted(), blank & (claimless is not None)
    draws = posterior_draws(fitted, 200, seed=3)

    def pushed(q):
        return np.concatenate([b for _, b in posterior_parameters(fitted, q, draws)], axis=1)

    whole, said = said_by(lambda: pushed(quotes))
    assert len(said) == 1 and named in str(said[0])
    fit = np.broadcast_to(model.predict(quotes)[held], (200, held.sum()))
    np.testing.assert_allclose(whole[:, held, 0], fit, rtol=1e-10)
    np.testing.assert_allclose(whole[:, ~blank], pushed(quotes[~blank]), rtol=1e-8)
    spread = whole.std(axis=0)
    size_held = held & ("theta" in hole)
    assert spread[~held, 0].min() > 0.01 and spread[~size_held, 1].min() > 0.01
    book, said = said_by(lambda: model.portfolio(quotes, n_draws=200))
    assert len(said) == 1 and abs(book.total_mean - model.predict(quotes).sum()) < book.total_sd
    counts = {"mean": held.sum(), "theta": size_held.sum()}
    assert book.held_rows == {name: n for name, n in counts.items() if n}


def _brokers_80():
    rng = np.random.default_rng(12)
    n = 3000
    X = pd.DataFrame({"town": rng.choice(list("tuvwxy"), n), "age": rng.uniform(18.0, 75.0, n)})
    X["county"] = np.where(X.town < "w", "N", "S")
    X["broker"] = rng.integers(0, 80, n)
    return X, 0.02 * X.age + rng.normal(0.0, 0.3, 80)[X.broker] + rng.normal(size=n)


def _located(X, y, *terms):
    family, age = sg.GaussianLS(), sg.s("age", k=6)
    location = family.location(*map(sg.cat, terms), age, sg.re("broker"))
    return SuperLSS(family, location, family.scale(), discrete=True).fit_reml(X, y.to_numpy())


@pytest.mark.pins_behaviour
def test_rows_that_contradict_the_book_are_blank_and_the_others_are_the_fit_without_the_alias():
    """Contradictory aliased rows must have blank SEs while consistent rows match the non-aliased fit, and predictive draws warn without blanking.

    Pins the blanked standard errors on contradictory rows; consistent rows agree to within the
    smoothing search's tolerance rather than rounding.
    """
    X, y = _brokers_80()
    model, plain = _located(X, y, "town", "county"), _located(X, y, "town")
    quotes = X.head(200).assign(county=np.random.default_rng(5).choice(["N", "S"], 200))
    quotes.loc[:9, "broker"] = 900
    blank = ((quotes.town < "w") != (quotes.county == "N")).to_numpy()
    (link, error), said = said_by(lambda: model.predict_link(quotes, se_fit=True))
    np.testing.assert_array_equal(error["location"].isna(), blank)
    assert len(said) == 1 and "'town', 'county'" in str(said[0]) and "900 (10 rows)" in str(said[0])
    want, its = said_by(lambda: plain.predict_link(quotes, se_fit=True))[0]
    # Two smoothing searches agree to within 1e-3 of a standard error.
    assert ((link - want).abs() < 1e-3 * its)[~blank].all(axis=None)
    np.testing.assert_allclose(error[~blank], its[~blank], rtol=1e-4)
    claims, said = said_by(lambda: model.posterior_predictive(quotes, 2))
    assert np.isfinite(claims).all() and len(said) == 1
    assert "'town', 'county'" in str(said[0]) and "NaN" not in str(said[0])


def test_a_shape_rule_that_binds_hides_no_open_row():
    """A binding fit-time monotonicity rule must still blank rows contradicting aliased categoricals."""
    X = _brokers_80()[0].head(1200)
    y = np.random.default_rng(5).normal(size=1200) - 0.05 * X.age.to_numpy()
    family = sg.GaussianLS()
    rising = sg.s("age", kind="ps", k=6, constraint=sg.Constraint.fit.increasing)
    location = family.location(sg.cat("town"), sg.cat("county"), rising)
    model = SuperLSS(family, location, family.scale()).fit_reml(X, y)
    along = X.iloc[np.zeros(20, dtype=int)].assign(age=np.linspace(20.0, 74.0, 20))
    assert np.ptp(model.predict_link(along)["location"]) < 1e-6
    quotes = X.head(100).assign(county=np.random.default_rng(6).choice(["N", "S"], 100))
    (_, error), said = said_by(lambda: model.predict_link(quotes, se_fit=True))
    blank = (quotes.town < "w") != (quotes.county == "N")
    np.testing.assert_array_equal(error["location"].isna(), blank)
    assert len(said) == 1 and "'town', 'county'" in str(said[0])


def test_errors_of_a_fit_that_keeps_many_levels_apart_are_the_dense_products(monkeypatch):
    """Under ``ArrowInverse``, whole-row, difference, and per-term SEs (including unseen levels) must match dense covariance products."""
    monkeypatch.setattr(chunks, "LARGE_EFFECT_LEVELS", 80)
    model = _located(*_brokers_80())
    fitted = model._require_fitted()
    assert isinstance(kept(fitted.inference, "covariance"), ArrowInverse)
    quotes = _brokers_80()[0].head(90)
    last = quotes.assign(age=quotes.age - np.arange(90) % 2)
    last.loc[30:59, "broker"] = (last.broker + 1) % 80
    last.loc[60:, "broker"] = 900
    rows, its = (designs_by_predict(model, side)["location"] for side in (quotes, last))
    V, spread = blocks_of(model)["location"], 1.0 / fitted.lambdas["location:broker#wiggle"]
    new = np.arange(90) >= 60
    want = np.hypot(errors_of(rows - its, V), np.sqrt(spread * new))
    (_, error), said = said_by(lambda: model.predict_link(quotes, reference=last, se_fit=True))
    np.testing.assert_allclose(error["location"], want, rtol=1e-9)
    assert not error["location"][:30:2].any() and len(said) == 1 and "900" in str(said[0])
    np.testing.assert_allclose(
        model.predict_link(quotes, se_fit=True)[1]["location"], errors_of(rows, V), rtol=1e-9
    )
    parts = said_by(lambda: model.term_contributions(quotes, reference=last, se_fit=True))[0][1]
    own = np.zeros(rows.shape[1], dtype=bool)
    own[fitted.layout.term_slices["location:broker"]] = True
    want = np.hypot(errors_of((rows - its) * own, V), np.sqrt(spread * new))
    np.testing.assert_allclose(parts["location", "broker"], want, rtol=1e-9)
    np.testing.assert_allclose(parts["location", "age"], errors_of((rows - its) * ~own, V))


def test_a_mean_of_two_parameters_has_the_interval_of_its_one_parameter_form():
    rng = np.random.default_rng(3)
    n = 4000
    X = pd.DataFrame({"region": rng.choice(REGIONS, n, p=[0.5, 0.3, 0.18, 0.02])})
    sd = X.region.map({"A": 0.8, "B": 1.0, "C": 1.2, "D": 1.4}).to_numpy()
    y = np.exp(7.0 + 0.3 * (X.region == "B") + rng.normal(size=n) * sd)
    own, location = sg.LogNormalLS(), sg.LogNormalLS(parametrisation="location")
    region = sg.cat("region", unseen="base")
    exact = SuperLSS(own, own.mean(region), own.scale(region)).fit(X, y)
    drawn = SuperLSS(location, location.location(region), location.scale(region)).fit(X, y)
    quotes = pd.DataFrame({"region": [*REGIONS, "Z"]})
    want, found = (said_by(lambda: m.mean_interval(quotes))[0] for m in (exact, drawn))
    np.testing.assert_allclose(found["mean"], want["mean"], rtol=1e-4)
    np.testing.assert_array_equal(found.isna(), want.isna())
    assert want.mean_lower.isna().tolist() == [False] * 4 + [True]
    half = np.log(want.mean_upper / want.mean_lower)[:3] / 2.0
    for end in ("mean_lower", "mean_upper"):
        assert (np.abs(np.log(found[end] / want[end]))[:3] < 0.15 * half).all()


def test_a_drawn_interval_is_drawn_at_the_level_offsets_and_covariance_asked_for():
    """Multi-parameter ``mean_interval`` must match 4,000-draw ``posterior_bounds(X, "mean")`` across levels, offsets, and ``covariance="corrected"``."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x": rng.uniform(size=1000)})
    y = np.exp(7.0 + 0.4 * np.sin(6.0 * X.x) + rng.normal(size=1000) * 0.9)
    family = sg.LogNormalLS(parametrisation="location")
    model = SuperLSS(family, family.location(sg.s("x", k=8)), family.scale()).fit_reml(X, y)
    quotes, own = X.head(4), {"location": np.linspace(-1.0, 1.0, 4)}
    widths = []
    for asked in ({}, {"level": 0.5}, {"covariance": "corrected"}):
        band = said_by(lambda: model.mean_interval(quotes, offsets=own, **asked))[0]
        bounds = {"n_draws": 4000, "offsets": own, "level": 0.95, **asked}
        want = said_by(lambda: model.posterior_bounds(quotes, "mean", **bounds))[0]
        np.testing.assert_allclose(band["mean"], model.predict(quotes, offsets=own), rtol=1e-12)
        np.testing.assert_allclose(band.mean_lower, want.lower, rtol=1e-12)
        np.testing.assert_allclose(band.mean_upper, want.upper, rtol=1e-12)
        widths.append(np.log(band.mean_upper / band.mean_lower))
    assert (widths[1] < 0.5 * widths[0]).all() and not np.allclose(widths[2], widths[0], rtol=1e-6)


@pytest.mark.parametrize("link", [SqrtLink(), PowerLink(-1.0)], ids=["square root", "inverse"])
def test_ends_under_a_link_that_is_not_the_log(link):
    """``mean_interval`` must reverse endpoints on decreasing links, clamp square-root intervals crossing zero to 0, and return ``NaN`` past the domain edge."""
    rng, root = np.random.default_rng(9), isinstance(link, SqrtLink)
    X = pd.DataFrame({"x": rng.uniform(0.2, 1.0, 60)})
    mean = link.inverse(1.5 * X.x.to_numpy())
    y = rng.normal(mean, 0.5) if root else rng.gamma(2.0, mean / 2.0)
    family, name = (sg.GaussianLS(), "location") if root else (sg.GammaLS(), "mean")
    model = model_from_templates(
        family=family,
        predictors=(Predictor(name, {"x": Numeric()}, link=link), Predictor("scale", {})),
    ).fit(X, y)
    quotes = pd.DataFrame({"x": np.linspace(0.08, 1.0, 50)})
    (eta, se), found = model.predict_link(quotes, se_fit=True), model.mean_interval(quotes)
    low, high = eta[name] - Q95 * se[name], eta[name] + Q95 * se[name]
    np.testing.assert_array_equal(found["mean"], model.predict(quotes))
    if root:
        want = np.where(low <= 0.0, 0.0, low**2), np.maximum(low**2, high**2)
    else:
        want = 1.0 / high, np.where(low > 0.0, 1.0 / low, np.nan)
    assert (low <= 0.0).any() and (low > 0.0).any() and (eta[name] > 0.0).all()
    np.testing.assert_allclose(found.mean_lower, want[0], rtol=1e-12)
    np.testing.assert_allclose(found.mean_upper, want[1], rtol=1e-12)


def test_a_new_levels_draw_of_a_parameter_between_two_walls_is_the_models_own():
    """On a bounded-link parameter, an unseen level's prior draw must transform through the link itself rather than a tangent around the middle level."""
    rng, n, tau = np.random.default_rng(433), 16_000, 1.0
    X, family = pd.DataFrame({"broker": np.repeat(np.arange(16), 150)}), sg.GeneralizedParetoLSS()
    tail = expit(-0.25 + rng.normal(0.0, tau, 16)[X.broker])
    model = SuperLSS(family, family.scale(), family.shape(sg.re("broker"))).fit(
        X, 500 * rng.pareto(1 / tail) / tail, lambdas={"shape:broker#wiggle": tau**-2}
    )
    fitted = model._require_fitted()
    draws, rows = model.posterior_draws(n, seed=3), pd.DataFrame({"broker": [100, 3]})
    frozen = dataclasses.replace(
        draws, coefficients=np.tile(fitted.prediction_coefficients, (n, 1))
    )
    link = fitted.layout.predictors[1].link
    for shape in (("parameter", "shape"), lambda theta: theta[:, 1]):

        def drawn(quotes, its_draws):
            return said_by(
                lambda: model.posterior_bounds(quotes, shape, draws=its_draws, return_draws=True)
            )[0][1]

        moved = link.link(drawn(rows, frozen)[:, 0]) - model.predict_link(rows)["shape"][0]
        at = np.array([0.025, 0.5, 0.975])
        np.testing.assert_allclose(np.quantile(moved, at), tau * ndtri(at), atol=0.09)
        np.testing.assert_array_equal(drawn(rows, draws)[:, 1], drawn(rows.tail(1), draws)[:, 0])


def test_a_tail_without_a_mean_at_some_draws_has_a_lower_end_and_an_endless_upper_one():
    """When enough draws have no finite mean, ``mean_interval`` and ``posterior_bounds`` must keep a finite lower end and report ``+inf`` above (fewer infinite draws keep a finite upper end)."""
    rng = np.random.default_rng(5)
    sizes = {"R1": 700, "R2": 300, "R3": 60, "R4": 25}
    X = pd.DataFrame({"region": np.repeat(list(sizes), list(sizes.values()))})
    family, region = sg.LomaxLSS(), sg.cat("region")
    model = SuperLSS(family, family.scale(region), family.shape(region)).fit(
        X, 10_000.0 * rng.pareto(1.8, len(X))
    )
    quotes = pd.DataFrame({"region": list(sizes)})
    found = model.mean_interval(quotes)
    np.testing.assert_array_equal(found["mean"], model.predict(quotes))
    assert np.isfinite(found.mean_lower).all() and (found.mean_lower <= found["mean"]).all()
    assert np.isposinf(found.mean_upper).tolist() == [False, False, True, True]
    bounds, draws = model.posterior_bounds(quotes, "mean", return_draws=True)
    endless = np.isposinf(draws).any(axis=0)
    assert endless.tolist() == np.isposinf(bounds["mean"]).tolist() and endless[2:].all()
    np.testing.assert_array_equal(np.isposinf(bounds["sd"]), endless)
    ordered = np.sort(
        draws, axis=0
    )  # For 1,000 draws, the 5% quantile lies between ranks 50 and 51.
    assert (ordered[49] <= bounds["lower"]).all() and (bounds["lower"] <= ordered[50]).all()
    core = model._require_fitted()
    coefficients = np.tile(core.prediction_coefficients, (21, 1))
    coefficients[
        0, core.layout.predictors[1].intercept_index
    ] = -5.0  # One infinite draw out of 21.
    one = dataclasses.replace(model.posterior_draws(21), coefficients=coefficients)
    beside = model.posterior_bounds(quotes, "mean", level=0.95, draws=one)
    np.testing.assert_allclose(beside["lower"], beside["estimate"], rtol=1e-12)
    assert np.isposinf(beside["upper"]).all()  # Interpolation adjacent to +inf limits to +inf.


def _edited(model):
    """Return a copy of ``model`` with the ``mean:age`` curve edited by hand."""
    coefficients = np.fromiter(model.coef_.values(), dtype=np.float64)
    coefficients[model._require_fitted().layout.term_slices["mean:age"]] *= 1.5
    return model._with_revised_coefficients(coefficients, edited_terms=["mean:age"])


def _repaired(model):
    """Return a copy of ``model`` with post-fit monotonicity repair applied to ``mean:age``."""
    return pickle.loads(pickle.dumps(model)).apply_shape_postfit(_book()[0])


@pytest.mark.parametrize("change", [_edited, _repaired])
def test_a_changed_curve_keeps_the_fits_errors_and_alone_has_none(change):
    X, y, _ = _book()
    y = y * np.exp(0.5 * np.sin(X.age.to_numpy() / 6.0))
    rule = sg.Constraint.postfit.increasing if change is _repaired else None
    family = sg.GammaLS()
    region = sg.cat("region")
    fitted = SuperLSS(
        family, family.mean(region, sg.s("age", k=6, constraint=rule)), family.scale(region)
    ).fit(X, y, lambdas={"mean:age#wiggle": 3.0})
    quotes = _quotes(X)
    older = quotes.assign(age=60.0)
    want = fitted.predict_link(quotes, se_fit=True)[1]
    parts = fitted.term_contributions(quotes, reference=None, se_fit=True)[1]
    changed = change(fitted)
    shown = said_by(lambda: changed.summary(X_train=X))[0].set_index(["parameter", "term"])["se"]
    intercept = shown[
        "mean", "(intercept)"
    ]  # Post-fit repair re-estimates the intercept, blanking its SE.
    assert np.isnan(intercept) == (change is _repaired)
    for model in (changed, pickle.loads(pickle.dumps(changed))):
        (link, error), said = said_by(lambda: model.predict_link(quotes, se_fit=True))
        assert not np.allclose(link["mean"], fitted.predict_link(quotes)["mean"], atol=0.01)
        np.testing.assert_array_equal(error, want)
        assert len(said) == 1 and "mean:age" in str(said[0])
        said = said_by(lambda: model.mean_interval(quotes))[1]
        assert len(said) == 1 and "mean:age" in str(said[0])
        own, said = said_by(lambda: model.term_contributions(quotes, reference=None, se_fit=True))
        assert own[1]["mean", "age"].isna().all() and len(said) == 1 and "NaN" in str(said[0])
        np.testing.assert_allclose(own[0]["mean"].sum(axis=1), link["mean"], atol=1e-12)
        np.testing.assert_allclose(own[1]["mean", "Intercept"], intercept, rtol=1e-9)
        moved = [("mean", "age"), ("mean", "Intercept")]
        kept_terms = [column for column in parts if column not in moved]
        np.testing.assert_array_equal(own[1][kept_terms], parts[kept_terms])
        (_, error), said = said_by(lambda: model.predict_link(older, reference=quotes, se_fit=True))
        assert error["mean"].isna().all() and not error["scale"].any()
        assert len(said) == 1 and "mean:age" in str(said[0])


def test_a_special_level_edited_by_hand_leaves_the_ordered_curve_its_errors():
    """Editing an ordered special level by hand must blank SEs only on contrasts touching that special level alone."""
    X, y, _ = _book(600)
    X = X.assign(band=np.resize([*"12345", "none"], len(X)))
    band = sg.term("band", sg.OrderedCategorical(order=list("12345"), specials=["none"]))
    family = sg.GammaLS()
    fitted = SuperLSS(family, family.mean(sg.cat("region"), band), family.scale()).fit_reml(X, y)
    coefficients = np.fromiter(fitted.coef_.values(), dtype=np.float64)
    coefficients[fitted._require_fitted().layout.term_slices["mean:band:special"]] += 0.5
    edited = fitted._with_revised_coefficients(coefficients, edited_terms=["mean:band:special"])
    rows, special = X.iloc[:12], X.band.iloc[:12] == "none"
    for reference in (None, rows.assign(band="2"), rows.assign(band="2", region="B")):
        for call in ("term_contributions", "predict_link"):
            (_, own), (_, want) = (
                said_by(lambda: getattr(m, call)(rows, reference=reference, se_fit=True))[0]
                for m in (edited, fitted)
            )
            if call == "term_contributions":
                want.loc[special, ("mean", "band")] = np.nan
            elif reference is not None:
                want.loc[special & (rows.region == reference.region), "mean"] = np.nan
            np.testing.assert_array_equal(own, want)


def test_the_summarys_intercept_stands_at_the_base_level_of_an_ordered_factor():
    """A SuperLSS summary beside an ordered factor would report the raw intercept instead of the linear predictor, standard error and test at every factor's base level."""
    X, y, _ = _book(600)
    X = X.assign(band=np.resize([*"12345", "none"], len(X)))
    region = sg.cat("region", base="A")
    order = {"order": list("12345"), "specials": ["none"], "basis": Spline("cr", k=4)}
    band, family = sg.term("band", sg.OrderedCategorical(base="2", **order)), sg.GammaLS()
    model = SuperLSS(family, family.mean(region, band), family.scale(band)).fit_reml(X, y)
    summary = model.summary().set_index(["term", "parameter"]).loc["(intercept)"]
    base = X.iloc[[0]].assign(region="A", band="2")
    link, error = model.predict_link(base, se_fit=True)
    for parameter, row in summary.iterrows():
        assert row["estimate"] == pytest.approx(link[parameter].item(), rel=1e-12)
        assert row["se"] == pytest.approx(error[parameter].item(), rel=1e-9)
        assert row["statistic"] == pytest.approx((row["estimate"] / row["se"]) ** 2, rel=1e-9)


def test_a_parameter_without_an_intercept_has_no_intercept_part():
    X, y, _ = _book(300)
    predictors = Predictor("mean", {"age": Numeric()}, intercept=False), Predictor("scale", {})
    model = model_from_templates(family=sg.GammaLS(), predictors=predictors).fit(X, y)
    parts, errors = model.term_contributions(X.head(3), reference=None, se_fit=True)
    assert list(parts) == [("mean", "age"), ("scale", "Intercept")] == list(errors)
    np.testing.assert_allclose(parts["mean", "age"], model.predict_link(X.head(3))["mean"])


def test_input_forms_give_one_answer_and_a_misaligned_reference_is_refused():
    pl = pytest.importorskip("polars")
    model, X = _amounts()
    quotes = _quotes(X).set_axis([f"P{i // 2}" for i in range(40)])  # Duplicate index labels.
    last = quotes.assign(age=quotes.age - 1.0)
    calls = {
        "errors": lambda q, r: model.predict_link(q, reference=r, se_fit=True),
        "parts": lambda q, r: model.term_contributions(q, reference=r, se_fit=True),
        "interval": lambda q, r: (model.mean_interval(q),),
    }
    for call in calls.values():
        for own, theirs in zip(
            call(quotes, last), call(pl.from_pandas(quotes), pl.from_pandas(last)), strict=True
        ):
            np.testing.assert_array_equal(own.to_numpy(), theirs.to_numpy())
            assert own.index.equals(quotes.index) and own.columns.equals(theirs.columns)
        for empty in call(quotes.iloc[:0], last.iloc[:0]):
            assert len(empty) == 0
    with pytest.raises(ValueError, match="index of reference"):
        model.predict_link(quotes, reference=last.iloc[::-1])
    with pytest.raises(ValueError, match=r"reference has no column \['age'\]"):
        model.term_contributions(quotes, reference=last.drop(columns="age"))
    lists = {name: [value] for name, value in last.iloc[0].items()}
    with pytest.raises(ValueError, match="reference column '.*': one value"):
        model.term_contributions(quotes, reference=lists)
    with pytest.raises(TypeError, match="reference"):
        model.term_contributions(quotes)


def test_curves_at_a_new_level_give_one_notice_for_all_their_quantiles():
    model, X = _amounts()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        model.risk_curves({**X.iloc[0], "broker": "new"}, "age", n_points=5, n_draws=50)
    assert len(seen) == 1 and "'broker' 'new' (5 rows)" in str(seen[0].message)
