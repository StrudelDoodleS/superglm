"""Tests for blank (``NaN``) prediction errors, undetermined-row warnings, and unseen-level spread.

The independent blank reference builds a saturated design across every level and level pair
(omitting training rows with boundary-only responses) and flags contrasts outside its row space.
"""

from __future__ import annotations

import pickle
from collections import Counter
from functools import cache

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    FactorSmooth,
    GaussianLS,
    NegativeBinomialLS,
    NonEstimablePredictionWarning,
    Numeric,
    OrderedCategorical,
    RandomEffect,
    Spline,
    SuperGLM,
    SuperLSS,
    cat,
    collapse_levels,
    interaction,
    s,
    term,
)
from superglm.inference import prediction_errors
from superglm.inference.undetermined import _SAID, warn_of
from superglm.types import LambdaPolicy

from ._prediction_reference import (
    blocks_of,
    columns_of,
    dense_covariance,
    design_by_predict,
    designs_by_predict,
    errors_of,
    penalised_rows,
    said_by,
    solved,
)

REGIONS, FUELS = list("ABCD"), ["petrol", "diesel", "electric"]
TOWNS = {town: county for town, county in zip("tuvwxy", ["N"] * 3 + ["S"] * 3)}

#: Test cases: ``(dropped_rows_expr, zero_response_expr, extra_terms, expected_notice_substring)``.
_HOLES = {
    "pair never seen": (
        "region == 'A' and fuel == 'electric'",
        None,
        ("region:fuel",),
        _SAID["pair"] + ": 'region:fuel' ('A', 'electric')",
    ),
    "base pair never seen": (
        "region == 'A' and fuel == 'petrol'",
        None,
        ("region:fuel",),
        _SAID["pair"] + ": 'region:fuel' ('A', 'petrol')",
    ),
    "region without claims": (
        None,
        "region == 'D'",
        ("age:region", "region:fuel"),
        _SAID["no_claims"] + ": 'region' 'D'",
    ),
    "region without claims, curves": (
        None,
        "region == 'D'",
        ("age:region",),
        _SAID["no_claims"] + ": 'region' 'D'",
    ),
    "base region without claims": (
        None,
        "region == 'A'",
        ("age:region",),
        _SAID["no_claims"] + ": 'region' 'A'",
    ),
    "pair without claims": (
        None,
        "region == 'C' and fuel == 'electric'",
        ("region:fuel",),
        _SAID["no_claims"] + ": 'region:fuel' ('C', 'electric')",
    ),
    "base pair without claims": (
        None,
        "region == 'A' and fuel == 'electric'",
        ("region:fuel",),
        _SAID["no_claims"] + ": 'region:fuel' ('A', 'electric')",
    ),
    "town in county": (None, None, ("town", "county"), _SAID["aliased"] + ": 'town', 'county'"),
    "town in county, binned": (
        None,
        None,
        ("town", "county"),
        _SAID["aliased"] + ": 'town', 'county'",
    ),
    "region routed to the base": (
        None,
        None,
        ("age:region", "region:fuel"),
        _SAID["base"] + ": 'region' 'Z'",
    ),
    "region declared": (
        None,
        None,
        ("age:region", "region:fuel"),
        _SAID["no_rows"] + ": 'region' 'Z'",
    ),
}


@cache
def _hole(case, regions="ABCD"):
    """Fit a Poisson model with the configured data gap and return ``(model, X, y, test_rows)``."""
    left_out, claimless, extra, _ = _HOLES[case]
    rng = np.random.default_rng(216)
    n = 1000
    X = pd.DataFrame(
        {
            "region": rng.choice(REGIONS, n),
            "fuel": rng.choice(FUELS, n),
            "age": rng.uniform(18.0, 75.0, n),
            "town": rng.choice(list(TOWNS), n),
        }
    )
    X["county"] = X["town"].map(TOWNS)
    eta = -1.0 + 0.25 * (X.region == "B") + 0.35 * (X.fuel == "electric") + 0.01 * X.age
    y = rng.poisson(np.exp(eta - 0.3 * (X.county == "S"))).astype(float)
    if left_out is not None:
        kept = ~X.eval(left_out).to_numpy()
        X, y = X[kept].reset_index(drop=True), y[kept]
    if claimless is not None:
        y[X.eval(claimless).to_numpy()] = 0.0
    region = {"base": "A", "levels": list(regions)}
    if case == "region routed to the base":
        region["unseen"] = "base"
    if case == "region declared":
        region["levels"].append("Z")
    features = {
        "region": Categorical(**region),
        "fuel": Categorical(base="petrol", levels=FUELS),
        "age": Spline(k=6) if "curves" in case else Numeric(),
        "town": Categorical(base="t"),
        "county": Categorical(base="N"),
    }
    used = {"region", "fuel", "age", *(term for term in extra if ":" not in term)}
    model = SuperGLM(
        family="poisson",
        selection_penalty=0,
        discrete="binned" in case,
        features={name: spec for name, spec in features.items() if name in used},
        interactions=[tuple(term.split(":")) for term in extra if ":" in term],
    )
    asked = REGIONS + ["Z"] * (case in ("region routed to the base", "region declared"))
    quotes = pd.MultiIndex.from_product([asked, FUELS, list(TOWNS)[::3], ["N", "S"]])
    quotes = quotes.to_frame(index=False, name=["region", "fuel", "town", "county"])
    quotes["age"] = rng.uniform(20.0, 70.0, len(quotes))
    fit = model.fit_reml if "curves" in case else model.fit
    return said_by(lambda: fit(X, y))[0], X, y, quotes


def _saturated(model, X):
    """Build per-term blocks of a saturated design containing every non-base level and pair, observed or not."""
    levels = {"region": [*REGIONS, "Z"], "fuel": FUELS, "town": list(TOWNS), "county": ["N", "S"]}

    def own(name):
        if name not in levels:
            return X[[name]].to_numpy(dtype=float)
        return (X[name].to_numpy()[:, None] == np.array(levels[name][1:])).astype(float)

    blocks = {"Intercept": np.ones((len(X), 1))}
    blocks |= {name: own(name) for name in model._feature_order}
    for pair in model._interaction_order:
        left, right = map(own, pair.split(":"))
        blocks[pair] = (left[:, :, None] * right[:, None, :]).reshape(len(X), -1)
    ends = np.cumsum([block.shape[1] for block in blocks.values()])
    found = {}
    for (name, block), end in zip(blocks.items(), ends, strict=True):
        found[name] = np.zeros((len(X), ends[-1]))
        found[name][:, end - block.shape[1] : end] = block
    return found


def _left_open(design):
    """Return a predicate flagging contrasts that project outside the row space of ``design``."""
    scale = np.maximum(np.linalg.norm(design, axis=0), 1.0)
    _, values, right = np.linalg.svd(np.linalg.qr(design / scale, mode="r"))
    null = right[np.sum(values > 1e-9 * values[0]) :]
    return lambda contrasts: np.linalg.norm((contrasts / scale) @ null.T, axis=1) > 1e-9


@pytest.mark.parametrize("case", _HOLES)
def test_only_what_the_rows_leave_open_is_blank(case) -> None:
    """Undetermined rows and parts must return ``NaN`` SEs with one consolidated warning while determined contrasts keep finite SEs.

    Failure would either show spurious SEs where the training data leave an effect open or
    wrongly blank unaffected rows and differences.
    """
    model, X, y, quotes = _hole(case)
    claimless, named = _HOLES[case][1], _HOLES[case][3]
    used = X if claimless is None else X[~X.eval(claimless).to_numpy()]
    left_open = _left_open(sum(_saturated(model, used).values()))
    own, V = _saturated(model, quotes), dense_covariance(model)
    T = design_by_predict(model, quotes)
    other = quotes.sample(frac=1.0, random_state=3).set_index(quotes.index)
    calm = quotes.assign(age=quotes.age + 5.0)
    blanks = 0
    for reference in (None, dict(quotes.iloc[1]), other, calm):
        beside = pd.DataFrame([reference]) if isinstance(reference, dict) else reference
        its = None if reference is None else _saturated(model, beside)
        Z = 0.0 if reference is None else design_by_predict(model, beside)
        rows = {name: block - (0.0 if its is None else its[name]) for name, block in own.items()}
        expected = {name: left_open(block) for name, block in rows.items()}
        (link, error), said = said_by(
            lambda: model.predict_link(quotes, reference=reference, se_fit=True)
        )
        is_open = left_open(sum(rows.values()))
        np.testing.assert_array_equal(np.isnan(error), is_open)
        known = errors_of(T - Z, V)[~is_open]
        np.testing.assert_allclose(error[~is_open], known, rtol=1e-7, atol=1e-12)
        assert np.isfinite(link).all() and len(said) == int(is_open.any())
        if said:
            assert isinstance(said[0], NonEstimablePredictionWarning)
            np.testing.assert_array_equal(said[0].rows, np.flatnonzero(is_open))
            assert str(said[0]).count(f"{named} ({is_open.sum()} rows)") == 1
        (parts, errors), said = said_by(
            lambda: model.term_contributions(quotes, reference=reference, se_fit=True)
        )
        for name in parts:
            np.testing.assert_array_equal(np.isnan(errors[name]), expected[name], err_msg=name)
        whole = model.predict_link(quotes, reference=reference)
        np.testing.assert_allclose(parts.sum(axis=1), whole, atol=1e-9)
        assert len(said) == int(errors.isna().any(axis=None))
        assert not said or str(said[0]).count(named) == str(said[0]).count(" rows)") == 1
        blanks += int(is_open.sum())
        if reference is calm:
            touched = "age:region" in parts and claimless is not None or case[:8] == "region r"
            assert is_open.any() == (touched or case == "region declared")
    assert blanks


@pytest.mark.parametrize("case", ["base pair never seen", "region without claims, curves"])
def test_no_figure_shown_depends_on_the_order_of_the_levels(case) -> None:
    """Reordering categorical levels (changing the base level) must leave blank masks and finite figures unchanged."""
    model, _, _, quotes = _hole(case)
    again = _hole(case, regions="DACB")[0]
    other = quotes.sample(frac=1.0, random_state=3).set_index(quotes.index)
    for reference in (None, other):
        shown = [
            said_by(lambda: m.term_contributions(quotes, reference=reference, se_fit=True))[0]
            for m in (model, again)
        ]
        (parts, errors), (its_parts, its_errors) = shown
        np.testing.assert_allclose(errors, its_errors, rtol=1e-6, atol=1e-9)
        known = errors.notna()
        np.testing.assert_allclose(parts[known], its_parts[known], atol=1e-7)


def test_a_block_of_one_row_gives_the_same_figures_and_notice(monkeypatch) -> None:
    """Single-row block streaming must produce identical values, SEs, and warning row positions, and skip variance evaluation on zero contrasts."""
    model, _, _, quotes = _hole("pair never seen")
    other = quotes.sample(frac=1.0, random_state=3).set_index(quotes.index)

    def asked():
        return [
            said_by(lambda: call(quotes, reference=reference, se_fit=True))
            for call in (model.predict_link, model.term_contributions)
            for reference in (None, other, dict(quotes.iloc[1]))
        ]

    whole, read, variances = asked(), [], prediction_errors.contrast_variances

    def counted(covariance):
        inner = variances(covariance)
        return lambda rows: (read.append(rows.shape[0]), inner(rows))[1]

    monkeypatch.setattr(prediction_errors, "contrast_variances", counted)
    monkeypatch.setattr(prediction_errors, "_BLOCK_ENTRIES", 1)
    for (found, said), (want, before) in zip(asked(), whole, strict=True):
        for own, its in zip(found, want, strict=True):
            np.testing.assert_allclose(own, its, rtol=1e-12, atol=1e-12)
        assert list(map(str, said)) == list(map(str, before))
        assert [one.rows.tolist() for one in said] == [one.rows.tolist() for one in before]
    assert max(read) == 1
    read.clear()
    assert not np.any(model.predict_link(quotes, reference=quotes, se_fit=True)) and not read


@pytest.mark.parametrize(
    "case", ["pair never seen", "pair without claims", "region without claims"]
)
def test_a_saved_model_names_the_same_blanks(case) -> None:
    """Pickling must preserve undetermined-cell records, while older saves lacking ``_seen_cells_at_fit`` still score cleanly."""
    model, _, _, quotes = _hole(case)
    saved = pickle.loads(pickle.dumps(model))
    (found, said), (want, before) = (
        said_by(lambda: its.predict_link(quotes, se_fit=True)) for its in (saved, model)
    )
    np.testing.assert_allclose(found, want, rtol=1e-12)
    assert np.isnan(want[1]).any() and list(map(str, said)) == list(map(str, before))
    if case == "pair never seen":
        del saved._interaction_specs["region:fuel"]._seen_cells_at_fit
        error, said = said_by(lambda: saved.predict_link(quotes, se_fit=True)[1])
        assert np.isfinite(error).all() and not said


@pytest.mark.parametrize("kind", ["SuperGLM", "SuperGLM, released", "SuperLSS"])
def test_a_number_only_a_region_without_claims_has_is_blank(kind) -> None:
    """A numeric covariate non-zero only in a separated level must have blank SEs wherever it moves, including after pickling."""
    rng = np.random.default_rng(42)
    n = 400
    X = pd.DataFrame({"region": rng.choice(REGIONS, n), "age": rng.uniform(18.0, 75.0, n)})
    healthy = (X.region != "D").to_numpy()
    X["extra"] = np.where(healthy, 0.0, rng.integers(0, 3, n))
    y = np.where(healthy, rng.negative_binomial(1.0, 0.7, n), 0.0)
    terms, family = [cat("region", base="A"), "age", "extra"], NegativeBinomialLS()
    if kind == "SuperLSS":
        model = SuperLSS(family, family.mean(*terms), family.theta())
    else:
        settings = {"selection_penalty": 0, "retain_fit_state": "released" not in kind}
        model = SuperGLM(family="poisson", terms=terms, **settings)
    model = pickle.loads(pickle.dumps(said_by(lambda: model.fit(X, y))[0]))
    quotes = pd.DataFrame(
        {"region": list("ABDDA"), "age": 40.0, "extra": [0.0, 1.0, 0.0, 1.0, 0.0]}
    )
    moved, in_d = (quotes.extra > 0.0).to_numpy(), (quotes.region == "D").to_numpy()

    def blank(call, reference):
        (_, errors), said = said_by(lambda: call(quotes, reference=reference, se_fit=True))
        assert len(said) == 1 and _SAID["unclaimed"] in str(said[0]) and "'extra' (" in str(said[0])
        return np.isnan(errors["mean"] if kind == "SuperLSS" else errors)

    np.testing.assert_array_equal(blank(model.predict_link, None), moved | in_d)
    np.testing.assert_array_equal(blank(model.predict_link, quotes.assign(extra=0.0)), moved)
    parts = blank(model.term_contributions, None)[["Intercept", "region", "age", "extra"]]
    never = np.zeros(5, dtype=bool)
    np.testing.assert_array_equal(parts, np.column_stack([never, in_d, never, moved]))


def test_a_notice_reads_the_same_in_every_run() -> None:
    """Consolidated warnings must sort causes deterministically (most rows first, then by name) and cap named levels at five."""
    met = {
        ("pair", "eta", "area:fuel", ("C", "x")): 3,
        ("pair", "eta", "area:fuel", ("B", "y")): 3,
        ("new", "eta", "broker", "new"): 5,
    }
    texts = [
        str(said_by(lambda: warn_of(Counter(dict(order)), np.arange(6)))[1][0])
        for order in (list(met.items()), list(met.items())[::-1])
    ]
    assert texts[0] == texts[1]
    places = [texts[0].index(name) for name in ("'new' (5 rows)", "('B', 'y') (3", "('C', 'x') (3")]
    assert places == sorted(places)
    many = Counter({("new", "eta", "broker", f"b{one:03d}"): 1 for one in range(500)})
    text = str(said_by(lambda: warn_of(many, np.arange(0)))[1][0])
    assert text.count("(1 row)") == 5 and "495 more" in text


@pytest.mark.parametrize("case", ["town in county", "town in county, binned"])
def test_a_town_beside_its_county_has_the_errors_of_the_town_alone(case) -> None:
    """Consistent town-and-county rows must keep finite predictions and SEs matching the non-aliased town-only fit."""
    model, X, y, quotes = _hole(case)
    features = {
        "region": Categorical(base="A"),
        "fuel": Categorical(base="petrol"),
        "age": Numeric(),
        "town": Categorical(base="t"),
    }
    alone = SuperGLM(family="poisson", selection_penalty=0, features=features).fit(X, y)
    nested = quotes[quotes.town.map(TOWNS) == quotes.county]
    assert 0 < len(nested) < len(quotes)
    link, error = model.predict_link(nested, se_fit=True)
    expected, its = alone.predict_link(nested, se_fit=True)
    np.testing.assert_allclose(link, expected, atol=1e-7)
    np.testing.assert_allclose(error, its, rtol=1e-6)


def test_a_pair_seen_with_weight_0_alone_was_never_seen() -> None:
    """A categorical interaction pair observed only on zero-weight training rows must be treated as unobserved and blanked."""
    _, X, y, quotes = _hole("pair never seen")
    left_out = pd.DataFrame({"region": "A", "fuel": "electric", "age": [30.0, 60.0]})
    features = {"region": Categorical(base="A"), "fuel": Categorical(base="petrol")}
    model = SuperGLM(
        family="poisson", selection_penalty=0, features=features, interactions=[("region", "fuel")]
    )
    model.fit(
        pd.concat([X, left_out], ignore_index=True),
        np.append(y, [1.0, 1.0]),
        sample_weight=np.append(np.ones(len(X)), [0.0, 0.0]),
    )
    error, said = said_by(lambda: model.predict_link(quotes, se_fit=True)[1])
    is_open = (quotes.region == "A") & (quotes.fuel == "electric")
    np.testing.assert_array_equal(np.isnan(error), is_open)
    assert len(said) == 1 and "('A', 'electric')" in str(said[0])


def test_a_number_far_from_zero_hides_no_open_direction() -> None:
    """A large-magnitude numeric column must not mask an aliased categorical direction by swamping the contrast norm."""
    _, X, y, quotes = _hole("town in county")
    number = 4e8 + np.random.default_rng(4).integers(0, 500, len(X))
    features = {
        "town": Categorical(base="t"),
        "county": Categorical(base="N"),
        "number": Numeric(),
    }
    model = SuperGLM(family="poisson", selection_penalty=0, features=features)
    model.fit(X.assign(number=number), y)
    rows = quotes.assign(number=4e8 + 100.0)
    error = said_by(lambda: model.predict_link(rows, se_fit=True))[0][1]
    np.testing.assert_array_equal(np.isnan(error), rows.town.map(TOWNS) != rows.county)


def test_a_new_brand_read_at_a_named_group_has_the_groups_error() -> None:
    """An unseen level routed to a named group via ``unseen=`` must inherit that group's finite SE with an advisory warning."""
    _, X, y, _ = _hole("pair never seen")
    grouping = collapse_levels(X["region"], groups={"Other": ["C", "D"]})
    features = {
        "region": Categorical(base="A", grouping=grouping, unseen="Other"),
        "age": Numeric(),
    }
    model = SuperGLM(family="poisson", selection_penalty=0, features=features).fit(X, y)
    rows = pd.DataFrame({"region": ["C", "Z", "B"], "age": 40.0})
    (link, error), said = said_by(lambda: model.predict_link(rows, se_fit=True))
    assert link[1] == link[0] and error[1] == error[0] and np.isfinite(error).all()
    assert len(said) == 1 and "'region' 'Z' (1 row)" in str(said[0])
    assert not isinstance(said[0], NonEstimablePredictionWarning)


def test_a_stretch_of_a_curve_no_row_reached_is_blank() -> None:
    """A level-by-spline stretch with no training rows must blank only the affected interaction part and rows on that stretch.

    An unseen level routed to base keeps finite shared-curve SEs off the stretch where its
    interaction basis vanishes.
    """
    rng = np.random.default_rng(8)
    n = 1000
    X = pd.DataFrame({"region": rng.choice(list("ABC"), n), "age": rng.integers(18, 75, n) * 1.0})
    X = X[(X.region != "C") | (X.age >= 35) | (X.age == 25)].reset_index(drop=True)
    y = rng.poisson(np.exp(-0.5 + 0.01 * X.age)).astype(float)
    age = s("age", kind="ps", k=10, degree=1, m=3)
    region = cat("region", base="A", unseen="base")
    pair = interaction(age.below(35), region)
    model = SuperGLM(family="poisson", terms=[age, region, pair]).fit_reml(X, y)
    quotes = pd.DataFrame({"region": list("ABCCCC"), "age": [20.0, 20.0, 20.0, 25.0, 30.0, 50.0]})
    is_open = np.array([False, False, True, False, True, False])
    np.testing.assert_array_equal(
        said_by(lambda: model.predict(quotes))[1][0].rows, np.flatnonzero(is_open)
    )
    error, said = said_by(lambda: model.predict_link(quotes, se_fit=True)[1])
    np.testing.assert_array_equal(np.isnan(error), is_open)
    assert len(said) == 1 and "'C' (2 rows)" in str(said[0])
    errors = said_by(lambda: model.term_contributions(quotes, reference=None, se_fit=True))[0][1]
    assert errors.isna().sum().tolist() == [0, 0, 0, 2]
    older = quotes.assign(age=60.0)
    error = said_by(lambda: model.predict_link(quotes, reference=older, se_fit=True))[0][1]
    np.testing.assert_array_equal(np.isnan(error), is_open)
    assert not np.isnan(model.predict_link(quotes, reference=quotes, se_fit=True)[1]).any()

    new = pd.DataFrame({"region": "Z", "age": [45.0, 45.0, 25.0]})
    other = new.assign(age=[55.0, 30.0, 27.0])
    for beside, on in ((None, [False, False, True]), (other, [False, True, True])):
        (_, errors), said = said_by(
            lambda: model.term_contributions(new, reference=beside, se_fit=True)
        )
        np.testing.assert_array_equal(errors["age:region"], np.where(on, np.nan, 0.0))
    assert "'Z' (2 rows)" in str(said[0])
    error, shared = (
        said_by(
            lambda: model.predict_link(new.assign(**to), reference=other.assign(**to), se_fit=True)
        )[0][1]
        for to in ({}, {"region": "A"})
    )
    np.testing.assert_allclose(error, np.where(on, np.nan, shared), rtol=1e-12)


@cache
def _grouped(kind):
    """Fit a Poisson random-effect or ``fs`` factor-smooth model declaring an unobserved ``"empty"`` level."""
    rng = np.random.default_rng(21)
    n, brokers = 1000, 14
    X = pd.DataFrame({"broker": rng.integers(0, brokers, n), "age": rng.uniform(18.0, 75.0, n)})
    X["branch"] = X.broker * 10 + rng.integers(0, 3, n)
    X = X.assign(broker="b" + X.broker.astype(str), branch="s" + X.branch.astype(str))
    effect = dict(zip(sorted(X.broker.unique()), rng.normal(0.0, 0.5, brokers), strict=True))
    eta = (
        X.broker.map(effect) * (0.5 + X.age / 60.0)
        + rng.normal(0, 0.3, 200)[X.branch.str[1:].astype(int)]
    )
    levels = {name: [*sorted(X[name].unique()), "empty"] for name in ("broker", "branch")}
    settings, interactions = {}, []
    features = {"age": Numeric(), "broker": RandomEffect(levels=levels["broker"])}
    if kind == "nested":
        features["branch"] = RandomEffect(levels=levels["branch"], nested_in="broker")
    if kind == "structured":
        settings["direct_solve"] = "structured"
    if kind == "curves":
        features = {"age": Spline(kind="ps", k=8)}
        interactions = [FactorSmooth("age", group="broker", basis="fs", levels=levels["broker"])]
    model = SuperGLM(family="poisson", features=features, interactions=interactions, **settings)
    return model.fit_reml(X, rng.poisson(np.exp(eta - 0.5)).astype(float)), X


@pytest.mark.parametrize("kind", ["dense", "structured", "nested", "curves"])
def test_a_level_never_seen_is_a_level_declared_without_rows(kind) -> None:
    """Unseen random-effect and ``fs`` levels must match an empty declared level's values and SEs across rows, parts, and differences.

    Differences cancel a shared unseen level, double the prior variance across two distinct
    unseen levels, and sum spreads across nested random effects.
    """
    model, X = _grouped(kind)
    rows = X.iloc[:4].reset_index(drop=True).assign(age=[25.0, 40.0, 55.0, 70.0])
    empty, new = (rows.assign(broker=label, branch=label) for label in ("empty", "new"))
    older = {"age": rows.age[::-1].to_numpy()}
    asked = {
        "a row": (empty, new, None, None),
        "against a known one": (empty, new, rows, rows),
        "a known one against it": (rows, rows, empty, new),
        "itself": (empty, new, empty, new),
        "itself at another age": (empty, new, empty.assign(**older), new.assign(**older)),
        "another new one": (empty, new, new.assign(**older), empty.assign(**older)),
    }
    for name, (its, own, its_reference, reference) in asked.items():
        (link, error), said = said_by(
            lambda: model.predict_link(own, reference=reference, se_fit=True)
        )
        expected = said_by(lambda: model.predict_link(its, reference=its_reference, se_fit=True))[0]
        np.testing.assert_allclose(link, expected[0], atol=1e-12, err_msg=name)
        np.testing.assert_allclose(error, expected[1], rtol=1e-9, atol=1e-13, err_msg=name)
        parts, errors = said_by(
            lambda: model.term_contributions(own, reference=reference, se_fit=True)
        )[0]
        others = said_by(
            lambda: model.term_contributions(its, reference=its_reference, se_fit=True)
        )[0]
        np.testing.assert_allclose(errors, others[1], rtol=1e-9, atol=1e-13, err_msg=name)
        if name == "a row":
            assert len(said) == 1 and not isinstance(said[0], NonEstimablePredictionWarning)
            assert str(said[0]).count("'new' (4 rows)") == (2 if kind == "nested" else 1)
    if kind == "curves":
        return
    spread = [
        model.random_effects(name).tau_squared for name in model._feature_order if name != "age"
    ]
    apart = said_by(
        lambda: model.predict_link(new, reference=new.replace("new", "other"), se_fit=True)
    )
    np.testing.assert_allclose(apart[0][1], np.sqrt(2.0 * np.sum(spread)), rtol=1e-9)
    assert not said_by(lambda: model.predict_link(new, reference=new, se_fit=True))[0][1].any()


def test_a_call_without_errors_says_nothing_of_errors() -> None:
    """Calls with ``se_fit=False`` must emit the same warning class and affected levels without mentioning standard errors."""
    (grouped, X), (crossed, _, _, quotes) = _grouped("dense"), _hole("pair never seen")
    for model, rows, named in (
        (grouped, X.head(3).assign(broker="new"), "'broker' 'new' (3 rows)"),
        (crossed, quotes, "('A', 'electric')"),
    ):
        whole, link = (
            said_by(lambda: model.predict_link(rows, se_fit=se_fit))[1] for se_fit in (True, False)
        )
        parts = said_by(lambda: model.term_contributions(rows, reference=None))[1]
        for said, speaks in ((whole, True), (link, False), (parts, False)):
            assert len(said) == 1 and type(said[0]) is type(whole[0]) and named in str(said[0])
            assert ("error" in str(said[0])) == speaks


def test_a_new_level_in_a_gamma_fit_has_the_published_spread() -> None:
    """In a Gamma REML fit, an unseen random-effect level's SE must use REML's dispersion (``random_effects().tau_squared``) rather than Pearson's."""
    rng = np.random.default_rng(5)
    n = 500
    X = pd.DataFrame({"broker": rng.choice(list("abcdefghij"), n), "x": rng.normal(size=n)})
    effect = dict(zip("abcdefghij", rng.normal(0.0, 0.4, 10), strict=True))
    y = np.exp(X.broker.map(effect) + rng.normal(0.0, 1.0, n))
    model = SuperGLM(family="gamma", features={"x": Numeric(), "broker": RandomEffect()})
    model.fit_reml(X, y.to_numpy())
    new = X.iloc[:5].assign(broker="new")
    T, table = design_by_predict(model, new), model.random_effects("broker")
    assert not np.any(T[:, columns_of(model, "broker")])
    assert abs(table.phi / model.result.phi - 1.0) > 0.01
    error = said_by(lambda: model.predict_link(new, se_fit=True))[0][1]
    expected = np.hypot(errors_of(T, dense_covariance(model)), np.sqrt(table.tau_squared))
    np.testing.assert_allclose(error, expected, rtol=1e-9)


def test_a_new_level_where_the_fit_found_no_spread_or_was_given_none() -> None:
    """Collapsed random effects and ``fs`` smooths must warn of missing spread, fixed lambdas must not, and zero lambdas must blank unseen levels."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=300)
    X = pd.DataFrame({"x": np.tile(x, 5), "region": np.repeat(list("ABCDE"), 300)})
    y = np.tile(rng.poisson(np.exp(0.2 * x)), 5).astype(float)
    rows = X.iloc[[0, 300]].assign(region=["A", "Z"])

    def fitted(**settings):
        features = {"x": Numeric(), "region": RandomEffect(**settings)}
        return said_by(lambda: SuperGLM(family="poisson", features=features).fit_reml(X, y))[0]

    flat, free = fitted(), fitted(lambda_policy=LambdaPolicy.off())
    table, said = said_by(lambda: flat.random_effects("region"))
    assert table.collapsed and not table.at_upper_boundary and len(said) == 1
    curves = SuperGLM(
        family="poisson",
        features={"x": Spline(kind="ps", k=6)},
        interactions=[FactorSmooth("x", group="region", basis="fs", k=5)],
    )
    for model, name in (
        (flat, "region"),
        (said_by(lambda: curves.fit_reml(X, y))[0], "x:region:fs"),
    ):
        error, said = said_by(lambda: model.predict_link(rows, se_fit=True)[1])
        assert np.isfinite(error).all() and "no spread" in str(said[0])
        assert f"'{name}' 'Z' (1 row)" in str(said[0])
    fixed = fitted(lambda_policy=LambdaPolicy.fixed(100_000.0))
    table, said = said_by(lambda: fixed.random_effects("region"))
    assert table.effective_df < 0.05 and not table.collapsed and not said
    said = said_by(lambda: fixed.predict_link(rows, se_fit=True))[1]
    assert "'region' 'Z' (1 row)" in str(said[0]) and "no spread" not in str(said[0])
    for error, said in (
        said_by(lambda: free.predict_link(rows, se_fit=True)[1]),
        said_by(lambda: free.mean_interval(rows)["mean_upper"].to_numpy()),
    ):
        np.testing.assert_array_equal(np.isnan(error), [False, True])
        assert len(said) == 1 and "'region' 'Z' (1 row)" in str(said[0])


@pytest.mark.parametrize("kind", [SuperGLM, SuperLSS])
def test_a_special_level_without_rows_has_no_error_as_in_its_table(kind) -> None:
    """A declared ``OrderedCategorical`` special level with no training rows must have a blank SE matching its rating table, unless cancelled by itself."""
    rng = np.random.default_rng(8)
    X = pd.DataFrame({"band": np.resize([*"12345", "none"], 600)})
    band = OrderedCategorical(
        order=list("12345"), specials=["none", "unknown"], basis=Spline(kind="cr", n_knots=4)
    )
    if kind is SuperGLM:
        model = SuperGLM(family="poisson", selection_penalty=0, features={"band": band})
    else:
        family = GaussianLS()
        model = SuperLSS(family, family.location(term("band", band)), family.scale())
    said_by(lambda: model.fit_reml(X, rng.poisson(1.0, 600).astype(float)))
    if kind is SuperGLM:
        table = model.relativities(with_se=True)["band"].set_index("level")["se_log_relativity"]
    else:
        shown = model.term_inference("location", "band", simultaneous=False)
        table = pd.Series(shown.se, index=shown.levels)
    rows = pd.DataFrame({"band": list(table.index)})
    blank = (rows.band == "unknown").to_numpy()
    (_, part), said = said_by(lambda: model.term_contributions(rows, reference=None, se_fit=True))
    own = part["band"] if kind is SuperGLM else part["location", "band"]
    np.testing.assert_allclose(own, table, rtol=1e-8)
    assert table.isna().tolist() == blank.tolist() and len(said) == 1
    assert "'band' 'unknown' (1 row)" in str(said[0])
    for reference in (None, {"band": "2"}, rows):
        (_, error), _ = said_by(lambda: model.predict_link(rows, reference=reference, se_fit=True))
        error = np.asarray(error).reshape(len(rows), -1)[:, 0]
        np.testing.assert_array_equal(np.isnan(error), blank & (reference is not rows))


@cache
def _curves_by_region(youngest_only=None, family="poisson"):
    """Fit an ``sz`` factor-smooth model with a thin region ``"T"`` (and optionally a boundary-separated region)."""
    rng = np.random.default_rng(12)
    n = 800
    group = rng.choice(list("ABCD"), n)
    X = pd.DataFrame({"region": group, "age": rng.uniform(18.0, 75.0, n)})
    thin = pd.DataFrame({"region": "T", "age": [30.0, 30.0]})
    X = pd.concat([X, thin], ignore_index=True)
    y = rng.poisson(np.exp(-0.5 + 0.3 * np.sin(X.age / 9.0))).astype(float)
    if youngest_only is not None:
        its = (X.region == youngest_only).to_numpy()
        y[its] = 2.0 * (X.age[its] == X.age[its].min())
    curves = FactorSmooth("age", group="region", basis="sz", k=6)
    features = {"age": Spline(kind="ps", k=8)}
    model = SuperGLM(family=family, features=features, interactions=[curves])
    return said_by(lambda: model.fit_reml(X, y))[0]


@pytest.mark.pins_behaviour
@pytest.mark.usefixtures("amounts_keep_every_curve")  # Keep thin sz lines free here.
def test_levels_drawn_at_the_common_curve_are_blank() -> None:
    """Unseen and thin ``sz`` levels must have blank SEs with distinct causes while known regions stay finite, including on legacy saves."""
    model = _curves_by_region(family="gaussian")
    rows = pd.DataFrame({"region": list("ABTZ"), "age": 50.0})
    blank = [False, False, True, True]
    error, said = said_by(lambda: model.predict_link(rows, se_fit=True)[1])
    np.testing.assert_array_equal(np.isnan(error), blank)
    assert len(said) == 1
    for cause, label in (("thin", "T"), ("common", "Z")):
        assert f"{_SAID[cause]}: 'age:region:sz' '{label}' (1 row)" in str(said[0])
    found, said = said_by(lambda: model.predict_link(rows, reference=rows, se_fit=True))
    assert not np.any(found) and not said

    apart, typical = rows.assign(age=[25.0, 40.0, 55.0, 70.0]), rows.iloc[[1]]
    link, its = said_by(lambda: (model.predict_link(apart), model.predict_link(typical)))[0]
    change = said_by(lambda: model.predict_link(apart, reference=typical))[0]
    np.testing.assert_allclose(change, link - its, atol=1e-10)
    parts = said_by(lambda: model.term_contributions(apart, reference=typical))[0]
    np.testing.assert_allclose(parts.sum(axis=1), change, atol=1e-10)

    old = pickle.loads(pickle.dumps(model))
    for name in (
        "_unidentified_levels",
        "_free_directions",
        "_weightless_levels",
        "_separated_levels",
        "_separated_directions",
        "_free_complement",
        "_population_null_space",
    ):
        delattr(old._interaction_specs["age:region:sz"], name)
    error = said_by(lambda: old.predict_link(rows, se_fit=True)[1])[0]
    np.testing.assert_array_equal(np.isnan(error), blank)


def test_the_population_beside_a_thin_region_reads_the_common_curve() -> None:
    """Population mode beside a thin ``sz`` level must evaluate the common curve with finite SEs."""
    model = _curves_by_region()
    rows = pd.DataFrame({"region": list("ABCD"), "age": [25.0, 40.0, 55.0, 70.0]})
    typical = pd.DataFrame({"region": ["A"], "age": [50.0]})
    T = design_by_predict(model, rows.assign(region="Z"))
    T -= design_by_predict(model, typical.assign(region="Z"))
    change, error = model.predict_link(
        rows, reference=typical, se_fit=True, random_effects="population"
    )
    np.testing.assert_allclose(change, T @ np.append(0.0, model.result.beta), atol=1e-9)
    np.testing.assert_allclose(error, errors_of(T, dense_covariance(model)), rtol=1e-6)


def test_a_region_with_too_few_claims_for_a_curve_has_an_error() -> None:
    """A sparse region with a shrunk level offset would show blank standard errors instead of combining the population curve's and its own level's uncertainty."""
    rows = pd.DataFrame({"region": list("ABCDTZ"), "age": 50.0})
    model = _curves_by_region("D")
    error, said = said_by(lambda: model.predict_link(rows, se_fit=True)[1])
    np.testing.assert_array_equal(np.isnan(error), rows.region == "Z")
    assert len(said) == 1 and f"{_SAID['common']}: 'age:region:sz' 'Z' (1 row)" in str(said[0])
    exact = errors_of(design_by_predict(model, rows), dense_covariance(model))
    np.testing.assert_allclose(error[:-1], exact[:-1], rtol=1e-6)


@pytest.mark.parametrize("select", [False, True], ids=["free lines", "penalised lines"])
@pytest.mark.parametrize("kind", ["SuperGLM", "SuperLSS"])
def test_beside_a_thin_region_the_parts_are_the_tables_and_have_exact_errors(
    kind, select, monkeypatch
) -> None:
    """Beside a thin ``sz`` level, per-term contributions and SEs must match the aligned main-curve and intercept tables without rescoring per coefficient."""
    rng = np.random.default_rng(12)
    n = 800
    X = pd.DataFrame({"region": rng.choice(list("ABCD"), n), "age": rng.uniform(18, 75, n)})
    X = pd.concat([X, pd.DataFrame({"region": "T", "age": [30.0, 30.0]})], ignore_index=True)
    mean = np.exp(-0.5 + 0.3 * np.sin(X.age / 9.0))
    levels = [*"ABCDT", *["no rows"] * select]
    curves = FactorSmooth("age", group="region", basis="sz", k=6, levels=levels, select=select)
    terms = [s("age", kind="ps", k=8), interaction(curves)]
    if kind == "SuperGLM":
        model, y = SuperGLM(family="poisson", terms=terms), rng.poisson(mean).astype(float)
    else:
        family = GaussianLS()
        model = SuperLSS(family, family.location(*terms), family.scale())
        y = mean + rng.normal(0.0, 0.3, len(X))
    model = said_by(lambda: model.fit_reml(X, y))[0]

    def asked(rows, reference):
        (parts, errors), said = said_by(
            lambda: model.term_contributions(rows, reference=reference, se_fit=True)
        )
        link = model.predict_link(rows, reference=reference)
        if kind == "SuperLSS":
            parts, errors, link = (frame["location"] for frame in (parts, errors, link))
        np.testing.assert_allclose(parts.sum(axis=1), link, atol=1e-9)
        assert not said
        return parts, errors

    if kind == "SuperGLM":
        table, summary = model.relativities(with_se=True)["age"], model.summary()
        along, *curve = (table[name] for name in ("x", "log_relativity", "se_log_relativity"))
        intercept = summary["intercept"], summary._coef_rows[0].se
    else:
        table = model.term_inference("location", "age", simultaneous=False)
        along, *curve = table.x, table.effect, table.se
        intercept = model.summary().loc[0, ["estimate", "se"]]
    parts, errors = asked(pd.DataFrame({"region": "A", "age": along}), None)
    for shown, own, base in zip((parts, errors), curve, intercept, strict=True):
        np.testing.assert_allclose(shown["age"], own, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(shown["Intercept"], base, rtol=1e-6)

    rows = pd.DataFrame({"region": list("ABCD"), "age": [25.0, 40.0, 55.0, 70.0]})
    typical = pd.DataFrame({"region": ["A"], "age": [50.0]})
    errors = asked(rows, typical)[1]

    def design(frame):
        if kind == "SuperGLM":
            return design_by_predict(model, frame)
        return designs_by_predict(model, frame)["location"]

    read_exact = None if kind == "SuperLSS" else solved(penalised_rows(model, X, design(X)))

    def exact(T):
        if kind == "SuperLSS":
            return errors_of(T, blocks_of(model)["location"])
        left_open, error = read_exact(T)
        assert not left_open.any()
        return error

    # An unseen region evaluates at the common curve.
    probed = design(
        pd.concat(
            [rows, typical, rows.assign(region="Z"), typical.assign(region="Z")], ignore_index=True
        )
    )
    nr, nt = len(rows), len(typical)
    own = probed[:nr] - probed[nr : nr + nt]
    common = probed[nr + nt : 2 * nr + nt] - probed[2 * nr + nt :]
    for name, T in (("age", common), ("age:region:sz", own - common)):
        np.testing.assert_allclose(errors[name], exact(T), rtol=1e-5, atol=1e-9)

    scored, score = [], FactorSmooth._score_identified
    monkeypatch.setattr(
        FactorSmooth, "_score_identified", lambda *a, **k: (scored.append(a), score(*a, **k))[1]
    )
    model.predict_link(typical, se_fit=True)
    assert len(scored) == select  # Without select=True, T has a level offset rather than a curve.


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize("curves", ["fs", "sz", "sz, thin regions"])
def test_a_town_in_its_county_beside_curves_by_region(curves, discrete) -> None:
    """Aliased categoricals beside ``fs`` or ``sz`` factor smooths must blank only undetermined rows without blanking ordinary rows beside thin regions."""
    rng = np.random.default_rng(3)
    n = 800
    region, age = rng.integers(0, 12, n), rng.uniform(0.0, 1.0, n)
    thin = 5 * ("thin" in curves)
    for one in range(thin):
        region[np.flatnonzero(region == one)[1 + one % 2 :]] = 11
    X = pd.DataFrame({"region": [f"r{one:02d}" for one in region], "age": age})
    X = X.assign(town=rng.choice(list(TOWNS), n)).assign(county=lambda d: d.town.map(TOWNS))
    eta = 0.8 * np.sin(4.0 * age) + 0.25 * np.sin(5.0 * age + region) + 0.2 * (X.town == "u")
    by_region = FactorSmooth("age", group="region", basis=curves[:2], k=6, name="curves")
    features = {
        "town": Categorical(base="t"),
        "age": Spline(kind="ps", k=8),
        "county": Categorical(base="N"),
    }
    model = SuperGLM(
        family="poisson", discrete=discrete, features=features, interactions=[by_region]
    )
    model = said_by(lambda: model.fit_reml(X, rng.poisson(np.exp(eta - 0.5)).astype(float)))[0]
    rows = X[region >= thin].head(80).assign(county=rng.choice(["N", "S"], 80))
    read = solved(penalised_rows(model, X, design_by_predict(model, X)))
    assert not said_by(lambda: model.predict(rows))[1]

    T0 = design_by_predict(model, rows)
    for reference in (None, rows.iloc[[0]]):
        T = T0 if reference is None else T0 - T0[:1]
        asked = {"reference": reference, "se_fit": True}
        row, said = said_by(lambda: model.predict_link(rows, **asked)[1])
        parts, more = said_by(lambda: model.term_contributions(rows, **asked)[1])
        assert [str(one).count("'town'") for one in (*said, *more)] == [1, 1]
        figures = {"a row": (row, T)}
        for name in ("town", "county") if thin else (*features, "curves"):
            own = np.isin(np.arange(T.shape[1]), columns_of(model, name))
            figures[name] = (parts[name].to_numpy(), np.where(own, T, 0.0))
        for name, (shown, contrasts) in figures.items():
            left_open, exact = read(contrasts)
            np.testing.assert_array_equal(np.isnan(shown), left_open, err_msg=name)
            if not (thin or discrete):
                known = exact[~left_open]
                np.testing.assert_allclose(shown[~left_open], known, rtol=1e-6, atol=1e-9)
        assert 0 < np.isnan(row).sum() < 80
