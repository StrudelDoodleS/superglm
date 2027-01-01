"""NEON: Rating tables on every link: a reader that knows only what is written applies them to new rows.

NEON: The reader below gets the blocks, their notes and the sentence of the rule, never the model.
It works the sentence out as a spreadsheet would.
"""

import functools
import io
import math
import re
import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from openpyxl import load_workbook
from scipy.special import expit, ndtr

import superglm as sg
from superglm import links
from superglm._link_display import transform_for_link
from superglm.diagnostics import discretize
from superglm.distributional.families._links import BoundedLogitLink, ZeroCloglogLink
from superglm.distributional.families.tweedie import BoundedPowerLink
from superglm.editor import EditorSession
from superglm.export._table_rule import table_rule
from superglm.export.rating_tables import ANY_OTHER

PAIRS = [
    ("gaussian", "identity"),
    ("gaussian", "log"),
    ("poisson", "log"),
    ("poisson", "sqrt"),
    ("gamma", "log"),
    ("gamma", "inverse"),
    ("tweedie", "log"),
    ("tweedie", "sqrt"),
    ("nb", "log"),
    ("nb", "sqrt"),
    ("binomial", "logit"),
    ("binomial", "probit"),
]
HEADINGS = {"log": "Relativity", "logit": "Odds ratio"}
FAMILIES = {"tweedie": sg.families.tweedie(1.5), "nb": sg.families.nb2(4.0)}
# NEON: The middle and the size of the linear predictor, which an inverse or square-root link keeps above 0.
SCALE = {"identity": (5000.0, 2000.0), "sqrt": (3.0, 0.5), "inverse": (2.0, 0.3)}
INVERSE = {
    "identity": lambda eta: eta,
    "log": np.exp,
    "sqrt": np.square,
    "inverse": lambda eta: 1.0 / eta,
    "logit": expit,
    "probit": ndtr,
}
AREAS = dict(zip("ABCDE", [0.0, 0.4, -0.5, 0.2, -0.1], strict=True))


def rows(n, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "area": rng.choice(list(AREAS), n),
            "fuel": rng.choice(["d", "p"], n),
            "broker": rng.integers(100, 110, n),
            "band": rng.choice(["lo", "mid", "hi", "top"], n),
            "year": rng.integers(2016, 2026, n).astype(float),
            "size": rng.uniform(0.0, 3.0, n),
            "age": rng.integers(20, 41, n).astype(float),
            "hour": rng.integers(0, 11, n).astype(float),
            "dens": rng.uniform(0.0, 10.0, n),
        }
    )


def response(family, link, X, offset, rng):
    middle, size = SCALE.get(link, (0.2, 0.6))
    effect = (
        X.area.map(AREAS).fillna(0.3)
        + 0.3 * (X.fuel == "p") * (X.area == "B")
        + 0.5 * np.sin(X.age.fillna(30.0) / 4.0)
        + 0.04 * (X.year - 2020)
    )
    mu = INVERSE[link](middle + size * effect.to_numpy() + offset)
    n = len(X)
    return {
        "gaussian": lambda: mu + 0.1 * size * rng.standard_normal(n),
        "poisson": lambda: rng.poisson(mu).astype(float),
        "gamma": lambda: rng.gamma(5.0, mu / 5.0),
        "tweedie": lambda: np.where(rng.random(n) < 0.2, 0.0, rng.gamma(3.0, mu / 2.4)),
        "nb": lambda: rng.negative_binomial(4.0, 4.0 / (4.0 + mu)).astype(float),
        "binomial": lambda: (rng.random(n) < mu).astype(float),
    }[family]()


def blanked(X, seed=5):
    rng, X = np.random.default_rng(seed), X.copy()
    X.loc[rng.random(len(X)) < 0.1, "area"] = None
    X.loc[rng.random(len(X)) < 0.1, "age"] = np.nan
    return X


# ---- the reader --------------------------------------------------------------------------------


def _row(table, column):
    """NEON: The row of each value: its own, a band's, the blank one or the one for any other level."""
    keys = list(table.iloc[:, 0])
    places = {key: place for place, key in enumerate(keys)}
    if any(isinstance(key, str) and re.match(r"^\[.*[\])]$", key) for key in keys):
        lower = [float(k[1:].split(",")[0]) for k in keys if k != "(missing)"]
        at = np.searchsorted(lower, column.to_numpy(float), side="right") - 1
        return np.where(column.isna(), len(lower), np.clip(at, 0, None))
    if not isinstance(keys[0], str) and isinstance(column.iloc[0], str):
        raise AssertionError("a level of another type")
    return np.array(
        [
            places["(missing)"] if pd.isna(v) else places.get(v, places.get(ANY_OTHER))
            for v in column
        ]
    )


def _bounds(table):
    ends = [key[1:-1].split(",") if key[0] == "[" else ("nan", "nan") for key in table.iloc[:, 0]]
    return np.array(ends, dtype=float).T


def _main(block, X, offset):
    """NEON: What one block adds to the sum, or multiplies the product by, on each row."""
    table = block.table
    heading, name = table.columns[1], block.name
    values, adds = table[heading].to_numpy(float), heading == "Amount"
    if block.kind == "offset_per_unit":
        return values[0] * (offset if adds else np.exp(offset))
    if block.kind == "offset":
        known = offset if adds else np.exp(offset)
        nearest = np.abs(known[:, None] - table.iloc[:, 0].to_numpy(float)).argmin(axis=1)
        return values[nearest]
    if block.kind == "numeric":
        said = f"amount = Amount * {name}" if adds else f"factor = {heading} ^ {name}"
        assert block.note.startswith(said)
        x = X[name].to_numpy(float)
        return values[0] * x if adds else values[0] ** x
    if block.kind == "piecewise":
        line = np.interp(
            X[name], table.iloc[:, 0].to_numpy(float), table.iloc[:, -1].to_numpy(float)
        )
        return line if adds else np.exp(line)
    row = _row(table, X[name])
    if block.kind == "continuous_ppform":
        lower, upper = _bounds(table)
        a, b, c, d = (table[k].to_numpy(float)[row] for k in "abcd")
        with np.errstate(invalid="ignore"):
            u = (X[name].to_numpy(float) - lower[row]) / (upper - lower)[row]
            cubic = a + u * (b + u * (c + u * d))
        return np.where(
            np.isfinite((upper - lower)[row]), cubic if adds else np.exp(cubic), values[row]
        )
    return values[row]


def _pair(block, X):
    """NEON: The same for an interaction block: a cell, or the value of one step of a number."""
    table = block.table
    first, second = block.name.split(":")[:2]
    if block.per is not None:
        keyed = first if str(table.columns[0]).startswith(first) else second
        number = second if keyed == first else first
        value = table.iloc[:, 1].to_numpy(float)[_row(table, X[keyed])]
        steps = (X[number].to_numpy(float) - block.centre) / block.per
        return value * steps if table.columns[1] == "Amount" else value**steps
    cells = table.iloc[:, 1:].to_numpy(float)
    if block.kind == "grid":
        nodes = [table.iloc[:, 0].to_numpy(float), np.array(table.columns[1:], dtype=float)]
        at = [
            np.abs(X[c].to_numpy(float)[:, None] - g).argmin(axis=1)
            for c, g in zip((first, second), nodes)
        ]
        return cells[at[0], at[1]]
    columns = pd.DataFrame({"level": list(table.columns[1:])})
    return cells[_row(table, X[first]), _row(columns, X[second])]


def _worked_out(sentence, base, values, adds):
    """NEON: The prediction by the sentence of the rule, each of its steps worked out as it is written."""
    sentence, _, held = sentence.partition(" The model holds it between ")
    sentence = sentence.partition(" The sum must be ")[0].removesuffix(".")
    known = {"base": base, "EXP": np.exp, "NORM": ndtr, "SQRT": np.sqrt, "ATAN": np.arctan}
    known["PI"] = lambda: math.pi
    for step in sentence.split("; "):
        name, formula = step.split(" = ")
        if formula == "base + every amount":
            assert adds
            last = base + sum(values)
        elif formula.startswith("base x product of the "):
            assert not adds
            last = base * functools.reduce(np.multiply, values, 1.0)
        else:
            formula = formula.replace("NORM.S.DIST(sum, TRUE)", "NORM(sum)").replace("^", "**")
            last = eval(formula, {"__builtins__": {}}, known)
        known[name] = last
    return np.clip(last, *map(float, held.removesuffix(".").split(" and "))) if held else last


def read(tables, X, offset=None):
    values = [_main(block, X, offset) for block in tables.main_effects]
    values += [_pair(block, X) for block in tables.interactions]
    adds = tables.main_effects[0].table.columns[1] == "Amount"
    return _worked_out(tables.note, tables.base_relativity, values, adds)


# ---- SuperGLM ----------------------------------------------------------------------------------


def _levels():
    return sg.collapse_levels(list(AREAS), groups={"D+E": ["D", "E"]})


SHAPES = {
    "levels": dict(
        features=lambda: {
            "area": sg.Categorical(base="first", grouping=_levels(), missing="level"),
            "fuel": sg.Categorical(base="first", unseen="base"),
            "broker": sg.RandomEffect(),
            "year": sg.Numeric(),
            "size": sg.Piecewise([1.0, 2.0]),
        },
        interactions=[("area", "fuel"), ("year", "fuel")],
        kinds={"categorical", "numeric", "piecewise", "offset_per_unit", "cells"},
    ),
    "exact curves": dict(
        features=lambda: {
            "age": sg.Spline(k=7, missing="level"),
            "dens": sg.Spline(k=6),
            "band": sg.OrderedCategorical(
                order=["lo", "mid", "hi", "top"], basis=sg.Spline(n_knots=3)
            ),
            "fuel": sg.Categorical(base="first"),
        },
        interactions=[("band", "fuel")],
        export=dict(continuous_kind="ppform"),
        kinds={"continuous_ppform", "categorical", "offset_per_unit", "cells"},
    ),
    # NEON: Every band holds one whole number and every node of the surface is one.
    "banded curves": dict(
        features=lambda: {
            "age": sg.Spline(k=7),
            "hour": sg.Spline(k=6),
            "fuel": sg.Categorical(base="first"),
            "year": sg.Numeric(),
        },
        interactions=[("age", "fuel"), ("hour", "year")],
        kinds={"continuous", "categorical", "numeric", "offset_per_unit", "spline_cells"},
    ),
    "a surface and a curve per level": dict(
        features=lambda: {"age": sg.Spline(k=7), "hour": sg.Spline(k=6)},
        interactions=lambda: [("age", "hour"), sg.FactorSmooth("hour", group="fuel", k=5)],
        export=dict(n_bins=21, offset_kind="discrete"),
        kinds={"continuous", "offset", "grid", "spline_cells"},
    ),
}


@functools.cache
def fitted(family, link, shape, n=1200):
    settings, rng = SHAPES[shape], np.random.default_rng(3)
    X = blanked(rows(n, 1)) if shape in ("levels", "exact curves") else rows(n, 1)
    if shape == "levels":
        X["age"] = 30.0
    if shape == "exact curves":
        X["area"] = X["area"].fillna("A")
    size = SCALE.get(link, (0.2, 0.6))[1]
    known = [0.0, 0.1, 0.2] if shape.startswith("a surface") else np.linspace(0.0, 0.3, 50)
    offset = size * rng.choice(known, n)
    y = response(family, link, X, offset, rng)
    interactions = settings["interactions"]
    model = sg.SuperGLM(
        family=FAMILIES.get(family, family),
        link=link,
        selection_penalty=0.0,
        features=settings["features"](),
        interactions=interactions() if callable(interactions) else interactions,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(X, y, offset=offset)
    return model, X, y, offset


@pytest.mark.parametrize("centering", ["native", "mean"])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("family", "link"), PAIRS)
def test_the_tables_applied_by_hand_are_predict(family, link, shape, centering):
    model, X, y, offset = fitted(family, link, shape)
    settings = {"impact_bins": (), "centering": centering, **SHAPES[shape].get("export", {})}
    payload = model.rating_table_payload(X, y, offset=offset, **settings)

    blocks = [*payload.main_effects, *payload.interactions]
    assert {block.kind for block in blocks} == SHAPES[shape]["kinds"]
    heading = HEADINGS.get(link, "Amount")
    assert {block.table.columns[1] for block in payload.main_effects} == {heading}

    new = rows(400, 9)
    if shape == "levels":
        new = blanked(new).assign(age=30.0)
        new.loc[::7, "broker"] = 999
        new.loc[::9, "fuel"] = "never seen"
    if shape == "exact curves":
        new = blanked(new)
    shift = np.random.default_rng(4).choice(offset, len(new))
    want = model.predict(new, offset=shift)
    np.testing.assert_allclose(read(payload, new, shift), want, rtol=1e-9)


# ---- SuperLSS ----------------------------------------------------------------------------------

PARAMETERS = {
    "identity": (sg.GaussianLS, "location", "Amount", "sum"),
    "logit": (sg.BetaLSS, "mean", "Odds ratio", "odds"),
    "bounded": (sg.TwoPieceNormalLSS, "skew", "Amount", "inverse_of_sum"),
}


@functools.cache
def distributional(link, n=1500):
    make, parameter, *_ = PARAMETERS[link]
    family, rng, X = make(), np.random.default_rng(6), blanked(rows(n, 2))
    effect = (
        X.area.map(AREAS).fillna(0.3) + 0.5 * np.sin(X.age.fillna(30.0) / 4.0) + 0.1 * X["size"]
    )
    typed = rng.uniform(0.0, 0.2, n)
    eta = effect.to_numpy() + typed
    y = {
        "identity": lambda: 5000.0 + 2000.0 * eta + 300.0 * rng.standard_normal(n),
        "logit": lambda: np.clip(rng.beta(9 * expit(eta), 9 * expit(-eta)), 1e-9, 1 - 1e-9),
        "bounded": lambda: (
            np.where(rng.random(n) < expit(eta), 1.0, -0.6) * np.abs(rng.normal(size=n))
        ),
    }[link]()
    offset = typed * (2000.0 if link == "identity" else 1.0)
    terms = (
        sg.s("age", k=6, missing="level"),
        sg.cat("area", base="A", missing="level", unseen="base"),
        sg.cat("fuel", base="d"),
        sg.re("broker"),
        sg.term("size", sg.Numeric()),
        sg.interaction(sg.CategoricalInteraction("area", "fuel")),
    )
    predictors = [
        getattr(family, each.name)(*terms, offset=offset)
        if each.name == parameter
        else getattr(family, each.name)()
        for each in family.parameters
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperLSS(family, *predictors).fit_reml(X, y)
    return model, X, offset


@pytest.mark.parametrize("link", PARAMETERS)
def test_a_parameters_tables_applied_by_hand_are_predict_parameters(link):
    _, parameter, heading, rule = PARAMETERS[link]
    model, X, offset = distributional(link)
    payload = model.rating_table_payload(X, offsets={parameter: offset})
    table = next(each for each in payload.parameters if each.parameter == parameter)
    assert table.rule == rule
    assert {block.table.columns[1] for block in table.main_effects} == {heading}

    new = blanked(rows(400, 8))
    new.loc[::7, "broker"] = 999
    new.loc[::9, "area"] = "never seen"
    shift = np.random.default_rng(4).choice(offset, len(new))
    want = model.predict_parameters(new, offsets={parameter: shift})[parameter]
    np.testing.assert_allclose(read(table, new, shift), want, rtol=1e-9)


# ---- the workbook, offsets, the impact sheet and the editor --------------------------------------


def workbook(model, path, *args, **settings):
    return load_workbook(model.export_rating_tables(path, *args, **settings))


@pytest.mark.parametrize(
    ("family", "link", "said"),
    [
        ("binomial", "logit", "Prediction = odds / (1 + odds)"),
        ("binomial", "probit", "Prediction = NORM.S.DIST(sum, TRUE)"),
        ("gaussian", "identity", "Prediction = base + every amount."),
        ("gamma", "inverse", "Prediction = 1 / sum. The sum must be above zero"),
    ],
)
def test_the_workbook_states_the_rule_and_names_its_numbers(tmp_path, family, link, said):
    model, X, y, offset = fitted(family, link, "levels")
    heading = HEADINGS.get(link, "Amount")
    sheet = workbook(model, tmp_path / "t.xlsx", X, y, offset=offset, impact_bins=())[
        "Rating Tables"
    ]
    payload = model.rating_table_payload(X, y, offset=offset, impact_bins=())
    # NEON: A workbook keeps 15 or 16 digits of a number.
    assert sheet["C2"].value == pytest.approx(payload.base_relativity, rel=1e-14)
    assert sheet["A4"].value == payload.note and said in payload.note

    header = [cell.value for cell in sheet[7]]
    assert header.count(heading) == len(payload.main_effects)
    assert not {"Relativity", "Odds ratio", "Amount"} - {heading} & set(header)
    notes = " ".join(str(cell.value) for cell in sheet[6] if cell.value)
    if heading == "Amount":
        assert "amount = Amount * year" in notes and "amount = Offset x Amount" in notes
        assert "Interpolate linearly on Amount. " in notes and "elativity" not in notes
    else:
        assert "factor = Odds ratio ^ year" in notes and "elativity" not in notes
    at = header.index("area") + 1
    block = next(block.table for block in payload.main_effects if block.name == "area")
    told = [
        (sheet.cell(8 + i, at).value, sheet.cell(8 + i, at + 1).value) for i in range(len(block))
    ]
    levels, values = zip(*told, strict=True)
    assert levels == tuple(block["area"]) and values == pytest.approx(block[heading], rel=1e-14)


def test_the_parameter_sheets_state_their_rules(tmp_path):
    model, X, offset = distributional("bounded")
    book = workbook(model, tmp_path / "t.xlsx", X, offsets={"skew": offset})
    link = model.family.parameters[2].default_link
    formula = f"Skew = {link.lower!r} + {link.upper - link.lower!r} / (1 + EXP(-sum))."
    assert book["Skew"]["A4"].value == f"sum = base + every amount; {formula}"
    assert "Amount" in [cell.value for cell in book["Skew"][7]]
    header, first, *rest = book["Summary"].iter_rows(values_only=True)
    rows_of = {row[1]: dict(zip(header, row, strict=True)) for row in (first, *rest) if row[1]}
    assert rows_of["skew"]["Parameter follows from the tables by"] == "inverse_of_sum"


@pytest.mark.parametrize(("family", "link"), [("gaussian", "identity"), ("binomial", "logit")])
@pytest.mark.parametrize("kind", ["levels", "per unit", "binned"])
def test_a_named_offset_has_its_own_table(family, link, kind):
    X, y = rows(900, 1), None
    rng = np.random.default_rng(2)
    term = rng.choice([12.0, 24.0, 36.0], 900) if kind == "levels" else rng.uniform(1.0, 9.0, 900)
    offset = term * 50.0 if link == "identity" else np.log(term / 12.0)
    y = response(family, link, X, offset, rng)
    model = sg.SuperGLM(family, link, selection_penalty=0.0, features={"fuel": sg.Categorical()})
    model.fit(X, y, offset=offset)
    named = {} if kind == "binned" else {"offset_source": term, "offset_name": "Amount"}
    settings = {"offset_kind": "binned", "n_bins": 40, "impact_bins": (5,)} if not named else named
    payload = model.rating_table_payload(X, y, offset=offset, **settings)
    *_, block = payload.main_effects
    values, adds = block.table.iloc[:, 1].to_numpy(float), link == "identity"
    if kind == "per unit":
        assert values == pytest.approx([50.0 if adds else 1 / 12.0], rel=1e-12)
    elif kind == "levels":
        known = [600.0, 1200.0, 1800.0] if adds else [1.0, 2.0, 3.0]
        assert sorted(values) == pytest.approx(known, rel=1e-12)
        assert sorted(block.table.iloc[:, 0]) == [12.0, 24.0, 36.0]
    else:
        assert block.name == ("Offset" if adds else "Offset Multiplier")
        sheet = payload.discretization_impact.set_index(["feature", "n_bins"])
        change = sheet.loc[block.name, "max_abs_prediction_change"]
        # NEON: Forty bands over amounts from 50 to 450 move no row by more than a band's width.
        assert 0 < change[40] < change[5] < (200.0 if adds else 1.0)
    if kind != "binned":
        assert block.table.shape[1] == 3  # an offset may be called what the numbers are called
        bad = offset + np.where(np.arange(900) == 5, 0.5, 0.0)
        with pytest.raises(ValueError, match="not proportional|multiple offset"):
            model.rating_table_payload(X, y, offset=bad, **settings)


@pytest.mark.parametrize(("family", "link"), [("gaussian", "identity"), ("binomial", "logit")])
@pytest.mark.parametrize(("strategy", "n_bins"), [("exposure_quantile", 30), ("exact", 100)])
def test_the_impact_sheet_is_what_the_tables_move_the_prediction_by(family, link, strategy, n_bins):
    rng, X = np.random.default_rng(3), rows(900, 1)
    y = response(family, link, X.assign(age=20 + 2 * X.dens), 0.0, rng)
    features = {"dens": sg.Spline(k=8), "fuel": sg.Categorical(base="first")}
    model = sg.SuperGLM(family, link, selection_penalty=0.0, features=features).fit_reml(X, y)
    with warnings.catch_warnings():
        # NEON: A count too small widens the limit and warns; the exported one does not.
        warnings.filterwarnings("error", message=f".*in {n_bins} bands")
        payload = model.rating_table_payload(
            X, y, n_bins=n_bins, impact_bins=(10,), bin_strategy=strategy
        )
    sheet = payload.discretization_impact.set_index("n_bins")
    assert len(sheet) == 2
    moved = np.abs(read(payload, X) - model.predict(X))
    assert sheet.loc[n_bins, "max_abs_prediction_change"] == pytest.approx(moved.max(), rel=1e-9)
    assert sheet.loc[n_bins, "mean_abs_prediction_change"] == pytest.approx(moved.mean(), rel=1e-9)
    assert not [name for name in sheet if name.endswith("prediction_change_pct")]
    assert 0 < moved.max() < 0.25 * np.ptp(model.predict(X))


def test_a_yes_no_model_on_a_log_link_is_still_refused():
    X = rows(900, 1)
    y = (np.random.default_rng(2).random(900) < 0.1).astype(float)
    model = sg.SuperGLM(
        "binomial", "log", selection_penalty=0.0, features={"fuel": sg.Categorical()}
    )
    with pytest.raises(ValueError, match="Binomial model on a log link"):
        model.fit(X, y).rating_table_payload(X, y)


def awkward(n=2000):
    rng, X = np.random.default_rng(8), rows(2000, 1)
    X["skewed"] = np.exp(3.0 * rng.standard_normal(n))
    X["gap"] = np.where(rng.random(n) < 0.5, rng.uniform(0, 1, n), rng.uniform(50, 51, n))
    X["same"] = 3.0
    X["many"] = [f"L{i}" for i in rng.integers(0, 500, n)]
    X["Weight"] = pd.Categorical(rng.choice(["a", "b"], n), categories=["a", "b", "never"])
    X["Amount"] = rng.choice(["x", "y", "z"], n)
    return X


@pytest.mark.parametrize(("family", "link"), [("gaussian", "identity"), ("binomial", "logit")])
def test_awkward_columns(family, link):
    X, rng = awkward(), np.random.default_rng(1)
    y = response(family, link, X, 0.0, rng)
    if link == "logit":
        y[X.Amount == "z"] = 0.0  # a level with no yes
    features = {
        "skewed": sg.Spline(k=6),
        "gap": sg.Spline(k=6),
        "same": sg.Numeric(),
        "many": sg.RandomEffect(),
        "Weight": sg.Categorical(base="first"),
        "Amount": sg.Categorical(base="first"),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperGLM(family, link, selection_penalty=0.0, features=features).fit_reml(X, y)
        payload = model.rating_table_payload(X, y, continuous_kind="ppform", impact_bins=())
    np.testing.assert_allclose(read(payload, X), model.predict(X), rtol=1e-9)
    blocks = {block.name: block for block in payload.main_effects}
    assert all(block.table.shape[1] in (3, 7) for block in blocks.values())
    if link == "logit":
        value = blocks["Amount"].table.set_index("Amount").loc["z", "Odds ratio"]
        assert 0.0 < value < 1e-4 and "Not estimates: z." in blocks["Amount"].note


def test_the_editor_shows_the_new_columns():
    X = rows(900, 1)
    y = response("gaussian", "identity", X, 0.0, np.random.default_rng(3))
    features = {"age": sg.Spline(k=6), "area": sg.Categorical(base="first")}
    model = sg.SuperGLM("gaussian", selection_penalty=0.0, features=features).fit_reml(X, y)
    widget = EditorSession.from_model(model, terms=["age", "area"]).widget()
    try:
        shown = widget._rating_table("area")
        data = widget._export_bytes("xlsx").data
    finally:
        widget.close()
    assert shown["available"] and shown["columns"] == ["area", "Amount", "Weight"]
    assert "Prediction = base + every amount." in shown["note"]
    assert load_workbook(io.BytesIO(data))["Rating Tables"]["A4"].value in shown["note"]


@pytest.mark.parametrize(
    "link",
    [
        *(make() for make in links._LINK_SHORTCUTS.values()),
        links.PowerLink(-0.5),
        links.NegativeBinomialLink(2.5),
        BoundedLogitLink(-0.9, 0.7),
        BoundedPowerLink(1.1, 1.9),
        ZeroCloglogLink(),
    ],
    ids=lambda link: type(link).__name__,
)
def test_every_link_writes_its_own_inverse(link):
    shown = transform_for_link(link)
    below = links.declared_eta_domain(link) == (-np.inf, 0.0)
    eta = np.linspace(-2.0, -0.1, 9) if below else np.linspace(0.1, 2.0, 9)
    _, sentence = table_rule(link, "Value")
    told = _worked_out(sentence, shown.to_display(0.1), [shown.to_display(eta - 0.1)], shown.adds)
    np.testing.assert_allclose(told, link.inverse(eta), rtol=1e-12)


@pytest.mark.parametrize(
    ("family", "link"),
    [("binomial", "logit"), ("binomial", "probit"), ("gaussian", "identity"), ("gamma", "inverse")],
)
def test_the_tables_give_what_statsmodels_predicts(family, link):
    X, rng = rows(900, 1), np.random.default_rng(3)
    offset = SCALE.get(link, (0.2, 0.6))[1] * rng.uniform(0.0, 0.3, 900)
    y = response(family, link, X, offset, rng)
    features = {"area": sg.Categorical(base="first"), "size": sg.Numeric()}
    model = sg.SuperGLM(family, link, selection_penalty=0.0, features=features)
    payload = model.fit(X, y, offset=offset, tol=1e-12).rating_table_payload(X, y, offset=offset)

    design = (
        pd.get_dummies(X["area"], drop_first=True).assign(one=1.0, size=X["size"]).astype(float)
    )
    outside = {"binomial": sm.families.Binomial, "gaussian": sm.families.Gaussian}
    chosen = {
        "logit": "Logit",
        "probit": "Probit",
        "identity": "Identity",
        "inverse": "InversePower",
    }
    theirs = outside.get(family, sm.families.Gamma)(link=getattr(sm.families.links, chosen[link])())
    want = sm.GLM(y, design, family=theirs, offset=offset).fit(tol=1e-12, maxiter=200).predict()
    np.testing.assert_allclose(read(payload, X, offset), want, rtol=1e-6)


def test_a_size_on_an_inverse_link_is_tabulated_as_itself():
    X, rng = rows(900, 1), np.random.default_rng(1)
    y = rng.negative_binomial(2.0 + 2.0 * (X.fuel == "p"), 0.4).astype(float)
    family = sg.NegativeBinomialLS()
    theta = family.theta(sg.cat("fuel"), link="inverse")
    model = sg.SuperLSS(family, family.mean(sg.cat("area")), theta).fit(X, y)
    *_, table = model.rating_table_payload(X).parameters
    assert (table.quantity, table.rule) == ("Theta", "inverse_of_sum")
    assert "verdispersion" not in table.note
    np.testing.assert_allclose(read(table, X), model.predict_parameters(X)["theta"], rtol=1e-12)


def test_a_flat_curve_of_large_amounts_is_not_split_by_its_rounding(monkeypatch):
    X, rng, rounds = rows(900, 1), np.random.default_rng(1), []
    features = {"dens": sg.Spline(k=8)}
    model = sg.SuperGLM("gaussian", selection_penalty=0.0, features=features).fit(X, X["dens"])

    def flat(model, covariate, x):
        rounds.append(len(x))
        assert len(rounds) < 9
        return 5000.0 * (1.0 + 2e-16 * rng.normal(size=(len(x), 1)) * (x[:, None] > 9.0))

    monkeypatch.setattr(discretize, "_curves_on_bands", flat)
    payload = model.rating_table_payload(X, X["dens"], n_bins=50, impact_bins=())
    assert len(payload.main_effects[0].table) == 50 and len(rounds) == 1
