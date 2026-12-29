"""A band of a rating table that holds no rows reads the fitted curve inside it."""

import re
from functools import cache

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

import superglm as sg

N = 4_000


@cache
def _book():
    """Poisson, log link. No age (a whole number) from 41 to 69, and no power from 3 to 7."""
    rng = np.random.default_rng(892)
    young = rng.uniform(size=N) < 0.5
    age = np.where(young, rng.integers(18, 41, N), rng.integers(70, 91, N)).astype(float)
    low = rng.uniform(size=N) < 0.5
    power = np.where(low, rng.uniform(0.0, 3.0, N), rng.uniform(7.0, 10.0, N))
    area = rng.choice(["A", "B"], size=N)
    eta = -1.0 + 0.02 * (age - 18.0) + 0.1 * power + 0.01 * (age - 40.0) * (area == "B")
    X = pd.DataFrame({"age": age, "power": power, "area": area})
    return X, rng.poisson(np.exp(eta)).astype(float)


@pytest.fixture(scope="module")
def book():
    return _book()


@cache
def _fitted(*terms):
    return sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms).fit_reml(*_book())


@pytest.mark.parametrize(
    "term, probe", [(sg.s("age", k=8), 55.0), (sg.term("power", sg.Polynomial(degree=3)), 5.0)]
)
@pytest.mark.parametrize("rows_in_the_gap", ["none", "of zero weight"])
def test_the_impact_table_reads_the_curve_at_the_middle_of_an_empty_band(
    book, term, probe, rows_in_the_gap
):
    X, y = book
    column = term.column
    model = _fitted(term)
    weight = np.ones(N)
    if rows_in_the_gap != "none":
        X = pd.concat([X, X.iloc[:1].assign(**{column: probe})], ignore_index=True)
        y, weight = np.append(y, 0.0), np.append(weight, 0.0)

    result = model.discretization_impact(X, y, weight, n_bins=12, bin_strategy="uniform")
    table = result.tables[column]
    empty = table[table["sample_weight"] == 0.0]
    assert len(empty) >= 3
    middle = 0.5 * (empty["bin_from"] + empty["bin_to"]).to_numpy()
    predicted = model.predict(pd.DataFrame({column: middle}))
    base = np.exp(model.result.intercept)
    np.testing.assert_allclose(base * empty["relativity"], predicted, rtol=1e-9)
    if rows_in_the_gap != "none":
        band = np.searchsorted(empty["bin_from"], probe, side="right") - 1
        np.testing.assert_allclose(result.predictions[-1], predicted[band], rtol=1e-9)


@cache
def _curve_of_age():
    return _fitted(sg.s("age", k=8))


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("strategy", ["uniform", "exposure_quantile", "winsorized"])
def test_a_band_with_rows_averages_the_curve_over_them(book, strategy):
    """Pins that a band holding rows is the mean of the curve at them, not the curve at one point."""
    X, y = book
    model = _curve_of_age()
    table = model.discretization_impact(X, y, n_bins=12, bin_strategy=strategy).tables["age"]
    band = np.searchsorted(table["bin_from"], X["age"], side="right") - 1
    curve = np.log(model.predict(X)) - model.result.intercept
    mean = pd.Series(curve).groupby(band).mean()
    np.testing.assert_allclose(table["log_relativity"].iloc[mean.index], mean, rtol=1e-9)


def _payload_blocks(payload):
    """Each table of the payload, its rows indexed by what they print in their first column."""
    blocks = (*payload.main_effects, *payload.interactions)
    return {block.name: block.table.set_index(block.table.columns[0]) for block in blocks}


@pytest.mark.parametrize("column, step", [("age", 1.0), ("power", 0.25)])
def test_a_row_over_a_gap_is_near_the_prediction_anywhere_in_its_band(book, column, step):
    """A single rating band spanning a wide data gap (41-69 in age, 3-7 in power) would disagree with ``predict()`` by more than 10% across the gap for the main curve or its interaction levels."""
    X, y = book
    curve, area = sg.s(column, k=8), sg.cat("area", base="A")
    terms = [curve, area, sg.interaction(curve, area, name="pair")]
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms).fit_reml(X, y)
    payload = model.rating_table_payload(X, y, impact_bins=())
    tables = _payload_blocks(payload)
    low = np.array([float(key[1:].split(",")[0]) for key in tables[column].index])
    values = np.arange(np.ceil(low[0]), X[column].max(), step)
    band = np.searchsorted(low, values, side="right") - 1
    for level in "AB":
        factor = tables[column]["Relativity"] * tables["pair"][level]
        factor *= payload.base_relativity * tables["area"].loc[level, "Relativity"]
        predicted = model.predict(pd.DataFrame({column: values, "area": level}))
        np.testing.assert_allclose(factor.iloc[band], predicted, rtol=0.1)


def _workbook_blocks(path, payload):
    """The payload's tables as the workbook holds them: a title, and two rows below it a header."""
    sheet = load_workbook(path, data_only=True)["Rating Tables"]
    blocks = {}
    for name, table in _payload_blocks(payload).items():
        column, row = next(
            (cell.column, cell.row + 2)
            for cells in sheet.iter_rows()
            for cell in cells
            if cell.value == name
            and sheet.cell(cell.row + 2, cell.column).value == table.index.name
        )
        header, *body = sheet.iter_rows(
            min_row=row,
            max_row=row + len(table),
            min_col=column,
            max_col=column + table.shape[1],
            values_only=True,
        )
        blocks[name] = pd.DataFrame(body, columns=header).set_index(header[0])
    return blocks


@cache
def _crossed(stretch):
    """``age``, ``power`` and ``area``, with ``age`` by ``area`` on a stretch of ``age`` or the whole."""
    age, power = sg.s("age", k=8), sg.term("power", sg.Polynomial(degree=3))
    area = sg.cat("area", base="A")
    part = age if stretch is None else getattr(age, stretch[0])(stretch[1])
    return _fitted(age, power, area, sg.interaction(part, area, name="pair"))


@pytest.mark.parametrize("read", ["payload", "workbook"])
@pytest.mark.parametrize("stretch", [None, ("below", 30), ("above", 50)], ids=str)
@pytest.mark.parametrize("continuous_kind", ["binned", "ppform"])
def test_an_exported_empty_band_is_the_prediction_inside_it(
    book, tmp_path, continuous_kind, stretch, read
):
    X, y = book
    model = _crossed(stretch)
    options = {
        "n_bins": 12,
        "impact_bins": (),
        "bin_strategy": "uniform",
        "continuous_kind": continuous_kind,
    }
    payload = model.rating_table_payload(X, y, **options)
    if read == "payload":
        blocks = _payload_blocks(payload)
    else:
        path = model.export_rating_tables(tmp_path / "tables.xlsx", X, y, **options)
        blocks = _workbook_blocks(path, payload)

    at = {"age": 30.0, "power": 2.0, "area": "A"}
    for column, level in (("age", "A"), ("age", "B"), ("power", "A")):
        if column == "age" and continuous_kind == "ppform":
            continue  # the exact curve, which has no bands
        table = blocks[column]
        empty = table[table["Weight"] == 0.0]
        bounds = [re.fullmatch(r"\[(.+), (.+)\)", key).groups() for key in empty.index]
        lower, upper = np.array(bounds, dtype=float).T
        inside = 0.5 * (lower + upper)
        if column == "age" and stretch is not None and stretch[0] == "above":
            # The bands start at the next whole age past the start, and are read at whole ages.
            inside = np.maximum(np.floor(inside), lower)
        factor = empty["Relativity"].to_numpy(dtype=float)
        if column == "age":
            factor = factor * blocks["pair"].loc[empty.index, level].to_numpy(dtype=float)
        frame = pd.DataFrame({**at, "area": level, column: inside})
        predicted = model.predict(frame)
        assert len(empty) >= 3
        np.testing.assert_allclose(factor / factor[0], predicted / predicted[0], rtol=1e-9)
