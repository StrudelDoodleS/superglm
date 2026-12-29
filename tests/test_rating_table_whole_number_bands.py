"""Whole-number covariates within the ``n_bins`` budget get one rating band per value.

If these tests fail, sparse whole-number values such as late months or high ages
are merged into a neighbour's band and mis-rated.
"""

from functools import cache

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

import superglm as sg

N = 3_000
MONTHS = np.arange(1, 13)
EACH_MONTH = [f"[{m}.0, {m + 1}.0)" for m in range(1, 12)] + ["[12.0, 12.0]"]
STRATEGIES = ("exposure_quantile", "winsorized")


PARTS = {
    "whole": lambda month: month,
    "below 12": lambda month: month.below(12),
    "above 11": lambda month: month.above(11),
}


@cache
def _book():
    """Build a Poisson dataset with sparse observations in months 11 and 12."""
    rng = np.random.default_rng(1112)
    month = rng.choice(MONTHS, size=N, p=[0.096] * 10 + [0.02] * 2)
    area = rng.choice(["A", "B"], size=N)
    eta = 0.4 * np.cos(month / 2.0) + 0.1 * (month - 6.0) * (area == "B")
    X = pd.DataFrame({"month": month, "area": area})
    return X, rng.poisson(np.exp(eta)).astype(float), rng.uniform(0.5, 1.0, N)


def _model(book, part):
    """Fit a Poisson model of month, area and their interaction restricted by ``part``."""
    X, y, weight = book
    month, area = sg.s("month", k=6), sg.cat("area", base="A")
    pair = sg.interaction(part(month), area, name="pair")
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=[month, area, pair])
    return model.fit_reml(X, y, sample_weight=weight)


@pytest.fixture(scope="module")
def book():
    return _book()


@cache
def _shared_model(part):
    return _model(_book(), PARTS[part])


def _tables(model, book, **options):
    X, y, weight = book
    payload = model.rating_table_payload(X, y, weight, impact_bins=(), **options)
    return payload, {
        block.name: block.table.set_index(block.table.columns[0])
        for block in (*payload.main_effects, *payload.interactions)
    }


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("n_bins", [12, 150])
@pytest.mark.parametrize("part", PARTS)
def test_every_month_reads_its_own_prediction(book, part, n_bins, strategy):
    """Every month gets its own band matching the model's prediction across main effects and stretched interactions."""
    X, y, weight = book
    model = _shared_model(part)
    payload, tables = _tables(model, book, n_bins=n_bins, bin_strategy=strategy)
    curve, pair = tables["month"], tables["pair"]
    assert list(curve.index) == list(pair.index) == EACH_MONTH
    by_month = np.bincount(X["month"], weights=weight, minlength=13)[1:]
    np.testing.assert_allclose(curve["Weight"], by_month, rtol=1e-12)
    for level in "AB":
        factor = curve["Relativity"] * pair[level] * tables["area"].loc[level, "Relativity"]
        predicted = model.predict(pd.DataFrame({"month": MONTHS, "area": level}))
        np.testing.assert_allclose(payload.base_relativity * factor, predicted, rtol=1e-9)
    change = model.discretization_impact(X, y, weight, n_bins=n_bins, bin_strategy=strategy)
    assert change.metrics["max_abs_prediction_change_pct"] < 1e-9


def test_a_weightless_decimal_leaves_each_whole_number_its_band(book):
    """A zero-weight decimal row does not stop positive-weight whole numbers from getting individual bands."""
    X, y, weight = book
    shifted, weight = X["month"] - 6.0, weight.copy()
    shifted[0], weight[0] = 0.5, 0.0
    moved = X.assign(month=shifted), y, weight
    _, tables = _tables(_model(moved, lambda month: month), moved, n_bins=12)
    keys = [f"[{v}.0, {v + 1}.0)" for v in range(-5, 6)] + ["[6.0, 6.0]"]
    assert list(tables["month"].index) == keys


@pytest.mark.parametrize("strategy", [*STRATEGIES, "exact"])
def test_a_stretch_that_starts_at_the_last_month_starts_a_band(book, strategy):
    """Even with fewer bins than months, an interaction stretch starting at the last month gets its own band."""
    options = {} if strategy != "exact" else {"band_max_error": 0.5, "band_se": 1e3}
    _, tables = _tables(
        _shared_model("above 11"),
        book,
        n_bins=5,
        bin_strategy=strategy,
        **options,
    )
    pair = tables["pair"]["B"]
    assert pair.index[-1] == "[12.0, 12.0]"
    assert np.all(pair.iloc[:-1] == 1.0) and pair.iloc[-1] != 1.0


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_banded_offset_of_whole_months_has_a_band_for_each(book, strategy):
    """Banded whole-month offsets give each month its own band whether looked up directly or via exp(offset)."""
    X, y, weight = book
    months = np.array([1.0, 3.0, 5.0, 6.0, 12.0])
    offset = np.log(months)[X["month"] % 5]
    model = sg.SuperGLM(family="poisson", terms=[sg.cat("area", base="A")])
    model.fit(X, y, sample_weight=weight, offset=offset)
    _, tables = _tables(model, book, offset=offset, offset_kind="binned", bin_strategy=strategy)
    table = tables["Offset Multiplier"]
    low, high = np.array([key[1:-1].split(", ") for key in table.index], dtype=float).T
    for value in (months, np.exp(np.log(months))):
        row = np.searchsorted(low, value, side="right") - 1
        np.testing.assert_allclose(table["Relativity"].iloc[row], months, rtol=1e-12)
        assert value[-1] <= high[-1]


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "strategy, n_bands, last", [("exposure_quantile", 11, 11), ("winsorized", 10, 10)]
)
def test_values_with_decimals_keep_the_quantile_bands(book, strategy, n_bands, last):
    """Pin that a column containing a positive-weight decimal value continues to use quantile bands."""
    X, y, weight = book
    X = X.assign(month=X["month"] + np.where(X["month"] == 6, 0.5, 0.0))
    halved = X, y, weight
    model = _model(halved, lambda month: month)
    # Disable curve-variation splits so the assertion isolates the initial quantile bands.
    _, tables = _tables(model, halved, bin_strategy=strategy, band_max_error=1.0)
    keys = list(tables["month"].index)
    assert len(keys) == n_bands and "[6.5, 7.0)" in keys
    assert keys[-1].startswith(f"[{last}.0, 12.0")


def test_a_saved_workbook_rates_a_whole_number_without_rows_as_predict_does(tmp_path):
    """An empty single-integer band across a gap would evaluate the curve at its half-integer midpoint (about 26% off here) instead of at the whole number inside it.

    Also verifies main-effect and interaction headings agree on numeric factor levels.
    """
    score = np.tile([0, 1, 2, 3, 7, 8, 9, 10], 100)
    code = np.repeat([1.0, 2.0], 400)  # Read back as matching numeric keys.
    X, noise = pd.DataFrame({"score": score, "code": code}), np.random.default_rng(5)
    y = np.exp(0.46 * score + 0.05 * code * score) * noise.gamma(80.0, 1 / 80.0, len(X))
    curve, factor = sg.s("score", k=6), sg.cat("code")
    terms = [curve, factor, sg.interaction(curve, factor, name="pair")]
    model = sg.SuperGLM(family="gamma", selection_penalty=0.0, terms=terms).fit_reml(X, y)
    path = model.export_rating_tables(tmp_path / "t.xlsx", X, y, impact_bins=())
    rows = list(load_workbook(path)["Rating Tables"].iter_rows(values_only=True))
    pair = next(at for at, row in enumerate(rows) if row[0] == "pair") + 2
    by_code = {row[3]: row[4] for row in rows[7:9]}
    assert rows[pair][1:3] == tuple(by_code)
    for column, level in enumerate(by_code, start=1):
        read = [
            rows[1][2] * rows[7 + at][1] * by_code[level] * rows[pair + 1 + at][column]
            for at in range(11)
        ]
        predicted = model.predict(pd.DataFrame({"score": np.arange(11), "code": level}))
        np.testing.assert_allclose(read, predicted, rtol=1e-9)
