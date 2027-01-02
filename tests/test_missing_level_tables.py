"""Tests for blank values (``missing=``) in rating tables, workbooks, and discretisation impact.

Reference: ``predict`` compared against evaluating exported rating-table blocks directly.
"""

import re

import numpy as np
import openpyxl
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional import GammaLS

from .test_c_header import CC, _arguments, _call
from .test_missing_level import NUMBER, OPTION, SHORT, book, in_turn, model, warned
from .test_missing_level_factors import bands
from .test_missing_level_interactions import averaged_pair, pair, slope
from .test_missing_level_interactions import book as crossed_book
from .test_missing_level_lss import counts, severity
from .test_missing_level_reports import FACTOR, LEVEL, MISSING

CENTERING = "native", "mean"


def key_rows(keys, values):
    """Map each entry of ``values`` to its row index in ``keys``, using ``(missing)`` for blanks."""
    keys, gap = list(keys), values.isna().to_numpy()
    rows = np.full(len(values), keys.index(LEVEL) if gap.any() else -1)
    if str(keys[0]).startswith("["):
        starts = [float(key[1:].partition(",")[0]) for key in keys if key != LEVEL]
        found = np.searchsorted(starts, values[~gap].to_numpy(float), side="right") - 1
        rows[~gap] = np.clip(found, 0, None)
    else:
        at = {str(key): row for row, key in enumerate(keys)}
        rows[~gap] = [at[str(value)] for value in values[~gap]]
    return rows


def factor(block, values):
    """Evaluate a main-effect rating-table block on ``values`` as a rating engine would."""
    table, gap = block.table, values.isna().to_numpy()
    if block.kind == "numeric":
        out = table.Relativity[0] ** values.to_numpy(float)
        return np.where(gap, table.Relativity.iloc[-1], out)
    if block.kind == "piecewise":
        curve = table[table.iloc[:, 0] != LEVEL]
        knots = curve.iloc[:, 0].to_numpy(float)
        out = np.exp(np.interp(values.to_numpy(float), knots, curve["Log relativity"]))
        return np.where(gap, table.Relativity.iloc[-1], out)
    rows = key_rows(table.iloc[:, 0], values)
    out = table.Relativity.to_numpy(float)[rows]
    if block.kind == "continuous_ppform":
        low, high = (
            np.array(
                [
                    float(re.split(r"[\[\],)]", key)[i]) if key != LEVEL else np.inf
                    for key in table.iloc[:, 0]
                ]
            )
            for i in (1, 2)
        )
        inside = np.isfinite(low[rows]) & np.isfinite(high[rows])
        low, high = low[rows][inside], high[rows][inside]
        u = (values.to_numpy(float)[inside] - low) / (high - low)
        a, b, c, d = table[["a", "b", "c", "d"]].to_numpy(float)[rows][inside].T
        out[inside] = np.exp(a + u * (b + u * (c + u * d)))
    return out


def cell(block, one, two):
    """Evaluate an interaction rating-table block on ``(one, two)``, using the nearest grid node."""
    table = block.table
    if block.per is not None:
        # Per-unit slope interaction: blank numeric values use the average stated in ``block.note``.
        keys, number = (one, two) if table.columns[0] == one.name else (two, one)
        at = float(block.note.rpartition("read as ")[2]) if number.isna().any() else 0.0
        steps = (number.fillna(at).to_numpy(float) - block.centre) / block.per
        return table.Relativity.to_numpy(float)[key_rows(table.iloc[:, 0], keys)] ** steps
    if block.kind == "grid":
        rows, columns = (
            [
                LEVEL
                if pd.isna(value)
                else value  # Ordered parents key their axis on level names.
                if isinstance(value, str)
                else min(set(keys) - {LEVEL}, key=lambda key: abs(float(key) - float(value)))
                for value in values
            ]
            for keys, values in ((table.iloc[:, 0], one), (table.columns[1:], two))
        )
        cells = table.set_index(table.columns[0])
        return np.array([cells.loc[row, column] for row, column in zip(rows, columns)], dtype=float)
    columns = [LEVEL if pd.isna(value) else str(value) for value in two]
    rows = key_rows(table.iloc[:, 0], one)
    return np.array([table[column].iloc[row] for row, column in zip(rows, columns)], dtype=float)


def product(payload, X, parents=None):
    out = np.full(len(X), payload.base_relativity)
    for block in payload.main_effects:
        out *= factor(block, X[block.name])
    for block in payload.interactions:
        out *= cell(block, *(X[parent] for parent in parents[block.name]))
    return out


# Rating-table options and whether non-blank rows match ``predict()`` directly (exact banding
# produces one rating band per integer age).
FORMS = {
    "bands": ({}, False),
    "exact": ({"bin_strategy": "exact", "band_max_error": 1e-9}, True),
    "formula": ({"continuous_kind": "ppform"}, True),
}


@in_turn("kind, form, missing, centering", [*SHORT, "closed", "select"], FORMS, OPTION, CENTERING)
def test_base_times_factors_is_the_price_of_a_blank_row(kind, form, missing, centering):
    X, y, _ = book()
    terms = NUMBER[kind](missing=missing), sg.cat("area")
    fitted = model(*terms).fit_reml(X, y)
    options, as_fitted = FORMS[form]
    payload = fitted.rating_table_payload(X, y, centering=centering, impact_bins=(), **options)
    # Polynomial terms export as rating bands even when ``continuous_kind="ppform"`` is requested.
    every = as_fitted and (kind, form) != ("polynomial", "formula")
    rows = np.ones(len(X), dtype=bool) if every else X.age.isna().to_numpy()
    np.testing.assert_allclose(product(payload, X[rows]), fitted.predict(X)[rows], rtol=1e-8)
    table = payload.main_effects[0].table
    assert list(table.iloc[:, 0]).count(LEVEL) == 1 and table.iloc[-1, 0] == LEVEL
    if "Weight" in table and kind != "slope":
        weights = table.Weight.to_numpy(float)
        assert (weights[-1], weights.sum()) == (X.age.isna().sum(), len(X))


@in_turn("kind, missing, centering", ["factor", "curve", "free level", "line"], OPTION, CENTERING)
def test_base_times_factors_is_the_price_of_a_factors_blank_row(kind, missing, centering):
    X, y, rows = bands()
    fitted = model(FACTOR[kind](missing=missing), "age").fit_reml(X, y, **rows)
    payload = fitted.rating_table_payload(
        X, y, sample_weight=rows["sample_weight"], centering=centering
    )
    np.testing.assert_allclose(product(payload, X), fitted.predict(X), rtol=1e-9)
    table = payload.main_effects[0].table.set_index("region")
    assert table.Weight[LEVEL] == pytest.approx(rows["sample_weight"][X.region.isna()].sum())


PAIRS = (
    "curve by level",
    "ordered by level",
    "ordered surface",
    "slope along a curve",
    "slope by level",
)


@in_turn("kind, missing", PAIRS, OPTION)
def test_an_interactions_block_has_the_blank_rows_and_columns(kind, missing):
    """Exported interaction blocks reproduce ``predict`` on every row blank in either parent.

    Per-unit slope blocks omit a ``(missing)`` column because blank numeric values use the average.
    """
    X, y, rows = crossed_book()
    terms, parents = pair(kind, missing)
    fitted = model(*terms).fit(X, y, **rows)
    options = {**FORMS["exact"][0], "impact_bins": ()}
    payload = warned(lambda: fitted.rating_table_payload(X, y, **options))[0]
    names = {block.name: parents for block in payload.interactions}
    gap = X[parents].isna().any(axis=1)
    np.testing.assert_allclose(product(payload, X[gap], names), fitted.predict(X)[gap], rtol=1e-8)
    assert all(block.per is None or LEVEL not in block.table for block in payload.interactions)


@pytest.mark.parametrize("kind", ["slope", "factor", "curve"])
def test_tables_and_c_give_a_factors_blank_the_average_of_its_levels(kind, tmp_path):
    """The ``(missing)`` entries of a factor and its pair, and ``to_c()``, give ``predict()``'s price.

    If this fails, a rating engine prices a blank at the reference level's slope, cell or curve.
    """
    fitted, X, share = averaged_pair(kind, "A")
    blank = X[X.region.isna()]
    price = fitted.predict(blank)
    levels = [np.log(fitted.predict(blank.assign(region=level))) for level in share.index]
    np.testing.assert_allclose(np.log(price), share.to_numpy() @ levels, atol=1e-9)
    options = {**FORMS["exact"][0], "impact_bins": ()}
    payload = warned(lambda: fitted.rating_table_payload(X, np.ones(len(X)), **options))[0]
    (pair_name,) = fitted._interaction_order
    parents = {pair_name: fitted._interaction_specs[pair_name].parent_names}
    np.testing.assert_allclose(product(payload, blank, parents), price, rtol=1e-8)
    if kind == "curve" and CC is not None:
        text = fitted.to_c()
        np.testing.assert_allclose(_call(text, _arguments(text, blank), tmp_path), price, rtol=1e-9)


@pytest.mark.skipif(CC is None, reason="no C compiler (cc, gcc or clang) here")
def test_to_c_gives_a_spelling_grouped_with_the_blanks_their_average(tmp_path):
    """``to_c()`` scores a label grouped into ``(missing)`` at the share-weighted curve average.

    Otherwise the generated C code evaluates ``"UNK"`` on the base level's curve, 8% off here.
    """
    X, y, rows = crossed_book()
    X = X.assign(age=X.age.fillna(30.0), region=X.region.replace("C", "UNK"))
    groups = {"A": ["A"], "B": ["B"], "D": ["D"], LEVEL: ["UNK", LEVEL]}
    merged = sg.collapse_levels(X.region, groups=groups)
    age, region = sg.s("age", k=6), sg.cat("region", missing="average", grouping=merged)
    fitted = model(age, region, sg.interaction(age, region)).fit_reml(X, y, **rows)
    asked = X[X.region.isna() | (X.region == "UNK")][:80]
    text = fitted.to_c()
    price = _call(text, _arguments(text, asked), tmp_path)
    np.testing.assert_allclose(price, fitted.predict(asked), rtol=1e-9)
    share = pd.Series(rows["sample_weight"]).groupby(X.region.to_numpy()).sum()[["A", "B", "D"]]
    levels = [np.log(fitted.predict(asked.assign(region=level))) for level in share.index]
    np.testing.assert_allclose(np.log(price), share / share.sum() @ np.array(levels), atol=1e-9)


@MISSING
def test_a_factor_at_the_average_of_a_number_is_centred_on_its_levels(missing):
    """Mean-centred rating tables exclude an averaged ``(missing)`` row from the factor mean.

    Otherwise the extra ``(missing)`` row would shift the mean-centred relativities of real levels.
    """
    X, y, rows = crossed_book()
    fitted = model(*pair("slope by level", missing)[0]).fit(X, y, **rows)
    blocks = fitted.rating_table_payload(X, y, centering="mean", impact_bins=()).main_effects
    (region,) = (block.table.set_index("region") for block in blocks if block.name == "region")
    levels = region.drop(LEVEL) if missing == "average" else region
    assert np.log(levels.Relativity).mean() == pytest.approx(0.0, abs=1e-12)


def test_a_closed_curves_note_names_the_ages_without_rows_beside_blank_ones():
    """A closed spline's rating-table note still reports the unobserved age gap beside blank rows.

    Blank rows do not hide empty intervals wrapping across the period join.
    """
    X, y, _ = book()
    rows = ~(X.age > 70.0)
    fitted = model(NUMBER["closed"](missing="level"), sg.cat("area")).fit_reml(X[rows], y[rows])
    payload = fitted.rating_table_payload(X[rows], y[rows], n_bins=20, impact_bins=())
    assert "no row has age between 70 and 81" in payload.main_effects[0].note


@in_turn(
    "kind, strategy",
    ["curve by level", "slope along a curve", "both", "surface"],
    ["exact", "exposure_quantile"],
)
def test_the_bands_of_a_pair_are_those_of_the_rows_with_a_value(kind, strategy):
    """Interaction rating bands and discretisation tables exclude blank rows from every band.

    Otherwise blank rows would widen or distort the top rating band while blank pairs stay at 1.0.
    """
    X, y, _ = crossed_book()
    terms, _ = pair("curve by level" if kind == "both" else kind)
    if kind == "both":
        power = slope("power", missing="level")
        terms += [power, sg.interaction(terms[0], power)]
    fitted, seen = model(*terms).fit(X, y), X.age.notna()
    names, tables, prices = [*fitted._interaction_specs], [], []
    for rows in (slice(None), seen):
        some, given = (X[rows], y[rows]), {"n_bins": 6, "bin_strategy": strategy}
        impact = fitted.discretization_impact(*some, features=names, **given)
        blocks = fitted.rating_table_payload(*some, impact_bins=(), **given).interactions
        tables.append(
            [*(impact.interaction_tables[name] for name in names), *(b.table for b in blocks)]
        )
        prices.append(impact.predictions)
    for whole, some in zip(*tables, strict=True):
        pd.testing.assert_frame_equal(whole, some)
    np.testing.assert_allclose(prices[0][seen], prices[1], rtol=1e-12)
    # Rows where the interaction contributes 1.0 carry no banding error and match ``predict``.
    one = ~seen | (X.power.isna() & (kind in ("slope along a curve", "surface")))
    np.testing.assert_allclose(prices[0][one], fitted.predict(X[one]), rtol=1e-12)


def test_the_impact_of_banding_is_that_of_the_rows_with_a_value():
    """Main-effect discretisation impact tables exclude blank rows from every rating band.

    Otherwise NaN values would fall into the last band and inflate its observation count.
    """
    X, y, _ = book()
    fitted = model(NUMBER["cr"](missing="level"), sg.cat("area")).fit_reml(X, y)
    seen = X.age.notna().to_numpy()
    options = {"n_bins": 8, "bin_strategy": "uniform"}
    whole, some = (
        fitted.discretization_impact(X[rows], y[rows], **options) for rows in (slice(None), seen)
    )
    pd.testing.assert_frame_equal(whole.tables["age"], some.tables["age"])
    assert whole.tables["age"].n_obs.sum() == seen.sum()


@pytest.mark.parametrize(
    ("kind", "report"),
    [
        ("curve by level", "discretization_impact"),
        ("curve by level", "rating_table_payload"),
        ("curve by level", "spline_redundancy"),
        ("curve by level", "screen_interactions"),
        ("slope by level", "rating_table_payload"),
    ],
)
def test_a_report_on_a_column_without_a_value_names_the_column(kind, report):
    """Reports on a table where an opted-in column arrives all-blank raise the column-named refusal.

    Users see the failed-join message instead of a low-level NumPy empty-array error.
    """
    X, y, _ = crossed_book()
    terms, (column, _) = pair(kind)
    fitted = model(*terms[: 2 if report == "screen_interactions" else 3]).fit(X, y)
    rows = (X.assign(**{column: np.nan}), y)[: 1 if report == "spline_redundancy" else 2]
    with pytest.raises(ValueError, match=f"X column '{column}'.*did a join fail"):
        getattr(fitted, report)(*rows)


def test_the_workbook_names_the_blank_row_and_who_holds_its_level(tmp_path):
    X, y, _ = book()
    X["flag"] = np.where(X.age.isna(), "yes", "no")
    kinds = ("cr", "ppform"), ("closed", "ppform"), ("cr", "binned"), ("line", "binned")
    for kind, continuous in kinds:
        terms = NUMBER[kind](missing="level"), sg.cat("flag")
        fitted = model(*terms).fit_reml(X, y)
        path = tmp_path / f"{kind}_{continuous}.xlsx"
        fitted.export_rating_tables(path, X, y, continuous_kind=continuous, impact_bins=())
        sheet = openpyxl.load_workbook(path).worksheets[0]
        cells = [str(cell.value) for row in sheet.iter_rows() for cell in row if cell.value]
        assert cells.count(LEVEL) == 1
        (note,) = (text for text in cells if "level is in 'flag'" in text)
        # The holder note appends without overwriting the block's evaluation instruction.
        assert {"ppform": "Evaluate this block", "binned": ""}[continuous] in note
        assert kind != "line" or "Interpolate linearly" in note


def test_the_workbooks_summary_says_which_rows_are_a_free_level():
    X, y, _ = book()
    rng = np.random.default_rng(9)
    X["age"] = np.where(X.age.isna(), np.nan, rng.integers(18, 81, len(X)))
    y = rng.poisson(np.where(X.age.isna(), 1.0, 0.4)).astype(float)
    for kind in ("select", "polynomial"):
        fitted = model(NUMBER[kind](missing="level"), sg.cat("area")).fit_reml(X, y)
        payload = fitted.rating_table_payload(X, y, impact_bins=())
        (row,) = (row for row in payload.summary.terms if row.term == f"age[{LEVEL}]")
        assert (row.kind, row.active) == ("free level", True)
    # Blank rows read at the average emit no "free level" summary row.
    X, y, _ = bands()
    fitted = model(FACTOR["curve"](missing="average")).fit_reml(X, y)
    payload = fitted.rating_table_payload(X, y, impact_bins=())
    assert {row.kind for row in payload.summary.terms} >= {"smooth"}
    assert not any("free" in row.kind for row in payload.summary.terms)


@pytest.mark.parametrize(
    ("kind", "lss", "unit"),
    [("polynomial", False, "s"), ("line", False, "us"), ("slope", True, "ns")],
)
def test_dates_with_blanks_are_priced_and_reported_as_their_seconds(kind, lss, unit):
    X, y, _ = book(600)
    dates = pd.to_datetime(X.age, unit="s").dt.as_unit(unit)
    found = []
    for data in (X, X.assign(age=dates)):
        terms = NUMBER[kind](missing="level"), sg.cat("area")
        fitted = (counts if lss else model)(*terms).fit_reml(data, y)
        if lss:
            tables = fitted.rating_table_payload(data).parameters[0]
            report = fitted.summary()[["estimate", "se"]]
        else:
            tables = fitted.rating_table_payload(data, y)
            report = fitted.screen_interactions(data, y)
        found.append((fitted.predict(data), tables.main_effects[0].table, report))
    np.testing.assert_allclose(found[1][0], found[0][0], rtol=1e-12)
    for table, hand in zip(found[1][1:], found[0][1:]):
        pd.testing.assert_frame_equal(table, hand)


@in_turn("kind, missing", ["cr", "points", "slope", "factor", "pair", "pair"], OPTION)
def test_the_tables_of_every_parameter_price_a_blank_row(kind, missing):
    X, _, _ = book()
    y, family = severity(X), GammaLS()
    X["region"] = pd.Series(np.random.default_rng(3).choice(list("123"), len(X)), dtype=object)
    X.loc[::7, "region"], X.loc[::5, "area"] = None, None
    declare = NUMBER.get(kind) or FACTOR["factor"]
    terms = [declare(missing=missing), sg.cat("area", missing=missing)]
    terms += [sg.interaction(*terms)] * (kind == "pair")
    fitted = sg.SuperLSS(family, family.mean(*terms), family.scale(*terms)).fit_reml(X, y)
    payload, prices = fitted.rating_table_payload(X), fitted.predict_parameters(X)
    assert {table.parameter for table in payload.parameters} == {"mean", "scale"}
    for table in payload.parameters:
        price = prices[table.parameter]
        expected = 1.0 / price if table.rule == "reciprocal" else price
        parents = {"region:area": ["region", "area"]}
        np.testing.assert_allclose(product(table, X, parents), expected, rtol=1e-9)
        if kind == "cr":
            weights = table.main_effects[0].table.Weight
            assert (weights.iloc[-1], weights.sum()) == (X.age.isna().sum(), len(X))


def test_base_times_factors_under_frequency_weights_and_after_a_repair():
    X, y, rows = book()
    weight, gap = np.ceil(rows["sample_weight"]), X.age.isna().to_numpy()
    rule = sg.Constraint.postfit.increasing
    fitted = model(NUMBER["ps"](missing="level", constraint=rule), sg.cat("area"))
    fitted.fit_reml(X, y, sample_weight=weight).apply_shape_postfit(X, sample_weight=weight)
    payload = fitted.rating_table_payload(X, y, sample_weight=weight, impact_bins=())
    np.testing.assert_allclose(product(payload, X[gap]), fitted.predict(X)[gap], rtol=1e-10)
    weights = payload.main_effects[0].table.Weight.to_numpy(float)
    assert (weights[-1], weights.sum()) == (weight[gap].sum(), weight.sum())
