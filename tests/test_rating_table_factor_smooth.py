"""Rating-table export for FactorSmooth terms: band-by-level grids with a trailing unlisted-level column."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

import superglm as sg
from superglm.export.rating_tables import ANY_OTHER

NEW = "D"


@pytest.fixture(scope="module")
def book():
    """Return a synthetic book with whole ages and decimal density; fits hold out region D."""
    rng = np.random.default_rng(1112)
    n = 4_000
    X = pd.DataFrame(
        {
            "age": rng.integers(18, 48, n).astype(float),
            "density": rng.normal(4.0, 1.5, n),
            "region": rng.choice(list("ABCD"), n),
        }
    )
    tilt = X.region.map({"A": 0.0, "B": 0.03, "C": -0.03, NEW: 0.0})
    eta = -0.2 + 0.3 * np.sin(X.age / 6) + tilt * (X.age - 33) + 0.1 * X.density
    return X, rng.poisson(np.exp(eta)).astype(float)


def _fit(book, column, *, main=True, family="poisson", **options):
    X, y = book
    seen = X.region != NEW
    curves = sg.interaction(sg.FactorSmooth(column, group="region", k=5, **options))
    terms = [sg.s(column, k=6), curves] if main else [curves]
    return sg.SuperGLM(family=family, terms=terms).fit_reml(X[seen], y[seen])


@pytest.fixture(scope="module")
def by_age(book):
    return _fit(book, "age")


def _rate(payload, X, column):
    """Rate ``X`` from payload blocks, sending any unlisted region to ``ANY_OTHER``."""
    rated = np.full(len(X), payload.base_relativity)
    for block in (*payload.main_effects, *payload.interactions):
        bands = [str(key) for key in block.table.iloc[:, 0] if key != "(missing)"]
        lower = [float(key.strip("[").split(",")[0]) for key in bands]
        band = np.maximum(np.searchsorted(lower, X[column], side="right") - 1, 0)
        read = ["Relativity"] * len(X)
        if block in payload.interactions:
            read = [r if r in block.table.columns else ANY_OTHER for r in X.region]
        rated *= block.table.to_numpy()[band, block.table.columns.get_indexer(read)].astype(float)
    return rated


@pytest.mark.parametrize(
    "options",
    [{}, {"main": False}, {"basis": "sz"}],
    ids=["beside a main curve", "alone", "sum to zero"],
)
def test_every_whole_age_of_every_region_reads_its_own_prediction(book, by_age, options):
    """A whole-number factor-smooth grid would disagree with predict() on fitted or unseen regions."""
    X, y = book
    model = _fit(book, "age", **options) if options else by_age
    payload = model.rating_table_payload(X, y, impact_bins=())

    grid = payload.interactions[0]
    assert len(grid.table) == 30
    assert list(grid.table.columns) == ["age", "A", "B", "C", ANY_OTHER]
    np.testing.assert_allclose(_rate(payload, X, "age"), model.predict(X), rtol=1e-12)


@pytest.mark.filterwarnings("ignore::superglm.SeparationWarning")
@pytest.mark.parametrize("family", ["poisson", sg.families.tweedie(p=1.5)], ids=["counts", "cost"])
def test_a_small_region_and_one_whose_rows_stop_early_read_their_own_predictions(book, family):
    """Exported rating tables would disagree with ``predict()`` for curveless small groups, truncated ranges, or unseen regions."""
    X, y = book[0].copy(), book[1].copy()
    X.loc[X.region == "C", "age"] = X.age.clip(upper=35.0)
    X.loc[:59, "region"], y[:60] = "none", 0.0
    X.loc[60:119, "region"], X.loc[60:119, "age"] = "one", 30.0
    model = _fit((X, y), "age", family=family, basis="sz")
    payload = model.rating_table_payload(X, y, impact_bins=())
    grid = pd.MultiIndex.from_product(
        [np.unique(X.age), ["A", "B", "C", "none", "one", "new"]], names=["age", "region"]
    ).to_frame(index=False)
    np.testing.assert_allclose(_rate(payload, grid, "age"), model.predict(grid), rtol=1e-12)


@pytest.mark.parametrize("column, header", [("age", "age"), (2, "2 (axis 1)")])
def test_a_whole_number_level_is_found_by_its_value(book, tmp_path, column, header):
    """A value-based loader would miss integer factor-smooth headings or hit a column-name collision."""
    # Second case also checks an integer column name colliding with a fitted level value.
    X, y = book
    X = X.rename(columns={"age": column})
    X["region"] = X.region.map({"A": 2, "B": 9, "C": 10, NEW: 99})
    model = _fit((X, y), column)
    payload = model.rating_table_payload(X, y, impact_bins=())
    np.testing.assert_allclose(_rate(payload, X, column), model.predict(X), rtol=1e-12)

    path = model.export_rating_tables(tmp_path / "t.xlsx", X, y, impact_bins=())
    rows = load_workbook(path)["Rating Tables"].iter_rows(max_col=6, values_only=True)
    assert (header, 2, 9, 10, 99, ANY_OTHER) in rows


@pytest.mark.parametrize("missing", ["level", "average"])
def test_a_blank_that_predict_refuses_has_no_row_beside_a_main_curve_that_takes_blanks(
    book, missing
):
    """A factor-smooth grid would falsely supply a (missing) entry when predict() refuses blanks."""
    X, y = book
    curves = sg.interaction(sg.FactorSmooth("age", group="region", k=5))
    model = sg.SuperGLM(family="poisson", terms=[sg.s("age", k=6, missing=missing), curves])
    model.fit_reml(X, y)
    with pytest.raises(ValueError, match="'age:region:fs'"):
        model.predict(X.assign(age=X.age.mask(X.index == 0)))

    payload = model.rating_table_payload(X, y, impact_bins=())
    np.testing.assert_allclose(_rate(payload, X, "age"), model.predict(X), rtol=1e-12)
    main, grid = payload.main_effects[0].table, payload.interactions[0].table
    assert main["age"].iloc[-1] == "(missing)"
    assert "(missing)" not in {*grid["age"], *grid.columns}


@pytest.mark.parametrize(
    "main",
    [
        sg.OrderedCategorical(order=list(range(24)), basis=sg.Spline(k=6)),
        sg.Spline(k=6, period=24),
    ],
    ids=["ordered factor", "closed curve"],
)
def test_the_grid_reads_its_column_as_the_data_hold_it_whatever_the_main_effect_does(book, main):
    """A factor-smooth grid would adopt an ordered or closed main effect's axis transform instead of raw values."""
    # OrderedCategorical maps hours to scores and closed Spline wraps 0 to 24; FactorSmooth reads raw hours.
    X = book[0].assign(hour=np.arange(len(book[0])) % 24)
    y = np.random.default_rng(5).poisson(np.exp((X.region == "B") * (X.hour - 12) / 12))
    seen = X.region != NEW
    curves = sg.FactorSmooth("hour", group="region", k=5)
    model = sg.SuperGLM(family="poisson", features={"hour": main}, interactions=[curves])
    payload = model.fit_reml(X[seen], y[seen]).rating_table_payload(X, y, impact_bins=(24,))

    np.testing.assert_allclose(_rate(payload, X, "hour"), model.predict(X), rtol=1e-12)
    sheet = payload.discretization_impact.set_index("feature")
    assert sheet.loc["hour:region:fs", "max_abs_prediction_change_pct"].max() < 1e-9


@pytest.mark.pins_behaviour
def test_the_impact_sheet_measures_the_grid_of_a_decimal_column(book):
    """The impact sheet would omit or mismeasure the binning error of a decimal-column factor smooth."""
    X, y = book
    model = _fit(book, "density")
    payload = model.rating_table_payload(X, y, n_bins=12, impact_bins=(12,))

    change = 100 * np.abs(_rate(payload, X, "density") / model.predict(X) - 1)
    sheet = payload.discretization_impact.set_index("feature").loc["density:region:fs"]
    assert sheet["actual_bins"] == len(payload.interactions[0].table) * 3
    assert sheet["max_abs_prediction_change_pct"] == pytest.approx(change.max(), rel=1e-9)
    assert (
        change.max() > 1
    )  # Confirm the approximation error is non-trivial so the impact metric is genuinely exercised.


def test_a_factor_smooth_that_refuses_a_new_level_has_no_column_for_one(book):
    """An unseen='error' factor-smooth grid would still emit an unlisted-level column that predict() refuses."""
    X, y = book
    seen = X.region != NEW
    model = _fit(book, "age", unseen="error")
    grid = model.rating_table_payload(X[seen], y[seen], impact_bins=()).interactions[0]
    assert list(grid.table.columns) == ["age", "A", "B", "C"]
    assert "unseen='error'" in grid.note


def test_bands_placed_by_the_errors_of_the_curves_are_refused_for_a_factor_smooth(book, by_age):
    """Requesting bin_strategy='exact' with a factor smooth would fail unclearly instead of naming the term."""
    (X, y), model = book, by_age
    with pytest.raises(ValueError, match="age:region:fs"):
        model.rating_table_payload(X, y, bin_strategy="exact")
    with pytest.raises(ValueError, match="age:region:fs"):
        model.discretization_impact(X, y, bin_strategy="exact", features=["age:region:fs"])


@pytest.mark.pins_behaviour
@pytest.mark.usefixtures("amounts_keep_every_curve")
def test_a_sum_to_zero_smooth_is_refused_only_while_the_data_leave_a_level_open(book):
    """Export or impact would emit wrong curves for unidentified sz levels, or fail after select=True identifies them.

    Pins export refusal when a thin level's line stays free (as in legacy saves or when fewer
    than two levels keep a curve).
    """
    # predict() substitutes another curve for unidentified sz levels, so a per-level column would be wrong.
    X, y = book[0].copy(), book[1] + 1.0
    X.loc[:59, "region"], X.loc[:59, "age"] = "thin", 30.0
    model = _fit((X, y), "age", family="gamma", basis="sz")
    named, spec = "'age:region:sz' levels 'thin'", model._interaction_specs["age:region:sz"]
    for error, call in (
        (NotImplementedError, lambda: model.rating_table_payload(X, y)),
        (ValueError, lambda: model.discretization_impact(X, y, features=["age:region:sz"])),
    ):
        with pytest.raises(error, match=named):
            call()
        # Simulate an older saved model without recorded level metadata; preflight records them first.
        del spec._unidentified_levels, spec._free_directions, spec._group_left_out
        with pytest.raises(error, match=named):
            call()

    model = _fit((X, y), "age", family="gamma", basis="sz", select=True)
    payload = model.rating_table_payload(X, y, impact_bins=())
    np.testing.assert_allclose(_rate(payload, X, "age"), model.predict(X), rtol=1e-12)


def test_levels_of_one_text_are_refused_as_a_reader_of_text_cannot_tell_them_apart(book):
    """Exporting levels such as 1 and '1' would leave text-comparing readers unable to distinguish columns."""
    X = book[0].assign(region=np.resize(np.array([1, "1", "A"], dtype=object), len(book[0])))
    model = _fit((X, book[1]), "age", levels=[1, "1", "A"])
    with pytest.raises(ValueError, match=r"levels of 'region' share the text \['1'\]"):
        model.rating_table_payload(X, book[1])


def test_a_level_with_the_last_columns_name_is_refused_as_one_name_would_have_two_curves(book):
    """Exporting a fitted level literally named '(any other level)' would write duplicate columns."""
    X = book[0].replace({"region": {"A": ANY_OTHER}})
    model = _fit((X, book[1]), "age")
    # Checked on the model before validating X/y length, so a truncated y still raises this error first.
    with pytest.raises(ValueError, match=r"'age:region:fs' .* a level '\(any other level\)'"):
        model.rating_table_payload(X, book[1][:1])
