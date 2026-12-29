import math
import re
import warnings
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries

import superglm as sg
from superglm import (
    Categorical,
    Constraint,
    FactorSmooth,
    LambdaPolicy,
    Numeric,
    OrderedCategorical,
    Polynomial,
    RandomEffect,
    Spline,
    SuperGLM,
    export_rating_tables,
    families,
)
from superglm.editor import EditorSession
from superglm.export.excel import (
    _BASE_RELATIVITY_NUMBER_FORMAT,
    _MAIN_EFFECT_HEADER_ROW,
    _MAIN_EFFECT_NOTE_ROW,
    _MAIN_EFFECT_TITLE_ROW,
    _PIECEWISE_NUMBER_FORMAT,
    _PPFORM_NUMBER_FORMAT,
    _main_effect_start_columns,
    write_rating_table_workbook,
)
from superglm.export.rating_tables import (
    _PPFORM_COLUMNS,
    OffsetRelationError,
    RatingTablePayload,
    _require_usable_relativities_export,
    build_rating_table_payload,
)
from superglm.export.summary import (
    SummaryExportPayload,
    SummaryOverviewRow,
    SummaryTermRow,
    build_summary_export_payload,
)
from superglm.profiling._scalar import Interval
from tests._fitted_once import fitted_once

EXPECTED_SUMMARY_TERM_HEADERS = [
    "Term",
    "Group",
    "Kind",
    "Estimate",
    "Std Error",
    "Statistic",
    "Statistic Type",
    "P Value",
    "CI Lower",
    "CI Upper",
    "EDF",
    "Lambda",
    "Active",
    "Significance",
    "Warning",
]


@fitted_once
def _fit_export_model():
    rng = np.random.default_rng(123)
    n = 300
    X = pd.DataFrame(
        {
            "age": rng.uniform(18, 80, n),
            "region": rng.choice(["A", "B", "C"], n),
            "score": rng.normal(0.0, 1.0, n),
        }
    )
    eta = -1.0 + 0.15 * np.sin(X["age"].to_numpy() / 8.0) + 0.2 * (X["region"] == "B")
    eta = eta + 0.05 * X["score"].to_numpy()
    y = rng.poisson(np.exp(eta)).astype(float)
    w = rng.uniform(0.5, 2.0, n)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={
            "age": Spline(n_knots=8),
            "region": Categorical(base="first"),
            "score": Numeric(),
        },
    )
    model.fit(X, y, sample_weight=w)
    return model, X, y, w


@fitted_once
def _fit_offset_export_model(distinct_terms: int = 2):
    rng = np.random.default_rng(987)
    n = 240
    if distinct_terms == 2:
        term = np.resize(np.array([12.0, 36.0]), n)
    else:
        term = np.linspace(12.0, 48.0, n)
    X = pd.DataFrame({"region": rng.choice(["A", "B"], n)})
    offset = np.log(term / 12.0)
    exposure = rng.uniform(0.5, 2.0, n)
    eta = -1.4 + 0.25 * (X["region"].to_numpy() == "B") + offset
    y = rng.poisson(np.exp(eta)).astype(float)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"region": Categorical(base="first")},
    )
    model.fit(X, y, sample_weight=exposure, offset=offset)
    return model, X, y, exposure


@fitted_once
def _fit_term_offset_export_model(distinct_terms: int = 2, *, retain_fit_state: bool = True):
    rng = np.random.default_rng(988)
    n = 240
    if distinct_terms == 2:
        term = np.resize(np.array([12.0, 36.0]), n)
    else:
        term = np.linspace(12.0, 48.0, n)
    X = pd.DataFrame({"region": rng.choice(["A", "B"], n)})
    offset = np.log(term / 12.0)
    exposure = rng.uniform(0.5, 2.0, n)
    eta = -1.35 + 0.2 * (X["region"].to_numpy() == "B") + offset
    y = rng.poisson(np.exp(eta)).astype(float)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        retain_fit_state=retain_fit_state,
        features={"region": Categorical(base="first")},
    )
    model.fit(X, y, sample_weight=exposure, offset=offset)
    return model, X, y, exposure, term, offset


def _overview_values(payload: SummaryExportPayload) -> dict[tuple[str, str], object]:
    return {(row.section, row.metric): row.value for row in payload.overview}


def _workbook_payload(summary: SummaryExportPayload) -> RatingTablePayload:
    return RatingTablePayload(
        base_relativity=1.0,
        selected_n_bins=20,
        main_effects=[],
        interactions=[],
        discretization_impact=pd.DataFrame({"n_bins": [20]}),
        summary=summary,
    )


def _write_workbook(payload: RatingTablePayload, target) -> None:
    write_rating_table_workbook(
        payload,
        target,
        sheet_name="Rating Tables",
        summary_sheet_name="Model Summary",
        impact_sheet_name="Discretization Impact",
    )


def _table_records(ws, table_name: str) -> list[dict[str, object]]:
    min_col, min_row, max_col, max_row = range_boundaries(ws.tables[table_name].ref)
    headers = [ws.cell(row=min_row, column=column).value for column in range(min_col, max_col + 1)]
    return [
        {
            header: ws.cell(row=row, column=column).value
            for header, column in zip(headers, range(min_col, max_col + 1), strict=True)
        }
        for row in range(min_row + 1, max_row + 1)
    ]


def _to_polars(frame: pd.DataFrame) -> pl.DataFrame:
    return pl.DataFrame({name: frame[name].to_numpy() for name in frame.columns})


def _assert_rating_payload_equal(
    actual: RatingTablePayload,
    expected: RatingTablePayload,
) -> None:
    assert actual.base_relativity == pytest.approx(expected.base_relativity)
    assert actual.selected_n_bins == expected.selected_n_bins
    assert [(block.name, block.kind) for block in actual.main_effects] == [
        (block.name, block.kind) for block in expected.main_effects
    ]
    for actual_block, expected_block in zip(
        actual.main_effects,
        expected.main_effects,
        strict=True,
    ):
        pd.testing.assert_frame_equal(actual_block.table, expected_block.table)
    assert [block.name for block in actual.interactions] == [
        block.name for block in expected.interactions
    ]
    for actual_block, expected_block in zip(
        actual.interactions,
        expected.interactions,
        strict=True,
    ):
        pd.testing.assert_frame_equal(actual_block.table, expected_block.table)
    pd.testing.assert_frame_equal(actual.discretization_impact, expected.discretization_impact)
    assert actual.summary == expected.summary


def _workbook_values(path) -> dict[str, list[tuple[object, ...]]]:
    workbook = load_workbook(path, data_only=True)
    return {
        sheet_name: [tuple(cell.value for cell in row) for row in workbook[sheet_name].iter_rows()]
        for sheet_name in workbook.sheetnames
    }


@fitted_once
def _fit_ordered_export_model():
    rng = np.random.default_rng(20260712)
    levels = [f"L{i}" for i in range(7)]
    codes = np.tile(np.arange(len(levels)), 80)
    rng.shuffle(codes)
    X = pd.DataFrame({"band": np.asarray(levels, dtype=object)[codes]})
    x_numeric = codes / (len(levels) - 1)
    weights = rng.uniform(0.6, 1.8, len(codes))
    eta = -0.8 + 0.9 * x_numeric + 0.15 * np.sin(2.0 * np.pi * x_numeric)
    y = rng.poisson(np.exp(eta) * weights).astype(float)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={
            "band": OrderedCategorical(
                order=levels,
                base="first",
                basis=Spline(kind="ps", k=7),
            )
        },
    )
    model.fit(X, y, sample_weight=weights)
    return model, levels


@fitted_once
def _fit_selected_away_export_model():
    n = 160
    X = pd.DataFrame(
        {
            "x": np.linspace(-1.0, 1.0, n),
            "cat": np.resize(np.array(["A", "B", "C", "D"], dtype=object), n),
        }
    )
    y = np.ones(n)
    model = SuperGLM(
        family="poisson",
        selection_penalty=10.0,
        features={"x": Numeric(), "cat": Categorical(base="first")},
    )
    model.fit(X, y)
    return model


@fitted_once
def _fit_polynomial_categorical_export_model():
    rng = np.random.default_rng(20260713)
    n = 240
    x = rng.uniform(-1.0, 1.0, n)
    cat = rng.choice(["A", "B", "C"], n)
    y = rng.poisson(np.exp(0.2 + 0.3 * x + 0.15 * (cat == "B"))).astype(float)
    X = pd.DataFrame({"x": x, "cat": cat})
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"x": Polynomial(degree=2), "cat": Categorical(base="first")},
        interactions=[("x", "cat")],
    )
    model.fit(X, y)
    return model


@fitted_once
def _fit_large_polynomial_interaction_export_model():
    rng = np.random.default_rng(20260714)
    n = 240
    a = rng.uniform(-1.0, 1.0, n)
    b = rng.uniform(-1.0, 1.0, n)
    y = rng.poisson(np.exp(0.2 + 0.25 * a - 0.15 * b + 0.1 * a * b)).astype(float)
    X = pd.DataFrame({"a": a, "b": b})
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"a": Polynomial(degree=2), "b": Polynomial(degree=3)},
        interactions=[("a", "b")],
    )
    model.fit(X, y)
    return model


def test_summary_export_preserves_typed_overview_and_intercept_inference():
    model, _, _, _ = _fit_export_model()

    payload = build_summary_export_payload(model)
    overview = _overview_values(payload)
    intercept = next(row for row in payload.terms if row.term == "Intercept")

    assert overview[("Model", "Method")] == "MLE"
    assert isinstance(overview[("Fit", "Observations")], int)
    assert isinstance(overview[("Fit", "Effective DF")], float)
    assert isinstance(overview[("Fit", "Converged")], bool)
    assert isinstance(overview[("Fit", "Iterations")], int)
    assert isinstance(overview[("Information Criteria", "AIC")], float)
    assert intercept.kind == "coefficient"
    assert isinstance(intercept.estimate, float)
    assert isinstance(intercept.p_value, float)
    assert intercept.statistic_type == "z"
    assert intercept.active is True


def test_summary_export_maps_spline_to_one_global_wood_test():
    model, _, _, _ = _fit_export_model()

    payload = build_summary_export_payload(model)
    age_rows = [row for row in payload.terms if row.group == "age"]
    smooth = next(row for row in age_rows if row.kind == "smooth")

    assert len([row for row in age_rows if row.kind == "smooth"]) == 1
    assert smooth.estimate is None
    assert smooth.std_error is None
    assert smooth.ci_lower is None
    assert smooth.ci_upper is None
    assert isinstance(smooth.statistic, float)
    assert smooth.statistic_type == "chi2"
    assert isinstance(smooth.p_value, float)
    assert isinstance(smooth.edf, float)
    assert isinstance(smooth.smoothing_lambda, float)
    assert smooth.active is True
    assert "Wood (2013)" in "\n".join(payload.notes)


@pytest.mark.parametrize("structured_kind", ["random_effect", "factor_smooth"])
def test_summary_export_does_not_label_structured_metadata_as_wald_test(
    structured_kind: str,
):
    rng = np.random.default_rng(20260726)
    n_levels = 8
    repeats = 10
    codes = np.repeat(np.arange(n_levels), repeats)
    groups = np.array([f"g{code}" for code in codes], dtype=object)
    x = np.tile(np.linspace(0.0, 1.0, repeats), n_levels)
    X = pd.DataFrame({"x": x, "group": groups})
    y = np.sin(3.0 * x) + 0.2 * codes + rng.normal(scale=0.05, size=len(x))
    if structured_kind == "random_effect":
        model = SuperGLM(
            family="gaussian",
            features={
                "group": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0)),
            },
            selection_penalty=0.0,
            direct_solve="structured",
        ).fit_reml(X, y)
        term_name = "group"
    else:
        policies = {
            "wiggle": LambdaPolicy.fixed(1.0),
            "null_0": LambdaPolicy.fixed(1.0),
            "null_1": LambdaPolicy.fixed(1.0),
        }
        model = SuperGLM(
            family="gaussian",
            interactions=[
                FactorSmooth("x", group="group", k=5, lambda_policy=policies),
            ],
            selection_penalty=0.0,
            direct_solve="structured",
        ).fit_reml(X, y)
        term_name = "x:group:fs"

    payload = build_summary_export_payload(model)
    row = next(item for item in payload.terms if item.term == term_name)
    notes = "\n".join(payload.notes)

    assert row.kind == "group"
    assert row.estimate is None
    assert row.std_error is None
    assert row.statistic is None
    assert row.statistic_type == ""
    assert row.p_value is None
    assert "Group chi-square p-values are Wald approximations" not in notes


def test_only_a_smooth_with_a_level_left_open_stops_the_export_and_before_impact(monkeypatch):
    """Export would either run wasted impact work or wrongly blame valid random-effect and fs terms."""
    rng = np.random.default_rng(32)
    n = 180
    X = pd.DataFrame(
        {
            "x": rng.uniform(-1.0, 1.0, n),
            "z": rng.uniform(-1.0, 1.0, n),
            "group": np.array([f"g-{index % 5}" for index in range(n)], dtype=object),
            "broker": np.array([f"b-{index % 9}" for index in range(n)], dtype=object),
        }
    )
    # Zero-weight level has no data-identified curve.
    weight = (X["group"] != "g-4").to_numpy(dtype=float)
    y = 0.5 + 0.3 * X["x"].to_numpy() + rng.normal(scale=0.15, size=n)
    policy = LambdaPolicy.fixed(1.0)
    model = SuperGLM(
        family="gaussian",
        features={
            "x": Spline(k=6, lambda_policy=policy),
            "broker": RandomEffect(lambda_policy=policy),
        },
        interactions=[
            FactorSmooth("x", group="group", basis="sz", k=5, select=True),
            FactorSmooth("z", group="group", basis="fs", k=5, lambda_policy=policy),
        ],
        selection_penalty=0.0,
        direct_solve="gram",
    ).fit_reml(X, y, sample_weight=weight)

    monkeypatch.setattr(
        model,
        "discretization_impact",
        lambda *_args, **_kwargs: pytest.fail("impact analysis ran before export preflight"),
    )
    with pytest.raises(NotImplementedError) as exc_info:
        build_rating_table_payload(model, X, y)
    message = str(exc_info.value)
    assert "'x:group:sz' levels 'g-4'." in message and "basis='fs'" in message
    assert "broker" not in message and "z:group:fs" not in message


def test_summary_export_keeps_ordered_level_estimates_but_only_one_global_p_value():
    model, levels = _fit_ordered_export_model()

    payload = build_summary_export_payload(model)
    rows = [row for row in payload.terms if row.group == "band"]
    smooth_rows = [row for row in rows if row.kind == "smooth"]
    level_rows = [row for row in rows if row.kind == "level"]

    assert len(smooth_rows) == 1
    assert isinstance(smooth_rows[0].p_value, float)
    assert len(level_rows) == len(levels)
    assert [row.term for row in level_rows] == [f"band[{level}]" for level in levels]
    for row in level_rows:
        assert isinstance(row.estimate, float)
        assert isinstance(row.std_error, float)
        assert isinstance(row.ci_lower, float)
        assert isinstance(row.ci_upper, float)
        assert row.statistic is None
        assert row.statistic_type == ""
        assert row.p_value is None
        assert row.significance == ""


@pytest.mark.pins_behaviour
def test_summary_export_keeps_distribution_profile_values_typed():
    """Pins that summary export writes negative binomial size, Tweedie power, their intervals and
    Tweedie dispersion as numbers, marks both intervals ``"available"``, and omits method rows.
    For Tweedie, it reads the cached interval without computing a profile interval.
    """
    model, _, _, _ = _fit_export_model()

    def unexpected_tweedie_ci(*args, **kwargs):
        raise AssertionError("summary export must not evaluate a Tweedie profile CI")

    model._nb_profile_result = SimpleNamespace(
        theta_hat=np.float64(2.75),
        nll=10.0,
        # Reports read the interval through the quiet accessor, and its caution.
        _interval=lambda alpha: Interval(np.float64(2.0), np.float64(3.5), False, False),
        _caution=None,
        _ci_cautions={},
        _refits=None,
    )
    model._tweedie_profile_result = SimpleNamespace(
        p_hat=np.float64(1.55),
        phi_hat=np.float64(0.8),
        nll=11.0,
        _ci_cache={0.05: Interval(np.float64(1.4), np.float64(1.7), False, False)},
        ci=unexpected_tweedie_ci,
        interval=unexpected_tweedie_ci,
    )
    model._summary_cache = None

    overview = _overview_values(build_summary_export_payload(model))

    assert overview[("Distribution Profile", "NB2 Theta")] == 2.75
    assert overview[("Distribution Profile", "NB2 Theta CI Lower")] == 2.0
    assert overview[("Distribution Profile", "NB2 Theta CI Upper")] == 3.5
    assert overview[("Distribution Profile", "NB2 Theta CI Status")] == "available"
    assert overview[("Distribution Profile", "Tweedie p")] == 1.55
    assert overview[("Distribution Profile", "Tweedie p CI Lower")] == 1.4
    assert overview[("Distribution Profile", "Tweedie p CI Upper")] == 1.7
    assert overview[("Distribution Profile", "Tweedie p CI Status")] == "available"
    assert overview[("Distribution Profile", "Tweedie phi")] == 0.8
    profile_metrics = {metric for section, metric in overview if section == "Distribution Profile"}
    assert not any(metric.endswith("Method") for metric in profile_metrics)


def test_summary_export_marks_a_censored_profile_ci():
    model, _, _, _ = _fit_export_model()

    def unexpected_ci(*args, **kwargs):
        raise AssertionError("summary export must not evaluate a Tweedie profile CI")

    model._tweedie_profile_result = SimpleNamespace(
        p_hat=np.float64(1.6),
        phi_hat=np.float64(0.8),
        nll=11.0,
        _ci_cache={0.05: Interval(1.6, 1.7, True, False)},
        ci=unexpected_ci,
        interval=unexpected_ci,
    )
    model._summary_cache = None

    overview = _overview_values(build_summary_export_payload(model))

    assert overview[("Distribution Profile", "Tweedie p CI Lower")] == 1.6
    assert overview[("Distribution Profile", "Tweedie p CI Upper")] == 1.7
    assert overview[("Distribution Profile", "Tweedie p CI Status")] == "censored"


def test_summary_export_marks_uncached_mle_profile_ci_not_computed():
    model, _, _, _ = _fit_export_model()

    def unexpected_ci(*args, **kwargs):
        raise AssertionError("summary export must not evaluate a Tweedie profile CI")

    model._tweedie_profile_result = SimpleNamespace(
        p_hat=np.float64(1.55),
        phi_hat=np.float64(0.8),
        nll=11.0,
        _ci_cache={},
        ci=unexpected_ci,
        interval=unexpected_ci,
    )
    model._summary_cache = None

    overview = _overview_values(build_summary_export_payload(model))

    assert overview[("Distribution Profile", "Tweedie p CI Lower")] is None
    assert overview[("Distribution Profile", "Tweedie p CI Upper")] is None
    assert overview[("Distribution Profile", "Tweedie p CI Status")] == "not computed"


def test_summary_export_preserves_stale_and_fixed_offset_editor_caveats():
    model, _, _, _ = _fit_export_model()
    model._editor_inference_stale = True
    model._editor_edits = {"terms": ["score"]}
    model._editor_offset = {"terms": ["region"]}
    model._summary_cache = None

    notes = "\n".join(build_summary_export_payload(model).notes)

    assert "suppressed" in notes
    assert "Edited terms: score" in notes
    assert "conditional on those fixed offsets" in notes
    assert "Offset terms: region" in notes


def test_summary_export_marks_selected_away_parametric_and_level_rows_inactive():
    model = _fit_selected_away_export_model()
    assert tuple(model.result.rank_info.selected_group_names) == ()

    payload = build_summary_export_payload(model)

    intercept = next(row for row in payload.terms if row.term == "Intercept")
    selected_away = [row for row in payload.terms if row.term != "Intercept"]

    assert intercept.active is True
    assert {row.kind for row in selected_away} == {"coefficient", "level"}
    assert all(row.estimate == 0.0 for row in selected_away)
    assert all(row.active is False for row in selected_away)


def test_summary_export_does_not_make_nonfinite_selected_away_row_active():
    model = _fit_selected_away_export_model()
    assert tuple(model.result.rank_info.selected_group_names) == ()
    # Deliberately inject an invalid private candidate to exercise the exporter's
    # defensive handling.  Published results correctly reject in-place mutation.
    private_result = model.result._mutable_copy()
    private_result.beta[0] = np.nan
    model._result = private_result
    model._solver_result = private_result
    model._summary_cache = None

    row = next(row for row in build_summary_export_payload(model).terms if row.term == "x")

    assert row.estimate is None
    assert row.active is False


def test_summary_export_labels_polynomial_categorical_tests_as_group_wald():
    payload = build_summary_export_payload(_fit_polynomial_categorical_export_model())

    rows = [row for row in payload.terms if row.group == "x:cat"]
    notes = "\n".join(payload.notes)

    assert len(rows) == 2
    assert all(row.kind == "group" for row in rows)
    assert all(row.estimate is None and row.std_error is None for row in rows)
    assert all(row.statistic_type == "chi2" for row in rows)
    assert all(isinstance(row.statistic, float) for row in rows)
    assert all(isinstance(row.p_value, float) for row in rows)
    assert "Group chi-square p-values are Wald approximations" in notes
    assert "Wood (2013)" not in notes


def test_summary_export_labels_large_polynomial_interaction_as_group_wald():
    payload = build_summary_export_payload(_fit_large_polynomial_interaction_export_model())

    row = next(row for row in payload.terms if row.term == "a:b")
    notes = "\n".join(payload.notes)

    assert row.kind == "group"
    assert row.estimate is None
    assert row.std_error is None
    assert row.statistic_type == "chi2"
    assert isinstance(row.statistic, float)
    assert isinstance(row.p_value, float)
    assert "Group chi-square p-values are Wald approximations" in notes
    assert "Wood (2013)" not in notes


def test_public_export_api_exists(tmp_path):
    model, X, y, w = _fit_export_model()
    output = tmp_path / "rating_tables.xlsx"

    payload = model.rating_table_payload(X, y, sample_weight=w)
    result_path = export_rating_tables(model, output, X, y, sample_weight=w)
    method_path = model.export_rating_tables(
        tmp_path / "rating_tables_method.xlsx", X, y, sample_weight=w
    )

    assert payload.base_relativity > 0.0
    assert result_path == output
    assert output.exists()
    assert method_path.exists()


def test_polars_rating_payload_and_workbook_match_pandas(tmp_path, monkeypatch):
    _, X, y, w = _fit_export_model()
    X = X.assign(segment=np.where(X["score"].to_numpy() >= 0.0, "high", "low"))
    interaction_model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={
            "age": Spline(n_knots=8),
            "region": Categorical(base="first"),
            "score": Numeric(),
            "segment": Categorical(base="first"),
        },
        interactions=[("region", "segment")],
    ).fit(X, y, sample_weight=w)
    X_polars = _to_polars(X)
    expected = build_rating_table_payload(
        interaction_model,
        X,
        y,
        sample_weight=w,
        n_bins=24,
        impact_bins=(20,),
    )

    def unexpected_whole_frame_conversion(*_args, **_kwargs):
        pytest.fail("rating-table export converted the whole Polars frame")

    monkeypatch.setattr(pl.DataFrame, "to_pandas", unexpected_whole_frame_conversion)
    actual = interaction_model.rating_table_payload(
        X_polars,
        y,
        sample_weight=w,
        n_bins=24,
        impact_bins=(20,),
    )

    _assert_rating_payload_equal(actual, expected)
    assert actual.interactions
    pandas_path = tmp_path / "pandas-rating.xlsx"
    polars_path = tmp_path / "polars-rating.xlsx"
    export_rating_tables(
        interaction_model,
        pandas_path,
        X,
        y,
        sample_weight=w,
        n_bins=24,
        impact_bins=(20,),
    )
    interaction_model.export_rating_tables(
        polars_path,
        X_polars,
        y,
        sample_weight=w,
        n_bins=24,
        impact_bins=(20,),
    )
    assert _workbook_values(polars_path) == _workbook_values(pandas_path)


def test_polars_rating_payload_preserves_fitted_offset_and_source_column():
    model, X, y, w, term, offset = _fit_term_offset_export_model()
    X_with_source = X.assign(term_months=term)
    X_polars = _to_polars(X_with_source)
    expected = build_rating_table_payload(
        model,
        X_with_source,
        y,
        sample_weight=w,
        offset=offset,
        offset_source="term_months",
        impact_bins=(),
    )

    actual = build_rating_table_payload(
        model,
        X_polars,
        y,
        sample_weight=w,
        offset=offset,
        offset_source="term_months",
        impact_bins=(),
    )

    _assert_rating_payload_equal(actual, expected)
    offset_block = next(block for block in actual.main_effects if block.name == "term_months")
    assert offset_block.table.columns.tolist() == ["term_months", "Relativity", "Weight"]


def test_polars_fitted_frame_resolves_retained_offset_by_identity():
    pandas_model, X, y, w, _term, offset = _fit_term_offset_export_model()
    X_polars = _to_polars(X)
    polars_model = pandas_model.clone_unfitted().fit(
        X_polars,
        y,
        sample_weight=w,
        offset=offset,
    )

    expected = build_rating_table_payload(
        pandas_model,
        X,
        y,
        sample_weight=w,
        impact_bins=(),
    )
    actual = build_rating_table_payload(
        polars_model,
        X_polars,
        y,
        sample_weight=w,
        impact_bins=(),
    )

    assert polars_model._fit_X_ref is X_polars
    _assert_rating_payload_equal(actual, expected)


def test_default_selected_bins_are_150():
    model, X, y, w = _fit_export_model()
    payload = build_rating_table_payload(model, X, y, sample_weight=w)

    age_block = next(block for block in payload.main_effects if block.name == "age")

    assert payload.selected_n_bins == 150
    assert isinstance(payload.summary, SummaryExportPayload)
    assert not hasattr(payload, "summary_lines")
    # Initial 150 bands plus splits where this noisy curve varies by more than 10%.
    assert 150 < len(age_block.table) < 1.1 * 150
    assert {"age", "Relativity", "Weight"} <= set(age_block.table.columns)


def test_default_impact_sweep_bins():
    """The default sweep includes the resolution the workbook was exported at.

    ``impact_bins`` is a comparison ladder and ``n_bins`` is what shipped; with
    the default 150 outside the ladder, every row of the sheet described a
    table the reader does not have, and the 200/250 rows understated their
    error because it falls with resolution.
    """
    model, X, y, w = _fit_export_model()
    payload = build_rating_table_payload(model, X, y, sample_weight=w)
    sheet = payload.discretization_impact

    assert sorted(sheet["n_bins"].unique().tolist()) == [20, 50, 100, 150, 200, 250]
    assert sorted(sheet[sheet["exported"]]["n_bins"].unique().tolist()) == [150]
    assert set(sheet["feature"]) == {"age"}


def test_an_empty_impact_bins_still_means_no_sweep(monkeypatch):
    """The opt-out survives folding the exported resolution in.

    ``impact_bins=()`` is how a caller asks for the tables without paying for
    the analysis, and five call sites in this suite use it that way.  Folding
    ``n_bins`` into the swept set exists so the ladder describes the shipped
    table -- not so a caller who declined the ladder is handed one anyway, at
    the full default 150 bins.  With no grid and no binned offset, the one
    pass that bins the exported spline is the only one.
    """
    model, X, y, w = _fit_export_model()
    calls = []
    evaluate = model.discretization_impact

    def counted(*args, **kwargs):
        calls.append(kwargs["n_bins"])
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(model, "discretization_impact", counted)
    payload = build_rating_table_payload(model, X, y, sample_weight=w, impact_bins=())

    assert calls == [150]

    assert payload.discretization_impact.empty
    assert list(payload.discretization_impact.columns)[:4] == [
        "n_bins",
        "exported",
        "feature",
        "actual_bins",
    ]

    # And what the reader actually opens: the worksheet is still there, with
    # its headers and no data rows. The payload docstring says so because the
    # renderer creates it unconditionally, and a claim about the workbook has
    # to be checked against a workbook.
    import io

    from openpyxl import load_workbook

    from superglm.export.excel import write_rating_table_workbook

    buffer = io.BytesIO()
    write_rating_table_workbook(
        payload,
        buffer,
        sheet_name="Rating Tables",
        summary_sheet_name="Summary",
        impact_sheet_name="Discretization Impact",
    )
    buffer.seek(0)
    sheet = load_workbook(buffer)["Discretization Impact"]
    header = [cell.value for cell in sheet[1]]
    assert header[:4] == ["n_bins", "exported", "feature", "actual_bins"]
    assert sheet.max_row == 1, "an opted-out sweep must leave no data rows"


def test_categorical_and_numeric_blocks_are_exported():
    model, X, y, w = _fit_export_model()
    payload = build_rating_table_payload(model, X, y, sample_weight=w)

    names = [block.name for block in payload.main_effects]
    assert names == ["age", "region", "score"]

    region = next(block for block in payload.main_effects if block.name == "region")
    score = next(block for block in payload.main_effects if block.name == "score")

    assert set(region.table["region"]) == {"A", "B", "C"}
    assert np.isclose(region.table["Weight"].sum(), w.sum())
    assert score.table["score"].tolist() == ["per_unit"]


def test_the_ppform_block_keeps_the_three_lookup_columns_in_front():
    """An un-upgraded consumer must still find and read this block.

    The downstream loader locates blocks by scanning for a header signature
    with 'relativity' at +1 and 'weight' at +2 and slices those three columns
    positionally.  A block that fails that signature is not skipped, it fails
    the whole package publication -- so the coefficients go BEHIND the existing
    three columns, never instead of them.
    """
    model, X, y, w = _fit_export_model()

    payload = build_rating_table_payload(model, X, y, sample_weight=w, continuous_kind="ppform")

    block = next(b for b in payload.main_effects if b.kind == "continuous_ppform")
    assert block.table.columns.tolist()[:3] == [block.name, "Relativity", "Weight"]
    assert block.table.columns.tolist()[3:] == ["a", "b", "c", "d"]


def _interval_bounds(labels) -> tuple[np.ndarray, np.ndarray]:
    """Read both interval bounds back out of the block's own key column.

    The block emits no ``from``/``to`` columns: ``_format_number`` prints through
    ``repr``, the shortest string that reads back as the same binary64, so the key
    already carries both bounds exactly and a separate pair of float columns could
    only ever disagree with it.  Parsing here is therefore not a convenience -- it
    is the operation a consumer performs, so the tests exercise the same path.

    The closing bracket is part of that key: every row is right-open except the
    last row of an ``extrapolation="error"`` block, which is closed so the
    boundary knot has a row.  ``_interval_closed`` reads it.
    """
    parsed = [re.match(r"^\[(.+), (.+)[)\]]$", str(label)) for label in labels]
    assert all(parsed), f"every ppform key must read back as an interval: {list(labels)}"
    return (
        np.array([float(m.group(1)) for m in parsed], dtype=np.float64),
        np.array([float(m.group(2)) for m in parsed], dtype=np.float64),
    )


def _interval_closed(labels) -> np.ndarray:
    """Which rows include their upper bound, read off the bracket."""
    return np.array([str(label).endswith("]") for label in labels], dtype=bool)


def test_the_ppform_key_carries_its_bounds_back_exactly():
    """The key is load-bearing for arithmetic, not only for matching.

    With no bound columns, ``u = (x - lower) / (upper - lower)`` is computed from
    numbers read out of the key string, so the key has to round-trip exactly --
    ``_format_number``'s whole purpose, and what issue #278 was about.  A rounded
    key would not merely mis-match a row here, it would rescale the local variable
    inside the row it did match.
    """
    model, X, y, w = _fit_export_model()
    payload = build_rating_table_payload(model, X, y, sample_weight=w, continuous_kind="ppform")
    block = next(b for b in payload.main_effects if b.kind == "continuous_ppform")

    lower, upper = _interval_bounds(block.table.iloc[:, 0])

    # Consecutive rows partition the line: each row's upper bound IS the next
    # row's lower bound, bit for bit.  Any rounding in the key breaks this.
    assert np.array_equal(upper[:-1], lower[1:])


def test_the_ppform_block_carries_its_extrapolation_rule_as_rows():
    """A cubic past its last knot is unbounded; a note does not stop that.

    Measured on a real age curve: twenty-one years past the boundary the naive
    cubic tail returns 1581x the correct factor.  The block therefore emits constant
    unbounded tail rows, so that "match an interval and evaluate it" -- the only
    thing a consumer does -- is correct outside the training range too.
    """
    model, X, y, w = _fit_export_model()
    payload = build_rating_table_payload(model, X, y, sample_weight=w, continuous_kind="ppform")
    block = next(b for b in payload.main_effects if b.kind == "continuous_ppform")

    lower, upper = _interval_bounds(block.table.iloc[:, 0])
    first, last = block.table.iloc[0], block.table.iloc[-1]
    assert lower[0] == -np.inf
    assert upper[-1] == np.inf
    # Constant, so an unbounded width can never reach the arithmetic.
    for row in (first, last):
        assert (row["b"], row["c"], row["d"]) == (0.0, 0.0, 0.0)

    # The tails continue the curve rather than inventing a value.
    interior_low = block.table.iloc[1]
    assert first["a"] == pytest.approx(interior_low["a"], abs=1e-12)


def _score_ppform_block(table: pd.DataFrame, x: np.ndarray) -> np.ndarray:
    """Evaluate a ppform block the way a stored procedure would.

    Deliberately not ``PpformSegments.evaluate`` and not anything in ``src``: a
    producer checked against its own evaluator proves only that it agrees with
    itself.  Read both bounds out of the key column, match the half-open
    interval, form ``u = (x - lower) / (upper - lower)``, and read
    ``a + b*u + c*u**2 + d*u**3``.
    """
    lo, hi = _interval_bounds(table.iloc[:, 0])
    coefficients = table[["a", "b", "c", "d"]].to_numpy(dtype=np.float64)
    idx = np.clip(
        np.searchsorted(lo, np.asarray(x, dtype=np.float64), side="right") - 1, 0, len(lo) - 1
    )
    with np.errstate(invalid="ignore"):
        u = (np.asarray(x, dtype=np.float64) - lo[idx]) / (hi[idx] - lo[idx])
    # The unbounded tail rows have an infinite width, so ``u`` is not a number
    # there; they are constant, so any finite value gives the same answer.
    u = np.clip(np.where(np.isfinite(u), u, 0.0), 0.0, 1.0)
    c = coefficients[idx]
    return c[:, 0] + u * (c[:, 1] + u * (c[:, 2] + u * c[:, 3]))


def test_the_ppform_block_records_the_shift_its_own_curve_carries():
    """Under mean centering the recorded constant must be the removed constant.

    ``centering_shift`` is not decoration: the payload folds every block's shift
    back into ``base_relativity``, so a block whose curve had one constant taken
    out while it reports a DIFFERENT one prices every risk wrong by the
    difference -- uniformly, silently, and invisibly to every relativity ratio
    on the sheet, which all stay correct.

    The mean shift is a GRID mean, so it is a property of the grid the curve was
    read on.  Reading the curve on one grid and the shift on another is exactly
    how the two come apart.  Ground truth here is the NATIVE curve, which no
    shift touches, so the assertion cannot be satisfied by the two halves of the
    export agreeing with each other.
    """
    model, X, y, w = _fit_export_model()

    payload = build_rating_table_payload(
        model, X, y, sample_weight=w, continuous_kind="ppform", centering="mean"
    )
    block = next(b for b in payload.main_effects if b.kind == "continuous_ppform")

    native = model.term_inference("age", n_points=257, with_se=False, centering="native")
    grid = np.asarray(native.x, dtype=np.float64)

    restored = _score_ppform_block(block.table, grid) + block.centering_shift
    assert np.abs(restored - np.asarray(native.log_relativity, dtype=np.float64)).max() < 1e-12


@fitted_once
def _fit_ppform_refusal_model(seed: int, **spline_kwargs):
    """One monotone-ish age fit, varied only by the spline option under test.

    The refusals are decided from the SPEC, so what the curve looks like is
    irrelevant to them; keeping one fixture makes the difference between these
    tests exactly the option each one is about.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(18.0, 80.0, 2000)
    y = rng.poisson(np.exp(-1.0 + 0.03 * (x - 18.0))).astype(float)
    X = pd.DataFrame({"age": x})
    model = SuperGLM(
        family="poisson",
        features={"age": Spline(kind="ps", n_knots=8, **spline_kwargs)},
    )
    model.fit(X, y)
    return model, X, y


def test_an_unknown_continuous_kind_is_refused_by_name():
    model, X, y, w = _fit_export_model()
    with pytest.raises(ValueError, match="continuous_kind"):
        build_rating_table_payload(model, X, y, sample_weight=w, continuous_kind="cubic")


def test_ppform_refuses_a_postfit_constrained_term():
    """Unverified, therefore refused rather than assumed.

    The postfit repair path could not be made to fire during design, so no
    repaired curve was ever produced to check the conversion against.  A
    refusal that names the term is honest; a silent conversion of a path nobody
    has measured is not.
    """
    model, X, y = _fit_ppform_refusal_model(5, constraint=Constraint.postfit.increasing)

    with pytest.raises(ValueError, match="age"):
        build_rating_table_payload(model, X, y, continuous_kind="ppform")


def test_ppform_refuses_an_unbounded_extrapolation_without_acknowledgement():
    """extrapolation='extend' exports a tariff with no upper bound.

    Faithful to the model and still a disclosure liability: filing guidance asks
    specifically about behaviour beyond the range of the training data.  It is
    exportable, but only when the caller says so in as many words.
    """
    model, X, y = _fit_ppform_refusal_model(6, extrapolation="extend")

    with pytest.raises(ValueError, match="extrapolation"):
        build_rating_table_payload(model, X, y, continuous_kind="ppform")


def test_ppform_under_error_extrapolation_emits_no_unbounded_rows():
    """A value outside the range must match nothing, not be priced silently."""
    model, X, y = _fit_ppform_refusal_model(7, extrapolation="error")

    payload = build_rating_table_payload(model, X, y, continuous_kind="ppform")
    block = next(b for b in payload.main_effects if b.kind == "continuous_ppform")

    lower, upper = _interval_bounds(block.table.iloc[:, 0])
    assert np.isfinite(lower).all()
    assert np.isfinite(upper).all()


def test_export_rating_tables_carries_both_ppform_keywords_to_the_payload(tmp_path):
    """The workbook entry point is where a caller actually reaches this mode.

    Asserted through the refusal rather than through the written sheet, and
    deliberately: a keyword that never arrives cannot raise, so a refusal that
    fires under ``continuous_kind="ppform"`` and then lifts under
    ``allow_unbounded_extrapolation=True`` proves both of them travelled -- and
    it proves it without depending on how a seven-column block is laid out in
    the workbook, which is a separate piece of work.

    One spline and nothing else, so the sheet this writes has a single
    main-effect block and no neighbour for a wide one to reach.
    """
    model, X, y = _fit_ppform_refusal_model(8, extrapolation="extend")
    output = tmp_path / "ppform.xlsx"

    # Reached only if ``continuous_kind`` arrived: the default binned path
    # exports an ``extend`` term without complaint.
    with pytest.raises(ValueError, match="extrapolation"):
        export_rating_tables(model, output, X, y, continuous_kind="ppform")
    assert not output.exists()

    written = export_rating_tables(
        model,
        output,
        X,
        y,
        continuous_kind="ppform",
        allow_unbounded_extrapolation=True,
    )
    assert written.exists()


def test_a_wide_block_does_not_overwrite_its_neighbour(tmp_path):
    """The layout used a fixed stride; a seven-column block breaks that.

    Placing block i at 1 + i*3 assumes every block is three wide.  With a ppform
    block in the list, block i+1 lands on top of block i's coefficients.  The
    number-format loop has the same assumption, keyed on column % 3.

    The title row alone does not show this -- the titles are one cell per block
    and land at 1, 4, 7 whatever the widths are, so they survive the collision
    that destroys the data underneath them.  The header row is what shows it:
    every block's headers must appear, in its own columns, with no block's
    columns standing on another's.
    """
    model, X, y, w = _fit_export_model()
    payload = build_rating_table_payload(model, X, y, sample_weight=w, continuous_kind="ppform")
    output = tmp_path / "wide.xlsx"
    _write_workbook(payload, output)
    ws = load_workbook(output, data_only=True)["Rating Tables"]

    titles = [
        ws.cell(row=_MAIN_EFFECT_TITLE_ROW, column=column).value
        for column in range(1, ws.max_column + 1)
    ]
    named = [title for title in titles if title]
    assert named == [block.name for block in payload.main_effects]
    assert len(named) == len(set(named)), "a block was overwritten by its neighbour"

    # Every block's own columns, laid end to end, with nothing lost between
    # them: a wide block that overwrote its neighbour would show up here as a
    # short header row with a repeated ``Relativity``/``Weight`` pair standing
    # where its coefficients should be.
    headers = [
        ws.cell(row=_MAIN_EFFECT_HEADER_ROW, column=column).value
        for column in range(1, ws.max_column + 1)
    ]
    assert headers == [column for block in payload.main_effects for column in block.table.columns]

    # And the block's own titles sit over its own first column, which is what
    # a reader uses to tell whose block they are reading.
    starts = _main_effect_start_columns(payload.main_effects)
    for block, start in zip(payload.main_effects, starts, strict=True):
        assert ws.cell(row=_MAIN_EFFECT_TITLE_ROW, column=start).value == block.name


def test_ppform_coefficients_are_written_at_full_precision(tmp_path):
    """Six decimal places would silently truncate a fitted coefficient."""
    model, X, y, w = _fit_export_model()
    payload = build_rating_table_payload(model, X, y, sample_weight=w, continuous_kind="ppform")
    output = tmp_path / "precision.xlsx"
    _write_workbook(payload, output)
    ws = load_workbook(output)["Rating Tables"]

    index, block = next(
        (i, b) for i, b in enumerate(payload.main_effects) if b.kind == "continuous_ppform"
    )
    start = _main_effect_start_columns(payload.main_effects)[index]
    for name in _PPFORM_COLUMNS:
        column = start + block.table.columns.tolist().index(name)
        cell = ws.cell(row=_MAIN_EFFECT_HEADER_ROW + 2, column=column)
        assert cell.number_format == _PPFORM_NUMBER_FORMAT

    # The lookup half keeps the formats every other block's lookup half has,
    # so the degraded reading of this block still renders like a binned one.
    relativity = start + block.table.columns.tolist().index("Relativity")
    weight = start + block.table.columns.tolist().index("Weight")
    assert ws.cell(row=_MAIN_EFFECT_HEADER_ROW + 2, column=relativity).number_format == "0.000000"
    assert ws.cell(row=_MAIN_EFFECT_HEADER_ROW + 2, column=weight).number_format == "#,##0.00"


# ── documentation contracts for ``continuous_kind`` ──────────────────────────
#
# The mode's claim is comparative: exact where the default is an approximation.
# A reader told only what ``"ppform"`` does, and not what ``"binned"`` costs,
# cannot make the choice the keyword exists to offer -- so ``"binned"`` would
# read as the safe option by omission.  These tests MEASURE each documented
# claim against the live export first and then require the prose to state it,
# which is what stops the two drifting apart the way a hand-written note does.

_ROOT = Path(__file__).resolve().parents[1]

_CONTINUOUS_KIND_ENTRY_POINTS = {
    "build_rating_table_payload": build_rating_table_payload,
    "export_rating_tables": export_rating_tables,
}

_CONTINUOUS_KIND_CLAIMS = (
    'continuous_kind : {"binned", "ppform"}, default "binned"',
    "exp(a + b*u + c*u**2 + d*u**3)",
    # The bounds are NOT columns.  They are read back out of the interval key,
    # which is what ``test_the_unbounded_tails_survive_the_workbook_as_text``
    # measures and what a ``from``/``to`` phrasing here would contradict: the
    # block ships seven columns, not nine, and a consumer told to divide by
    # ``to - from`` has no such column to divide by.
    "u = (x - lower) / (upper - lower)",
    "a band for each number",
    "6.4% out",
    "SEVEN columns rather than three",
    "both bounds back out of the interval key",
    "un-upgraded loader still reads it as a step function",
    "content digest",
    "fingerprint identically",
    "``Polynomial`` terms stay binned",
    "``Constraint.postfit``",
    "allow_unbounded_extrapolation=True",
    'extrapolation="error"',
)


def _flat(text: str) -> str:
    """Line wrapping is not part of a documentation contract."""
    return " ".join(text.split())


@fitted_once
def _fit_ppform_doc_model(age_step=1.0):
    """A spline beside a polynomial, on a covariate with few distinct values.

    Three documented facts need exactly this shape: the spline converts, the
    polynomial does not, and the 30 distinct ages sit far under the default
    ``n_bins`` budget; ``age_step=0.5`` introduces half-integer decimals so
    decimal binning can be tested alongside whole-number banding.
    """
    rng = np.random.default_rng(21)
    n = 400
    X = pd.DataFrame(
        {
            "age": rng.integers(18, 48, n).astype(float),
            "score": rng.normal(0.0, 1.0, n),
        }
    )
    eta = -1.0 + 0.15 * np.sin(X["age"].to_numpy() / 8.0) + 0.05 * X["score"].to_numpy()
    X["age"] *= age_step
    y = rng.poisson(np.exp(eta)).astype(float)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"age": Spline(n_knots=8), "score": Polynomial(degree=3)},
    )
    model.fit(X, y)
    return model, X, y


@pytest.mark.parametrize("entry_point", sorted(_CONTINUOUS_KIND_ENTRY_POINTS))
def test_both_export_entry_points_document_the_continuous_kind_mode(entry_point):
    """Both, because either one is where a caller reaches the mode.

    ``export_rating_tables`` defers to the payload's docstring for the export
    contract, but the mode is the one thing a caller passes to whichever entry
    point they already use, and the seven-column sheet and the digest trap are
    workbook facts -- so the workbook function cannot be the one that stays
    silent about them.
    """
    doc = _flat(_CONTINUOUS_KIND_ENTRY_POINTS[entry_point].__doc__ or "")

    assert [claim for claim in _CONTINUOUS_KIND_CLAIMS if claim not in doc] == []
    # Re-derived from the constant rather than quoted, so renaming a
    # coefficient column has to move the prose with it.
    assert ", ".join(f"``{column}``" for column in _PPFORM_COLUMNS) in doc


@pytest.mark.pins_behaviour
def test_the_continuous_kind_documentation_states_what_the_payload_emits():
    """Every claim asserted here is measured here and stated there.

    A documentation test that only greps for prose pins the prose, not the
    truth of it.  The three facts a caller most needs -- the block's shape, that
    a ``Polynomial`` is not converted, and that ``n_bins`` is a budget rather
    than a promise of exactness -- are measured off a real payload first.
    """
    model, X, y = _fit_ppform_doc_model()

    ppform = build_rating_table_payload(model, X, y, continuous_kind="ppform")
    spline = next(block for block in ppform.main_effects if block.name == "age")

    assert list(spline.table.columns) == ["age", "Relativity", "Weight", *_PPFORM_COLUMNS]
    assert len(spline.table.columns) == 3 + len(_PPFORM_COLUMNS) == 7
    # A ``Polynomial`` stays binned: the block carries four coefficients and a
    # polynomial's degree is not bounded by four.
    assert {block.name: block.kind for block in ppform.main_effects} == {
        "age": "continuous_ppform",
        "score": "continuous",
    }

    # ``n_bins`` is a budget: 30 whole ages under it get one row each, a budget of
    # 29 forces binning, and 30 ages with half-integer decimals bin into fewer rows.
    def ages(model, X, n_bins, band_max_error=0.10):
        payload = build_rating_table_payload(
            model, X, y, n_bins=n_bins, band_max_error=band_max_error
        )
        return next(block for block in payload.main_effects if block.name == "age")

    assert ages(model, X, 150).kind == "continuous"
    assert len(ages(model, X, 150).table) == X["age"].nunique() == 30
    assert len(ages(model, X, 29).table) < 30
    halved, X_halved, _ = _fit_ppform_doc_model(age_step=0.5)
    # Use band_max_error=1.0 so high-variation splitting does not add extra rows on this noisy curve.
    assert len(ages(halved, X_halved, 150, 1.0).table) < X_halved["age"].nunique() == 30

    for function in _CONTINUOUS_KIND_ENTRY_POINTS.values():
        assert "``Polynomial`` terms stay binned" in _flat(function.__doc__ or "")
    payload_doc = _flat(build_rating_table_payload.__doc__ or "")
    assert "``n_bins`` is a BUDGET" in payload_doc
    assert "with decimals is binned even when it has fewer distinct values" in payload_doc


def test_the_unbounded_tails_survive_the_workbook_as_text(tmp_path):
    """The infinite bounds live in the key, which is text, so they survive.

    They did not always.  While the block still carried ``from``/``to`` float
    columns, ``openpyxl`` wrote a non-finite number as an EMPTY cell, so the
    tail bounds reached a consumer as BLANKS while the key beside them still
    read ``[-inf, ...)`` -- a null where ``u``'s denominator should be, in the
    one row whose whole purpose is to be safe.  Dropping those columns removed
    the failure rather than documenting it: the key is a string, and a string
    carries ``-inf`` through a spreadsheet without trouble.

    So this asserts the infinity arrives, and that no numeric column is left
    holding one.
    """
    model, X, y = _fit_ppform_doc_model()
    output = tmp_path / "guide.xlsx"
    export_rating_tables(model, output, X, y, continuous_kind="ppform")
    sheet = load_workbook(output, data_only=True)["Rating Tables"]

    headers = [
        sheet.cell(row=_MAIN_EFFECT_HEADER_ROW, column=column).value
        for column in range(1, sheet.max_column + 1)
    ]
    payload = build_rating_table_payload(model, X, y, continuous_kind="ppform")
    rows = len(next(b for b in payload.main_effects if b.name == "age").table)

    assert "from" not in headers, "the bounds live in the key, not in their own columns"
    assert "to" not in headers

    key_column = headers.index("age") + 1
    top = _MAIN_EFFECT_HEADER_ROW + 1
    bottom = _MAIN_EFFECT_HEADER_ROW + rows
    assert "-inf" in sheet.cell(row=top, column=key_column).value
    assert "inf" in sheet.cell(row=bottom, column=key_column).value

    # Every numeric cell the block writes is a real number.  A blank here would
    # be the old failure returning under a different column name.
    coefficient_columns = [headers.index(column) + 1 for column in _PPFORM_COLUMNS]
    for row in range(top, bottom + 1):
        for column in coefficient_columns:
            value = sheet.cell(row=row, column=column).value
            # ``int`` as well as ``float``: a tail row's b/c/d are exactly zero
            # and openpyxl stores that as ``0``.  What must never appear is
            # ``None``, which is how a non-finite number arrives.
            assert isinstance(value, int | float), f"blank coefficient at row {row}"

    guide = _flat(
        (_ROOT / "docs/how-to/read-a-summary-and-plot-effects.md").read_text(encoding="utf-8")
    )
    columns = ", ".join(f"`{column}`" for column in _PPFORM_COLUMNS)
    for claim in (
        '`continuous_kind="ppform"`',
        columns,
        "seven columns",
        "both bounds back out of the interval key",
        "content digest",
        "`Polynomial` terms stay binned",
        "30 distinct ages export as 30 rows",
        "6.4% out",
        "`Constraint.postfit`",
        "allow_unbounded_extrapolation=True",
    ):
        assert claim in guide


def test_a_ppform_export_reports_no_binning_error_for_the_term_it_exported_exactly():
    """The sheet must describe the workbook, not the model's specs.

    Naming an exactly-exported term as approximated is a disclosure error on
    a filing artifact, even though the magnitude moves in the safe direction.
    This is the same drift _gridded_interaction_names exists to prevent,
    reintroduced on the main-effect side.
    """
    model, X, y = _fit_ppform_doc_model()  # a Spline and a Polynomial

    payload = build_rating_table_payload(model, X, y, continuous_kind="ppform")

    swept = set(payload.discretization_impact["feature"])
    assert "age" not in swept, "the ppform term carries no binning error to report"
    assert "score" in swept, "the Polynomial stayed binned and must still be swept"


def test_a_ppform_export_emits_one_block_per_term_with_nothing_left_to_sweep():
    """Routing the exact block on the SPEC is what keeps the term in the table.

    With every convertible spline taken out of the binned sweep there is no
    ``selected`` table left to route on, so a spline routed on ``selected``
    would fall through every branch and emit NO block -- silently dropping a
    factor from the product a consumer multiplies.  Both halves are asserted
    together because they are the same change: nothing is swept, and nothing
    is lost.
    """
    rng = np.random.default_rng(37)
    n = 400
    X = pd.DataFrame(
        {
            "age": rng.integers(18, 48, n).astype(float),
            "region": rng.choice(["a", "b", "c"], n),
        }
    )
    eta = -1.0 + 0.15 * np.sin(X["age"].to_numpy() / 8.0) + 0.1 * (X["region"] == "b")
    y = rng.poisson(np.exp(eta.to_numpy())).astype(float)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"age": Spline(n_knots=8), "region": Categorical(base="first")},
    )
    model.fit(X, y)

    payload = build_rating_table_payload(model, X, y, continuous_kind="ppform")

    assert [block.name for block in payload.main_effects] == ["age", "region"]
    assert {block.name: block.kind for block in payload.main_effects} == {
        "age": "continuous_ppform",
        "region": "categorical",
    }
    assert payload.discretization_impact.empty, "the only continuous term is exported exactly"


def test_integer_categorical_block_weights_do_not_warn_on_pandas_integer_keys():
    rng = np.random.default_rng(124)
    n = 120
    X = pd.DataFrame({"region": rng.choice([1, 2, 3], n)})
    eta = -1.0 + 0.2 * (X["region"].to_numpy() == 2)
    y = rng.poisson(np.exp(eta)).astype(float)
    w = rng.uniform(0.5, 2.0, n)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"region": Categorical(base="first")},
    )
    model.fit(X, y, sample_weight=w)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message="Series.__getitem__ treating keys as positions is deprecated",
            category=FutureWarning,
        )
        payload = build_rating_table_payload(model, X, y, sample_weight=w)

    region = next(block for block in payload.main_effects if block.name == "region")
    assert np.isclose(region.table["Weight"].sum(), w.sum())


def test_fit_offset_exports_exact_multiplier_block_when_support_is_small():
    model, X, y, w = _fit_offset_export_model(distinct_terms=2)

    payload = build_rating_table_payload(model, X, y, sample_weight=w)

    offset_block = next(
        block for block in payload.main_effects if block.name == "Offset Multiplier"
    )
    assert offset_block.kind == "offset"
    assert offset_block.table.columns.tolist() == ["Offset Multiplier", "Relativity", "Weight"]
    assert sorted(offset_block.table["Offset Multiplier"].tolist()) == [1.0, 3.0]
    np.testing.assert_allclose(
        offset_block.table.sort_values("Offset Multiplier")["Relativity"].to_numpy(),
        [1.0, 3.0],
    )
    assert np.isclose(offset_block.table["Weight"].sum(), w.sum())


def test_an_undeclared_continuous_offset_exports_one_per_unit_row():
    """No declared column still means no reason to approximate.

    Today's binned block is keyed on the multiplier, so a consumer must compute
    exp(offset) before it can look anything up -- then gets that bin's average
    back instead of the number it just computed.  The per-unit row takes the
    same input and returns it unchanged.
    """
    model, X, y, w = _fit_offset_export_model(distinct_terms=40)
    offset = np.log(np.linspace(12.0, 48.0, len(X)) / 12.0)

    payload = build_rating_table_payload(model, X, y, sample_weight=w, offset=offset)

    block = next(b for b in payload.main_effects if b.kind == "offset_per_unit")
    assert block.name == "Offset Multiplier"
    assert block.table["Offset Multiplier"].tolist() == ["per_unit"]
    assert block.table["Relativity"].iloc[0] == pytest.approx(1.0, abs=1e-12)


def test_a_low_cardinality_undeclared_offset_still_lists_its_levels():
    """Two levels is a lookup, and a lookup is already exact."""
    model, X, y, w = _fit_offset_export_model(distinct_terms=2)
    payload = build_rating_table_payload(model, X, y, sample_weight=w)

    block = next(b for b in payload.main_effects if b.kind == "offset")
    assert sorted(block.table["Offset Multiplier"].tolist()) == [1.0, 3.0]


def test_binning_an_offset_requires_asking_for_it():
    model, X, y, w = _fit_offset_export_model(distinct_terms=40)

    default = build_rating_table_payload(model, X, y, sample_weight=w)
    binned = build_rating_table_payload(model, X, y, sample_weight=w, offset_kind="binned")

    assert next(b for b in default.main_effects if "offset" in b.kind).kind == "offset_per_unit"
    assert len(next(b for b in binned.main_effects if "offset" in b.kind).table) > 1


def test_an_unknown_offset_kind_is_refused_on_the_undeclared_path_too():
    """A typo must not silently deliver the new default.

    "binned" is the only route back to the pre-PR behaviour, so a
    mistyped kind falling through to "auto" hands the caller the exact
    thing they were trying to opt out of, with no error anywhere.
    """
    model, X, y, w = _fit_offset_export_model(distinct_terms=40)

    with pytest.raises(ValueError, match="offset_kind"):
        build_rating_table_payload(model, X, y, sample_weight=w, offset_kind="Binned")


def test_binned_is_still_refused_on_the_declared_path_with_its_own_message():
    """The asymmetry is documented behaviour, not an oversight to paper over."""
    model, X, y, w, term, offset = _fit_term_offset_export_model()

    with pytest.raises(ValueError, match="'auto', 'discrete' or 'per_unit'"):
        build_rating_table_payload(
            model,
            X,
            y,
            sample_weight=w,
            offset=offset,
            offset_source=term,
            offset_name="Term",
            offset_kind="binned",
        )


def test_the_undeclared_per_unit_offset_reproduces_every_multiplier():
    """The measured cost of the block it replaces was 15.3x on a one-day policy."""
    model, X, y, w = _fit_offset_export_model(distinct_terms=40)
    offset = np.log(np.linspace(12.0, 48.0, len(X)) / 12.0)
    payload = build_rating_table_payload(model, X, y, sample_weight=w, offset=offset)
    block = next(b for b in payload.main_effects if b.kind == "offset_per_unit")

    scale = float(block.table["Relativity"].iloc[0])
    np.testing.assert_allclose(scale * np.exp(offset), np.exp(offset), rtol=1e-13, atol=0.0)


def test_the_offset_documentation_states_the_one_rule_for_both_paths():
    """One rule now governs both paths, so the docs must stop describing two.

    Every claim asserted here is measured here first.  A documentation test that
    only greps for prose pins the prose rather than the truth of it, and the
    prose this replaces was true when it was written -- the guide and the
    payload docstring both promised binning above twenty distinct multipliers,
    which is exactly the behaviour that has just been removed.
    """
    model, X, y, w = _fit_offset_export_model(distinct_terms=40)
    few_model, few_X, few_y, few_w = _fit_offset_export_model(distinct_terms=2)
    term_model, term_X, term_y, term_w, term, term_offset = _fit_term_offset_export_model(
        distinct_terms=40
    )

    many = build_rating_table_payload(model, X, y, sample_weight=w)
    few = build_rating_table_payload(few_model, few_X, few_y, sample_weight=few_w)
    binned = build_rating_table_payload(model, X, y, sample_weight=w, offset_kind="binned")

    # The undeclared path: cardinality decides lookup-or-per-unit, and neither
    # answer is an approximation.
    assert next(b for b in many.main_effects if "offset" in b.kind).kind == "offset_per_unit"
    assert next(b for b in few.main_effects if "offset" in b.kind).kind == "offset"
    assert len(next(b for b in binned.main_effects if "offset" in b.kind).table) > 1

    # And ``"binned"`` reaches that path only.  A declared source refuses it,
    # so the docs must not present it as a fourth value of one shared enum.
    with pytest.raises(ValueError, match="offset_kind must be"):
        build_rating_table_payload(
            term_model,
            term_X,
            term_y,
            sample_weight=term_w,
            offset=term_offset,
            offset_source=term,
            offset_name="Term",
            offset_kind="binned",
        )

    doc = _flat(build_rating_table_payload.__doc__ or "")
    for claim in (
        "``offset_max_exact_levels`` governs BOTH paths",
        '``"binned"``',
        "keyed on the MULTIPLIER itself",
        "no column was declared",
    ):
        assert claim in doc, claim
    assert "only while there are fewer than 20 of them" not in doc

    guide = _flat(
        (_ROOT / "docs/how-to/read-a-summary-and-plot-effects.md").read_text(encoding="utf-8")
    )
    for claim in (
        '`offset_kind="binned"`',
        "`offset_max_exact_levels` governs both paths",
        "no `offset_source=`",
    ):
        assert claim in guide, claim
    assert "exact only while the fit carries fewer than 20 distinct offset" not in guide
    assert "Undeclared offsets — no `offset_source=` — are unchanged and still bin." not in guide


def _fit_banded_offset_model():
    """A source with many levels whose offset takes few distinct multipliers.

    25 sum-insured levels banded into 3 multipliers is the shape that
    separates the two paths' countings: 25 is above the default
    ``offset_max_exact_levels=20`` and 3 is below it, so the same offset is
    refused by one path and published by the other.
    """
    rng = np.random.default_rng(11)
    n = 2000
    levels = np.arange(1, 26) * 10_000.0
    sum_insured = rng.choice(levels, n)
    band = np.digitize(sum_insured, [100_000.0, 180_000.0])
    offset = np.log(np.array([1.0, 2.0, 4.0])[band])
    X = pd.DataFrame({"sum_insured": sum_insured})
    y = rng.poisson(np.exp(-0.5 + offset)).astype(float)
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={})
    model.fit(X, y, offset=offset)
    return model, X, y, offset


def test_the_offset_cap_says_what_it_counts_on_each_path():
    """One parameter, two countings, and the docstring has to name both.

    "Governs BOTH paths" reads as one rule applied twice.  It is not: the
    declared path counts the SOURCE column's distinct values, the undeclared
    one counts distinct 12-significant-digit MULTIPLIERS.  Measured here on one
    offset -- 25 source levels collapsing to 3 multipliers -- the declared path
    refuses it and the undeclared path publishes a 3-row lookup.  A caller who
    read the cap as one rule cannot predict either answer.
    """
    model, X, y, offset = _fit_banded_offset_model()

    assert X["sum_insured"].nunique() == 25
    assert len(np.unique(np.exp(offset))) == 3

    # Declared: counts the source's 25 levels, so the cap refuses.
    with pytest.raises(ValueError, match="exceeding offset_max_exact_levels=20"):
        build_rating_table_payload(
            model,
            X,
            y,
            offset=offset,
            offset_source="sum_insured",
            offset_name="SumInsured",
            offset_kind="discrete",
        )

    # Undeclared: counts the 3 multipliers, so the same cap publishes a lookup.
    undeclared = build_rating_table_payload(model, X, y, offset=offset, offset_kind="discrete")
    block = next(b for b in undeclared.main_effects if "offset" in b.kind)
    assert block.kind == "offset"
    assert len(block.table) == 3

    doc = _flat(build_rating_table_payload.__doc__ or "")
    for claim in (
        "``offset_max_exact_levels`` governs BOTH paths",
        "the two paths COUNT DIFFERENT THINGS",
        "distinct values of the SOURCE column",
        "distinct MULTIPLIERS",
    ):
        assert claim in doc, claim


def test_fit_offset_exports_binned_multiplier_block_when_support_is_large():
    """Binning is now a requested summary of the fitted exposure, not the default.

    Pinned to ``offset_kind="binned"`` because an offset nobody asked to bin is
    no longer binned; what this still asserts is that the summary a caller does
    ask for is the block it always was.
    """
    model, X, y, w = _fit_offset_export_model(distinct_terms=40)

    payload = build_rating_table_payload(
        model, X, y, sample_weight=w, n_bins=5, offset_kind="binned"
    )

    offset_block = next(
        block for block in payload.main_effects if block.name == "Offset Multiplier"
    )
    assert offset_block.kind == "offset"
    assert len(offset_block.table) == 5
    assert offset_block.table["Offset Multiplier"].str.startswith("[").all()
    assert np.isclose(offset_block.table["Weight"].sum(), w.sum())
    assert offset_block.table["Relativity"].between(1.0, 4.0).all()


def test_fit_offset_source_exports_raw_term_lookup():
    model, X, y, w, term, offset = _fit_term_offset_export_model()

    payload = build_rating_table_payload(
        model,
        X,
        y,
        sample_weight=w,
        offset=offset,
        offset_source=term,
        offset_name="Term",
    )

    offset_block = next(block for block in payload.main_effects if block.name == "Term")
    assert offset_block.kind == "offset"
    assert offset_block.table.columns.tolist() == ["Term", "Relativity", "Weight"]
    table = offset_block.table.sort_values("Term")
    assert table["Term"].tolist() == [12.0, 36.0]
    np.testing.assert_allclose(table["Relativity"].to_numpy(), [1.0, 3.0])
    assert np.isclose(table["Weight"].sum(), w.sum())


def test_fit_offset_source_resolves_string_and_series_names():
    model, X, y, w, term, offset = _fit_term_offset_export_model()
    X_with_term = X.assign(term_months=term)

    from_column = build_rating_table_payload(
        model,
        X_with_term,
        y,
        sample_weight=w,
        offset=offset,
        offset_source="term_months",
    )
    from_series = build_rating_table_payload(
        model,
        X,
        y,
        sample_weight=w,
        offset=offset,
        offset_source=pd.Series(term, name="Policy Term"),
    )

    assert any(block.name == "term_months" for block in from_column.main_effects)
    assert any(block.name == "Policy Term" for block in from_series.main_effects)


def test_fit_offset_source_rejects_reserved_and_blank_names():
    model, X, y, w, term, offset = _fit_term_offset_export_model()

    for bad_name in ["", "   ", "Relativity", "Weight"]:
        with pytest.raises(ValueError, match="offset_name"):
            build_rating_table_payload(
                model,
                X,
                y,
                sample_weight=w,
                offset=offset,
                offset_source=term,
                offset_name=bad_name,
            )


def test_fit_offset_source_requires_name_for_unnamed_array():
    model, X, y, w, term, offset = _fit_term_offset_export_model()

    with pytest.raises(ValueError, match="offset_name is required"):
        build_rating_table_payload(
            model,
            X,
            y,
            sample_weight=w,
            offset=offset,
            offset_source=term,
        )


def test_fit_offset_source_rejects_inconsistent_mapping():
    model, X, y, w, term, offset = _fit_term_offset_export_model()
    bad_offset = offset.copy()
    bad_offset[term == 12.0] = 0.0
    bad_offset[np.flatnonzero(term == 12.0)[0]] = np.log(1.2)

    with pytest.raises(ValueError, match="maps to multiple offset multipliers"):
        build_rating_table_payload(
            model,
            X,
            y,
            sample_weight=w,
            offset=bad_offset,
            offset_source=term,
            offset_name="Term",
        )


def test_fit_offset_source_rejects_high_cardinality_source():
    """The cap still binds exactly where the caller asked for a lookup.

    Pinned to ``offset_kind="discrete"``: under ``"auto"`` this source now
    routes to the per-unit block instead of being refused, which is the point of
    that mode.  ``"discrete"`` is where the cap still means what its message
    says.
    """
    model, X, y, w, term, offset = _fit_term_offset_export_model(distinct_terms=40)

    with pytest.raises(ValueError, match="exceeding offset_max_exact_levels=20"):
        build_rating_table_payload(
            model,
            X,
            y,
            sample_weight=w,
            offset=offset,
            offset_source=term,
            offset_name="Term",
            offset_kind="discrete",
        )


def test_a_continuous_declared_offset_exports_one_per_unit_row():
    """The relation is known, so the block states it rather than sampling it.

    An offset's coefficient is 1 by construction: it has no standard error, no
    lambda and nothing estimated.  So a continuous offset is not a curve to
    approximate, it is a column to multiply by -- and the block that says so is
    one row, whatever the cardinality.
    """
    rng = np.random.default_rng(4)
    n = 6000
    sum_insured = np.round(rng.lognormal(11.0, 0.6, n), 2)
    X = pd.DataFrame({"region": rng.choice(["A", "B"], n), "sum_insured": sum_insured})
    offset = np.log(sum_insured)
    y = rng.poisson(np.exp(-11.5 + 0.25 * (X["region"] == "B") + offset)).astype(float)
    model = SuperGLM(
        family="poisson", selection_penalty=0.0, features={"region": Categorical(base="first")}
    )
    model.fit(X, y, offset=offset)

    payload = build_rating_table_payload(
        model, X, y, offset=offset, offset_source="sum_insured", offset_name="SumInsured"
    )

    block = next(b for b in payload.main_effects if b.kind == "offset_per_unit")
    assert block.table.columns.tolist() == ["SumInsured", "Relativity", "Weight"]
    assert block.table["SumInsured"].tolist() == ["per_unit"]
    # log(SumInsured) exponentiates to SumInsured, so the scale is exactly 1.
    assert block.table["Relativity"].iloc[0] == pytest.approx(1.0, abs=1e-12)


def test_a_two_level_offset_still_exports_as_a_lookup():
    """For a handful of levels a lookup IS the exact answer.

    Term in {12, 36} gives relativities 1 and 3.  Nothing about the per-unit
    block improves on that, and a consumer that can only join is better served
    by the two rows -- so 'auto' must not reach for the formula here.
    """
    model, X, y, w, term, offset = _fit_term_offset_export_model()

    payload = build_rating_table_payload(
        model,
        X,
        y,
        sample_weight=w,
        offset=offset,
        offset_source=term,
        offset_name="Term",
    )

    block = next(b for b in payload.main_effects if b.name == "Term")
    assert block.kind == "offset"
    assert sorted(block.table["Term"].tolist()) == [12.0, 36.0]


def test_a_per_unit_offset_refuses_a_column_it_is_not_proportional_to():
    """The block states one relation for every row, so it must verify one."""
    rng = np.random.default_rng(9)
    n = 3000
    sum_insured = np.round(rng.lognormal(11.0, 0.6, n), 2)
    mileage = rng.uniform(3000.0, 20000.0, n)
    X = pd.DataFrame({"sum_insured": sum_insured, "mileage": mileage})
    offset = np.log(sum_insured)
    y = rng.poisson(np.exp(-11.5 + offset)).astype(float)
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={})
    model.fit(X, y, offset=offset)

    with pytest.raises(ValueError, match="not proportional"):
        build_rating_table_payload(
            model, X, y, offset=offset, offset_source="mileage", offset_name="Mileage"
        )


def _fit_scaled_offset_model(divisor: float, *, bump: float):
    """A per-unit offset at a chosen SCALE, with one row off the relation.

    ``offset = log(sum_insured / divisor)`` puts the block's single
    ``Relativity`` at ``1 / divisor``, which is the only thing the two arms of
    the test change.  ``bump`` is a purely RELATIVE departure from the
    relation, so it means the same thing at either scale.
    """
    rng = np.random.default_rng(4)
    n = 3000
    sum_insured = np.round(rng.lognormal(11.0, 0.6, n), 2)
    X = pd.DataFrame({"sum_insured": sum_insured})
    offset = np.log(sum_insured / divisor)
    offset[0] += np.log1p(bump)
    y = rng.poisson(np.exp(-0.5 + offset - offset.mean())).astype(float)
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={})
    model.fit(X, y, offset=offset)
    return model, X, y, offset


@pytest.mark.parametrize("divisor, scale", [(1.0, 1.0), (1_000_000.0, 1e-6)])
def test_the_per_unit_relation_check_is_relative_at_every_scale(divisor, scale):
    """A scale-free claim needs a scale-free tolerance.

    ``np.allclose(exp(log_ratio), scale, rtol, atol)`` admits
    ``atol + rtol*scale``.  At ``scale = 1e-6`` the ``1e-12`` default atol is
    ``1e-6`` RELATIVE -- four orders looser than the ``1e-10`` rtol asked for --
    and it keeps loosening in proportion below that, on the one block whose
    entire claim is that it is exact.  Measured: the SAME 1e-8 departure is
    refused on ``log(SumInsured)`` and silently exported on
    ``log(SumInsured/1e6)``.  This is the argument ``_significant_digits``
    already makes for rounding (issue #303), applied to the check.
    """
    clean_model, clean_X, clean_y, clean_offset = _fit_scaled_offset_model(divisor, bump=0.0)

    payload = build_rating_table_payload(
        clean_model,
        clean_X,
        clean_y,
        offset=clean_offset,
        offset_source="sum_insured",
        offset_name="SumInsured",
        offset_kind="per_unit",
    )

    # The arm's scale is measured, not assumed: this is the number the check's
    # tolerance is anchored on, and it is the only difference between the arms.
    block = next(b for b in payload.main_effects if b.kind == "offset_per_unit")
    assert block.table["Relativity"].iloc[0] == pytest.approx(scale, rel=1e-12)

    model, X, y, offset = _fit_scaled_offset_model(divisor, bump=1e-8)

    with pytest.raises(OffsetRelationError, match="not proportional"):
        build_rating_table_payload(
            model,
            X,
            y,
            offset=offset,
            offset_source="sum_insured",
            offset_name="SumInsured",
            offset_kind="per_unit",
        )


def test_fit_offset_source_rejects_missing_source_values():
    model, X, y, w, term, offset = _fit_term_offset_export_model()
    source = term.copy()
    source[0] = np.nan

    with pytest.raises(ValueError, match="offset_source cannot contain missing values"):
        build_rating_table_payload(
            model,
            X,
            y,
            sample_weight=w,
            offset=offset,
            offset_source=source,
            offset_name="Term",
        )


def test_fit_offset_source_allows_non_bijective_mapping():
    model, X, y, w, _term, offset = _fit_term_offset_export_model()
    source = np.resize(np.array([-1.0, 1.0]), len(X))
    shared_offset = np.zeros(len(X), dtype=np.float64)

    payload = build_rating_table_payload(
        model,
        X,
        y,
        sample_weight=w,
        offset=shared_offset,
        offset_source=source,
        offset_name="Signed Source",
    )

    offset_block = next(block for block in payload.main_effects if block.name == "Signed Source")
    table = offset_block.table.sort_values("Signed Source")
    assert table["Signed Source"].tolist() == [-1.0, 1.0]
    np.testing.assert_allclose(table["Relativity"].to_numpy(), [1.0, 1.0])


def test_fit_offset_source_ignores_unused_categorical_levels():
    model, X, y, w, term, offset = _fit_term_offset_export_model()
    source = pd.Series(
        pd.Categorical(term, categories=[12.0, 36.0, 60.0]),
        name="Term",
    )

    payload = build_rating_table_payload(
        model,
        X,
        y,
        sample_weight=w,
        offset=offset,
        offset_source=source,
    )

    offset_block = next(block for block in payload.main_effects if block.name == "Term")
    table = offset_block.table.sort_values("Term")
    assert table["Term"].tolist() == [12.0, 36.0]
    np.testing.assert_allclose(table["Relativity"].to_numpy(), [1.0, 3.0])


def test_fit_offset_source_reordered_frame_requires_explicit_offset():
    model, X, y, w, term, _offset = _fit_term_offset_export_model()
    order = np.arange(len(X))[::-1]

    with pytest.raises(ValueError, match="Pass offset="):
        build_rating_table_payload(
            model,
            X.iloc[order].reset_index(drop=True),
            y[order],
            sample_weight=w[order],
            offset_source=term[order],
            offset_name="Term",
        )


def test_fit_offset_source_reordered_frame_uses_aligned_offset():
    model, X, y, w, term, offset = _fit_term_offset_export_model()
    order = np.arange(len(X))[::-1]

    payload = build_rating_table_payload(
        model,
        X.iloc[order].reset_index(drop=True),
        y[order],
        sample_weight=w[order],
        offset=offset[order],
        offset_source=term[order],
        offset_name="Term",
    )

    offset_block = next(block for block in payload.main_effects if block.name == "Term")
    table = offset_block.table.sort_values("Term")
    assert table["Term"].tolist() == [12.0, 36.0]
    np.testing.assert_allclose(table["Relativity"].to_numpy(), [1.0, 3.0])


def test_fit_offset_export_rejects_offset_for_model_fit_without_offset():
    model, X, y, w = _fit_export_model()

    with pytest.raises(ValueError, match="requires a model fitted with an offset"):
        build_rating_table_payload(
            model,
            X,
            y,
            sample_weight=w,
            offset=np.zeros(len(X)),
            offset_source=np.ones(len(X)),
            offset_name="Term",
        )


def test_fit_offset_export_with_released_fit_state_requires_explicit_offset():
    model, X, y, w, term, _offset = _fit_term_offset_export_model(retain_fit_state=False)

    with pytest.raises(ValueError, match="Pass offset="):
        build_rating_table_payload(
            model,
            X,
            y,
            sample_weight=w,
            offset_source=term,
            offset_name="Term",
        )


def test_fit_offset_export_rejects_non_log_link_model():
    rng = np.random.default_rng(989)
    n = 80
    X = pd.DataFrame({"score": rng.normal(size=n)})
    offset = np.resize(np.array([0.0, 1.0]), n)
    y = 1.0 + 0.5 * X["score"].to_numpy() + offset
    model = SuperGLM(
        family="gaussian",
        link="identity",
        selection_penalty=0.0,
        features={"score": Numeric()},
    )
    model.fit(X, y, offset=offset)

    with pytest.raises(ValueError, match="log-link models"):
        build_rating_table_payload(
            model,
            X,
            y,
            offset=offset,
            offset_source=np.exp(offset),
            offset_name="Offset Source",
        )


def test_rating_table_payload_passes_offset_to_discretization_impact(monkeypatch):
    model, X, y, w = _fit_export_model()
    offset = np.full(len(X), np.log(2.0), dtype=np.float64)
    model.fit(X, y, sample_weight=w, offset=offset)
    seen_offsets: list[np.ndarray | None] = []

    def fake_discretization_impact(_X, _y, sample_weight=None, **kwargs):
        seen_offsets.append(kwargs.get("offset"))
        table = pd.DataFrame(
            {
                "bin_from": [18.0],
                "bin_to": [80.0],
                "relativity": [1.0],
                "log_relativity": [0.0],
                "n_obs": [len(_X)],
                "sample_weight": [float(np.sum(sample_weight))],
            }
        )
        return type(
            "FakeDiscretizationResult",
            (),
            {
                "tables": {"age": table},
                # The double stands in for a whole ``DiscretizationResult``, so
                # it carries every mapping the sweep reads; a defaulting
                # ``getattr`` on the reader's side would have hidden a rename
                # here rather than surfacing it.
                "interaction_tables": {},
                "metrics": {
                    "deviance_original": 1.0,
                    "deviance_discretized": 1.0,
                    "deviance_change": 0.0,
                    "deviance_change_pct": 0.0,
                    "mean_abs_prediction_change_pct": 0.0,
                    "max_abs_prediction_change_pct": 0.0,
                    "prediction_correlation": 1.0,
                },
            },
        )()

    monkeypatch.setattr(model, "discretization_impact", fake_discretization_impact)

    build_rating_table_payload(model, X, y, sample_weight=w, offset=offset, n_bins=1)

    # Six ladder rungs plus the exported ``n_bins=1``, which the sweep folds in
    # so the sheet has a row about the table that shipped.
    assert len(seen_offsets) == 7
    for seen in seen_offsets:
        np.testing.assert_allclose(seen, offset)


def test_main_effect_blocks_keep_a_three_column_stride_and_their_number_formats(tmp_path):
    """Characterization test for the main-effects layout, written before it moved.

    ``write_rating_table_workbook`` places main-effect blocks at
    ``start_col = 1 + idx * 3`` and then applies number formats *globally* by
    ``cell.column % 3``.  Both are load-bearing and neither is announced by a
    named constant, so a block wider than three columns would silently overwrite
    its right-hand neighbour and take that neighbour's formats.

    This pins the layout as it stands so the piecewise block added afterwards can
    be shown not to have disturbed it: it must pass identically before and after
    that change.
    """
    stride = 3
    title_row = 5
    header_row = 7

    model, X, y, w = _fit_export_model()
    payload = build_rating_table_payload(model, X, y, sample_weight=w, n_bins=20)
    output = tmp_path / "characterization.xlsx"
    _write_workbook(payload, output)
    ws = load_workbook(output, data_only=True)["Rating Tables"]

    assert [(block.name, block.kind) for block in payload.main_effects] == [
        ("age", "continuous"),
        ("region", "categorical"),
        ("score", "numeric"),
    ]

    for idx, block in enumerate(payload.main_effects):
        start_col = 1 + idx * stride
        assert list(block.table.columns) == [block.name, "Relativity", "Weight"]

        title = ws.cell(row=title_row, column=start_col)
        assert title.value == block.name
        assert title.font.bold

        headers = [
            ws.cell(row=header_row, column=start_col + offset).value
            for offset in range(len(block.table.columns))
        ]
        assert headers == list(block.table.columns)

        # Every data row, not just the first: the format loop walks cells, so a
        # partial reformat is a real failure mode.
        # A numeric per-unit factor is raised to a power, so display ten decimal places.
        digits = "0.0000000000" if block.kind == "numeric" else "0.000000"
        for row in range(header_row + 1, header_row + 1 + len(block.table)):
            assert ws.cell(row=row, column=start_col + 1).number_format == digits
            assert ws.cell(row=row, column=start_col + 2).number_format == "#,##0.00"

        # The note row stays blank for splines and categoricals, while numeric blocks state their power rule.
        assert (ws.cell(row=title_row + 1, column=start_col).value is None) == (
            block.kind != "numeric"
        )

    # The stride itself, stated as a relation between neighbouring blocks rather
    # than as three hard-coded column letters.
    title_columns = [
        cell.column
        for cell in ws[title_row]
        if cell.value in {block.name for block in payload.main_effects}
    ]
    assert title_columns == [1 + idx * stride for idx in range(len(payload.main_effects))]


def test_excel_workbook_layout(tmp_path):
    model, X, y, w = _fit_export_model()
    output = tmp_path / "tables.xlsx"
    expected_summary = build_summary_export_payload(model)

    model.export_rating_tables(output, X, y, sample_weight=w, n_bins=20)

    wb = load_workbook(output, data_only=True)
    assert wb.sheetnames == ["Rating Tables", "Discretization Impact", "Model Summary"]
    ws = wb["Rating Tables"]
    assert ws["A2"].value == "Base"
    assert isinstance(ws["C2"].value, float)
    assert ws["A5"].value == "age"
    assert ws["A7"].value == "age"
    assert ws["B7"].value == "Relativity"
    assert ws["C7"].value == "Weight"
    assert ws["D5"].value == "region"
    assert ws["D7"].value == "region"
    assert ws["G5"].value == "score"
    assert ws["G7"].value == "score"

    impact_ws = wb["Discretization Impact"]
    headers = [impact_ws.cell(row=1, column=i).value for i in range(1, 12)]
    assert headers[:4] == ["n_bins", "exported", "feature", "actual_bins"]

    summary_ws = wb["Model Summary"]
    assert summary_ws["A1"].value == "Model Summary"
    assert summary_ws["A1"].font.bold
    assert summary_ws["A1"].font.sz == pytest.approx(14.0)
    assert summary_ws["A3"].value == "Fit and model overview"
    assert [summary_ws.cell(row=4, column=column).value for column in range(1, 4)] == [
        "Section",
        "Metric",
        "Value",
    ]
    assert set(summary_ws.tables) == {"ModelOverview", "TermInference"}
    assert summary_ws.freeze_panes == "A5"

    overview_table = summary_ws.tables["ModelOverview"]
    overview_bounds = range_boundaries(overview_table.ref)
    term_table = summary_ws.tables["TermInference"]
    term_min_col, term_min_row, term_max_col, term_max_row = range_boundaries(term_table.ref)
    assert term_min_row == overview_bounds[3] + 3
    term_headers = [
        summary_ws.cell(row=term_min_row, column=column).value
        for column in range(term_min_col, term_max_col + 1)
    ]
    assert term_headers == EXPECTED_SUMMARY_TERM_HEADERS

    overview = {row["Metric"]: row["Value"] for row in _table_records(summary_ws, "ModelOverview")}
    assert isinstance(overview["Observations"], int)
    assert not isinstance(overview["Observations"], bool)
    assert isinstance(overview["AIC"], float)
    assert isinstance(overview["Converged"], bool)

    terms = _table_records(summary_ws, "TermInference")
    assert [(row["Term"], row["Kind"]) for row in terms] == [
        (row.term, row.kind) for row in expected_summary.terms
    ]
    assert {row["Kind"] for row in terms} == {"coefficient", "level", "smooth"}
    assert summary_ws.cell(row=term_max_row + 3, column=1).value == "Notes"
    assert summary_ws.cell(row=term_max_row + 3, column=1).font.bold
    assert [
        summary_ws.cell(row=term_max_row + 4 + index, column=1).value
        for index in range(len(expected_summary.notes))
    ] == list(expected_summary.notes)
    assert all(
        "SuperGLM Results" not in str(cell.value) for row in summary_ws.iter_rows() for cell in row
    )
    assert summary_ws.column_dimensions["A"].width < 60


def test_summary_level_display_modes_do_not_change_collapsed_excel_export(tmp_path):
    model, X, y, w = _fit_export_model()
    session = EditorSession.from_model(
        model,
        terms=["region"],
        train_data=(X, y, w),
    )
    session.select_levels("region", ["B", "C"])
    collapsed = session.replace_with_collapsed_levels("region", method="fit")
    before_summary = build_summary_export_payload(collapsed)
    before_rating = build_rating_table_payload(collapsed, X, y, sample_weight=w)

    collapsed.summary(level_display="expanded")
    collapsed.summary(level_display="grouped")

    assert build_summary_export_payload(collapsed) == before_summary
    after_rating = build_rating_table_payload(collapsed, X, y, sample_weight=w)
    _assert_rating_payload_equal(after_rating, before_rating)

    region = next(block.table for block in before_rating.main_effects if block.name == "region")
    assert region["region"].tolist() == ["A", "B", "C"]
    expected_weights = X.assign(_weight=w).groupby("region", sort=False)["_weight"].sum()
    np.testing.assert_allclose(
        region["Weight"].to_numpy(),
        expected_weights.reindex(region["region"]).to_numpy(),
    )
    assert region.loc[region["region"] == "B", "Relativity"].iloc[0] == pytest.approx(
        region.loc[region["region"] == "C", "Relativity"].iloc[0]
    )

    output = tmp_path / "collapsed_summary_modes.xlsx"
    collapsed.export_rating_tables(output, X, y, sample_weight=w)
    workbook = load_workbook(output, data_only=True)
    summary_ws = workbook["Model Summary"]
    term_min_col, term_min_row, term_max_col, _ = range_boundaries(
        summary_ws.tables["TermInference"].ref
    )
    term_headers = [
        summary_ws.cell(row=term_min_row, column=column).value
        for column in range(term_min_col, term_max_col + 1)
    ]
    assert term_headers == EXPECTED_SUMMARY_TERM_HEADERS
    assert "Level group" not in term_headers
    assert "G1" not in {cell.value for row in summary_ws.iter_rows() for cell in row}

    rating_ws = workbook["Rating Tables"]
    assert [rating_ws.cell(row=7, column=column).value for column in range(4, 7)] == [
        "region",
        "Relativity",
        "Weight",
    ]
    workbook_region = pd.DataFrame(
        {
            "region": [rating_ws.cell(row=row, column=4).value for row in range(8, 11)],
            "Relativity": [rating_ws.cell(row=row, column=5).value for row in range(8, 11)],
            "Weight": [rating_ws.cell(row=row, column=6).value for row in range(8, 11)],
        }
    )
    pd.testing.assert_frame_equal(workbook_region, region.reset_index(drop=True))


def test_ordered_spline_workbook_keeps_only_global_inference(tmp_path):
    model, levels = _fit_ordered_export_model()
    summary = build_summary_export_payload(model)
    output = tmp_path / "ordered_summary.xlsx"

    _write_workbook(_workbook_payload(summary), output)

    summary_ws = load_workbook(output, data_only=True)["Model Summary"]
    rows = [row for row in _table_records(summary_ws, "TermInference") if row["Group"] == "band"]
    smooth_rows = [row for row in rows if row["Kind"] == "smooth"]
    level_rows = [row for row in rows if row["Kind"] == "level"]

    assert len(smooth_rows) == 1
    assert isinstance(smooth_rows[0]["P Value"], float)
    assert len(level_rows) == len(levels)
    for row in level_rows:
        assert row["Estimate"] is not None
        assert row["Std Error"] is not None
        assert row["CI Lower"] is not None
        assert row["CI Upper"] is not None
        assert row["Statistic"] is None
        assert row["P Value"] is None
        assert row["Significance"] in (None, "")


@fitted_once
def _fit_ordered_specials_export_model():
    rng = np.random.default_rng(20260805)
    ordered = [f"L{i}" for i in range(7)]
    codes = np.repeat(np.arange(len(ordered)), 90)
    band_ordered = np.asarray(ordered, dtype=object)[codes]
    x = codes / (len(ordered) - 1.0)
    eta_ordered = -0.8 + 0.9 * x
    band_missing = np.full(240, "MISSING", dtype=object)
    eta_missing = np.full(240, -0.8 - 0.5)
    band = np.concatenate([band_ordered, band_missing])
    eta = np.concatenate([eta_ordered, eta_missing])
    region = np.resize(np.array(["N", "S", "E"], dtype=object), band.size)
    weights = rng.uniform(0.6, 1.8, band.size)
    y = rng.poisson(np.exp(eta) * weights).astype(float)
    X = pd.DataFrame({"band": band, "region": region})
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={
            "band": OrderedCategorical(
                order=ordered,
                specials=["MISSING"],
                base="first",
                basis=Spline(kind="ps", k=5),
            ),
            "region": Categorical(base="N"),
        },
    )
    model.fit(X, y, sample_weight=weights)
    return model, X, y, weights, ordered


def test_summary_sheet_marks_a_term_that_contains_free_levels():
    # False today: a specials term's group row is Kind="smooth", identical to
    # a term with no specials, so the workbook records nothing about free
    # levels. Also pins that the Wood note survives the new kind value.
    model, _, _, _, _ = _fit_ordered_specials_export_model()
    payload = build_summary_export_payload(model)
    band_rows = [row for row in payload.terms if row.group == "band"]

    marked = [row for row in band_rows if row.kind == "smooth+free"]
    assert len(marked) == 1
    assert marked[0].term == "band"
    assert isinstance(marked[0].p_value, float)
    assert not [row for row in band_rows if row.kind == "smooth"]
    assert "Smooth p-values use Wood (2013) Bayesian tests." in payload.notes


def test_summary_sheet_marks_the_free_level_row_itself():
    # False today: every level row is Kind="level", so the workbook cannot say
    # WHICH level was fitted free. export/summary.py:301 already emits one row
    # per level (test_rating_table_export.py:1325-1348 pins that), so this is
    # the kind string alone — no new column and no rating-sheet change.
    model, _, _, _, ordered = _fit_ordered_specials_export_model()
    payload = build_summary_export_payload(model)
    level_rows = [
        row for row in payload.terms if row.group == "band" and row.kind in {"level", "free level"}
    ]

    assert [row.term for row in level_rows] == [f"band[{level}]" for level in [*ordered, "MISSING"]]
    assert [row.kind for row in level_rows] == ["level"] * len(ordered) + ["free level"]
    free_row = level_rows[-1]
    assert free_row.estimate is not None
    assert free_row.std_error is not None
    assert free_row.p_value is None


def test_summary_sheet_level_kinds_are_unchanged_without_specials():
    # Guards the width/format contract the other direction: a term with no
    # specials must keep every level row at Kind="level".
    model, levels = _fit_ordered_export_model()
    payload = build_summary_export_payload(model)
    level_rows = [
        row for row in payload.terms if row.group == "band" and row.kind in {"level", "free level"}
    ]

    assert [row.kind for row in level_rows] == ["level"] * len(levels)


def test_specials_workbook_keeps_summary_columns_and_rating_block_layout(tmp_path):
    # False today: nothing exercises a specials model through the workbook, so
    # neither the fixed Summary header set nor the 3-column rating blocks are
    # pinned against a marker column creeping onto the rating sheet.
    model, X, y, weights, _ = _fit_ordered_specials_export_model()
    output = tmp_path / "specials.xlsx"

    model.export_rating_tables(output, X, y, sample_weight=weights, n_bins=20)

    wb = load_workbook(output, data_only=True)
    summary_ws = wb["Model Summary"]
    term_min_col, term_min_row, term_max_col, _ = range_boundaries(
        summary_ws.tables["TermInference"].ref
    )
    term_headers = [
        summary_ws.cell(row=term_min_row, column=column).value
        for column in range(term_min_col, term_max_col + 1)
    ]
    assert term_headers == EXPECTED_SUMMARY_TERM_HEADERS
    kinds = {row["Kind"] for row in _table_records(summary_ws, "TermInference")}
    assert "smooth+free" in kinds
    assert "free level" in kinds

    rating_ws = wb["Rating Tables"]
    assert rating_ws["A5"].value == "band"
    assert [rating_ws.cell(row=7, column=column).value for column in range(1, 4)] == [
        "band",
        "Relativity",
        "Weight",
    ]
    # Block 2 must still start at column 4: excel.py:176 keys start_col and
    # excel.py:186/188 key number formats on a 3-column stride.
    assert rating_ws["D5"].value == "region"
    assert [rating_ws.cell(row=7, column=column).value for column in range(4, 7)] == [
        "region",
        "Relativity",
        "Weight",
    ]


def test_excel_workbook_writes_to_binary_stream():
    summary = SummaryExportPayload(
        overview=(SummaryOverviewRow("Fit", "Observations", 12),),
        terms=(
            SummaryTermRow(
                term="Intercept",
                group="",
                kind="coefficient",
                estimate=0.25,
                std_error=0.1,
                statistic=2.5,
                statistic_type="z",
                p_value=0.012,
                ci_lower=0.05,
                ci_upper=0.45,
                edf=None,
                smoothing_lambda=None,
                active=True,
                significance="*",
                warning="",
            ),
        ),
        notes=("Typed workbook stream.",),
    )
    target = BytesIO()

    _write_workbook(_workbook_payload(summary), target)

    assert not target.closed
    target.seek(0)
    wb = load_workbook(target, data_only=True)
    assert wb.sheetnames == ["Rating Tables", "Discretization Impact", "Model Summary"]
    assert set(wb["Model Summary"].tables) == {"ModelOverview", "TermInference"}


def test_excel_workbook_empty_terms_has_valid_blank_table_row():
    summary = SummaryExportPayload(
        overview=(SummaryOverviewRow("Fit", "Observations", 0),),
        terms=(),
        notes=(),
    )
    target = BytesIO()

    _write_workbook(_workbook_payload(summary), target)

    target.seek(0)
    summary_ws = load_workbook(target, data_only=True)["Model Summary"]
    table = summary_ws.tables["TermInference"]
    min_col, min_row, max_col, max_row = range_boundaries(table.ref)
    assert max_row == min_row + 1
    assert [
        summary_ws.cell(row=max_row, column=column).value for column in range(min_col, max_col + 1)
    ] == [None] * 15


def test_excel_workbook_includes_fit_offset_multiplier(tmp_path):
    model, X, y, w = _fit_offset_export_model(distinct_terms=2)
    output = tmp_path / "tables_with_offset.xlsx"

    model.export_rating_tables(output, X, y, sample_weight=w)

    ws = load_workbook(output, data_only=True)["Rating Tables"]
    assert ws["D5"].value == "Offset Multiplier"
    assert ws["D7"].value == "Offset Multiplier"
    assert ws["E7"].value == "Relativity"
    assert sorted([ws["D8"].value, ws["D9"].value]) == [1.0, 3.0]


def test_excel_workbook_includes_source_aware_fit_offset(tmp_path):
    model, X, y, w, term, offset = _fit_term_offset_export_model(distinct_terms=2)
    output = tmp_path / "tables_with_source_offset.xlsx"

    model.export_rating_tables(
        output,
        X,
        y,
        sample_weight=w,
        offset=offset,
        offset_source=term,
        offset_name="Term",
    )

    ws = load_workbook(output, data_only=True)["Rating Tables"]
    assert ws["D5"].value == "Term"
    assert ws["D7"].value == "Term"
    assert ws["E7"].value == "Relativity"
    assert sorted([ws["D8"].value, ws["D9"].value]) == [12.0, 36.0]
    rows = sorted(
        [(ws["D8"].value, ws["E8"].value), (ws["D9"].value, ws["E9"].value)],
        key=lambda row: row[0],
    )
    assert [row[0] for row in rows] == [12.0, 36.0]
    np.testing.assert_allclose([row[1] for row in rows], [1.0, 3.0])


def _fit_per_unit_offset_and_numeric_model():
    """One model whose workbook carries a ``Numeric`` block AND a per-unit offset.

    Both render as ``<name> | per_unit | Relativity | Weight`` and neither
    writes its ``kind`` anywhere on the sheet, so the fixture is what makes the
    ambiguity below a real one rather than a hypothetical.
    """
    rng = np.random.default_rng(4242)
    n = 400
    sum_insured = np.round(rng.lognormal(11.0, 0.6, n), 2)
    X = pd.DataFrame(
        {
            "region": rng.choice(["A", "B"], n),
            "score": rng.normal(0.0, 1.0, n),
            "sum_insured": sum_insured,
        }
    )
    offset = np.log(sum_insured)
    eta = -11.5 + 0.25 * (X["region"].to_numpy() == "B") + 0.1 * X["score"].to_numpy() + offset
    y = rng.poisson(np.exp(eta)).astype(float)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"region": Categorical(base="first"), "score": Numeric()},
    )
    model.fit(X, y, offset=offset)
    return model, X, y, offset


@pytest.mark.parametrize("declared", [False, True])
def test_a_per_unit_offset_block_states_its_multiply_rule_in_the_workbook(tmp_path, declared):
    """A numeric block and this one look identical and score differently.

    numeric is Relativity ** x; a per-unit offset is Relativity * x.  The kind
    is not written to the sheet, so without a note a consumer holding the
    workbook cannot tell which rule to apply to a row keyed 'per_unit'.

    Both flavours of the block are swept because both are ambiguous in the same
    way: the declared one is named after a column the caller chose and looks
    exactly like a feature block, and the undeclared one is the default for a
    continuous offset, which is what made this reachable.
    """
    model, X, y, offset = _fit_per_unit_offset_and_numeric_model()
    declaration = {"offset_source": "sum_insured", "offset_name": "SumInsured"} if declared else {}

    payload = build_rating_table_payload(model, X, y, offset=offset, **declaration)
    output = tmp_path / "per_unit_offset.xlsx"
    model.export_rating_tables(output, X, y, offset=offset, **declaration)
    ws = load_workbook(output, data_only=True)["Rating Tables"]

    starts = dict(
        zip(
            [b.name for b in payload.main_effects], _main_effect_start_columns(payload.main_effects)
        )
    )
    per_unit = next(b for b in payload.main_effects if b.kind == "offset_per_unit")
    numeric = next(b for b in payload.main_effects if b.kind == "numeric")
    assert per_unit.name == ("SumInsured" if declared else "Offset Multiplier")

    # The ambiguity, measured rather than asserted from the source: the two
    # blocks are the same shape, the same key, and the sheet says nothing about
    # which arithmetic each one takes.
    assert list(per_unit.table.columns)[1:] == list(numeric.table.columns)[1:]
    assert per_unit.table.iloc[:, 0].tolist() == numeric.table.iloc[:, 0].tolist() == ["per_unit"]

    note = ws.cell(row=_MAIN_EFFECT_NOTE_ROW, column=starts[per_unit.name]).value
    assert note is not None, "the per-unit offset block carries no note at all"
    assert "multiply" in note.lower()
    assert per_unit.name in note
    assert "power" in note.lower(), "the rule it is NOT is half of what makes the note useful"
    # The numeric block states the power rule rather than the multiply rule.
    power = ws.cell(row=_MAIN_EFFECT_NOTE_ROW, column=starts[numeric.name]).value
    assert "factor = Relativity ^ score" in power and "multiply" not in power.lower()
    for block in (per_unit, numeric):
        cell = ws.cell(row=_MAIN_EFFECT_HEADER_ROW + 1, column=starts[block.name] + 1)
        assert cell.number_format == "0.0000000000"


def test_interactions_start_two_blank_rows_below_main_effects(tmp_path):
    rng = np.random.default_rng(321)
    n = 400
    X = pd.DataFrame(
        {
            "region": rng.choice(["A", "B", "C"], n),
            "type": rng.choice(["X", "Y"], n),
        }
    )
    y = rng.poisson(1.0 + 0.2 * (X["region"] == "B")).astype(float)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"region": Categorical(base="first"), "type": Categorical(base="first")},
        interactions=[("region", "type")],
    )
    model.fit(X, y)
    output = tmp_path / "interaction.xlsx"

    model.export_rating_tables(output, X, y)

    ws = load_workbook(output, data_only=True)["Rating Tables"]
    main_last_row = (
        8
        + max(len(block.table) for block in build_rating_table_payload(model, X, y).main_effects)
        - 1
    )
    interaction_title_row = main_last_row + 3
    assert ws.cell(row=interaction_title_row - 1, column=1).value is None
    assert ws.cell(row=interaction_title_row, column=1).value == "region:type"


def test_continuous_interaction_export_uses_selected_bins():
    rng = np.random.default_rng(456)
    n = 500
    X = pd.DataFrame(
        {
            "age": rng.uniform(18, 80, n),
            "vehicle_age": rng.uniform(0, 20, n),
        }
    )
    eta = (
        -1.0
        + 0.08 * np.sin(X["age"].to_numpy() / 9.0)
        + 0.05 * np.cos(X["vehicle_age"].to_numpy() / 4.0)
        + 0.03 * (X["age"].to_numpy() - 45.0) * (X["vehicle_age"].to_numpy() - 8.0) / 100.0
    )
    y = rng.poisson(np.exp(eta)).astype(float)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={
            "age": Spline(n_knots=7),
            "vehicle_age": Spline(n_knots=6),
        },
        interactions=[("age", "vehicle_age")],
    )
    model.fit(X, y)

    payload = build_rating_table_payload(model, X, y, n_bins=12)

    interaction = next(block for block in payload.interactions if block.name == "age:vehicle_age")
    assert interaction.table.shape == (12, 13)
    assert interaction.table.columns[0] == "age"
    assert np.isfinite(interaction.table.iloc[:, 1:].to_numpy(dtype=float)).all()


def test_export_rejects_unsupported_format(tmp_path):
    model, X, y, w = _fit_export_model()
    with pytest.raises(ValueError, match="Unsupported rating table export format"):
        model.export_rating_tables(tmp_path / "tables.csv", X, y, sample_weight=w)


def test_export_validates_lengths(tmp_path):
    model, X, y, w = _fit_export_model()
    with pytest.raises(ValueError, match="same length"):
        model.export_rating_tables(tmp_path / "tables.xlsx", X.iloc[:-1], y, sample_weight=w)


def test_summary_sheet_keeps_a_deselected_smooth_inactive():
    # False today. `active` asks whether ANY source group of the row survived
    # selection, and an OrderedCategorical specials term contributes two: the
    # penalized spline block and the special block, which is built
    # `penalized=False` and is therefore never deselected. So the workbook marks
    # the smooth row active even when the spline was dropped -- and it disagrees
    # with model.summary(), which reports the same row inactive and suppresses
    # its Wood statistics (coef_tables.py, fixed for the summary path only).
    #
    # The exported workbook is the artefact that leaves the building, so the two
    # must not say different things about whether a term is in the model.
    from tests.test_ordered_categorical_inference import (
        _fit_deselected_spline_with_live_special,
        _smooth_row,
    )

    model = _fit_deselected_spline_with_live_special()
    assert set(model.result.rank_info.selected_group_names) == {"band:special"}
    assert _smooth_row(model.summary()).active is False

    payload = build_summary_export_payload(model)
    smooth_row = next(
        row for row in payload.terms if row.group == "band" and row.kind == "smooth+free"
    )
    assert smooth_row.active is False

    # The free level is still fitted, so its own row must stay active: this is
    # about the smooth, not about suppressing the one estimate the term made.
    level_rows = [row for row in payload.terms if row.group == "band" and row.kind != "smooth+free"]
    assert any(row.active for row in level_rows)


def test_summary_sheet_keeps_dropped_smooth_level_rows_inactive():
    # The other half of the active-flag fix. Scoping the smooth GROUP row to the
    # spline block left the LEVEL rows still ORing over every source group, and
    # `_source_groups_for_row` returns both `band` and `band:special` for a row
    # like `band[L0]`. So when selection drops the spline, every smoothed level
    # is still exported active -- inheriting it from the free special, which is
    # the one part of the term that survived. Only a level actually fitted free
    # may take its activity from the special block.
    from tests.test_ordered_categorical_inference import (
        _fit_deselected_spline_with_live_special,
    )

    model = _fit_deselected_spline_with_live_special()
    assert set(model.result.rank_info.selected_group_names) == {"band:special"}

    payload = build_summary_export_payload(model)
    band = [row for row in payload.terms if row.group == "band"]
    free = [row for row in band if row.kind == "free level"]
    smooth_levels = [row for row in band if row.kind == "level"]

    assert free and smooth_levels, "fixture must produce both row kinds"
    assert all(row.active for row in free), "the special is still fitted"
    assert not any(row.active for row in smooth_levels), (
        "smoothed levels are no longer fitted once the spline block is dropped"
    )


def test_summary_sheet_level_activity_filter_fails_closed_on_a_renamed_field():
    # The test above pins the BEHAVIOUR; this pins that the behaviour cannot be
    # undone silently. The filter used to read
    # `getattr(group, "subgroup_type", None) != "special"`, which fails OPEN:
    # rename the field and `None != "special"` holds for every group, so the
    # filter becomes a no-op and every smoothed level row goes straight back to
    # inheriting activity from the special block -- the regression above,
    # restored by a rename, with the suite still green.
    #
    # Simulate the rename by hiding the attribute on the model's groups and
    # assert the export REFUSES rather than quietly reverting. The compact
    # summary is built first, off the untouched model, so only the level-row
    # activity filter sees the renamed groups.
    from superglm.export.summary import _adapt_compact_summary, _term_rows
    from tests.test_ordered_categorical_inference import (
        _fit_deselected_spline_with_live_special,
    )

    model = _fit_deselected_spline_with_live_special()
    source = _adapt_compact_summary(model.summary(detail="compact"))

    class _Renamed:
        """A GroupSlice whose `subgroup_type` has been renamed away."""

        def __init__(self, group):
            self._group = group
            self.block_type = group.subgroup_type

        def __getattr__(self, name):
            if name == "subgroup_type":
                raise AttributeError(name)
            return getattr(self._group, name)

    # Sanity: the untouched model does produce inactive smoothed level rows, so
    # a silent revert really would be visible here.
    baseline = _term_rows(model, source)
    assert not any(row.active for row in baseline if row.group == "band" and row.kind == "level")

    model._groups = [_Renamed(group) for group in model._groups]
    with pytest.raises(AttributeError, match="subgroup_type"):
        _term_rows(model, source)


# Ten significant digits, i.e. 5e-10 relative.  This bounds only what a HUMAN
# reads off the sheet: the stored value is exact and every reconstruction reads
# that, so a display format cannot move a premium.  It is the number that
# multiplies every row of the tariff, though, so a reader who cannot reconcile
# it to ten digits cannot check the workbook at all.  (The bin boundaries and
# axis values beside it are printed at full round-trip precision, because those
# are keys a consumer converts back to floats rather than numbers a reader
# reads -- see ``_format_number``.)
_REQUIRED_BASE_PRECISION = 5e-10

# Bases spanning the magnitudes a fitted intercept actually reaches.  A Poisson
# claim-frequency model sits around ``exp(-3)`` = 5%; ``exp(-14)`` is the
# near-1e-6 case ``excel.py`` cites as its reason for not using a fixed-decimal
# mask; ``exp(8)`` is a severity model's scale.  These are the magnitudes the
# format has to hold precision at, and testing one of them tests nothing.
_BASE_MAGNITUDES = [math.exp(k) for k in (8.0, 2.0, -1.0, -3.0, -5.0, -9.0, -14.0)]


@pytest.mark.parametrize("centering", ["native", "mean"])
def test_the_base_relativity_cell_is_rendered_at_full_precision(tmp_path, centering):
    """The one cell that multiplies every row must not render at two decimals.

    ``C2`` is column 3, so the global number-format loop's ``column % 3 == 0``
    arm claims it and formats it ``#,##0.00``.  The stored value stays exact,
    which is why no reader of the file object ever noticed: ``float(ws["C2"])``
    is right and every reconstruction test passes.  A human reading or
    copy-pasting the sheet sees the rounded number, and the base multiplies the
    entire tariff -- measured 0.3719954211385351 displaying as 0.37, a 5.4e-03
    relative error on every risk.  Under ``centering="mean"`` that cell also
    carries the whole transferred centering constant, so it is exactly the
    number a consumer would reconcile two exports with.

    The assertion is on what the format RESOLVES, not on how it is spelled, so
    the cell is rendered here the way Excel would and the result compared to
    the stored value.
    """
    model, X, y, w = _fit_export_model()
    output = tmp_path / f"base-{centering}.xlsx"
    model.export_rating_tables(output, X, y, sample_weight=w, n_bins=20, centering=centering)

    cell = load_workbook(output)["Rating Tables"]["C2"]
    stored = float(cell.value)
    assert stored > 0.0
    displayed = _as_excel_renders(stored, cell.number_format)
    assert displayed == pytest.approx(stored, rel=_REQUIRED_BASE_PRECISION), (
        f"base {stored!r} renders as {displayed!r} under number_format {cell.number_format!r}"
    )


@pytest.mark.parametrize("base", _BASE_MAGNITUDES)
def test_the_base_cell_holds_its_precision_at_every_magnitude_a_fit_reaches(tmp_path, base):
    """The precision has to survive the magnitude, not just the fixture's base.

    The fixture above happens to land near 0.37.  A format can hold ten
    significant digits there and lose them three decades down -- which is
    exactly what ``General`` does, because ECMA-376 Part 1 s18.8.30 budgets it
    in DISPLAY CHARACTERS ("max overall length for cell display is 11, not
    including negative sign, but includes leading zeros and decimal
    separator"), not in significant digits.  Leading zeros are charged to the
    same budget as digits, so the guarantee decays as the base shrinks: at
    ``exp(-3)`` = 0.049787068367863944 the eleven characters buy eight
    significant digits and a 7.4e-09 error, fifteen times the tolerance.

    So the base is swept over the magnitudes a fitted intercept reaches.  The
    payload is rebuilt with each one rather than fitted to it -- reaching
    ``exp(-14)`` by fitting would need a response nobody writes -- and it goes
    through the real renderer, so this pins the shipped format and not a copy
    of it.
    """
    model, X, y, w = _fit_export_model()
    payload = build_rating_table_payload(model, X, y, sample_weight=w, n_bins=20)
    output = tmp_path / f"base-{base:.3e}.xlsx"
    _write_workbook(replace(payload, base_relativity=base), output)

    cell = load_workbook(output)["Rating Tables"]["C2"]
    # The STORED value, which is what a reconstruction reads.  Not bit-exact:
    # the sheet serialises a float at sixteen significant digits where round-
    # tripping a float64 takes seventeen, so a value can come back one ulp
    # away.  Sixteen digits is 5e-16 relative at worst; 1e-15 is twice that,
    # and six orders of magnitude inside what this test is really about.
    assert float(cell.value) == pytest.approx(base, rel=1e-15)
    displayed = _as_excel_renders(base, cell.number_format)
    assert displayed is not None, (
        f"number_format {cell.number_format!r} leaves the rendering of {base!r} "
        "undetermined by ECMA-376, so no precision can be claimed for it"
    )
    assert displayed == pytest.approx(base, rel=_REQUIRED_BASE_PRECISION), (
        f"base {base!r} renders as {displayed!r} under number_format {cell.number_format!r}"
    )


# Bases whose ``str()`` is SHORT: exactly ``1.0``, a round ``0.5`` or ``100.0``,
# and a value near the smallest base the export admits, whose ``str`` is the
# six characters ``1e-300``.  ``_autosize`` measures ``str(cell.value)``, the
# base cell is in the column it sizes, and the floor is 12 -- so the column is
# too narrow precisely when the base's raw ``str`` is short and nothing longer
# shares the column.  A base like ``exp(-3)`` prints as twenty characters and
# pulls the column to 22 on its own, which is why the precision sweep above,
# which only ever used such bases, never saw this.
_SHORT_STR_BASES = [1.0, 0.5, 100.0, 1e-300]


@pytest.mark.parametrize("base", _SHORT_STR_BASES)
def test_the_base_relativity_cell_is_wide_enough_to_render(tmp_path, base):
    """A cell Excel renders as ``########`` is a cell nobody can check.

    The base carries eleven significant digits by number format, which is the
    whole point of that format; the rendering is sixteen characters wide, and
    seventeen at a three-digit exponent.  ``_autosize`` sizes a column from
    ``str(cell.value)`` -- the RAW float, not the format -- so the width it
    picks has nothing to do with what the cell will display (issue #290).

    Sized here with no main-effect block, which is both the shape the issue
    names -- an intercept-only export -- and the strongest form of the claim:
    the base cell must fit its own rendering on its own merits, not because a
    neighbouring ``Weight`` column happened to be long.  Measured against the
    unfixed renderer: 12 for every base here, against renderings of 16 and 17
    characters; and 20 for the same bases with the fixture's blocks present,
    which is why this is reachable rather than universal.

    Cosmetic and loud rather than silent: the stored value is exact and every
    reconstruction in this suite is unaffected.  It is worth pinning because
    this is the one cell the mean-centering fix exists to make trustworthy, and
    a reader who cannot see it cannot check it.

    Asserted against the width the FORMAT needs, derived from the format string
    rather than from the observed column width, so it stays true if either
    moves.
    """
    model, X, y, w = _fit_export_model()
    payload = build_rating_table_payload(model, X, y, sample_weight=w, n_bins=20)
    output = tmp_path / f"width-{base:.3e}.xlsx"
    _write_workbook(
        replace(payload, main_effects=[], interactions=[], base_relativity=base), output
    )

    ws = load_workbook(output)["Rating Tables"]
    cell = ws["C2"]
    assert cell.number_format == _BASE_RELATIVITY_NUMBER_FORMAT

    mantissa = _BASE_RELATIVITY_NUMBER_FORMAT.split("E")[0]
    decimals = len(mantissa.split(".")[-1]) if "." in mantissa else 0
    rendered = f"{float(cell.value):.{decimals}E}"
    assert len(rendered) >= 16, "the format really is wider than the autosize floor of 12"

    width = ws.column_dimensions[cell.column_letter].width
    assert width >= len(rendered), (
        f"base {base!r} renders as {rendered!r} ({len(rendered)} characters) in a column "
        f"{width} wide, so Excel shows ########"
    )


def test_every_block_key_column_is_wide_enough_for_the_keys_it_carries(tmp_path):
    """The same failure as the base cell, one column over, and quieter.

    ``_autosize`` caps at 36 characters. That cap is a readability limit for
    prose -- the summary sheet's wrapped ``Notes`` column depends on it -- and a
    block's KEY column is not prose. Once the bin boundaries are printed at
    round-trip precision an interval pair runs to 40 characters on this
    fixture, so the column is clipped.

    Excel clips rather than overflows, because the neighbouring ``Relativity``
    column is populated on every row. The reader therefore sees
    ``[20.463050119288255, 23.16627506`` -- which still reads as an interval,
    with a plausible and *wrong* right edge. That is worse than ``########``:
    hash marks announce themselves, a truncated number does not.

    Asserted for every block, not only the binned one, so a future block kind
    with a long key is covered; and against the content of the column rather
    than against 36 or 40, so it survives either number moving.
    """
    model, X, y, w = _fit_export_model()
    payload = build_rating_table_payload(model, X, y, sample_weight=w, n_bins=20)
    output = tmp_path / "keys.xlsx"
    _write_workbook(payload, output)
    ws = load_workbook(output)["Rating Tables"]

    binned = [block for block in payload.main_effects if block.kind == "continuous"]
    assert binned, "the fixture carries a block whose keys are interval strings"

    for idx, block in enumerate(payload.main_effects):
        letter = ws.cell(row=1, column=1 + idx * 3).column_letter
        longest = max(len(str(cell.value)) for cell in ws[letter] if cell.value is not None)
        width = ws.column_dimensions[letter].width
        assert width >= longest, (
            f"block {block.name!r} key column {letter} is {width} wide against a "
            f"{longest}-character cell, so Excel truncates the key"
        )

    # And the fixture really does exceed the prose cap, or this measures nothing.
    key_letter = ws.cell(row=1, column=1).column_letter
    assert max(len(str(c.value)) for c in ws[key_letter] if c.value is not None) > 36


def test_the_formats_this_cell_did_not_get_would_each_have_lost_the_precision():
    """The chosen format has to beat the alternatives, or the choice is arbitrary.

    Without this, ``_as_excel_renders`` could model anything at all and the
    test above would still pass on a fixture whose base happens to be benign.
    Each rejected candidate is required to miss the tolerance somewhere in the
    swept range, so the format actually shipped is the one that survives it.
    """

    def worst(number_format: str) -> float:
        errors = []
        for base in _BASE_MAGNITUDES:
            displayed = _as_excel_renders(base, number_format)
            if displayed is None:
                return math.inf  # not even determined -- strictly worse than wrong
            errors.append(abs(displayed - base) / base)
        return max(errors)

    # What the global ``column % 3 == 0`` arm would have left on C2.
    assert worst("#,##0.00") > _REQUIRED_BASE_PRECISION
    # The piecewise columns' fixed-decimal mask: fine for a log relativity,
    # which is bounded, and hopeless for an unbounded exp().
    assert worst(_PIECEWISE_NUMBER_FORMAT) > _REQUIRED_BASE_PRECISION
    # ``General``, whose eleven characters are spent on leading zeros.
    assert worst("General") > _REQUIRED_BASE_PRECISION

    # And the one that shipped clears it everywhere.
    assert worst(_BASE_RELATIVITY_NUMBER_FORMAT) <= _REQUIRED_BASE_PRECISION


# Excel's ``General`` is budgeted in display characters, not significant
# digits: ECMA-376 Part 1 s18.8.30, "Floating point rule: For general
# formatting in cells, max overall length for cell display is 11, not including
# negative sign, but includes leading zeros and decimal separator."
_GENERAL_DISPLAY_CHARACTERS = 11
# The same clause switches ``General`` to exponential once the decimal exponent
# drops below -3, and pins no digit count for that branch -- display is left
# "based on the available cell width".  Below this exponent ``General`` is
# therefore not modellable, which is the point: a precision guarantee cannot be
# built on it.
_GENERAL_SCIENTIFIC_BELOW_EXPONENT = -3


def _as_excel_renders(value: float, number_format: str) -> float | None:
    """The value a reader gets back off the sheet, for the formats used here.

    ``None`` means the format's rendering of this value is not determined by
    ECMA-376 -- which disqualifies it from carrying a precision claim just as
    surely as rendering it wrongly would.
    """
    if number_format == "General":
        return _as_general_renders(value)
    mantissa = number_format.split("E")[0]
    if "E+" in number_format or "E-" in number_format:
        # ``0.0000000000E+00``: the zeros left of the ``E`` are mantissa digit
        # placeholders, so the rendering is fixed-significand scientific.
        decimals = len(mantissa.split(".")[-1]) if "." in mantissa else 0
        return float(f"{value:.{decimals}E}")
    decimals = len(number_format.split(".")[-1]) if "." in number_format else 0
    return round(value, decimals)


def _as_general_renders(value: float) -> float | None:
    """``General``, per ECMA-376's eleven-CHARACTER budget.

    The budget is spent on the leading ``0``, the decimal separator and every
    leading zero before it reaches a significant digit, which is why the
    significant digits it delivers fall as the value does:

        0.36787944117144233 -> ``0.367879441``  9 sig digits, 4.7e-10
        0.049787068367863944 -> ``0.049787068``  8 sig digits, 7.4e-09
        0.006737946999085467 -> ``0.006737947``  7 sig digits, 1.4e-10
    """
    if value == 0.0:
        return 0.0
    exponent = math.floor(math.log10(abs(value)))
    if exponent < _GENERAL_SCIENTIFIC_BELOW_EXPONENT:
        return None
    integer_characters = max(exponent + 1, 1)
    decimals = max(_GENERAL_DISPLAY_CHARACTERS - integer_characters - 1, 0)
    return float(f"{value:.{decimals}f}")


def test_a_discrete_offset_level_is_certified_relative_to_its_own_multiplier():
    """An absolute tolerance certifies a lookup that mis-rates by 40%.

    The old absolute tolerance dominated at a multiplier near it: the check
    ``atol + rtol*representative`` is the floor, so multipliers of
    1e-13 and 2e-13 in one level both sit within 1e-12 of their geometric mean
    and the level is published as exact, mis-rating its rows by 41.4% and
    29.3%.  A multiplier is a scale-free quantity, so the only meaningful
    tolerance is relative to the representative -- the same argument that
    already governs the per-unit branch, applied to its sibling.
    """
    rng = np.random.default_rng(2)
    n = 400
    multiplier = np.where(np.arange(n) % 2 == 0, 1e-13, 2e-13)
    X = pd.DataFrame({"region": rng.choice(["A", "B"], n), "lvl": np.full(n, "L1", dtype=object)})
    offset = np.log(multiplier)
    y = rng.poisson(0.5, n).astype(float)
    model = SuperGLM(
        family="poisson", selection_penalty=0.0, features={"region": Categorical(base="first")}
    )
    model.fit(X, y, offset=offset)

    with pytest.raises(ValueError, match="multiple offset multipliers"):
        build_rating_table_payload(
            model,
            X,
            y,
            offset=offset,
            offset_source="lvl",
            offset_name="Lvl",
            offset_kind="discrete",
        )


def test_the_documented_formula_is_nan_on_an_unbounded_row():
    """Zero higher coefficients do NOT make a tail row evaluable.

    The plausible reading -- b = c = d = 0, so u cannot matter -- is wrong, and
    it was written into this module's own comments before it was measured. On
    the leading row u = (x - -inf) / (lower - -inf) is inf/inf, which is nan,
    and IEEE arithmetic carries nan straight through 0 * u. A consumer applying
    the polynomial uniformly gets nan on exactly the rows that price the
    extremes of the book.

    Pinned as arithmetic rather than as prose so the note, the guide and the
    docstrings cannot drift back to the comfortable claim: the branch is load
    bearing, and this is the measurement that says so.
    """
    model, X, y, w = _fit_export_model()

    payload = build_rating_table_payload(model, X, y, sample_weight=w, continuous_kind="ppform")
    block = next(b for b in payload.main_effects if b.kind == "continuous_ppform")
    lower, upper = _interval_bounds(block.table[block.name])

    tails = ~np.isfinite(lower) | ~np.isfinite(upper)
    assert tails.sum() == 2, "clip extrapolation emits exactly one leading and one trailing row"
    for row in np.flatnonzero(tails):
        a, b, c, d = (float(block.table[col].iloc[row]) for col in _PPFORM_COLUMNS)
        assert (b, c, d) == (0.0, 0.0, 0.0), "a tail row is a constant piece"

        # Precisely what a consumer following the formula alone computes.
        x = 30.0 if np.isinf(lower[row]) else float(upper[row]) + 1.0
        with np.errstate(invalid="ignore"):
            u = (x - lower[row]) / (upper[row] - lower[row])
            naive = np.exp(a + u * (b + u * (c + u * d)))
        assert np.isnan(u), "the local variable on an infinite width is not a number"
        assert np.isnan(naive), "and the zero coefficients do not absorb it"

        # The published rule instead: read Relativity, which is exp(a) exactly.
        assert float(block.table["Relativity"].iloc[row]) == float(np.exp(a))


def test_a_ppform_block_states_its_evaluation_rule_in_the_workbook(tmp_path):
    """A consumer holding only the sheet has to be told about the tail rows.

    RatingTableBlock.kind is never written to the workbook, so the note row is
    the only place the arithmetic can be stated -- and here getting it wrong
    does not return a wrong factor, it returns nan.
    """
    model, X, y, w = _fit_export_model()

    payload = build_rating_table_payload(model, X, y, sample_weight=w, continuous_kind="ppform")
    output = tmp_path / "ppform_note.xlsx"
    export_rating_tables(model, output, X, y, sample_weight=w, continuous_kind="ppform")
    ws = load_workbook(output, data_only=True)["Rating Tables"]

    starts = dict(
        zip(
            [b.name for b in payload.main_effects], _main_effect_start_columns(payload.main_effects)
        )
    )
    block = next(b for b in payload.main_effects if b.kind == "continuous_ppform")
    note = ws.cell(row=_MAIN_EFFECT_NOTE_ROW, column=starts[block.name]).value

    assert note is not None, "the ppform block carries no evaluation note at all"
    assert block.name in note
    assert "EXP(a + u*(b + u*(c + u*d)))" in note, "the formula itself, not a reference to it"
    assert "unbounded" in note.lower(), "the exception is the half a consumer cannot infer"
    assert "relativity" in note.lower(), "and what to read instead"

    # A block taking the ordinary lookup rule carries no note, because the note
    # is what a consumer routes on: one beside every block would say nothing.
    plain = next(b for b in payload.main_effects if b.kind == "categorical")
    assert ws.cell(row=_MAIN_EFFECT_NOTE_ROW, column=starts[plain.name]).value is None


def test_a_per_unit_offset_row_may_not_hide_a_factor_a_consumer_cannot_apply():
    """Every other offset shape emits its multipliers as relativities. This one hides them.

    A per-unit row emits the RELATION and leaves exp(offset) to the consumer, so
    the values _require_usable_relativities_export exists to refuse never reach
    the workbook to be refused. The saturation gate does not cover it either,
    because cancellation is what a large offset invites.

    Measured, and this is the case that published before the guard: two
    categorical levels absorbing 400 each, a linear predictor inside 0.47 to
    0.80, a healthy base, both blocks inside the relativity band -- and 182 of
    800 rows needing a factor of inf.
    """
    rng = np.random.default_rng(0)
    n = 800
    a = rng.integers(0, 2, n)
    b = rng.integers(0, 2, n)
    # The reference level is the one carrying no offset, so the cancellation
    # lands in the level coefficients rather than in the base.
    offset = 400.0 * (1 - a) + 400.0 * (1 - b) + rng.normal(0.0, 0.05, n)
    X = pd.DataFrame({"a": pd.Categorical(a), "b": pd.Categorical(b)})
    y = rng.poisson(np.full(n, 2.0))

    model = SuperGLM(features={"a": Categorical(), "b": Categorical()}, family="poisson")
    model.fit(X, y, offset=offset)

    # Every gate that already existed is silent on this frame.
    eta = np.log(model.predict(X, offset=offset))
    assert float(np.max(np.abs(eta))) < 1.0, "the total predictor is entirely ordinary"
    with np.errstate(over="ignore"):
        multiplier = np.exp(offset)
    assert int(np.sum(~np.isfinite(multiplier))) > 0, "and the factors it needs are not"

    for kind in ("auto", "per_unit"):
        with pytest.raises(ValueError, match="per-unit offset row would hide"):
            build_rating_table_payload(model, X, y, offset=offset, offset_kind=kind)


@pytest.mark.parametrize(
    ("weight", "message"),
    [
        ("nan", "sample_weight must contain only finite values"),
        ("negative", "sample_weight must be nonnegative"),
        ("column", "sample_weight must be one-dimensional"),
    ],
)
def test_export_weights_are_validated_whether_or_not_anything_is_binned(weight, message):
    """The check used to be inherited from discretization_impact, which ppform skips.

    Under continuous_kind='ppform' a spline never reaches that call, and when
    every continuous term is a spline the call is not made at all -- so the
    validation disappeared exactly where a new path started consuming the
    weights directly. Measured on that path before the fix: a NaN weight put
    NaN segment exposures in the workbook, a negative weight was accepted where
    the binned block refuses it, and a column-shaped array reached np.bincount
    and came back with numpy's 'object too deep for desired array' rather than
    a named error.

    Both kinds are swept together because the point is that they agree.
    """
    rng = np.random.default_rng(0)
    n = 500
    X = pd.DataFrame({"age": rng.uniform(18.0, 80.0, n)})
    y = rng.poisson(np.exp(-1.0 + 0.02 * X["age"].to_numpy()))
    model = SuperGLM(features={"age": Spline(n_knots=6)}, family="poisson")
    model.fit(X, y)

    weights = {
        "nan": np.where(np.arange(n) == 3, np.nan, 1.0),
        "negative": np.where(np.arange(n) == 3, -5.0, 1.0),
        "column": np.ones((n, 1)),
    }[weight]

    for kind in ("binned", "ppform"):
        with pytest.raises(ValueError, match=message):
            build_rating_table_payload(model, X, y, sample_weight=weights, continuous_kind=kind)


def test_error_mode_ppform_rates_the_boundary_knot_the_model_rates():
    """A right-open final key leaves the training maximum matching no row.

    extrapolation="error" declines to price ABOVE the boundary knot. It does
    not decline to price AT it -- model.predict returns a finite factor there --
    and the boundary knot is the observed maximum whenever knots are
    data-driven, so it is a row of the training frame. With every key
    [lower, upper) the block could not rate a value the model rates, which is a
    table claiming exactness failing on its own fitted data.
    """
    rng = np.random.default_rng(7)
    n = 800
    age = rng.uniform(18.0, 80.0, n)
    X = pd.DataFrame({"age": age})
    y = rng.poisson(np.exp(-1.0 + 0.02 * age))
    model = SuperGLM(features={"age": Spline(n_knots=6, extrapolation="error")}, family="poisson")
    model.fit(X, y)

    payload = build_rating_table_payload(model, X, y, continuous_kind="ppform")
    block = next(b for b in payload.main_effects if b.kind == "continuous_ppform")
    lower, upper = _interval_bounds(block.table.iloc[:, 0])
    closed = _interval_closed(block.table.iloc[:, 0])

    # Exactly one closed key, and it is the last: closing any other would make
    # two rows match the same value.
    assert closed.tolist() == [False] * (len(closed) - 1) + [True]
    assert np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))

    boundary = float(upper[-1])
    assert np.isfinite(model.predict(pd.DataFrame({"age": [boundary]}))[0]), (
        "the model rates its own boundary knot"
    )
    assert int(np.sum(age == boundary)) >= 1, "and a training row sits exactly on it"

    # The consumer's matching rule, run literally.
    row = int(np.searchsorted(lower, boundary, side="right") - 1)
    assert row >= 0
    assert boundary < upper[row] or (closed[row] and boundary <= upper[row]), (
        "the boundary matches no exported row"
    )
    assert row == len(lower) - 1

    # And a value above it still matches nothing, which is the model's answer.
    above = float(np.nextafter(boundary, np.inf))
    row_above = int(np.searchsorted(lower, above, side="right") - 1)
    assert not (above < upper[row_above] or (closed[row_above] and above <= upper[row_above]))


def test_a_ppform_interior_extremum_is_checked_by_the_usability_guard():
    """Relativity is exp(a), the curve at u=0. The consumer evaluates all of it.

    A cubic with ordinary endpoints can still cross exp(+/-500) at an interior
    extremum, and on rows where another term cancels it the total-predictor
    gate stays silent too -- the same cancellation argument the per-block guard
    already makes, one level further down. Validating the printed column alone
    validates each row's left edge and nothing else.

    Driven through the emitted table rather than through a contrived fit,
    because the guard's contract is over the NUMBERS the workbook carries: a
    block whose published coefficients reach an unusable factor must be refused
    whatever produced it.
    """
    model, X, y, w = _fit_export_model()
    payload = build_rating_table_payload(model, X, y, sample_weight=w, continuous_kind="ppform")
    block = next(b for b in payload.main_effects if b.kind == "continuous_ppform")

    # Untouched, the block is usable -- so the refusal below is caused by the
    # excursion and not by anything the fixture already carried.
    _require_usable_relativities_export(payload.main_effects, payload.interactions)

    table = block.table.copy()
    interior = next(
        i for i in range(len(table)) if np.isfinite(_interval_bounds(table.iloc[:, 0])[1][i])
    )
    # Endpoints stay entirely ordinary: a is untouched, and b + c + d = 0 puts
    # u = 1 back at exp(a). The excursion lives strictly inside the interval.
    table.loc[table.index[interior], "b"] = 4000.0
    table.loc[table.index[interior], "c"] = -4000.0
    table.loc[table.index[interior], "d"] = 0.0

    a = float(table["a"].iloc[interior])
    assert abs(a) < 500.0, "the printed Relativity is inside the band"
    assert abs(a + 4000.0 - 4000.0) < 500.0, "and so is the value at u = 1"
    peak = a + 4000.0 * 0.5 - 4000.0 * 0.25
    assert peak > 500.0, "while the interior extremum is not"

    mutated = replace(block, table=table)
    blocks = [mutated if b is block else b for b in payload.main_effects]
    with pytest.raises(ValueError, match="cannot multiply by"):
        _require_usable_relativities_export(blocks, payload.interactions)


@pytest.mark.parametrize("continuous_kind", ["binned", "ppform"])
def test_a_zero_export_weight_is_refused_under_tweedie_and_accepted_otherwise(continuous_kind):
    """The Tweedie arm is the one with a DIFFERENT rule, so it is the one to pin.

    ``_validated_discretization_weights`` splits on the family: Tweedie weights
    are prior precision and go through ``_validate_strict_prior_weights``, which
    refuses a weight of exactly 0.0, while every other family treats them as
    frequency mass and accepts it. That split now runs at the export's payload
    boundary rather than inside ``discretization_impact``, and the guard's whole
    justification is that a check inherited from a call that may not happen is
    not a guarantee -- so the arm with the stricter rule needs a test that says
    so, in both continuous kinds.
    """
    rng = np.random.default_rng(4)
    n = 600
    age = rng.uniform(18.0, 80.0, n)
    X = pd.DataFrame({"age": age})
    weights = np.ones(n)
    weights[7] = 0.0

    poisson_y = rng.poisson(np.exp(-1.0 + 0.02 * age))
    poisson = SuperGLM(features={"age": Spline(n_knots=6)}, family="poisson")
    poisson.fit(X, poisson_y, sample_weight=weights)
    payload = build_rating_table_payload(
        poisson, X, poisson_y, sample_weight=weights, continuous_kind=continuous_kind
    )
    block = next(b for b in payload.main_effects if b.name == "age")
    assert np.isclose(block.table["Weight"].sum(), weights.sum()), (
        "the zero-weight row is carried, not dropped"
    )

    tweedie_y = rng.gamma(2.0, 0.5, n) * (rng.random(n) > 0.3)
    tweedie = SuperGLM(features={"age": Spline(n_knots=6)}, family=families.tweedie(p=1.5))
    positive = np.ones(n)
    tweedie.fit(X, tweedie_y, sample_weight=positive)
    with pytest.raises(ValueError, match="(?i)strictly positive|positive"):
        build_rating_table_payload(
            tweedie, X, tweedie_y, sample_weight=weights, continuous_kind=continuous_kind
        )


def test_exact_banding_is_refused_for_a_binned_offset():
    model, X, y, w = _fit_offset_export_model(distinct_terms=40)
    with pytest.raises(ValueError, match="no fitted curve"):
        build_rating_table_payload(
            model, X, y, sample_weight=w, offset_kind="binned", bin_strategy="exact"
        )


# -- offset and input refusals: one test per branch, each against a working call ----------


def _per_unit_offset_call(**overrides):
    """A per-unit offset export that works as it stands; each case below breaks one input."""
    model, X, y, w, term, offset = _fit_term_offset_export_model(distinct_terms=40)
    call = {
        "model": model,
        "X": X,
        "y": y,
        "sample_weight": w,
        "offset": offset,
        "offset_source": term,
        "offset_name": "Term",
        "offset_kind": "per_unit",
    }
    call.update(overrides)
    return call


def test_per_unit_offset_export_works_before_any_input_is_broken():
    payload = build_rating_table_payload(**_per_unit_offset_call())

    assert any(block.kind == "offset_per_unit" for block in payload.main_effects)


def _broken_input(case):
    """The keyword overrides for one broken input, built from the working call."""
    n = len(_per_unit_offset_call()["X"])
    term = _per_unit_offset_call()["offset_source"]
    return {
        "offset_too_short": {"offset": np.zeros(n - 1)},
        "source_too_short": {"offset_source": term[:-1]},
        "source_with_zero": {"offset_source": np.where(np.arange(n) == 3, 0.0, term)},
        "source_with_negative": {"offset_source": np.where(np.arange(n) == 3, -1.0, term)},
        "source_with_infinity": {"offset_source": np.where(np.arange(n) == 3, np.inf, term)},
        "source_not_numeric": {"offset_source": np.array(["a", "b"] * (n // 2), dtype=object)},
        "unnamed_source": {"offset_name": None},
        "blank_name": {"offset_name": "  "},
        "reserved_name": {"offset_name": "Relativity"},
        "missing_source_column": {"offset_source": "no_such_column"},
        "unknown_offset_kind": {"offset_kind": "median"},
    }[case]


@pytest.mark.parametrize(
    ("case", "error", "message"),
    [
        ("offset_too_short", ValueError, "offset must have the same length as X"),
        ("source_too_short", ValueError, "offset_source must have the same length as X"),
        (
            "source_with_zero",
            OffsetRelationError,
            "has non-positive or non-finite values, so the offset cannot be a log of it",
        ),
        (
            "source_with_negative",
            OffsetRelationError,
            "has non-positive or non-finite values, so the offset cannot be a log of it",
        ),
        (
            "source_with_infinity",
            OffsetRelationError,
            "has non-positive or non-finite values, so the offset cannot be a log of it",
        ),
        (
            "source_not_numeric",
            OffsetRelationError,
            "is not numeric, so the offset cannot be a log of it",
        ),
        ("unnamed_source", ValueError, "offset_name is required when offset_source is an unnamed"),
        ("blank_name", ValueError, "offset_name must not be blank"),
        ("reserved_name", ValueError, "offset_name cannot be one of the reserved columns"),
        (
            "missing_source_column",
            ValueError,
            "offset_source column 'no_such_column' is not present",
        ),
        ("unknown_offset_kind", ValueError, "offset_kind must be one of"),
    ],
)
def test_broken_offset_inputs_are_refused_with_the_reason(case, error, message):
    call = _per_unit_offset_call(**_broken_input(case))

    with pytest.raises(error, match=message):
        build_rating_table_payload(**call)


def test_discrete_offset_with_more_levels_than_allowed_is_refused_not_binned():
    call = _per_unit_offset_call(offset_kind="discrete", offset_max_exact_levels=10)
    distinct = len(np.unique(call["offset_source"]))
    assert distinct > 10

    with pytest.raises(
        ValueError,
        match=rf"'Term' has {distinct} distinct values, exceeding offset_max_exact_levels=10",
    ):
        build_rating_table_payload(**call)


def test_fit_offset_of_the_wrong_length_is_refused_when_the_fit_frame_is_exported():
    model, X, y, w, term, _offset = _fit_term_offset_export_model()
    # The fit frame is exported with its own stored offset, which here is one row short.
    model._fit_offset = np.asarray(model._fit_offset)[:-1]

    with pytest.raises(ValueError, match="The fitted offset has a different length from X"):
        build_rating_table_payload(
            model, X, y, sample_weight=w, offset_source=term, offset_name="Term"
        )


def test_unfitted_model_is_refused_before_any_table_is_built():
    model = SuperGLM(family="poisson", features={"x": Numeric()})
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 5)})

    with pytest.raises(RuntimeError, match="Model must be fitted before exporting rating tables"):
        build_rating_table_payload(model, X, np.ones(5))


def test_sample_weight_of_the_wrong_length_is_refused_without_an_offset():
    model, X, y, w = _fit_export_model()

    with pytest.raises(ValueError, match="sample_weight must have the same length as X"):
        build_rating_table_payload(model, X, y, sample_weight=w[:-1])


def test_x_and_y_of_different_lengths_are_refused():
    model, X, y, w = _fit_export_model()

    with pytest.raises(ValueError, match="X and y must have the same length"):
        build_rating_table_payload(model, X, y[:-1], sample_weight=w)


@pytest.mark.parametrize(
    ("name", "format", "quoted"),
    [("tables.parquet", None, "'.parquet'"), ("tables.xlsx", "csv", "'csv'")],
)
def test_export_writes_no_file_for_an_unsupported_format(tmp_path, name, format, quoted):
    model, X, y, w = _fit_export_model()
    target = tmp_path / name

    with pytest.raises(
        ValueError, match=f"Unsupported rating table export format: {re.escape(quoted)}"
    ):
        export_rating_tables(model, target, X, y, sample_weight=w, format=format)

    assert not target.exists()


def test_export_refuses_a_folder_by_name(tmp_path):
    """Passing a directory path to ``export_rating_tables`` would fail with an unsupported-format or openpyxl OS error instead of stating that the path is a folder."""
    model, X, y, w = _fit_export_model()
    for format in (None, "xlsx"):
        with pytest.raises(ValueError, match="is a folder"):
            export_rating_tables(model, tmp_path, X, y, sample_weight=w, format=format)


def _coded_book(codes):
    """400 rows with one of four codes in ``g`` and a Poisson response."""
    g = pd.Series(codes)[np.random.default_rng(7).integers(0, 4, 400)].reset_index(drop=True)
    return pd.DataFrame({"g": g}), np.random.default_rng(8).poisson(1.0, 400) + 1.0


@pytest.mark.parametrize(
    "term",
    [sg.cat("g"), sg.term("g", OrderedCategorical(order=["1", "2", "3", "4"]))],
    ids=["factor", "ordered, declared as text"],
)
@pytest.mark.parametrize("engine", ["SuperGLM", "SuperLSS"])
def test_a_level_holds_its_weight_whatever_number_type_spells_it(term, engine):
    """Whole-number level codes exported from a float column would report ``Weight`` 0 on every level."""
    X, y = _coded_book([1, 2, 3, 4])
    decimals = X.astype(float)
    if engine == "SuperGLM":
        model = SuperGLM(family="poisson", terms=[term]).fit_reml(X, y)
        block = model.rating_table_payload(decimals, y, impact_bins=()).main_effects[0]
    else:
        model = sg.SuperLSS(sg.GammaLS(), mean=[term]).fit_reml(X, y)
        block = model.rating_table_payload(decimals).parameters[0].main_effects[0]
    assert list(block.table["Weight"]) == list(np.bincount(X["g"])[1:])


@pytest.mark.parametrize(
    "codes",
    [
        ["=1+1", "+44", "-3", "@home"],
        ["#N/A", "b", "c", "d"],
        [2**53 + 1, 2**53 + 3, 2**53 + 5, 2**53 + 7],
        pd.interval_range(0, 4),
    ],
    ids=["formula", "error", "whole numbers past 2**53", "bands"],
)
def test_a_label_excel_would_change_is_saved_as_its_text(tmp_path, codes):
    """Formula-like labels, error text, integers past ``2**53`` or ``pd.Interval`` bands would be corrupted by Excel or rejected during workbook export."""
    X, y = _coded_book(codes)
    model = SuperGLM(family="poisson", terms=[sg.cat("g")]).fit(X, y)
    path = export_rating_tables(model, tmp_path / "t.xlsx", X, y, impact_bins=())
    column = load_workbook(path)["Rating Tables"]["A"][_MAIN_EFFECT_HEADER_ROW:]
    assert {(cell.value, cell.data_type) for cell in column} == {(str(code), "s") for code in codes}
    assert all(cell.quotePrefix == (cell.value[0] in "=+-@") for cell in column)
