"""Tests for Plotly term comparison utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from superglm import Categorical, OrderedCategorical, Spline, SuperGLM, collapse_levels


def _to_polars(frame):
    pl = pytest.importorskip("polars")
    return pl.DataFrame({name: frame[name].to_numpy() for name in frame.columns})


def _assert_nested_equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, list | tuple):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_nested_equal(actual_item, expected_item)
    elif isinstance(expected, np.ndarray) and expected.dtype.kind == "f":
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12, nan_ok=True)
    else:
        assert actual == expected


@pytest.fixture
def comparison_data():
    rng = np.random.default_rng(42)
    n = 300
    veh_age = rng.uniform(0, 20, n)
    bonus_levels = ["50-60", "60-70", "70-80", "80-100", "100+"]
    bonus = rng.choice(bonus_levels, n, p=[0.2, 0.25, 0.25, 0.2, 0.1])
    sample_weight = rng.uniform(0.4, 1.0, n)
    bonus_effect = {"50-60": 0.0, "60-70": 0.08, "70-80": 0.14, "80-100": 0.2, "100+": 0.3}
    eta = -1.8 + 0.02 * np.sin(veh_age / 3.0) + np.array([bonus_effect[b] for b in bonus])
    y = rng.poisson(np.exp(eta) * sample_weight).astype(float)
    X = pd.DataFrame({"VehAge": veh_age, "BonusBand": bonus})
    return X, y, sample_weight


@pytest.fixture
def fitted_comparison_models(comparison_data):
    X, y, sample_weight = comparison_data
    ordered = SuperGLM(
        features={
            "VehAge": Spline(n_knots=8),
            "BonusBand": OrderedCategorical(
                order=["50-60", "60-70", "70-80", "80-100", "100+"],
                basis=Spline(kind="ps", n_knots=4),
            ),
        }
    )
    ordered.fit(X, y, sample_weight=sample_weight)

    categorical = SuperGLM(
        features={
            "VehAge": Spline(n_knots=8),
            "BonusBand": Categorical(base="first"),
        }
    )
    categorical.fit(X, y, sample_weight=sample_weight)
    return X, sample_weight, {"ordered": ordered, "categorical": categorical}


def test_resolve_comparable_terms_allows_categorical_and_ordered_categorical(
    fitted_comparison_models,
):
    from superglm.plotting.comparison import _resolve_comparable_terms

    _, _, models = fitted_comparison_models
    terms, skipped = _resolve_comparable_terms(models, terms=None)

    assert "VehAge" in terms
    assert "BonusBand" in terms
    assert skipped == {}


def test_build_term_comparison_data_uses_shared_domains(fitted_comparison_models):
    from superglm.plotting.comparison import _build_term_comparison_data

    X, sample_weight, models = fitted_comparison_models
    payload = _build_term_comparison_data(
        models=models,
        terms=["VehAge", "BonusBand"],
        X=X,
        sample_weight=sample_weight,
        n_points=41,
    )

    veh_age = payload["terms"][0]
    bonus = payload["terms"][1]
    assert veh_age["family"] == "continuous"
    assert len(veh_age["domain"]["x"]) == 41
    assert set(veh_age["series"]) == {"ordered", "categorical"}
    assert bonus["family"] == "level"
    assert list(bonus["domain"]["levels"]) == ["50-60", "60-70", "70-80", "80-100", "100+"]


@pytest.mark.parametrize(
    ("rows", "grouped", "expected"),
    [
        (["C", "A", "B"], False, ["A", "B", "C"]),
        (["C", "A", "B"], True, ["A", "B", "C"]),
        # Model order, which is neither row order (10, 1, 2) nor text order (1, 10, 2).
        ([10, 1, 2], False, ["1", "2", "10"]),
    ],
    ids=["text", "grouped", "integer"],
)
def test_unordered_level_domain_follows_the_model_not_the_rows(rows, grouped, expected):
    from superglm.plotting.comparison import _build_term_comparison_data

    rng = np.random.default_rng(20261003)
    region = np.tile(np.asarray(rows), 100)
    y = 0.5 + 0.1 * (region == rows[1]) + rng.normal(0.0, 0.05, region.size)
    X = pd.DataFrame({"region": region})
    grouping = collapse_levels(X["region"], groups={"B+C": ["B", "C"]}) if grouped else None
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"region": Categorical(base="first", grouping=grouping)},
    )
    model.fit(X, y)

    term = _build_term_comparison_data(models={"fit": model}, terms=["region"], X=X)["terms"][0]

    assert term["domain"]["levels"] == expected
    assert term["support"]["levels"] == expected
    # Each label carries its own fitted effect, scored from the column's native values.
    inference = model.term_inference("region", with_se=False)
    assert [str(level) for level in inference.levels] == expected
    np.testing.assert_array_equal(term["series"]["fit"]["link"], inference.log_relativity)


def test_build_term_comparison_data_can_store_per_label_support(fitted_comparison_models):
    from superglm.plotting.comparison import _build_term_comparison_data

    X, sample_weight, models = fitted_comparison_models
    support_by_label = {
        "ordered": {"X": X.iloc[:120], "sample_weight": sample_weight[:120]},
        "categorical": {"X": X.iloc[120:], "sample_weight": sample_weight[120:]},
    }
    payload = _build_term_comparison_data(
        models=models,
        terms=["VehAge", "BonusBand"],
        X=X,
        sample_weight=sample_weight,
        n_points=41,
        support_by_label=support_by_label,
    )

    veh_age_support = payload["terms"][0]["support"]
    bonus_support = payload["terms"][1]["support"]
    assert veh_age_support["mode"] == "by_label"
    assert set(veh_age_support["series"]) == {"ordered", "categorical"}
    assert len(veh_age_support["series"]["ordered"]["x"]) == 41
    assert bonus_support["mode"] == "by_label"
    assert set(bonus_support["series"]) == {"ordered", "categorical"}
    assert len(bonus_support["series"]["ordered"]["density"]) == 5


def test_polars_comparison_payload_and_support_match_pandas(fitted_comparison_models, monkeypatch):
    from superglm.plotting.comparison import _build_term_comparison_data

    pl = pytest.importorskip("polars")
    X, sample_weight, models = fitted_comparison_models
    pandas_support = {
        "ordered": {"X": X.iloc[:120], "sample_weight": sample_weight[:120]},
        "categorical": {"X": X.iloc[120:], "sample_weight": sample_weight[120:]},
    }
    expected = _build_term_comparison_data(
        models=models,
        terms=["VehAge", "BonusBand"],
        X=X,
        sample_weight=sample_weight,
        support_by_label=pandas_support,
        n_points=41,
    )
    X_pl = _to_polars(X)
    polars_support = {
        "ordered": {"X": X_pl[:120], "sample_weight": sample_weight[:120]},
        "categorical": {"X": X_pl[120:], "sample_weight": sample_weight[120:]},
    }
    monkeypatch.setattr(
        pl.DataFrame,
        "to_pandas",
        lambda *_args, **_kwargs: pytest.fail("comparison converted the whole frame"),
    )

    actual = _build_term_comparison_data(
        models=models,
        terms=["VehAge", "BonusBand"],
        X=X_pl,
        sample_weight=sample_weight,
        support_by_label=polars_support,
        n_points=41,
    )

    _assert_nested_equal(actual, expected)


def test_polars_comparison_renders_same_trace_count(fitted_comparison_models, monkeypatch):
    pytest.importorskip("plotly")
    from superglm import plot_term_comparison

    pl = pytest.importorskip("polars")
    X, sample_weight, models = fitted_comparison_models
    X_pl = _to_polars(X)
    monkeypatch.setattr(
        pl.DataFrame,
        "to_pandas",
        lambda *_args, **_kwargs: pytest.fail("comparison renderer converted the whole frame"),
    )

    expected = plot_term_comparison(
        models=models,
        terms=["VehAge", "BonusBand"],
        X=X,
        sample_weight=sample_weight,
        n_points=31,
    )
    actual = plot_term_comparison(
        models=models,
        terms=["VehAge", "BonusBand"],
        X=X_pl,
        sample_weight=sample_weight,
        n_points=31,
    )

    assert len(actual.data) == len(expected.data)
    assert [trace.type for trace in actual.data] == [trace.type for trace in expected.data]


def test_plot_term_comparison_builds_dropdown_and_scale_toggle(fitted_comparison_models):
    pytest.importorskip("plotly")
    import plotly.graph_objects as go

    from superglm import plot_term_comparison

    X, sample_weight, models = fitted_comparison_models
    fig = plot_term_comparison(
        models=models,
        X=X,
        sample_weight=sample_weight,
        terms=None,
        engine="plotly",
        n_points=31,
    )

    assert isinstance(fig, go.Figure)
    assert len(fig.layout.updatemenus) == 2
    assert fig.layout.updatemenus[0].type == "buttons"
    assert fig.layout.updatemenus[1].type == "dropdown"


def test_plot_term_comparison_without_plotly_names_the_plotting_extra(fitted_comparison_models):
    from unittest.mock import patch

    from superglm import plot_term_comparison

    X, sample_weight, models = fitted_comparison_models
    blocked = {"plotly": None, "plotly.graph_objects": None, "plotly.subplots": None}
    with patch.dict("sys.modules", blocked):
        with pytest.raises(
            ImportError, match=r"plotly is required.*pip install 'superglm\[plotting\]'"
        ):
            plot_term_comparison(models=models, X=X, sample_weight=sample_weight, engine="plotly")


def test_plot_term_comparison_uses_one_trace_per_label(fitted_comparison_models):
    pytest.importorskip("plotly")
    from superglm import plot_term_comparison

    X, sample_weight, models = fitted_comparison_models
    fig = plot_term_comparison(
        models=models,
        X=X,
        sample_weight=sample_weight,
        terms=["VehAge"],
        engine="plotly",
        n_points=31,
    )

    top_traces = [t for t in fig.data if getattr(t, "xaxis", None) == "x"]
    labels = {t.name for t in top_traces if t.name in models}
    assert labels == {"ordered", "categorical"}


def test_build_term_comparison_data_uses_full_grid_support_for_continuous(
    fitted_comparison_models,
):
    from superglm.plotting.comparison import _build_term_comparison_data

    X, sample_weight, models = fitted_comparison_models
    payload = _build_term_comparison_data(
        models=models,
        terms=["VehAge"],
        X=X,
        sample_weight=sample_weight,
        n_points=61,
    )

    support = payload["terms"][0]["support"]
    assert len(support["x"]) == 61
    assert len(support["density"]) == 61


def test_build_term_comparison_data_keeps_raw_level_exposure(fitted_comparison_models):
    from superglm.plotting.comparison import _build_term_comparison_data

    X, sample_weight, models = fitted_comparison_models
    payload = _build_term_comparison_data(
        models=models,
        terms=["BonusBand"],
        X=X,
        sample_weight=sample_weight,
        n_points=31,
    )

    support = payload["terms"][0]["support"]
    grouped = (
        pd.DataFrame({"level": X["BonusBand"].astype(str), "sample_weight": sample_weight})
        .groupby("level", sort=False)["sample_weight"]
        .sum()
    )
    expected = [float(grouped[level]) for level in support["levels"]]
    np.testing.assert_allclose(support["density"], expected)


def test_plot_term_comparison_support_trace_matches_main_effect_defaults(
    fitted_comparison_models,
):
    pytest.importorskip("plotly")
    from superglm import plot_term_comparison
    from superglm.plotting.main_effects_plotly import _resolve_plotly_style

    X, sample_weight, models = fitted_comparison_models
    fig = plot_term_comparison(
        models=models,
        X=X,
        sample_weight=sample_weight,
        terms=["VehAge"],
        engine="plotly",
        n_points=61,
    )

    support_trace = next(t for t in fig.data if t.name == "Exposure density")
    style = _resolve_plotly_style(None)
    assert len(support_trace.x) == 61
    assert support_trace.line.color == style["density_edge_color"]
