"""Tests for the unified model.plot() API."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from superglm import Categorical, Numeric, OrderedCategorical, Spline, SuperGLM

PLOTLY_AVAILABLE = importlib.util.find_spec("plotly") is not None


def _to_polars(frame):
    pl = pytest.importorskip("polars")
    return pl.DataFrame({name: frame[name].to_numpy() for name in frame.columns})


def _assert_plot_payload_equal(actual, expected):
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_plot_payload_equal(actual[key], expected[key])
    elif isinstance(expected, list | tuple):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_plot_payload_equal(actual_item, expected_item)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


@pytest.fixture(scope="module")
def sample_data():
    rng = np.random.default_rng(42)
    n = 500
    age = rng.uniform(18, 85, n)
    region = rng.choice(["A", "B", "C"], n, p=[0.3, 0.3, 0.4])
    density = rng.normal(5, 2, n)
    sample_weight = rng.uniform(0.3, 1.0, n)
    mu = np.exp(-2.0 + 0.01 * (age - 50) ** 2 / 100 + (region == "A") * 0.3)
    y = rng.poisson(mu * sample_weight).astype(float)
    X = pd.DataFrame({"age": age, "region": region, "density": density})
    return X, y, sample_weight


@pytest.fixture(scope="module")
def fitted_model(sample_data):
    X, y, sample_weight = sample_data
    model = SuperGLM(
        penalty="group_lasso",
        selection_penalty=0.01,
        features={
            "age": Spline(n_knots=10, penalty="ssp"),
            "region": Categorical(base="first"),
            "density": Numeric(),
        },
    )
    model.fit(X, y, sample_weight=sample_weight)
    return model


@pytest.fixture(scope="module")
def interaction_model(sample_data):
    X, y, sample_weight = sample_data
    model = SuperGLM(
        selection_penalty=0.01,
        features={
            "age": Spline(n_knots=8, penalty="ssp"),
            "region": Categorical(base="first"),
        },
        interactions=[("age", "region")],
    )
    model.fit(X, y, sample_weight=sample_weight)
    return model


# ── terms=None: all main effects ───────────────────────────────


def test_generated_interaction_name_cannot_collide_with_main_feature():
    X = pd.DataFrame(
        {
            "a": np.linspace(0.0, 1.0, 40),
            "b": np.linspace(1.0, 2.0, 40),
            "a:b": np.linspace(-1.0, 1.0, 40),
        }
    )
    y = np.linspace(0.2, 1.1, 40)
    model = SuperGLM(
        family="gaussian",
        features={"a": Numeric(), "b": Numeric(), "a:b": Numeric()},
        interactions=[("a", "b")],
        selection_penalty=0.0,
    )

    with pytest.raises(ValueError, match="a:b.*main feature.*interaction"):
        model.fit(X, y)


class TestPlotAllTerms:
    def test_returns_figure(self, fitted_model):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure

        fig = fitted_model.plot()
        assert isinstance(fig, Figure)

    def test_all_features_plotted(self, fitted_model):
        import matplotlib

        matplotlib.use("Agg")

        fig = fitted_model.plot()
        # 3 features → at least 3 visible main axes
        visible = [ax for ax in fig.get_axes() if ax.get_visible()]
        assert len(visible) >= 3


# ── terms="name": single main effect ──────────────────────────


class TestPlotSingleTerm:
    def test_spline(self, fitted_model):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure

        fig = fitted_model.plot("age")
        assert isinstance(fig, Figure)

    def test_categorical(self, fitted_model):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure

        fig = fitted_model.plot("region")
        assert isinstance(fig, Figure)

    def test_numeric(self, fitted_model):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure

        fig = fitted_model.plot("density")
        assert isinstance(fig, Figure)


class TestPlotData:
    def test_single_term_payload_has_effect_density_knots_and_bases(
        self, fitted_model, sample_data
    ):
        X, _, sample_weight = sample_data
        payload = fitted_model.plot_data(
            "age",
            X=X,
            sample_weight=sample_weight,
            show_knots=True,
            show_bases=True,
        )
        assert payload["kind"] == "main_effects"
        assert len(payload["terms"]) == 1
        term = payload["terms"][0]
        assert term["name"] == "age"
        assert {"x", "log_relativity", "relativity"} <= set(term["effect"].columns)
        assert term["density"] is not None
        assert {"x", "density"} <= set(term["density"].columns)
        assert term["knots"] is not None
        assert {"x", "relativity", "log_relativity"} <= set(term["knots"].columns)
        assert term["bases"] is not None
        assert {"x", "basis_index", "basis_value", "coefficient", "contribution"} <= set(
            term["bases"].columns
        )

    def test_all_main_effect_terms_follow_model_order(self, fitted_model):
        payload = fitted_model.plot_data()
        assert payload["kind"] == "main_effects"
        assert [term["name"] for term in payload["terms"]] == list(fitted_model._feature_order)

    def test_polars_payload_matches_pandas_without_whole_frame_conversion(
        self, fitted_model, sample_data, monkeypatch
    ):
        pl = pytest.importorskip("polars")
        X, _, sample_weight = sample_data
        expected = fitted_model.plot_data(
            ["age", "region", "density"],
            X=X,
            sample_weight=sample_weight,
            show_knots=True,
            show_bases=True,
        )
        X_pl = _to_polars(X)

        monkeypatch.setattr(
            pl.DataFrame,
            "to_pandas",
            lambda *_args, **_kwargs: pytest.fail("plot support converted the whole frame"),
        )
        actual = fitted_model.plot_data(
            ["age", "region", "density"],
            X=X_pl,
            sample_weight=sample_weight,
            show_knots=True,
            show_bases=True,
        )

        _assert_plot_payload_equal(actual, expected)

    def test_polars_support_renders_with_matplotlib_and_plotly(
        self, fitted_model, sample_data, monkeypatch
    ):
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        pl = pytest.importorskip("polars")
        X, _, sample_weight = sample_data
        X_pl = _to_polars(X)
        monkeypatch.setattr(
            pl.DataFrame,
            "to_pandas",
            lambda *_args, **_kwargs: pytest.fail("renderer converted the whole frame"),
        )

        pandas_figure = fitted_model.plot(
            ["age", "region", "density"],
            X=X,
            sample_weight=sample_weight,
        )
        polars_figure = fitted_model.plot(
            ["age", "region", "density"],
            X=X_pl,
            sample_weight=sample_weight,
        )
        assert isinstance(polars_figure, Figure)
        assert len(polars_figure.get_axes()) == len(pandas_figure.get_axes())
        plt.close(pandas_figure)
        plt.close(polars_figure)

        if PLOTLY_AVAILABLE:
            import plotly.graph_objects as go

            pandas_plotly = fitted_model.plot(
                ["age", "region", "density"],
                engine="plotly",
                X=X,
                sample_weight=sample_weight,
            )
            polars_plotly = fitted_model.plot(
                ["age", "region", "density"],
                engine="plotly",
                X=X_pl,
                sample_weight=sample_weight,
            )
            assert isinstance(polars_plotly, go.Figure)
            assert len(polars_plotly.data) == len(pandas_plotly.data)


# ── terms=["a", "b"]: subset of main effects ──────────────────


class TestPlotSubset:
    def test_two_features(self, fitted_model):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure

        fig = fitted_model.plot(["age", "region"])
        assert isinstance(fig, Figure)

    def test_single_in_list(self, fitted_model):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure

        fig = fitted_model.plot(["age"])
        assert isinstance(fig, Figure)


# ── terms="a:b": single interaction ────────────────────────────


class TestPlotInteraction:
    def test_interaction_matplotlib(self, interaction_model):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure

        fig = interaction_model.plot("age:region")
        assert isinstance(fig, Figure)


# ── ci parameter ───────────────────────────────────────────────


class TestCIParameter:
    def test_ci_none(self, fitted_model):
        import matplotlib
        import matplotlib.collections as mcoll

        matplotlib.use("Agg")

        fig = fitted_model.plot("age", ci=None)
        has_poly = any(
            isinstance(child, mcoll.PolyCollection)
            for ax in fig.get_axes()
            for child in ax.get_children()
        )
        assert not has_poly

    def test_ci_false(self, fitted_model):
        import matplotlib
        import matplotlib.collections as mcoll

        matplotlib.use("Agg")

        fig = fitted_model.plot("age", ci=False)
        has_poly = any(
            isinstance(child, mcoll.PolyCollection)
            for ax in fig.get_axes()
            for child in ax.get_children()
        )
        assert not has_poly

    def test_ci_pointwise(self, fitted_model):
        import matplotlib
        import matplotlib.collections as mcoll

        matplotlib.use("Agg")

        fig = fitted_model.plot("age", ci="pointwise")
        has_poly = any(
            isinstance(child, mcoll.PolyCollection)
            for ax in fig.get_axes()
            for child in ax.get_children()
        )
        assert has_poly

    def test_ci_simultaneous(self, fitted_model):
        import matplotlib
        import matplotlib.collections as mcoll

        matplotlib.use("Agg")

        fig = fitted_model.plot("age", ci="simultaneous")
        has_poly = any(
            isinstance(child, mcoll.PolyCollection)
            for ax in fig.get_axes()
            for child in ax.get_children()
        )
        assert has_poly

    def test_ci_both(self, fitted_model):
        import matplotlib
        import matplotlib.collections as mcoll

        matplotlib.use("Agg")

        fig = fitted_model.plot("age", ci="both")
        poly_count = sum(
            isinstance(child, mcoll.PolyCollection)
            for ax in fig.get_axes()
            for child in ax.get_children()
        )
        assert poly_count >= 2

    def test_ci_true(self, fitted_model):
        import matplotlib
        import matplotlib.collections as mcoll

        matplotlib.use("Agg")

        fig = fitted_model.plot("age", ci=True)
        has_poly = any(
            isinstance(child, mcoll.PolyCollection)
            for ax in fig.get_axes()
            for child in ax.get_children()
        )
        assert has_poly

    def test_ci_invalid_raises(self, fitted_model):
        with pytest.raises(ValueError, match="ci="):
            fitted_model.plot("age", ci="invalid")


# ── density with and without sample_weight ─────────────────────


class TestDensity:
    def test_density_with_sample_weight(self, sample_data, fitted_model):
        import matplotlib

        matplotlib.use("Agg")

        X, y, sample_weight = sample_data
        fig = fitted_model.plot("age", X=X, sample_weight=sample_weight, show_density=True)
        assert len(fig.get_axes()) >= 2

    def test_density_without_sample_weight(self, sample_data, fitted_model):
        import matplotlib

        matplotlib.use("Agg")

        X, y, _ = sample_data
        fig = fitted_model.plot("age", X=X, show_density=True)
        # Without sample_weight, falls back to observation density → strip shown
        assert len(fig.get_axes()) >= 2

    def test_density_label_with_weight(self, sample_data, fitted_model):
        """When sample_weight is provided, density strip is labeled 'Weight density'."""
        import matplotlib

        matplotlib.use("Agg")

        X, y, sample_weight = sample_data
        fig = fitted_model.plot("age", X=X, sample_weight=sample_weight, show_density=True)
        ylabels = [ax.get_ylabel() for ax in fig.get_axes()]
        assert any("Weight" in lbl for lbl in ylabels)

    def test_density_label_without_weight(self, sample_data, fitted_model):
        """Without sample_weight, density strip is labeled 'Obs. density'."""
        import matplotlib

        matplotlib.use("Agg")

        X, y, _ = sample_data
        fig = fitted_model.plot("age", X=X, show_density=True)
        ylabels = [ax.get_ylabel() for ax in fig.get_axes()]
        assert any("Obs." in lbl for lbl in ylabels)
        assert not any("Weight" in lbl for lbl in ylabels)

    def test_categorical_label_without_weight(self, sample_data, fitted_model):
        """Categorical bars are labeled 'Count' when sample_weight is omitted."""
        import matplotlib

        matplotlib.use("Agg")

        X, y, _ = sample_data
        fig = fitted_model.plot("region", X=X, show_density=True)
        all_labels = []
        for ax in fig.get_axes():
            all_labels.append(ax.get_ylabel())
            h, lab = ax.get_legend_handles_labels()
            all_labels.extend(lab)
        assert any("Count" in lbl for lbl in all_labels)

    def test_density_disabled(self, sample_data, fitted_model):
        import matplotlib

        matplotlib.use("Agg")

        X, y, sample_weight = sample_data
        fig = fitted_model.plot("age", X=X, sample_weight=sample_weight, show_density=False)
        # No density strip → single axis
        assert len(fig.get_axes()) == 1


# ── Error cases ────────────────────────────────────────────────


def _fitted_model_with_injected_name_collision() -> SuperGLM:
    rng = np.random.default_rng(42)
    n = 200
    a = rng.uniform(0, 10, n)
    b = rng.choice(["X", "Y"], n)
    y = rng.poisson(np.exp(0.5 + 0.1 * a)).astype(float)
    X = pd.DataFrame({"a": a, "b": b})
    model = SuperGLM(
        features={
            "a": Spline(n_knots=5),
            "b": Categorical(),
        },
        interactions=[("a", "b")],
    ).fit(X, y)
    model._specs["a:b"] = Spline(n_knots=5)
    model._feature_order.append("a:b")
    return model


class TestPlotErrors:
    def test_mixed_terms_raises(self, interaction_model):
        with pytest.raises(ValueError, match="Cannot mix"):
            interaction_model.plot(["age", "age:region"])

    def test_multiple_interactions_raises(self, interaction_model):
        with pytest.raises(ValueError, match="one interaction"):
            interaction_model.plot(["age:region", "age:region"])

    def test_unknown_term_raises(self, fitted_model):
        with pytest.raises(KeyError, match="Term not found"):
            fitted_model.plot("nonexistent")

    def test_unknown_term_in_list_raises(self, fitted_model):
        with pytest.raises(KeyError, match="Term.*not found"):
            fitted_model.plot(["age", "nonexistent"])

    def test_unknown_engine_raises(self, interaction_model):
        with pytest.raises(ValueError, match="Unknown engine"):
            interaction_model.plot("age:region", engine="bokeh")

    def test_unfitted_model_raises(self):
        model = SuperGLM(features={"x": Spline(n_knots=5)})
        with pytest.raises(RuntimeError, match="fitted"):
            model.plot()

    def test_ambiguous_term_raises(self):
        """Defensive plotting guard rejects an impossible injected collision."""
        model = _fitted_model_with_injected_name_collision()
        with pytest.raises(ValueError, match="Ambiguous"):
            model.plot("a:b")

    def test_ambiguous_term_in_list_raises(self):
        """Defensive ambiguity guard also fires from the list path."""
        model = _fitted_model_with_injected_name_collision()
        with pytest.raises(ValueError, match="Ambiguous"):
            model.plot(["a:b"])

    def test_reconstruct_feature_ambiguous_raises(self):
        """reconstruct_feature() retains a defensive collision guard."""
        model = _fitted_model_with_injected_name_collision()
        with pytest.raises(ValueError, match="Ambiguous"):
            model.reconstruct_feature("a:b")

    def test_term_inference_ambiguous_raises(self):
        """term_inference() retains a defensive collision guard."""
        model = _fitted_model_with_injected_name_collision()
        with pytest.raises(ValueError, match="Ambiguous"):
            model.term_inference("a:b")


# ── Regression: colon in feature names ─────────────────────────


class TestColonInFeatureName:
    def test_colon_feature_plots_as_main_effect(self):
        """Feature named 'a:b' should plot as a main effect, not an interaction."""
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure

        rng = np.random.default_rng(42)
        n = 200
        x = rng.uniform(0, 10, n)
        y = rng.poisson(np.exp(0.5 + 0.1 * x)).astype(float)
        X = pd.DataFrame({"a:b": x})

        model = SuperGLM(features={"a:b": Spline(n_knots=5)})
        model.fit(X, y)

        fig = model.plot("a:b")
        assert isinstance(fig, Figure)


# ── Interaction density fallback ──────────────────────────────


class TestInteractionDensity:
    def test_interaction_density_without_sample_weight(self, sample_data, interaction_model):
        """Interaction plot shows density overlay when X given but no sample_weight."""
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure

        X, y, _ = sample_data
        fig = interaction_model.plot("age:region", X=X)
        assert isinstance(fig, Figure)


@pytest.mark.skipif(not PLOTLY_AVAILABLE, reason="plotly not installed")
class TestPlotlyMainEffects:
    def test_numeric_hover_omits_undetermined_intervals(self):
        x = np.linspace(-1.0, 1.0, 40)
        frame = pd.DataFrame({"x": x, "twin": x, "curve": x**2})
        y = 1.0 + x + 0.3 * x**2 + 0.1 * np.cos(4 * x)
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            discrete=False,
            features={name: Numeric() for name in frame},
        ).fit(frame, y)

        amounts = [trace for trace in model.plot(engine="plotly").data if trace.name]
        assert {t.legendgroup: "CI:" in t.hovertemplate for t in amounts} == {
            "x:line": False,
            "twin:line": False,
            "curve:line": True,
        }
        assert {trace.name for trace in amounts} == {"Added amount"}
        fig = model.plot(engine="plotly", scale="response")
        link_hovers = fig.layout.updatemenus[0].buttons[1].args[0]["hovertemplate"]
        intervals = {}
        for i, trace in enumerate(fig.data):
            if trace.name == "Relativity":
                assert np.isfinite(float(trace.y[0]))
                intervals[trace.legendgroup] = (
                    "CI:" in trace.hovertemplate,
                    "CI:" in link_hovers[i],
                )
        assert intervals == {
            "x:line": (False, False),
            "twin:line": (False, False),
            "curve:line": (True, True),
        }

    def test_plotly_single_main_effect_rejected(self, fitted_model):
        with pytest.raises(ValueError, match="multi-term main-effect explorer"):
            fitted_model.plot("age", engine="plotly")

    def test_plotly_single_term_list_rejected(self, fitted_model):
        with pytest.raises(ValueError, match="at least two main effects"):
            fitted_model.plot(["age"], engine="plotly")

    def test_plotly_all_main_effects_has_dropdown(self, sample_data, fitted_model):
        import plotly.graph_objects as go

        X, y, sample_weight = sample_data
        fig = fitted_model.plot(engine="plotly", X=X, sample_weight=sample_weight)
        assert isinstance(fig, go.Figure)
        assert fig.layout.updatemenus
        # updatemenus[0] = scale toggle (Response|Link), [1] = term dropdown
        assert len(fig.layout.updatemenus[0].buttons) == 2  # Response, Link
        assert len(fig.layout.updatemenus[1].buttons) == 3  # 3 features

    def test_plotly_controls_are_left_stacked(self, fitted_model):
        fig = fitted_model.plot(engine="plotly")
        scale_menu = fig.layout.updatemenus[0]
        term_menu = fig.layout.updatemenus[1]

        assert scale_menu.type == "buttons"
        assert term_menu.type == "dropdown"
        assert scale_menu.x == 0.0
        assert scale_menu.xanchor == "left"
        assert term_menu.x == 0.0
        assert term_menu.xanchor == "left"
        assert scale_menu.y > term_menu.y

        annotations = {annotation.text: annotation for annotation in fig.layout.annotations}
        assert annotations["Scale"].x == 0.0
        assert annotations["Scale"].xanchor == "left"
        assert annotations["Term"].x == 0.0
        assert annotations["Term"].xanchor == "left"
        assert annotations["Scale"].y > annotations["Term"].y

    def test_plotly_multi_main_effects(self, sample_data, fitted_model):
        import plotly.graph_objects as go

        X, y, sample_weight = sample_data
        fig = fitted_model.plot(
            ["age", "region"], engine="plotly", X=X, sample_weight=sample_weight
        )
        assert isinstance(fig, go.Figure)
        assert fig.layout.updatemenus
        assert len(fig.layout.updatemenus[1].buttons) == 2  # 2 features

    def test_plotly_density_trace(self, sample_data, fitted_model):
        X, y, sample_weight = sample_data
        fig = fitted_model.plot(engine="plotly", X=X, sample_weight=sample_weight)
        trace_names = {trace.name for trace in fig.data}
        assert "Exposure density" in trace_names

    def test_plotly_density_absent_without_X(self, fitted_model):
        fig = fitted_model.plot(engine="plotly")
        trace_names = {trace.name for trace in fig.data}
        assert "Exposure density" not in trace_names

    def test_plotly_categorical_uses_scatter_with_error_bars(self):
        rng = np.random.default_rng(100)
        n = 500
        X = pd.DataFrame(
            {
                "cat": rng.choice(["A", "B", "C", "D", "E"], n),
                "x": rng.normal(size=n),
            }
        )
        sample_weight = rng.uniform(0.4, 1.0, n)
        mu = np.exp(-1.7 + 0.15 * X["x"].to_numpy() + 0.2 * (X["cat"] == "B").to_numpy())
        y = rng.poisson(mu * sample_weight).astype(float)
        model = SuperGLM(features={"cat": Categorical(), "x": Numeric()})
        model.fit(X, y, sample_weight=sample_weight)

        fig = model.plot(engine="plotly", X=X, sample_weight=sample_weight)
        top_panel = [t for t in fig.data if getattr(t, "xaxis", None) == "x" and t.visible is True]
        rel = next(t for t in top_panel if t.type == "scatter" and t.name == "Relativity")
        assert rel.error_y.array is not None
        # Exposure is now on y3 (right axis) in top panel
        exposure = next(t for t in fig.data if t.type == "bar" and t.name == "Exposure")
        assert exposure.yaxis == "y3"

    def test_plotly_categorical_uses_scatter_many_levels(self):
        rng = np.random.default_rng(101)
        n = 1200
        levels = [f"L{i:02d}" for i in range(35)]
        X = pd.DataFrame(
            {
                "cat": rng.choice(levels, n),
                "x": rng.normal(size=n),
            }
        )
        sample_weight = rng.uniform(0.4, 1.0, n)
        mu = np.exp(-1.8 + 0.1 * X["x"].to_numpy())
        y = rng.poisson(mu * sample_weight).astype(float)
        model = SuperGLM(features={"cat": Categorical(), "x": Numeric()})
        model.fit(X, y, sample_weight=sample_weight)

        fig = model.plot(engine="plotly", X=X, sample_weight=sample_weight)
        top_panel = [t for t in fig.data if getattr(t, "xaxis", None) == "x" and t.visible is True]
        # Now uses scatter (lines+markers) even for many levels
        assert any(t.type == "scatter" and t.name == "Relativity" for t in top_panel)

    def test_plotly_categorical_uses_top_density_overlay(self):
        rng = np.random.default_rng(151)
        n = 500
        X = pd.DataFrame(
            {
                "cat": rng.choice(["A", "B", "C", "D", "E"], n),
                "x": rng.normal(size=n),
            }
        )
        sample_weight = rng.uniform(0.4, 1.0, n)
        mu = np.exp(-1.7 + 0.15 * X["x"].to_numpy() + 0.2 * (X["cat"] == "B").to_numpy())
        y = rng.poisson(mu * sample_weight).astype(float)
        model = SuperGLM(features={"cat": Categorical(), "x": Numeric()})
        model.fit(X, y, sample_weight=sample_weight)

        fig = model.plot(engine="plotly", X=X, sample_weight=sample_weight)
        # For categoricals, exposure is now on the top panel (y3) with overlay
        assert fig.layout.yaxis3.visible is True
        assert fig.layout.yaxis3.title.text == "Exposure"

    def test_plotly_categorical_display_override_still_uses_scatter(self):
        rng = np.random.default_rng(102)
        n = 1200
        levels = [f"L{i:02d}" for i in range(35)]
        X = pd.DataFrame(
            {
                "cat": rng.choice(levels, n),
                "x": rng.normal(size=n),
            }
        )
        sample_weight = rng.uniform(0.4, 1.0, n)
        mu = np.exp(-1.8 + 0.1 * X["x"].to_numpy())
        y = rng.poisson(mu * sample_weight).astype(float)
        model = SuperGLM(features={"cat": Categorical(), "x": Numeric()})
        model.fit(X, y, sample_weight=sample_weight)

        fig = model.plot(
            engine="plotly",
            X=X,
            sample_weight=sample_weight,
            categorical_display="bars+markers",
        )
        top_panel = [t for t in fig.data if getattr(t, "xaxis", None) == "x" and t.visible is True]
        # categorical_display parameter is retained but rendering always uses scatter
        assert any(t.type == "scatter" and t.name == "Relativity" for t in top_panel)

    def test_plotly_ordered_categorical_spline_uses_numeric_axis(self):
        rng = np.random.default_rng(321)
        n = 500
        levels = ["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]
        midpoints = {
            "18-25": 21.5,
            "26-35": 30.5,
            "36-45": 40.5,
            "46-55": 50.5,
            "56-65": 60.5,
            "65+": 70.0,
        }
        X = pd.DataFrame(
            {
                "age_band": rng.choice(levels, n, p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.05]),
                "x": rng.normal(size=n),
            }
        )
        sample_weight = rng.uniform(0.4, 1.0, n)
        x_mid = np.array([midpoints[v] for v in X["age_band"]], dtype=np.float64)
        mu = np.exp(-1.7 + 0.015 * (x_mid - 45.0) ** 2 / 100 + 0.1 * X["x"].to_numpy())
        y = rng.poisson(mu * sample_weight).astype(float)

        model = SuperGLM(
            features={
                "age_band": OrderedCategorical(
                    values=midpoints, basis=Spline(kind="ps", n_knots=3)
                ),
                "x": Numeric(),
            }
        )
        model.fit(X, y, sample_weight=sample_weight)
        fig = model.plot(engine="plotly", X=X, sample_weight=sample_weight)

        assert fig.layout.xaxis.type == "linear"
        assert list(fig.layout.xaxis.ticktext) == levels

        ordered_scatter = next(
            t for t in fig.data if t.type == "scatter" and t.name == "Relativity"
        )
        smooth_curve = next(t for t in fig.data if t.type == "scatter" and t.name == "Smooth curve")
        np.testing.assert_allclose(
            np.asarray(ordered_scatter.x, dtype=np.float64), list(midpoints.values())
        )
        assert len(smooth_curve.x) == 200
        assert np.issubdtype(np.asarray(smooth_curve.x).dtype, np.number)

    def test_plotly_ordered_categorical_spline_ci_moves_to_hover(self):
        rng = np.random.default_rng(321)
        n = 500
        levels = ["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]
        midpoints = {
            "18-25": 21.5,
            "26-35": 30.5,
            "36-45": 40.5,
            "46-55": 50.5,
            "56-65": 60.5,
            "65+": 70.0,
        }
        X = pd.DataFrame(
            {
                "age_band": rng.choice(levels, n, p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.05]),
                "x": rng.normal(size=n),
            }
        )
        sample_weight = rng.uniform(0.4, 1.0, n)
        x_mid = np.array([midpoints[v] for v in X["age_band"]], dtype=np.float64)
        mu = np.exp(-1.7 + 0.015 * (x_mid - 45.0) ** 2 / 100 + 0.1 * X["x"].to_numpy())
        y = rng.poisson(mu * sample_weight).astype(float)

        model = SuperGLM(
            features={
                "age_band": OrderedCategorical(
                    values=midpoints, basis=Spline(kind="ps", n_knots=3)
                ),
                "x": Numeric(),
            }
        )
        model.fit(X, y, sample_weight=sample_weight)
        fig = model.plot(engine="plotly", X=X, sample_weight=sample_weight)

        ordered_scatter = next(
            t for t in fig.data if t.type == "scatter" and t.name == "Relativity"
        )
        # Markers now carry error bars directly
        assert ordered_scatter.error_y.array is not None
        assert "95% CI:" in (ordered_scatter.hovertemplate or "")
        assert ordered_scatter.hovertext[0] == levels[0]

    def test_plotly_style_overrides_apply(self):
        rng = np.random.default_rng(321)
        n = 500
        levels = ["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]
        midpoints = {
            "18-25": 21.5,
            "26-35": 30.5,
            "36-45": 40.5,
            "46-55": 50.5,
            "56-65": 60.5,
            "65+": 70.0,
        }
        X = pd.DataFrame(
            {
                "age_band": rng.choice(levels, n, p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.05]),
                "x": rng.normal(size=n),
            }
        )
        sample_weight = rng.uniform(0.4, 1.0, n)
        x_mid = np.array([midpoints[v] for v in X["age_band"]], dtype=np.float64)
        mu = np.exp(-1.7 + 0.015 * (x_mid - 45.0) ** 2 / 100 + 0.1 * X["x"].to_numpy())
        y = rng.poisson(mu * sample_weight).astype(float)

        model = SuperGLM(
            features={
                "age_band": OrderedCategorical(
                    values=midpoints, basis=Spline(kind="ps", n_knots=3)
                ),
                "x": Numeric(),
            }
        )
        model.fit(X, y, sample_weight=sample_weight)
        fig = model.plot(
            engine="plotly",
            X=X,
            sample_weight=sample_weight,
            plotly_style={
                "bar_color": "#2244AA",
                "spline_color": "#00AA55",
                "weight_density_color": "#FFAA00",
                "weight_density_edge_color": "#663300",
                "error_bar_color": "#111111",
                "font_color": "#222222",
                "font_border_color": "#FFFFFF",
            },
        )

        ordered_scatter = next(
            t for t in fig.data if t.type == "scatter" and t.name == "Relativity" and len(t.x) > 1
        )
        smooth_curve = next(t for t in fig.data if t.type == "scatter" and t.name == "Smooth curve")
        density_bar = next(t for t in fig.data if t.type == "bar" and t.name == "Exposure")
        numeric_bar = next(t for t in fig.data if t.type == "bar" and t.name == "Relativity")

        assert ordered_scatter.marker.color == "#00AA55"
        assert smooth_curve.line.color == "#00AA55"
        assert density_bar.marker.color == "#FFAA00"
        assert density_bar.marker.line.color == "#663300"
        assert numeric_bar.error_y.color == "#111111"

    def test_plotly_knots_absent_by_default(self, fitted_model):
        """In response mode, knots are absent unless show_knots=True."""
        fig = fitted_model.plot(engine="plotly")
        knot_traces = [t for t in fig.data if t.name == "Interior knots"]
        assert len(knot_traces) == 0

    def test_plotly_knots_shown(self, fitted_model):
        fig = fitted_model.plot(engine="plotly", show_knots=True)
        knot_traces = [t for t in fig.data if t.name == "Interior knots"]
        assert knot_traces
        assert knot_traces[0].visible is True
        assert knot_traces[0].mode == "markers"

    def test_plotly_bases_present_with_show_bases(self, fitted_model):
        """Basis contributions are added when show_bases=True (link-scale data, always)."""
        fig = fitted_model.plot(engine="plotly", show_bases=True)
        basis_traces = [t for t in fig.data if t.name == "Basis contributions"]
        assert len(basis_traces) == 1
        assert basis_traces[0].hoverinfo == "skip"

    def test_plotly_bases_shown_in_link_mode(self, fitted_model):
        """Basis contributions appear on the link scale."""
        fig = fitted_model.plot(engine="plotly", scale="link", show_bases=True)
        basis = [t for t in fig.data if t.name == "Basis contributions"]
        assert basis
        assert basis[0].visible is True
        assert basis[0].hoverinfo == "skip"

    def test_plotly_ci_none(self, fitted_model):
        fig = fitted_model.plot(engine="plotly", ci=None)
        fill_traces = [t for t in fig.data if getattr(t, "fill", None) == "toself"]
        assert len(fill_traces) == 0

    def test_plotly_simultaneous_ci(self, fitted_model):
        fig = fitted_model.plot(engine="plotly", ci="simultaneous")
        sim_traces = [
            t
            for t in fig.data
            if getattr(t, "fill", None) == "toself" and t.name == "95% simultaneous band"
        ]
        assert len(sim_traces) == 1

    def test_plotly_ci_lines_use_neutral_styling(self, fitted_model):
        fig = fitted_model.plot(engine="plotly", ci="pointwise", ci_style="lines")
        fill_traces = [t for t in fig.data if getattr(t, "fill", None) == "toself"]
        assert len(fill_traces) == 0

        ci_trace = next(t for t in fig.data if t.name == "95% pointwise CI")
        assert ci_trace.line.color == "rgba(24, 33, 43, 0.58)"
        assert ci_trace.line.dash == "dash"

    def test_kind_global_is_default(self, fitted_model):
        import plotly.graph_objects as go

        fig = fitted_model.plot(engine="plotly", kind="global")
        assert isinstance(fig, go.Figure)

    def test_kind_local_not_implemented(self, fitted_model):
        with pytest.raises(NotImplementedError, match="kind=.*local"):
            fitted_model.plot("age", kind="local")

    def test_matplotlib_main_effects_unchanged(self, sample_data, fitted_model):
        """Existing matplotlib path still works after plotly wiring."""
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure

        X, y, sample_weight = sample_data
        fig = fitted_model.plot("age", engine="matplotlib", X=X, sample_weight=sample_weight)
        assert isinstance(fig, Figure)

    def test_plotly_interaction_still_works(self, sample_data, interaction_model):
        """Interaction plotly dispatch unchanged after main-effects wiring."""
        import plotly.graph_objects as go

        X, y, sample_weight = sample_data
        fig = interaction_model.plot(
            "age:region", engine="plotly", X=X, sample_weight=sample_weight
        )
        assert isinstance(fig, go.Figure)

    def test_plotly_interaction_respects_n_points(self, sample_data, interaction_model):
        import plotly.graph_objects as go

        fig = interaction_model.plot("age:region", engine="plotly", n_points=61)
        traces = [t for t in fig.data if isinstance(t, go.Scatter) and t.mode == "lines" and t.name]
        assert any(len(t.x) == 61 for t in traces)

    # ── Scale toggle ──────────────────────────────────────

    def test_scale_response_default(self, fitted_model):
        """Default scale='response' produces relativity traces."""
        fig = fitted_model.plot(engine="plotly")
        names = {t.name for t in fig.data}
        assert "Relativity" in names

    def test_scale_link_y_axis(self, fitted_model):
        """Link-scale view uses η in the y-axis title."""
        fig = fitted_model.plot(engine="plotly", scale="link")
        y_title = fig.layout.yaxis.title.text
        assert "η" in y_title or "link" in y_title.lower()
        # Link-scale view autoranges to the link trace rather than keeping the response-scale range.
        assert fig.layout.yaxis.range is None and fig.layout.yaxis.autorange is True

    def test_scale_link_fitted_line_name(self, fitted_model):
        """Link-scale fitted line keeps name 'Relativity'; hover shows η."""
        fig = fitted_model.plot(engine="plotly", scale="link")
        names = {t.name for t in fig.data}
        assert "Relativity" in names
        # The hovertemplate should reference η on link scale
        rel_trace = next(t for t in fig.data if t.name == "Relativity")
        assert "η" in (rel_trace.hovertemplate or "")

    def test_scale_link_reference_at_zero(self, fitted_model):
        """Link-scale reference line at 0, not 1."""
        fig = fitted_model.plot(engine="plotly", scale="link")
        hlines = [s for s in fig.layout.shapes if s.type == "line" and s.y0 == s.y1]
        assert any(s.y0 == 0.0 for s in hlines)

    def test_scale_response_reference_at_one(self, fitted_model):
        """Response-scale reference line at 1."""
        fig = fitted_model.plot(engine="plotly")
        hlines = [s for s in fig.layout.shapes if s.type == "line" and s.y0 == s.y1]
        assert any(s.y0 == 1.0 for s in hlines)

    def test_scale_link_has_basis_contributions(self, fitted_model):
        """Link scale with show_bases shows basis contribution traces."""
        fig = fitted_model.plot(engine="plotly", scale="link", show_bases=True)
        basis = [t for t in fig.data if t.name == "Basis contributions"]
        assert len(basis) >= 1

    def test_scale_response_basis_traces_hidden(self, fitted_model):
        """Basis traces must not distort response-scale autorange."""
        fig_no_bases = fitted_model.plot(engine="plotly", scale="response", show_bases=False)
        fig_bases = fitted_model.plot(engine="plotly", scale="response", show_bases=True)

        # Basis traces exist but are invisible on response scale
        basis = [t for t in fig_bases.data if t.name == "Basis contributions"]
        assert len(basis) >= 1
        assert all(t.visible is False for t in basis)

        # Y-axis autorange should be identical with and without bases
        range_no = fig_no_bases.layout.yaxis.range
        range_with = fig_bases.layout.yaxis.range
        if range_no is not None and range_with is not None:
            assert range_no == range_with

    def test_link_toggle_restores_basis_visibility(self, fitted_model):
        """Clicking Link after starting on response must make basis traces visible."""
        fig = fitted_model.plot(engine="plotly", scale="response", show_bases=True)
        # Find the scale toggle buttons
        toggles = [m for m in fig.layout.updatemenus if m.type == "buttons"]
        assert toggles
        link_btn = next(b for b in toggles[0].buttons if b.label == "Link")
        restyle = link_btn.args[0]
        # The Link restyle must include visible entries that restore basis traces
        assert "visible" in restyle
        vis = restyle["visible"]
        basis_indices = [i for i, t in enumerate(fig.data) if t.name == "Basis contributions"]
        assert basis_indices
        for idx in basis_indices:
            assert vis[idx] is not False, f"Basis trace {idx} not restored by Link toggle"

    def test_scale_link_knots_on_link_curve(self, fitted_model):
        """Link-scale knots are markers on the η curve."""
        fig = fitted_model.plot(engine="plotly", scale="link", show_knots=True)
        knots = [t for t in fig.data if t.name == "Interior knots"]
        assert knots
        assert knots[0].mode == "markers"

    def test_scale_invalid_raises(self, fitted_model):
        with pytest.raises(ValueError, match="scale"):
            fitted_model.plot("age", scale="bogus")

    def test_simultaneous_ci_wider_than_pointwise_on_link(self, fitted_model):
        """Simultaneous link-scale CI should be wider than pointwise."""
        fig = fitted_model.plot(engine="plotly", ci="both", scale="link")
        sim_fill = [
            t
            for t in fig.data
            if getattr(t, "fill", None) == "toself" and "simultaneous" in (t.name or "").lower()
        ]
        pw_fill = [
            t
            for t in fig.data
            if getattr(t, "fill", None) == "toself" and "pointwise" in (t.name or "").lower()
        ]
        assert len(sim_fill) == 1 and len(pw_fill) == 1
        import numpy as np

        sim_y = np.asarray(sim_fill[0].y)
        pw_y = np.asarray(pw_fill[0].y)
        n = len(sim_y) // 2
        sim_span = sim_y[:n] - sim_y[n:][::-1]  # upper - lower
        pw_span = pw_y[:n] - pw_y[n:][::-1]
        assert np.all(sim_span >= pw_span - 1e-12)
        assert np.any(sim_span > pw_span + 1e-12)

    def test_term_dropdown_resets_to_response_scale(self, fitted_model):
        """Switching terms via dropdown should reset to response scale."""
        fig = fitted_model.plot(engine="plotly")
        dropdowns = [m for m in fig.layout.updatemenus if m.type == "dropdown"]
        if not dropdowns:
            pytest.skip("Single-term model, no dropdown")
        btn = dropdowns[0].buttons[0]
        relayout = btn.args[1]
        assert relayout.get("yaxis.title.text") == "Relativity"
        # Scale toggle should be reset to index 0 (Response)
        assert relayout.get("updatemenus[0].active") == 0

    def test_plotly_main_effects_import_error(self, fitted_model):
        """Clear ImportError when plotly is missing."""
        from unittest.mock import patch

        with patch.dict(
            "sys.modules",
            {"plotly": None, "plotly.graph_objects": None, "plotly.subplots": None},
        ):
            with pytest.raises(
                ImportError, match=r"plotly is required.*pip install 'superglm\[plotting\]'"
            ):
                fitted_model.plot(engine="plotly")


# ── drawn values equal the fitted term ─────────────────────────
#
# A reader takes three numbers off a main-effect chart: the relativity
# exp(eta), the pointwise interval exp(eta -/+ z se) with z the normal 97.5%
# quantile, and the simultaneous band exp(eta -/+ c se). These tests read the
# drawn artists back and compare them with those closed forms, label by label.
# exp has relative condition number |arg|, so a drawn value agrees with the
# closed form to a few roundings of that size.
#
# The charts come from an unpenalised Poisson fit, so eta and se have a
# reference that shares no code with superglm: statsmodels' GLM on a design
# built here, with the age basis from SciPy's B-splines on the same interior
# knots. Each test first checks term_inference against that reference, label
# by label, and then the drawn artists against term_inference to rounding, so
# a wrong term_inference fails as surely as a wrong chart.

_UNIT_ROUNDOFF = 2.0**-53
_Z_95 = 1.959963984540054  # scipy.stats.norm.ppf(0.975)
_AGE_KNOTS = (30.0, 45.0, 60.0, 75.0)
# superglm's IRLS stops once the relative deviance change is below this.
_FIT_TOL = 1e-12


@pytest.fixture(scope="module")
def unpenalised_model(sample_data):
    X, y, sample_weight = sample_data
    model = SuperGLM(
        selection_penalty=0.0,
        spline_penalty=0.0,
        tol=_FIT_TOL,
        features={
            "age": Spline(kind="bs", knots=_AGE_KNOTS, penalty="none"),
            "region": Categorical(base="first"),
            "density": Numeric(),
        },
    )
    model.fit(X, y, sample_weight=sample_weight)
    return model


@pytest.fixture(scope="module")
def reference(sample_data):
    """eta and se of each term of ``unpenalised_model`` from statsmodels' Poisson GLM."""
    sm = pytest.importorskip("statsmodels.api")
    from scipy.interpolate import BSpline

    X, y, sample_weight = sample_data
    # Clamped cubic knots outside the data: on the data's range they span the same
    # cubic splines with these interior knots as superglm's basis does. One column
    # goes to the intercept.
    knots = np.r_[[15.0] * 4, _AGE_KNOTS, [90.0] * 4]

    def age_basis(x):
        return BSpline.design_matrix(np.asarray(x, dtype=np.float64), knots, 3).toarray()[:, 1:]

    basis = age_basis(X["age"])
    region = X["region"].to_numpy()
    design = np.column_stack(
        [np.ones(len(X)), basis, region == "B", region == "C", X["density"]]
    ).astype(np.float64)
    fit = sm.GLM(y, design, family=sm.families.Poisson(), var_weights=sample_weight).fit(
        tol=1e-14, maxiter=100
    )
    beta, cov = fit.params, fit.cov_params()
    se = np.sqrt(np.diag(cov))
    spline = slice(1, 1 + basis.shape[1])
    i_b = spline.stop
    # superglm's native constraint: the age curve sums to zero over the training rows.
    centre = basis.mean(axis=0)

    def age(x):
        contrast = age_basis(x) - centre
        return contrast @ beta[spline], np.sqrt(
            np.einsum("ij,jk,ik->i", contrast, cov[spline, spline], contrast)
        )

    def age_critical_value(x, alpha=0.05, n_draws=40_000, library_draws=10_000):
        """The simultaneous band's critical value, the 1 - alpha quantile of
        max_x |f(x)| / se(x) with f ~ N(0, the contrast covariance above), by simulation,
        and the tolerance a simulated library value is held to.

        A sample quantile's Monte Carlo standard error is s sqrt(p (1 - p) / n), with
        s = 1/g(q) the sparsity at the quantile, estimated here from the 0.94 and 0.96
        sample quantiles (about 6.9 on this fixture). At 40,000 draws that is about
        0.0075; term_inference's 10,000 draws carry about 0.015. The two simulations
        are independent, so the tolerance is 4 of their combined standard errors,
        about 0.067.
        """
        contrast = age_basis(x) - centre
        se_x = np.sqrt(np.einsum("ij,jk,ik->i", contrast, cov[spline, spline], contrast))
        root = np.linalg.cholesky(cov[spline, spline])
        draws = np.random.default_rng(0).standard_normal((n_draws, root.shape[0])) @ root.T
        t_max = np.max(np.abs(draws @ contrast.T) / se_x, axis=1)
        p = 1.0 - alpha
        low, c, high = np.quantile(t_max, [p - 0.01, p, p + 0.01])
        sparsity = (high - low) / 0.02
        mc_se = sparsity * np.sqrt(p * (1.0 - p) * (1.0 / n_draws + 1.0 / library_draws))
        return float(c), 4.0 * float(mc_se)

    # A fit stopped at relative deviance change tol lies within about
    # sqrt(tol * deviance) of the optimum in the Fisher-information norm (the
    # deviance is quadratic there), so any contrast is off by that many of its
    # own standard errors, and each row's weight mu_i, and so the covariance,
    # moves by that times the largest se of a row's eta. statsmodels stops at
    # 1e-14, inside superglm's bound; the factor 8 covers both and the step
    # still to come at the stop.
    drift = 8.0 * np.sqrt(_FIT_TOL * fit.deviance)
    row_se = np.sqrt(np.einsum("ij,jk,ik->i", design, cov, design))
    return {
        "age": age,
        "age_critical_value": age_critical_value,
        "region": {"A": (0.0, 0.0), "B": (beta[i_b], se[i_b]), "C": (beta[i_b + 1], se[i_b + 1])},
        "density": (np.array([beta[-1]]), np.array([se[-1]])),
        "drift": drift,
        "se_rtol": drift * float(row_se.max()),
    }


def _assert_matches_reference(eta, se, ref_eta, ref_se, reference):
    """term_inference's eta and se equal the reference to the two fits' convergence."""
    ref_eta = np.asarray(ref_eta, dtype=np.float64)
    ref_se = np.asarray(ref_se, dtype=np.float64)
    # Each eta is held to its own standard error's share of the drift; the base
    # level's eta and se are exactly zero on both sides.
    excess = np.abs(np.asarray(eta, dtype=np.float64) - ref_eta) - reference["drift"] * ref_se
    worst = int(np.argmax(excess))
    assert excess[worst] <= 0.0, (
        f"eta[{worst}] = {eta[worst]!r} against the reference's {ref_eta[worst]!r} "
        f"(se {ref_se[worst]:.6g}, allowed {reference['drift'] * ref_se[worst]:.3g})"
    )
    np.testing.assert_allclose(se, ref_se, rtol=reference["se_rtol"], atol=0)


def _assert_levels_match_reference(ti, reference):
    """Each level's eta and se, read by its label, equal the reference's for that label."""
    eta, se = _eta_se(ti)
    by_label = {str(level): k for k, level in enumerate(ti.levels)}
    assert sorted(by_label) == sorted(reference["region"])
    for level, (ref_eta, ref_se) in reference["region"].items():
        k = by_label[level]
        _assert_matches_reference(eta[k : k + 1], se[k : k + 1], [ref_eta], [ref_se], reference)


def _assert_exp_close(actual, arg):
    arg = np.asarray(arg, dtype=np.float64)
    rtol = 16.0 * _UNIT_ROUNDOFF * (1.0 + float(np.max(np.abs(arg))))
    np.testing.assert_allclose(np.asarray(actual, dtype=np.float64), np.exp(arg), rtol=rtol, atol=0)


def _assert_exp_difference_close(actual, arg_hi, arg_lo):
    """``actual`` equals exp(arg_hi) - exp(arg_lo), an error-bar length."""
    arg_hi = np.asarray(arg_hi, dtype=np.float64)
    arg_lo = np.asarray(arg_lo, dtype=np.float64)
    scale = float(np.max(np.exp(np.maximum(arg_hi, arg_lo))))
    big = float(np.max(np.abs(np.concatenate([arg_hi, arg_lo]))))
    atol = 32.0 * _UNIT_ROUNDOFF * (1.0 + big) * scale
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float64), np.exp(arg_hi) - np.exp(arg_lo), rtol=0, atol=atol
    )


def _eta_se(ti):
    return (
        np.asarray(ti.log_relativity, dtype=np.float64),
        np.asarray(ti.se_log_relativity, dtype=np.float64),
    )


def _line_by_label(ax, label):
    lines = [line for line in ax.lines if line.get_label() == label]
    assert len(lines) == 1, f"expected one line labelled {label!r}, got {len(lines)}"
    return lines[0]


def _band_edges(ax, label, x):
    """Lower and upper y of the filled band ``label`` at each x, from its polygon."""
    bands = [c for c in ax.collections if c.get_label() == label]
    assert len(bands) == 1, f"expected one band labelled {label!r}, got {len(bands)}"
    vertices = np.concatenate([path.vertices for path in bands[0].get_paths()])
    lower = np.empty(len(x))
    upper = np.empty(len(x))
    for i, xi in enumerate(x):
        ys = vertices[vertices[:, 0] == xi, 1]
        assert ys.size >= 2, f"band {label!r} has no edge at x={xi}"
        lower[i], upper[i] = ys.min(), ys.max()
    return lower, upper


class TestDrawnValuesMatchFit:
    def test_matplotlib_spline_panel_draws_fitted_curve_and_both_bands(
        self, unpenalised_model, reference
    ):
        """The spline curve and its two bands are exp(eta), exp(eta -/+ z se) and exp(eta -/+ c se);
        a band drawn at zero width or at the wrong level would pass a presence check."""
        import matplotlib

        matplotlib.use("Agg")

        ti = unpenalised_model.term_inference("age", simultaneous=True)
        x = np.asarray(ti.x, dtype=np.float64)
        eta, se = _eta_se(ti)
        _assert_matches_reference(eta, se, *reference["age"](x), reference)
        c = float(ti.critical_value_simultaneous)
        # max_i |Z_i| >= |Z_1| bounds c below by z; the union bound over the
        # grid's points bounds it above (Bonferroni).
        from scipy.stats import norm

        assert _Z_95 < c <= norm.ppf(1.0 - 0.025 / len(x))
        c_ref, c_tol = reference["age_critical_value"](x)
        assert abs(c - c_ref) <= c_tol, f"critical value {c!r}, simulated {c_ref!r} +/- {c_tol:.3g}"

        ax = unpenalised_model.plot("age", ci="both").axes[0]
        line = _line_by_label(ax, "Relativity")
        np.testing.assert_array_equal(line.get_xdata(), x)
        _assert_exp_close(line.get_ydata(), eta)

        lower, upper = _band_edges(ax, "95% pointwise CI", x)
        _assert_exp_close(lower, eta - _Z_95 * se)
        _assert_exp_close(upper, eta + _Z_95 * se)
        lower, upper = _band_edges(ax, "95% simultaneous band", x)
        _assert_exp_close(lower, eta - c * se)
        _assert_exp_close(upper, eta + c * se)

    def test_matplotlib_numeric_panel_draws_per_unit_relativity_and_interval(
        self, unpenalised_model, reference
    ):
        """A numeric term's flat line and band sit at exp(beta) and exp(beta -/+ z se);
        a rescaled per-unit factor would pass a figure-type check."""
        import matplotlib

        matplotlib.use("Agg")

        ti = unpenalised_model.term_inference("density")
        eta, se = _eta_se(ti)
        assert eta.shape == (1,)
        _assert_matches_reference(eta, se, *reference["density"], reference)

        ax = unpenalised_model.plot("density").axes[0]
        line_y = np.asarray(_line_by_label(ax, "Relativity").get_ydata(), dtype=np.float64)
        _assert_exp_close(line_y, np.full(line_y.shape, eta[0]))

        bands = [c for c in ax.collections if c.get_label() == "95% pointwise CI"]
        assert len(bands) == 1
        band_y = np.concatenate([path.vertices[:, 1] for path in bands[0].get_paths()])
        _assert_exp_close(band_y.min(), eta - _Z_95 * se)
        _assert_exp_close(band_y.max(), eta + _Z_95 * se)

    @pytest.mark.parametrize("term, bands", [("age", 2), ("density", 1)])
    def test_matplotlib_bands_carry_the_level_asked_for(self, unpenalised_model, term, bands):
        """Check that matplotlib labels spline and numeric confidence bands with the requested level.

        If this failed, passing ``alpha=0.2`` would still label bands ``95%`` or keep 95% width.
        """
        import matplotlib

        matplotlib.use("Agg")

        def widths(level, **asked):
            ax = unpenalised_model.plot(term, ci="both", **asked).axes[0]
            drawn = [c for c in ax.collections if str(c.get_label()).startswith(level)]
            return [np.ptp(c.get_paths()[0].vertices[:, 1]) for c in drawn]

        usual, asked = widths("95%"), widths("80%", alpha=0.2)
        assert len(usual) == len(asked) == bands
        assert all(a < b for a, b in zip(asked, usual, strict=True))

    def test_plotly_hover_names_the_level_asked_for(self, unpenalised_model):
        """A confidence level between two whole percentages is written in full."""
        figure = unpenalised_model.plot(engine="plotly", alpha=0.005)
        hovers = [trace.hovertemplate or "" for trace in figure.data]
        named = [text for text in hovers if "% CI" in text]
        assert named and all("99.5% CI" in text for text in named)

    def test_plotly_hover_gives_the_whole_interval_of_a_shortened_bar(self):
        """A bar is cut before it flattens the chart; the interval it names is not."""
        X = pd.DataFrame({"g": [*np.tile(list("ABC"), 30), "D"], "x": np.linspace(0.0, 1.0, 91)})
        model = SuperGLM(
            family="poisson", features={"g": Categorical(), "x": Numeric()}, selection_penalty=0.0
        ).fit(X, np.ones(91))
        term = model.term_inference("g", alpha=0.005)
        assert term.ci_upper.max() > 15.0
        figure = model.plot(engine="plotly", alpha=0.005)
        drawn = next(trace for trace in figure.data if (trace.hovertemplate or "").startswith("g:"))
        np.testing.assert_allclose(np.asarray(drawn.customdata, dtype=float)[:, 1], term.ci_upper)

    def test_matplotlib_categorical_panel_puts_each_level_over_its_label(
        self, unpenalised_model, reference
    ):
        """Each level's point and error bar stand over that level's tick label;
        drawing one level's relativity over another's label would pass a figure-type check."""
        import matplotlib

        matplotlib.use("Agg")

        ti = unpenalised_model.term_inference("region")
        eta, se = _eta_se(ti)
        levels = [str(level) for level in ti.levels]
        assert len(set(np.round(eta, 6))) == len(levels), "fixture needs distinct level effects"
        _assert_levels_match_reference(ti, reference)

        ax = unpenalised_model.plot("region").axes[0]
        tick_x = {
            tick.get_text(): float(pos) for pos, tick in zip(ax.get_xticks(), ax.get_xticklabels())
        }
        assert sorted(tick_x) == sorted(levels)

        assert len(ax.containers) == 1
        data_line, _caplines, (bars,) = ax.containers[0].lines
        point_x = np.asarray(data_line.get_xdata(), dtype=np.float64)
        point_y = np.asarray(data_line.get_ydata(), dtype=np.float64)
        segments = bars.get_segments()
        for k, level in enumerate(levels):
            (i,) = np.flatnonzero(point_x == tick_x[level])
            _assert_exp_close(point_y[i], eta[k])
            seg = np.asarray(segments[i], dtype=np.float64)
            np.testing.assert_array_equal(seg[:, 0], tick_x[level])
            _assert_exp_close(seg[:, 1].min(), eta[k] - _Z_95 * se[k])
            _assert_exp_close(seg[:, 1].max(), eta[k] + _Z_95 * se[k])

    @pytest.mark.skipif(not PLOTLY_AVAILABLE, reason="plotly not installed")
    def test_plotly_explorer_draws_spline_curve_and_both_bands(self, unpenalised_model, reference):
        """The explorer's spline curve and filled bands trace exp(eta), exp(eta -/+ z se) and
        exp(eta -/+ c se); a widened or collapsed band edge would pass a trace-name check."""
        ti = unpenalised_model.term_inference("age", simultaneous=True)
        x = np.asarray(ti.x, dtype=np.float64)
        eta, se = _eta_se(ti)
        _assert_matches_reference(eta, se, *reference["age"](x), reference)
        c = float(ti.critical_value_simultaneous)
        c_ref, c_tol = reference["age_critical_value"](x)
        assert abs(c - c_ref) <= c_tol, f"critical value {c!r}, simulated {c_ref!r} +/- {c_tol:.3g}"
        fig = unpenalised_model.plot(engine="plotly", ci="both")

        (curve,) = [
            t
            for t in fig.data
            if t.name == "Relativity" and len(t.x) == len(x) and t.mode == "lines"
        ]
        np.testing.assert_array_equal(np.asarray(curve.x, dtype=np.float64), x)
        _assert_exp_close(curve.y, eta)

        loop_x = np.concatenate([x, x[::-1]])
        for name, crit in (("95% pointwise CI", _Z_95), ("95% simultaneous band", c)):
            (band,) = [t for t in fig.data if t.name == name and t.fill == "toself"]
            np.testing.assert_array_equal(np.asarray(band.x, dtype=np.float64), loop_x)
            _assert_exp_close(band.y, np.concatenate([eta + crit * se, (eta - crit * se)[::-1]]))

    @pytest.mark.skipif(not PLOTLY_AVAILABLE, reason="plotly not installed")
    def test_plotly_explorer_draws_each_level_and_slope_with_its_interval(
        self, unpenalised_model, reference
    ):
        """Each categorical marker and the numeric bar carry their own exp(eta) and interval
        lengths; a reversed level trace would pass a trace-name check."""
        fig = unpenalised_model.plot(engine="plotly")
        relativity = [t for t in fig.data if t.name == "Relativity"]

        ti = unpenalised_model.term_inference("region")
        eta, se = _eta_se(ti)
        levels = [str(level) for level in ti.levels]
        _assert_levels_match_reference(ti, reference)
        # The explorer clips error bars at max(5 x the largest relativity, 10);
        # the comparison below needs every interval inside that cap.
        assert np.max(np.exp(eta + _Z_95 * se)) < max(5.0 * np.max(np.exp(eta)), 10.0)
        (markers,) = [t for t in relativity if [str(v) for v in t.x] == levels]
        by_label = {str(v): k for k, v in enumerate(markers.x)}
        for k, level in enumerate(levels):
            i = by_label[level]
            _assert_exp_close(markers.y[i], eta[k])
            _assert_exp_difference_close(
                [markers.error_y.array[i]], [eta[k] + _Z_95 * se[k]], [eta[k]]
            )
            _assert_exp_difference_close(
                [markers.error_y.arrayminus[i]], [eta[k]], [eta[k] - _Z_95 * se[k]]
            )

        ti = unpenalised_model.term_inference("density")
        eta, se = _eta_se(ti)
        _assert_matches_reference(eta, se, *reference["density"], reference)
        (bar,) = [t for t in relativity if list(t.x) == ["per unit"]]
        _assert_exp_close(bar.y, eta)
        _assert_exp_difference_close(bar.error_y.array, eta + _Z_95 * se, eta)
        _assert_exp_difference_close(bar.error_y.arrayminus, eta, eta - _Z_95 * se)
