"""Tests for OrderedCategorical feature type."""

import copy
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    Constraint,
    OrderedCategorical,
    PSpline,
    Spline,
    SuperGLM,
    collapse_levels,
)
from superglm.constraints import shape_constraint_certificate
from superglm.features.rebuild import rebuilt_ordered_spec
from superglm.solvers.irls_direct._qp import _QP_FEASIBILITY_TOL

# ── Fixtures ──────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def age_band_data():
    """Synthetic data with ordered age bands."""
    rng = np.random.default_rng(42)
    n = 600
    bands = ["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]
    x = rng.choice(bands, n, p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.05])
    sample_weight = rng.uniform(0.3, 1.0, n)
    midpoints = {
        "18-25": 21.5,
        "26-35": 30.5,
        "36-45": 40.5,
        "46-55": 50.5,
        "56-65": 60.5,
        "65+": 70.0,
    }
    x_numeric = np.array([midpoints[v] for v in x])
    mu = np.exp(-2.0 + 0.01 * (x_numeric - 45) ** 2 / 100)
    y = rng.poisson(mu * sample_weight).astype(float)
    X = pd.DataFrame({"age_band": x})
    return X, y, sample_weight, midpoints, bands


@pytest.fixture(scope="module")
def ordinal_data():
    """Synthetic data with generic ordered levels."""
    rng = np.random.default_rng(123)
    n = 500
    levels = ["Low", "Medium", "High", "Very High"]
    x = rng.choice(levels, n, p=[0.3, 0.3, 0.25, 0.15])
    sample_weight = rng.uniform(0.5, 1.0, n)
    # True effect: monotone increasing
    effect = {"Low": 0.0, "Medium": 0.2, "High": 0.5, "Very High": 0.8}
    mu = np.exp(-1.5 + np.array([effect[v] for v in x]))
    y = rng.poisson(mu * sample_weight).astype(float)
    X = pd.DataFrame({"risk": x})
    return X, y, sample_weight, levels


# ── Constructor Tests ─────────────────────────────────────────────


class TestConstructor:
    def test_values_derive_ordering(self):
        spec = OrderedCategorical(
            values={"C": 3.0, "A": 1.0, "B": 2.0}, basis=Spline(kind="ps", n_knots=2)
        )
        assert spec._ordered_levels == ["A", "B", "C"]

    def test_order_generates_linspace(self):
        spec = OrderedCategorical(order=["X", "Y", "Z"], basis=Spline(kind="ps", n_knots=2))
        assert spec._level_to_value == {"X": 0.0, "Y": 0.5, "Z": 1.0}

    def test_mutual_exclusion_both(self):
        with pytest.raises(ValueError, match="exactly one"):
            OrderedCategorical(values={"A": 1.0}, order=["A"])

    def test_mutual_exclusion_neither(self):
        with pytest.raises(ValueError, match="Must specify"):
            OrderedCategorical()

    def test_invalid_basis(self):
        with pytest.raises(ValueError, match="basis must be"):
            OrderedCategorical(order=["A", "B"], basis="cubic")

    @pytest.mark.parametrize(
        ("shortcut", "value"),
        [("kind", "cr"), ("n_knots", 4), ("degree", 2), ("select", True), ("penalty", "ssp")],
    )
    def test_removed_shortcut_raises_type_error(self, shortcut, value):
        """The five scalar shortcuts were removed in 0.24.0; passing one must
        fail at the constructor with the parameter's own name, not warn and
        build something."""
        with pytest.raises(TypeError, match=shortcut):
            OrderedCategorical(order=["A", "B", "C"], **{shortcut: value})

    def test_removed_shortcut_raises_even_beside_a_spline_basis(self):
        """Before removal a shortcut next to `basis=Spline(...)` was merely
        ignored with a warning; silence now would be indistinguishable from
        the shortcut still working."""
        with pytest.raises(TypeError, match="n_knots"):
            OrderedCategorical(order=["A", "B", "C"], basis=Spline(kind="ps", n_knots=2), n_knots=7)

    @pytest.mark.parametrize("legacy", ["spline", "step"])
    def test_removed_basis_string_names_the_replacement(self, legacy):
        """`basis="spline"`/`basis="step"` were removed in 0.24.0; the error
        must name `basis=Spline(...)` as the way forward."""
        with pytest.raises(ValueError, match=r"basis=Spline\(\.\.\.\)"):
            OrderedCategorical(order=["A", "B", "C"], basis=legacy)


# ── Spline Mode: Build / Transform / Reconstruct ─────────────────


class TestSplineMode:
    def test_build_returns_groupinfo(self, age_band_data):
        X, y, sample_weight, midpoints, _ = age_band_data
        spec = OrderedCategorical(values=midpoints, basis=Spline(kind="ps", n_knots=3))
        result = spec.build(X["age_band"].values, sample_weight=sample_weight)
        # Should return GroupInfo (not a list when select=False)
        from superglm.types import GroupInfo

        assert isinstance(result, GroupInfo)
        assert result.n_cols > 0
        assert result.penalty_matrix is not None

    def test_build_select_returns_single_group_with_components(self, age_band_data):
        X, y, sample_weight, midpoints, _ = age_band_data
        spec = OrderedCategorical(values=midpoints, basis=Spline(kind="ps", n_knots=3, select=True))
        result = spec.build(X["age_band"].values, sample_weight=sample_weight)
        assert not isinstance(result, list)
        assert result.penalty_components is not None
        assert len(result.penalty_components) == 2  # null + wiggle

    def test_transform_shape(self, age_band_data):
        X, y, sample_weight, midpoints, _ = age_band_data
        spec = OrderedCategorical(values=midpoints, basis=Spline(kind="ps", n_knots=3))
        spec.build(X["age_band"].values, sample_weight=sample_weight)
        T = spec.transform(X["age_band"].values)
        assert T.shape[0] == len(X)

    def test_reconstruct_has_level_annotations(self, age_band_data):
        X, y, sample_weight, midpoints, bands = age_band_data
        # Use full model pipeline so R_inv is set correctly
        model = SuperGLM(
            features={
                "age_band": OrderedCategorical(values=midpoints, basis=Spline(kind="ps", n_knots=3))
            },
        )
        model.fit(X, y, sample_weight=sample_weight)
        spec = model._specs["age_band"]
        beta_combined = model._result.beta[model._groups[0].sl]
        raw = spec.reconstruct(beta_combined)
        # Should have standard spline keys
        assert "x" in raw
        assert "log_relativity" in raw
        assert "relativity" in raw
        # Plus per-level annotations
        assert "levels" in raw
        assert "level_values" in raw
        assert "level_log_relativities" in raw
        assert "level_relativities" in raw
        assert set(raw["levels"]) == set(bands)

    def test_unseen_level_raises(self, age_band_data):
        X, y, sample_weight, midpoints, _ = age_band_data
        spec = OrderedCategorical(values=midpoints)
        spec.build(X["age_band"].values, sample_weight=sample_weight)
        with pytest.raises(ValueError, match="unseen"):
            spec.transform(np.array(["UNKNOWN"]))

    def test_n_knots_clamping_applies_to_the_default_basis(self):
        """The default P-spline's n_knots=5 must clamp to n_levels-1 with the
        same warning an explicit Spline gets."""
        with pytest.warns(UserWarning, match="clamped"):
            spec = OrderedCategorical(order=["A", "B", "C"])
        assert spec._spline.n_knots == 2  # min(5, 3-1) = 2
        assert spec.n_knots == 2  # the derived attribute reports the clamped value

    def test_spline_matches_manual(self, age_band_data):
        """Spline mode should produce the same result as manual Spline on midpoints."""
        from superglm.features.spline import PSpline

        X, y, sample_weight, midpoints, _ = age_band_data
        x_vals = X["age_band"].values
        x_numeric = np.array([midpoints[v] for v in x_vals])

        # Manual spline
        manual_spline = PSpline(n_knots=3, degree=3, penalty="ssp")
        manual_info = manual_spline.build(x_numeric, sample_weight=sample_weight)

        # OrderedCategorical
        spec = OrderedCategorical(values=midpoints, basis=Spline(kind="ps", n_knots=3))
        ocat_info = spec.build(x_vals, sample_weight=sample_weight)

        # Same penalty matrix
        np.testing.assert_allclose(ocat_info.penalty_matrix, manual_info.penalty_matrix)
        # Same number of columns
        assert ocat_info.n_cols == manual_info.n_cols


# ── Reporting Base ────────────────────────────────────────────────


class TestReportingBase:
    def test_base_level_most_exposed(self, ordinal_data):
        X, y, sample_weight, levels = ordinal_data
        spec = OrderedCategorical(
            order=levels, base="most_exposed", basis=Spline(kind="ps", n_knots=3)
        )
        spec.build(X["risk"].values, sample_weight=sample_weight)
        # Should pick the level with highest total sample_weight
        assert spec._base_level in levels

    def test_base_level_explicit(self, ordinal_data):
        X, y, sample_weight, levels = ordinal_data
        spec = OrderedCategorical(order=levels, base="High", basis=Spline(kind="ps", n_knots=3))
        spec.build(X["risk"].values, sample_weight=sample_weight)
        assert spec._base_level == "High"


# ── Edge Cases ────────────────────────────────────────────────────


class TestEdgeCases:
    def test_order_single_value_linspace(self):
        """Single level should produce value=0.0."""
        # This is degenerate but shouldn't crash; the default n_knots clamps
        # to n_levels - 1 = 0 with the usual warning.
        with pytest.warns(UserWarning, match="clamped to 0"):
            spec = OrderedCategorical(order=["Only"])
        assert spec._level_to_value == {"Only": 0.0}

    def test_unseen_level_at_predict(self, ordinal_data):
        X, y, sample_weight, levels = ordinal_data
        spec = OrderedCategorical(order=levels, basis=Spline(kind="ps", n_knots=3))
        spec.build(X["risk"].values, sample_weight=sample_weight)
        with pytest.raises(ValueError, match="unseen"):
            spec.transform(np.array(["UNKNOWN"]))


_UNDECLARED_AT_FIT = (
    "Training data contains levels this OrderedCategorical does not declare: ['E']. "
    "Declared: {declared}. Add them to order= or values=, or to specials= for a level off "
    "the ordered axis, or leave those rows out."
)


class TestFitRefusals:
    """A fit refuses a level in its own words, never the predict-time sentence."""

    @pytest.mark.parametrize(
        ("spec", "declared"),
        [
            pytest.param(
                lambda: OrderedCategorical(order=["A", "B", "C", "D"]),
                "['A', 'B', 'C', 'D']",
                id="order",
            ),
            pytest.param(
                lambda: OrderedCategorical(values={"A": 1.0, "B": 2.0, "C": 4.0, "D": 8.0}),
                "['A', 'B', 'C', 'D']",
                id="values",
            ),
            pytest.param(
                lambda: OrderedCategorical(order=["A", "B", "C", "D"], specials=["MISSING"]),
                "['A', 'B', 'C', 'D', 'MISSING']",
                id="specials",
            ),
            pytest.param(
                lambda: OrderedCategorical(
                    order=["A", "B", "C", "D"],
                    grouping=collapse_levels(["A", "B", "C", "D"], groups={"CD": ["C", "D"]}),
                ),
                "['A', 'B', 'C', 'D']",
                id="grouped",
            ),
        ],
    )
    def test_an_undeclared_level_is_refused_as_training_data(self, spec, declared):
        x = np.array(["A", "B", "C", "D", "E", "E"], dtype=object)
        with pytest.raises(ValueError) as refused, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spec().build(x)
        assert str(refused.value) == _UNDECLARED_AT_FIT.format(declared=declared)

    def test_a_declared_level_the_grouping_does_not_cover_is_named_as_such(self):
        # The grouping was built from a column that lacked D, which is declared.
        grouping = collapse_levels(["A", "B", "C"], groups={"BC": ["B", "C"]})
        spec = OrderedCategorical(order=["A", "B", "C", "D"], grouping=grouping)
        with pytest.raises(ValueError) as refused, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spec.build(np.array(["A", "B", "C", "D"], dtype=object))
        assert str(refused.value) == (
            "Training data contains levels the grouping does not cover: ['D']. Covered: "
            "['A', 'B', 'C']. Build the grouping from the full column, or leave those rows out."
        )

    def test_a_missing_value_is_still_a_broken_column(self):
        spec = OrderedCategorical(order=["A", "B", "C"])
        with pytest.raises(ValueError, match=r"^Categorical column contains missing values"):
            spec.build(np.array(["A", "B", None], dtype=object))


# ── Integration Tests ─────────────────────────────────────────────


@pytest.fixture(scope="module")
def _fitted_age_band_spline(age_band_data):
    X, y, sample_weight, midpoints, _ = age_band_data
    model = SuperGLM(
        features={
            "age_band": OrderedCategorical(values=midpoints, basis=Spline(kind="ps", n_knots=3))
        },
    )
    model.fit(X, y, sample_weight=sample_weight)
    return model


class TestIntegrationSpline:
    def test_fit_predict(self, age_band_data, _fitted_age_band_spline):
        X, *_ = age_band_data
        preds = _fitted_age_band_spline.predict(X)
        assert preds.shape == (len(X),)
        assert np.all(preds > 0)

    def test_summary(self, age_band_data, _fitted_age_band_spline):
        *_, bands = age_band_data
        s = _fitted_age_band_spline.summary()
        text = str(s)
        assert "age_band[18-25]" in text
        assert f"age_band[{bands[-1]}]" in text
        level_rows = [r for r in s._coef_rows if r.group == "age_band" and not r.is_spline]
        assert len(level_rows) == len(bands)
        assert all(r.name.startswith("age_band[") for r in level_rows)
        assert not any(r.name == "age_band" and r.coef is not None for r in s._coef_rows)
        assert all(np.isfinite(r.se) and r.se >= 0 for r in level_rows if r.se is not None)

    def test_relativities(self, _fitted_age_band_spline):
        rels = _fitted_age_band_spline.relativities()
        assert "age_band" in rels
        df = rels["age_band"]
        assert "relativity" in df.columns

    def test_term_inference(self, age_band_data, _fitted_age_band_spline):
        *_, bands = age_band_data
        ti = _fitted_age_band_spline.term_inference("age_band")
        # Primary output is categorical (K levels), not a continuous curve
        assert ti.kind == "categorical"
        assert ti.levels is not None
        assert set(ti.levels) == set(bands)
        assert len(ti.relativity) == len(bands)

    def test_spline_se_at_levels(self, age_band_data, _fitted_age_band_spline):
        """Spline mode SEs should be at the K category positions, not on a grid."""
        *_, bands = age_band_data
        ti = _fitted_age_band_spline.term_inference("age_band")
        se = ti.se_log_relativity
        assert se is not None
        # SE array should have K entries (one per level), not 200
        assert len(se) == len(bands)
        assert np.all(np.isfinite(se))
        assert np.all(se >= 0)
        assert np.any(se > 0)
        assert np.max(se) < 5.0

    def test_smooth_curve_for_plotting(self, _fitted_age_band_spline):
        """Spline mode should provide a smooth_curve for plotting."""
        ti = _fitted_age_band_spline.term_inference("age_band")
        curve = ti.smooth_curve
        assert curve is not None
        # Continuous grid (default 200 points)
        assert len(curve.x) == 200
        assert len(curve.relativity) == 200
        assert curve.se_log_relativity is not None
        assert len(curve.se_log_relativity) == 200
        assert curve.ci_lower is not None
        assert curve.ci_upper is not None

    def test_relativities_per_level(self, age_band_data, _fitted_age_band_spline):
        """relativities() should return per-level output, not a continuous curve."""
        *_, bands = age_band_data
        rels = _fitted_age_band_spline.relativities(with_se=True)
        df = rels["age_band"]
        assert "level" in df.columns
        assert len(df) == len(bands)
        assert "se_log_relativity" in df.columns
        assert np.all(np.isfinite(df["se_log_relativity"].values))


class TestIntegrationReml:
    def test_fit_reml_spline(self, age_band_data):
        X, y, sample_weight, midpoints, _ = age_band_data
        model = SuperGLM(
            features={
                "age_band": OrderedCategorical(values=midpoints, basis=Spline(kind="ps", n_knots=3))
            },
        )
        model.fit_reml(X, y, sample_weight=sample_weight)
        assert model._reml_result is not None
        assert model._reml_result.converged
        assert len(model._reml_result.lambdas) > 0
        preds = model.predict(X)
        assert np.all(preds > 0)

    def test_fit_reml_select(self, age_band_data):
        X, y, sample_weight, midpoints, _ = age_band_data
        model = SuperGLM(
            features={
                "age_band": OrderedCategorical(
                    values=midpoints, basis=Spline(kind="ps", n_knots=3, select=True)
                )
            },
        )
        # Explicit loose tolerance: the select=True null direction marches
        # toward the lambda bound and the Newton endgame stalls
        # (line_search_failed) above the tight publication bar at reproducible
        # lambdas. The subject here is that select=True fits under REML, not
        # the stopping criterion's endgame classification.
        model.fit_reml(X, y, sample_weight=sample_weight, reml_tol=1e-6)
        assert model._reml_result is not None
        assert model._reml_result.converged


class TestIntegrationMixed:
    def test_ocat_with_other_features(self, age_band_data):
        """OrderedCategorical works alongside other feature types."""
        X, y, sample_weight, midpoints, _ = age_band_data
        rng = np.random.default_rng(42)
        X = X.copy()
        X["region"] = rng.choice(["A", "B", "C"], len(X))
        model = SuperGLM(
            features={
                "age_band": OrderedCategorical(
                    values=midpoints, basis=Spline(kind="ps", n_knots=3)
                ),
                "region": Categorical(base="first"),
            },
        )
        model.fit(X, y, sample_weight=sample_weight)
        preds = model.predict(X)
        assert preds.shape == (len(X),)
        assert np.all(preds > 0)


class TestSplineObjectBasis:
    """OrderedCategorical with a Spline() object as basis."""

    def test_spline_object_builds_and_fits(self, age_band_data):
        from superglm.features.spline import Spline

        X, y, sample_weight, _, _ = age_band_data
        spec = OrderedCategorical(
            order=sorted(X["age_band"].unique()),
            basis=Spline(n_knots=4, kind="bs"),
        )
        model = SuperGLM(
            family="poisson",
            features={"age_band": spec},
            selection_penalty=0.0,
        )
        model.fit(X, y, sample_weight=sample_weight)
        assert model.result.converged

    def test_spline_object_inherits_constraint(self, age_band_data):
        X, y, sample_weight, _, _ = age_band_data
        spec = OrderedCategorical(
            order=sorted(X["age_band"].unique()),
            basis=PSpline(n_knots=4, constraint=Constraint.fit.increasing),
        )
        assert spec._spline.monotone == "increasing"
        assert spec._spline.monotone_mode == "fit"
        model = SuperGLM(
            family="poisson",
            features={"age_band": spec},
            selection_penalty=0.0,
        )
        model.fit(X, y, sample_weight=sample_weight)
        assert model.result.converged
        assert spec._spline.monotone == "increasing"
        assert spec._spline.monotone_mode == "fit"

    @pytest.mark.parametrize("kind", ["cr", "bs"])
    @pytest.mark.parametrize("direction", ["increasing", "decreasing"])
    def test_fit_time_monotone_on_qp_bases(self, ordinal_data, kind, direction):
        """A fit-time monotone constraint must work on the QP bases, not just ps.

        `OrderedCategorical.build()` delegates to its inner spline, and that
        spline stamps ``monotone_engine="qp"`` on the GroupInfo it returns. The
        builder then asked the OUTER spec -- the OrderedCategorical -- for the
        raw constraint geometry, which only the inner spline owns, and died with
        "its raw constraint geometry is unavailable". `ps` masked this because it
        routes through SCOP instead and never takes the QP branch.
        """
        from superglm.features.spline import Spline

        X, y, sample_weight, levels = ordinal_data
        spec = OrderedCategorical(
            order=levels,
            basis=Spline(kind=kind, k=5, constraint=getattr(Constraint.fit, direction)),
        )
        model = SuperGLM(family="poisson", features={"risk": spec}, selection_penalty=0.0)
        model.fit(X, y, sample_weight=sample_weight)
        assert model.result.converged
        # A monotone curve alone cannot prove the QP path engaged -- postfit
        # repair or SCOP could produce one too. Pin the dispatch this fix
        # delegates: the fitted group must carry the QP engine stamp.
        engines = {g.monotone_engine for g in model._groups if g.feature_name == "risk"}
        assert "qp" in engines and "scop" not in engines, engines

        rels = model.reconstruct_feature("risk")["level_log_relativities"]
        curve = np.array([rels[lev] for lev in levels], dtype=float)
        steps = np.diff(curve)
        # Feasibility slack derived from dtype epsilon and the output's own
        # scale, not a hard-coded absolute (AGENTS numerical test policy).
        slack = np.finfo(float).eps ** 0.5 * max(1.0, float(np.max(np.abs(curve))))
        if direction == "increasing":
            assert np.all(steps >= -slack), f"not increasing: {steps}"
            # One-sided monotonicity alone is satisfied by an all-zero
            # collapsed block, so a reversed constraint direction would still
            # pass. The fixture's true effect rises 0 -> 0.8: pin that the
            # constrained fit RECOVERS the rise.
            assert curve[-1] - curve[0] > 0.1, f"no material rise: {curve}"
        else:
            assert np.all(steps <= slack), f"not decreasing: {steps}"
            # Against rising truth a decreasing-constrained fit can at best
            # go flat; a material rise here means the constraint was dropped.
            assert curve[-1] - curve[0] < 0.05, f"constraint not binding: {curve}"

    def test_fit_time_monotone_on_qp_bases_under_reml(self, ordinal_data):
        """`model/reml_setup.py` restores QP constraints through a second, separate
        lookup of the same raw geometry, so REML pins its own call site."""
        from superglm.features.spline import Spline

        X, y, sample_weight, levels = ordinal_data
        spec = OrderedCategorical(
            order=levels,
            basis=Spline(kind="cr", k=5, constraint=Constraint.fit.increasing),
        )
        model = SuperGLM(family="poisson", features={"risk": spec})
        model.fit_reml(X, y, sample_weight=sample_weight)
        engines = {g.monotone_engine for g in model._groups if g.feature_name == "risk"}
        assert "qp" in engines and "scop" not in engines, engines

        rels = model.reconstruct_feature("risk")["level_log_relativities"]
        curve = np.array([rels[lev] for lev in levels], dtype=float)
        steps = np.diff(curve)
        slack = np.finfo(float).eps ** 0.5 * max(1.0, float(np.max(np.abs(curve))))
        assert np.all(steps >= -slack), f"not increasing: {steps}"
        assert curve[-1] - curve[0] > 0.1, f"no material rise: {curve}"

    def test_fit_time_monotone_composes_with_specials(self, ordinal_data):
        """`specials=` is the one delegation shape the wrapper reshapes: the
        build returns two GroupInfos and row-expands the spline block, so the
        forwarded raw constraint -- stated in the inner spline's coefficient
        space -- meets a design whose rows and columns the wrapper rearranged.
        The identifiability projection is built on the ordered rows only and
        the special block is unpenalized, so the composition holds; this pins
        it against future changes to either block."""
        from superglm.features.spline import Spline

        X, y, sample_weight, levels = ordinal_data
        X = X.copy()
        special_rows = np.arange(len(X)) % 10 == 0
        X.loc[special_rows, "risk"] = "MISSING"
        spec = OrderedCategorical(
            order=levels,
            specials=["MISSING"],
            basis=Spline(kind="cr", k=5, constraint=Constraint.fit.increasing),
        )
        model = SuperGLM(family="poisson", features={"risk": spec}, selection_penalty=0.0)
        model.fit(X, y, sample_weight=sample_weight)
        assert model.result.converged
        # A monotone curve alone cannot prove the QP path engaged -- postfit
        # repair or SCOP could produce one too. Pin the dispatch this fix
        # delegates: the fitted group must carry the QP engine stamp.
        engines = {g.monotone_engine for g in model._groups if g.feature_name == "risk"}
        assert "qp" in engines and "scop" not in engines, engines

        rels = model.reconstruct_feature("risk")["level_log_relativities"]
        curve = np.array([rels[lev] for lev in levels], dtype=float)
        steps = np.diff(curve)
        slack = np.finfo(float).eps ** 0.5 * max(1.0, float(np.max(np.abs(curve))))
        assert np.all(steps >= -slack), f"not increasing: {steps}"
        assert curve[-1] - curve[0] > 0.1, f"no material rise: {curve}"
        assert "MISSING" in rels

    def test_repr_shows_spline_object(self):
        from superglm.features.spline import Spline

        spec = OrderedCategorical(
            order=["a", "b", "c", "d"],
            basis=Spline(n_knots=3),
        )
        r = repr(spec)
        assert "OrderedCategorical" in r
        assert "4 levels" in r

    def test_n_knots_clamped_for_spline_object(self):
        from superglm.features.spline import Spline

        with pytest.warns(UserWarning, match="clamped"):
            spec = OrderedCategorical(
                order=["a", "b", "c"],  # 3 levels → max 2 knots
                basis=Spline(n_knots=10),
            )
        assert spec._spline.n_knots == 2


# ── Post-fit shape repair and structured rejection on the wrapper ──


@pytest.fixture(scope="module")
def dipping_ordinal_data():
    """Ordered levels whose true effect DIPS, so a monotone repair must bind.

    ``ordinal_data``'s truth is monotone by construction, so a post-fit
    ``increasing`` repair on it is a no-op whether or not the repair engine
    ever sees the term -- it measures nothing. The designed dip here is the
    signal: an unrepaired fit must reproduce it, a repaired one must not.
    """
    rng = np.random.default_rng(20260815)
    levels = [f"B{i:02d}" for i in range(12)]
    effect = np.array([0.0, 0.30, 0.60, 0.90, 1.20, 0.10, -0.20, 0.05, 0.60, 1.00, 1.30, 1.60])
    idx = np.repeat(np.arange(len(levels)), 60)
    X = pd.DataFrame({"band": np.array(levels, dtype=object)[idx]})
    y = effect[idx] + 0.10 * rng.normal(size=idx.size)
    return X, y, levels, effect


def _designed_excursion(effect):
    """The INTERIOR fall the fixture designs in: peak before the trough, to it.

    Not ``max(effect) - min(effect[argmax(effect):])``, which is the obvious
    spelling and is silently zero here: this truth ENDS at its global maximum
    (1.60 at the last level), so that slice is a singleton and every guard
    built on it degrades to ``> 0``. The quantity the tests want is the drop a
    monotone repair has to remove, which is the descent into the trough.
    """
    effect = np.asarray(effect, dtype=float)
    trough = int(np.argmin(effect))
    return float(np.max(effect[: trough + 1]) - effect[trough])


# Floor for "the unrepaired fit still carries the fixture's dip". A DEGENERATION
# DETECTOR, not a calibration: how much of a designed excursion a penalized
# smooth reproduces depends on lambda, the knots and the data, with no closed
# form to derive a fraction from. So the value has to sit well below what a
# working fixture realises and well above zero. Measured across both bases and
# the specials variant, the fits realise 0.278-0.677 of the designed excursion;
# one tenth leaves the tightest case a factor of 2.8, which is margin against a
# different BLAS rather than margin fitted to the observation.
_DIP_REALISATION_FLOOR = 0.10

# Separate constant because it bounds a DIFFERENT quantity, and sharing one
# would let a single measurement look like it justified both. This floors the
# movement of the REPAIRED curve on the `decreasing` arm -- `max|after-before|`,
# not the unrepaired single-step drop above. Measured on the same fixture: the
# curve moves 1.147x (`cr`) and 1.143x (`ps`) of the designed excursion, because
# the weighted projection of a rising curve onto the decreasing cone is
# essentially the constant, so it travels roughly the curve's whole span. A
# tenth leaves a factor of 11.
_DECREASING_MOVEMENT_FLOOR = 0.10


def _level_curve(model, name, levels):
    rels = model.reconstruct_feature(name)["level_log_relativities"]
    return np.array([rels[lev] for lev in levels], dtype=float)


def _monotone_slack(curve):
    """Feasibility slack from dtype epsilon and the curve's own scale."""
    return np.finfo(float).eps ** 0.5 * max(1.0, float(np.max(np.abs(curve))))


class TestOrderedCategoricalShapeDispatch:
    """A declared shape constraint must bind on the WRAPPER, not only on a
    bare ``Spline``. Both engines below filtered on ``isinstance(spec,
    _SplineBase)`` before reading the constraint, and an ``OrderedCategorical``
    is not one -- so the declaration reached neither.
    """

    @pytest.mark.parametrize("kind", ["cr", "ps"])
    @pytest.mark.parametrize("direction", ["increasing", "decreasing"])
    def test_postfit_repair_reaches_the_wrapped_spline(self, dipping_ordinal_data, kind, direction):
        from superglm.features.spline import Spline

        X, y, levels, effect = dipping_ordinal_data
        designed_dip = _designed_excursion(effect)
        # Fixture self-check: the truth must actually design a fall in, or
        # every guard below is measuring nothing.
        assert designed_dip == pytest.approx(1.40)
        spec = OrderedCategorical(
            order=levels,
            basis=Spline(kind=kind, n_knots=8, constraint=getattr(Constraint.postfit, direction)),
        )
        model = SuperGLM(family="gaussian", features={"band": spec}, selection_penalty=0.0).fit(
            X, y
        )

        # The unrepaired fit must carry the designed dip, or the repair has
        # nothing to bind on and a green test would measure nothing. The
        # fraction lives at `_DIP_REALISATION_FLOOR` and is justified there --
        # not restated here, so the two cannot drift.
        before = _level_curve(model, "band", levels)
        assert float(-np.min(np.diff(before))) > _DIP_REALISATION_FLOOR * designed_dip, before

        model.apply_shape_postfit(X)

        after = _level_curve(model, "band", levels)
        steps = np.diff(after)
        slack = _monotone_slack(after)
        if direction == "increasing":
            assert np.all(steps >= -slack), f"not increasing: {steps}"
            # One-sided monotonicity alone is satisfied by an all-zero
            # collapsed block, so pin that the repaired curve still carries
            # the truth's overall rise rather than having gone flat.
            assert after[-1] - after[0] > 0.5 * (effect[-1] - effect[0]), after
        else:
            assert np.all(steps <= slack), f"not decreasing: {steps}"
            # NOT a mirror of the branch above, and the asymmetry is the point.
            # The fixture's truth rises overall, so the weighted projection of
            # it onto the DECREASING cone is essentially the constant -- which
            # means `steps <= slack` here is satisfied by exactly the collapsed
            # block the increasing branch guards against, and cannot be the
            # discriminating assertion. What this arm actually pins is that the
            # engine ran with the direction it was handed: the recorded repair
            # below carries `kind == "decreasing"`, and the curve had to move a
            # long way to get flat. Asserting a rise here would be asserting
            # the constraint failed.
            assert float(np.max(np.abs(after - before))) > (
                _DECREASING_MOVEMENT_FLOOR * designed_dip
            ), after

        # Pin the DISPATCH as well, not just the shape: a monotone curve alone
        # could come from anywhere, but a recorded repair means the engine saw
        # the term.
        assert "band" in model._shape_repairs
        repair = model._shape_repairs["band"]
        assert repair.kind == direction
        assert repair.max_violation_after <= repair.max_violation_before

    @pytest.mark.parametrize("kind", ["cr", "ps"])
    def test_postfit_repair_matches_the_unwrapped_spline(self, dipping_ordinal_data, kind):
        """The definition of the fix: the wrapper reaches the engine the plain
        term already used, so the two must agree.

        A shape assertion alone cannot say that. It passes for any repair that
        happens to produce a monotone curve, including one that repaired the
        wrong coefficient space or weighted the grid by the wrong rows. Pinning
        the wrapped result against an unwrapped ``Spline`` on the same mapped
        level positions, same knots, same constraint, same data, says the
        stronger thing -- and would fail loudly on a future change that made the
        two diverge, instead of requiring the numbers to be re-measured by hand.
        """
        from superglm.features.spline import Spline

        X, y, levels, _ = dipping_ordinal_data
        # The positions `OrderedCategorical` maps `order=` onto, made explicit.
        positions = np.linspace(0.0, 1.0, len(levels))
        X = X.copy()
        X["pos"] = positions[[levels.index(lev) for lev in X["band"]]]
        constraint = Constraint.postfit.increasing

        wrapped = SuperGLM(
            family="gaussian",
            features={
                "band": OrderedCategorical(
                    order=levels, basis=Spline(kind=kind, n_knots=8, constraint=constraint)
                )
            },
            selection_penalty=0.0,
        ).fit(X, y)
        plain = SuperGLM(
            family="gaussian",
            features={"pos": Spline(kind=kind, n_knots=8, constraint=constraint)},
            selection_penalty=0.0,
        ).fit(X, y)

        # Captured before the repair overwrites them: the certificate below is
        # the object whose roundoff bounds the violation comparison, and it can
        # only be formed from the coefficients the violation was computed on.
        wrapped_groups = [g for g in wrapped._groups if g.feature_name == "band"]
        pre_repair_beta = np.concatenate([wrapped.result.beta[g.sl] for g in wrapped_groups])
        pre_repair_certificate = shape_constraint_certificate(
            wrapped._specs["band"]._basis_spline, pre_repair_beta, "increasing"
        )

        wrapped.apply_shape_postfit(X)
        plain.apply_shape_postfit(X)

        wrapped_curve = _level_curve(wrapped, "band", levels)
        plain_curve = np.asarray(plain.predict(pd.DataFrame({"pos": positions})), dtype=float)
        plain_curve = plain_curve - plain_curve[0]

        # Tolerance derived, not chosen. Given one design, a level value is
        # reached by assembling a k-term basis row, a factorization-based solve
        # of the k-by-k system, the cone projection, and the reconstruction --
        # a chain whose accumulated float64 error is bounded by a low-degree
        # polynomial in k times the unit roundoff (Higham, *Accuracy and
        # Stability of Numerical Algorithms*, 2nd ed., Lemma 3.1 for the inner
        # products, §9.3 for the solve's backward error), scaled by the
        # magnitude of the quantity itself. Taking that polynomial as k**2 for
        # a well-conditioned design gives the bound below; k is read off the
        # fitted group rather than hard-coded, so a knot-count change moves the
        # bound with it. Observed at 2.5 ulps of scale (`cr`) and 9.8 (`ps`),
        # against a bound of k**2 = 81 -- roundoff, with room for a different
        # BLAS to order the sums differently, and roughly nine orders of
        # magnitude tighter than the 0.41-0.68 divergence the unfixed code
        # shows, which is what makes the assertion discriminating.
        n_cols = sum(g.size for g in wrapped_groups)
        eps = np.finfo(np.float64).eps
        scale = max(1.0, float(np.max(np.abs(wrapped_curve))))
        atol = n_cols**2 * eps * scale
        np.testing.assert_allclose(wrapped_curve, plain_curve, rtol=0.0, atol=atol)

        # `max_violation_before` is NOT a reduction over the fitted curve --
        # `monotonicity_violation` is that function and nothing here calls it.
        # This field carries the certificate's `violation`, which is
        # `max(0, -min(rows @ beta))` over analytically located extrema of the
        # DERIVATIVE, in raw coefficient space. That is why the numbers exceed
        # the curve's own range. So the bound has to come from the inner
        # product the certificate actually forms: `n_cols * eps` for its
        # accumulation, times the row scale the certificate reports and the
        # coefficient norm it multiplies -- an ABSOLUTE bound, because the
        # quantity can cancel to near zero and a relative one would then demand
        # more than float64 can deliver. The extremum LOCATIONS may differ
        # slightly between the two paths, but each is a stationary point of the
        # derivative, so that difference enters the value at second order and
        # does not govern this bound. Observed 8.9e-16 (`cr`) and exactly 0
        # (`ps`) against bounds of 5.9e-14 and 1.1e-13.
        violation_atol = (
            n_cols
            * eps
            * pre_repair_certificate.maximum_row_norm
            * float(np.linalg.norm(pre_repair_beta))
        )
        assert wrapped._shape_repairs["band"].max_violation_before == pytest.approx(
            plain._shape_repairs["pos"].max_violation_before,
            rel=0.0,
            abs=violation_atol,
        )

        # And the reason the two agree at all, asserted EXACTLY rather than to
        # any tolerance: the axis the wrapper resolves from labels is bitwise
        # the float64 column the plain term reads straight off the frame. That
        # is what makes the comparison above a statement about arithmetic
        # ordering rather than about two different geometries that happen to
        # land close. Asserted last so the curve comparison owns the failure
        # message when the dispatch is broken.
        axis, axis_rows = wrapped._specs["band"].shape_axis(X["band"].to_numpy())
        assert axis_rows.all()
        assert np.array_equal(axis, X["pos"].to_numpy())

    def test_postfit_repair_on_a_selected_wrapper_repairs_and_carries_the_level(
        self, dipping_ordinal_data
    ):
        """``select=True`` skips the inner spline's identifiability projection,
        so the term's design columns no longer sum to zero. A plain ``Spline``
        in that state still repairs, because runtime canonicalization registers
        it and its recorded ``column_means`` cancel the level the repair moves;
        an ``OrderedCategorical`` is not registered -- it fails that module's
        ``hasattr(spec, "_basis_matrix")`` test, because it WRAPS the spline
        that carries the matrix -- so nothing cancelled it and the publication
        check refused with "fitted centering changed". Issue #311: a declared
        constraint that is unusable on the wrapper for a reason that has
        nothing to do with the constraint.

        Shape alone would not say the fix is right -- it passes for a repair
        that dropped the level the guard was reading, which is the one way
        relaxing that guard could go wrong. So the level is measured on the
        published model and the deviance is bounded by what LOSING it would
        cost, against the unwrapped ``select=True`` control, which repairs today
        from a bit-identical fit.

        Not compared curve-for-curve with that control, unlike the
        ``select=False`` case above: canonicalization moves the registered
        term's level into the intercept and leaves the wrapper's in its
        coefficients, so the two reconstructions anchor at different constants,
        and the weighted projection of a shifted target is a different point.
        That asymmetry is pre-existing -- the fits are bit-identical, asserted
        below -- and is not what this test is about.
        """
        from superglm.features.spline import Spline

        X, y, levels, effect = dipping_ordinal_data
        X = X.copy()
        positions = np.linspace(0.0, 1.0, len(levels))
        X["pos"] = positions[[levels.index(lev) for lev in X["band"]]]
        constraint = Constraint.postfit.increasing

        def _selected(spec):
            return SuperGLM(family="gaussian", features=spec, selection_penalty=0.0).fit(X, y)

        wrapped = _selected(
            {
                "band": OrderedCategorical(
                    order=levels,
                    basis=Spline(kind="cr", n_knots=8, select=True, constraint=constraint),
                )
            }
        )
        plain = _selected({"pos": Spline(kind="cr", n_knots=8, select=True, constraint=constraint)})

        # The premise: the ordered term genuinely is the un-registered one, and
        # its columns genuinely do not sum to zero. Without this the comparison
        # below could pass because ``select=True`` quietly stopped mattering.
        assert "band" not in wrapped._runtime_canonical_state.get("terms", {})
        assert "pos" in plain._runtime_canonical_state.get("terms", {})

        # Gaussian identity, so the prediction IS the linear predictor -- and
        # read through ``predict`` rather than assembled from ``beta`` and the
        # intercept, because those two carry different conventions here: the
        # registered term's level lives in its intercept, the wrapper's in its
        # coefficients.
        eta_before = np.asarray(wrapped.predict(X), dtype=float)
        # The same fit, so any post-repair difference is the repair's. Equal to
        # the accumulation error of one k-term inner product and nothing more
        # (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
        # Lemma 3.1): the two paths sum the same k products in different orders.
        eta_scale = max(1.0, float(np.max(np.abs(eta_before))))
        n_cols = sum(g.size for g in wrapped._groups if g.feature_name == "band")
        np.testing.assert_allclose(
            eta_before,
            np.asarray(plain.predict(X), dtype=float),
            rtol=0.0,
            atol=n_cols * np.finfo(np.float64).eps * eta_scale,
        )
        intercept_before = float(wrapped._result.intercept)

        wrapped.apply_shape_postfit(X)
        plain.apply_shape_postfit(X)
        eta_after = np.asarray(wrapped.predict(X), dtype=float)

        # It repaired at all -- the refusal is gone, and the repair bound.
        assert wrapped._shape_repairs["band"].max_violation_before > 0.0
        assert wrapped._monotone_repairs["band"].max_violation_after == pytest.approx(
            plain._monotone_repairs["pos"].max_violation_after, abs=1e-10
        )

        wrapped_curve = _level_curve(wrapped, "band", levels)
        slack = _monotone_slack(wrapped_curve)
        assert np.all(np.diff(wrapped_curve) >= -slack)
        assert wrapped._shape_repairs["band"].max_violation_after <= slack

        # The quantity the refusal was reading, measured on the published model:
        # the level the repair moved, separated from the intercept that absorbed
        # it. `mean(eta)` moves by the term's own design level plus whatever the
        # intercept profile added, so differencing the two isolates the level.
        level = (float(np.mean(eta_after)) - float(np.mean(eta_before))) - (
            float(wrapped._result.intercept) - intercept_before
        )
        # The fixture must actually exercise the uncentered case, or the test
        # is measuring a repair that never needed the relaxation.
        assert abs(level) > 1e-4

        # And the level is CARRIED, not lost. Publishing it without the
        # intercept absorbing it would shift every fitted value by `level`,
        # which on a Gaussian deviance costs `n * level**2` -- the bound below
        # is derived from that quantity, not from the observed gap. The plain
        # `select=True` spline is the reference: it repairs today, from an
        # identical fit (asserted pre-repair, exactly), so a wrapped repair that
        # dropped the level would sit a whole `n * level**2` above it.
        lost_level_deviance = float(len(y)) * level**2
        assert wrapped._result.deviance <= plain._result.deviance + 0.1 * lost_level_deviance

    def test_postfit_repair_composes_with_specials(self, dipping_ordinal_data):
        """``specials=`` is the one delegation shape the wrapper reshapes: the
        term owns a second, unpenalized free block beside the smooth. The
        repair works in the inner spline's own coefficient space, so it must
        see the smooth block alone -- concatenating the special block into it
        would reinterpret free level effects as spline coefficients."""
        from superglm.features.spline import Spline

        X, y, levels, effect = dipping_ordinal_data
        X = X.copy()
        X.loc[np.arange(len(X)) % 25 == 0, "band"] = "MISSING"
        designed_dip = _designed_excursion(effect)
        # Fixture self-check: the truth must actually design a fall in, or
        # every guard below is measuring nothing.
        assert designed_dip == pytest.approx(1.40)
        spec = OrderedCategorical(
            order=levels,
            specials=["MISSING"],
            basis=Spline(kind="cr", n_knots=8, constraint=Constraint.postfit.increasing),
        )
        model = SuperGLM(family="gaussian", features={"band": spec}, selection_penalty=0.0).fit(
            X, y
        )
        before = _level_curve(model, "band", levels)
        assert float(-np.min(np.diff(before))) > _DIP_REALISATION_FLOOR * designed_dip, before

        model.apply_shape_postfit(X)

        after = _level_curve(model, "band", levels)
        steps = np.diff(after)
        assert np.all(steps >= -_monotone_slack(after)), f"not increasing: {steps}"
        assert "band" in model._shape_repairs

    @pytest.mark.parametrize("basis", ["piecewise", "polynomial"])
    def test_postfit_repair_refuses_a_basis_with_no_curve_geometry(self, basis):
        """Selection is by declaration; resolving the curve is by type, and the
        two can drift. Nothing declares a constraint on a non-spline basis
        today, so this pins the refusal rather than a live path: the repair
        must name the basis instead of dying on ``spec._lo`` several frames
        later, the same way the QP forward now does."""
        from superglm import Piecewise, Polynomial
        from superglm.model.shape_ops import _curve_spec

        levels = [f"B{i:02d}" for i in range(8)]
        inner = Piecewise(breaks=["B03"]) if basis == "piecewise" else Polynomial(degree=2)
        spec = OrderedCategorical(order=levels, basis=inner)
        with pytest.raises(NotImplementedError, match="only implemented for spline bases"):
            _curve_spec("band", spec)

    def test_qp_geometry_forward_names_a_basis_that_cannot_supply_it(self):
        """The wrapper forwards ``_build_monotone_constraints_raw``
        unconditionally, so ``getattr(spec, ..., None)`` at the builder's QP
        branch always finds a method and its ``RuntimeError`` backstop can
        never fire. A basis with no raw geometry must still fail by name."""
        from superglm.features.spline import Spline

        spec = OrderedCategorical(
            order=[f"B{i:02d}" for i in range(8)],
            basis=Spline(kind="ns", n_knots=5),
        )
        with pytest.raises(RuntimeError, match="raw constraint geometry"):
            spec._build_monotone_constraints_raw()


_LEVEL_VALUES = {level: float(level) for level in range(10)}


def _rising_bands(n: int = 200, seed: int = 47) -> tuple[pd.DataFrame, np.ndarray]:
    """Poisson rows on levels 0..9 whose relativity rises to about 3."""
    rng = np.random.default_rng(seed)
    band = rng.integers(0, 10, n)
    return pd.DataFrame({"band": band}), rng.poisson(np.exp(1.5 * (band / 9.0) ** 3))


def test_ordered_cap_refused_under_identity_link():
    """Factor cap bounds on an ordered term's basis are refused under an identity link.

    Pins that link validation covers ordered terms and names the feature; without it,
    factor bounds on an additive link fit silently on the wrong scale.
    """
    X, y = _rising_bands()
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={
            "band": OrderedCategorical(
                values=_LEVEL_VALUES,
                basis=Spline(kind="ps", k=6, constraint=Constraint.fit.cap(0.6, 1.8)),
            )
        },
    )
    with pytest.raises(
        ValueError, match=r"Feature 'band' on the mean.*cap\(0\.6, 1\.8\).*contain 0"
    ):
        model.fit(X, y.astype(float))


def test_ordered_term_reads_its_basis_rule_objects():
    from superglm.features.constraint import rules_of

    C = Constraint.fit
    rules = C.increasing & C.cap(0.6, 1.8)
    spec = OrderedCategorical(values=_LEVEL_VALUES, basis=Spline(kind="ps", k=6, constraint=rules))
    assert [rule.kind for rule in rules_of(spec)] == ["increasing", "cap"]
    # The cap is stated at the ten levels against the base: two rows per non-base level.
    capped = spec.build(np.arange(10).repeat(20))
    assert np.count_nonzero(capped.constraints.b) == 2 * 9
    assert [rule.kind for rule in rules_of(spec)] == ["increasing", "cap"]
    shaped = OrderedCategorical(
        values=_LEVEL_VALUES, basis=Spline(kind="ps", k=6, constraint=C.increasing & C.concave)
    )
    assert shaped.build(np.arange(10).repeat(20)).constraints.A.shape[0] > 0


_U = 2.0**-53
# The QP certifies its scaled slack to _QP_FEASIBILITY_TOL, so printed bounds hold to that.
_SLACK = _QP_FEASIBILITY_TOL + 1e3 * _U
_AGE_BANDS = ["18-25", "26-35", "36-45", "46-55", "56-65", "66-75", "76-85", "86+"]


def _band_rows(log_effect, *, levels=_AGE_BANDS, n=10_000, seed=61):
    """Poisson rows on ``levels``, most exposed at the fourth, with the given log effect."""
    rng = np.random.default_rng(seed)
    p = np.array([0.08, 0.12, 0.16, 0.2, 0.16, 0.12, 0.09, 0.07])
    band = rng.choice(len(levels), n, p=p)
    X = pd.DataFrame({"band": np.array(levels, dtype=object)[band]})
    return X, rng.poisson(np.exp(-1.0 + np.asarray(log_effect)[band])).astype(float)


def _ordered_fit(X, y, constraint, *, levels=_AGE_BANDS, method="fit", specials=None):
    spec = OrderedCategorical(
        order=levels, specials=specials, basis=Spline(k=6, constraint=constraint)
    )
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={"band": spec})
    return getattr(model, method)(X, y)


def _printed_levels(model) -> np.ndarray:
    """The level relativities ``term_inference`` prints, in level order."""
    ti = model.term_inference("band", with_se=False)
    order = {str(level): i for i, level in enumerate(model._specs["band"]._smooth_levels)}
    rel = np.asarray(ti.relativity, dtype=np.float64)
    return rel[np.argsort([order[str(level)] for level in ti.levels])]


def _steep_effect():
    return np.linspace(-0.9, 0.9, len(_AGE_BANDS))


def test_ordered_cap_at_levels():
    """Every printed band relativity, against the base band, lies inside the cap.

    The base is the most exposed band, the fourth, so the cap binds at both ends.
    Mutation: without the cap the printed relativities reach beyond 1.8.
    """
    C = Constraint.fit
    X, y = _band_rows(_steep_effect())
    printed = _printed_levels(_ordered_fit(X, y, C.increasing & C.cap(0.8, 1.25)))
    assert np.min(printed) >= 0.8 * (1.0 - _SLACK)
    assert np.max(printed) <= 1.25 * (1.0 + _SLACK)
    assert np.max(printed) == pytest.approx(1.25, abs=1e-3)  # the cap binds
    assert np.min(printed) == pytest.approx(0.8, abs=1e-3)
    assert np.max(_printed_levels(_ordered_fit(X, y, C.increasing))) > 1.8


def _absent_end_levels_fit(kind, extrapolation):
    """A capped ordered fit whose declared end bands A (the base) and F the data never shows."""
    X = pd.DataFrame({"band": np.repeat(np.array(list("BCDE"), dtype=object), 200)})
    y = np.repeat([1.0, 6.0, 1.0, 6.0], 200)
    basis = Spline(
        kind=kind, k=5, extrapolation=extrapolation, constraint=Constraint.fit.cap(0.8, 1.2)
    )
    spec = OrderedCategorical(order=list("ABCDEF"), base="A", basis=basis)
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={"band": spec})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(X, y)


@pytest.mark.parametrize("extrapolation", ["clip", "extend"])
@pytest.mark.parametrize("kind", ["ps", "cr"])
def test_ordered_cap_holds_at_levels_absent_from_training(kind, extrapolation):
    """A cap holds on the printed relativities of declared levels the data never shows.

    A and F lie outside the inner spline's range, where prediction clips, follows
    the end polynomial (``ps``) or a linear tail (``cr``). Mutation: the rows read
    the raw polynomial and E printed 1.5 under a 1.2 cap; rows read always clipped
    break the ``extend`` cases.
    """
    model = _absent_end_levels_fit(kind, extrapolation)
    printed = _printed_levels(model)
    assert np.min(printed) >= 0.8 * (1.0 - _SLACK)
    assert np.max(printed) <= 1.2 * (1.0 + _SLACK)
    mu = model.predict(pd.DataFrame({"band": np.array(list("ABCDEF"), dtype=object)}))
    assert np.max(mu / mu[0]) <= 1.2 * (1.0 + _SLACK)
    assert np.min(mu / mu[0]) >= 0.8 * (1.0 - _SLACK)


def test_ordered_cap_under_error_extrapolation_fits():
    """Under ``extrapolation="error"`` absent levels cannot be predicted; the capped fit still runs.

    Mutation: the rows read the absent levels unclipped and the build raised.
    """
    assert _absent_end_levels_fit("ps", "error").result.converged


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_ordered_cap_without_a_shape_rule(method):
    """A cap alone binds the printed band relativities; the inner spline adds no rows.

    Mutation: with the level rows dropped the printed relativities reach past the cap.
    """
    X, y = _band_rows(_steep_effect())
    printed = _printed_levels(_ordered_fit(X, y, Constraint.fit.cap(0.8, 1.25), method=method))
    assert np.min(printed) >= 0.8 * (1.0 - _SLACK)
    assert np.max(printed) <= 1.25 * (1.0 + _SLACK)
    assert np.max(printed) == pytest.approx(1.25, abs=1e-3)  # the cap binds at the top


def test_ordered_max_step():
    """Adjacent printed band ratios stay within 15% either way.

    Mutation: without the step limit an adjacent ratio exceeds 1.2.
    """
    C = Constraint.fit
    X, y = _band_rows(_steep_effect())
    printed = _printed_levels(_ordered_fit(X, y, C.increasing & C.max_step(0.15)))
    ratios = printed[1:] / printed[:-1]
    assert np.min(ratios) >= 0.85 * (1.0 - _SLACK)
    assert np.max(ratios) <= 1.15 * (1.0 + _SLACK)
    assert np.max(ratios) == pytest.approx(1.15, abs=1e-3)  # the limit binds
    free = _printed_levels(_ordered_fit(X, y, C.increasing))
    assert np.max(free[1:] / free[:-1]) > 1.2


# Levels at unequal distances, two at one value, and an effect that climbs and falls.
_UNEVEN = {"a": 10.0, "b": 11.0, "c": 15.0, "d": 15.0, "e": 18.0, "f": 30.0, "g": 34.0}
_UNEVEN_EFFECT = [0.0, 0.3, 0.2, 0.2, 0.9, 0.1, 0.5]


def _uneven_fit(constraint, *, values=_UNEVEN, drop=(), grouping=None, method="fit"):
    """The model, and each adjacent step of its log prediction per unit of the levels' values."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"band": rng.choice([b for b in _UNEVEN if b not in drop], 6_000)})
    effect = dict(zip(_UNEVEN, _UNEVEN_EFFECT, strict=True))
    y = rng.poisson(np.exp(X["band"].map(effect).to_numpy(float))).astype(float)
    basis = Spline(kind="ps", k=8, constraint=constraint)
    spec = OrderedCategorical(values=values, basis=basis, grouping=grouping)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="OrderedCategorical: n_knots exceeds")
        model = SuperGLM(
            family="poisson", selection_penalty=0.0, spline_penalty=1e-4, features={"band": spec}
        )
        getattr(model, method)(X, y)
    return model, np.log(model.predict(pd.DataFrame({"band": list(values)})))


def _slopes(values, curve):
    """The log prediction's change per unit between every two levels at different values."""
    at = np.array(list(values.values()))
    apart = np.subtract.outer(at, at)
    return np.subtract.outer(curve, curve)[apart > 0] / apart[apart > 0]


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_step_limit_per_unit_follows_the_levels_own_distances(method):
    """Between any two levels the ratio stays inside the limit to the power of their distance.

    Mutation: every step given distance 1 holds a step of 12 units to one unit's change.
    """
    rule = Constraint.fit.max_step(0.04, 0.02, per=1)
    least, most = np.log(0.98), np.log(1.04)
    free = _slopes(_UNEVEN, _uneven_fit(None, method=method)[1])
    assert free.min() < 2 * least and free.max() > 2 * most
    _, curve = _uneven_fit(rule, method=method)
    slopes = _slopes(_UNEVEN, curve)
    assert least - 1e-9 <= slopes.min() and slopes.max() <= most + 1e-9
    steps = np.diff(curve)
    assert steps[2] == pytest.approx(0.0, abs=1e-12)  # two levels at one value
    apart = np.diff(list(_UNEVEN.values()))
    reached = apart[np.isclose(steps, apart * least, rtol=1e-6, atol=0)]
    climbed = apart[np.isclose(steps, apart * most, rtol=1e-6, atol=0)]
    assert reached.size and climbed.size and set(reached) != set(climbed)


def test_a_step_limit_on_a_stretch_of_levels():
    """A step is limited when both its levels are in the stretch, with or without a distance."""
    C = Constraint.fit
    _, curve = _uneven_fit(C.max_step(0.02, per=1).within("b", "e"))
    slopes = np.diff(curve)[[0, 1, 3, 4, 5]] / np.array([1.0, 4.0, 3.0, 12.0, 4.0])
    inside, outside = slopes[1:3], slopes[[0, 3, 4]]
    assert np.abs(inside).max() <= np.log(1.02) + 1e-9
    assert outside[0] > 0.2 and outside[1] < -0.03 and outside[2] > 0.03
    X, y = _band_rows(_steep_effect())
    part = _printed_levels(_ordered_fit(X, y, C.max_step(0.1).above("56-65")))
    ratio = part[1:] / part[:-1]
    assert ratio[4:].max() <= 1.1 * (1.0 + _SLACK) and ratio[:4].max() > 1.2
    for rule, match in (
        (
            C.max_step(0.1).above("86+"),
            r"max_step\(0\.1\)\.above\('86\+'\) starts at the last level",
        ),
        (C.max_step(0.1).below("18-25"), "ends at the first level"),
        (
            C.max_step(0.1).below("46-55") & C.max_step(0.2).above("26-35"),
            "both apply from level '26-35' to level '46-55'",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            _ordered_fit(X, y, rule)


def test_a_step_limit_per_unit_reads_a_groups_mean_and_levels_with_no_rows():
    """A merged group sits at its members' mean; a level with no rows still has its distance."""
    rule = Constraint.fit.max_step(0.04, 0.02, per=1)
    least, most = np.log(0.98) - 1e-9, np.log(1.04) + 1e-9
    for drop in (("e",), ("g",)):
        slopes = _slopes(_UNEVEN, _uneven_fit(rule, drop=drop)[1])
        assert least <= slopes.min() and slopes.max() <= most
    grouping = collapse_levels(
        pd.Series(list(_UNEVEN)), groups={"ef": ["e", "f"]}, order=list(_UNEVEN)
    )
    _, curve = _uneven_fit(rule, grouping=grouping)
    assert curve[4] == curve[5]
    merged = {**_UNEVEN, "e": 24.0, "f": 24.0}
    slopes = _slopes(merged, curve)
    assert least <= slopes.min() and slopes.max() <= most


def test_levels_without_values_refuse_per():
    """Levels given by ``order=`` have no distances, also once a rebuild has spelled them out.

    The same numbers given by ``values=`` are the user's own, and are taken.
    """
    rule = Constraint.fit.max_step(0.02, per=1)
    told = (
        r"max_step\(0\.02, per=1\) limits the change over a distance, and levels given by order= "
        r"have no distances between them; give each level its number with values=\{\.\.\.\}, or "
        r"drop per= to limit each step$"
    )
    with pytest.raises(ValueError, match="^" + told):
        OrderedCategorical(order=_AGE_BANDS, basis=Spline(k=6, constraint=rule))
    X, y = _band_rows(_steep_effect(), n=2_000)
    plain = OrderedCategorical(order=_AGE_BANDS, basis=Spline(k=6))
    for spec in (copy.deepcopy(plain), pickle.loads(pickle.dumps(plain))):
        ruled = rebuilt_ordered_spec(
            spec,
            grouping=None,
            base="most_exposed",
            data=X["band"],
            basis=Spline(k=6, constraint=rule),
        )
        with pytest.raises(ValueError, match="^Feature 'band': " + told):
            SuperGLM(family="poisson", selection_penalty=0.0, features={"band": ruled}).fit(X, y)
    invented = dict(zip(_AGE_BANDS, np.linspace(0.0, 1.0, 8).tolist(), strict=True))
    given = OrderedCategorical(values=invented, basis=Spline(k=6, constraint=rule))
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={"band": given}).fit(X, y)
    assert np.abs(np.diff(np.log(_printed_levels(model)))).max() <= np.log(1.02) / 7 + 1e-9


@pytest.mark.pins_behaviour
def test_a_plain_step_limit_is_the_difference_of_adjacent_levels():
    """Pins a step limit with no ``per=`` and no stretch: the same arrays as before, to the bit."""
    basis = Spline(kind="ps", k=6, constraint=Constraint.fit.max_step(0.2, 0.1))
    spec = OrderedCategorical(values=_LEVEL_VALUES, basis=basis)
    spec.build(np.arange(10).repeat(20))
    B = spec._basis_spline._basis_matrix(np.arange(10.0)).toarray()
    rows, bounds = spec._level_differences()
    step = np.diff(B, axis=0)
    assert np.array_equal(rows, np.vstack([step, -step]))
    assert np.array_equal(
        bounds, np.concatenate([np.full(9, np.log(1.0 - 0.1)), np.full(9, -np.log(1.0 + 0.2))])
    )


@pytest.mark.parametrize(
    "levels", [_AGE_BANDS, [18, 26, 36, 46, 56, 66, 76, 86]], ids=["labels", "numeric"]
)
def test_ordered_stretch_by_label(levels):
    """Stretch ends name levels, numeric levels included; the printed relativities fall then rise.

    The true effect rises on the first two bands and dips at the fifth.
    Mutation: unconstrained, the printed relativities break both stretches; a
    numeric end read as an axis value lies outside the level axis and is refused.
    """
    C = Constraint.fit
    effect = [0.0, 0.5, -0.3, 0.2, -0.1, 0.3, 0.5, 0.7]
    X, y = _band_rows(effect, levels=levels)
    rule = C.decreasing.below(levels[1]) & C.increasing.above(levels[2])
    printed = _printed_levels(_ordered_fit(X, y, rule, levels=levels))
    scale = 1e3 * _U * np.max(printed)
    assert printed[1] - printed[0] <= scale
    assert np.min(np.diff(printed[2:])) >= -scale
    free = _printed_levels(_ordered_fit(X, y, None, levels=levels))
    assert free[1] > free[0] and np.min(np.diff(free[2:])) < 0.0


@pytest.mark.parametrize(
    ("levels", "end"), [(_AGE_BANDS, "99-100"), ([18, 26, 36, 46, 56, 66, 76, 86], 30)]
)
def test_ordered_unknown_label_refused(levels, end):
    """A stretch end that is not a level is refused, naming it and the feature."""
    X, y = _band_rows(_steep_effect(), levels=levels, n=2_000)
    with pytest.raises(ValueError, match=rf"Feature 'band': .*{end!r}.*not one of the levels"):
        _ordered_fit(X, y, Constraint.fit.increasing.below(end), levels=levels)


@pytest.mark.parametrize(
    "rule",
    [Constraint.fit.increasing & Constraint.fit.cap(0.8, 1.25), Constraint.fit.max_step(0.15)],
    ids=["cap", "max_step"],
)
def test_ordered_cap_with_specials_refused(rule):
    """A cap or step limit with special levels is refused, naming the feature and the specials.

    A special level is a free effect off the curve, so rows at the levels
    cannot hold it. Mutation: without the refusal the fit runs.
    """
    X, y = _band_rows(_steep_effect(), n=4_000)
    X.loc[X.index[:200], "band"] = "Unknown"
    with pytest.raises(ValueError, match=r"Feature 'band': .*special level.*'Unknown'"):
        _ordered_fit(X, y, rule, specials=["Unknown"])


def test_ordered_rules_under_reml():
    """With an estimated smoothing parameter, the restored fit meets every rule.

    Mutation: without the cap and step limit the REML fit leaves both.
    """
    C = Constraint.fit
    X, y = _band_rows(_steep_effect())
    rules = C.increasing & C.cap(0.8, 1.25) & C.max_step(0.15)
    model = _ordered_fit(X, y, rules, method="fit_reml")
    assert len(model._reml_result.lambdas) > 0
    printed = _printed_levels(model)
    ratios = printed[1:] / printed[:-1]
    assert np.min(printed) >= 0.8 * (1.0 - _SLACK)
    assert np.max(printed) <= 1.25 * (1.0 + _SLACK)
    assert np.min(ratios) >= 1.0 - _SLACK
    assert np.max(ratios) <= 1.15 * (1.0 + _SLACK)
    free = _printed_levels(_ordered_fit(X, y, C.increasing, method="fit_reml"))
    assert np.max(free) > 1.25 and np.max(free[1:] / free[:-1]) > 1.15


def test_ordered_flat_warning_names_levels():
    """A widened flat stretch is reported in levels, over the interval the fit holds flat.

    On cr k=6 the zero region of ``flat.within('36-45', '46-55')`` starts at
    the first interior knot, so the natural end flattens the boundary span too:
    the fit prints one relativity from '18-25' to '56-65'. Mutation: the
    warning named '36-45' to '56-65' (and before that, axis values).
    """
    C = Constraint.fit
    X, y = _band_rows(_steep_effect(), n=4_000)
    with pytest.warns(UserWarning, match="whole knot spans") as seen:
        model = _ordered_fit(X, y, C.flat.within("36-45", "46-55"))
    message = str(next(w.message for w in seen if "whole knot spans" in str(w.message)))
    assert "flat.within('36-45', '46-55') holds on the levels '18-25' to '56-65'" in message
    assert "0.28" not in message
    printed = _printed_levels(model)
    assert np.ptp(printed[:5]) <= 1e3 * _U * np.max(printed)
    assert np.ptp(printed) > 0.5


def test_ordered_max_step_bounds_the_difference_under_identity_link():
    """Under an identity link, ``max_step`` bounds the additive gap between adjacent ordered levels.

    Without link-aware step conversion, the limit is logged as a ratio and binds at the wrong gap.
    """
    X, y = _band_rows(_steep_effect(), n=2_000)

    def steps(rule):
        spec = OrderedCategorical(order=_AGE_BANDS, basis=Spline(k=6, constraint=rule))
        model = SuperGLM(family="gaussian", selection_penalty=0.0, features={"band": spec})
        return np.diff(model.fit(X, y).predict(pd.DataFrame({"band": _AGE_BANDS})))

    most = 0.5 * steps(Constraint.fit.increasing).max()
    held = steps(Constraint.fit.increasing & Constraint.fit.max_step(most))
    assert -1e-9 <= held.min() and held.max() == pytest.approx(most, rel=1e-8)


def test_ordered_overlapping_stretches_refused_in_labels():
    """Overlapping stretches are refused naming the levels they share, not axis values."""
    C = Constraint.fit
    X, y = _band_rows(_steep_effect(), n=2_000)
    rule = C.increasing.below("46-55") & C.increasing.above("26-35")
    with pytest.raises(
        ValueError,
        match=r"Feature 'band': .*both apply from level '26-35' to level '46-55'; give them",
    ):
        _ordered_fit(X, y, rule)


_NUMERIC_BANDS = [10, 20, 0, 30, 40, 50, 60, 70]  # the declared order is not the numeric one


def test_ordered_numeric_labels_follow_declared_order():
    """A numeric band label is a position in the declared order, as its string spelling is.

    In ``_NUMERIC_BANDS`` the levels 10 and 20 come first and 0 third, so
    ``decreasing.below(20)`` and ``increasing.above(0)`` are disjoint and
    ``flat.within(20, 0)`` runs from the second level to the third. Mutation:
    the rules compared the labels as numbers when built, refusing the first
    pair as overlapping on [0, 20] and the flat stretch as reversed.
    """
    C = Constraint.fit
    effect = np.array([0.0, 0.5, -0.5, -0.6, 0.0, 0.3, 0.5, 0.8])
    X, y = _band_rows(effect, levels=_NUMERIC_BANDS, n=3_000)
    split = _printed_levels(
        _ordered_fit(X, y, C.decreasing.below(20) & C.increasing.above(0), levels=_NUMERIC_BANDS)
    )
    assert split[1] <= split[0] * (1.0 + 1e3 * _U), "decreasing from the first level to the second"
    assert np.all(np.diff(split[2:]) >= -1e3 * _U * np.max(split)), "increasing from the third on"
    # The same stretches spelt as strings build the same fit.
    spelt = _printed_levels(
        _ordered_fit(
            X, y, C.decreasing.below("20") & C.increasing.above("0"), levels=_NUMERIC_BANDS
        )
    )
    np.testing.assert_allclose(split, spelt, rtol=1e4 * _U)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # flat spans widen to whole knot spans
        flat = _printed_levels(_ordered_fit(X, y, C.flat.within(20, 0), levels=_NUMERIC_BANDS))
    np.testing.assert_allclose(flat[2], flat[1], rtol=1e4 * _U)
    assert abs(split[2] - split[1]) > 0.1, "the curve is not flat there without the rule"


@pytest.mark.parametrize(
    "rule",
    [
        Constraint.fit.decreasing.below(0) & Constraint.fit.increasing.above(20),
        Constraint.fit.flat.within(0, 20),
    ],
    ids=["overlap", "reversed"],
)
def test_ordered_numeric_labels_still_refuse_a_real_overlap_or_reversal(rule):
    """The refusals read the declared order, in level labels: 0 comes after 20 here."""
    effect = np.linspace(-0.9, 0.9, len(_NUMERIC_BANDS))
    X, y = _band_rows(effect, levels=_NUMERIC_BANDS, n=2_000)
    with pytest.raises(
        ValueError,
        match=r"^Feature 'band': .*(both apply from level 20 to level 0|"
        r"needs its first level before its second in level order)",
    ):
        _ordered_fit(X, y, rule, levels=_NUMERIC_BANDS)


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        (
            Constraint.fit.increasing.below("18-25"),
            r"increasing\.below\('18-25'\) ends at the first level, '18-25', so the stretch "
            r"holds no step between levels; end it at a later level, or drop \.below",
        ),
        (
            Constraint.fit.increasing.above("86+"),
            r"increasing\.above\('86\+'\) starts at the last level, '86\+', so the stretch "
            r"holds no step between levels; start it at an earlier level, or drop \.above",
        ),
    ],
    ids=["below-first", "above-last"],
)
def test_ordered_stretch_past_the_end_level_refused_in_labels(rule, message):
    """Mutation: the refusal was the resolved rule's, in axis values ("lies outside")."""
    X, y = _band_rows(_steep_effect(), n=2_000)
    with pytest.raises(ValueError, match=rf"^Feature 'band': {message}"):
        _ordered_fit(X, y, rule)


def test_ordered_stretch_with_equal_ends_refused():
    """Two spellings of one level leave no stretch, which is not a reversed order.

    Mutation: the refusal said to swap the ends.
    """
    levels = [18, 26, 36, 46, 56, 66, 76, 86]
    X, y = _band_rows(_steep_effect(), levels=levels, n=2_000)
    with pytest.raises(
        ValueError,
        match=r"^Feature 'band': increasing\.within\(26, '26'\) starts and ends at level 26, "
        r"which leaves no stretch; end it at a later level$",
    ):
        _ordered_fit(X, y, Constraint.fit.increasing.within(26, "26"), levels=levels)


def test_ordered_stretch_end_straddled_by_a_group_refused():
    """A group whose levels sit either side of a stretch end is refused in stretch words.

    Mutation: the refusal used the Piecewise break/knot sentence.
    """
    groups = {"outer": ["26-35", "46-55"]}
    groups |= {level: [level] for level in _AGE_BANDS if level not in groups["outer"]}
    grouping = collapse_levels(
        np.array(_AGE_BANDS * 4, dtype=object), groups=groups, order=_AGE_BANDS
    )
    X, y = _band_rows(_steep_effect(), n=2_000)
    basis = Spline(k=5, constraint=Constraint.fit.increasing.above("36-45"))
    spec = OrderedCategorical(order=_AGE_BANDS, basis=basis, grouping=grouping)
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={"band": spec})
    with pytest.raises(
        ValueError,
        match=r"^Feature 'band': stretch end '36-45' names level '36-45', and group 'outer' "
        r"holds levels \['26-35', '46-55'\] on both sides of it, so no stretch can end there; "
        r"end the stretch at a level outside that group",
    ):
        model.fit(X, y)


@pytest.mark.parametrize("label", ["mid", "26-35"])
def test_a_renamed_level_inside_another_group_is_no_stretch_end(label):
    """The level a group sits either side of stays refused under a new name, even one held by
    that group."""
    groups = {"outer": ["26-35", "46-55"], label: ["36-45"]}
    grouping = collapse_levels(np.array(_AGE_BANDS * 4, dtype=object), groups=groups)
    basis = Spline(k=5, constraint=Constraint.fit.increasing.above(label))
    spec = OrderedCategorical(order=_AGE_BANDS, basis=basis, grouping=grouping)
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={"band": spec})
    with pytest.raises(ValueError, match=f"end '{label}' names level '36-45', and group 'outer'"):
        model.fit(*_band_rows(_steep_effect(), n=2_000))


def test_ordered_stretch_end_absorbed_by_grouping():
    """A stretch end at a level a grouping merged is refused, naming the group to use instead.

    The advice holds: the same stretch ended at the group label fits.
    Mutation: the refusal used the Piecewise break/knot sentence.
    """
    groups = {"26-45": ["26-35", "36-45"]}
    groups |= {level: [level] for level in _AGE_BANDS if level not in groups["26-45"]}
    grouping = collapse_levels(
        np.array(_AGE_BANDS * 4, dtype=object), groups=groups, order=_AGE_BANDS
    )
    X, y = _band_rows(_steep_effect(), n=4_000)

    def fit(end):
        basis = Spline(k=5, constraint=Constraint.fit.increasing.above(end))
        spec = OrderedCategorical(order=_AGE_BANDS, basis=basis, grouping=grouping)
        model = SuperGLM(family="poisson", selection_penalty=0.0, features={"band": spec})
        return model.fit(X, y)

    with pytest.raises(
        ValueError,
        match=r"Feature 'band': stretch end '26-35' names level '26-35', which the grouping "
        r"merges into group '26-45' .*end the stretch at the group label '26-45'",
    ):
        fit("26-35")
    ti = fit("26-45").term_inference("band", with_se=False)
    by_level = dict(zip(map(str, ti.levels), np.asarray(ti.relativity, dtype=np.float64)))
    printed = np.array([by_level[level] for level in _AGE_BANDS])  # members print their group
    assert np.min(np.diff(printed[1:])) >= -1e3 * _U * np.max(printed)


@pytest.mark.parametrize("size", [1, 2])
def test_ordered_stretch_end_at_a_group_named_like_another_groups_level(size):
    """A group label names its group, whatever level of another group has the same name."""
    (first, second), rest = _AGE_BANDS[:2], _AGE_BANDS[2 + size :]
    X, y = _band_rows(_steep_effect(), n=4_000)

    def deviance(low, high):
        groups = {low: [first, second], high: _AGE_BANDS[2 : 2 + size]}
        groups |= {level: [level] for level in rest}
        grouping = collapse_levels(X["band"], groups=groups, order=_AGE_BANDS)
        basis = Spline(k=5, constraint=Constraint.fit.increasing.above(high))
        spec = OrderedCategorical(order=_AGE_BANDS, basis=basis, grouping=grouping)
        model = SuperGLM(family="poisson", selection_penalty=0.0, features={"band": spec})
        return model.fit(X, y).result.deviance

    assert deviance(first, second) == pytest.approx(deviance("low", "high"), rel=1e-9)
