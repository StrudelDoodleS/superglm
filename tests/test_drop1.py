"""Tests for drop1() likelihood ratio test."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2, f_oneway, norm
from scipy.stats import f as f_dist

from superglm import LambdaPolicy, OrderedCategorical, RandomEffect, SuperGLM, Tweedie
from superglm.features.categorical import Categorical
from superglm.features.numeric import Numeric
from superglm.features.piecewise import Piecewise
from superglm.features.spline import Spline
from tests._one_system import one_system


@pytest.fixture
def poisson_data():
    """Poisson data with one strong and one noise feature."""
    rng = np.random.default_rng(42)
    n = 1000
    x_strong = rng.standard_normal(n)
    x_noise = rng.standard_normal(n)
    mu = np.exp(0.5 + 0.5 * x_strong)
    sample_weight = np.ones(n)
    y = rng.poisson(mu * sample_weight).astype(float)
    X = pd.DataFrame({"strong": x_strong, "noise": x_noise})
    return X, y, sample_weight


class TestDrop1Basic:
    def test_returns_dataframe(self, poisson_data):
        X, y, sample_weight = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={"strong": Numeric(), "noise": Numeric()},
        )
        model.fit(X, y, sample_weight=sample_weight)
        result = model.drop1(X, y, sample_weight=sample_weight)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2
        assert "feature" in result.columns
        assert "p_value" in result.columns
        assert "delta_deviance" in result.columns

    def test_strong_feature_significant(self, poisson_data):
        X, y, sample_weight = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={"strong": Numeric(), "noise": Numeric()},
        )
        model.fit(X, y, sample_weight=sample_weight)
        result = model.drop1(X, y, sample_weight=sample_weight)

        strong_row = result[result["feature"] == "strong"].iloc[0]
        noise_row = result[result["feature"] == "noise"].iloc[0]

        # Strong feature should have large deviance change and small p-value
        assert strong_row["delta_deviance"] > noise_row["delta_deviance"]
        assert strong_row["p_value"] < 0.01
        # Noise feature should have small deviance change
        assert noise_row["p_value"] > 0.01

    def test_sorted_by_p_value(self, poisson_data):
        X, y, sample_weight = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={"strong": Numeric(), "noise": Numeric()},
        )
        model.fit(X, y, sample_weight=sample_weight)
        result = model.drop1(X, y, sample_weight=sample_weight)

        p_values = result["p_value"].values
        assert np.all(p_values[:-1] <= p_values[1:])

    def test_unfitted_raises(self):
        model = SuperGLM(
            features={"x": Numeric()},
        )
        X = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(RuntimeError, match="fitted"):
            model.drop1(X, np.array([1, 2, 3]))

    def test_drop1_rejects_variance_component_models_before_refitting(self):
        X = pd.DataFrame({"group": np.repeat(["a", "b", "c"], 20)})
        y = np.tile([0.2, 0.7, 1.1], 20)
        model = SuperGLM(
            family="gaussian",
            features={"group": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0))},
            selection_penalty=0.0,
        ).fit_reml(X, y)

        with pytest.raises(NotImplementedError, match="drop1.*variance-component.*REML"):
            model.drop1(X, y)

    @pytest.mark.parametrize("test", ["f", "ChiSq", "bogus"])
    def test_rejects_unknown_test_dispatch(self, poisson_data, test):
        X, y, sample_weight = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"strong": Numeric(), "noise": Numeric()},
        ).fit(X, y, sample_weight=sample_weight)

        with pytest.raises(ValueError, match="test must be 'Chisq' or 'F'"):
            model.drop1(X, y, sample_weight=sample_weight, test=test)

    def test_preserves_arbitrary_hashable_pandas_column_labels(self):
        rng = np.random.default_rng(223)
        n = 140
        x0 = rng.normal(size=n)
        x_none = rng.normal(size=n)
        x_empty = rng.normal(size=n)
        X = pd.DataFrame(
            {
                0: x0,
                None: x_none,
                "": x_empty,
            }
        )
        y = rng.poisson(np.exp(0.1 + 0.2 * x0 - 0.15 * x_none)).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={
                0: Numeric(),
                None: Numeric(),
                "": Numeric(),
            },
        ).fit(X, y)

        result = model.drop1(X, y)

        assert set(result["feature"].tolist()) == {0, None, ""}
        assert np.all(np.isfinite(result["p_value"]))


class TestDrop1Spline:
    def test_spline_delta_df_gt_1(self):
        """Spline features should have delta_df > 1."""
        rng = np.random.default_rng(42)
        n = 500
        x = rng.uniform(0, 10, n)
        mu = np.exp(0.5 + 0.3 * np.sin(x))
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x": x})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={"x": Spline(n_knots=10, penalty="ssp")},
        )
        model.fit(X, y)
        result = model.drop1(X, y)

        assert result.iloc[0]["delta_df"] > 1.5


def test_dropping_a_piecewise_line_tests_its_deviance_when_its_rows_are_stored_compressed():
    """A Piecewise line with fixed breaks uses the deviance drop test even when stored with row compression."""
    rng = np.random.default_rng(19)
    x = rng.integers(0, 31, 360).astype(float)
    y = (rng.uniform(size=360) < 1 / (1 + np.exp(1.3 - 0.05 * x))).astype(float)
    X = pd.DataFrame({"x": np.tile(x, 4), "z": np.tile(rng.normal(size=360), 4)})
    y = np.tile(y, 4)
    features = {"x": Piecewise(breaks=[10.0, 20.0]), "z": Numeric()}
    model = SuperGLM(family="binomial", selection_penalty=0.0, features=features).fit(X, y)
    row = model.drop1(X, y).set_index("feature").loc["x"]
    assert row["statistic"] == pytest.approx(row["delta_deviance"], rel=1e-9)
    assert row["p_value"] == pytest.approx(chi2.sf(row["delta_deviance"], 3), rel=1e-6)


class TestDrop1FTest:
    def test_f_test_gamma(self):
        """F-test should work for Gamma (estimated scale)."""
        rng = np.random.default_rng(42)
        n = 500
        x = rng.standard_normal(n)
        mu = np.exp(1.0 + 0.3 * x)
        shape = 5.0
        y = rng.gamma(shape, scale=mu / shape, size=n)
        X = pd.DataFrame({"x": x})

        model = SuperGLM(
            family="gamma",
            selection_penalty=0.001,
            features={"x": Numeric()},
        )
        model.fit(X, y)
        result = model.drop1(X, y, test="F")

        assert result.iloc[0]["p_value"] < 0.05


def _hold_saved_phi(model, phi):
    """Give ``model`` the Pearson ``phi`` a known-scale fit_path result saved before
    paths published 1 still carries."""
    from dataclasses import replace

    shared = model._solver_result is model._result
    model._result = replace(model._result, phi=float(phi))
    model._solver_result = model._result if shared else replace(model._solver_result, phi=phi)
    model._summary_cache = None
    model._fit_metrics_cache = None


class TestDrop1DispersionScaling:
    @pytest.mark.parametrize("test", ["Chisq", "F"])
    def test_zero_dispersion_and_zero_deviance_change_is_null_result(self, test):
        X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 40)})
        y = np.full(len(X), 3.5)
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y)

        row = model.drop1(X, y, test=test).iloc[0]

        assert model.result.phi == 0.0
        assert row["delta_deviance"] == 0.0
        assert row["statistic"] == 0.0
        assert row["p_value"] == 1.0

    @pytest.mark.parametrize("test", ["Chisq", "F"])
    def test_zero_dispersion_with_nonzero_deviance_change_is_explicitly_undefined(self, test):
        x = np.arange(20, dtype=float)
        X = pd.DataFrame({"x": x})
        y = 2.0 + x
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y)

        assert model.result.phi == 0.0
        with pytest.raises(ValueError, match="undefined.*dispersion phi is zero"):
            model.drop1(X, y, test=test)

    def test_known_scale_chisq_uses_unit_not_pearson_dispersion(self):
        """Poisson's deviance LRT keeps phi=1 even under observed overdispersion."""
        rng = np.random.default_rng(2180)
        n = 500
        x = rng.normal(size=n)
        mu = np.exp(0.2 + 0.3 * x)
        theta = 0.8
        y = rng.negative_binomial(theta, theta / (theta + mu)).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y)

        row = model.drop1(X, y).loc[lambda table: table["feature"] == "x"].iloc[0]
        metrics = model.metrics(X, y)
        pearson_dispersion = metrics.pearson_chi2 / (metrics.n_obs - metrics.effective_df)
        assert model.result.phi == 1.0
        assert pearson_dispersion > 2.0
        assert row["statistic"] == pytest.approx(row["delta_deviance"])
        assert row["p_value"] == pytest.approx(chi2.sf(row["delta_deviance"], row["delta_df"]))

    @pytest.mark.parametrize(
        ("dispersion_shape", "seed"),
        [("under", 1), ("over", 7)],
    )
    def test_known_scale_chisq_ignores_path_fitted_pearson_dispersion(self, dispersion_shape, seed):
        """A saved fit_path() result holding Pearson's phi; the known-scale LRT uses 1.0.

        Every fit now publishes ``phi = 1.0`` for Poisson, but a fit_path() model saved
        before that carries the Pearson dispersion of a mis-specified count fit — below
        1 for under-dispersed counts and above 1 for over-dispersed ones. Dividing the
        deviance change by it moves term ``z`` across the 5% line in both directions.
        """
        rng = np.random.default_rng(seed)
        n = 400
        x = rng.normal(size=n)
        z = rng.normal(size=n)
        eta = 0.2 + 0.4 * x + 0.05 * z
        if dispersion_shape == "under":
            # Binomial counts under a Poisson family: variance below the mean.
            y = rng.binomial(6, 1.0 / (1.0 + np.exp(-eta))).astype(float)
        else:
            theta = 0.8
            mu = np.exp(eta)
            y = rng.negative_binomial(theta, theta / (theta + mu)).astype(float)
        X = pd.DataFrame({"x": x, "z": z})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={"x": Numeric(), "z": Numeric()},
        )
        model.fit_path(X, y, n_lambda=5)
        assert model.result.phi == 1.0
        metrics = model.metrics(X, y)
        phi = metrics.pearson_chi2 / (metrics.n_obs - metrics.effective_df)
        _hold_saved_phi(model, phi)

        # The fixture is only meaningful while the saved phi is off 1.0.
        assert phi != 1.0
        if dispersion_shape == "under":
            assert phi < 0.6
        else:
            assert phi > 2.0

        table = model.drop1(X, y)
        for _, row in table.iterrows():
            assert row["statistic"] == pytest.approx(row["delta_deviance"])
            assert row["p_value"] == pytest.approx(chi2.sf(row["delta_deviance"], row["delta_df"]))

        weak = table.loc[table["feature"] == "z"].iloc[0]
        scaled_p = float(chi2.sf(weak["delta_deviance"] / phi, weak["delta_df"]))
        if dispersion_shape == "under":
            assert weak["p_value"] > 0.05
            assert scaled_p < 0.01
        else:
            assert weak["p_value"] < 0.005
            assert scaled_p > 0.03

    def test_known_scale_f_uses_unit_scale_and_frequency_residual_df(self):
        rng = np.random.default_rng(2182)
        n = 180
        x = rng.normal(size=n)
        y = rng.poisson(np.exp(0.1 + 0.25 * x)).astype(float)
        weights = rng.integers(1, 5, size=n).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Numeric()},
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=weights)

        row = model.drop1(X, y, sample_weight=weights, test="F").iloc[0]
        expected_stat = row["delta_deviance"] / row["delta_df"]
        expected_residual_df = np.sum(weights) - model.result.effective_df

        assert model.result.phi == 1.0
        assert row["statistic"] == pytest.approx(expected_stat)
        assert row["p_value"] == pytest.approx(
            f_dist.sf(expected_stat, row["delta_df"], expected_residual_df)
        )

    def test_gaussian_chisq_test_has_near_nominal_seeded_type_i_error(self):
        """The default chi-square statistic must remove estimated dispersion."""
        rng = np.random.default_rng(218)
        reported_p = []
        unscaled_p = []

        for _ in range(60):
            x = rng.normal(size=60)
            y = rng.normal(scale=3.0, size=60)
            X = pd.DataFrame({"noise": x})
            model = SuperGLM(
                family="gaussian",
                selection_penalty=0.0,
                features={"noise": Numeric()},
            ).fit(X, y)

            table = model.drop1(X, y)
            row = table.loc[table["feature"] == "noise"].iloc[0]
            expected_stat = row["delta_deviance"] / model.result.phi
            assert row["statistic"] == pytest.approx(expected_stat)
            assert row["p_value"] == pytest.approx(chi2.sf(expected_stat, row["delta_df"]))
            reported_p.append(row["p_value"])
            unscaled_p.append(chi2.sf(row["delta_deviance"], row["delta_df"]))

        # This seeded ensemble has a nominal-scale rejection count, while the
        # unscaled mutation rejects almost half of the null covariates.
        assert 1 <= np.count_nonzero(np.asarray(reported_p) < 0.05) <= 8
        assert np.count_nonzero(np.asarray(unscaled_p) < 0.05) >= 20
        assert 0.25 < np.median(reported_p) < 0.75

    @pytest.mark.parametrize("test", ["Chisq", "F"])
    def test_estimated_scale_weighted_tests_match_frequency_row_replication(self, test):
        rng = np.random.default_rng(2183)
        n = 70
        x = rng.normal(size=n)
        y = 0.4 * x + rng.normal(scale=2.0, size=n)
        weights = rng.integers(1, 5, size=n).astype(float)
        X = pd.DataFrame({"x": x})

        weighted_model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=weights)
        weighted = weighted_model.drop1(
            X,
            y,
            sample_weight=weights,
            test=test,
        ).iloc[0]

        repeated_rows = np.repeat(np.arange(n), weights.astype(int))
        repeated_X = X.iloc[repeated_rows].reset_index(drop=True)
        repeated_y = y[repeated_rows]
        repeated_model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
            weight_semantics="frequency",
        ).fit(repeated_X, repeated_y)
        repeated = repeated_model.drop1(repeated_X, repeated_y, test=test).iloc[0]

        assert weighted["statistic"] == pytest.approx(repeated["statistic"], rel=2e-12)
        assert weighted["p_value"] == pytest.approx(repeated["p_value"], rel=2e-12)

    def test_single_feature_offset_reduction_is_an_exact_intercept_only_refit(self):
        rng = np.random.default_rng(2184)
        n = 240
        x = rng.normal(size=n)
        offset = np.linspace(-1.5, 1.2, n)
        y = rng.poisson(np.exp(0.2 + 0.35 * x + offset)).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y, offset=offset)

        row = model.drop1(X, y, offset=offset).iloc[0]
        intercept_only = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={},
        ).fit(X, y, offset=offset)
        expected_delta = intercept_only.result.deviance - model.result.deviance

        assert row["deviance_reduced"] == pytest.approx(intercept_only.result.deviance)
        assert row["delta_deviance"] == pytest.approx(expected_delta)
        assert row["statistic"] == pytest.approx(expected_delta)

    def test_an_idle_factor_of_many_levels_has_near_nominal_false_alarms(self):
        """Across 20 Gamma fits with an idle 40-level factor (5 rows per level), dividing by the larger of the full and reduced-implied dispersions prevents false-alarm inflation while keeping p_value consistent with statistic and delta_df."""
        X = pd.DataFrame({"g": np.repeat(np.arange(40), 5).astype(str)})
        tables = []
        for seed in range(20):
            y = np.random.default_rng(seed).lognormal(size=200)
            model = SuperGLM(family="gamma", features={"g": Categorical()}).fit(X, y)
            tables.append(model.drop1(X, y).assign(phi=model.result.phi))
        rows = pd.concat(tables)
        assert (chi2.sf(rows["delta_deviance"] / rows["phi"], rows["delta_df"]) < 0.05).sum() > 8
        assert (rows["p_value"] < 0.05).sum() <= 3
        np.testing.assert_allclose(rows["p_value"], chi2.sf(rows["statistic"], rows["delta_df"]))

    @pytest.mark.pins_behaviour
    def test_a_gaussian_factor_keeps_the_exact_f_test(self):
        """Pins the drop1() F test for a Gaussian factor with unequal group sizes to scipy.stats.f_oneway."""
        sizes = [90, 60, 30, 12, 5, 2, 1]
        X = pd.DataFrame({"g": np.repeat(list("ABCDEFG"), sizes)})
        y = np.random.default_rng(1).normal(size=200)
        row = SuperGLM(family="gaussian", features={"g": Categorical()}).fit(X, y)
        row = row.drop1(X, y, test="F").iloc[0]
        expected = f_oneway(*np.split(y, np.cumsum(sizes)[:-1]))
        assert row["statistic"] == pytest.approx(expected.statistic, rel=1e-10)
        assert row["p_value"] == pytest.approx(expected.pvalue, rel=1e-10)

    def test_levels_with_too_few_claims_are_said(self):
        """drop1() warns when a significant multi-level factor has too few non-zero responses per tested coefficient, and stays quiet when each level is well populated."""
        rng = np.random.default_rng(0)
        for rows, told in ((500, True), (15_000, False)):
            level = rng.integers(0, 40, rows)
            X = pd.DataFrame({"g": level.astype(str)})
            claims = rng.poisson(0.16 * np.exp(1.2 * (-1.0) ** level) / np.cosh(1.2))
            y = np.where(claims > 0, rng.gamma(np.maximum(claims, 1), 1000.0), 0.0)
            model = SuperGLM(family=Tweedie(p=1.5), features={"g": Categorical()})
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                assert model.fit(X, y).drop1(X, y)["p_value"].item() < 1e-3
            assert sum("too few" in str(w.message) for w in caught) == told

    def test_a_curve_smoothed_to_nothing_keeps_the_test_in_summary(self):
        """A curve penalised down to effective d.f. below 1e-4 reports its summary() p-value in drop1() instead of NaN."""
        rng = np.random.default_rng(3)
        X = pd.DataFrame({"x": rng.uniform(0.0, 10.0, 600)})
        y = rng.poisson(np.exp(0.4 * np.sin(X["x"]))).astype(float)
        model = SuperGLM(
            family="poisson", spline_penalty=1e9, features={"x": Spline(kind="ps", k=7, m=1)}
        ).fit(X, y)
        (row,) = (r for r in model.summary()._coef_rows if r.is_spline)
        assert model.drop1(X, y)["p_value"].item() == row.wald_p

    @one_system
    def test_an_idle_curve_has_near_nominal_false_alarms(self):
        """Across 40 Gamma datasets with an idle curve (half with select=True, half without), drop1() reports summary()'s Wood (2013) p-value and keeps false alarms near 5% (at most 6 of 40)."""
        called = 0
        for seed in range(40):
            rng = np.random.default_rng(600 + seed)
            X = pd.DataFrame({"x": rng.uniform(0.0, 10.0, 400), "z": rng.normal(size=400)})
            y = rng.gamma(2.0, np.exp(0.2 * X["z"]) / 2.0)
            curves = {name: Spline(k=8, select=seed % 2 == 0) for name in X}
            model = SuperGLM(family="gamma", link="log", features=curves).fit_reml(X, y)
            tested = model.drop1(X, y).set_index("feature").loc["x"]
            (row,) = (r for r in model.summary()._coef_rows if r.name == "x" and r.is_spline)
            assert tested["p_value"] == row.wald_p
            called += tested["p_value"] < 0.05
        assert called <= 6

    @pytest.mark.parametrize("kind", ["blank", "special", "a curve per area", "a number's name"])
    def test_every_part_a_drop_removes_is_tested(self, kind):
        """Dropping a feature that includes a ``select=True`` curve must combine every removed part's ``summary()`` test with Bonferroni adjustment and report that part's statistic.

        If this fails, ``drop1()`` misses a significant blank or special level beside a flat curve, falls back to an invalid deviance-drop test on a curve-by-factor interaction, or drops an integer-named column's p-value.
        """
        rng = np.random.default_rng(1284)
        grades, unknown, z = (
            list("ABCDEFGH"),
            rng.uniform(size=1000) < 0.12,
            rng.uniform(0, 8, 1000),
        )
        curve, named, crossed = Spline(k=6, kind="ps", select=True), "age", []
        area = rng.choice(list("NSW"), 1000)
        if kind == "blank":
            column = np.where(unknown, np.nan, z)
            term = Spline(k=6, kind="ps", select=True, missing="level")
        elif kind == "special":
            column = np.where(unknown, "unknown", np.array(grades)[z.astype(int)])
            term = OrderedCategorical(order=grades, specials=["unknown"], basis=curve)
        else:
            column, term = z, curve
            if kind == "a number's name":
                named = 1
            else:
                crossed = [("age", "area")]
        X = pd.DataFrame({named: column, "area": area})
        features = {named: term, "area": Categorical()}
        y = rng.poisson(np.exp(0.95 * unknown)).astype(float)
        model = SuperGLM(
            family="poisson", selection_penalty=0.0, features=features, interactions=crossed
        ).fit_reml(X, y)
        rows = {row.name: row for row in model.summary()._coef_rows}
        curves = [row for name, row in rows.items() if row.is_spline and row.active]
        parts = [(row.wald_p, row.wald_chi2) for row in curves]
        for name in {"blank": ["age[(missing)]"], "special": ["age[unknown]"]}.get(kind, []):
            z_score = rows[name].coef / rows[name].se
            parts.append((2.0 * norm.sf(abs(z_score)), z_score**2))
        assert len(parts) == {"blank": 2, "special": 2, "a number's name": 1}.get(kind, 3)
        smallest, statistic = min(parts)
        for test in ("Chisq", "F"):
            row = model.drop1(X, y, test=test).set_index("feature").loc[named]
            assert row["p_value"] == pytest.approx(
                min(1.0, len(parts) * smallest), rel=1e-9, abs=0.0
            )
            assert row["statistic"] == pytest.approx(statistic, rel=1e-9)
        if kind in ("blank", "special"):
            assert rows["age"].wald_p > 0.05 and row["p_value"] < 1e-20

    def test_a_part_without_a_test_leaves_the_row_without_one(self):
        """When a removed part beside a ``select=True`` curve has no test in ``summary()``, ``drop1()`` must leave both ``statistic`` and ``p_value`` as NaN and warn naming that part."""
        rng = np.random.default_rng(4)
        z, unknown = rng.uniform(0, 8, 900), rng.uniform(size=900) < 0.1
        grades = list("ABCDEFGH")
        X = pd.DataFrame({"age": np.where(unknown, "unknown", np.array(grades)[z.astype(int)])})
        y = np.where(unknown, 0.0, rng.poisson(np.exp(0.5 * np.sin(z))))
        curve = Spline(k=6, kind="ps", select=True)
        graded = OrderedCategorical(order=grades, specials=["unknown"], basis=curve)
        model = SuperGLM(family="poisson", selection_penalty=0.0, features={"age": graded})
        with pytest.warns(UserWarning, match="separat"):
            model.fit_reml(X, y)
        with pytest.warns(UserWarning, match=r"p_value for 'age': age\[unknown\]"):
            row = model.drop1(X, y).iloc[0]
        assert np.isnan(row["p_value"]) and np.isnan(row["statistic"])

    def test_the_f_statistic_shown_is_the_one_tested(self):
        """For a non-closed term with ``delta_df`` below 1, ``drop1(test="F")`` must compute both the reported F statistic and its p-value on 1 degree of freedom so the printed statistic matches the p-value."""
        rng = np.random.default_rng(3)
        X = pd.DataFrame({"x": rng.uniform(size=300), "z": rng.normal(size=300)})
        y = X["z"] + rng.normal(size=300)
        policy = LambdaPolicy.fixed(3000.0)
        features = {"x": Spline(k=8, m=1, lambda_policy=policy), "z": Numeric()}
        model = SuperGLM(family="gaussian", selection_penalty=0.0, features=features)
        model.fit_reml(X, y)
        tests = [model.drop1(X, y, test=t).set_index("feature").loc["x"] for t in ("F", "Chisq")]
        assert tests[0]["delta_df"] < 0.9
        assert tests[0]["statistic"] == pytest.approx(tests[1]["statistic"], rel=1e-9)
        residual = len(X) - model.result.effective_df
        assert tests[0]["p_value"] == pytest.approx(f_dist.sf(tests[0]["statistic"], 1, residual))

    def test_a_term_another_column_repeats_is_not_called_significant(self):
        """Dropping a duplicate column gives a NaN p-value, and dropping a numeric term collinear with a spline leaves a fractional d.f. drop that is referred to 1 d.f. rather than flagged significant."""
        rng = np.random.default_rng(5)
        X = pd.DataFrame({"age": rng.integers(18, 80, 1500).astype(float)})
        X = X.assign(months=12.0 * X["age"], again=X["age"])
        y = rng.poisson(np.exp(-1.0 + 0.3 * np.sin(X["age"] / 9.0))).astype(float)
        twice = SuperGLM(
            family="poisson", selection_penalty=0.0, features={n: Numeric() for n in X}
        ).fit(X, y)
        assert twice.drop1(X, y)["p_value"].isna().all()
        beside = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={
                "age": Spline(k=8, lambda_policy=LambdaPolicy.fixed(1.0)),
                "again": Numeric(),
            },
        ).fit_reml(X, y)
        table = beside.drop1(X, y).set_index("feature")
        assert table.loc["again", "delta_df"] < 0.01 and not table.loc["again", "p_value"] <= 0.9

    @pytest.mark.pins_behaviour
    def test_one_amount_that_leads_the_dispersion_is_said(self):
        """Pins the dominant-row warning in drop1(): one extreme response pulling a Gamma curve significant emits a warning naming the term, while ordinary responses stay quiet."""
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"x": rng.uniform(0.0, 10.0, 2000)})
        model = SuperGLM(family="gamma", selection_penalty=0.0, features={"x": Spline()})
        amounts = 1000.0 * rng.gamma(1.0, 1.0, 2000)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.fit_reml(X, amounts).drop1(X, amounts)
        amounts[0] = 5e6
        with pytest.warns(UserWarning, match="one row holds over a quarter"):
            table = model.fit_reml(X, amounts).drop1(X, amounts)
        assert table["p_value"].item() < 0.05

    def test_a_model_without_terms_has_an_empty_table(self):
        """An intercept-only model returns an empty table with the standard columns from ``drop1()`` and both ``term_drop_diagnostics()`` modes instead of raising."""
        X, y = pd.DataFrame({"x": np.arange(6.0)}), np.arange(6.0)
        empty = SuperGLM(family="poisson", selection_penalty=0.0, features={}).fit(X, y)
        full = SuperGLM(family="poisson", selection_penalty=0.0, features={"x": Numeric()})
        full.fit(X, y)
        for table in (
            lambda m: m.drop1(X, y),
            lambda m: m.term_drop_diagnostics(X, y),
            lambda m: m.term_drop_diagnostics(X, y, mode="holdout", X_val=X, y_val=y),
        ):
            assert len(table(empty)) == 0
            assert list(table(empty).columns) == list(table(full).columns)

    def test_tweedie_drop1_rejects_nonpositive_prior_weights(self):
        rng = np.random.default_rng(2185)
        n = 80
        X = pd.DataFrame({"x": rng.normal(size=n)})
        y = np.maximum(rng.gamma(shape=1.5, scale=1.0, size=n), 1e-6)
        valid_weights = np.ones(n)
        model = SuperGLM(
            family=Tweedie(p=1.5),
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y, sample_weight=valid_weights)
        invalid_weights = valid_weights.copy()
        invalid_weights[0] = 0.0

        with pytest.raises(ValueError, match="strictly positive"):
            model.drop1(X, y, sample_weight=invalid_weights)


class TestDrop1Interactions:
    def test_drops_dependent_interaction(self):
        """Dropping a main effect should also drop its interaction."""
        rng = np.random.default_rng(42)
        n = 500
        age = rng.uniform(18, 85, n)
        region = rng.choice(["A", "B"], n)
        mu = np.exp(-1.0 + 0.01 * age)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"age": age, "region": region})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={
                "age": Spline(n_knots=5, penalty="ssp"),
                "region": Categorical(base="first"),
            },
            interactions=[("age", "region")],
        )
        model.fit(X, y)

        # Should not error — interaction is dropped with parent
        result = model.drop1(X, y)
        assert len(result) == 2  # age, region — not the interaction
        assert set(result["feature"]) == {"age", "region"}


class TestDrop1FractionalEdf:
    def test_fractional_delta_df_preserved(self):
        """delta_df should preserve fractional values from penalized edf, not floor to 1."""
        rng = np.random.default_rng(42)
        n = 500
        x1 = rng.standard_normal(n)
        # x2 is a weak spline effect — will have small edf under penalty
        x2 = rng.uniform(0, 1, n)
        eta = 0.5 + 0.3 * x1 + 0.05 * np.sin(2 * np.pi * x2)
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            spline_penalty=10.0,  # strong smoothing → fractional edf
            features={"x1": Numeric(), "x2": Spline(n_knots=10, penalty="ssp")},
        )
        model.fit(X, y)
        result = model.drop1(X, y)

        x2_row = result[result["feature"] == "x2"].iloc[0]
        # With strong smoothing (spline_penalty=10) on a weak effect, delta_df should be
        # fractional (between 0 and n_basis), reflecting the effective degrees of
        # freedom consumed by the smoothed spline.
        assert x2_row["delta_df"] > 0, "delta_df must be positive"
        # With heavy smoothing, edf should be well below the nominal basis size (10 knots → ~14 cols)
        assert x2_row["delta_df"] < 14, f"delta_df={x2_row['delta_df']:.2f} exceeds basis dimension"
        # p-value and deviance change should be present and finite
        assert np.isfinite(x2_row["delta_deviance"])
        assert np.isfinite(x2_row["p_value"])
        assert x2_row["delta_deviance"] >= 0


def _claims(used, **fit):
    """Return a fitted Poisson model of ``strong`` and ``noise``, ``X``, ``y`` and fit vectors."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"strong": rng.standard_normal(600), "noise": rng.standard_normal(600)})
    years = rng.uniform(0.1, 1.0, 600)
    claims = rng.poisson(np.exp(0.5 + 0.5 * X["strong"]) * years).astype(float)
    given = {"sample_weight": years, "offset": np.log(years)}
    rows = {name: given[name] for name in used}
    y = claims / years if "sample_weight" in rows else claims
    terms = {"strong": Numeric(), "noise": Numeric()}
    model = SuperGLM(family="poisson", selection_penalty=0.0, features=terms, **fit)
    return model.fit(X, y, **rows), X, y, rows


@pytest.mark.parametrize("used", [["sample_weight"], ["offset"], ["sample_weight", "offset"]])
def test_weights_and_offset_left_out_are_those_of_the_fit(used):
    """Pin that omitted ``sample_weight`` and ``offset`` are reused on the training rows.

    Without reuse, comparing the fitted full deviance against unweighted or unshifted reduced
    fits gives even a noise term a silent p-value of 0.
    """
    model, X, y, rows = _claims(used=used)
    assert model.drop1(X, y).set_index("feature")["p_value"]["noise"] > 0.05
    for check in (model.drop1, model.term_drop_diagnostics):
        pd.testing.assert_frame_equal(check(X, y), check(X, y, **rows))


def test_a_model_saved_before_fits_recorded_their_rows_is_compared_too():
    """Pin that ``drop1()`` refits the full model when ``_fit_geometry_guard`` is absent.

    Without guarding the lookup on pickles from release 0.14 or earlier, ``drop1()`` raises
    ``AttributeError``.
    """
    model, X, y, _ = _claims(used=["sample_weight"])
    table = model.drop1(X, y)
    assert table.set_index("feature")["p_value"]["noise"] > 0.05
    del model._fit_geometry_guard
    pd.testing.assert_frame_equal(model.drop1(X, y), table, rtol=1e-6)


def test_a_fit_that_released_its_weights_is_compared_without_them():
    """Pin that ``drop1()`` warns once and compares unweighted fits if ``sample_weight`` is gone.

    Without refitting the full model, the weighted full deviance is compared against unweighted
    reduced fits. Changed rows, ``sample_weight`` and columns are covered by
    ``test_the_drop_table_compares_fits_of_the_same_data_only``.
    """
    model, X, y, _ = _claims(used=["sample_weight"], retain_fit_state=False)
    with pytest.warns(UserWarning, match="fitted with sample_weight") as said:
        table = model.drop1(X, y)
    assert len(said) == 1
    alone = SuperGLM(family="poisson", selection_penalty=0.0, features=dict(model._specs))
    pd.testing.assert_frame_equal(table, alone.fit(X, y).drop1(X, y), rtol=1e-6)
