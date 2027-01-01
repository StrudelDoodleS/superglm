"""Inference and disclosure for categorical separation in SuperLSS."""

import copy
import pickle
import re
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from superglm import (
    ZIP,
    Categorical,
    CategoricalInteraction,
    Constraint,
    GammaLS,
    Hurdle,
    LambdaPolicy,
    Numeric,
    NumericCategorical,
    OrderedCategorical,
    Polynomial,
    Spline,
    SplineCategorical,
    SuperGLM,
    SuperLSS,
    cat,
    collapse_levels,
    s,
    term,
)
from superglm import (
    re as random_effect,
)
from superglm.diagnostics.separation import SeparationError, SeparationWarning
from superglm.distributional import LomaxLSS, NegativeBinomialLS, PoissonLS
from superglm.distributional import terms as terms_module
from superglm.distributions import NegativeBinomial
from superglm.model.estimability_ops import NonEstimablePredictionWarning
from superglm.terms import interaction

from ._custom_margin_splines import InRangeRaw


def _model(term=None, *, smooth=False, intercept=True, family=None, **kwargs):
    family = NegativeBinomialLS() if family is None else family
    terms = (cat("lev"),) if term is None else (term,)
    if smooth:
        terms += (s("x", n_knots=6),)
    return SuperLSS(
        family,
        family.mean(*terms, offset="log_expo" if smooth else None, intercept=intercept),
        family.theta(),
        **kwargs,
    )


@pytest.fixture(scope="module")
def separated_book():
    rng = np.random.default_rng(0)
    n = 20_000
    lev = rng.choice(list("ABCDE"), n, p=[0.4, 0.3, 0.2, 0.098, 0.002])
    x = rng.uniform(0, 1, n)
    exposure = rng.uniform(0.2, 1, n)
    y = rng.poisson(exposure * 0.08 * np.exp(0.5 * x) * np.where(lev == "B", 1.3, 1.0))
    y[lev == "E"] = 0
    X = pd.DataFrame({"lev": lev, "x": x, "log_expo": np.log(exposure)})
    return X, y.astype(float)


@pytest.fixture(scope="module")
def separated_fit(separated_book):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        return _model(smooth=True).fit_reml(*separated_book, retain_rows=False)


def test_the_grouping_a_separation_warning_offers_names_the_column(separated_book):
    """A user copying the grouping call from a SuperLSS separation warning would hit a KeyError on a parameter-prefixed column name such as ``X['mean:lev']``."""
    X, y = separated_book
    with pytest.warns(SeparationWarning) as said:
        _model().fit(X, y)
    (call,) = re.findall(
        r"Categorical\(grouping=(collapse_levels\(.*?\}\))\)", str(said[0].message)
    )
    grouping = eval(call, {"collapse_levels": collapse_levels, "X": X})
    assert "E" in str(grouping)


def test_joint_wald_uses_the_healthy_marginal_covariance(separated_fit, separated_book):
    model = separated_fit
    X, y = separated_book
    keep = X.lev != "E"
    without = _model(smooth=True).fit_reml(X.loc[keep], y[keep])
    # A is the base, so B, C and D are the first three mean contrasts after the intercept.
    healthy = [1, 2, 3]
    beta = model.coef_by_predictor_["mean"][healthy]
    covariance = model.covariance_[np.ix_(healthy, healthy)]
    expected = beta @ np.linalg.solve(covariance, beta)
    term = model.term_test("mean", "lev")
    row = model.summary().query("parameter == 'mean' and term == 'lev'").iloc[0]
    assert term.rank == row["rank"] == 3
    for report in (term, row):
        assert report.statistic == pytest.approx(expected, rel=1e-12)
        assert report.p_value == pytest.approx(chi2.sf(expected, 3), rel=1e-12, abs=0)
        assert "SEP" in report.note and "E" in report.note and "excluded" in report.note
    reference = without.term_test("mean", "lev")
    assert term.statistic == pytest.approx(reference.statistic, rel=2e-3)
    assert term.p_value == pytest.approx(reference.p_value, rel=0.03, abs=0)
    with_rows = model.term_inference("mean", "lev", simultaneous=False)
    without_rows = without.term_inference("mean", "lev", simultaneous=False)
    np.testing.assert_allclose(with_rows.effect[1:4], without_rows.effect[1:4], rtol=2e-3)
    np.testing.assert_allclose(with_rows.se[1:4], without_rows.se[1:4], rtol=2e-3)
    with pytest.warns(UserWarning, match="conditional|fixed"):
        corrected = model.term_test("mean", "lev", covariance="corrected")
    assert corrected.statistic == term.statistic
    assert corrected.rank == 3
    assert (
        "SEP" in corrected.note
        and "corrected covariance unavailable: fixed shown" in corrected.note
    )


@pytest.fixture(scope="module")
def crossed():
    rng = np.random.default_rng(5)
    X = pd.DataFrame(
        {
            "area": rng.choice(list("ABCDEF"), 6000),
            "gas": rng.choice(["Diesel", "Regular"], 6000),
            "value": rng.uniform(0.0, 1.0, 6000),
        }
    )
    claims = rng.poisson(rng.gamma(2.0, 0.3 * np.exp(0.3 * (X["area"] == "B"))) + 0.2)
    return X, claims.astype(float)


AREA, GAS = cat("area", base="A"), cat("gas", base="Regular")


@pytest.mark.parametrize(
    "empty", ["", "Diesel", "Regular"], ids=["free", "cell without a claim", "base cell without"]
)
def test_cells_are_tested_as_superglm_tests_them(crossed, empty, monkeypatch):
    """Categorical interaction tests in ``SuperLSS`` would disagree with ``SuperGLM``, read training rows, or keep separated cells in the test.

    At the same ``theta``, both classes must report the same Wald chi-square and degrees of
    freedom; a separated cell reduces the interaction's degrees of freedom, and one at the
    partner's base level also excludes the affected main-effect level.
    """
    X, claims = crossed
    y = np.where((X["area"] == "E") & (X["gas"] == empty), 0.0, claims)
    family, terms = NegativeBinomialLS(), [AREA, GAS, interaction(AREA, GAS)]
    model = SuperLSS(family, family.mean(*terms), family.theta())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        model.fit(X, y)
        theta = model.predict_parameters(X.iloc[[0]])["theta"].item()
        glm = SuperGLM(NegativeBinomial(theta=theta), terms=terms).fit(X, y, tol=1e-12)
    monkeypatch.setattr(terms_module, "_information_root", None)
    table = model.summary().query("parameter == 'mean'").set_index("term")
    tests = [row.heading for row in glm.summary()._coef_rows if row.heading is not None]
    assert [test.group for test in tests] == ["area", "gas", "area:gas"]
    for test in tests:
        row = table.loc[test.group]
        assert row["rank"] == test.ref_df
        assert row["statistic"] == pytest.approx(test.wald_chi2, rel=1e-6)
    assert table.loc["area:gas", "rank"] == 5 - bool(empty)
    assert table.loc["area", "rank"] == 5 - (empty == "Regular")
    assert ("'E:Diesel'" in table.loc["area:gas", "note"]) == bool(empty)


def test_capped_cells_and_slopes_keep_a_degree_of_freedom_each(crossed):
    """Capped categorical cells or numeric-by-level slopes would lose degrees of freedom instead of reporting the full block Wald test ``b' V^-1 b``."""
    X, y = crossed
    value = term("value", Numeric())
    cells = interaction(AREA, GAS, constraint=Constraint.fit.cap(0.95, 1.02))
    family = NegativeBinomialLS()
    mean = family.mean(AREA, GAS, value, cells, interaction(value, AREA))
    model = SuperLSS(family, mean, family.theta()).fit(X, y)
    fitted, table = model._require_fitted(), model.summary().set_index("term")
    for name in ("area:gas", "value:area"):
        own = fitted.layout.term_slices[f"mean:{name}"]
        beta, block = fitted.coefficients[own], np.asarray(model.covariance_)[own, own]
        assert table.loc[name, "rank"] == 5
        wald = beta @ np.linalg.solve(block, beta)
        assert table.loc[name, "statistic"] == pytest.approx(wald, rel=1e-6)


def test_a_model_saved_before_the_record_says_its_levels_were_not_checked(
    separated_fit, separated_book
):
    """A SuperLSS saved before separated levels were recorded keeps its test and says to refit.

    Such a model carries the build's scan entry for the term but no record on it, which
    removing the record reproduces. A fit by this version, separated or not, has a record.
    """
    X, y = separated_book
    old = copy.deepcopy(separated_fit)
    (mean,) = (p for p in old._model.compiled_predictors if p.name == "mean")
    del vars(mean.compiled.specs["lev"])["_separated_levels_at_fit"]

    test = old.term_test("mean", "lev", X_train=X)
    assert "SEP not checked" in test.note and "refit" in test.note
    assert np.isfinite(test.p_value)
    row = old.summary(X_train=X).query("parameter == 'mean' and term == 'lev'").iloc[0]
    assert "SEP not checked" in row["note"]

    assert "not checked" not in separated_fit.term_test("mean", "lev").note
    keep = (X.lev != "E").to_numpy()
    healthy = _model().fit(X.loc[keep], y[keep])
    assert "not checked" not in healthy.term_test("mean", "lev").note


def test_separated_reference_leaves_the_test_and_intercept_blank(separated_book):
    with pytest.warns(SeparationWarning):
        model = _model(cat("lev", base="E", unseen="base"), smooth=True).fit_reml(*separated_book)
    term = model.term_test("mean", "lev")
    assert np.isnan([term.statistic, term.rank, term.p_value]).all()
    assert "SEP" in term.note and "'E'" in term.note and 'base="most_exposed"' in term.note
    rows = model.summary().query("parameter == 'mean'").set_index("term")
    assert (
        rows.loc[["(intercept)", "lev"], ["se", "statistic", "rank", "p_value"]].isna().all().all()
    )
    assert "SEP" in rows.loc["(intercept)", "note"]
    effect = model.term_inference("mean", "lev")
    assert all(effect.separated)
    assert np.isnan(effect.se).all()
    assert np.isnan(effect.lower_simultaneous).all()
    score = pd.DataFrame({"lev": ["new"], "x": [0.5], "log_expo": [0.0]})
    with pytest.warns(SeparationWarning, match="mean:lev.*E"):
        model.predict(score)


@pytest.fixture
def two_levels():
    X = pd.DataFrame({"lev": np.repeat(["A", "E"], 125)})
    X.loc[124, "lev"] = "E"
    y = np.where(X.lev == "A", np.arange(len(X)) % 6, 0).astype(float)
    return X, y


def test_healthy_base_with_no_identified_contrasts_has_rank_zero(two_levels):
    with pytest.warns(SeparationWarning):
        model = _model(cat("lev", base="A")).fit(*two_levels)
    term = model.term_test("mean", "lev")
    assert term.rank == 0
    assert np.isnan([term.statistic, term.p_value]).all()
    assert "E" in term.note and "no identified contrasts" in term.note


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_fit_discloses_after_terminal_preparation_and_before_installation(
    two_levels, monkeypatch, method
):
    from superglm.distributional import model as dense_model

    X, y = two_levels
    healthy_y = np.arange(len(X), dtype=float) % 6
    model = _model(cat("lev", base="A"))
    fit = getattr(model, method)
    fit(X, healthy_y)
    previous = model._require_fitted().fit_state
    prediction = model.predict(X)
    prepared = []
    prepare = dense_model.prepare_distributional_fit_state

    def observe_terminal(*args, **kwargs):
        state = prepare(*args, **kwargs)
        prepared.append(state.revision)
        return state

    monkeypatch.setattr(dense_model, "prepare_distributional_fit_state", observe_terminal)
    with warnings.catch_warnings(), pytest.raises(SeparationWarning, match="mean:lev"):
        warnings.simplefilter("error", SeparationWarning)
        fit(X, y)
    assert prepared == [previous.revision + 1]
    assert model._require_fitted().fit_state is previous
    np.testing.assert_array_equal(model.predict(X), prediction)
    with pytest.warns(SeparationWarning) as caught:
        fit(X, y)
    assert len(caught) == 1 and "where the fit stopped" in str(caught[0].message)
    assert "SEP" in model.term_test("mean", "lev").note
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        fit(X, healthy_y)
        model.predict(X)
    assert "SEP" not in model.term_test("mean", "lev").note


def test_fit_discloses_a_separated_level_and_its_crossed_cells_once():
    rng = np.random.default_rng(42)
    a = rng.choice(["A", "B", "E"], 4000, p=[0.48, 0.48, 0.04])
    b = rng.choice(["X", "Y"], len(a))
    y = rng.poisson(
        0.5 * np.exp(0.3 * (a == "B") + 0.2 * (b == "Y") + 0.8 * ((a == "B") & (b == "Y")))
    )
    y[a == "E"] = 0
    family = NegativeBinomialLS()
    model = SuperLSS(
        family,
        family.mean(
            cat("a", base="A"), cat("b", base="X"), interaction(CategoricalInteraction("a", "b"))
        ),
        family.theta(),
    )
    with pytest.warns(SeparationWarning) as caught:
        model.fit(pd.DataFrame({"a": a, "b": b}), y)
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "'mean:a' level 'E'" in message
    assert "'mean:a:b' cell 'E' x 'X'" in message
    assert "'mean:a:b' cell 'E' x 'Y'" in message
    assert "where the fit stopped" in message


@pytest.mark.parametrize("method", ["predict", "predict_parameters"])
def test_prediction_warns_only_on_affected_rows(separated_fit, method):
    score = pd.DataFrame({"lev": ["A", "E"], "x": 0.5, "log_expo": 0.0})
    baseline = getattr(separated_fit._require_fitted(), method)(score)
    predict = getattr(separated_fit, method)
    with pytest.warns(SeparationWarning, match="mean:lev.*E") as caught:
        result = predict(score)
    assert len(caught) == 1
    np.testing.assert_array_equal(result, baseline)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        predict(score.iloc[:1])


def test_grouped_prediction_and_inference_use_each_predictors_boundary(two_levels):
    class MeanOnlyBoundary(NegativeBinomialLS):
        def response_boundaries(self, links):
            return super().response_boundaries(links)[0], ()

    X, y = two_levels
    X = X.replace({"lev": {"A": 1, "E": 2}})
    X.iloc[124:127, 0] = 1
    y[124:127] = 1
    X.iloc[-1, 0] = 3
    family = MeanOnlyBoundary()
    grouping = collapse_levels([1, 2, 3], groups={"group": [2, 3]})
    term = cat("lev", grouping=grouping)
    with pytest.warns(SeparationWarning):
        model = SuperLSS(family, family.mean(term), family.theta(term)).fit(X, y)
    for method in (model.predict, model.predict_parameters):
        with pytest.warns(SeparationWarning, match="mean:lev.*group") as caught:
            method(X.iloc[-1:])
        assert len(caught) == 1 and "theta:lev" not in str(caught[0].message)
    assert model.term_inference("mean", "lev", simultaneous=False).separated == (False, True)
    assert model.term_inference("theta", "lev", simultaneous=False).separated is None


def test_prediction_aggregates_hits_from_multiple_predictors(two_levels):
    X, y = two_levels
    family = NegativeBinomialLS()
    with pytest.warns(SeparationWarning):
        model = SuperLSS(
            family, family.mean(cat("lev", base="A")), family.theta(cat("lev", base="A"))
        ).fit(X, y)
    with pytest.warns(SeparationWarning) as caught:
        model.predict_parameters(X.iloc[-1:])
    assert len(caught) == 1
    assert "mean:lev" in str(caught[0].message) and "theta:lev" in str(caught[0].message)


def test_default_mean_prediction_does_not_warn_for_a_theta_only_level():
    rng = np.random.default_rng(7)
    lev = rng.choice(["A", "B", "E"], 1500, p=[0.45, 0.45, 0.10])
    x = rng.uniform(0, 1, len(lev))
    y = rng.poisson(0.5 * np.exp(0.4 * x))
    y[lev == "E"] = 0
    X = pd.DataFrame({"lev": lev, "x": x})
    family = NegativeBinomialLS()
    model = SuperLSS(family, family.mean(s("x", n_knots=5)), family.theta(cat("lev", base="A")))
    with pytest.warns(SeparationWarning, match="theta:lev.*E"):
        model.fit(X, y, lambdas={"mean:x#wiggle": 1.0})
    affected = X.loc[X.lev == "E"].iloc[:2]
    with pytest.warns(SeparationWarning, match="theta:lev.*E") as caught:
        parameters = model.predict_parameters(affected)
    assert len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        np.testing.assert_array_equal(
            model.predict(affected), model.predict(affected.assign(lev="A"))
        )
        np.testing.assert_array_equal(model.predict(affected), parameters["mean"])


def test_level_inference_and_workbook_keep_the_fitted_factor(
    separated_fit, separated_book, tmp_path
):
    from openpyxl import load_workbook

    from superglm.distributional.posterior import _posterior_draws_from_covariance

    model = separated_fit
    X, _ = separated_book
    effect = model.term_inference("mean", "lev", n_sim=512)
    j = effect.levels.index("E")
    assert effect.separated == (False, False, False, False, True)
    for name in ("se", "lower", "upper", "lower_simultaneous", "upper_simultaneous"):
        assert np.isnan(getattr(effect, name)[j])
        assert effect.to_json()[name][j] is None
    assert effect.to_json()["separated"][j] is True
    healthy = [1, 2, 3]
    expected_se = np.sqrt(np.diag(model.covariance_)[healthy])
    np.testing.assert_array_equal(effect.se[healthy], expected_se)
    draws = _posterior_draws_from_covariance(
        model._require_fitted(), model.covariance_, 512, covariance="fixed", seed=42
    )
    beta = model.coef_by_predictor_["mean"]
    z = (draws.coefficients[:, healthy] - beta[healthy]) / expected_se
    critical = max(np.quantile(np.max(abs(z), axis=1), 0.95), 1.959963984540054)
    assert effect.critical_value == pytest.approx(critical)
    assert effect.lower_simultaneous[1:4] == pytest.approx(
        effect.effect[1:4] - critical * expected_se
    )
    block = next(
        b for b in model.rating_table_payload(X).parameters[0].main_effects if b.name == "lev"
    )
    factor = np.exp(beta[4])
    assert effect.effect[j] == beta[4] and effect.multiplier[j] == factor
    assert tuple(block.table.loc[block.table.lev == "E"].iloc[0]) == ("E", factor, 35)
    assert "E" in block.note and "where the fit stopped" in block.note
    path = model.export_rating_tables(tmp_path / "rating.xlsx", X)
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(workbook["Mean"].values)
        values = next(row[row.index("E") : row.index("E") + 3] for row in rows if "E" in row)
        assert values == ("E", pytest.approx(factor, rel=1e-12, abs=0), 35)
        assert any(block.note in row for row in rows)
    finally:
        workbook.close()


def test_weighted_levels_use_effective_rows(two_levels):
    X, y = two_levels
    term = cat("lev", base="A", levels=["A", "E", "unused"])
    y[-1] = 1
    weight = np.ones(len(y))
    weight[-1] = 0
    with pytest.warns(SeparationWarning, match="mean:lev.*E") as caught:
        model = _model(term).fit(X, y, sample_weight=weight)
    assert "unused" not in str(next(w.message for w in caught if w.category is SeparationWarning))
    effect = model.term_inference("mean", "lev", simultaneous=False)
    assert dict(zip(effect.levels, effect.separated, strict=True)) == {
        "A": False,
        "E": True,
        "unused": False,
    }
    weight[-1] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        model.fit(X, y, sample_weight=weight)
    assert model.term_inference("mean", "lev", simultaneous=False).separated is None


def test_a_capped_level_still_separates_in_the_rule_free_covariance(separated_book):
    """A capped separated level and a Poisson-limit size must each emit their own warning without blaming the cap."""
    model = _model(cat("lev", base="A", constraint=Constraint.fit.cap(0.5, 2)), smooth=True)
    with pytest.warns(SeparationWarning, match="mean:lev.*E") as caught:
        model.fit_reml(*separated_book)
    of_the_level, at_the_limit = sorted(
        caught, key=lambda said: "Poisson limit" in str(said.message)
    )
    assert "20000 of 20000 rows" in str(at_the_limit.message)
    assert "Constraint.fit.cap" not in str(of_the_level.message)
    term = model.term_test("mean", "lev")
    row = model.summary().query("parameter == 'mean' and term == 'lev'").iloc[0]
    healthy = [1, 2, 3]  # B, C and D against A
    beta = model.coef_by_predictor_["mean"][healthy]
    covariance = model.covariance_[np.ix_(healthy, healthy)]
    expected = beta @ np.linalg.solve(covariance, beta)
    assert term.rank == row["rank"] == 3
    for report in (term, row):
        assert report.statistic == pytest.approx(expected)
        assert "SEP" in report.note and "'E'" in report.note
    effect = model.term_inference("mean", "lev", simultaneous=False)
    j = effect.levels.index("E")
    assert effect.multiplier[j] == pytest.approx(0.5)
    assert effect.separated[j] and np.isnan(effect.se[j])


@pytest.mark.parametrize(
    "beside", [pytest.param((), marks=pytest.mark.pins_behaviour), ("u",)], ids=["alone", "slope"]
)
def test_an_intercept_free_reference_cannot_separate(two_levels, beside):
    """Pins that an intercept-free factor base does not separate alone or beside a numeric slope carrying no constant."""
    X, y = two_levels
    X = X.assign(u=np.linspace(0.0, 1.0, len(X)))
    family = NegativeBinomialLS()
    mean = family.mean(cat("lev", base="E"), *beside, intercept=False)
    model = SuperLSS(family, mean, family.theta())
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        model.fit(X, y)
    assert model.term_inference("mean", "lev", simultaneous=False).separated is None


@pytest.mark.pins_behaviour
def test_a_column_of_ones_lets_an_intercept_free_reference_separate():
    """Pins master's refusal: ``intercept=False`` does not pin the base when another term
    can carry a constant. Lowering the ``one`` slope while raising A's contrast leaves A
    unchanged and sends the claim-free base E to zero."""
    X = pd.DataFrame({"lev": np.repeat(["A", "E"], 60), "one": 1.0})
    y = np.where(X.lev == "A", np.arange(len(X)) % 4, 0).astype(float)
    family = NegativeBinomialLS()
    model = SuperLSS(
        family,
        family.mean(cat("lev", base="E"), "one", intercept=False),
        family.theta(),
        separation="error",
    )
    with pytest.raises(SeparationError):
        model.fit(X, y)


def test_a_separated_level_lookup_leaves_the_warning_filters_alone(separated_book, monkeypatch):
    """``predict`` reads the fitted levels a row is scored at; a process-wide warning
    filter there is not thread-safe, so concurrent predictions could lose warnings."""
    X, y = separated_book
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _model(smooth=True).fit_reml(X, y)
    rows = pd.concat([X[X.lev == "E"].head(3), X[X.lev == "A"].head(3)])
    calls = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "simplefilter", lambda *a, **k: calls.append(a))
        model.predict(rows)
        monkeypatch.undo()
    assert calls == []
    assert any(issubclass(w.category, SeparationWarning) for w in caught)


@pytest.fixture
def bounded_separation_book():
    rng = np.random.default_rng(7)
    lev = rng.choice(["A", "B", "E"], 1500, p=[0.45, 0.45, 0.10])
    x = rng.uniform(0, 1, len(lev))
    y = rng.poisson(0.5 * np.exp(0.5 * (lev == "B") + 0.4 * x)).astype(float)
    y[lev == "E"] = 0.0
    return pd.DataFrame({"lev": lev}), y


def test_right_truncation_does_not_free_a_reference_without_an_intercept(
    bounded_separation_book,
):
    model = _model(cat("lev", base="E"), intercept=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        model.fit(*bounded_separation_book, truncation=(None, 20.0))
    assert model.term_inference("mean", "lev", simultaneous=False).separated is None
    assert model.term_test("mean", "lev").rank == 2


@pytest.mark.parametrize("censor", [False, True], ids=["truncated", "censored"])
def test_bounded_fits_exclude_an_exact_claim_free_level(bounded_separation_book, censor):
    X, y = bounded_separation_book
    keep = X.lev != "E"
    censored = y >= 3 if censor else None
    truncation = (None, 20.0)
    model = _model(cat("lev", base="A"))
    with pytest.warns(SeparationWarning, match="mean:lev.*E"):
        model.fit(X, y, truncation=truncation, censored=censored)
    reference = _model(cat("lev", base="A")).fit(
        X.loc[keep],
        y[keep],
        truncation=truncation,
        censored=censored[keep] if censored is not None else None,
    )
    term = model.term_test("mean", "lev")
    reference_term = reference.term_test("mean", "lev")
    assert term.rank == reference_term.rank == 1
    assert term.statistic == pytest.approx(reference_term.statistic, rel=2e-3)
    assert "SEP" in term.note and "'E'" in term.note
    effect = model.term_inference("mean", "lev", simultaneous=False)
    j = effect.levels.index("E")
    assert effect.separated[j] and np.isnan(effect.se[j])


def test_a_right_censoring_limit_of_zero_is_not_an_observed_zero(bounded_separation_book):
    """A level with only right-censored rows is flagged for censoring at fit and predict, not as zeros.

    If this fails, ``predict`` (including after pickling) either stays silent on a
    one-sidedly censored level or warns on unaffected rows or another factor sharing the label.
    """
    X, y = bounded_separation_book
    X = X.assign(twin=np.roll(X.lev, 1))
    family = NegativeBinomialLS()
    terms = cat("lev", base="A"), cat("twin", base="A")
    model = SuperLSS(family, family.mean(*terms), family.theta())
    with pytest.warns(SeparationWarning, match="only right-censored rows: 'E'") as caught:
        model.fit(X, y, censored=(X.lev == "E").to_numpy())
    assert not any("every response 0" in str(w.message) for w in caught)
    assert model.term_inference("mean", "lev", simultaneous=False).separated is None
    with pytest.warns(SeparationWarning, match="'mean:lev'.*only right-censored rows: 'E'"):
        pickle.loads(pickle.dumps(model)).predict(X)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        model.predict(X[X.lev != "E"])


@pytest.mark.pins_behaviour
def test_a_left_censoring_limit_of_zero_is_an_observed_zero(bounded_separation_book):
    """Pins master's refusal, which the censoring surrogate must not remove.

    ``Y <= 0`` on counts is ``Y = 0``: a level of exact zeros and rows left-censored
    at zero is still separated, warned about and refused, as on master."""
    X, y = bounded_separation_book
    rows = np.flatnonzero((X.lev == "E").to_numpy())
    censored = np.array(["none"] * len(y), dtype=object)
    censored[rows[::2]] = "left"
    with pytest.warns(SeparationWarning, match="mean:lev.*E"):
        _model(cat("lev", base="A")).fit(X, y, censored=list(censored))
    with pytest.raises(SeparationError):
        _model(cat("lev", base="A"), separation="error").fit(X, y, censored=list(censored))


@pytest.mark.pins_behaviour
def test_ignore_leaves_inference_available_and_error_refuses_the_build(two_levels, monkeypatch):
    """Pin the silent unrestricted fit under ignore and build-time refusal under error."""
    from superglm.distributional import model as dense_model

    X, y = two_levels
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        model = _model(separation="ignore").fit(X, y)
        model.predict(X)
    assert np.isfinite(model.term_inference("mean", "lev", simultaneous=False).se).all()

    def should_not_solve(*args, **kwargs):
        pytest.fail("strict mode reached the solver")

    monkeypatch.setattr(dense_model, "fit_dense_fixed_lambda", should_not_solve)
    with pytest.raises(SeparationError, match="mean:lev"):
        _model(separation="error").fit(X, y)


@pytest.mark.parametrize("codec", ["pickle", "joblib"])
def test_saved_model_retains_separation_without_training_rows(
    separated_fit, separated_book, tmp_path, codec
):
    X, _ = separated_book
    if codec == "pickle":
        restored = pickle.loads(pickle.dumps(separated_fit))
    else:
        path = tmp_path / "model.joblib"
        joblib.dump(separated_fit, path)
        restored = joblib.load(path)
    affected = X.loc[X.lev == "E"].iloc[:1]
    with pytest.warns(SeparationWarning, match="mean:lev.*E"):
        predicted = restored.predict(affected)
    np.testing.assert_array_equal(predicted, separated_fit._require_fitted().predict(affected))
    effect = restored.term_inference("mean", "lev", X_train=X, simultaneous=False)
    assert effect.separated[effect.levels.index("E")]


@pytest.mark.pins_behaviour
def test_legacy_model_without_separation_record_still_scores(two_levels):
    """Pin pre-record artifacts' predictions and inference on a supplied frame."""
    X, y = two_levels
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        model = _model(cat("lev", base="A")).fit(X, y, retain_rows=False)
    spec = model._require_fitted().compiled_predictors[0].compiled.specs["lev"]
    spec.__dict__.pop("_separated_levels_at_fit", None)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    effect = restored.term_inference("mean", "lev", X_train=X, simultaneous=False)
    assert np.isfinite(effect.se).all()


@pytest.mark.parametrize(
    "spline, discrete",
    [
        (Spline(kind="ps", k=8), False),
        (Spline(kind="ps", k=8), True),
        (Spline(kind="bs", k=8), False),
        (Spline(kind="ns", k=8), False),
        (InRangeRaw(n_knots=4), False),
    ],
    ids=["ps", "ps-binned", "bs", "ns", "custom"],
)
def test_a_held_curve_is_reported_and_scored_without_its_levels_rows(spline, discrete):
    """The main effect's sweep, the summary and a frame of other levels hold no row of level B."""
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 10, 1500)
    r = rng.choice(["A", "B", "C"], 1500)
    y = rng.poisson(np.exp(0.8 - 0.02 * (a - 5) ** 2)).astype(float)
    y[(r == "B") & (a > 6)] = 0.0
    X = pd.DataFrame({"a": a, "r": r})
    family = NegativeBinomialLS()
    mean = (term("a", spline), cat("r", base="A"), interaction(SplineCategorical("a", "r")))
    model = SuperLSS(family, family.mean(*mean), family.theta(), discrete=discrete)
    with pytest.warns(SeparationWarning, match="held at its value"):
        model.fit_reml(X, y)

    curves = model.summary().set_index("term").loc[["a:r[B]", "a:r[C]"]]
    assert np.isfinite(curves[["edf", "statistic", "rank", "p_value"]].to_numpy(float)).all()
    assert curves[["estimate", "se"]].isna().all(axis=None)
    effect = model.term_inference("mean", "a", simultaneous=False)
    assert np.isfinite(effect.effect).all() and np.isfinite(effect.se).all()

    others = r != "B"
    link, se = model.predict_link(X, se_fit=True)
    some_link, some_se = model.predict_link(X[others], se_fit=True)
    np.testing.assert_allclose(some_link, link[others], rtol=1e-9)
    np.testing.assert_allclose(some_se, se[others], rtol=1e-9)


# Non-Categorical main-effect levels with own coefficients: ordered specials and two-value numerics.
OTHER_LEVELS = {
    "special": ("x", "blank", lambda blank: {}),
    "True": ("flag", True, lambda blank: {"flag": blank}),
    "1": ("flag", 1, lambda blank: {"flag": blank.astype(int)}),
    "2": ("flag", 2, lambda blank: {"flag": 1 + blank.astype(int)}),
    "0.0": ("flag", 0.0, lambda blank: {"flag": 1.0 - blank}),
}


@pytest.fixture(params=OTHER_LEVELS)
def other_level(request):
    """Build counts over ordered steps 0..5 where rows at ``level`` of ``term`` all have response 0."""
    term, level, flag = OTHER_LEVELS[request.param]
    rng = np.random.default_rng(3)
    step, blank = rng.integers(0, 6, 600), np.arange(600) % 30 == 7
    y = np.where(blank, 0, rng.poisson(np.exp(0.1 * step))).astype(float)
    x = np.where(blank, "blank", step.astype(str)) if term == "x" else step.astype(str)
    return term, level, pd.DataFrame({"x": x.astype(object), **flag(blank)}), y, blank


def _other_model(term, *, parameter="mean", family=None, **kwargs):
    family = NegativeBinomialLS() if family is None else family
    steps = OrderedCategorical(
        values={str(i): float(i) for i in range(6)},
        basis=Spline(k=5),
        specials=["never", "blank"] if term == "x" else None,  # no row is at "never"
    )
    terms = {"x": steps} if term == "x" else {"x": steps, "flag": Numeric()}
    first, second = (p.name for p in family.parameters)
    predictors = {name: getattr(family, name)() for name in (first, second)}
    predictors[parameter] = getattr(family, parameter)(terms)
    return SuperLSS(family, *predictors.values(), **kwargs)


@pytest.mark.parametrize("discrete", [False, True])
def test_a_special_or_a_yes_no_value_without_a_claim_is_disclosed(other_level, discrete):
    """SuperLSS warns at fit and predict, and refuses under separation='error', for separated specials and two-value numerics."""
    term, level, X, y, blank = other_level
    options = {"lambdas": {"mean:x#wiggle": 1.0}}
    with pytest.warns(SeparationWarning) as caught:
        model = _other_model(term, discrete=discrete).fit(X, y, **options)
    (said,) = (str(w.message) for w in caught if w.category is SeparationWarning)
    special = term == "x"
    shown = level if special else f"{level:.12g}"
    named = f"level {level!r}" if special else f"value {shown}"
    assert f"'mean:{term}' {named}: 20 rows, every response 0" in said
    remedies = "fit the term as a RandomEffect", "drop the column"
    assert "categorical" not in said and [way in said for way in remedies] == [special, not special]
    # Neither is true of these: no joint test leaves them out, and no grouping takes them.
    assert "Inference flags" not in said and "group a level" not in said
    assert "Constraint.fit.cap" not in said  # SuperLSS offers no relativity cap for numeric terms.
    rows = model.summary().query("parameter == 'mean'").set_index("term")
    beside = {name for name, note in rows["note"].items() if "SEP:" in note}
    assert beside == (
        set() if special else {term} | ({"(intercept)"} if level in (0, 2) else set())
    )
    assert special or np.isnan(rows.loc[term, ["se", "p_value"]].astype(float)).all()

    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        silent = _other_model(term, discrete=discrete, separation="ignore").fit(X, y, **options)
        silent.predict(X)
        model.predict(X[~blank])
    np.testing.assert_array_equal(
        silent.coef_by_predictor_["mean"], model.coef_by_predictor_["mean"]
    )
    restored = pickle.loads(pickle.dumps(model))
    for method in ("predict", "predict_parameters"):
        met = f"'mean:{term}' {'levels' if special else 'values'} {shown}"
        with pytest.warns(SeparationWarning, match=met) as caught:
            getattr(restored, method)(X)
        assert len(caught) == 1

    with pytest.raises(SeparationError, match=rf"'mean:{term}': 1 of \d occupied .*{shown!r}"):
        _other_model(term, discrete=discrete, separation="error").fit(X, y, **options)
    y[np.flatnonzero(blank)[0]] = 1.0  # one claim, and the level has an estimate
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        _other_model(term, discrete=discrete).fit(X, y, **options)


@pytest.mark.parametrize("found", ["special", "set"])
def test_draws_keep_a_claimless_special_or_set_at_its_fitted_mean(found):
    """Without holding a zero-only special level or jointly separated cell during predictive sampling, draws overflow and ``posterior_predictive()`` / ``portfolio()`` refuse the entire dataset."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x": rng.choice([*"012", "blank"], 900), "a": "p"}, dtype=object)
    if found == "special":
        steps = OrderedCategorical(order=[*"012"], specials=["blank"], basis=Polynomial(degree=1))
        terms, empty = {"x": steps}, X["x"].eq("blank").to_numpy()
    else:  # "blank" has positive responses only in "q", and "q" occurs only in "blank".
        X.loc[X["x"].eq("blank") & (rng.random(900) < 0.5), "a"] = "q"
        terms = {"x": Categorical(base="0"), "a": Categorical(base="p")}
        empty = (X["x"].eq("blank") & X["a"].eq("p")).to_numpy()
    y = np.where(empty, 0.0, rng.poisson(1.5, 900))
    family = NegativeBinomialLS()
    with pytest.warns(SeparationWarning):
        model = SuperLSS(family, family.mean(terms), family.theta()).fit(X, y)
    with pytest.warns(
        NonEstimablePredictionWarning, match=f"{empty.sum()} rows kept at the fitted"
    ):
        draws = model.posterior_predictive(X, 20)
    assert not draws[:, empty].any() and draws[:, ~empty].mean() == pytest.approx(1.5, rel=0.1)
    with pytest.warns(NonEstimablePredictionWarning):
        book = model.portfolio(X, n_draws=20)
    assert book.held_rows == {"mean": empty.sum()}
    if found == "special":
        effect = model.term_inference("mean", "x", X_train=X)
        assert np.isnan(effect.se).tolist() == list(effect.separated) == [False] * 3 + [True]


@pytest.mark.parametrize("beside", [{}, {"u": Numeric()}], ids=["alone", "beside a slope"])
@pytest.mark.parametrize(
    ("level", "warned"),
    [pytest.param(0.0, False, marks=pytest.mark.pins_behaviour), (1.0, True)],
)
def test_a_value_of_nought_without_an_intercept_has_no_estimate_to_lose(level, warned, beside):
    """Pin that value 0 in an intercept-free predictor is not flagged: no single coefficient moves its rows alone."""
    rng, blank, family = np.random.default_rng(3), np.arange(600) % 30 == 7, NegativeBinomialLS()
    y = np.where(blank, 0, rng.poisson(1.5, 600)).astype(float)
    X = pd.DataFrame({"flag": np.where(blank, level, 1.0 - level), "u": rng.uniform(0, 1, 600)})
    mean = family.mean({"flag": Numeric(), **beside}, intercept=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SuperLSS(family, mean, family.theta()).fit(X, y)
    assert any(w.category is SeparationWarning for w in caught) == warned


@pytest.mark.parametrize("has, none, past", [(1, [2], 0), (2, [1], 5), (2025, [2023, 2024], 2026)])
def test_a_quote_past_the_claims_has_the_law_of_the_last_of_them(has, none, past):
    """In ``SuperLSS``, values past a separated numeric term's single claim-bearing value must clamp to it across predictions, links and CDFs, while separated rows get NaN SEs."""
    rng, gone = np.random.default_rng(5), np.arange(600) % 30 == 7
    y = np.where(gone, 0, rng.poisson(1.5, 600)).astype(float)
    X, family = (
        pd.DataFrame({"code": np.where(gone, rng.choice(none, 600), has)}),
        NegativeBinomialLS(),
    )
    model = SuperLSS(family, family.mean({"code": Numeric()}), family.theta())
    label = " to ".join(map(str, none))
    with pytest.warns(SeparationWarning, match=f"'mean:code' value {label}: 20 rows"):
        model.fit(X, y)
    last, quote = (pd.DataFrame({"code": [code]}) for code in (has, past))
    asked = model.predict, model.predict_link, lambda rows: model.predict_cdf(rows, [1.0])
    for ask in (*asked, lambda rows: model.predict_link(rows, se_fit=True)[1]):
        with pytest.warns(
            UserWarning, match="past the last (value )?with responses off the boundary"
        ):
            there = ask(quote)
        np.testing.assert_array_equal(there, ask(last))
    with pytest.warns(
        SeparationWarning, match=f"'mean:code': 1 {'above' if past > has else 'below'}"
    ):
        model.predict(quote)
    with pytest.warns(UserWarning, match="no finite effect"):
        _, error = model.predict_link(X, se_fit=True)
    np.testing.assert_array_equal(error["mean"].isna(), gone)


@pytest.mark.pins_behaviour
def test_a_model_saved_with_the_values_alone_reads_as_it_did():
    """Control: pins that a ``SuperLSS`` model saved with a legacy tuple separation record still produces summary, predictions and warnings."""
    rng, gone = np.random.default_rng(5), np.arange(600) % 30 == 7
    region = np.where(np.arange(600) % 40 == 3, "none", rng.choice(["a", "b"], 600))
    y = np.where(gone | (region == "none"), 0, rng.poisson(1.5, 600)).astype(float)
    X, family = pd.DataFrame({"flag": gone * 1, "region": region}), NegativeBinomialLS()
    mean = family.mean(term("flag", Numeric()), cat("region", base="none"))
    model = SuperLSS(family, mean, family.theta())
    with pytest.warns(SeparationWarning):
        model.fit(X, y)
    specs = {
        name: spec
        for p in model._model.compiled_predictors
        for name, spec in p.compiled.specs.items()
    }
    specs["flag"]._separated_levels_at_fit = (1,)
    assert "flag" in model.summary(X_train=X).to_string()
    with pytest.warns(SeparationWarning, match="'mean:flag' values 1"):
        assert (model.predict(X)[gone] < 1e-3).all()


def test_a_year_set_by_hand_is_the_users():
    """Hand-editing a separated numeric year in the ``SuperLSS`` editor must clear its clamping and prediction warning."""
    from superglm.editor import EditorSession

    rng, gone = np.random.default_rng(5), np.arange(600) % 30 == 7
    y = np.where(gone, 0, rng.poisson(1.5, 600)).astype(float)
    X, family = pd.DataFrame({"year": np.where(gone, -1, 0)}), NegativeBinomialLS()
    model = SuperLSS(family, family.mean({"year": Numeric()}), family.theta())
    with pytest.warns(SeparationWarning):
        model.fit(X, y)
    session = EditorSession.from_model(model, train_data=(X, y))
    session.set_values("mean:year", [0], [np.log(0.9)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        price = session.to_model().predict(pd.DataFrame({"year": [-1, 0, 1]}))
    assert price / price[1] == pytest.approx([0.9, 1.0, 1 / 0.9])


@pytest.mark.parametrize("whole", [True, False], ids=["no claim", "claims at one age"])
def test_a_level_and_its_own_slope_are_named_once(whole):
    """In ``SuperLSS``, a claim-free level with an interaction slope must be reported once, and a per-level slope separation alone must warn rather than refuse under ``separation='error'``."""
    rng, family = np.random.default_rng(5), NegativeBinomialLS()
    X = pd.DataFrame({"r": rng.choice(list("ABC"), 900), "age": rng.integers(0, 10, 900) * 1.0})
    gone = (X["r"] == "B") & (whole | (X["age"] > 0))
    y = np.where(gone, 0, rng.poisson(1.5, 900)).astype(float)
    slopes = interaction(NumericCategorical("age", "r"))
    mean = family.mean(cat("r", base="A"), term("age", Numeric()), slopes)
    for policy in ("warn",) if whole else ("warn", "error"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            SuperLSS(family, mean, family.theta(), separation=policy).fit(X, y)
        (said,) = (str(w.message) for w in caught if w.category is SeparationWarning)
        (line,) = (line for line in said.splitlines() if line.startswith("  "))
        assert f"'mean:{'r' if whole else 'age:r'}' level 'B': {gone.sum()} rows" in line


def test_a_special_or_a_yes_no_value_with_only_censored_rows_is_disclosed(other_level):
    """Censored separation refuses ordered specials and two-value numeric columns whose rows are all right-censored."""
    term, level, X, _, blank = other_level
    family = LomaxLSS()
    amount = np.random.default_rng(4).pareto(3.0, len(X)) + 0.01
    options = {"censored": blank, "lambdas": {"scale:x#wiggle": 1.0}}
    said = rf"'scale:{term}': 1 of \d occupied .* only right-censored rows: {level!r}"
    with pytest.raises(SeparationError, match=said):
        _other_model(term, parameter="scale", family=family, separation="error").fit(
            X, amount, **options
        )


@pytest.mark.parametrize("shape", ["bridge", "loop"])
def test_levels_that_separate_only_together_are_named_and_have_no_error(shape):
    """In ``SuperLSS``, jointly separated factor levels would otherwise leave unseen combinations with extreme predictions, finite errors, and no warning."""
    pairs = {"AP": 0.3, "BP": 0.0, "BQ": 0.3} | ({"AR": 0.3, "BR": 0.0} if shape == "loop" else {})
    rng = np.random.default_rng(1)
    pair = rng.choice(list(pairs), 3000)
    X = pd.DataFrame({"a": [p[0] for p in pair], "b": [p[1] for p in pair]})
    y = rng.poisson([pairs[p] for p in pair]).astype(float)
    family = NegativeBinomialLS()
    model = SuperLSS(family, family.mean(cat("a", base="A"), cat("b", base="P")), family.theta())
    with pytest.warns(SeparationWarning) as said:
        model.fit(X, y)
    said = "".join(str(w.message) for w in said if w.category is SeparationWarning)
    assert all((f"mean:a[{a}] x b[{b}]" in said) == (pairs[a + b] == 0.0) for a, b in pairs)

    new = pd.DataFrame({"a": list("AABB"), "b": list("PQPQ")})
    with pytest.warns(match="do not determine") as caught:
        model.predict(new)
    assert [w.message.rows.tolist() for w in caught] == [[1, 2]]
    _, error = model.predict_link(new, se_fit=True)
    np.testing.assert_array_equal(np.isnan(error["mean"]), [False, True, True, False])


@pytest.mark.parametrize("intercept", [True, False])
def test_a_zero_only_level_of_an_unshrunk_effect_is_disclosed(intercept):
    """An all-zero level of an unshrunk ``RandomEffect`` in ``SuperLSS`` would go unwarned at fit and predict time instead of being named like ``cat()``."""
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"lev": rng.choice(list("ABCD"), 1200)})
    y = np.where(X.lev == "C", 0, rng.poisson(1.5, 1200)).astype(float)
    off = random_effect("lev", lambda_policy=LambdaPolicy.off())
    model = _model(off, intercept=intercept)
    with pytest.warns(SeparationWarning, match="'mean:lev' level 'C'"):
        model.fit(X, y)
    with pytest.warns(SeparationWarning, match="'mean:lev' levels C"):
        mean = model.predict(X)
    seen = pd.Series(y).groupby(X.lev).mean().drop("C")  # A saturated factor fits group means.
    fitted = pd.Series(mean).groupby(X.lev).mean().drop("C")
    np.testing.assert_allclose(fitted, seen, rtol=1e-5)


@pytest.mark.parametrize("family", [PoissonLS, NegativeBinomialLS, ZIP])
def test_a_level_without_an_event_leaves_the_smoothing_alone(family):
    """A user fitting ``PoissonLS``, ``NegativeBinomialLS`` or ``ZIP`` with an all-zero factor level would get a distorted smooth curve, a drifting LAML criterion (falling by 1/2 as the log mean drops by about 1 per coefficient fit) or wrong factor degrees of freedom (including 0 on ``ZIP``) if zero-count rows disturbed the search or miscounted rank.

    With two factors sharing the same all-zero rows, the criterion and smooth EDF match the fit
    without those rows, and the shared level adds 1 degree of freedom once.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {name: rng.choice(list("abc"), 2000) for name in "gh"} | {"x": rng.random(2000)}
    )
    y = rng.poisson(np.exp(-0.5 + np.sin(5.0 * X["x"]))).astype(float)
    none = (rng.random(2000) < 0.04) & X["x"].between(0.01, 0.99)
    X.loc[none, ["g", "h"]] = "missing"
    y[none] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        whole, rest = (
            SuperLSS(family(), mean=[s("x", k=8), cat("g"), cat("h")]).fit_reml(X[rows], y[rows])
            for rows in (none | True, ~none)
        )
    ends = [model._require_fitted().smoothing.objective for model in (whole, rest)]
    assert ends[0] == pytest.approx(ends[1], abs=2e-3)
    edf = [model.result_.term_edf for model in (whole, rest)]
    assert edf[0]["mean:x"] == pytest.approx(edf[1]["mean:x"], abs=1e-3)
    levels = [own["mean:g"] + own["mean:h"] for own in edf]
    np.testing.assert_allclose(levels, [5.0, 4.0], rtol=1e-6)


def _towns(book):
    """Return 1,600 counts with three populated levels in ``g`` and ``h`` and 100 trailing all-zero rows in ``none``, split across two nested or crossed levels."""
    rng = np.random.default_rng(744)
    g, h = rng.choice(list("abc"), (2, 1600)).astype(object)
    empty, last = np.arange(1600) >= 1500, np.arange(1600) >= 1550
    y = np.where(empty, 0, rng.poisson(np.exp(0.3 + 0.3 * (g == "a") - 0.2 * (h == "b"))))
    g[empty] = "none"
    h[empty] = np.where(last[empty], "north", "south") if book != "crossed" else "none"
    frame = pd.DataFrame({"g": g, "h": h})
    if book == "crossed":
        frame["t"] = np.where(last, "late", np.where(empty, "early", "before"))
    return frame, y.astype(float)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("family", [PoissonLS, NegativeBinomialLS])
@pytest.mark.parametrize("book", ["nested", "reference", "crossed"])
def test_levels_without_an_event_cost_what_they_add_to_the_rank(book, family):
    """Pins effective degrees of freedom for shared all-zero factor levels.

    With nested or crossed factors that share all-zero levels, the terms' effective degrees of
    freedom stay whole numbers and, with the intercept, add up to the rank of the design. This
    holds for ``PoissonLS`` and ``NegativeBinomialLS`` in any reference coding: two all-zero
    sub-levels inside an all-zero group add two, not three.
    """
    X, y = _towns(book)
    terms = [cat(name) for name in X]
    if book == "reference":
        terms[0] = cat("g", base="none")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        edf = SuperLSS(family(), mean=terms).fit(X, y).result_.term_edf
    own = np.array([edf[f"mean:{name}"] for name in X])
    rank = np.linalg.matrix_rank(pd.get_dummies(X, dtype=float).to_numpy())
    assert 1.0 + own.sum() == pytest.approx(rank, abs=1e-6)
    np.testing.assert_allclose(own, np.round(own), atol=1e-6)


@pytest.mark.parametrize("base", [PoissonLS, GammaLS])
def test_a_level_without_a_positive_costs_a_hurdle_s_zero_part_alone(base):
    """A user fitting a ``Hurdle`` model with an all-zero factor level would pay 1 spurious degree of freedom in the positive-value predictor (and 2 in AIC) if zero-only rows were counted outside the zero part.

    Checks that the all-zero level contributes 0 EDF to the positive-value mean predictor and 1 EDF
    to the zero predictor for both ``PoissonLS`` and ``GammaLS`` bases.
    """
    rng = np.random.default_rng(433)
    g = np.repeat(["a", "b", "none"], [700, 600, 80])
    y = rng.poisson(np.exp(0.6 + 0.25 * (g == "a"))).astype(float)
    y[(g == "none") | (rng.random(len(g)) < 0.3)] = 0.0
    y = y if base is PoissonLS else y * rng.uniform(0.5, 1.5, len(y))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        model = SuperLSS(Hurdle(base()), mean=[cat("g")], zero=[cat("g")])
        edf = model.fit(pd.DataFrame({"g": g}), y).result_.term_edf
    assert (edf["mean:g"], edf["zero:g"]) == pytest.approx((1.0, 2.0), abs=1e-6)


@pytest.mark.parametrize("base", ["a", "full"])
@pytest.mark.parametrize("law", [Hurdle(PoissonLS()), Hurdle(GammaLS(), "base")], ids=["n", "y"])
def test_a_level_without_a_zero_has_no_estimate_in_a_zero_part_of_its_own(law, base):
    """Pin separation handling for a never-zero level in a hurdle's standalone zero part.

    Under either base level, the level must warn as ``no response 0``, raise under
    ``separation="error"``, withhold its ``zero`` standard error while keeping ``mean`` errors,
    and match the fit without it on other levels; without this, it gets a solver-dependent
    estimate and standard error.
    """
    rng = np.random.default_rng(7)
    g = np.repeat(["a", "b", "full"], [500, 400, 90])
    y = np.where((g != "full") & (rng.random(len(g)) < 0.4), 0.0, 1.0 + rng.poisson(1.5, len(g)))
    y = y if law.base == PoissonLS() else y * rng.uniform(0.5, 1.5, len(y))
    frame, kept = pd.DataFrame({"g": g}), g != "full"

    def fitted(rows, base, **given):
        terms = {parameter.name: [cat("g", base=base)] for parameter in law.parameters}
        return SuperLSS(law, **terms, **given).fit(frame[rows], y[rows])

    with pytest.warns(SeparationWarning, match="'zero:g' level 'full': 90 rows, no response 0"):
        model = fitted(slice(None), base)
    new = pd.DataFrame({"g": ["a", "b", "full"]})
    with pytest.warns(NonEstimablePredictionWarning, match="1 row"):
        eta, error = model.predict_link(new, se_fit=True)
    assert np.isnan(error["zero"]).tolist() == [False, False, True]
    assert error["mean"].max() < 0.1
    for got, own in zip((eta, error), fitted(kept, "a").predict_link(new[:2], se_fit=True)):
        np.testing.assert_allclose(got[:2], own, rtol=1e-5)
    with pytest.raises(SeparationError, match="no response 0: 'full'"):
        fitted(slice(None), base, separation="error")


@pytest.mark.parametrize(
    ("link", "amounts", "base", "ordered"),
    [
        ("logit", "a level", "a", False),
        ("logit", "the same curves", "c", False),
        ("cloglog", "a level", "c", True),
        ("cloglog", "the same curves", "a", True),
    ],
)
def test_a_zero_part_of_its_own_follows_a_level_without_or_with_zeros_alone(
    link, amounts, base, ordered
):
    """Pin a hurdle zero-part curve over an all-zero or never-zero range, including the base level.

    Checks both links, numeric and ordered spline axes, and a companion ``mean`` curve whose
    all-zero rows stay in the fit, with the range named in the warning and ``summary()``;
    without this, holding the curve or dropping those rows distorts ``zero`` predictions or
    omits the disclosure.
    """
    rng, family = np.random.default_rng(101), Hurdle(PoissonLS())
    X = pd.DataFrame({"age": rng.uniform(20, 80, 900), "g": np.repeat(["a", "b", "c"], 300)})
    counts, past = 1.0 + rng.poisson(2.0, 900), (X.g == "c") & (X.age > 45)
    healthy, near = np.where(rng.random(900) < 0.5, 0.0, counts), (X.g == "c") & (X.age < 40)
    age, g = s("age", k=10), cat("g", base=base)
    if ordered:
        X["age"] = (X.age // 3 * 3).astype(int).astype(str)
        bands = OrderedCategorical(order=sorted(X.age.unique()), basis=Spline(kind="ps", k=10))
        age = term("age", bands)
    curves = [age, g, interaction(SplineCategorical("age", "g"))]
    mean = family.mean(*(curves if amounts == "the same curves" else [cat("g")]))
    told = r"'zero:age:g', level 'c'.*: age \S+ to '?7\S+ \(\d+ rows, .*, {}\): driven to odds"
    for y, right, said in ((0.0, 1.0, "every response 0"), (counts, 0.0, "no response 0")):
        with pytest.warns(SeparationWarning, match=told.format(said)):
            model = SuperLSS(family, mean, family.zero(*curves, link=link)).fit_reml(
                X, np.where(past, y, healthy)
            )
        chance = model.predict_parameters(X)["zero"]
        assert abs(chance[past].mean() - right) < 0.05 and abs(chance[near].mean() - 0.5) < 0.15
        assert model.summary()["note"].str.contains(rf"age .*{said}\): driven to odds").sum() == 1


def test_a_cloglog_zero_part_names_the_range_a_yes_no_model_names():
    """Pin that a never-zero range is named on the cloglog link as a binomial ``SuperGLM`` names it.

    Both read the curve on its odds; read on ``-log(P(0))``, a chance of a zero of 1e-30 was not
    named at all.
    """
    rng, family = np.random.default_rng(101), Hurdle(PoissonLS())
    X = pd.DataFrame({"age": rng.uniform(20, 80, 2000), "g": rng.choice(list("abcde"), 2000)})
    counts = 1.0 + rng.poisson(2.0, 2000)
    y = np.where((rng.random(2000) < 0.05) & ~((X.g == "e") & (X.age > 45)), 0.0, counts)
    age, g = s("age", k=10), cat("g", base="a")
    curves = [age, g, interaction(age, g)]
    zero = family.zero(*curves, link="cloglog")
    found = []
    for model, response in (
        (SuperLSS(family, family.mean(), zero), y),
        (SuperGLM(family="binomial", link="cloglog", terms=curves), (y > 0.0).astype(float)),
    ):
        with pytest.warns(SeparationWarning, match="driven to odds") as said:
            model.fit_reml(X, response)
        found += [re.findall(r"level 'e': age (\S+) to (\S+) \((\d+) rows", str(said[0].message))]
    assert len(found[0]) == 1 and found[0] == found[1]


def test_an_offset_check_of_a_zero_part_reads_whether_a_response_is_above_0():
    """Pin that ``offset_check`` on a standalone zero part tests separation on ``y > 0``.

    When the offset separates zeros from positive amounts below 1, both slope and standard error
    must be ``NaN``; without scanning ``y > 0``, separation is missed and a huge slope is fitted.
    """
    rng, family = np.random.default_rng(11), Hurdle(GammaLS(), "base")
    X = pd.DataFrame({"o": rng.normal(size=300)})
    y = np.where(X.o > 0.0, 0.0, rng.uniform(0.1, 0.8, 300))
    model = SuperLSS(family, family.mean(), family.scale(), family.zero(offset="o"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = model.fit(X, y).offset_check(X, y, parameter="zero")
    assert np.isnan([check.slope, check.slope_se]).all()


@pytest.mark.parametrize("by_size", [False, True])
def test_a_zero_only_level_of_an_unshrunk_effect_is_held_in_draws(by_size):
    """An all-zero level of an unshrunk ``RandomEffect`` in ``SuperLSS`` would produce exploding mean intervals (around 1e159) and make ``portfolio()`` fail instead of being held like ``cat()``.

    With ``by_size=True``, the unshrunk effect sits in the negative binomial size predictor where
    the all-zero level has no finite estimate; only that level's size standard error is blank in
    either coding, while every other level matches ``cat()``.
    """
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"lev": np.repeat(list("ABCDE"), 200)})
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + np.repeat([1.0, 2.0, 0.0, 4.0, 5.0], 200)))
    new, read = X.iloc[::200], []
    for term_ in (cat("lev"), random_effect("lev", lambda_policy=LambdaPolicy.off())):
        family = NegativeBinomialLS() if by_size else PoissonLS()
        size = [family.theta(term_)] if by_size else []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperLSS(family, family.mean(cat("lev") if by_size else term_), *size).fit(
                X, y.astype(float)
            )
            ends = model.mean_interval(new).to_numpy()
            error = model.predict_link(new, se_fit=True)[1].to_numpy()
            book = model.portfolio(new, n_draws=20_000, seed=5)
        assert model.result_.converged
        assert book.total_mean == pytest.approx(model.predict(new).sum(), rel=0.03)
        read.append((ends, error, book.held_rows))
    factor, effect = read
    assert effect[2] == factor[2] == ({"mean": 1, "theta": 1} if by_size else {"mean": 1})
    np.testing.assert_array_equal(np.isnan(effect[1]), np.isnan(factor[1]))
    assert np.isnan(effect[0][2, 1:]).all() and np.isfinite(effect[0][[0, 1, 3, 4]]).all()
    np.testing.assert_allclose(effect[0], factor[0], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(effect[1], factor[1], rtol=1e-3)


def test_a_level_of_an_unshrunk_effect_with_only_censored_rows_is_disclosed():
    """A right-censored-only level of an unshrunk ``RandomEffect`` in ``SuperLSS`` would escape ``separation='error'`` instead of raising like ``cat()``."""
    rng, family = np.random.default_rng(4), LomaxLSS()
    X = pd.DataFrame({"lev": rng.choice(list("ABCD"), 1200)})
    off = random_effect("lev", lambda_policy=LambdaPolicy.off())
    model = SuperLSS(family, scale=[off], shape=[], separation="error")
    with pytest.raises(SeparationError, match="'scale:lev': 1 of 4 .*right-censored rows: 'C'"):
        model.fit(X, rng.pareto(3.0, 1200) + 0.01, censored=X.lev == "C")
