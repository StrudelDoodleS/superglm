"""Reported main curves and intercepts beside thin ``sz`` levels match unseen-level predictions.

If these tests fail, reported main curves, summary intercepts, standard errors or
editor views disagree with what ``predict()`` produces for an unseen level.
"""

from __future__ import annotations

import functools
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    Constraint,
    FactorSmooth,
    GammaLS,
    OrderedCategorical,
    Piecewise,
    Polynomial,
    PolynomialRange,
    RandomEffect,
    Spline,
    SuperGLM,
    SuperLSS,
    interaction,
    s,
    term,
)
from superglm.editor import EditorSession, edit
from superglm.editor.cv import fold_log_curves
from superglm.editor.interaction_view import interaction_views
from superglm.model.state_ops import unscaled_covariance
from superglm.plotting.comparison import _build_term_comparison_data
from superglm.solvers import rank

KINDS = ("SuperGLM", "SuperLSS")

# Keep thin sz level lines free in SuperGLM so these tests exercise population-curve reporting.
pytestmark = pytest.mark.usefixtures("amounts_keep_every_curve")


def _book():
    """Build an eight-level Gamma dataset where the first two levels have one row each."""
    rng = np.random.default_rng(4)
    g = rng.integers(0, 8, 900)
    for level in (0, 1):
        g[np.flatnonzero(g == level)[1:]] = 7
    x = rng.gamma(4.0, 0.1, 900).clip(0.0, 1.0)
    slope = rng.normal(0.0, 0.4, 8)
    y = rng.gamma(4.0, np.exp(1.0 + np.sin(4.0 * x) + slope[g] * (x - 0.2)) / 4.0)
    return pd.DataFrame({"x": x, "g": [f"g{i}" for i in g]}), y, rng.uniform(0.5, 2.0, 900)


def _fit(kind, main=None, *also, rows=None, weighted=False, intercept=True, **options):
    X, y, weights = _book()
    X = X if rows is None else rows(X)
    main = s("x", kind="ps", k=8) if main is None else main
    terms = [main, interaction(FactorSmooth("x", group="g", basis="sz", k=6)), *also]
    if kind == "SuperGLM":
        model = SuperGLM(family="gamma", terms=terms, **options)
    else:
        family = GammaLS()
        mean = family.mean(*terms, intercept=intercept)
        model = SuperLSS(family, mean, family.scale(), **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the fit names the thin levels
        return model.fit_reml(X, y, sample_weight=weights if weighted else None)


@functools.cache
def _shared(kind, every=False, main=None, **options):
    """Shared read-only fit; ``every`` separates the cache key when ``every_sz_level_has_a_curve`` is active."""
    if main is not None:
        return _tenths(LEVELLED[LEVELLED_IDS.index(main)])
    return _fit(kind, **options)


def _shown(model):
    """Return ``(grid, effect, se, upper_simultaneous)`` for the reported ``x`` curve."""
    if isinstance(model, SuperLSS):
        curve = model.term_inference("mean", "x")
        return curve.x, curve.effect, curve.se, curve.upper_simultaneous
    curve = model.term_inference("x", simultaneous=True)
    return curve.x, curve.log_relativity, curve.se_log_relativity, curve.ci_upper_simultaneous


def _intercept(model):
    """Return ``(estimate, se)`` for the summary's reported intercept."""
    if isinstance(model, SuperLSS):
        row = model.summary().iloc[0]
        assert (row["parameter"], row["term"]) == ("mean", "(intercept)")
        return row["estimate"], row["se"]
    summary = model.summary()
    row = summary._coef_rows[0]
    assert summary["intercept"] == row.coef
    return row.coef, row.se


def _predicted(model, x):
    """Return the predicted log mean at ``x`` for a level unseen at fit time."""
    return np.log(np.asarray(model.predict(pd.DataFrame({"x": np.asarray(x), "g": "unseen"}))))


FLAT = Spline(kind="cr", k=8, polynomial_ranges=[PolynomialRange(0.42, 0.82, 0)])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "case",
    [
        {},
        {"weighted": True},
        {"discrete": True},
        {"main": s("x", kind="cr", k=8)},
        {"main": s("x", kind="ps", k=8, select=True)},
        {"main": s("x", kind="ps", k=8, boundary=(-0.5, 1.5))},
        {"main": s("x", kind="ps", k=8, boundary=(0.05, 0.6))},
        {"main": term("x", FLAT)},
        {"main": s("x", kind="ps", k=8).jump(at=0.3).jump(at=0.32).kink(at=0.5)},
    ],
    ids=["ps", "weighted", "binned", "cr", "select", "boundary", "narrow", "flat", "points"],
)
def test_the_curve_and_the_intercept_shown_are_what_is_predicted(kind, case) -> None:
    """Reported main curve and summary intercept sum to the unseen-level prediction, with finite errors.

    The curve averages zero over training rows and carries finite standard errors
    and simultaneous bands; otherwise ``SuperLSS`` curves drift wildly (up to 274
    log units here) and ``SuperGLM`` intercepts absorb an arbitrary shift with blank errors.
    """
    model = _fit(kind, **case) if case else _shared(kind)
    x, curve, se, upper = _shown(model)
    intercept, intercept_se = _intercept(model)
    train = _book()[0]["x"]
    # A stated boundary draws the curve past the data.
    inside = (x >= train.min()) & (x <= train.max())
    predicted = _predicted(model, x[inside])
    np.testing.assert_allclose(intercept + curve[inside], predicted, rtol=0, atol=1e-7)
    assert intercept == pytest.approx(np.mean(_predicted(model, train)), abs=1e-7)
    assert np.all((se[inside] > 0.0) & (se[inside] < 0.5)) and 0.0 < intercept_se < 0.1
    upper = upper if kind == "SuperLSS" else np.log(upper)
    band = ((upper - curve) / se)[inside]  # Simultaneous critical multiplier (vs 1.96 pointwise).
    assert np.all((band > 2.3) & (band < 3.5))


@pytest.mark.pins_behaviour
@pytest.mark.usefixtures("every_sz_level_has_a_curve")
@pytest.mark.parametrize(
    "main",
    ["x", term("x", Polynomial(2)), term("x", Piecewise([0.3, 0.6]))],
    ids=["line", "polynomial", "corners"],
)
def test_superlss_shows_a_main_term_without_a_spline_as_it_predicts(main) -> None:
    """Pin that non-spline main terms in SuperLSS (Numeric, Polynomial, Piecewise) match unseen-level predictions.

    A ``Numeric`` line stays centred at the column median and blanks its raw
    summary coefficient because the reported slope differs from the raw one.
    """
    model = _fit("SuperLSS", main)
    x, curve, se, _ = _shown(model)
    intercept, intercept_se = _intercept(model)
    predicted, median = _predicted(model, x), np.median(_book()[0]["x"])
    slope = np.polyfit(x, predicted, 1)[0] if main == "x" else 0.0
    np.testing.assert_allclose(intercept + curve + slope * median, predicted, rtol=0, atol=1e-7)
    assert np.all((se > 0.0) & (se < 0.5)) and 0.0 < intercept_se < 0.1
    if main == "x":
        assert np.interp(median, x, curve) == pytest.approx(0.0, abs=1e-7)
        # Raw coefficient is not the reported slope (-0.793 vs -1.027 here).
        assert np.isnan(model.summary()["estimate"][1])


TENTHS = [round(0.1 * i, 1) for i in range(11)]
ORDERED = OrderedCategorical(order=TENTHS, basis=Spline(k=6))


LEVELLED, LEVELLED_IDS = [Categorical(), ORDERED, RandomEffect()], ["factor", "ordered", "random"]


def _tenths(main):
    """Fit ``main`` on ``x`` in tenths beside its ``sz`` smooth."""
    return _fit("SuperLSS", term("x", main), rows=lambda X: X.round({"x": 1}))


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("main", LEVELLED_IDS)
def test_superlss_keeps_the_report_of_a_main_term_with_levels(main) -> None:
    """Pin that discrete main terms keep their own coefficient tables and tests beside thin ``sz`` levels."""
    model = _shared("SuperLSS", main=main)
    fitted, table = model._require_fitted(), model.term_inference("mean", "x")
    own = fitted.coefficients[fitted.layout.term_slices["mean:x"]]
    spec = fitted.compiled_predictors[0].compiled.specs["x"]
    rows = spec.transform(np.array(TENTHS)) @ own
    np.testing.assert_allclose(table.effect - table.effect[0], rows - rows[0], atol=1e-12)
    assert model.term_test("mean", "x").p_value < 1e-6


@pytest.mark.parametrize("main", LEVELLED_IDS)
def test_the_intercept_beside_a_main_term_with_levels_is_the_one_of_its_parts(main) -> None:
    """Calling ``term_contributions(reference=None)`` beside an ``sz`` smooth on a discrete main term would raise or disagree with the summary intercept."""
    model, rows = _shared("SuperLSS", main=main), _book()[0].round({"x": 1}).iloc[:5]
    parts = model.term_contributions(rows, reference=None)["mean"]
    np.testing.assert_allclose(parts["Intercept"], _intercept(model)[0], rtol=1e-12)
    np.testing.assert_allclose(parts.sum(axis=1), model.predict_link(rows)["mean"])


def _covariance(model):
    """Return the coefficient covariance and slices for the intercept, ``x`` and ``sz`` term."""
    if isinstance(model, SuperLSS):
        fitted = model._require_fitted()
        blocks, place = fitted.layout.term_slices, fitted.layout.predictor("mean").intercept_index
        specs = fitted.compiled_predictors[0].compiled
        columns = (place, blocks["mean:x"], blocks["mean:x:g:sz"])
        return fitted.inference.covariance, columns, specs.specs, specs.interaction_specs
    inference = model._fit_inference_info
    groups = {g.feature_name: g for g in inference["active_groups"]}
    blocks = [slice(1 + groups[name].start, 1 + groups[name].end) for name in ("x", "x:g:sz")]
    covariance = model.result.phi * np.asarray(unscaled_covariance(model))
    return covariance, (0, *blocks), model._specs, model._interaction_specs


@pytest.mark.pins_behaviour
@pytest.mark.usefixtures("every_sz_level_has_a_curve")
@pytest.mark.parametrize("kind", KINDS)
def test_the_errors_are_those_of_the_curve_and_the_intercept_shown(kind) -> None:
    """Pin that reported curve and intercept standard errors match ``sqrt(g' V g)`` for their reported contrasts."""
    model = _shared(kind, every=True, **({"direct_solve": "gram"} if kind == "SuperGLM" else {}))
    covariance, (place, own, smooth), specs, interactions = _covariance(model)

    def rows(x):
        contrast = np.zeros((len(x), len(covariance)))
        contrast[:, own] = specs["x"].transform(np.asarray(x))
        basis = interactions["x:g:sz"].marginal_basis(np.asarray(x))
        contrast[:, smooth] = basis @ interactions["x:g:sz"]._population_contrast()
        return contrast

    x, _, se, _ = _shown(model)
    level = rows(_book()[0]["x"]).mean(axis=0)
    curve = rows(x) - level
    expected = np.sqrt(np.einsum("ij,jk,ik->i", curve, covariance, curve))
    np.testing.assert_allclose(se, expected, rtol=1e-5)
    level[place] = 1.0
    assert _intercept(model)[1] == pytest.approx(np.sqrt(level @ covariance @ level), rel=1e-5)


@pytest.mark.pins_behaviour
@pytest.mark.usefixtures("every_sz_level_has_a_curve")
def test_superlss_leaves_blank_what_nothing_determines() -> None:
    """Pin that SuperLSS blanks curve errors beside a collinear line and blanks the intercept error beside a level indicator."""
    twin, one = (lambda X: X.assign(z=X["x"])), (lambda X: X.assign(z=1.0 * (X["g"] == "g3")))
    assert np.isnan(_shown(_fit("SuperLSS", None, "z", rows=twin))[2]).all()
    indicator = _fit("SuperLSS", None, "z", rows=one)
    assert np.isnan(_intercept(indicator)[1]) and np.all(_shown(indicator)[2] > 0.0)


@pytest.mark.pins_behaviour
def test_a_robust_covariance_shows_the_errors_of_the_curve() -> None:
    """Pin that a main curve keeps finite standard errors under a robust covariance
    whose estimability mask hides coefficients of the two one-row levels' own curves."""
    model = _shared("SuperGLM")
    robust = model.sandwich_covariance()
    assert not robust.coefficient_estimable.all()
    frame = model.relativities(with_se=True, covariance=robust)["x"]
    for shown in (frame, model.term_inference("x", covariance=robust)):
        assert np.all((shown.se_log_relativity > 0.0) & (shown.se_log_relativity < 0.5))


def test_a_report_beside_thin_levels_decomposes_no_null_space(monkeypatch) -> None:
    """Thin-level reports skip full null-space decompositions when no null direction escapes the block.

    At 1,000 levels, avoiding those decompositions cut report memory from 217 MB to 39 MB.
    """
    model = _shared("SuperGLM")
    monkeypatch.setattr(rank, "_null_directions_decompose", None)
    assert np.all(_shown(model)[2] > 0.0)


class _Held:
    """Linear covariance operator adding a ``1e12`` variance along ``trade`` without forming a dense matrix."""

    def __init__(self, covariance, trade):
        self.covariance, self.trade, self.shape = covariance, trade, covariance.shape

    def __matmul__(self, contrasts):
        held = np.multiply.outer(self.trade, self.trade @ contrasts)
        return self.covariance @ contrasts + 1e12 * held

    solve = __matmul__

    def __getitem__(self, index):
        return (self.covariance + 1e12 * np.outer(self.trade, self.trade))[index]


@pytest.mark.pins_behaviour
@pytest.mark.usefixtures("every_sz_level_has_a_curve")
@pytest.mark.parametrize("kind", KINDS)
def test_what_the_curve_and_the_levels_trade_does_not_blur_the_errors(kind, monkeypatch) -> None:
    """Pin that large variance along a traded constant/slope direction does not corrupt reported curve standard errors.

    If this fails, a near-separated thin level with huge variance along that
    direction contaminates the reported main curve's standard errors through rounding.
    """
    from superglm.distributional import terms
    from superglm.inference._term_covariance import feature_se_from_cov

    model = _shared(kind, every=True, **({"direct_solve": "gram"} if kind == "SuperGLM" else {}))
    covariance, (place, own, smooth), specs, interactions = _covariance(model)
    covariance, train, term = np.asarray(covariance), _book()[0]["x"], interactions["x:g:sz"]
    x = np.linspace(train.min(), train.max(), 100)
    line = x - train.mean()
    level = np.linalg.lstsq(term.marginal_basis(x), 1.0 + line, rcond=None)[0]
    trade = np.zeros(len(covariance))
    trade[place] = -1.0
    trade[own] = -np.linalg.lstsq(specs["x"].transform(x), line, rcond=None)[0]
    trade[smooth] = np.linalg.lstsq(term._population_contrast(), level, rcond=None)[0]

    def errors(matrix):
        if kind == "SuperLSS":
            monkeypatch.setattr(
                terms, "_resolved_posterior_covariance", lambda *_: (matrix, "fixed")
            )
            return model.term_inference("mean", "x", simultaneous=False).se
        active = model._fit_inference_info["active_groups"]
        fitted = (model.result, model._groups, specs, interactions)
        return feature_se_from_cov("x", matrix, active, *fitted)

    if kind == "SuperGLM":
        covariance, trade = covariance[1:, 1:], trade[1:]
    np.testing.assert_allclose(errors(_Held(covariance, trade)), errors(covariance), rtol=1e-7)


@pytest.mark.pins_behaviour
@pytest.mark.usefixtures("every_sz_level_has_a_curve")
def test_the_curve_shown_has_no_test_and_its_row_says_why() -> None:
    """Pin that SuperLSS withholds the whole-term test on a population-shifted main curve and prints ``POPULATION_NOTE``."""
    from superglm.distributional import terms

    model = _shared("SuperLSS", every=True)
    test = model.term_test("mean", "x")
    assert np.isnan([test.statistic, test.rank, test.p_value]).all() and test.edf > 1.0
    row = model.summary().set_index(["parameter", "term"]).loc[("mean", "x")]
    assert np.isnan(row["p_value"]) and test.note == terms.POPULATION_NOTE == row["note"]


@pytest.mark.pins_behaviour
def test_a_level_without_rows_beside_selected_lines_leaves_the_test() -> None:
    """Pin that an ``sz`` term with ``select=True`` and an absent level keeps the main curve's whole-term test."""
    X, y, _ = _book()
    kept = ~X["g"].isin(["g0", "g1"])
    levels = pd.Categorical(X["g"][kept], [f"g{i}" for i in range(2, 9)])
    curves = interaction(FactorSmooth("x", group="g", basis="sz", k=6, select=True))
    family = GammaLS()
    model = SuperLSS(family, family.mean(s("x", kind="ps", k=8), curves), family.scale())
    test = model.fit_reml(X[kept].assign(g=levels), y[kept]).term_test("mean", "x")
    assert test.p_value < 1e-30 and test.note == ""


def test_a_mean_without_an_intercept_shows_the_prediction_itself() -> None:
    """When a SuperLSS predictor has no intercept, the reported main curve retains the constant level."""
    model = _fit("SuperLSS", intercept=False)
    x, curve, _, _ = _shown(model)
    np.testing.assert_allclose(curve, _predicted(model, x), rtol=0, atol=1e-7)


@pytest.mark.parametrize(
    ("kind", "main"), [(KINDS[0], None), (KINDS[1], None), (KINDS[1], "x")], ids=[*KINDS, "line"]
)
def test_an_edit_starts_from_the_curve_shown_and_moves_predictions_by_itself(kind, main) -> None:
    """Shifting the reported main curve by 0.1 in the editor raises predictions and summary intercept by 0.1."""
    model = _shared(kind) if main is None else _fit(kind, main)
    X, y, _ = _book()
    session = edit(model, train_data=(X, y, None, None))
    shown = session.terms["x" if kind == "SuperGLM" else "mean:x"]
    level = (
        np.mean(_predicted(model, X["x"])) if main is None else _predicted(model, X[["x"]].median())
    )
    curve = _predicted(model, shown.x) - level
    np.testing.assert_allclose(shown.original_log_effect, curve, rtol=0, atol=1e-7)
    shown.edited_log_effect = shown.original_log_effect + 0.1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        edited = session.to_model()
        moved = np.log(np.asarray(edited.predict(X)) / np.asarray(model.predict(X)))
        raised = _intercept(edited)[0] - _intercept(model)[0]
    np.testing.assert_allclose(np.append(moved, raised), 0.1, rtol=0, atol=1e-7)


@pytest.mark.parametrize("kind", KINDS)
def test_the_other_readers_of_the_curve_agree_with_it(kind) -> None:
    """Fold curves, editor interaction views, ``term_importance`` and term comparisons match the reported curve."""
    model, (X, y, _) = _shared(kind), _book()
    session = edit(model, train_data=(X, y, None, None))
    name = "x" if kind == "SuperGLM" else "mean:x"
    shown, intercept = session.terms[name], _intercept(model)[0]
    fold = fold_log_curves(model, session.terms)[name] - shown.original_log_effect
    np.testing.assert_allclose(fold, fold[0], rtol=0, atol=1e-7)
    (view,) = interaction_views(session).values()
    rows = pd.DataFrame({"x": np.tile(view["x"], 8), "g": np.repeat(view["bands"], len(shown.x))})
    levels = np.log(np.concatenate(view["series"])) + np.tile(shown.original_log_effect, 8)
    np.testing.assert_allclose(intercept + levels, np.log(model.predict(rows)), rtol=0, atol=1e-7)
    if kind == "SuperLSS":
        return  # term_importance and term comparison below are SuperGLM-only.
    main = _predicted(model, X["x"])
    spread = np.std([main, np.log(model.predict(X)) - main], axis=1)
    np.testing.assert_allclose(model.term_importance(X)["sd_eta"], spread, rtol=1e-6)
    (drawn,) = _build_term_comparison_data(models={"fit": model}, terms="x", X=X)["terms"]
    curve, predicted = drawn["series"]["fit"]["link"], _predicted(model, drawn["domain"]["x"])
    np.testing.assert_allclose(intercept + curve, predicted, rtol=0, atol=1e-7)


def test_a_session_saved_by_an_older_release_loads_with_its_edits(tmp_path) -> None:
    """Editor sessions saved with an older constant shift (35.3 here) load and undo cleanly, while shape mismatches fail."""
    model, path = _shared("SuperGLM"), tmp_path / "session.json"
    session = edit(model, train_data=(*_book()[:2], None, None))
    session.select_indices("x", [3, 4])
    session.shift("x", 0.2)
    session.save(path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    (curve,), (record,) = saved["terms"], saved["history"]
    for part in (curve, record):
        for name in {"original_log_effect", "edited_log_effect", "before", "after"} & set(part):
            part[name] = [value - 35.3 for value in part[name]]
    path.write_text(json.dumps(saved), encoding="utf-8")
    shown, loaded = session.terms["x"], EditorSession.load(path, model=model)
    after = loaded.terms["x"].edited_log_effect
    np.testing.assert_allclose(after, shown.edited_log_effect, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(loaded.terms["x"].ci_lower_log_effect, shown.ci_lower_log_effect)
    loaded.undo()
    before = loaded.terms["x"].edited_log_effect
    np.testing.assert_allclose(before, shown.original_log_effect, rtol=0, atol=1e-10)

    curve["original_log_effect"][0] += 1e-6
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the fitted model"):
        EditorSession.load(path, model=model)


def test_a_band_is_cut_where_the_curve_shown_moves_and_the_main_effect_alone_is_flat() -> None:
    """Two unseen-level predictions falling in one rating band of the reported curve would differ by about 2.5x if banding checked only the raw main effect.

    The monotone main effect cannot capture the downward trend, which sits in the ``sz``
    population share; opposite level waves outside the sparse middle keep the individual
    level curves from splitting bands there.
    """
    rng, ends = np.random.default_rng(4), np.linspace(0.0, 3.0, 400)
    x = np.r_[5.0, ends, np.linspace(3.2, 6.8, 16), ends + 7.0]
    g = np.r_[0, 1 + np.arange(len(x) - 1) % 2]
    wave = 1.0 - np.cos(2.0 * np.pi * np.where(x < 3.0, x, np.maximum(x - 7.0, 0.0)) / 1.5)
    y = np.exp(2.0 - 0.3 * x + np.where(g == 1, 1.0, -1.0) * wave) * rng.gamma(200, 1 / 200, len(x))
    X = pd.DataFrame({"x": x, "g": [f"g{i}" for i in g]})
    main = s("x", k=6, constraint=Constraint.fit.increasing)
    terms = [main, interaction(FactorSmooth("x", group="g", basis="sz", k=20))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Expected for a one-row level and a 5-step REML cap.
        model = SuperGLM(family="gamma", discrete=True, terms=terms).fit_reml(X, y, max_reml_iter=5)
    table = model.discretization_impact(X, y, n_bins=40, features=["x"]).tables["x"]
    at = np.linspace(0.0, 10.0, 1001)
    shown = table["log_relativity"].to_numpy()[np.searchsorted(table["bin_from"], at, "right") - 1]
    away = np.log(model.predict(pd.DataFrame({"x": at, "g": "new"}))) - shown
    assert np.ptp(away) < 0.4
