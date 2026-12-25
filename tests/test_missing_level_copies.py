"""Tests for ``missing=`` in serialisation, code export, ``Structure``, ``drop1``, CV, and the editor.

Reference: predictions from the original model or an equivalent model built directly.
"""

import io

import joblib
import numpy as np
import pytest
from sklearn.model_selection import LeaveOneGroupOut

import superglm as sg
from superglm.distributional import GammaLS
from superglm.editor import EditorSession

from .test_missing_level import NUMBER, OPTION, SHORT, SMOOTH, in_turn, model, warned
from .test_missing_level_factors import BANDS, bands, ordered
from .test_missing_level_lss import severity
from .test_missing_level_reports import FACTOR, LEVEL, MISSING

PAIR = sg.collapse_levels(BANDS, groups={"5 or 6": ["5", "6"]})
LEVELS = {
    **FACTOR,
    "declared": lambda **o: sg.cat("region", levels=BANDS, **o),
    "grouped": lambda **o: sg.cat("region", grouping=PAIR, **o),
    "grouped curve": lambda **o: ordered("curve", grouping=PAIR, **o),
}


def book():
    """Build a Poisson dataset with independent blanks in ``age`` and ``region``, plus ``area``."""
    X, y, _ = bands()
    rng = np.random.default_rng(3)
    X["area"] = rng.choice(list("ABC"), len(X))
    return X.assign(age=X.age.where(rng.random(len(X)) > 0.1)), y


def every_outcome():
    """Build a model with all four blank outcomes: own level, average, zero-response fallback,
    and holder."""
    X, y = book()
    rng = np.random.default_rng(4)
    gap, quiet = rng.random((2, len(X))) < 0.06
    X["power"] = np.where(quiet, np.nan, rng.integers(4, 15, len(X)))
    X["brand"] = np.where(gap, None, rng.choice(list("PQR"), len(X)))
    X["flag"] = np.where(gap, "yes", "no")
    terms = {
        "age": NUMBER["cr"](missing="level"),
        "region": ordered("curve", missing="average"),
        "power": sg.term("power", sg.Polynomial(2, missing="level")),
        "brand": sg.cat("brand", missing="level"),
        "flag": sg.cat("flag"),
    }
    return terms, X, np.where(quiet, 0.0, y)


@pytest.fixture(scope="module")
def outcomes():
    terms, X, y = every_outcome()
    return terms, model(*terms.values()).fit(X, y), X, y


def refitted(text, X, y):
    exec(text, run := {"X": X, "y": y})
    return run["model"]


@in_turn("kind, missing", [*SHORT, "factor", "free level", "grouped curve"], OPTION)
def test_the_text_of_a_model_fits_it_again(kind, missing):
    X, y = book()
    term = (LEVELS | NUMBER)[kind](missing=missing)
    fitted = model(term, sg.cat("area")).fit_reml(X, y)
    text = fitted.to_python()
    assert text.count(f"missing='{missing}'") == 1
    np.testing.assert_allclose(refitted(text, X, y).predict(X), fitted.predict(X), rtol=1e-7)


@pytest.mark.parametrize("kind", ["points", "factor"])
def test_the_text_of_a_superlss_fits_it_again(kind):
    X, _ = book()
    y, family, term = severity(X), GammaLS(), (LEVELS | NUMBER)[kind](missing="level")
    fitted = sg.SuperLSS(family, family.mean(term, sg.cat("area")), family.scale(term)).fit_reml(
        X, y
    )
    text = fitted.to_python()
    assert text.count("missing='level'") == 1
    again = refitted(text, X, y).predict_parameters(X)
    np.testing.assert_allclose(again, fitted.predict_parameters(X), rtol=1e-7)


def test_texts_that_join_the_blanks_stay_so_in_the_text():
    X, y = book()
    X["region"] = X.region.where(np.arange(len(X)) % 7 != 0, "N/A")
    grouping = sg.collapse_levels(X.region, groups={LEVEL: ["N/A"]})
    for term in (sg.cat("region", grouping=grouping, missing="level"), LEVELS["curve"]):
        if callable(term):
            term = term(grouping=grouping, missing="level")
        fitted = model(term).fit(X, y)
        text = fitted.to_python()
        assert "groups={'(missing)': ['N/A', '(missing)']}" in text
        np.testing.assert_allclose(refitted(text, X, y).predict(X), fitted.predict(X), rtol=1e-7)


@in_turn("kind, joined", ["factor", "curve"], [{}, {"5 or 6": ["5", "6"]}])
def test_texts_that_join_the_blanks_stay_so_in_a_structure_file(kind, joined):
    X, y = book()
    X["region"] = X.region.where(np.arange(len(X)) % 7 != 0, "N/A")
    grouping = sg.collapse_levels(X.region, groups={LEVEL: ["N/A"], **joined})
    fitted = model(LEVELS[kind](grouping=grouping, missing="level")).fit(X, y)
    entry = sg.Structure.from_json(sg.Structure.from_model(fitted).to_json())
    applied = entry.apply(fitted, X).fit(X, y)
    np.testing.assert_allclose(applied.predict(X), fitted.predict(X), rtol=1e-9)


def test_each_outcome_is_kept_in_a_file_and_in_the_text(outcomes):
    _, fitted, X, y = outcomes
    held = {name: spec._blank and spec._blank.held_by for name, spec in fitted._specs.items()}
    own = [name for name, spec in fitted._specs.items() if spec._blank and spec._blank.fitted]
    assert own == ["age"] and held["brand"] == "flag" and held["power"] is None
    file = io.BytesIO()
    joblib.dump(fitted, file)
    file.seek(0)
    loaded = joblib.load(file)
    np.testing.assert_array_equal(loaded.predict(X), fitted.predict(X))
    assert str(loaded.summary()) == str(fitted.summary())
    again = refitted(fitted.to_python(), X, y)
    np.testing.assert_allclose(again.predict(X), fitted.predict(X), rtol=1e-7)


def test_a_model_without_one_term_decides_again_who_has_a_level(outcomes):
    """``drop1`` re-decides blank-level holders on each reduced model so deviance matches refitting.

    When ``flag`` is dropped, ``brand`` acquires its own blank level and deviance stays unchanged.
    """
    terms, fitted, X, y = outcomes
    table = fitted.drop1(X, y).set_index("feature")
    for name in terms:
        rest = [term for other, term in terms.items() if other != name]
        without = model(*rest).fit(X, y)
        found = table.deviance_reduced[name]
        assert found == pytest.approx(without.result.deviance, rel=1e-9)
    assert table.deviance_reduced["flag"] == pytest.approx(fitted.result.deviance, rel=1e-9)


@pytest.mark.parametrize("lss", [False, True], ids=["SuperGLM", "SuperLSS"])
def test_a_fold_trained_without_blanks_prices_them_and_says_so_once(lss):
    """A CV fold trained without blanks predicts blanks at the average and warns once per scoring call.

    Calibration tables on the same data stay silent while ``predict`` and ``scores`` each warn once.
    """
    X, y = book()
    branch = np.arange(len(X)) % 3
    X["age"] = X.age.mask(X.age.isna() & (branch != 1), 40.0)
    terms, family = (NUMBER["cr"](missing="level"), sg.cat("area")), GammaLS()
    fresh = sg.SuperLSS(family, family.mean(*terms), family.scale()) if lss else model(*terms)
    y = severity(X) if lss else y
    folds = dict(cv=LeaveOneGroupOut(), groups=branch, fit_mode="fit_reml", error_score="raise")
    folds["return_estimators"] = True
    result, said, _ = warned(lambda: sg.cross_validate(fresh, X, y, **folds))
    assert np.isfinite(result.fold_scores.select_dtypes("number").to_numpy()).all()
    # Deduplicate warnings emitted once per scoring metric in the fold.
    told = [text for text in set(said) if "'age'" in text]
    assert ["the fit had no level for them" in text for text in told] == [True]
    fitted = result.estimators[1]
    calls = [lambda: fitted.predict(X), lambda: sg.actual_expected_table(fitted, X, y, X.age)]
    if lss:
        calls = [lambda: fitted.predict(X), lambda: fitted.scores(X, y)]
        calls.append(lambda: fitted.actual_expected(X, y, "age"))
    said = [sum("no level for them" in text for text in warned(call)[1]) for call in calls]
    assert said == [1] * (len(calls) - 1) + [0]


OWN = [("factor", False), ("curve", True), ("grouped", False), ("grouped curve", True)]


@pytest.mark.parametrize("kind, own", [*OWN, ("declared", True)])
def test_a_structure_file_applies_to_a_term_that_takes_blanks(kind, own):
    """A ``Structure`` JSON file preserves ``missing="level"`` whether exported with or without blanks.

    Reapplying a structure file exported from complete data keeps the opted-in blank level intact.
    """
    X, y = book()
    seen = X.region.notna()
    area, term = sg.cat("area"), LEVELS[kind]
    fitted = model(term(missing="level"), area).fit(X, y)
    source = fitted if own else model(term(), area).fit(X[seen], y[seen])
    entry = sg.Structure.from_json(sg.Structure.from_model(source).to_json())
    applied = entry.apply(fitted, X)
    assert applied._specs["region"].missing == "level"
    np.testing.assert_allclose(applied.fit(X, y).predict(X), fitted.predict(X), rtol=1e-9)


@pytest.mark.parametrize("change", ["ranges", "basis"])
def test_a_structure_file_keeps_the_option_of_a_spline(change):
    X, y = book()
    seen, ranges = X.age.notna(), [sg.PolynomialRange(30.0, 45.0, 1)]
    if change == "ranges":
        declared = sg.term("age", sg.Spline(kind="bs", **SMOOTH, polynomial_ranges=ranges))
        entry = sg.Structure.from_model(model(declared).fit(X[seen], y[seen]))
        wanted = sg.Spline(kind="bs", **SMOOTH, polynomial_ranges=ranges, missing="level")
    else:
        basis = sg.structure.FeatureStructure("spline", basis={"kind": "ps", "select": True})
        entry = sg.Structure({"age": basis})
        wanted = sg.Spline(kind="ps", **SMOOTH, select=True, missing="level")
    applied = entry.apply(model(NUMBER["bs"](missing="level")), X).fit(X, y)
    expected = model(sg.term("age", wanted)).fit(X, y)
    np.testing.assert_allclose(applied.predict(X), expected.predict(X), rtol=1e-9)


@MISSING
def test_the_free_levels_beside_a_curve_read_a_blank_as_it_does(missing):
    X, y = book()
    fitted = model(LEVELS["curve"](missing=missing)).fit(X, y, compare_free_levels=True)
    base = fitted._specs["region"]._base_level
    expected = model(sg.cat("region", base=base, missing=missing)).fit(X, y)
    free = fitted.free_levels_model_
    np.testing.assert_allclose(free.predict(X), expected.predict(X), rtol=1e-9)


@pytest.mark.parametrize("kind", ["SuperGLM", "SuperLSS", "Splice"])
def test_the_editor_names_the_terms_it_does_not_open_yet(kind):
    X, _ = book()
    y, family, area = severity(X), GammaLS(), sg.cat("area")
    taking = NUMBER["cr"](missing="level"), sg.cat("region", missing="average")
    if kind == "SuperGLM":
        fitted = sg.SuperGLM(family="gamma", selection_penalty=0.0, terms=[*taking, area])
    elif kind == "SuperLSS":
        fitted = sg.SuperLSS(family, family.mean(area), family.scale(*taking))
    else:
        fitted = sg.Splice(family, threshold=2.0, terms=taking)
    fitted.fit_reml(X, y)
    with pytest.raises(ValueError, match="cannot open.*'age', 'region'"):
        EditorSession.from_model(fitted, train_data=(X, y))
