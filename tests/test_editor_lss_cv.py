"""The Cross-validation tab and Run CV on a SuperLSS."""

from __future__ import annotations

import dataclasses
import pickle
from functools import partial

import numpy as np
import pytest
from sklearn.model_selection import KFold

from superglm import (
    GammaLS,
    LogNormalLS,
    OrderedCategorical,
    Spline,
    SuperLSS,
    TweedieLSS,
    cat,
    cross_validate,
    s,
    term,
)
from superglm.distributional.cross_validation import _POOLED_PARTS
from superglm.editor import edit
from superglm.editor.carry import model_with_edited_curves
from superglm.editor.cv import (
    FINGERPRINT_MISMATCH,
    capture_cv_run,
    fold_log_curves,
    fold_term_items,
    run_cv,
    run_cv_reason,
)
from superglm.editor.errors import EditorValueError
from superglm.editor.lss.display import RELATIVITY, fold_chart_display
from superglm.editor.lss.view import LSSModelView
from superglm.model_selection import _take_offset
from tests._lss_editor_fixtures import (
    REGIONS,
    assert_cv_tab_draws_the_editor_curves,
    gamma_case,
    lognormal_case,
    nb_case,
    scalar_family_case,
    tweedie_case,
)
from tests._lss_editor_fixtures import open_compact_case as open_case

pytestmark = pytest.mark.usefixtures("stub_editor_server")

FOLDS = KFold(3, shuffle=True, random_state=4)
TWO_FOLDS = KFold(2, shuffle=True, random_state=4)
FIXED = {"cv": TWO_FOLDS, "fit_kwargs": {"lambdas": 10.0}}
SCORES = ("nll", "crps", "gini", "actual_expected")
KNOTS = {"count": 5, "strategy": "uniform"}


class _Context:
    def check(self):
        return None

    def progress(self, *args, **kwargs):
        return None


def _supplied(case, cv=FOLDS, **kw):
    kw = {"fit_mode": "fit_reml", "return_estimators": True, "error_score": "raise", **kw}
    return cross_validate(case.model, case.X, case.y, cv=cv, **kw)


@pytest.fixture(scope="module")
def lognormal_cv():
    return _supplied(lognormal_case())


@pytest.fixture(scope="module")
def nb_cv():
    return _supplied(nb_case(), TWO_FOLDS)


@pytest.fixture(scope="module")
def tweedie_cv():
    # The CRPS of a law with a point mass at zero is not integrated, so this result has no CRPS.
    return _supplied(tweedie_case(), TWO_FOLDS, scoring=("nll", "actual_expected"))


@pytest.fixture(scope="module")
def small():
    case, family = lognormal_case().first(150), LogNormalLS()
    model = SuperLSS(family, family.mean(s("age", k=5)), family.scale())
    case = dataclasses.replace(case, model=model.fit(case.X, case.y, lambdas=10.0))
    return case, _supplied(case, fit_mode="fit", **FIXED)


def test_a_tweedie_cv_tab_names_the_dispersion_curves_and_run_cv_repeats_the_scores(tweedie_cv):
    case = tweedie_case()
    widget = open_case(case, cv=tweedie_cv).widget()
    try:
        items = {item["name"]: item for item in widget._report("cv")["relativities"]["terms"]}
    finally:
        widget.close()
    assert set(items) == {
        "mean:age",
        "mean:region",
        "mean:power",
        "dispersion:age",
        "dispersion:region",
    }
    assert items["dispersion:age"]["label"] == "age · Dispersion"
    assert [item["group"] for item in items.values()] == ["Mean"] * 3 + ["Dispersion"] * 2
    assert items["dispersion:age"]["role"] == "spread"

    session = open_case(case, cv=tweedie_cv)
    assert run_cv_reason(session) is None
    run = run_cv(capture_cv_run(session), _Context())
    for name in tweedie_cv.builtin_scores:
        assert run.result.mean_scores[name] == pytest.approx(tweedie_cv.mean_scores[name], rel=1e-9)
    assert not run.carried


def test_a_tweedie_dispersion_curve_is_drawn_as_a_relativity():
    shown = fold_chart_display("dispersion:age", tweedie_case().model)
    assert (shown.label, shown.group, shown.role, shown.transform) == (
        "age · Dispersion",
        "Dispersion",
        "spread",
        RELATIVITY,
    )
    assert shown.value == "relativity of the dispersion"


def test_the_tab_reports_a_supplied_result_in_the_validation_tab_labels(lognormal_cv):
    widget = open_case(lognormal_case(), cv=lognormal_cv).widget()
    try:
        report = widget._report("cv")
    finally:
        widget.close()
    assert report["available"] and report["run_cv"]["available"]
    assert not report["results"][0]["stale"]
    assert [
        (m["name"], m["label"], m["short"], m["lower_is_better"]) for m in report["metrics"]
    ] == [
        ("nll", "Log score", "Log score", True),
        ("crps", "CRPS", "CRPS", True),
        ("gini", "Gini", "Gini", False),
        ("actual_expected", "Actual / expected", "A/E", None),
    ]
    result = report["results"][0]
    assert result["label"] == "As supplied"
    assert len(result["folds"]) == 3
    for name in SCORES:
        assert result["mean"][name] == pytest.approx(lognormal_cv.mean_scores[name])
    assert set(result["pooled"]) == {"nll", "crps", "actual_expected"}
    items = report["relativities"]["terms"]
    assert report["relativities"]["origin"] == "supplied"
    assert {item["name"] for item in items} == {
        "mean:age",
        "mean:region",
        "mean:power",
        "scale:age",
        "scale:region",
    }
    labels = {item["name"]: item["label"] for item in items}
    assert labels["mean:age"] == "age · Mean"
    assert labels["scale:region"] == "region · CV"
    # The mean terms come first; each group runs least stable first.
    assert [item["group"] for item in items] == ["Mean"] * 3 + ["CV"] * 2
    assert all(item["role"] == {"Mean": "average", "CV": "spread"}[item["group"]] for item in items)
    assert {item["short"] for item in items} == {"age", "region", "power"}
    for group in ("Mean", "CV"):
        spreads = [item["fold_gap"] for item in items if item["group"] == group]
        assert spreads == sorted(spreads, reverse=True)
    assert all(len(item["folds"]) == 3 for item in items)


@pytest.mark.parametrize(
    ("case", "fixture"), [(lognormal_case, "lognormal_cv"), (nb_case, "nb_cv")]
)
def test_fold_curves_are_each_fold_models_own_term_effects(case, fixture, request):
    fitted = case()
    cv = request.getfixturevalue(fixture)
    session = open_case(fitted, cv=cv)
    for fold, (train, _test) in zip(cv.estimators, cv.fold_indices, strict=True):
        curves = fold_log_curves(fold, session.terms)
        assert set(curves) == set(session.terms)
        for key, values in curves.items():
            parameter, column = key.split(":")
            term = session.terms[key]
            effect = fold.term_inference(
                parameter, column, X_train=fitted.X.iloc[train], simultaneous=False
            )
            if term.levels is None:
                # The tab's reader on the sweep's own grid reads what inference reports.
                reader = LSSModelView(fold, None)
                own_grid = reader._specs[key].score(effect.x, reader.term_coefficients(key))
                assert np.ptp(np.asarray(own_grid) - effect.effect) < 1e-9
                # And the tab reads the editor's grid: the sweep is fine enough to follow it.
                expected = np.interp(term.x, effect.x, effect.effect)
                assert np.ptp(values - expected) < 2e-2
            else:
                by_level = dict(zip(effect.levels, effect.effect, strict=True))
                position = {label: i for i, label in enumerate(term.levels)}
                for label, index in position.items():
                    if label in by_level:
                        assert values[index] == pytest.approx(by_level[label], abs=1e-9)


def test_mean_terms_stay_first_even_when_a_theta_term_moves_most(nb_cv):
    # Fold curves that barely move in the mean and move a lot in theta.
    session = open_case(nb_case())
    terms = {key: session.terms[key] for key in ("mean:age", "theta:age")}
    base = {key: term.original_log_effect for key, term in terms.items()}
    curves = {
        fold: {
            "mean:age": base["mean:age"]
            + 1e-3 * fold * np.linspace(0.0, 1.0, terms["mean:age"].size),
            "theta:age": base["theta:age"] + fold * np.linspace(0.0, 1.0, terms["theta:age"].size),
        }
        for fold in range(3)
    }
    items = fold_term_items(terms, curves, display=partial(fold_chart_display, model=session.model))
    assert items[0]["fold_gap"] < items[1]["fold_gap"]
    assert [item["name"] for item in items] == ["mean:age", "theta:age"]
    # Without a display there are no groups, and the order is by stability alone.
    plain = fold_term_items(terms, curves)
    assert [item["name"] for item in plain] == ["theta:age", "mean:age"]
    assert {item["group"] for item in plain} == {None}


def test_three_parameter_tweedie_groups_stay_contiguous_in_predictor_order():
    """Power and Dispersion both have role='spread'; interleaving fold_gaps must not repeat headings."""
    case = tweedie_case().first(150)
    family = TweedieLSS()
    model = SuperLSS(
        family,
        family.mu(s("age", k=5), cat("region")),
        family.phi(s("age", k=4), cat("region"), s("power", k=4)),
        family.p(s("age", k=4), cat("region"), s("power", k=4)),
    ).fit(case.X, case.y, lambdas=10.0)
    session = edit(model, train_data=(case.X, case.y))

    # Amplitudes chosen so Dispersion and Power fold_gaps would interleave under a role-only sort:
    # dispersion:age (0.60) > power:age (0.35) > dispersion:region (0.10) > power:region (0.05).
    amplitudes = {
        "mean:age": 0.05,
        "mean:region": 0.25,
        "dispersion:age": 0.60,
        "dispersion:region": 0.10,
        "dispersion:power": 0.0,
        "power:age": 0.35,
        "power:region": 0.05,
        "power:power": 0.20,
    }
    curves = {}
    for fold in range(3):
        by_term = {}
        for key, term_obj in session.terms.items():
            shape = np.linspace(-1.0, 1.0, term_obj.size)
            values = term_obj.original_log_effect + amplitudes[key] * (fold - 1) * shape
            if key == "power:power":
                # Disjoint fold support gives fold_gap = NaN (unmeasured).
                values = np.full(term_obj.size, np.nan)
                values[fold] = 0.0
            by_term[key] = values
        curves[fold] = by_term

    display = partial(fold_chart_display, model=session.model)
    items = fold_term_items(session.terms, curves, held=("dispersion:power",), display=display)
    by_name = {item["name"]: item for item in items}

    # Confirm the measured fold_gaps across Dispersion and Power truly interleave.
    assert (
        by_name["dispersion:age"]["fold_gap"]
        > by_name["power:age"]["fold_gap"]
        > by_name["dispersion:region"]["fold_gap"]
        > by_name["power:region"]["fold_gap"]
    )
    assert by_name["dispersion:power"]["held"] is True
    assert np.isnan(by_name["power:power"]["fold_gap"])

    expected_order = [
        "mean:region",
        "mean:age",
        "dispersion:age",
        "dispersion:region",
        "dispersion:power",
        "power:age",
        "power:region",
        "power:power",
    ]
    assert [item["name"] for item in items] == expected_order
    assert [item["group"] for item in items] == [
        "Mean",
        "Mean",
        "Dispersion",
        "Dispersion",
        "Dispersion",
        "Power",
        "Power",
        "Power",
    ]
    assert [item["group_key"] for item in items] == [
        "mean",
        "mean",
        "dispersion",
        "dispersion",
        "dispersion",
        "power",
        "power",
        "power",
    ]

    # Even if terms are handed in reversed order, groups stay in the model's predictor order.
    reversed_terms = dict(reversed(list(session.terms.items())))
    reordered = fold_term_items(reversed_terms, curves, held=("dispersion:power",), display=display)
    assert [item["name"] for item in reordered] == expected_order


def test_distinct_predictors_with_shared_label_keep_separate_group_keys():
    """Distinct predictors sharing a display label keep separate group keys in family order."""

    class _SharedLabelTweedie(TweedieLSS):
        @property
        def parameters(self):
            mean, dispersion, power = super().parameters
            return (
                dataclasses.replace(dispersion, label="Scale"),
                mean,
                dataclasses.replace(power, label="Scale"),
            )

    case = tweedie_case().first(150)
    family = _SharedLabelTweedie()
    model = SuperLSS(
        family,
        family.phi(s("age", k=4), cat("region")),
        family.mu(s("age", k=5)),
        family.p(s("age", k=4), cat("region")),
    ).fit(case.X, case.y, lambdas=10.0)
    session = edit(model, train_data=(case.X, case.y))
    amplitudes = {
        "mean:age": 0.05,
        "dispersion:age": 0.60,
        "dispersion:region": 0.10,
        "power:age": 0.35,
        "power:region": 0.05,
    }
    curves = {
        fold: {
            key: term_obj.original_log_effect
            + amplitudes[key] * (fold - 1) * np.linspace(-1.0, 1.0, term_obj.size)
            for key, term_obj in session.terms.items()
        }
        for fold in range(3)
    }
    items = fold_term_items(
        session.terms, curves, display=partial(fold_chart_display, model=session.model)
    )
    assert [item["name"] for item in items] == [
        "mean:age",
        "dispersion:age",
        "dispersion:region",
        "power:age",
        "power:region",
    ]
    assert [item["group"] for item in items] == ["Mean", "Scale", "Scale", "Scale", "Scale"]
    assert [item["group_key"] for item in items] == [
        "mean",
        "dispersion",
        "dispersion",
        "power",
        "power",
    ]


def test_three_parameter_non_alphabetical_groups_follow_family_order():
    """GeneralizedGammaLSS lists Scale before Shape."""
    case = scalar_family_case("GeneralizedGammaLSS", third=True)
    session = open_case(case)
    amplitudes = {"mean:age": 0.05, "scale:age": 0.10, "shape:age": 0.40}
    curves = {
        fold: {
            key: term_obj.original_log_effect
            + amplitudes[key] * (fold - 1) * np.linspace(-1.0, 1.0, term_obj.size)
            for key, term_obj in session.terms.items()
        }
        for fold in range(3)
    }
    items = fold_term_items(
        session.terms, curves, display=partial(fold_chart_display, model=session.model)
    )
    by_name = {item["name"]: item for item in items}
    assert by_name["shape:age"]["fold_gap"] > by_name["scale:age"]["fold_gap"]
    assert [item["name"] for item in items] == ["mean:age", "scale:age", "shape:age"]
    assert [item["group"] for item in items] == ["Mean", "Scale", "Shape"]


@pytest.mark.parametrize(
    ("case", "fixture"),
    [(lognormal_case, "lognormal_cv"), (nb_case, "nb_cv"), (tweedie_case, "tweedie_cv")],
)
@pytest.mark.parametrize("edited", [False, True])
def test_the_cv_tab_draws_each_term_as_the_editor_tab_does(case, fixture, edited, request):
    cv = request.getfixturevalue(fixture)
    session = open_case(case(), cv=cv)
    spread = next(
        key for key in session.terms if not key.startswith("mean:") and key.endswith(":age")
    )
    if edited:
        session.select_indices(spread, [4, 5])
        session.shift(spread, 0.3)
    widget = session.widget()
    try:
        items = widget._report("cv")["relativities"]["terms"]
    finally:
        widget.close()
    assert {item["name"] for item in items} >= {"mean:age", spread}
    assert_cv_tab_draws_the_editor_curves(session, items)


def test_the_stability_measures_do_not_move_with_the_level_the_curves_are_drawn_at():
    # Moving the in-force curve by a constant factor moves where the folds are drawn, by the same
    # factor; a fold's gap (a root-mean-square distance) and correlation read the shape alone.
    session = open_case(nb_case())
    key = "mean:age"
    term = session.terms[key]
    curves = {
        fold: {key: term.original_log_effect + 0.05 * fold * np.sin(np.arange(term.size))}
        for fold in range(3)
    }
    level = term.copy()
    level.original_log_effect = term.original_log_effect + 0.7
    level.edited_log_effect = term.edited_log_effect + 0.7
    (base,) = fold_term_items({key: term}, curves)
    (moved,) = fold_term_items({key: level}, curves)
    assert (
        moved["fold_gap"] == base["fold_gap"]
        and moved["min_correlation"] == base["min_correlation"]
    )
    np.testing.assert_allclose(moved["fit"], np.exp(0.7) * np.asarray(base["fit"]), rtol=1e-12)
    for after, before in zip(moved["folds"], base["folds"], strict=True):
        np.testing.assert_allclose(
            after["values"], np.exp(0.7) * np.asarray(before["values"]), rtol=1e-12
        )


def test_a_theta_curve_is_drawn_as_the_overdispersion_relativity_the_editor_shows(nb_cv):
    widget = open_case(nb_case(), cv=nb_cv).widget()
    try:
        items = {item["name"]: item for item in widget._report("cv")["relativities"]["terms"]}
    finally:
        widget.close()
    session = open_case(nb_case())
    term = session.terms["theta:age"]
    assert items["theta:age"]["fit"] == pytest.approx(np.exp(-term.original_log_effect), rel=1e-12)
    assert items["theta:age"]["label"] == "age · Overdispersion"
    assert items["theta:age"]["value_label"] == "relativity of the overdispersion"
    mean = session.terms["mean:age"]
    assert items["mean:age"]["fit"] == pytest.approx(np.exp(mean.original_log_effect), rel=1e-12)


@pytest.mark.parametrize(
    ("case", "fixture"), [(lognormal_case, "lognormal_cv"), (nb_case, "nb_cv")]
)
def test_run_cv_on_the_unchanged_model_repeats_the_supplied_scores(case, fixture, request):
    cv = request.getfixturevalue(fixture)
    session = open_case(case(), cv=cv)
    assert run_cv_reason(session) is None
    run = run_cv(capture_cv_run(session), _Context())
    assert run.result.fit_mode == "fit_reml"
    for name in cv.builtin_scores:
        assert run.result.mean_scores[name] == pytest.approx(cv.mean_scores[name], rel=1e-9)
    for name in cv.pooled_scores:
        assert run.result.pooled_scores[name] == pytest.approx(cv.pooled_scores[name], rel=1e-9)
    assert not run.carried
    assert all(item["label"] for item in run.terms)


def test_run_cv_puts_hand_edits_back_on_each_fold_before_scoring():
    case, family = gamma_case().first(140), GammaLS()
    mean = family.mean(s("age", k=4), cat("region"))
    model = SuperLSS(family, mean, family.scale(s("age", k=4)))
    case = dataclasses.replace(case, model=model.fit(case.X, case.y, lambdas=10.0))
    cv = cross_validate(
        case.model,
        case.X,
        case.y,
        **FIXED,
        scoring=("nll", "crps", "actual_expected"),
        warm_start=False,
        error_score="raise",
    )
    session = open_case(case, cv=cv)
    key = "scale:age"
    term = session.terms[key]
    session.select_indices(key, list(range(term.size // 3, 2 * term.size // 3)))
    session.shift(key, 0.4)
    plan = capture_cv_run(session)
    assert list(plan.edited) == [key]
    run = run_cv(plan, _Context())
    assert run.carried == (key,)
    held = next(item for item in run.terms if item["name"] == key)
    assert held["held"]
    assert held["fold_gap"] is None
    # Scored as a fold fitted, edited and read by hand.
    train, test = cv.fold_indices[1]
    fold = case.model._clone_with_replaced_terms({})
    fold.fit(case.X.iloc[train], case.y[train], lambdas=10.0, retain_rows=False)
    edited = model_with_edited_curves(
        fold,
        plan.edited,
        case.X.iloc[train],
        case.y[train],
        None,
        None,
        n_points=session.n_points,
    )
    expected = edited.scores(case.X.iloc[test], case.y[test], which=("log",))["log"].mean()
    assert run.result.fold_scores.loc[1, "nll"] == pytest.approx(expected, rel=1e-9)
    # The edit moved the score: the unedited fold scores otherwise.
    assert abs(run.result.mean_scores["nll"] - cv.mean_scores["nll"]) > 1e-3
    # Reopening the saved edited model scores folds with the same hand edit.
    saved = pickle.loads(pickle.dumps(session.to_model()))
    reopened = open_case(dataclasses.replace(case, model=saved), cv=cv)
    again = run_cv(capture_cv_run(reopened), _Context())
    assert again.result.mean_scores["nll"] == pytest.approx(run.result.mean_scores["nll"], rel=1e-9)


def test_an_ordered_term_is_folded_scored_and_drawn_like_any_level_term():
    case = lognormal_case().first(160)
    family = LogNormalLS()
    ordered = OrderedCategorical(order=list(REGIONS), basis=Spline(kind="cr", k=4))
    model = SuperLSS(family, family.mean(s("age", k=6)), family.scale(term("region", ordered))).fit(
        case.X, case.y, lambdas=10.0
    )
    cv = cross_validate(model, case.X, case.y, **FIXED, return_estimators=True, error_score="raise")
    session = edit(model, train_data=(case.X, case.y), cv=cv, with_se=False)
    train, _test = cv.fold_indices[0]
    effect = cv.estimators[0].term_inference(
        "scale", "region", X_train=case.X.iloc[train], simultaneous=False
    )
    curve = fold_log_curves(cv.estimators[0], session.terms)["scale:region"]
    # A fold curve holds the term's own centring; the chart re-centres every curve.
    assert np.ptp(np.asarray(curve) - effect.effect) < 1e-9
    widget = session.widget()
    try:
        items = {item["name"]: item for item in widget._report("cv")["relativities"]["terms"]}
    finally:
        widget.close()
    assert items["scale:region"]["kind"] == "levels"
    assert items["scale:region"]["levels"] == list(REGIONS)
    assert items["scale:region"]["group"] == "CV"
    run = run_cv(capture_cv_run(session), _Context())
    assert run.result.mean_scores["nll"] == pytest.approx(cv.mean_scores["nll"], rel=1e-9)


def test_a_hand_edit_marks_the_supplied_folds_as_from_before_it(lognormal_cv):
    session = open_case(lognormal_case(), cv=lognormal_cv)
    session.select_indices("scale:age", [20, 21, 22])
    session.shift("scale:age", 0.2)
    widget = session.widget()
    try:
        assert widget._report("cv")["results"][0]["stale"]
    finally:
        widget.close()


def test_run_cv_waits_for_refit_and_refuses_other_rows(nb_cv):
    case = nb_case()
    session = open_case(case, cv=nb_cv)
    session.stage_structural("knots", "mean:age", KNOTS)
    reason = run_cv_reason(session)
    assert reason is not None and reason.startswith("Refit first")
    with pytest.raises(EditorValueError) as info:
        capture_cv_run(session)
    assert info.value.public_message == reason

    # The folds were drawn on rows with these offsets; a session whose rows lack them cannot replay.
    other = {"mean": case.offsets["mean"] + 0.5}
    moved = open_case(case, cv=nb_cv, cv_data=(case.X, case.y, None, other))
    assert moved.cv_check.reason == FINGERPRINT_MISMATCH.format(data="CV data", rows=len(case.y))


class _Recording(_Context):
    def __init__(self):
        self.entries = []

    def progress(self, phase, **details):
        self.entries.append((phase, details))


def test_run_cv_reports_each_fold_as_it_finishes():
    case, family = lognormal_case().first(90), LogNormalLS()
    model = SuperLSS(family, family.mean(s("age", k=4)), family.scale()).fit_reml(case.X, case.y)
    case = dataclasses.replace(case, model=model)
    cv = _supplied(case)
    session = open_case(case, cv=cv)
    context = _Recording()
    run = run_cv(capture_cv_run(session), context)
    done = [details for phase, details in context.entries if phase == "fold_done"]
    assert [details["fold"] for details in done] == [1, 2, 3]
    table = run.result.fold_scores
    for index, details in enumerate(done):
        assert details["n_folds"] == 3
        assert details["converged"] == bool(table.loc[index, "converged"])
        assert details["n_reml_iter"] == table.loc[index, "n_reml_iter"]
        assert details["effective_df"] == pytest.approx(table.loc[index, "effective_df"])
        train, test = cv.fold_indices[index]
        assert (details["n_train"], details["n_test"]) == (len(train), len(test))
        assert details["fit_time_s"] > 0.0
        for name in SCORES:
            assert details["scores"][name] == pytest.approx(table.loc[index, name])
    # Each fold's report comes after it starts, and before the next one does.
    phases = [(phase, details.get("fold")) for phase, details in context.entries]
    assert phases[:4] == [("fold", 1), ("fold_done", 1), ("fold", 2), ("fold_done", 2)]


def test_the_tab_knows_whether_the_folds_split_the_rows(lognormal_cv, small):
    payload = _payload(lognormal_case(), lognormal_cv)
    assert payload["results"][0]["held_out"] is True
    assert [fold["n_reml_iter"] for fold in payload["results"][0]["folds"]] == list(
        lognormal_cv.fold_scores["n_reml_iter"]
    )
    # Rows no fold holds out, or rows two folds hold out, are not a split of the book.
    case, cv = small
    train, test = cv.fold_indices[0]
    for folds in ([(train, test), (train, test)], [(train, test)]):
        other = _supplied(case, _Stored(folds), fit_mode="fit", fit_kwargs=FIXED["fit_kwargs"])
        assert _payload(case, other)["results"][0]["held_out"] is False


def _payload(case, cv):
    widget = open_case(case, cv=cv).widget()
    try:
        return widget._report("cv")
    finally:
        widget.close()


class _Stored:
    def __init__(self, folds):
        self.folds = folds

    def split(self, X=None, y=None, groups=None):
        yield from self.folds


def _finished(widget, kind: str) -> dict:
    job = widget._job_start(kind)["job_id"]
    status = widget._job_status(job, wait=True)
    while status["status"] == "running":
        status = widget._job_status(job, wait=True)
    return status


def test_a_count_family_shows_its_crps_on_the_tab(nb_cv):
    assert np.all(np.isfinite(nb_cv.fold_scores["crps"]))
    widget = open_case(nb_case(), cv=nb_cv).widget()
    try:
        names = [metric["name"] for metric in widget._report("cv")["metrics"]]
    finally:
        widget.close()
    assert names == ["nll", "crps", "gini", "actual_expected"]


def test_the_widget_runs_cv_and_final_fit_as_background_jobs(small):
    widget = open_case(small[0], cv=small[1]).widget()
    try:
        assert _finished(widget, "cv")["status"] == "done"
        report = widget._report("cv")
        assert [result["label"] for result in report["results"]] == ["As supplied", "Current model"]
        assert report["relativities"]["origin"] == "run"
        status = widget._job_status(report["jobs"]["cv"]["job_id"])
        assert status["result"]["headline"]["label"] == "Log score"
        assert status["result"]["headline"]["value"] == pytest.approx(
            report["results"][1]["mean"]["nll"]
        )
        assert status["elapsed_s"] > 0.0
        assert widget._state()["jobs_running"] == []

        assert _finished(widget, "final_fit")["status"] == "done"
        assert widget._report("final")["final_fit"]["available"]
    finally:
        widget.close()


def test_each_published_job_result_moves_the_state_a_reconnecting_page_compares(small):
    """A finished job lists in no running job, so the state counts the results it holds."""
    widget = open_case(small[0], cv=small[1]).widget()
    try:
        opened = widget._state()["results_generation"]
        assert widget._state()["results_generation"] == opened
        assert _finished(widget, "cv")["status"] == "done"
        after_cv = widget._state()["results_generation"]
        assert after_cv > opened
        assert _finished(widget, "final_fit")["status"] == "done"
        assert widget._state()["results_generation"] > after_cv
    finally:
        widget.close()


def test_offsets_are_taken_by_rows_whatever_their_shape():
    rows = np.array([2, 0])
    assert _take_offset(None, rows) is None
    assert _take_offset(np.array([1.0, 2.0, 3.0]), rows).tolist() == [3.0, 1.0]
    assert _take_offset({"mean": np.array([1.0, 2.0, 3.0])}, rows)["mean"].tolist() == [3.0, 1.0]


@pytest.mark.parametrize(
    ("make", "key", "value"),
    [
        (gamma_case, "mean:age", "relativity"),
        (gamma_case, "scale:age", "relativity of the CV"),
        (lognormal_case, "scale:age", "relativity of σ"),
        (
            partial(scalar_family_case, "GeneralizedGammaLSS"),
            "scale:age",
            "relativity of the scale",
        ),
        (nb_case, "theta:age", "relativity of the overdispersion"),
        (tweedie_case, "dispersion:age", "relativity of the dispersion"),
    ],
)
def test_a_fold_curve_says_what_it_is_a_relativity_of(make, key, value):
    assert fold_chart_display(key, make().model).value == value


def test_run_cv_reads_no_label_of_a_row_of_zero_weight():
    case = lognormal_case().first(140)
    X = case.X.copy()
    X["region"] = X["region"].astype(object)
    X.loc[X.index[0], "region"] = None
    weights = np.ones(len(case.y))
    weights[0] = 0.0
    family = LogNormalLS()
    model = SuperLSS(family, family.mean(s("age", k=5), cat("region")), family.scale())
    model.fit(X, case.y, sample_weight=weights, lambdas=10.0)
    cv = cross_validate(model, X, case.y, sample_weight=weights, error_score="raise", **FIXED)
    session = edit(model, train_data=(X, case.y, weights), cv=cv, with_se=False)
    run = run_cv(capture_cv_run(session), _Context())
    assert np.isfinite(run.result.fold_scores["nll"]).all()


def test_run_cv_keeps_a_folds_scores_when_actual_expected_is_undefined(monkeypatch, small):
    monkeypatch.setitem(_POOLED_PARTS, "actual_expected", lambda *args, **kwargs: (1.0, 0.0))
    session = open_case(small[0], cv=small[1])
    run = run_cv(capture_cv_run(session), _Context())
    assert run.result.fold_scores["actual_expected"].isna().all()
    assert np.isfinite(run.result.fold_scores["nll"]).all()


def test_run_cv_pools_a_ratio_of_negative_totals(monkeypatch, small):
    monkeypatch.setitem(_POOLED_PARTS, "actual_expected", lambda *args, **kwargs: (-1.0, -2.0))
    session = open_case(small[0], cv=small[1])
    run = run_cv(capture_cv_run(session), _Context())
    assert run.result.pooled_scores["actual_expected"] == pytest.approx(0.5)


def test_run_cv_names_a_level_outside_an_ordered_term():
    case = lognormal_case().first(140)
    family = LogNormalLS()
    ordered = OrderedCategorical(order=list(REGIONS), basis=Spline(kind="cr", k=4))
    model = SuperLSS(family, family.mean(term("region", ordered)), family.scale()).fit(
        case.X, case.y, lambdas=10.0
    )
    cv_rows = case.X.assign(region=case.X["region"].astype(object))
    cv_rows.loc[cv_rows.index[:15], "region"] = "elsewhere"
    cv = cross_validate(model, case.X, case.y, **FIXED)
    session = edit(
        model,
        train_data=(case.X, case.y),
        cv=dataclasses.replace(cv, data_fingerprint=None, fingerprint_version=None),
        cv_data=(cv_rows, case.y),
        with_se=False,
    )
    with pytest.raises(EditorValueError, match="outside its ordered levels"):
        run_cv(capture_cv_run(session), _Context())
