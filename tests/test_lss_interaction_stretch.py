"""An interaction on a stretch of a term, fitted by SuperLSS in any parameter of the family.

Each test reads the interaction's own contribution to one parameter on that parameter's link
scale. It is exactly zero outside the stretch: a relativity of exactly 1.0 under a log link.
"""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import Spline
from superglm.diagnostics.separation import SeparationWarning

BANDS = [f"B{i}" for i in range(1, 7)]
PAIR, SURFACE = "DrivAge:Area", "DrivAge:VehPower"
BAND_PAIR, BAND_SURFACE = "Band:Area", "Band:VehPower"
YOUNG = "on DrivAge below 30: 1.0 from 30 upward"
STRONG = "on VehPower above 11: 1.0 up to 11"
LOW_BANDS = "on Band below 'B3': 1.0 for every other level"


def _fade(x, start=26.0, end=30.0):
    """1 up to ``start``, falling smoothly to 0 at ``end``."""
    t = np.clip((end - np.asarray(x, dtype=float)) / (end - start), 0.0, 1.0)
    return t**3 * (10 - 15 * t + 6 * t**2)


@pytest.fixture(scope="module")
def frame():
    """Ages in whole years and powers in quarters, so a binned fit reads every row exactly."""
    rng = np.random.default_rng(20261212)
    n = 4000
    young = rng.uniform(size=n) < 0.4
    age = np.where(young, rng.integers(18, 30, size=n), rng.integers(30, 91, size=n))
    return pd.DataFrame(
        {
            "DrivAge": age.astype(float),
            "VehPower": rng.integers(16, 61, size=n) / 4.0,
            "Area": rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2]),
            "Band": rng.choice(BANDS, size=n),
        }
    )


def _gamma(log_mean, log_cv, seed):
    shape = np.exp(-2.0 * log_cv)
    return np.random.default_rng(seed).gamma(shape, np.exp(log_mean) / shape)


def _new(**columns):
    """Rows to predict at: the columns given, every other column at one value."""
    n = max(np.size(values) for values in columns.values())
    fixed = {"DrivAge": 40.0, "VehPower": 9.0, "Area": "A", "Band": "B5"}
    return pd.DataFrame({k: np.broadcast_to(columns.get(k, v), n) for k, v in fixed.items()})


def _columns(model, parameter, name):
    """The parameter's fitted state, and where the term's coefficients sit among its own."""
    fitted = model._require_fitted()
    compiled = next(p for p in fitted.compiled_predictors if p.name == parameter)
    groups = [g for g in compiled.compiled.groups if g.feature_name == name]
    local = np.concatenate([np.arange(g.start, g.end) for g in groups])
    return fitted.layout.predictor(parameter), local + int(compiled.intercept)


def _spec(model, parameter, name):
    fitted = model._require_fitted()
    compiled = next(p for p in fitted.compiled_predictors if p.name == parameter)
    return compiled.compiled.interaction_specs[name]


def _own(model, parameter, name, rows):
    """The interaction's own contribution to ``parameter`` on its link scale at ``rows``:
    the model's prediction of the link with every other coefficient at zero."""
    fitted = model._require_fitted()
    state, columns = _columns(model, parameter, name)
    columns = columns + state.coefficient_slice.start
    only = np.zeros_like(fitted.prediction_coefficients)
    only[columns] = fitted.prediction_coefficients[columns]
    return fitted.predict_eta_at(only, rows)[:, fitted.parameter_names.index(parameter)]


def _design(model, parameter, name, rows):
    """The interaction's columns of the design the standard errors are read on, at ``rows``."""
    from superglm.distributional.prediction_design import build_joint_prediction_design

    fitted = model._require_fitted()
    design = build_joint_prediction_design(rows, fitted.compiled_predictors, fitted.layout)
    return design.local[parameter][:, _columns(model, parameter, name)[1]]


def _training(model, parameter, name, coefficients=None):
    """The interaction's contribution on each training row, from the fit's own design: at
    its fitted coefficients, or at any ``coefficients`` given."""
    state, columns = _columns(model, parameter, name)
    local = np.asarray(model.coef_by_predictor_[parameter])
    only = np.zeros(len(local))
    only[columns] = local[columns] if coefficients is None else coefficients
    return state.design.matvec(only[int(state.intercept_index is not None) :])


def _notes(model, parameter):
    table = model.summary()
    return dict(table.loc[table["parameter"] == parameter, ["term", "note"]].to_numpy())


def _agrees_with_the_fit(model, X):
    """predict_link, predict_parameters and predict give the fitted values on the training rows."""
    rows = model._require_fitted().fit_state.retained_rows
    np.testing.assert_allclose(model.predict_link(X), rows.fitted_eta, rtol=0, atol=1e-9)
    np.testing.assert_allclose(model.predict_parameters(X), rows.fitted_parameters, rtol=1e-9)
    np.testing.assert_allclose(model.predict(X), rows.fitted_parameters[:, 0], rtol=1e-9)


# ── A curve by levels, in each parameter ──────────────────────────────────────


@pytest.fixture(scope="module")
def book(frame):
    """Gamma, log links. Area B has 1.1 times A's mean and 1.2 times its CV at every age, and
    below 26 a further 1.6 on the mean and 1.8 on the CV, each fading to nothing at 30."""
    age, in_b = frame["DrivAge"].to_numpy(), (frame["Area"] == "B").to_numpy()
    log_mean = 1.0 + 0.5 * np.exp(-(age - 18.0) / 12.0)
    log_mean += in_b * (np.log(1.1) + np.log(1.6) * _fade(age))
    log_cv = -1.0 + in_b * (np.log(1.2) + np.log(1.8) * _fade(age))
    return frame, _gamma(log_mean, log_cv, 1)


def _by_level(stretch=("below", 30), *, name=None, **age_options):
    """An age curve, the areas, and their interaction on a stretch of age (None: the whole term)."""
    age = sg.s("DrivAge", **{"k": 8, **age_options})
    area = sg.cat("Area", base="A")
    on = age if stretch is None else getattr(age, stretch[0])(*stretch[1:])
    return [age, area, sg.interaction(on, area, name=name)]


def _level_lambdas(*parameters):
    terms = ("DrivAge", f"{PAIR}[B]", f"{PAIR}[C]")
    return {f"{p}:{term}#wiggle": 3.0 for p in parameters for term in terms}


@pytest.fixture(scope="module")
def fitted(book):
    """The stretch declared once and used in both parameters, fitted once per configuration."""
    X, y = book
    fits = {}

    def fit(discrete=False, method="fit_reml"):
        if (discrete, method) not in fits:
            family, terms = sg.GammaLS(), _by_level()
            model = sg.SuperLSS(
                family, family.mean(*terms), family.scale(*terms), discrete=discrete
            )
            options = {"lambdas": _level_lambdas("mean", "scale")} if method == "fit" else {}
            fits[discrete, method] = getattr(model, method)(X, y, **options)
        return fits[discrete, method]

    return fit


PATHS = [(d, m) for d in (False, True) for m in ("fit", "fit_reml")]
OUTSIDE = [30.0, 31.0, 45.0, 90.0, 120.0]


@pytest.mark.parametrize("discrete, method", PATHS)
def test_each_parameters_interaction_is_exactly_one_outside_the_stretch(
    book, fitted, discrete, method
):
    """Zero on the link scale at 30, beyond it and beyond the training range: where the
    parameter is predicted, in the design its standard errors read, and on the fit's own rows."""
    X, _ = book
    model = fitted(discrete, method)
    old = (X["DrivAge"] >= 30.0).to_numpy()
    for parameter in ("mean", "scale"):
        for level in ("B", "C"):
            rows = _new(DrivAge=OUTSIDE, Area=level)
            assert not _own(model, parameter, PAIR, rows).any()
            assert not _design(model, parameter, PAIR, rows).any()
        assert not _training(model, parameter, PAIR)[old].any()
        np.testing.assert_allclose(
            _training(model, parameter, PAIR), _own(model, parameter, PAIR, X), rtol=0, atol=1e-9
        )
    _agrees_with_the_fit(model, X)


@pytest.mark.parametrize("discrete, method", PATHS)
def test_a_loading_inside_the_stretch_is_fitted_in_each_parameter(fitted, discrete, method):
    """Below 26 area B has a further 1.6 on the mean and 1.8 on the CV; an empty block, or
    one that left either parameter out, cannot say so."""
    model = fitted(discrete, method)
    young = _new(DrivAge=np.arange(18.0, 26.0), Area="B")
    assert 1.3 <= np.exp(_own(model, "mean", PAIR, young)).mean() <= 1.9
    assert 1.4 <= np.exp(_own(model, "scale", PAIR, young)).mean() <= 2.3
    for parameter in ("mean", "scale"):
        near, inside = _own(model, parameter, PAIR, _new(DrivAge=[29.999, 29.0], Area="B"))
        assert abs(near) < 1e-6 < abs(inside)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("partner", ["Area", "DrivAge"], ids=["by_level", "tensor"])
@pytest.mark.parametrize("stretch", [("within", 6.0, 11.0), ("above", 11.0), ("below", 6.0)])
def test_the_training_design_is_zero_outside_for_any_coefficients(
    frame, stretch, partner, discrete
):
    """On a continuous column in few bins, with a row on each end and unequal weights."""
    rng = np.random.default_rng(3)
    X = frame.iloc[:1500].assign(VehPower=rng.uniform(4.0, 15.0, size=1500))
    X.loc[X.index[:2], "VehPower"] = [6.0, 11.0]
    weight = np.where(np.arange(len(X)) % 3 == 0, 4.0, 0.5)
    power = sg.s("VehPower", k=8)
    other = sg.cat("Area", base="A") if partner == "Area" else sg.s("DrivAge", k=6)
    on = getattr(power, stretch[0])(*stretch[1:])
    family = sg.GammaLS()
    # Fixed lambdas suffice: the check tests the design columns with synthetic coefficients.
    model = sg.SuperLSS(
        family,
        family.mean(power, other),
        family.scale(power, other, sg.interaction(on, other)),
        discrete=discrete,
        n_bins=8,
    ).fit(X, _gamma(np.ones(len(X)), -np.ones(len(X)), 4), sample_weight=weight, lambdas=3.0)
    name = f"VehPower:{partner}"
    width = len(_columns(model, "scale", name)[1])
    eta = _training(model, "scale", name, np.linspace(1.0, 2.0, width))
    x = X["VehPower"].to_numpy()
    lo, hi = {"within": stretch[1:], "above": (stretch[1], np.inf), "below": (-np.inf, stretch[1])}[
        stretch[0]
    ]
    active = (x > lo) & (x < hi) & (X["Area"] != "A" if partner == "Area" else True)
    assert not eta[~active].any()
    assert np.count_nonzero(eta[active]) > 0.99 * active.sum()


def test_a_parameter_declared_on_the_whole_term_does_not_take_the_stretch(book):
    """The mean interacts below 30 and the CV on every age: the CV's interaction is not cut
    at 30, and nothing in its reports says it is."""
    X, y = book
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(*_by_level()), family.scale(*_by_level(None)))
    model.fit_reml(X, y)
    old = _new(DrivAge=np.arange(30.0, 91.0), Area="B")
    assert not _own(model, "mean", PAIR, old).any()
    assert np.abs(_own(model, "scale", PAIR, old)).max() > 0.05
    assert _spec(model, "scale", PAIR).stretch_text() is None
    assert _notes(model, "mean")[f"{PAIR}[B]"] == YOUNG
    assert not any("DrivAge below" in note for note in _notes(model, "scale").values())
    assert model.term_test("scale", f"{PAIR}[B]").note == ""


# ── What the reports say ──────────────────────────────────────────────────────


def test_every_report_says_where_the_interaction_applies(fitted):
    model = fitted()
    for parameter in ("mean", "scale"):
        notes = _notes(model, parameter)
        assert notes[f"{PAIR}[B]"] == notes[f"{PAIR}[C]"] == YOUNG
        assert notes["DrivAge"] == notes["Area"] == notes["(intercept)"] == ""
        test = model.term_test(parameter, f"{PAIR}[B]")
        assert test.note == test.to_json()["note"] == YOUNG
        assert model.term_test(parameter, "Area").note == ""
    records = model.summary().to_dict("records")
    assert [row["note"] == YOUNG for row in records] == [":Area[" in row["term"] for row in records]


def test_the_reports_use_the_interactions_name_and_the_ends_the_fit_kept(book):
    X, y = book
    family = sg.GammaLS()
    terms = _by_level(("within", 10, 30), name="young by area")
    model = sg.SuperLSS(family, family.mean(*terms[:2]), family.scale(*terms))
    with pytest.warns(UserWarning, match=r"'young by area': within\(10, 30\) starts below"):
        model.fit_reml(X, y)
    assert _notes(model, "scale")["young by area[B]"] == YOUNG
    assert model.term_test("scale", "young by area[C]").note == YOUNG
    assert not _own(model, "scale", "young by area", _new(DrivAge=OUTSIDE, Area="B")).any()


def test_a_note_keeps_what_else_the_row_says(book):
    """A fit stopped before it converged says so on every row, after the stretch."""
    from superglm.diagnostics.convergence import ConvergenceWarning

    X, y = book
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(*_by_level()), family.scale())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X, y, lambdas=_level_lambdas("mean"), max_inner_iter=1)
        notes = _notes(model, "mean")
    assert notes[f"{PAIR}[B]"].startswith(f"{YOUNG}; fit not converged")
    assert notes["Area"].startswith("fit not converged")


def test_a_saved_model_keeps_the_stretch(book, fitted):
    X, _ = book
    model = fitted(True, "fit_reml")
    loaded = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(
        loaded.predict_parameters(X), model.predict_parameters(X), rtol=1e-12
    )
    for parameter in ("mean", "scale"):
        assert not _own(loaded, parameter, PAIR, _new(DrivAge=OUTSIDE, Area="B")).any()
        assert _own(loaded, parameter, PAIR, _new(DrivAge=[20.5], Area="B")).all()
    notes = loaded.summary(X_train=X)
    assert set(notes.loc[notes["term"] == f"{PAIR}[B]", "note"]) == {YOUNG}


def test_each_fold_places_the_stretch_on_its_own_rows(book):
    from sklearn.model_selection import KFold

    X, y = book
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(*_by_level()), family.scale())
    cv = KFold(2, shuffle=True, random_state=0)
    folds = sg.cross_validate(model, X, y, cv=cv, return_estimators=True)
    for fold in folds.estimators:
        assert not _own(fold, "mean", PAIR, _new(DrivAge=OUTSIDE, Area="B")).any()
        assert _own(fold, "mean", PAIR, _new(DrivAge=[20.0, 25.0, 29.0], Area="B")).all()
        assert _spec(fold, "mean", PAIR).stretch_text() == YOUNG


def test_a_repair_of_a_parent_leaves_the_interaction_on_its_stretch(book):
    """A rule the age curve breaks is repaired after the fit; the interaction keeps its
    coefficients, and so its zero from 30 up."""
    X, y = book
    family = sg.GammaLS()
    terms = _by_level(constraint=sg.Constraint.postfit.increasing)
    model = sg.SuperLSS(family, family.mean(*terms), family.scale()).fit_reml(X, y)
    young = _new(DrivAge=np.arange(18.0, 30.0), Area="B")
    before = _own(model, "mean", PAIR, young)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.apply_shape_postfit()
        notes = _notes(model, "mean")
    assert "mean:DrivAge" in model._require_fitted().fit_state.hand_edit.repaired_terms
    np.testing.assert_allclose(_own(model, "mean", PAIR, young), before, rtol=0, atol=1e-12)
    assert before.all()
    assert not _own(model, "mean", PAIR, _new(DrivAge=OUTSIDE, Area="B")).any()
    assert notes[f"{PAIR}[B]"] == YOUNG and "repaired after the fit" in notes["DrivAge"]


def test_a_rule_on_a_parent_binds_its_own_curve_alone(book):
    """The mean falls with age and its rule says it rises: area A's curve keeps the rule and
    B's interaction its loading. The rule leaves no corrected covariance to form, which a
    test's note says after the stretch."""
    from superglm.diagnostics.convergence import ConvergenceWarning

    X, y = book
    family = sg.GammaLS()
    terms = _by_level(constraint=sg.Constraint.fit.increasing)
    model = sg.SuperLSS(family, family.mean(*terms), family.scale()).fit_reml(X, y)
    base = np.asarray(model.predict_link(_new(DrivAge=np.arange(18.0, 91.0))))[:, 0]
    assert np.diff(base).min() >= -1e-9
    assert not _own(model, "mean", PAIR, _new(DrivAge=OUTSIDE, Area="B")).any()
    young = _new(DrivAge=np.arange(18.0, 26.0), Area="B")
    assert np.exp(_own(model, "mean", PAIR, young)).mean() >= 1.3
    with pytest.warns(ConvergenceWarning):
        test = model.term_test("mean", f"{PAIR}[B]", covariance="corrected")
    assert test.note == f"{YOUNG}; corrected covariance unavailable: fixed shown"


def test_the_editor_refits_another_term_and_the_interaction_on_its_stretch(book):
    """The editor changes no parent of the interaction. A change to the CV's own age curve
    refits the mean too, its interaction on the stretch again."""
    from superglm.editor import edit
    from superglm.editor.errors import EditorValueError

    X, y = book
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(*_by_level()), family.scale(sg.s("DrivAge", k=6)))
    session = edit(model.fit_reml(X, y), train_data=(X, y))
    knots = {"count": 5, "strategy": "uniform"}
    with pytest.raises(EditorValueError, match=rf"used by interaction\(s\): mean:{PAIR}"):
        session.stage_structural("knots", "mean:DrivAge", knots)
    session.stage_structural("knots", "scale:DrivAge", knots)
    session.refit_pending()
    refit = session.model.lss
    assert refit is not model and _notes(refit, "mean")[f"{PAIR}[B]"] == YOUNG
    assert not _own(refit, "mean", PAIR, _new(DrivAge=OUTSIDE, Area="B")).any()
    young = _new(DrivAge=np.arange(18.0, 26.0), Area="B")
    assert 1.3 <= np.exp(_own(refit, "mean", PAIR, young)).mean() <= 1.9


def test_a_rating_table_leaves_out_a_parameter_with_an_interaction_on_a_stretch(book, fitted):
    """SuperLSS exports no curve-by-level or tensor interaction, on a stretch or not."""
    X, _ = book
    with pytest.raises(ValueError, match="'DrivAge:Area' is a SplineCategorical.*no exact rating"):
        fitted().rating_table_payload(X)


# ── A tensor: either term on a stretch, or both ───────────────────────────────


@pytest.fixture(scope="module")
def surface_book(frame):
    """Gamma, log links. The mean rises 3% a unit of power at every age. Below 26 a power
    from 14 up has 2.5 times the CV; the loading fades to nothing at age 30 and at power 11."""
    age, power = frame["DrivAge"].to_numpy(), frame["VehPower"].to_numpy()
    log_mean = 1.0 + 0.5 * np.exp(-(age - 18.0) / 12.0) + 0.03 * (power - 9.5)
    log_cv = -1.0 + np.log(2.5) * _fade(age) * _fade(power, 14.0, 11.0)
    return frame, _gamma(log_mean, log_cv, 2)


SURFACE_LAMBDAS = {
    **{f"{p}:{term}#wiggle": 3.0 for p in ("mean", "scale") for term in ("DrivAge", "VehPower")},
    f"scale:{SURFACE}#margin_DrivAge": 3.0,
    f"scale:{SURFACE}#margin_VehPower": 3.0,
}


@pytest.fixture(scope="module")
def surfaces(surface_book):
    """The mean on the two curves alone; the CV with their tensor on a stretch."""
    X, y = surface_book
    fits = {}

    def fit(on_age=None, on_power=("above", 11), discrete=False, method="fit_reml"):
        key = (on_age, on_power, discrete, method)
        if key not in fits:
            age, power = sg.s("DrivAge", k=7), sg.s("VehPower", k=7)
            sides = [
                term if on is None else getattr(term, on[0])(*on[1:])
                for term, on in ((age, on_age), (power, on_power))
            ]
            family = sg.GammaLS()
            model = sg.SuperLSS(
                family,
                family.mean(age, power),
                family.scale(age, power, sg.interaction(*sides)),
                discrete=discrete,
            )
            options = {"lambdas": SURFACE_LAMBDAS} if method == "fit" else {}
            fits[key] = getattr(model, method)(X, y, **options)
        return fits[key]

    return fit


@pytest.mark.parametrize(
    "discrete, method", [(False, "fit_reml"), (True, "fit_reml"), (True, "fit")]
)
def test_a_tensor_on_a_stretch_of_its_second_term(surfaces, surface_book, discrete, method):
    """The age margin stays centred, so the loading reads as young against old above 11."""
    X, _ = surface_book
    model = surfaces(discrete=discrete, method=method)
    weak = _new(DrivAge=[20.0, 20.0, 45.0, 90.0, 20.0], VehPower=[4.0, 8.0, 11.0, 2.0, 11.0])
    assert not _own(model, "scale", SURFACE, weak).any()
    assert not _design(model, "scale", SURFACE, weak).any()
    low = (X["VehPower"] <= 11.0).to_numpy()
    width = len(_columns(model, "scale", SURFACE)[1])
    rows = _training(model, "scale", SURFACE, np.linspace(1.0, 2.0, width))
    assert not rows[low].any() and np.count_nonzero(rows[~low]) > 0.99 * (~low).sum()
    young, old = _own(model, "scale", SURFACE, _new(DrivAge=[20.0, 60.0], VehPower=14.5))
    assert young - old >= np.log(1.4)
    assert _notes(model, "scale")[SURFACE] == STRONG
    _agrees_with_the_fit(model, X)


def test_a_parameter_without_the_interaction_does_not_show_the_stretch(surfaces):
    """The mean declares the two curves alone: it has no interaction, its rows carry no
    note, and power moves it by one amount at every age, above 11 as below."""
    model = surfaces()
    fitted = model._require_fitted()
    assert not any(name.startswith(f"mean:{SURFACE}") for name in fitted.layout.term_slices)
    assert set(_notes(model, "mean").values()) == {""}
    ages = np.array([20.0, 28.0, 45.0, 80.0])
    strong = np.asarray(model.predict_link(_new(DrivAge=ages, VehPower=14.5)))[:, 0]
    weak = np.asarray(model.predict_link(_new(DrivAge=ages, VehPower=6.0)))[:, 0]
    np.testing.assert_allclose(strong - weak, (strong - weak)[0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_a_tensor_on_stretches_of_both_terms(surfaces, surface_book, discrete):
    """Neither margin is centred: the interaction is the loading inside the rectangle itself."""
    X, _ = surface_book
    model = surfaces(on_age=("below", 30), discrete=discrete)
    outside = _new(
        DrivAge=[35.0, 20.0, 35.0, 30.0, 20.0, 120.0], VehPower=[14.0, 8.0, 8.0, 14.0, 11.0, 2.0]
    )
    assert not _own(model, "scale", SURFACE, outside).any()
    inside = ((X["DrivAge"] < 30.0) & (X["VehPower"] > 11.0)).to_numpy()
    assert not _training(model, "scale", SURFACE)[~inside].any()
    loading = np.exp(
        _own(model, "scale", SURFACE, _new(DrivAge=np.arange(18.0, 26.0), VehPower=14.5))
    )
    assert 1.6 <= loading.mean() <= 3.4
    assert _notes(model, "scale")[SURFACE] == f"{YOUNG}; {STRONG}"
    _agrees_with_the_fit(model, X)


def test_a_rectangle_no_row_lies_in_is_fitted_and_named(surface_book):
    """No row is below 30 and above 11 at once: the fit finishes, the interaction stays at
    exactly 1.0, and its row says the data do not determine it."""
    X, y = surface_book
    keep = ~((X["DrivAge"] < 30.0) & (X["VehPower"] > 11.0)).to_numpy()
    age, power = sg.s("DrivAge", k=7), sg.s("VehPower", k=7)
    family = sg.GammaLS()
    model = sg.SuperLSS(
        family,
        family.mean(age, power),
        family.scale(age, power, sg.interaction(age.below(30), power.above(11))),
    ).fit_reml(X[keep], y[keep])
    note = _notes(model, "scale")[SURFACE]
    assert note.startswith(f"{YOUNG}; {STRONG}. No row lies on both stretches at once")
    assert "the data do not determine this interaction" in note
    assert not _own(model, "scale", SURFACE, _new(DrivAge=[20.0, 25.0], VehPower=14.0)).any()


# ── A stretch of an ordered term ──────────────────────────────────────────────


@pytest.fixture(scope="module")
def band_book(frame):
    """Gamma, log links, bands B1 to B6. Area B has 1.1 times A's mean in every band and a
    further 1.5, 1.4 and 1.3 in B1, B2 and B3. In those three bands a power of 14.5 also has
    2.5 times the CV of a power of 6."""
    score = frame["Band"].str[1].astype(int).to_numpy()
    in_b, power = (frame["Area"] == "B").to_numpy(), frame["VehPower"].to_numpy()
    low = score <= 3
    log_mean = 1.0 + 0.1 * score + in_b * (np.log(1.1) + low * np.log(1.6 - 0.1 * score))
    log_cv = -1.0 + low * np.log(2.5) * (power - 9.5) / 8.5
    return frame, _gamma(log_mean, log_cv, 3)


BAND_LAMBDAS = {
    "mean:Band#wiggle": 3.0,
    f"mean:{BAND_PAIR}[B]#wiggle": 3.0,
    f"mean:{BAND_PAIR}[C]#wiggle": 3.0,
    "scale:Band#wiggle": 3.0,
    "scale:VehPower#wiggle": 3.0,
    f"scale:{BAND_SURFACE}#margin_Band": 3.0,
    f"scale:{BAND_SURFACE}#margin_VehPower": 3.0,
}


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_stretch_of_an_ordered_term_in_each_parameter(band_book, method):
    """A curve by levels in the mean and a tensor in the CV, each on the bands up to B3. The
    named band is inside; B4 to B6 are exactly 1.0."""
    X, y = band_book
    band = sg.term("Band", sg.OrderedCategorical(order=BANDS, basis=Spline(k=5)))
    area, power = sg.cat("Area", base="A"), sg.s("VehPower", k=6)
    family = sg.GammaLS()
    model = sg.SuperLSS(
        family,
        family.mean(band, area, sg.interaction(band.below("B3"), area)),
        family.scale(band, power, sg.interaction(band.below("B3"), power)),
    )
    getattr(model, method)(X, y, **({"lambdas": BAND_LAMBDAS} if method == "fit" else {}))
    high, low = ["B4", "B5", "B6"], ["B1", "B2", "B3"]
    for level in ("B", "C"):
        assert not _own(model, "mean", BAND_PAIR, _new(Band=high, Area=level)).any()
        assert not _design(model, "mean", BAND_PAIR, _new(Band=high, Area=level)).any()
    for strength in (5.0, 9.0, 14.5):
        assert not _own(model, "scale", BAND_SURFACE, _new(Band=high, VehPower=strength)).any()
    in_low = X["Band"].isin(low).to_numpy()
    assert not _training(model, "mean", BAND_PAIR)[~in_low].any()
    assert not _training(model, "scale", BAND_SURFACE)[~in_low].any()
    loading = np.exp(_own(model, "mean", BAND_PAIR, _new(Band=low, Area="B")))
    np.testing.assert_allclose(loading, [1.5, 1.4, 1.3], rtol=0.2)
    assert loading.min() >= 1.15
    strong = _own(model, "scale", BAND_SURFACE, _new(Band=low, VehPower=14.5))
    weak = _own(model, "scale", BAND_SURFACE, _new(Band=low, VehPower=6.0))
    assert np.log(1.6) <= (strong - weak).min() and (strong - weak).max() <= np.log(3.8)
    assert _notes(model, "mean")[f"{BAND_PAIR}[B]"] == LOW_BANDS
    assert _notes(model, "scale")[BAND_SURFACE] == LOW_BANDS
    _agrees_with_the_fit(model, X)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_a_set_of_levels_is_the_set_named_where_a_level_has_no_rows(band_book, discrete):
    """B1 is declared, lies outside the set and has no row: each parameter's interaction is
    still exactly 1.0 there."""
    X, y = band_book
    rows = (X["Band"] > "B1").to_numpy()
    band = sg.term("Band", sg.OrderedCategorical(order=BANDS, basis=Spline(k=5)))
    area, power, some = sg.cat("Area", base="A"), sg.s("VehPower", k=6), band.within("B2", "B4")
    family = sg.GammaLS()
    model = sg.SuperLSS(
        family,
        family.mean(band, area, sg.interaction(some, area)),
        family.scale(band, power, sg.interaction(some, power)),
        discrete=discrete,
    ).fit_reml(X[rows], y[rows])
    for parameter, name, partner in (
        ("mean", BAND_PAIR, {"Area": "B"}),
        ("scale", BAND_SURFACE, {"VehPower": 14.5}),
    ):
        outside, inside = _new(Band=["B1", "B5", "B6"], **partner), _new(Band=["B3"], **partner)
        assert not _own(model, parameter, name, outside).any()
        assert not _design(model, parameter, name, outside).any()
        assert _own(model, parameter, name, inside).all()
        note = next(v for k, v in _notes(model, parameter).items() if str(k).startswith(name))
        assert note == "on Band within 'B2' to 'B4': 1.0 for every other level"


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("parameter", ["mean", "scale"])
def test_a_set_of_two_levels_crossed_with_a_stretch_converges(band_book, parameter, discrete):
    """Two levels carry a straight line, which the second-derivative penalty leaves alone: that
    margin has no penalty for REML to weigh."""
    X, y = band_book
    band = sg.term("Band", sg.OrderedCategorical(order=BANDS, basis=Spline(k=5)))
    age = sg.s("DrivAge", k=5)
    crossed = [band, age, sg.interaction(age.within(20, 40), band.below("B2"))]
    family = sg.GammaLS()
    terms = {"mean": [band], "scale": [], parameter: crossed}
    model = sg.SuperLSS(
        family, family.mean(*terms["mean"]), family.scale(*terms["scale"]), discrete=discrete
    ).fit_reml(X, y)
    assert model.result_.converged
    name = "DrivAge:Band"
    outside = _new(DrivAge=[20.0, 30.0, 40.0, 70.0], Band=["B1", "B3", "B2", "B1"])
    assert not _own(model, parameter, name, outside).any()
    _agrees_with_the_fit(model, X)


# ── What SuperLSS adds: repeated pairs, ranged and selecting parents ──────────


def test_two_stretches_of_one_pair_in_one_parameter_are_not_a_repeated_pair(book):
    X, y = book
    age, area = sg.s("DrivAge", k=8), sg.cat("Area", base="A")
    pairs = [
        sg.interaction(age.below(30), area, name="young"),
        sg.interaction(age.above(70), area, name="old"),
    ]
    family = sg.GammaLS()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sg.SuperLSS(family, family.mean(age, area, *pairs), family.scale())
        model.fit_reml(X, y)
    assert not _own(model, "mean", "young", _new(DrivAge=OUTSIDE, Area="B")).any()
    assert not _own(model, "mean", "old", _new(DrivAge=[18.0, 40.0, 70.0], Area="B")).any()
    assert np.exp(_own(model, "mean", "young", _new(DrivAge=[20.0], Area="B")))[0] >= 1.3
    notes = _notes(model, "mean")
    assert notes["young[B]"] == YOUNG and notes["old[B]"] == "on DrivAge above 70: 1.0 up to 70"


def test_sets_of_levels_that_overlap_are_fitted(band_book):
    X, y = band_book
    band = sg.term("Band", sg.OrderedCategorical(order=BANDS, basis=Spline(k=5)))
    area = sg.cat("Area", base="A")
    pairs = [
        sg.interaction(band.below("B4"), area, name="low"),
        sg.interaction(band.above("B3"), area, name="high"),
    ]
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(band, area, *pairs), family.scale()).fit_reml(X, y)
    assert model.result_.converged
    assert not _own(model, "mean", "low", _new(Band=["B5", "B6"], Area="B")).any()
    assert not _own(model, "mean", "high", _new(Band=["B1", "B2"], Area="B")).any()
    ratio = model.predict(_new(Band=BANDS, Area="B")) / model.predict(_new(Band=BANDS))
    np.testing.assert_allclose(ratio, 1.1 * np.array([1.5, 1.4, 1.3, 1.0, 1.0, 1.0]), rtol=0.2)


def test_one_stretch_declared_twice_in_a_parameter_is_refused():
    """SuperLSS keeps a repeated pair on whole terms with a warning, as it always fitted
    them. It never fitted a stretch, so a repeated one is refused where it is declared."""
    age, area = sg.s("DrivAge", k=8), sg.cat("Area", base="A")
    pairs = [sg.interaction(age.below(30), area, name=name) for name in ("one", "two")]
    family = sg.GammaLS()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(
            ValueError, match="'one' and 'two' are both .* and the same stretch.*; declare one"
        ):
            family.mean(age, area, *pairs)


def test_a_stretch_of_a_parent_with_polynomial_ranges_is_refused(book):
    """SuperLSS takes such a parent into an interaction on the whole term, not on a stretch."""
    from superglm.features._spline_ranges import PolynomialRange

    X, y = book
    ranged = Spline(kind="bs", k=8, polynomial_ranges=[PolynomialRange(60.0, 90.0, degree=1)])
    age, area = sg.term("DrivAge", ranged), sg.cat("Area", base="A")
    family = sg.GammaLS()
    model = sg.SuperLSS(
        family, family.mean(age, area, sg.interaction(age.below(30), area)), family.scale()
    )
    with pytest.raises(NotImplementedError, match="a stretch needs.*'DrivAge' has polynomial"):
        model.fit_reml(X, y)


def test_a_parent_that_selects_fits_on_a_stretch(book):
    X, y = book
    family = sg.GammaLS()
    terms = _by_level(select=True)
    model = sg.SuperLSS(family, family.mean(*terms), family.scale(terms[0])).fit_reml(X, y)
    assert not _own(model, "mean", PAIR, _new(DrivAge=OUTSIDE, Area="B")).any()
    young = _new(DrivAge=np.arange(18.0, 26.0), Area="B")
    assert 1.3 <= np.exp(_own(model, "mean", PAIR, young)).mean() <= 1.9
    _agrees_with_the_fit(model, X)


def test_a_level_with_no_row_outside_the_stretch_is_named(book):
    """Area C has no row from 30 up, so nothing tells its own relativity from its interaction."""
    X, y = book
    keep = ~((X["Area"] == "C") & (X["DrivAge"] >= 30.0)).to_numpy()
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(*_by_level()), family.scale())
    model.fit_reml(X[keep], y[keep])
    note = _notes(model, "mean")[f"{PAIR}[C]"]
    assert note.startswith(f"{YOUNG}. Area 'C' has no row outside the stretch")
    assert "the data do not determine its relativity there" in note
    assert not _own(model, "mean", PAIR, _new(DrivAge=OUTSIDE, Area="C")).any()


def test_a_base_with_no_row_inside_the_stretch_is_named(book):
    """A is the base, with no row below 30: each parameter's interaction says so."""
    X, y = book
    keep = ~((X["Area"] == "A") & (X["DrivAge"] < 30.0)).to_numpy()
    family, terms = sg.GammaLS(), _by_level()
    model = sg.SuperLSS(family, family.mean(*terms), family.scale(*terms))
    model.fit_reml(X[keep], y[keep])
    for parameter in ("mean", "scale"):
        for level in ("B", "C"):
            assert _notes(model, parameter)[f"{PAIR}[{level}]"] == (
                f"{YOUNG}. Area 'A', the base, has no row inside the stretch, so the data do "
                "not separate this interaction from the DrivAge curve there"
            )
        assert not _own(model, parameter, PAIR, _new(DrivAge=OUTSIDE, Area="B")).any()


# ── A level whose responses all sit at zero over a range ──────────────────────


@pytest.fixture(scope="module")
def count_book(frame):
    """Negative binomial counts, log links, theta 2. Area B is 1.1 against A at every age and
    a further 1.5 below 26 that fades to nothing at 30."""
    age, in_b = frame["DrivAge"].to_numpy(), (frame["Area"] == "B").to_numpy()
    mean = np.exp(0.3 + 0.6 * np.exp(-(age - 18.0) / 12.0) + in_b * np.log(1.1 + 0.5 * _fade(age)))
    return frame, np.random.default_rng(5).negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)


def _taper(x, held, end):
    """1 at ``held``, 0 at ``end`` and beyond, with no slope at either."""
    s = np.clip((np.asarray(x, dtype=float) - held) / (end - held), 0.0, 1.0)
    return (1.0 - s) ** 2 * (1.0 + 2.0 * s)


def _without_claims(count_book, empty, *, in_theta=False, **options):
    """A fit where B has no claim at the ages ``empty``, and its separation warnings."""
    X, y = count_book
    y = np.where((X["Area"] == "B") & X["DrivAge"].between(*empty), 0.0, y)
    family, terms = sg.NegativeBinomialLS(), _by_level(k=10)
    theta = family.theta(*terms) if in_theta else family.theta()
    model = sg.SuperLSS(family, family.mean(*terms), theta, **options)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y)
    return model, [str(w.message) for w in caught if issubclass(w.category, SeparationWarning)]


def test_no_claim_up_to_a_faded_end_is_held_and_tapered_in_each_parameter(count_book):
    """B has no claim on 26 to 29 under below(30). In the mean and in theta its curve keeps
    its value at 25, the last age with a claim, tapered to exactly 1.0 at 30 with no step."""
    X, _ = count_book
    read = ~((X["Area"] == "B") & X["DrivAge"].between(26, 29)).to_numpy()
    model, (message,) = _without_claims(count_book, (26, 29), in_theta=True)
    held = [row for row in message.splitlines() if "level 'B'" in row]
    assert len(held) == 2 and all(
        row.endswith(
            "every response 0): held at its value at DrivAge 25 and tapered to 1.0 at DrivAge 30, "
            "its rows left out of the fit"
        )
        for row in held
    )
    ages = np.linspace(25.0, 30.0, 201)
    for parameter in ("mean", "theta"):
        assert _spec(model, parameter, PAIR)._level_clip == {"B": (-np.inf, 25.0)}
        at_claim = _own(model, parameter, PAIR, _new(DrivAge=[25.0], Area="B"))[0]
        curve = _own(model, parameter, PAIR, _new(DrivAge=ages, Area="B"))
        # One basis row scaled by the taper: a few roundings of a sum of a few O(1) terms.
        np.testing.assert_allclose(curve, _taper(ages, 25.0, 30.0) * at_claim, rtol=0, atol=1e-12)
        # B's theta is A's, so once its claim-free rows have left its curve there is zero.
        assert parameter == "theta" or abs(at_claim) > 0.05
        assert not _own(model, parameter, PAIR, _new(DrivAge=OUTSIDE, Area="B")).any()
        # The fit read the same curve on its own rows.
        own = _own(model, parameter, PAIR, X[read])
        np.testing.assert_allclose(_training(model, parameter, PAIR), own, rtol=0, atol=1e-9)
        note = _notes(model, parameter)[f"{PAIR}[B]"]
        assert note.startswith(f"{YOUNG}. Area 'B' has every response 0 on DrivAge 26 to 29")
        assert note.endswith("tapered to 1.0 at DrivAge 30, its rows left out of the fit")
    _agrees_with_the_fit(model, X[read])


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_no_claim_from_an_open_end_is_held_flat(count_book, discrete):
    """B has no claim on 18 to 21, where below(30) reaches the edge of the data: its curve
    keeps its value at 22 there, as a whole-term interaction's does in SuperLSS."""
    model, (message,) = _without_claims(count_book, (18, 21), discrete=discrete)
    line = next(row for row in message.splitlines() if "level 'B'" in row)
    assert line.endswith(
        "every response 0): held at its value at DrivAge 22, its rows left out of the fit"
    )
    assert "tapered" not in message
    at_claim = _own(model, "mean", PAIR, _new(DrivAge=[22.0], Area="B"))[0]
    flat = _own(model, "mean", PAIR, _new(DrivAge=[10.0, 18.0, 19.5, 21.0], Area="B"))
    # One basis row four times: equal but for the rounding of each row's own product.
    np.testing.assert_allclose(flat, at_claim, rtol=0, atol=1e-12)
    assert abs(at_claim) > 0.05
    assert not _own(model, "mean", PAIR, _new(DrivAge=OUTSIDE, Area="B")).any()


def test_separation_ignored_leaves_the_curve_free_on_a_stretch(count_book):
    model, messages = _without_claims(count_book, (26, 29), separation="ignore")
    spec = _spec(model, "mean", PAIR)
    assert messages == [] and spec._level_clip == {} and spec.stretch_text() == YOUNG
    assert not _own(model, "mean", PAIR, _new(DrivAge=OUTSIDE, Area="B")).any()


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("case", ["row", "claim", "whole"])
def test_a_level_at_one_value_fits_as_one_number(count_book, case, discrete):
    """B's rows, or its claims, are all at one value of the stretch. One number is all of its
    curve there is to fit, and the fit is that of a column holding it. On the whole term the
    curve is centred where it is held, so it is zero and the fit is that of no curve."""
    X, y = count_book
    if case == "whole":
        term, others = sg.s("DrivAge", kind="ps", k=8, m=3), X["DrivAge"] != 25.0
        of_term, held = term, pd.Series(False, index=X.index)
    else:
        term = sg.term("Band", sg.OrderedCategorical(order=BANDS, basis=Spline(kind="ps", k=5)))
        others, held = X["Band"].isin(["B2", "B3"]), X["Band"].isin(["B1", "B2", "B3"])
        of_term = term.below("B3")
    out = ((X["Area"] == "B") & others).to_numpy()
    keep = (X["Area"] != "C").to_numpy() & ~(out & (case == "row"))
    y = np.where(out, 0.0, y)[keep]
    X = X.assign(loading=(held & (X["Area"] == "B")).astype(float))[keep]
    read = ~out[keep]  # a fit leaves B's claim-free rows out: more than chance explains
    area, column = sg.cat("Area", base="A"), sg.term("loading", sg.Numeric())
    family = sg.NegativeBinomialLS()

    def fit(X, y, *loading):
        mean = family.mean(term, area, *loading)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SeparationWarning)
            return sg.SuperLSS(family, mean, family.theta(), discrete=discrete).fit_reml(X, y)

    curve = fit(X, y, sg.interaction(of_term, area))
    number = fit(X[read], y[read], *([] if case == "whole" else [column]))
    edf = number.result_.total_effective_df
    assert curve.result_.total_effective_df == pytest.approx(edf, abs=1e-3)
    np.testing.assert_allclose(curve.predict(X), number.predict(X), rtol=1e-4)
