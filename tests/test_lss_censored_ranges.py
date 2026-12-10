"""SuperLSS: a range of a level's curve whose every response is right-censored (issue #916).

Nothing there bounds the mean from above. The curve is held over the range and its rows are
left out of the fit, as over a range whose every response is 0.
"""

import ast
import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import SeparationWarning, SplineCategorical, SuperLSS
from superglm.distributional.observation import ResponseBounds

PAIR = "DrivAge:Area"

# Each family with a censored likelihood: its options, and its predictors' helpers, the first
# of which is the parameter a right-censored row bounds from below.
FAMILIES = {
    "negative binomial": (sg.NegativeBinomialLS, {}, ("mean", "theta")),
    "Tweedie": (sg.TweedieLSS, {}, ("mu", "phi", "p")),
    "gamma": (sg.GammaLS, {}, ("mean", "scale")),
    "Gaussian": (sg.GaussianLS, {}, ("location", "scale")),
    "log-normal mean": (sg.LogNormalLS, {}, ("mean", "scale")),
    "log-normal location": (sg.LogNormalLS, {"parametrisation": "location"}, ("location", "scale")),
    "generalized gamma": (sg.GeneralizedGammaLSS, {}, ("mean", "scale", "shape")),
    "Lomax": (sg.LomaxLSS, {}, ("scale", "shape")),
    "log-logistic": (sg.LogLogisticLSS, {}, ("scale", "shape")),
    "generalized Pareto": (sg.GeneralizedParetoLSS, {}, ("scale", "shape")),
    "two-piece normal": (sg.TwoPieceNormalLSS, {}, ("location", "scale", "skew")),
}


def frame(n=1500, seed=1):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 91, n).astype(float)
    return pd.DataFrame({"DrivAge": age, "Area": rng.choice(["A", "B"], n, p=[0.6, 0.4])}), rng


def responses(family, X, rng):
    """Responses of mean near 2, with 0s where the family has them."""
    mean = np.where(X["Area"] == "B", 1.3, 1.0) * np.exp(0.6 - 0.005 * (X["DrivAge"] - 50))
    if family == "negative binomial":
        return rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)
    if family == "Tweedie":
        claims = rng.poisson(2, len(X))
        return np.where(claims > 0, rng.gamma(np.maximum(2.0 * claims, 1.0), mean / 4), 0.0)
    if family in ("Gaussian", "two-piece normal"):
        return rng.normal(mean, 1.0)
    return np.asarray(mean * np.exp(rng.normal(-0.18, 0.6, len(X))))


def on(X, low, high, level="B"):
    return np.array((X["Area"] == level) & X["DrivAge"].between(low, high))


def declared(family="negative binomial", at=(0,), terms=None, **options):
    """The age curve, the level and a curve per level on the predictors ``at``."""
    make, settings, helpers = FAMILIES[family]
    made = make(**settings)
    if terms is None:
        pair = sg.interaction(SplineCategorical("DrivAge", "Area"))
        terms = (sg.s("DrivAge", n_knots=8), sg.cat("Area", base="A"), pair)
    predictors = [getattr(made, h)(*(terms if i in at else ())) for i, h in enumerate(helpers)]
    return SuperLSS(made, *predictors, **options)


def fitted(model, X, y, right, method="fit", side="right"):
    """The fit with the rows ``right`` censored, and its separation warnings' messages."""
    data = {"censored": np.where(right, side, "none")}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if method == "fit":  # one smoothing strength for every penalty, which the refusal names
            with pytest.raises(ValueError, match="names: ") as missing:
                model.fit(X, y, lambdas={}, **data)
            names = ast.literal_eval(str(missing.value).partition("names: ")[2])
            data["lambdas"] = dict.fromkeys(names, 5.0)
            caught.clear()
        getattr(model, method)(X, y, **data)
    return model, [str(w.message) for w in caught if w.category is SeparationWarning]


def spec(model, at=0):
    return model._model.compiled_predictors[at].compiled.interaction_specs[PAIR]


def ranges(model):
    return [(r.low, r.high, r.boundary) for c in spec(model)._separated_curves for r in c.ranges]


def without_the_rows(model, X, y, out, family):
    """The same model on the frame without the rows ``out``: ``model``'s knots, nothing held."""
    age = model._model.compiled_predictors[0].compiled.specs["DrivAge"]
    inner = age._knots[age.degree + 1 : -age.degree - 1]
    terms = (
        sg.s("DrivAge", knots=inner, boundary=(age._lo, age._hi)),
        sg.cat("Area", base="A"),
        sg.interaction(SplineCategorical("DrivAge", "Area")),
    )
    other = declared(family, terms=terms, separation="ignore")
    return fitted(other, X[~out].reset_index(drop=True), y[~out], np.zeros((~out).sum(), bool))[0]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_range_is_named_once_the_curve_held_and_the_rest_unmoved(family):
    X, rng = frame()
    past = on(X, 60, 90)
    y = np.where(past, 1.0, responses(family, X, rng))
    model, (message,) = fitted(declared(family), X, y, past)
    name = model._model.compiled_predictors[0].name
    assert (
        f"'{name}:{PAIR}', level 'B': DrivAge 60 to 90 ({past.sum()} rows, total weight "
        f"{past.sum()}, every response right-censored): held at its value at DrivAge 59, its rows "
        "left out of the fit"
    ) in message
    link = model._model.compiled_predictors[0].link
    ages = [59.0, 60.0, 75.0, 90.0]
    of_b, of_a = (
        link.link(
            model.predict_parameters(pd.DataFrame({"DrivAge": ages, "Area": level})).to_numpy()[
                :, 0
            ]
        )
        for level in "BA"
    )
    np.testing.assert_allclose(of_b - of_a, of_b[0] - of_a[0], atol=1e-8)
    other = without_the_rows(model, X, y, past, family)
    np.testing.assert_allclose(
        model.predict_parameters(X[~past]), other.predict_parameters(X[~past]), rtol=1e-5
    )


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_a_curve_on_the_scale_is_estimated_beside_the_range(discrete):
    """With the rows in, the held mean sends B's scale to 0.01 over the range, where it is 0.6."""
    X, rng = frame(3000)
    past = on(X, 60, 90)
    y = np.where(past, 2.0, responses("log-normal mean", X, rng))
    model, _ = fitted(
        declared("log-normal mean", (0, 1), discrete=discrete), X, y, past, "fit_reml"
    )
    ages = pd.DataFrame({"DrivAge": [30.0, 58.0, 75.0, 90.0], "Area": "B"})
    fit = model.predict_parameters(ages)
    np.testing.assert_allclose(fit["scale"], 0.6, rtol=0.25)
    np.testing.assert_allclose(
        fit["mean"], 1.3 * np.exp(0.6 - 0.005 * (ages["DrivAge"] - 50)), rtol=0.5
    )


@pytest.mark.parametrize("side", ["none", "left"])
@pytest.mark.parametrize("age", [58.0, 60.0])
def test_one_other_response_ends_the_range(age, side):
    """An observed one, or one known to be under its limit."""
    X, rng = frame()
    right = on(X, 60, 90)
    y = np.where(right, 1.0, responses("Gaussian", X, rng))
    one = np.flatnonzero(on(X, age, age))[0]
    right[one] = False
    model = declared("Gaussian")
    censored = np.where(right, "right", "none")
    censored[one] = side
    with pytest.warns(SeparationWarning, match="every response right-censored"):
        model.fit_reml(X, y, censored=censored)
    assert spec(model)._level_clip == {"B": (-np.inf, max(age, 59.0))}


def test_a_range_of_0s_and_right_censored_responses_is_named_as_both():
    X, rng = frame()
    y = np.where(on(X, 70, 90), 1.0, responses("negative binomial", X, rng))
    y[on(X, 50, 69)] = 0.0
    model, (message,) = fitted(declared(), X, y, on(X, 70, 90))
    assert ranges(model) == [(51.0, 90.0, "mixed censored")]
    assert "every response is 0 or right-censored" in message
    assert "every response 0 or right-censored): held at its value at DrivAge 50" in message


@pytest.mark.parametrize("level", ["B", "A"])
def test_a_range_the_scan_does_not_hold_is_named_where_the_curve_runs_up(level):
    """The natural spline leaves no curve that moves ages 18 to 30 alone, but hardly resists."""
    X, rng = frame(3000)
    low = on(X, 18, 30, level)
    y = np.where(low, 8.0, responses("gamma", X, rng))
    model, (message,) = fitted(declared("gamma"), X, y, low, "fit_reml")
    assert spec(model)._level_clip == {}
    assert "where every response is right-censored and the fitted curve goes below" in message
    assert (
        f"DrivAge 18 to 30 ({low.sum()} rows, total weight {low.sum()}, every response "
        "right-censored): driven to"
    ) in message


@pytest.mark.pins_behaviour
def test_a_curve_of_a_location_is_not_read_as_a_multiple():
    """Pins that no range is named as driven to a multiple of the prediction beside it where
    the link is the identity: a curve that moves by 5 there has not gone to 148 times its value."""
    X, rng = frame()
    peaks = np.where(X["Area"] == "B", 400.0 * np.cos((X["DrivAge"] - 40.0) / 4.0), 0.0)
    y = np.asarray(1000.0 + peaks + rng.normal(size=len(X)))
    terms = (
        sg.s("DrivAge", n_knots=24),
        sg.cat("Area", base="A"),
        sg.interaction(SplineCategorical("DrivAge", "Area")),
    )
    model, warned = fitted(
        declared("Gaussian", terms=terms), X, y, np.array(X["DrivAge"] == 40), "fit_reml"
    )
    assert not any("driven" in message for message in warned)
    assert not getattr(spec(model), "_responses", None)  # the rows' values, kept no longer


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("family", ["negative binomial", "gamma"])
def test_a_parameter_a_censored_row_does_not_bound_is_not_held(family):
    """Pins that a curve on the size or the scale is left free over the range: what a
    right-censored row says of each depends on the mean."""
    X, rng = frame()
    past = on(X, 60, 90)
    y = np.where(past, 1.0, responses(family, X, rng))
    model, _ = fitted(declared(family, at=(1,)), X, y, past)
    assert spec(model, 1)._level_clip == {} and spec(model, 1)._separated_curves == ()


@pytest.mark.parametrize("window", [(-np.inf, np.inf), (0.0, np.inf), (-np.inf, 9.0)])
@pytest.mark.parametrize("name", ["negative binomial", "Tweedie"])
def test_a_censored_row_bounds_the_mean_from_one_side(name, window):
    """``P(Y > 2)`` rises and ``P(Y <= 2)`` falls with the mean, whatever the window; 0s count."""
    family = FAMILIES[name][0]()
    flags = family.censored_recession(
        ResponseBounds.from_arrays(*np.tile(np.array(window)[:, None], 3), np.array([1, -1, 0]))
    )
    np.testing.assert_array_equal(flags[:, 0], [True, True, False])
    assert not flags[:, 1:].any()
    mean = np.geomspace(0.1, 20.0, 60)
    for rest in ((0.5, 1.5), (2.0, 1.3)):
        law = np.column_stack([mean, *(np.full(60, v) for v in rest[: flags.shape[1] - 1])])
        whole = family.log_window_probability(*window, law)
        assert np.all(np.diff(family.log_window_probability(2.0, window[1], law) - whole) > 0)
        assert np.all(np.diff(family.log_window_probability(window[0], 2.0, law) - whole) < 0)


def test_a_level_is_right_censored_only_where_every_response_is():
    """Responses above 1 are no boundary: an ``sz`` smooth keeps its coordinates beside them."""
    from superglm.diagnostics.separation import _separated_flags

    response = np.array([2.0, 3.0, 2.0, np.inf, np.inf])
    flags, _ = _separated_flags(
        np.array([0, 0, 1, 1, 2]), 3, response, np.ones(5), "right-censored"
    )
    np.testing.assert_array_equal(flags, [False, False, True])


def test_a_level_right_censored_where_the_base_is_need_not_make_up_for_it():
    from superglm.diagnostics.separation import LevelResponses, SeparatedRange

    r = SeparatedRange(low=18.0, high=30.0, n_rows=9, weight=9.0, boundary="right-censored")
    at = np.array([24.0])
    for side in (1, 0):
        held = LevelResponses(at, at, at, np.array([9]), np.array([9.0]), np.array([side]), 1.0)
        assert held.off_boundary_of(r) == (side == 0)
