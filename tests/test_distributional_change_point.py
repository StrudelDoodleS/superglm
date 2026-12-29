"""A SuperLSS fit finds its change points: on any parameter, and at one place on two."""

from __future__ import annotations

import copy
import json
import pickle
import subprocess
import sys
import textwrap
import warnings
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

import superglm as sg
from superglm.distributional.binding import bind_predictor
from superglm.distributional.model import fit_dense_distributional
from superglm.distributional.predictor import Predictor, ShapeConstraintIgnoredWarning
from superglm.distributional.solver import change_points, shape
from superglm.distributional.weights import WeightContract
from superglm.editor import EditorSession
from superglm.editor.lss.rules import rule_payload, term_rows
from superglm.features import _change_point_rows
from superglm.features import change_point as declarations
from superglm.solvers import change_point_search, constrained_qp

C = sg.Constraint.fit
FIXED = sg.LambdaPolicy.fixed
LAST = "Standard errors take the position as given and do not account for the search."
# One knot span of the splines below, whose input runs from 0 to 1.
SPAN = 1 / 9


def turn(p):
    return C.decreasing.below(p) & C.increasing.above(p)


def hump(p):
    return C.increasing.below(p) & C.decreasing.above(p)


def knee(p):
    return C.increasing.below(p) & C.flat.above(p)


def spline(rules, kind="ps", n_knots=8, **kwargs):
    return sg.Spline(kind=kind, n_knots=n_knots, constraint=rules, **kwargs)


def lss(family, discrete=False, **features):
    """``family`` with the named parameters' features, and an intercept for every other one."""
    terms = {name: [sg.term(*item) for item in held.items()] for name, held in features.items()}
    predictors = [bind_predictor(family, p.name, *terms.get(p.name, ())) for p in family.parameters]
    return sg.SuperLSS(family, *predictors, discrete=discrete)


def gamma(rules, on=("mean",), discrete=False, beside=None, **kwargs):
    """``rules`` on a spline of ``x`` in each of the parameters ``on``, beside ``z`` in the mean."""
    ruled = {name: {"x": spline(rules, **kwargs)} for name in on}
    ruled["mean"] = ruled.get("mean", {}) | {"z": sg.Spline(kind="ps", n_knots=4)} | (beside or {})
    return lss(sg.GammaLS(), discrete=discrete, **ruled)


TRUTHS = {
    "turn": lambda x: 3.0 * (x - 0.4) ** 2,
    "corner": lambda x: 1.2 * np.minimum(x, 0.6),
    "line": lambda x: 0.8 * x,
    "level": lambda x: 0.0 * x,
}


def gamma_book(truth="turn", on=("mean",), seed=1, n=1500):
    """``x`` on [0, 1], a normal ``z``, and gamma amounts whose mean or CV follows ``truth``."""
    rng = np.random.default_rng(seed)
    x, z = rng.uniform(size=n), rng.normal(size=n)
    curve = TRUTHS[truth](x)
    mean = np.exp(3.0 + 0.15 * z + ("mean" in on) * curve)
    cv = np.exp(-0.7 + ("scale" in on) * curve)
    return pd.DataFrame({"x": x, "z": z}), rng.gamma(1.0 / cv**2, mean * cv**2)


def fitted_by(model, X, y, method="fit_reml", **kwargs):
    if method == "fit_reml":
        return model.fit_reml(X, y, **kwargs)
    names = [f"{p.name}:{name}#wiggle" for p in model.predictors for name in p.features]
    return model.fit(X, y, lambdas=dict.fromkeys(names, 3.0), **kwargs)


def state(fitted):
    return fitted._model.fit_state


def criterion(fitted):
    """Return the comparison criterion at fixed smoothing: minus twice the penalised log-likelihood."""
    return -2.0 * state(fitted).solver_result.penalized_log_likelihood


def curve(fitted, parameter="mean", points=2001):
    """``x`` over its training range, and the linear predictor along it."""
    x = np.linspace(*fitted._training_frame["x"].agg(["min", "max"]), points)
    grid = pd.DataFrame({"x": x, "z": 0.0})
    return x, fitted.predict_link(grid)[parameter].to_numpy()


def sides(fitted, position, parameter="mean"):
    x, eta = curve(fitted, parameter)
    return eta[x <= position], eta[x >= position]


def typed_fits(fitted, point, build, X, y, **kwargs):
    """The model with each position inside the range typed, at the smoothing the search held."""
    held = dict(fitted.smoothing_parameters_)
    positions = fitted.change_point(point).candidates[1:-1]
    return {p: build(p).fit(X, y, lambdas=held, **kwargs) for p in positions}


def assert_best_of_the_typed(fitted, point, build, X, y, **kwargs):
    """No typed position fits better, and the fit is the one typed there: predictions and errors.

    The two ends of the range are left out: there a rule is left with no stretch.
    """
    found = fitted.change_point(point)
    typed = typed_fits(fitted, point, build, X, y, **kwargs)
    values = np.array([criterion(fit) for fit in typed.values()])
    assert found.position == list(typed)[int(np.argmin(values))]
    np.testing.assert_allclose(found.criterion[1:-1], values - values.min(), atol=1e-4)
    whole = -2.0 * state(typed[found.position]).solver_result.penalized_log_likelihood
    assert found.reference.criterion == pytest.approx(whole, rel=1e-7)
    deviances = [-2.0 * fit.result_.log_likelihood for fit in typed.values()]
    np.testing.assert_allclose(found.deviance[1:-1], deviances, rtol=1e-7)
    same = typed[found.position]
    pd.testing.assert_frame_equal(
        fitted.predict_parameters(X), same.predict_parameters(X), check_exact=False, rtol=1e-6
    )
    columns = ["edf", "statistic", "estimate", "se"]
    pd.testing.assert_frame_equal(
        fitted.summary()[columns], same.summary()[columns], check_exact=False, rtol=1e-4
    )


# Where a change point lands.


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("parameter", ["mean", "scale"])
def test_a_turn_is_found_on_either_parameter_and_no_typed_one_fits_better(
    parameter, method, discrete
):
    X, y = gamma_book(on=(parameter,))
    point = sg.change_point()
    fitted = fitted_by(gamma(turn(point), (parameter,), discrete), X, y, method)
    found = fitted.change_point(point)
    assert abs(found.position - 0.4) <= SPAN
    assert found.terms == (f"{parameter}:x",) and found.chosen_by == "best_fit" and found.located
    assert fitted.change_points == (found,) and fitted.result_.converged
    left, right = sides(fitted, found.position, parameter)
    assert np.all(np.diff(left) <= 1e-9) and np.all(np.diff(right) >= -1e-9)
    # a level curve would pass the line above
    assert np.ptp(left) > 0.1 and np.ptp(right) > 0.3
    assert_best_of_the_typed(fitted, point, lambda p: gamma(turn(p), (parameter,), discrete), X, y)
    free = gamma(None, (parameter,), discrete).fit(X, y, lambdas=dict(fitted.smoothing_parameters_))
    np.testing.assert_allclose(fitted.covariance_, free.covariance_, rtol=1e-4)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("parameter", ["mean", "scale"])
def test_a_found_change_point_is_the_fit_its_position_typed_gives(parameter):
    """Pins that finding a change point under ``fit_reml`` yields the same smoothing parameters and REML-estimated scale as fitting at that position directly."""
    X, y = gamma_book(on=(parameter,))
    point = sg.change_point()
    found = gamma(turn(point), (parameter,)).fit_reml(X, y)
    typed = gamma(turn(found.change_point(point).position), (parameter,)).fit_reml(X, y)
    assert found.smoothing_parameters_ == pytest.approx(typed.smoothing_parameters_, rel=1e-4)
    one, other = (fitted.predict_parameters(X) for fitted in (found, typed))
    pd.testing.assert_frame_equal(one, other, check_exact=False, rtol=1e-6)


def family_book(family, seed=4, n=1200):
    """A family, the parameters a turn is put on, and a response whose last one turns there."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=n)
    bend = TRUTHS["turn"](x)
    X = pd.DataFrame({"x": x, "z": 0.0})
    if family == "negative binomial":
        theta, mean = np.exp(0.7 + 2.0 * bend), 12.0
        return (
            sg.NegativeBinomialLS(),
            "theta",
            X,
            rng.negative_binomial(theta, theta / (theta + mean)),
        )
    if family == "tweedie":
        dispersion = np.exp(bend)
        claims = rng.poisson(2.0 / dispersion)
        size = rng.gamma(np.maximum(claims, 1), 0.5 * dispersion)
        return sg.TweedieLSS(), "dispersion", X, np.where(claims > 0, size, 0.0)
    if family == "gaussian":
        return sg.GaussianLS(), "scale", X, rng.normal(0.0, np.exp(bend))
    return sg.LogNormalLS(), "mean", X, np.exp(bend + 0.5 * rng.normal(size=n))


@pytest.mark.pins_behaviour
def test_a_scale_s_correction_is_left_out_of_what_places_are_compared_on():
    """Pins that ``change_point()`` under ``fit_reml()`` compares candidate positions on penalised deviance without the scale's REML tilt.

    With one turn, one sigma and zero smoothing penalty, ``fit_reml()`` matches ``fit()``'s deviance rises and ``about_as_well`` set instead of shrinking rises by ``(n - edf) / n``.
    """
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x": rng.uniform(size=75)})
    y = 4 * (X["x"] - 0.35) ** 2 + 0.4 * rng.normal(size=75)
    found = []
    for method, options in (("fit", {"lambdas": 0.0}), ("fit_reml", {})):
        p = sg.change_point()
        curve = {"x": spline(turn(p), n_knots=5, lambda_policy=FIXED(0.0))}
        model = lss(sg.GaussianLS(scale_floor=0.0), location=curve)
        found.append(getattr(model, method)(X, y, **options).change_point(p))
    by_fit, by_reml = found
    np.testing.assert_allclose(by_reml.criterion, by_fit.criterion, atol=1e-4)
    rises = np.array(by_reml.deviance) - min(by_reml.deviance)
    np.testing.assert_allclose(by_reml.criterion, rises, atol=1e-9)
    assert by_reml.about_as_well == by_fit.about_as_well


@pytest.mark.parametrize("family", ["negative binomial", "tweedie", "gaussian", "log-normal"])
def test_a_turn_is_found_in_other_families(family):
    law, parameter, X, y = family_book(family)
    y = np.asarray(y, dtype=np.float64)
    point = sg.change_point()

    def build(p):
        return lss(law, **{parameter: {"x": spline(turn(p), n_knots=5)}})

    fitted = build(point).fit_reml(X, y)
    assert abs(fitted.change_point(point).position - 0.4) <= 1 / 6
    if (
        fitted._model.layout.held
    ):  # Compare fixed-smoothing fits so the held power uses the same likelihood objective.
        fitted = fitted_by(build(point), X, y, method="fit")
    assert_best_of_the_typed(fitted, point, build, X, y)


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.parametrize("kind", ["cr", "bs"])
def test_weights_and_an_offset_are_in_every_compared_fit(kind):
    X, y = gamma_book(on=("scale",))
    rng = np.random.default_rng(8)
    X["log_size"] = rng.normal(size=len(X))
    weight = rng.uniform(0.2, 3.0, len(X))
    point = sg.change_point()

    def build(p):
        family = sg.GammaLS()
        x = sg.s("x", kind=kind, n_knots=8, constraint=turn(p))
        return sg.SuperLSS(family, family.mean("z", offset="log_size"), family.scale(x))

    fitted = build(point).fit_reml(X, y, sample_weight=weight)
    assert_best_of_the_typed(fitted, point, build, X, y, sample_weight=weight)


def test_the_fit_held_level_everywhere_is_compared_too():
    """A curve that only rises, on both parameters: the turn at the end leaves it level, and that fit converges."""
    X, y = gamma_book("line", ("mean", "scale"))
    point = sg.change_point()
    fitted = fitted_by(gamma(turn(point), ("mean", "scale")), X, y)
    found = fitted.change_point(point)
    assert found.state == ("converged",) * 10
    typed = fitted_by(gamma(C.decreasing, ("mean", "scale")), X, y)
    assert typed.result_.converged
    _, eta = curve(typed)
    assert np.ptp(eta) < 1e-9
    assert found.position == found.candidates[0] and found.throughout == "rises"


def test_a_row_missed_by_rounding_is_not_missed():
    """A curve held level has coefficients at round-off, which no row's own scale tells from a miss."""
    A, b = np.array([[1.0, -1.0, 0.0]]), np.zeros(1)
    scale = np.ones(3)
    level, falls = np.array([0.0, 1e-17, 1.0]), np.array([0.0, 1e-3, 1.0])
    assert shape._slack(A, b, level, scale).tolist() == [0.0]
    assert shape._slack(A, b, falls, scale).tolist() == [-1.0]


# One change point on two parameters.


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_one_change_point_on_two_parameters_is_one_position(method):
    X, y = gamma_book(on=("mean", "scale"))
    point = sg.change_point()
    both = ("mean", "scale")
    fitted = fitted_by(gamma(turn(point), both), X, y, method)
    found = fitted.change_point(point)
    assert found.terms == ("mean:x", "scale:x") and found.combinations == 10
    for parameter in both:
        left, right = sides(fitted, found.position, parameter)
        assert np.all(np.diff(left) <= 1e-9) and np.all(np.diff(right) >= -1e-9)
    assert_best_of_the_typed(fitted, point, lambda p: gamma(turn(p), both), X, y)


def two_terms(mean, scale):
    return lss(sg.GammaLS(), mean={"x": mean}, scale={"x": scale})


def test_a_shared_change_point_is_tried_at_the_knots_both_terms_have():
    X, y = gamma_book(on=("mean", "scale"))
    point = sg.change_point()
    model = two_terms(spline(turn(point), n_knots=8), spline(turn(point), "cr", n_knots=17))
    found = model.fit_reml(X, y).change_point(point)
    own = sg.change_point()
    alone = two_terms(spline(turn(own), n_knots=8), spline(None, "cr", n_knots=17)).fit_reml(X, y)
    assert found.candidates == alone.change_point(own).candidates and len(found.candidates) == 10


def test_a_shared_change_point_counts_once_towards_the_most_a_fit_searches():
    X, y = gamma_book(on=("mean", "scale"), n=600)
    point = sg.change_point()
    many = spline(turn(point), n_knots=24)
    found = two_terms(many, many).fit_reml(X, y).change_point(point)
    assert found.combinations == len(found.candidates) == 26


def test_a_shared_change_point_between_terms_with_different_knots_is_refused():
    X, y = gamma_book()
    point = sg.change_point()
    with pytest.raises(ValueError) as refused:
        two_terms(spline(turn(point)), spline(turn(point), n_knots=6)).fit_reml(X, y)
    assert str(refused.value) == (
        "feature 'scale:x': change_point() is also on 'mean:x', and the two terms have no "
        "position in common inside the range; give them the same knots, or declare a second "
        "change_point() for 'scale:x'"
    )


def test_one_change_point_on_two_inputs_is_refused():
    X, y = gamma_book()
    point = sg.change_point()
    other = {"z": sg.Spline(kind="ps", n_knots=8, constraint=turn(point))}
    model = lss(sg.GammaLS(), mean={"x": spline(turn(point))}, scale=other)
    with pytest.raises(ValueError, match="is used on 'mean:x' and on 'scale:z'; a change point"):
        model.fit_reml(X, y)


def test_a_shared_position_is_worded_for_the_rules_of_each_term():
    """A knee that rises on the mean and falls on the CV: what each could do instead is said."""
    X, y = gamma_book("level")
    point = sg.change_point(within=(0.3, 0.8))
    falls = C.decreasing.below(point) & C.flat.above(point)
    model = two_terms(spline(knee(point)), spline(falls))
    found = model.fit(X, y, lambdas={"mean:x#wiggle": 3.0, "scale:x#wiggle": 3.0}).change_point(
        point
    )
    assert found.chosen_by == "longest_stretch"
    position = found.sentences[0].split()[-1]
    assert f"increasing.below({found.shown(found.position)})" in found.rules
    assert "(mean:x) and decreasing.below(" in found.rules and found.rules.endswith("(scale:x)")
    assert found.wording.kind == "level" and found.wording.requirement == "become level"
    assert found.wording.alternative == (
        "allowed to keep rising (mean:x) and allowed to keep falling (scale:x)"
    )
    assert found.sentences[0].startswith("Change point on mean:x and scale:x:"), position


# A found level stretch.


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("parameter", ["mean", "scale"])
def test_a_found_level_stretch_holds_and_its_cost_is_against_one_that_keeps_rising(
    parameter, discrete
):
    X, y = gamma_book("corner", (parameter,), n=3000)
    point = sg.change_point()
    fitted = fitted_by(gamma(knee(point), (parameter,), discrete), X, y)
    found = fitted.change_point(point)
    assert 0.5 < found.position < 0.9 and found.chosen_by == "longest_stretch"
    left, right = sides(fitted, found.position, parameter)
    assert np.ptp(right) <= 1e-9
    assert np.all(np.diff(left) >= -1e-9) and np.ptp(left) > 0.3
    # a level stretch is a row and its opposite, and one checkpoint
    rows = shape.shape_rows(state(fitted).layout, state(fitted).compiled_predictors)
    held = state(fitted).shape_fit
    assert rows.equal and held.n_rows == len(rows.A) - len(rows.equal) // 2
    assert held.terms[0].n_rows == held.n_rows >= held.n_binding >= len(rows.equal) // 2
    rising = gamma(C.increasing, (parameter,), discrete)
    rising.fit(X, y, lambdas=dict(fitted.smoothing_parameters_))
    assert found.cost == pytest.approx(criterion(fitted) - criterion(rising), abs=1e-3)
    level = gamma(knee(found.position), (parameter,), discrete)
    level.fit(X, y, lambdas=dict(fitted.smoothing_parameters_))
    assert criterion(fitted) == pytest.approx(criterion(level), abs=1e-4)


@pytest.mark.parametrize("parameter", ["mean", "scale"])
@pytest.mark.parametrize("other", ["typed", "found"])
def test_a_cost_is_against_a_fit_that_keeps_the_other_level_stretch(other, parameter):
    """``within=`` leaves the end out, so the cost takes a fit of its own."""
    X, y = gamma_book("corner", (parameter,))
    first = sg.change_point(within=(0.15, 0.35)) if other == "found" else 0.2

    def build(last):
        rules = C.flat.below(first) & C.increasing.within(first, last) & C.flat.above(last)
        return gamma(rules, (parameter,), n_knots=9)

    inside, whole = sg.change_point(within=(0.45, 0.85)), sg.change_point(within=(0.45, 2.0))
    fitted = fitted_by(build(inside), X, y, "fit")
    found = fitted.change_point(inside)
    if other == "found":
        first = fitted.change_point(first).position
    every = fitted_by(build(whole), X, y, "fit").change_point(whole)
    at = every.candidates.index(found.position)
    assert found.cost == pytest.approx(every.criterion[at] - every.criterion[-1], abs=1e-4)
    left, _ = sides(fitted, first, parameter)
    assert np.ptp(left) <= 1e-9
    rising = gamma(C.flat.below(first) & C.increasing.above(first), (parameter,), n_knots=9)
    rising = fitted_by(rising, X, y, "fit")
    assert found.cost == pytest.approx(criterion(fitted) - criterion(rising), abs=1e-3)


def test_the_fit_a_cost_is_against_keeps_a_penalty_at_its_limit():
    """``z`` is straight, so its smoothing leaves a line, which the fit made for the cost keeps."""
    X, y = gamma_book("corner", n=3000)
    point = sg.change_point(within=(0.3, 0.7))
    fitted = fitted_by(gamma(knee(point)), X, y)
    assert "mean:z#wiggle" in fitted.exact_face_components_
    rising = gamma(C.increasing).fit(X, y, lambdas=dict(fitted.smoothing_parameters_))
    assert fitted.change_point(point).cost == pytest.approx(
        criterion(fitted) - criterion(rising), abs=1e-2
    )


def test_a_level_stretch_every_position_has_is_smoothed_with_it():
    X, y = gamma_book("line", n=3000)
    point = sg.change_point(within=(0.3, 0.7))
    fitted = fitted_by(gamma(knee(point)), X, y)
    last = fitted.change_point(point).candidates[-1]
    typed = fitted_by(gamma(C.flat.above(last)), X, y)
    assert fitted.smoothing_parameters_["mean:x#wiggle"] == pytest.approx(
        typed.smoothing_parameters_["mean:x#wiggle"], rel=1e-6
    )
    left, right = sides(fitted, fitted.change_point(point).position)
    assert np.ptp(left) > 0.1 and np.ptp(right) <= 1e-9


@pytest.mark.parametrize("truth", ["line", "level"])
def test_a_straight_line_keeps_its_effect(truth):
    """Smoothing that leaves only straight lines: a level stretch then costs the whole effect."""
    X, y = gamma_book(truth, n=3000)
    point = sg.change_point()
    fitted = fitted_by(gamma(knee(point)), X, y)
    free = fitted_by(gamma(None), X, y)
    if truth == "line":
        assert fitted.change_point(point).no_stretch
        assert criterion(fitted) == pytest.approx(criterion(free), abs=0.1)
    else:
        assert fitted.change_point(point).position == fitted.change_point(point).candidates[0]
        assert np.ptp(sides(fitted, fitted.change_point(point).position)[1]) <= 1e-9


@pytest.mark.parametrize("seed, smoothed_level", [(1, True), (4, False)])
def test_a_level_stretch_holds_beside_a_curve_that_is_level_throughout(seed, smoothed_level):
    """The mean is level, by its smoothing or by its rule; the CV's level stretch is still found."""
    X, y = gamma_book("corner", ("scale",), seed=seed, n=2000)
    point = sg.change_point()
    straight = {"x": spline(knee(point), m=1), "z": sg.Spline(kind="ps", n_knots=4)}
    model = lss(sg.GammaLS(), mean=straight, scale={"x": spline(knee(point))})
    fitted = model.fit_reml(X, y)
    assert ("mean:x#wiggle" in fitted.exact_face_components_) == smoothed_level
    found = fitted.change_point(point)
    assert set(found.state) == {"converged"} and 0.6 < found.position < 0.9
    assert np.ptp(curve(fitted)[1]) <= 1e-9
    assert state(fitted).shape_fit.max_violation < 1e-9
    left, right = sides(fitted, found.position, "scale")
    assert np.ptp(right) <= 1e-9 and np.ptp(left) > 0.3


@pytest.mark.parametrize("truth, method", [("corner", "fit"), ("line", "fit_reml")])
def test_the_qp_takes_a_found_level_stretch_as_equalities(monkeypatch, truth, method):
    """No solve sees a row beside its opposite, which its active set can circle between."""
    solve = constrained_qp.solve_constrained_qp
    pairs = []

    def watched(H, g, A, b, *args, **kwargs):
        held = kwargs.get("_structure")
        if held is None or held.equalities is None:
            rows = A[np.any(A != 0.0, axis=1)]
            unit = rows / np.linalg.norm(rows, axis=1)[:, None]
            pairs.append(float(np.min(unit @ unit.T, initial=1.0)))
        return solve(H, g, A, b, *args, **kwargs)

    for module in (constrained_qp, sys.modules["superglm.solvers.irls_direct._qp"]):
        monkeypatch.setattr(module, "solve_constrained_qp", watched)
    X, y = gamma_book(truth)
    point = sg.change_point()
    fitted_by(gamma(knee(point)), X, y, method)
    assert pairs and min(pairs) > -1.0 + 1e-9


# The search, and the fit it publishes.


def outcomes(monkeypatch, change):
    """Every refit the rules ask for, as ``change(result, record)`` would have it end."""
    refit = change_points.refit_with_shape_rules

    def changed(*args, **kwargs):
        return change(*refit(*args, **kwargs))

    monkeypatch.setattr(change_points, "refit_with_shape_rules", changed)


@pytest.mark.parametrize("ended", [{"unruled": True}, {"max_violation": 1e-3}])
def test_a_position_whose_refit_is_outside_its_rules_never_wins(monkeypatch, ended):
    """Its likelihood is near that of the fit without the rules, the highest of all."""
    X, y = gamma_book()
    point = sg.change_point()
    before = fitted_by(gamma(turn(point)), X, y, "fit").change_point(point)
    lost = []

    def outside(result, record):
        if not lost:
            lost.append(record)
            return result, replace(record, converged=False, **ended)
        return result, record

    outcomes(monkeypatch, outside)
    again = fitted_by(gamma(turn(point)), X, y, "fit").change_point(point)
    assert again.state[0] == "failed" and again.criterion[0] is None
    assert again.position == before.position
    assert f"No fit could be obtained at {again.shown(again.candidates[0])}." in again.sentences


def test_no_position_could_be_fitted(monkeypatch):
    """The fit under the typed rules alone, warned of and said; the record names no found rule."""
    X, y = gamma_book()
    point = sg.change_point()
    cap = C.cap(0.95, 1.05)
    outcomes(monkeypatch, lambda result, record: (result, replace(record, unruled=True)))
    with pytest.warns(ShapeConstraintIgnoredWarning) as warned:
        fitted = fitted_by(gamma(turn(point) & cap), X, y, "fit")
    assert [str(w.message) for w in warned if "could be fitted" in str(w.message)] == [
        "no position of the change point on 'mean:x' could be fitted, so this fit leaves out "
        "decreasing.below(change_point()) & increasing.above(change_point()); relax the rules, "
        "or type a position"
    ]
    found = fitted.change_point(point)
    assert found.position is None and set(found.state) == {"failed"}
    capped = fitted_by(gamma(cap), X, y, "fit")
    pd.testing.assert_frame_equal(
        fitted.predict_parameters(X), capped.predict_parameters(X), check_exact=False, rtol=1e-7
    )
    (record,) = state(fitted).shape_fit.terms
    assert record.rules == "cap(0.95, 1.05)"
    held = shape.shape_rows(state(fitted).layout, state(fitted).compiled_predictors)
    assert len(held.A) == record.n_rows
    (said,) = [x for x in fitted.diagnose().findings if x.code == "shape.change_point"]
    assert said.severity == "warning"
    note = fitted.summary().set_index(["parameter", "term"]).note["mean", "x"]
    assert note.startswith("cap(0.95, 1.05). Change point on mean:x: no position could be fitted.")
    json.dumps(found.to_dict(), allow_nan=False)


def test_a_refit_that_stops_short_counts_at_the_value_it_reached():
    X, y = gamma_book()
    point = sg.change_point()
    fitted = gamma(turn(point))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted.fit(X, y, lambdas={"mean:x#wiggle": 3.0, "mean:z#wiggle": 3.0}, max_inner_iter=2)
    found = fitted.change_point(point)
    assert "not_converged" in found.state and found.position is not None
    assert not fitted.result_.converged


@pytest.mark.parametrize("truth, changes_nothing", [("turn", False), ("line", True)])
def test_a_found_rule_is_compared_with_the_fit_under_the_typed_ones(truth, changes_nothing):
    """A straight line meets the found rule, and not the typed one on ``z``, which binds."""
    X, y = gamma_book(truth)
    point = sg.change_point()
    beside = {"z": sg.Spline(kind="ps", n_knots=4, constraint=C.decreasing)}
    fitted = fitted_by(gamma(turn(point), beside=beside), X, y)
    z = pd.DataFrame({"x": 0.5, "z": np.linspace(-2, 2, 200)})
    assert np.all(np.diff(fitted.predict_link(z)["mean"]) <= 1e-9)
    assert state(fitted).shape_fit.binds
    found = fitted.change_point(point)
    assert found.changes_nothing == changes_nothing
    typed = fitted_by(gamma(None, beside=beside), X, y)
    assert changes_nothing == (criterion(fitted) - criterion(typed) < 1e-6)


def test_a_turn_kept_from_the_end_says_so():
    X, y = gamma_book("line", n=3000)
    point = sg.change_point(within=(0.3, 0.7))
    with pytest.warns(UserWarning, match="feature 'mean:x': the fit is better by"):
        fitted = fitted_by(gamma(turn(point)), X, y)
    assert fitted.change_point(point).better_end.throughout == "rises"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted_by(gamma(turn(point), lambda_policy=FIXED(1e8)), X, y)


def test_an_end_left_out_that_the_rules_cannot_have_is_not_compared():
    """``within=`` keeps the turn below 0.4; at the range's end the typed stretch would be empty."""
    X, y = gamma_book(n=600)
    point = sg.change_point(within=(0.2, 0.4))
    rules = C.increasing.below(point) & C.decreasing.within(point, 0.8)
    found = fitted_by(gamma(rules), X, y, "fit").change_point(point)
    assert 0.2 <= found.position <= 0.4 and found.better_end.position < 0.2


def test_two_change_points_in_two_parameters_are_searched_together():
    X, y = gamma_book(on=("mean", "scale"))
    first, second = sg.change_point(within=(0.2, 0.8)), sg.change_point(within=(0.2, 0.8))
    model = two_terms(spline(turn(first)), spline(turn(second)))
    fitted = model.fit_reml(X, y)
    one, two = fitted.change_points
    assert one.terms == ("mean:x",) and two.terms == ("scale:x",)
    assert one.combinations == len(one.candidates) * len(two.candidates) == 36
    assert one.others == {second: two.position}


def test_a_change_point_on_an_ordered_term():
    rng = np.random.default_rng(2)
    levels = list("ABCDEFG")
    place = rng.integers(0, 7, 3000)
    X = pd.DataFrame({"band": np.array(levels)[place]})
    y = rng.gamma(4.0, np.exp(0.15 * np.abs(place - 2)))
    point = sg.change_point()
    basis = sg.Spline(kind="ps", n_knots=4, constraint=turn(point))
    scores = dict(zip(levels, (0.0, 1.0, 3.0, 4.0, 5.0, 8.0, 10.0)))
    model = lss(sg.GammaLS(), mean={"band": sg.OrderedCategorical(values=scores, basis=basis)})
    fitted = model.fit_reml(X, y)
    found = fitted.change_point(point)
    assert found.position == "C" and found.terms == ("mean:band",)
    eta = fitted.predict_link(pd.DataFrame({"band": levels}))["mean"].to_numpy()
    assert np.all(np.diff(eta[:3]) <= 1e-9) and np.all(np.diff(eta[2:]) >= -1e-9)
    note = fitted.summary().set_index("term").note["band"]
    assert note.startswith("decreasing.below('C') & increasing.above('C'). Change point on")
    # a chart draws the levels one step apart, whatever their scores
    axis = fitted.plot(parameter="mean", terms="band").axes[0]
    at = levels.index("C")
    assert [at, at] in [list(line.get_xdata()) for line in axis.lines]
    traces = fitted.plot(parameter="mean", terms="band", engine="plotly").data
    assert ("C", "C") in [tuple(trace.x) for trace in traces]


# What cannot be searched.


@pytest.mark.parametrize(
    "spec, why",
    [
        (lambda p: spline(turn(p), n_knots=40), None),
        (lambda p: spline(turn(p), degree=1, m=1), "degree"),
        (lambda p: sg.Spline(kind="ps", n_knots=1, constraint=turn(p)), None),
    ],
)
def test_one_change_point_is_searched_or_refused(spec, why):
    X, y = gamma_book(n=400)
    model = lss(sg.GammaLS(), mean={"x": spec(sg.change_point())})
    if why is None:
        assert model.fit_reml(X, y).change_points
        return
    with pytest.raises(ValueError, match=why):
        model.fit_reml(X, y)


@pytest.mark.parametrize(
    "rules, why",
    [
        (lambda: turn(sg.change_point(within=(0.45, 0.46))), "leaves . positions? to search"),
        (lambda: turn(sg.change_point(within=(0.8, 0.2))), "needs its first end below its second"),
        (lambda: turn(sg.change_point(within=("B", "E"))), "names levels"),
        (
            lambda: (
                C.decreasing.below(p := sg.change_point())
                & C.flat.within(p, q := sg.change_point())
                & C.increasing.above(q)
            ),
            "combinations of positions, and a fit searches at most 500",
        ),
    ],
)
def test_what_cannot_be_searched_is_refused(rules, why):
    X, y = gamma_book(n=400)
    with pytest.raises(ValueError, match=why):
        lss(sg.GammaLS(), mean={"x": spline(rules(), n_knots=40)}).fit_reml(X, y)


def test_terms_that_share_no_change_point_are_not_multiplied(monkeypatch):
    """Two terms with 32 positions each (1,024 combinations) are neither enumerated nor fitted in full."""
    X, y = gamma_book(n=400)
    sizes, real = [], _change_point_rows.joined

    def counted(possible):
        sizes.append(len(together := real(possible)))
        return together

    monkeypatch.setattr(_change_point_rows, "joined", counted)
    both = {name: spline(turn(sg.change_point()), n_knots=30) for name in ("x", "w")}
    X["w"] = np.random.default_rng(4).uniform(size=len(X))
    fitted = lss(sg.GammaLS(), mean=both).fit_reml(X, y)
    assert max(sizes) == 32
    assert fitted.change_points[0].possible == 1_024 > fitted.change_points[0].combinations


def test_a_found_rule_the_term_cannot_hold_is_refused_and_not_dropped():
    """SuperLSS drops a typed rule its term's build refuses; the place to find would go with it."""
    X, y = gamma_book(n=400)
    model = lss(sg.GammaLS(), mean={"x": spline(turn(sg.change_point()) & C.max_step(0.1))})
    with pytest.raises(ValueError, match="per="):
        model.fit_reml(X, y)


def test_a_change_point_the_model_does_not_hold():
    X, y = gamma_book(n=400)
    point = sg.change_point()
    model = gamma(turn(point))
    with pytest.raises(RuntimeError, match="not fitted"):
        model.change_point(point)
    assert model.change_points == ()
    model.fit_reml(X, y)
    with pytest.raises(KeyError, match="not in the model's terms"):
        model.change_point(sg.change_point())


# What a user reads.


@pytest.fixture(scope="module")
def shared_turn():
    """A fit with one change point on the mean and the CV, and that point."""
    X, y = gamma_book(on=("mean", "scale"))
    point = sg.change_point()
    return fitted_by(gamma(turn(point), ("mean", "scale")), X, y), point, X, y


def test_the_summary_and_the_diagnosis_say_where_it_landed(shared_turn):
    fitted, point, _, _ = shared_turn
    found = fitted.change_point(point)
    at = found.shown(found.position)
    paragraph = " ".join(found.sentences)
    assert paragraph.startswith(f"Change point on mean:x and scale:x: {at}, the position that fits")
    assert paragraph.endswith(LAST)
    rules = f"decreasing.below({at}) & increasing.above({at})"
    notes = fitted.summary().set_index(["parameter", "term"]).note
    assert notes["mean", "x"] == notes["scale", "x"] == f"{rules}. {paragraph}"
    assert notes["mean", "z"] == ""
    headlines = [finding.headline for finding in fitted.diagnose().findings]
    assert paragraph in headlines
    for term in ("mean:x", "scale:x"):
        assert any(said.startswith(f"The rule {rules!r} on {term} ") for said in headlines)
    json.dumps(found.to_dict(), allow_nan=False)
    said = found.to_dict()
    assert said["terms"] == ["mean:x", "scale:x"]
    assert said["criterion_kind"] == "-2 penalised log-likelihood"
    assert said["deviance_kind"] == "-2 log-likelihood"


def test_the_panels_mark_it(shared_turn):
    fitted, point, _, _ = shared_turn
    found = fitted.change_point(point)
    effect = fitted.term_inference("scale", "x")
    assert effect.change_points == (found,)
    assert fitted.term_inference("mean", "z").change_points == ()
    payload = fitted.plot_data("term", parameter="scale", term="x")
    assert payload["change_points"] == [found.to_dict()]
    assert "change_points" not in fitted.plot_data("term", parameter="mean", term="z")
    marked, plain = fitted.plot(parameter="mean", terms=("x", "z")).axes[:2]
    ends = [list(line.get_xdata()) for line in marked.lines]
    assert [found.position] * 2 in ends and list(found.about_as_well) in ends
    assert [found.position] * 2 not in [list(line.get_xdata()) for line in plain.lines]
    traces = fitted.plot(parameter="mean", terms="x", engine="plotly").data
    assert (found.position, found.position) in [tuple(trace.x) for trace in traces]


def test_the_editor_and_the_rating_tables_say_where_it_landed(shared_turn):
    fitted, point, X, y = shared_turn
    found = fitted.change_point(point)
    paragraph = " ".join(found.sentences)
    assert paragraph in fitted.rating_table_payload(X).notes
    session = EditorSession.from_model(fitted, train_data=(X, y, None, None))
    assert rule_payload(session.model, "mean:x")["text"] == found.rules
    assert term_rows(session.model, "scale:x").text == found.rules
    session.select_x("mean:x", 0.7, 0.9)
    session.shift("mean:x", 0.2)
    edited = session.to_model()
    assert edited.change_points == (replace(found, edited_after_fit=True),)
    assert "The search ran before the changes made after the fit." in edited.summary().note[1]
    left, right = sides(fitted, found.position)
    assert np.all(np.diff(left) <= 1e-9) and np.all(np.diff(right) >= -1e-9)


LOADED = """
    import joblib, json, sys
    import pandas as pd
    loaded = joblib.load(sys.argv[1])
    rows = pd.read_parquet(sys.argv[2])
    found, = loaded.change_points
    assert found == loaded.change_point(found.point)
    loaded.predict_parameters(rows).to_parquet(sys.argv[3])
    notes = loaded.summary(X_train=rows).note.tolist()
    print(json.dumps([notes, found.to_dict()], allow_nan=False))
"""


def test_a_model_loaded_in_a_fresh_process(shared_turn, tmp_path):
    fitted, point, X, _ = shared_turn
    X.to_parquet(tmp_path / "rows.parquet")
    joblib.dump(fitted, tmp_path / "model.joblib")
    files = [str(tmp_path / name) for name in ("model.joblib", "rows.parquet", "predictions")]
    ran = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(LOADED), *files], capture_output=True, text=True
    )
    assert ran.returncode == 0, ran.stderr
    notes, payload = json.loads(ran.stdout)
    assert notes == fitted.summary().note.tolist()
    assert payload == json.loads(json.dumps(fitted.change_point(point).to_dict()))
    pd.testing.assert_frame_equal(
        pd.read_parquet(files[2]), fitted.predict_parameters(X), check_exact=False, rtol=1e-12
    )


# Every new fit searches again.


def test_a_clone_a_fold_and_a_refit_search_again(shared_turn, monkeypatch):
    fitted, point, X, y = shared_turn
    half = slice(0, len(y) // 2)
    refitted = copy.deepcopy(fitted)._clone_with_replaced_terms({})
    refitted = refitted._replay_fit(X[half], y[half])
    again = refitted.change_point(point)
    assert again.point == point and again.criterion != fitted.change_point(point).criterion
    searches = []
    search = change_points.search
    monkeypatch.setattr(
        change_points, "search", lambda *a, **k: searches.append(1) or search(*a, **k)
    )
    sg.cross_validate(gamma(turn(point)), X, y, cv=KFold(3), fit_mode="fit_reml")
    assert len(searches) == 3


def test_a_fit_that_fails_keeps_the_last_ones_position(shared_turn):
    _, _, X, y = shared_turn
    point = sg.change_point(within=(0.2, 0.8))
    model = fitted_by(gamma(turn(point)), X, y)
    before = model.change_points
    with pytest.raises(ValueError):
        model.fit_reml(X.assign(x=0.5), y)
    assert model.change_points == before


def test_the_module_level_fit_searches(shared_turn):
    _, _, X, y = shared_turn
    point = sg.change_point()
    fitted = fit_dense_distributional(
        X,
        y,
        family=sg.GammaLS(),
        predictors=(Predictor("mean", {"x": spline(turn(point))}), Predictor("scale", {})),
        weight_contract=WeightContract("prior"),
        lambdas={"mean:x#wiggle": 3.0},
    )
    (found,) = fitted.fit_state.change_points.reports
    assert found.point == point and abs(found.position - 0.4) <= SPAN


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("rules", [None, turn(0.4), knee(0.5)])
def test_a_model_without_a_change_point_does_no_search_work(monkeypatch, rules):
    """Its fit makes no placement, runs no search, and its typed rules' rows are as they were."""

    def never(*args, **kwargs):
        raise AssertionError("a model with no change point searched")

    monkeypatch.setattr(declarations.Placements, "__init__", never)
    monkeypatch.setattr(change_point_search, "search", never)
    X, y = gamma_book(n=400)
    fitted = pickle.loads(pickle.dumps(fitted_by(gamma(rules), X, y)))
    assert fitted.change_points == () and state(fitted).change_points is None
    rows = shape.shape_rows(state(fitted).layout, state(fitted).compiled_predictors)
    assert rows is None or rows.equal == []


@pytest.mark.pins_behaviour
def test_a_model_saved_before_change_points_still_loads():
    """Its fit state has no such field: it predicts, and reports none."""
    X, y = gamma_book(n=400)
    fitted = fitted_by(gamma(turn(0.4)), X, y)
    del state(fitted).__dict__["change_points"]
    loaded = pickle.loads(pickle.dumps(fitted))
    assert loaded.change_points == () and loaded.summary(X_train=X).note.eq("").all()
