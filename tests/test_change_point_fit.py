"""A SuperGLM fit finds its change points: where each lands, on every route, and what it reports."""

from __future__ import annotations

import copy
import importlib
import pickle
import re
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional.predictor import ShapeConstraintIgnoredWarning
from superglm.features import change_point as declarations
from superglm.model import change_point_ops, fit_ops
from superglm.reml.penalty_algebra import build_penalty_matrix
from superglm.solvers import change_point_search
from superglm.solvers.irls_direct._fit import Settled, fit_irls_direct
from superglm.solvers.mode_score import linear_predictor
from tests._change_point_fixtures import knee_book, related_book, sparse_book, turn_book

C = sg.Constraint.fit
FIXED = sg.LambdaPolicy.fixed


@pytest.fixture(autouse=True)
def tight(monkeypatch):
    """Stop a search here where it agrees with typed fits to more digits than it needs."""
    monkeypatch.setattr(change_point_ops, "_SMALL", 1e-9)


def turn(p):
    return C.decreasing.below(p) & C.increasing.above(p)


def knee(p):
    return C.increasing.below(p) & C.flat.above(p)


def model(rules, z=None, *, kind="ps", n_knots=12, family="poisson", penalty=5.0, x=None, **kwargs):
    """``rules`` on a spline of ``x``, beside a plain spline of ``z``."""
    return sg.SuperGLM(
        family=family,
        selection_penalty=0.0,
        spline_penalty=penalty,
        features={
            "x": sg.Spline(kind=kind, n_knots=n_knots, constraint=rules, **(x or {})),
            "z": sg.Spline(kind="ps", n_knots=8) if z is None else z,
        },
        **kwargs,
    )


def curve(fitted, grid):
    """The log prediction along ``x``, everything else held."""
    others = {name: 0.0 for name in fitted._specs if name != "x"}
    return np.log(fitted.predict(pd.DataFrame({"x": grid} | others)))


def sides(fitted, position):
    """The curve left and right of ``position``, on 2,001 points of the training range."""
    spec = fitted._specs["x"]
    return tuple(
        curve(fitted, np.linspace(lo, hi, 1001))
        for lo, hi in ((spec._lo, position), (position, spec._hi))
    )


def criterion(fitted):
    """The number the fit minimised at its smoothing: deviance plus penalty."""
    result = fitted._solver_pirls_result()
    penalties = getattr(fitted, "_reml_penalties", None)
    penalty = build_penalty_matrix(
        fitted._dm.group_matrices,
        fitted._groups,
        getattr(fitted, "_reml_lambdas", None) or fitted.lambda2,
        fitted._dm.p,
        reml_penalties=penalties or None,
    )
    return result.deviance + result.beta @ penalty @ result.beta


def typed_turn(found, position):
    """The turn at ``position``, typed: at an end of the range, the rule that is left."""
    first, last = found.candidates[0], found.candidates[-1]
    return {first: C.increasing, last: C.decreasing}.get(position) or turn(position)


def assert_best_of_the_typed(found, typed, predictions, *, atol=1e-6):
    """``found`` against a fit with every position typed: none fits better, and it is that fit.

    A rule on the whole range, which is the typed turn at an end, asks for at least as much as
    the found turn there.
    """
    values = np.array([criterion(fit) for fit in typed.values()])
    assert list(typed) == list(found.candidates)
    at = found.candidates.index(found.position)
    assert 0 < at < len(typed) - 1 and at == int(np.argmin(values))
    rises = np.array(found.criterion) * found.dispersion
    np.testing.assert_allclose(rises[1:-1], (values - values[at])[1:-1], atol=atol)
    assert np.all(rises[[0, -1]] <= (values - values[at])[[0, -1]] + atol)
    deviances = [fit._result.deviance for fit in typed.values()]
    np.testing.assert_allclose(found.deviance[1:-1], deviances[1:-1], atol=atol)
    np.testing.assert_allclose(*predictions(typed[found.position]), rtol=1e-6)


# Where a change point lands.


@pytest.mark.parametrize("kind", ["ps", "cr"])
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_planted_turn_is_found_within_one_knot_span(method, kind, discrete):
    X, y, exposure = turn_book()
    point = sg.change_point()
    fitted = model(turn(point), kind=kind, discrete=discrete)
    getattr(fitted, method)(X, y, offset=np.log(exposure))
    found = fitted.change_point(point)
    assert abs(found.position - 45.0) <= np.diff(found.candidates).max()
    left, right = sides(fitted, found.position)
    assert np.all(np.diff(left) <= 1e-9) and np.all(np.diff(right) >= -1e-9)
    # a level curve would pass the line above
    assert np.ptp(left) > 0.3 and np.ptp(right) > 1.0
    assert fitted.change_points == (found,)
    assert found.position in found.about_as_well
    assert found.chosen_by == "best_fit" and found.located and found.cost is None


@pytest.mark.parametrize("kind", ["ps", "cr"])
@pytest.mark.parametrize("mirrored, position, other", [(False, 67.85, 34.62), (True, 40.15, 73.38)])
def test_the_deeper_of_two_dips_is_found_and_both_sides_hold(kind, mirrored, position, other):
    """Two local minima, and a curve that breaks whichever side's rule is left out."""
    X, y, exposure = turn_book(truth="two", mirrored=mirrored)
    point = sg.change_point()
    fitted = model(turn(point), kind=kind).fit(X, y, offset=np.log(exposure))
    found = fitted.change_point(point)
    assert found.position == pytest.approx(position, abs=0.01)
    at = int(np.argmin(np.abs(np.array(found.candidates) - other)))
    assert found.candidates[at] == pytest.approx(other, abs=0.01)
    before, dip, after = found.criterion[at - 1 : at + 2]
    assert 3.84 < dip < min(before, after)
    assert found.candidates[at] not in found.about_as_well
    left, right = sides(fitted, found.position)
    assert np.all(np.diff(left) <= 1e-9) and np.all(np.diff(right) >= -1e-9)


def test_two_dips_a_fifth_of_a_unit_apart_both_fit_about_as_well():
    X, y, exposure = turn_book(seed=5, n=1500, truth="two")
    point = sg.change_point()
    found = model(turn(point)).fit(X, y, offset=np.log(exposure)).change_point(point)
    assert found.position == pytest.approx(73.35, abs=0.01)
    assert {29.07, 73.35} <= set(np.round(found.about_as_well, 2))


def sparse(point, *, scale=1.0, **kwargs):
    """The fit of the sparse book, its weights and smoothing scaled."""
    X, y, exposure = sparse_book()
    fitted = sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=0.002 * scale,
        features={
            "x": sg.Spline(
                kind="ps",
                knots=np.arange(1.0, 7.0),
                constraint=None if point is None else turn(point),
            )
        },
    )
    rows = {"sample_weight": np.full(len(y), 0.2 * scale), "offset": np.log(exposure)}
    return fitted.fit(X, y, **rows, **kwargs), lambda fit: fit.predict(X, offset=np.log(exposure))


def test_a_turn_a_quick_score_would_get_wrong():
    point = sg.change_point()
    found = sparse(point)[0].change_point(point)
    assert found.position == 6.0
    assert found.about_as_well == (5.0, 6.0)


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("kind", ["ps", "cr"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_no_typed_position_fits_better(method, kind, discrete):
    """Every candidate typed and fitted at the same smoothing, on weighted rows with an offset.

    The ends of the range among them, as a curve that only rises or only falls.
    """
    X, y, exposure = turn_book(seed=7, n=600)
    rows = {
        "sample_weight": np.random.default_rng(1).uniform(0.5, 2.0, len(y)),
        "offset": np.log(exposure),
    }
    point = sg.change_point()
    found_model = model(turn(point), kind=kind, discrete=discrete)
    getattr(found_model, method)(X, y, **rows)
    found = found_model.change_point(point)
    assert set(found.state) == {"converged"}

    def typed(position):
        if method == "fit":
            rules = typed_turn(found, position)
            return model(rules, kind=kind, discrete=discrete).fit(X, y, **rows, tol=1e-10)
        x, z = (FIXED(found_model._reml_lambdas[name]) for name in ("x", "z"))
        fit = model(
            typed_turn(found, position),
            sg.Spline(kind="ps", n_knots=8, lambda_policy=z),
            kind=kind,
            discrete=discrete,
            x={"lambda_policy": x},
        )
        return fit.fit_reml(X, y, **rows, pirls_tol=1e-10)

    fits = {position: typed(position) for position in found.candidates}

    def predictions(chosen):
        return [m.predict(X, offset=rows["offset"]) for m in (found_model, chosen)]

    assert_best_of_the_typed(found, fits, predictions)
    chosen = fits[found.position]
    assert found_model.result.effective_df == pytest.approx(chosen.result.effective_df, rel=1e-6)
    np.testing.assert_allclose(
        found_model.relativities(with_se=True)["x"]["se_log_relativity"],
        chosen.relativities(with_se=True)["x"]["se_log_relativity"],
        rtol=1e-5,
    )


def test_positions_are_compared_on_the_penalised_deviance():
    """The raw deviance alone would choose another."""
    X, y, exposure = turn_book(seed=7, n=600)
    point = sg.change_point()
    found = model(turn(point)).fit(X, y, offset=np.log(exposure)).change_point(point)
    lowest = found.candidates[int(np.argmin(found.deviance))]
    assert lowest == pytest.approx(62.4, abs=0.1)
    assert found.position != lowest


def test_a_loose_fit_compares_its_positions_tightly():
    X, y, exposure = turn_book(n=1500)
    rows = {"offset": np.log(exposure)}
    point = sg.change_point()
    loose = model(turn(point)).fit(X, y, **rows, tol=1e-2).change_point(point)
    tight = model(turn(point)).fit(X, y, **rows).change_point(point)
    assert loose.position == tight.position
    np.testing.assert_allclose(loose.criterion, tight.criterion, atol=1e-6)


def straight_book(slope, seed=5):
    """``x`` on [0, 10] whose log relativity is a straight line, and Poisson counts."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, 3000)
    X = pd.DataFrame({"x": x, "z": rng.normal(size=3000)})
    return X, rng.poisson(np.exp(slope * x - 0.5 * slope * 10.0)).astype(float)


def straight(rules, X, y, **kwargs):
    features = {"x": sg.Spline(kind="ps", knots=np.arange(1.0, 10.0), constraint=rules)}
    return sg.SuperGLM(
        family="poisson", selection_penalty=0.0, features=features, **kwargs
    ).fit_reml(X, y)


@pytest.mark.parametrize("slope", [0.08, -0.08])
@pytest.mark.parametrize("shape", ["knee", "start", "turn", "hump", "level middle", "wave"])
def test_a_shape_asked_of_a_straight_line_keeps_its_effect(shape, slope):
    """REML smooths the curve straight, so every position that bends it would level it.

    At an end, or with two points in one place, nothing is asked of it that it does not do.
    """
    up, down = (C.increasing, C.decreasing) if slope > 0 else (C.decreasing, C.increasing)
    a, b = sg.change_point(), sg.change_point()
    rules = {
        "knee": up.below(a) & C.flat.above(a),
        "start": C.flat.below(a) & up.above(a),
        "turn": down.below(a) & up.above(a),
        "hump": up.below(a) & down.above(a),
        "level middle": down.below(a) & C.flat.within(a, b) & up.above(b),
        "wave": up.below(a) & down.within(a, b) & up.above(b),
    }[shape]
    X, y = straight_book(slope)
    plain, fitted = straight(None, X, y), straight(rules, X, y)
    grid = pd.DataFrame({"x": np.linspace(0.0, 10.0, 11)})
    want, got = (np.log(m.predict(grid)) for m in (plain, fitted))
    assert np.ptp(want) > 0.5 and np.ptp(want - np.linspace(want[0], want[-1], 11)) < 0.002
    np.testing.assert_allclose(got, want, atol=1e-6)
    ends = {X["x"].min(), X["x"].max()}
    assert all(found.position in ends for found in fitted.change_points)


@pytest.mark.parametrize("slope", [0.08, -0.08])
@pytest.mark.parametrize("discrete", [False, True])
def test_a_level_stretch_within_asks_for_is_smoothed_with_it(slope, discrete):
    """The smoothing is the one REML gives the shortest stretch typed; the effect stays."""
    X, y = straight_book(slope)
    point = sg.change_point(within=(3, 6))
    moves = C.increasing if slope > 0 else C.decreasing
    rules = moves.below(point) & C.flat.above(point)
    fitted = straight(rules, X, y, discrete=discrete)
    found = fitted.change_point(point)
    typed = straight(moves.below(6) & C.flat.above(6), X, y, discrete=discrete)
    assert found.position == 6.0 and not found.no_stretch and found.cost > 3.84
    assert not found.changes_nothing  # though the fit that chose the smoothing was level there
    assert fitted._reml_lambdas["x"] == pytest.approx(typed._reml_lambdas["x"], rel=1e-9)
    predictions = [m.predict(X) for m in (fitted, typed)]
    np.testing.assert_allclose(*predictions, rtol=1e-6)
    left, right = (np.sign(slope) * np.log(fitted.predict(pd.DataFrame({"x": x})))
                   for x in (np.linspace(0, 6, 101), np.linspace(6, 10, 101)))  # fmt: skip
    assert np.ptp(left) > 0.3 and np.ptp(right) < 1e-8
    free = straight(knee(sg.change_point()) if slope > 0 else None, X, y, discrete=discrete)
    assert free._reml_lambdas["x"] > 100 * fitted._reml_lambdas["x"]


@pytest.mark.parametrize("kind", ["ps", "cr"])
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_the_cost_where_within_leaves_the_end_out_is_the_fit_there_s(method, discrete, kind):
    """The curve is free again where its basis holds it level, at the same smoothing."""
    X, y, exposure = knee_book(truth="rise", n=3000)
    offset = np.log(exposure)
    within, free = sg.change_point(within=(3, 8)), sg.change_point(within=(3, 12.5))

    def fit(point, x=None, z=None):
        made = model(knee(point), z, n_knots=11, kind=kind, discrete=discrete, x=x)
        getattr(made, method)(X, y, offset=offset)
        return made

    if method == "fit":
        inside, whole = fit(within), fit(free)
    else:
        inside = fit(within)
        at = {name: {"lambda_policy": FIXED(inside._reml_lambdas[name])} for name in ("x", "z")}
        whole = fit(free, at["x"], sg.Spline(kind="ps", n_knots=8, **at["z"]))
    found, beside = inside.change_point(within), whole.change_point(free)
    assert found.position in beside.candidates and beside.position == X["x"].max()
    above_the_end = beside.criterion[beside.candidates.index(found.position)]
    assert found.cost == pytest.approx(above_the_end, abs=1e-5)
    assert found.cost > 3.84


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("start", ["typed", "found"])
def test_the_fit_a_cost_is_measured_from_keeps_the_other_level_stretch(
    monkeypatch, start, discrete
):
    """The basis holds two, below a knot and above 10, and lets go of the one the cost is of."""
    X, y, exposure = knee_book(truth="rise", n=3000)
    unheld, freed = change_point_ops._Refits.unheld, []

    def spy(*args):
        freed.append(unheld(*args))
        return freed[-1]

    monkeypatch.setattr(change_point_ops._Refits, "unheld", spy)

    def fit(end):
        low = 2.0 if start == "typed" else sg.change_point(within=(0.5, 3.5))
        point = sg.change_point(within=(7, end))
        rules = C.flat.below(low) & C.increasing.within(low, point) & C.flat.above(point)
        made = sg.SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            spline_penalty=1.0,
            features={"x": sg.Spline(kind="ps", knots=np.arange(1.0, 12.0), constraint=rules)},
            discrete=discrete,
        ).fit(X, y, offset=np.log(exposure))
        return made.change_point(point)

    found = fit(10)
    let_go = freed[-1]
    beside = fit(12.5)  # no level stretch above the end, so nothing to let go of there
    assert (
        list(found.others.values())
        == list(beside.others.values())
        == ([] if start == "typed" else [1.0])
    )
    above_the_end = beside.criterion[beside.candidates.index(found.position)]
    assert beside.position == X["x"].max()
    assert found.cost == pytest.approx(above_the_end, rel=1e-6) and found.cost > 3.84
    end = let_go.at({**found.others, found.point: X["x"].max()}).fit.result
    below = (X["x"] < (1.9 if start == "typed" else 0.9)).to_numpy()
    eta = linear_predictor(let_go.model._dm, end, None)
    assert np.ptp(eta[below]) < 1e-9 and np.ptp(eta) > 1.0


def test_a_turn_kept_from_the_end_says_so():
    """Its smoothing is chosen without it, as a typed turn's is, and levels the curve."""
    X, y = straight_book(0.08)
    point = sg.change_point(within=(3, 6))
    with pytest.warns(UserWarning) as caught:
        found = straight(turn(point), X, y).change_point(point)
    (message,) = (str(w.message) for w in caught if "change point" in str(w.message))
    assert re.fullmatch(
        r"feature 'x': the fit is better by [\d.]+ with its change point at the end of the range, "
        r"which change_point\(within=\(3, 6\)\) leaves out\. The smoothing is chosen without the "
        r"rules that end there, and can leave the input little or no effect under them; widen "
        r"within=, or drop those rules",
        message,
    )
    end = found.better_end
    assert (end.position, end.throughout) == (X["x"].min(), "rises") and end.by > 50.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for rules in (turn(sg.change_point()), knee(sg.change_point(within=(3, 6)))):
            straight(rules, X, y)
        model(turn(point)).fit(X, y)  # at a smoothing that was typed


@pytest.mark.parametrize("z", [{}, {"z": sg.Spline(kind="ps", n_knots=5)}], ids=["x", "x and z"])
def test_a_typed_smoothing_is_not_said_to_be_the_fit_s(z):
    """The end of the range still fits better, and no advice on the smoothing is given."""
    X, y = straight_book(0.08)
    point = sg.change_point(within=(3, 6))
    x = sg.Spline(
        kind="ps", knots=np.arange(1.0, 10.0), constraint=turn(point), lambda_policy=FIXED(1e6)
    )
    made = sg.SuperGLM(family="poisson", selection_penalty=0.0, features={"x": x, **z})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = made.fit_reml(X, y).change_point(point)
    assert found.better_end.by > 50.0
    assert not [w for w in caught if "change point" in str(w.message)]


@pytest.mark.parametrize("kind", ["ps", "cr"])
def test_the_end_fits_no_worse_than_the_rule_that_is_left(kind):
    """A turn at the lowest value against ``increasing`` typed, whose ``ps`` rows ask for more."""
    x = np.linspace(0.0, 10.0, 400)
    X, y = pd.DataFrame({"x": x, "z": np.sin(x)}), np.exp(0.04 * x**2 + 2.0)
    point = sg.change_point()
    fitted, typed = (
        model(rules, kind=kind, n_knots=8, penalty=0.01).fit(X, y, tol=1e-10)
        for rules in (turn(point), C.increasing)
    )
    assert fitted.change_point(point).position == 0.0
    gain = criterion(typed) - criterion(fitted)
    assert gain > 1e-6 if kind == "ps" else abs(gain) < 1e-9


@pytest.mark.parametrize(
    "truth, position, located, cost",
    [("corner", 8.0, True, 2.27), ("rise", 12.0, True, 53.37), ("level", 1.0, False, 0.0)],
)
def test_a_knee(truth, position, located, cost):
    X, y, exposure = knee_book(truth=truth)
    point = sg.change_point()
    fitted = model(knee(point), sg.Numeric(), n_knots=11).fit(X, y, offset=np.log(exposure))
    found = fitted.change_point(point)
    assert found.chosen_by == "longest_stretch"
    assert found.position == pytest.approx(position, abs=0.02)
    assert found.located is located
    assert found.cost == pytest.approx(cost, abs=0.02)
    assert found.tied == ()
    assert found.no_stretch is (truth == "rise")
    if truth != "level":  # every other position asks more of the curve
        assert found.reference.positions == {point: found.candidates[-1]}
    at = -2 if found.no_stretch else found.candidates.index(found.position)
    assert found.cost == pytest.approx(found.criterion[at], abs=1e-9)
    left, right = sides(fitted, found.position)
    assert np.all(np.diff(left) >= -1e-9)
    assert np.ptp(right) <= 1e-8


def test_the_order_two_rules_are_written_in_says_nothing():
    """At 9 the curve has no falling stretch left and is level above it, whichever comes first."""
    X, y, exposure = knee_book(truth="rise", n=3000)
    point = sg.change_point()
    falls, level = C.decreasing.within(point, 9), C.flat.above(point)
    first, second = (
        model(rules, sg.Numeric(), n_knots=11)
        .fit(X, y, offset=np.log(exposure))
        .change_point(point)
        for rules in (falls & level, level & falls)
    )
    for found in (first, second):
        assert found.position == pytest.approx(9.0, abs=0.01)
        assert not found.no_stretch and found.wording.kind == "level"
    assert first.sentences == second.sentences


@pytest.mark.parametrize("kind", ["ps", "cr"])
def test_a_bend_keeps_each_curvature_on_its_side(kind):
    X, _, exposure = turn_book(n=4000)
    s_shape = 1.2 / (1.0 + np.exp(-(X["x"] - 50.0) / 6.0))
    y = np.random.default_rng(2).poisson(exposure * np.exp(s_shape)).astype(float)
    point = sg.change_point()
    rules = C.convex.below(point) & C.concave.above(point)
    fitted = model(rules, kind=kind, penalty=0.5).fit(X, y, offset=np.log(exposure))
    found = fitted.change_point(point)
    assert 35.0 < found.position < 65.0
    left, right = sides(fitted, found.position)
    assert np.all(np.diff(left, 2) >= -1e-10) and np.all(np.diff(right, 2) <= 1e-10)
    assert np.diff(left, 2).max() > 1e-6 and np.diff(right, 2).min() < -1e-6


def test_two_change_points_in_one_term():
    """Falls, level, rises: the pair is chosen together, and its one level stretch is level."""
    X, y, exposure = turn_book(n=1500)
    a, b = sg.change_point(), sg.change_point()
    rules = C.decreasing.below(a) & C.flat.within(a, b) & C.increasing.above(b)
    fitted = model(rules, kind="cr", n_knots=7).fit(X, y, offset=np.log(exposure))
    first, second = fitted.change_points
    assert (first.point, second.point) == (a, b)
    assert first.position <= second.position
    assert first.others == {b: second.position} and second.others == {a: first.position}
    assert first.chosen_by == second.chosen_by == "longest_stretch"
    assert first.combinations == second.combinations == 41
    assert [why for _, why in first.left_out] and first.left_out == second.left_out
    spec = fitted._specs["x"]
    grid = [np.linspace(*ends, 501) for ends in (
        (spec._lo, first.position), (first.position, second.position), (second.position, spec._hi)
    )]  # fmt: skip
    falls, level, rises = (curve(fitted, part) for part in grid)
    assert np.all(np.diff(falls) <= 1e-9) and np.all(np.diff(rises) >= -1e-9)
    assert np.ptp(level) <= 1e-8
    if first.held_level is not None:
        held = np.linspace(first.held_level.lo, first.held_level.hi, 501)
        assert np.ptp(curve(fitted, held)) <= 1e-8
        assert first.held_level.hi - first.held_level.lo > second.position - first.position


def test_a_level_stretch_wider_than_its_rule_is_said():
    """20 is inside a knot span, and the curve is level on the whole of it."""
    X, y, exposure = turn_book(n=1500)
    reports = []
    for level in (lambda p: C.flat.below(p), lambda p: C.flat.within(20, p)):
        point = sg.change_point()
        fitted = model(level(point) & C.increasing.above(point), kind="cr", n_knots=7)
        fitted.fit(X, y, offset=np.log(exposure))
        reports.append(fitted.change_point(point))
        spec = fitted._specs["x"]
        assert np.ptp(curve(fitted, np.linspace(spec._lo, reports[-1].position, 501))) <= 1e-8
    exact, wider = reports
    assert exact.held_level is None
    assert (wider.held_level.lo, wider.held_level.hi) == (spec._lo, wider.position)


def test_two_related_terms_are_searched_together():
    """One term at a time stops at 22 above the joint best."""
    X, y = related_book()
    a, b = (sg.change_point(within=(0.1, 0.9)) for _ in range(2))
    fitted = sg.SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.05,
        features={
            "x": sg.Spline(kind="ps", n_knots=4, constraint=turn(a)),
            "z": sg.Spline(kind="ps", n_knots=4, constraint=turn(b)),
        },
    ).fit(X, y)
    first, second = fitted.change_points
    assert (first.position, second.position) == pytest.approx((0.7991, 0.1524), abs=1e-4)
    assert first.combinations == second.combinations == 16
    assert first.others == {b: second.position}
    # each with the other where it was found
    assert first.criterion == pytest.approx((121.4, 121.4, 121.4, 0.0), abs=0.1)
    assert second.criterion == pytest.approx((0.0, 1065.3, 1065.3, 1065.3), abs=0.1)
    assert first.reference.positions == {a: first.position, b: second.position}
    assert first.reference.criterion == pytest.approx(criterion(fitted), rel=1e-12)


def test_the_dispersion_scales_the_comparison():
    """Gamma: a position is compared in units of the fit without the rules' Pearson dispersion."""
    X, _, _ = turn_book(n=1500)
    mean = np.exp(0.0009 * (X["x"] - 45.0) ** 2)
    y = mean * np.random.default_rng(4).gamma(0.5, 2.0, len(X))
    point = sg.change_point()
    fitted = model(turn(point), family="gamma").fit(X, y)
    plain = model(None, family="gamma").fit(X, y)
    found = fitted.change_point(point)
    assert found.scaled and found.dispersion == pytest.approx(plain.result.phi, rel=1e-8)
    assert found.dispersion > 1.5
    at = {p: model(turn(p), family="gamma").fit(X, y, tol=1e-10) for p in found.candidates[1:4]}
    best = model(turn(found.position), family="gamma").fit(X, y, tol=1e-10)
    for (position, fit), value in zip(at.items(), found.criterion[1:], strict=False):
        rise = criterion(fit) - criterion(best)
        assert value == pytest.approx(rise / found.dispersion, abs=1e-4), position


def test_without_a_dispersion_positions_are_compared_unscaled(monkeypatch):
    """The fit without the rules made to report none, as an exact fit does."""
    X, _, _ = turn_book(n=800)
    y = 0.0009 * (X["x"] - 45.0) ** 2 + np.random.default_rng(7).normal(0.0, 0.3, 800)
    point = sg.change_point()
    scaled = model(turn(point), family="gaussian").fit(X, y).change_point(point)
    search = change_point_ops.search
    monkeypatch.setattr(
        change_point_ops,
        "search",
        lambda model, base, *rows, **kwargs: search(model, replace(base, phi=0.0), *rows, **kwargs),
    )
    found = model(turn(point), family="gaussian").fit(X, y).change_point(point)
    assert not found.scaled and found.dispersion == 0.0
    in_its_units = np.array(scaled.criterion) * scaled.dispersion
    np.testing.assert_allclose(found.criterion, in_its_units, rtol=1e-6)
    assert found.position == scaled.position
    assert len(found.about_as_well) > len(scaled.about_as_well)


@pytest.mark.parametrize("kind", ["ps", "cr"])
@pytest.mark.parametrize("penalty", [1e-6, 1e-8])
def test_equal_fits_take_the_lowest_position(kind, penalty):
    """Level between 3 and 9, so 5, 6 and 7 give the same fit and differ in the last bits."""
    x = np.linspace(0.0, 12.0, 181)
    y = 0.02 * (np.maximum(3 - x, 0) ** 3 + 1.23 * np.maximum(x - 9, 0) ** 3) + 3.7
    point = sg.change_point(within=(5, 7))
    fitted = sg.SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=penalty,
        features={"x": sg.Spline(kind=kind, knots=np.arange(1.0, 12.0), constraint=turn(point))},
    ).fit(pd.DataFrame({"x": x}), y)
    found = fitted.change_point(point)
    assert found.position == 5.0
    assert found.tied == (5.0, 6.0, 7.0)


@pytest.mark.parametrize("within", [None, (0, 60), (20, 60)])
def test_an_end_is_said(within):
    """The end of the range, which ``within=`` may reach, or the end of the search."""
    X, y, exposure = turn_book(truth="rise")
    point = sg.change_point(within=within)
    found = model(turn(point)).fit(X, y, offset=np.log(exposure)).change_point(point)
    assert found.position == found.candidates[0] and found.at_end == "lowest"
    inside = within == (20, 60)
    assert found.range_end is not inside and found.throughout == (None if inside else "rises")
    assert found.position == pytest.approx(23.55 if inside else X["x"].min(), abs=0.01)


# What the search reads: the weights, the offset, and the model's other rules.


def test_rows_of_no_weight_change_nothing():
    X, y, exposure = turn_book(seed=5, n=1500, truth="two")
    absurd = pd.concat([X, X.iloc[:500]], ignore_index=True)
    point = sg.change_point()
    alone = model(turn(point)).fit(X, y, offset=np.log(exposure)).change_point(point)
    beside = model(turn(point)).fit(
        absurd,
        np.r_[y, np.full(500, 1e6)],
        sample_weight=np.r_[np.ones(len(y)), np.zeros(500)],
        offset=np.log(np.r_[exposure, np.full(500, 1e-3)]),
    )
    found = beside.change_point(point)
    assert found.position == alone.position
    np.testing.assert_allclose(found.criterion, alone.criterion, atol=1e-5)


@pytest.mark.parametrize("what", ["weights", "offset"])
def test_weights_and_the_offset_move_the_position(what):
    """Each moves it, to the one the typed fits agree on."""
    X, y, exposure = turn_book(seed=5, n=1500, truth="two")
    left = X["x"].to_numpy() < 54.0
    rows = {"offset": np.log(exposure)}
    if what == "weights":
        rows["sample_weight"] = np.where(left, 2.0, 0.5)
    else:
        rows["offset"] = rows["offset"] + np.where(left, 0.4, 0.0)
    point = sg.change_point()
    plain = model(turn(point)).fit(X, y, offset=np.log(exposure)).change_point(point)
    fitted = model(turn(point)).fit(X, y, **rows)
    found = fitted.change_point(point)
    assert found.position != plain.position
    typed = {p: model(typed_turn(found, p)).fit(X, y, **rows, tol=1e-10) for p in found.candidates}
    assert_best_of_the_typed(
        found, typed, lambda chosen: [m.predict(X, offset=rows["offset"]) for m in (fitted, chosen)]
    )


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_cap_beside_a_found_turn_holds(method):
    X, y, exposure = turn_book()
    point = sg.change_point()
    fitted = model(turn(point) & C.cap(0.7, 1.6))
    getattr(fitted, method)(X, y, offset=np.log(exposure))
    relativity = fitted.relativities()["x"]["relativity"]
    assert relativity.min() >= 0.7 - 1e-9 and relativity.max() <= 1.6 + 1e-9
    assert relativity.max() > 1.59  # the cap binds
    left, right = sides(fitted, fitted.change_point(point).position)
    assert np.all(np.diff(left) <= 1e-9) and np.all(np.diff(right) >= -1e-9)


@pytest.mark.parametrize("shape", ["turn", "knee"])
@pytest.mark.parametrize("kind", ["ps", "cr"])
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_slope_limit_beside_a_change_point_holds(method, discrete, kind, shape):
    """At every point of the published fit, and in the fit at every position."""
    X, y, exposure = turn_book() if shape == "turn" else knee_book()
    shaped, limit = (
        (turn, C.max_step(0.03, per=1)) if shape == "turn" else (knee, C.max_step(0.15, per=1))
    )

    def fit(rules, **kwargs):
        fitted = model(rules, kind=kind, discrete=discrete)
        return getattr(fitted, method)(X, y, offset=np.log(exposure), **kwargs)

    def steps(fitted):
        """The factor the prediction changes by over one unit, at every point."""
        spec = fitted._specs["x"]
        grid = np.linspace(spec._lo, spec._hi, 2001)
        return np.exp(np.diff(curve(fitted, grid)) / np.diff(grid))

    point = sg.change_point()
    fitted = fit(limit & shaped(point))
    found = fitted.change_point(point)
    assert set(found.state) == {"converged"}
    factor = steps(fitted)
    up, down = limit.bounds
    assert factor.max() == pytest.approx(1 + up, rel=1e-8)  # reached
    assert factor.min() >= (1 - down) * (1 - 1e-9)
    left, right = map(np.diff, sides(fitted, found.position))
    if shape == "turn":
        assert factor.min() == pytest.approx(1 - down, rel=1e-8)
        assert np.all(left <= 1e-9) and np.all(right >= -1e-9)
    else:
        assert np.all(left >= -1e-9) and np.all(np.abs(right) <= 1e-9)
    assert steps(fit(shaped(found.position))).max() > 1.01 * (1 + up)  # the limit has work to do
    if method == "fit":
        spec = fitted._specs["x"]
        inside = {
            p: deviance
            for p, deviance in zip(found.candidates, found.deviance, strict=True)
            if spec._lo < p < spec._hi
        }
        typed = [fit(limit & shaped(p), tol=1e-10)._result.deviance for p in inside]
        np.testing.assert_allclose(list(inside.values()), typed, atol=1e-6)


# What ``x`` and ``z`` each may do beside the other: a rule, or a limit on the slope per unit.
REACHING = [(C.increasing, None), (C.max_step(0.3, per=1), C.max_step(0.02, per=1))]


@pytest.mark.parametrize("reach, beside", REACHING, ids=["increasing", "slope limit"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_found_turn_beside_a_reaching_rule(method, reach, beside):
    """The reaching rule holds in every slice, and the position is the best of the typed fits.

    A slope limit beside the turn itself holds on its own curve.
    """
    X, _, exposure = turn_book(n=1500)
    x, z = X["x"].to_numpy(), X["z"].to_numpy()
    eta = 0.0009 * (x - 45.0) ** 2 + 0.2 * z - 0.02 * (x - 45.0) * z
    y = np.random.default_rng(6).poisson(exposure * np.exp(eta - 1.0)).astype(float)

    def fit(rules, reach=reach.with_interactions, smoothing=None):
        fixed = {} if smoothing is None else {"lambda_policy": FIXED(smoothing)}
        built = sg.SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            spline_penalty=1.0,
            terms=[
                sg.s("z", kind="ps", n_knots=4, constraint=reach, **fixed),
                sg.s("x", kind="ps", n_knots=6, constraint=rules, **fixed),
                sg.ti("z", "x"),
            ],
        )
        getattr(built, method)(X, y, offset=np.log(exposure))
        return built

    def slopes(fitted):
        """The least and the greatest change per unit of z, in any slice."""
        zs, xs = np.linspace(z.min(), z.max(), 60), np.linspace(x.min(), x.max(), 40)
        grid = pd.DataFrame({"z": np.tile(zs, 40), "x": np.repeat(xs, 60)})
        rise = np.diff(np.log(fitted.predict(grid)).reshape(40, 60), axis=1)
        return rise.min() / (zs[1] - zs[0]), rise.max() / (zs[1] - zs[0])

    def shaped(rules):
        return rules if beside is None else rules & beside

    point = sg.change_point()
    fitted = fit(shaped(turn(point)))
    least, most = (0.0, np.inf) if reach.per is None else reach._slope
    low, high = slopes(fitted)
    assert low >= least - 1e-9 and high <= most + 1e-9
    assert slopes(fit(None, reach=None))[0] < least - 0.05  # the rule binds
    found = fitted.change_point(point)
    main = fitted.term_inference("x")
    below = np.diff(main.log_relativity[main.x <= found.position])
    above = np.diff(main.log_relativity[main.x >= found.position])
    assert np.all(below <= 1e-9) and np.all(above >= -1e-9)
    if beside is not None:
        own = np.diff(main.log_relativity) / np.diff(main.x)
        least, most = beside._slope
        assert own.min() >= least - 1e-9 and own.max() <= most + 1e-9
        assert own.max() > most - 1e-6  # it binds
    if method == "fit":
        typed = {p: criterion(fit(shaped(typed_turn(found, p)))) for p in found.candidates}
        assert found.position == min(typed, key=typed.get)


# Refits that fail, stop short, or change nothing.


def ended(monkeypatch, failing, *, how="infeasible"):
    """Make the refits whose place in the search is in ``failing`` end outside their rules."""
    real, seen = change_point_ops.fit_irls_direct, []

    def fit(*args, **kwargs):
        output = real(*args, **kwargs)
        if kwargs.get("compute_rank_info", True):
            return output  # the one that is published
        seen.append(None)
        if len(seen) - 1 not in failing:
            return output
        warnings.warn("a fit nobody is given", RuntimeWarning, stacklevel=2)
        if how == "refused":
            raise np.linalg.LinAlgError
        return replace(output[0], converged=False, termination_reason="constraint_infeasible"), None

    monkeypatch.setattr(change_point_ops, "fit_irls_direct", fit)
    monkeypatch.setattr(change_point_ops._Refits, "stepped", lambda *_: None)


@pytest.mark.parametrize("how", ["infeasible", "refused"])
def test_a_position_whose_rules_cannot_be_met_never_wins(monkeypatch, how):
    """The best one's fit ends outside its rules, or the solver refuses it. It warns of nothing."""
    X, y, exposure = turn_book(n=1500)
    point = sg.change_point()
    best = model(turn(point)).fit(X, y, offset=np.log(exposure)).change_point(point)
    at = best.candidates.index(best.position)
    ended(monkeypatch, {at}, how=how)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = model(turn(point)).fit(X, y, offset=np.log(exposure)).change_point(point)
    assert found.state[at] == "failed" and found.state.count("converged") == 13
    assert found.criterion[at] is None and found.deviance[at] is None
    assert found.position != best.position and best.position not in found.about_as_well
    assert found.criterion[found.candidates.index(found.position)] == 0.0


@pytest.mark.parametrize("retain_fit_state", [True, False])
@pytest.mark.parametrize("method", ["fit", "fit_reml", "fixed"])
def test_no_position_could_be_fitted(monkeypatch, method, retain_fit_state):
    """The fit without the found rules, its typed ones held, and a warning."""
    X, y, exposure = turn_book(n=1500)
    point = sg.change_point()
    x = {"lambda_policy": FIXED(5.0)} if method == "fixed" else {}
    z = sg.Spline(kind="ps", n_knots=8, **x)
    kwargs = {"x": x, "retain_fit_state": retain_fit_state}
    route = "fit" if method == "fit" else "fit_reml"
    cap = C.cap(0.8, 1.4)
    typed = model(cap, copy.deepcopy(z), **kwargs)
    getattr(typed, route)(X, y, offset=np.log(exposure))
    ended(monkeypatch, range(14))
    fitted = model(turn(point) & cap, copy.deepcopy(z), **kwargs)
    with pytest.warns(ShapeConstraintIgnoredWarning) as caught:
        getattr(fitted, route)(X, y, offset=np.log(exposure))
    assert str(caught[0].message) == (
        "no position of the change point on 'x' could be fitted, so this fit leaves out "
        "decreasing.below(change_point()) & increasing.above(change_point()); relax the rules, "
        "or type a position"
    )
    found = fitted.change_point(point)
    assert found.position is None and set(found.state) == {"failed"} and len(found.candidates) == 14
    assert set(found.criterion) == set(found.deviance) == {None}
    assert (found.chosen_by, found.located, found.reference, found.cost) == (None,) * 4
    assert found.rules == "decreasing.below(change_point()) & increasing.above(change_point())"
    predictions = [m.predict(X, offset=np.log(exposure)) for m in (fitted, typed)]
    np.testing.assert_allclose(*predictions, rtol=1e-9)
    relativity = fitted.relativities()["x"]["relativity"]
    assert relativity.max() <= 1.4 + 1e-9 and relativity.max() > 1.39
    held = [
        next(g for g in m._groups if g.feature_name == "x").constraints for m in (fitted, typed)
    ]
    np.testing.assert_allclose(held[0].A, held[1].A, atol=1e-12)


def test_a_level_stretch_every_position_has_is_said_to_stay(monkeypatch):
    """The basis holds one at each end, so a fit with no position is level there, and says so."""
    X, y, exposure = knee_book(truth="rise", n=3000)
    start, point = sg.change_point(within=(0.5, 3.5)), sg.change_point(within=(7, 10.5))
    rules = C.flat.below(start) & C.increasing.within(start, point) & C.flat.above(point)
    ended(monkeypatch, range(3 * 4))
    fitted = sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"x": sg.Spline(kind="ps", knots=np.arange(1.0, 12.0), constraint=rules)},
    )
    with pytest.warns(ShapeConstraintIgnoredWarning) as caught:
        fitted.fit(X, y, offset=np.log(exposure))
    low, high = (f"{end:.6g}" for end in (X["x"].min(), X["x"].max()))
    assert str(caught[0].message).endswith(
        f"so this fit leaves out {rules.describe()}, but holds the curve level on [{low}, 1] and "
        f"[10, {high}], as every position does; relax the rules, or type a position"
    )
    held = (f"[{low}, 1]", f"[10, {high}]")
    for found, there in zip(fitted.change_points, held, strict=True):
        assert found.position is None and found.sentences[-1].endswith(
            f", but holds the curve level on {there}, as every position does."
        )
    eta = np.log(fitted.predict(pd.DataFrame({"x": [0.1, 0.9, 2.0, 8.0, 10.1, 11.9]})))
    np.testing.assert_allclose(np.diff(eta)[[0, 4]], 0.0, atol=1e-9)
    assert np.all(np.diff(eta)[1:4] > 0.05)


def test_the_published_fit_is_the_winning_refit():
    """Two iterations: nothing converges, 6 wins, and the fit is the 6 in the report. Run on from
    there, its deviance would fall to 93.76."""
    point = sg.change_point()
    with pytest.warns(sg.ConvergenceWarning):
        fitted, _ = sparse(point, max_iter=2)
    found = fitted.change_point(point)
    assert set(found.state) == {"not_converged"}
    assert found.position == 6.0
    assert not fitted.result.converged and fitted.result.n_iter == 2
    assert found.deviance[found.candidates.index(6.0)] == fitted.result.deviance
    assert fitted.result.deviance > 93.8
    assert np.all(np.isfinite(fitted.relativities(with_se=True)["x"]["se_log_relativity"]))


def test_separation_is_refused_on_the_fit_that_is_published(monkeypatch):
    """Every count is at the highest input, so only a curve that may not rise to it is finite."""
    X = pd.DataFrame({"x": np.tile(np.arange(13.0), 40)})
    y = np.where(X["x"] == 12.0, 2.0, 0.0)

    def fit(rule):
        spec = sg.Spline(
            kind="ps",
            knots=np.arange(1.0, 12.0),
            constraint=rule.above(sg.change_point(within=(3, 6))),
        )
        return sg.SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            spline_penalty=1.0,
            separation="error",
            features={"x": spec},
        ).fit(X, y)

    result = fit(C.decreasing).result
    assert result.converged and result.separation_message is None
    with pytest.raises(sg.SeparationError):
        fit(C.increasing)
    ended(monkeypatch, range(4))
    with pytest.raises(sg.SeparationError):
        fit(C.decreasing)  # the fit without the rule


@pytest.mark.parametrize("family", ["poisson", "gaussian", "gamma"])
def test_a_solve_publishes_where_another_ended(family):
    """Without an iteration, and with the statistics of the solve that formed them itself."""
    X, y, exposure = turn_book(n=800)
    y = y if family == "poisson" else 1.0 + y + np.random.default_rng(1).uniform(size=800)
    built = model(turn(40.0), family=family).fit(X, y)
    solve = {
        "X": built._dm,
        "y": y,
        "weights": np.random.default_rng(2).uniform(0.5, 2.0, 800),
        "family": built._distribution,
        "link": built._link,
        "groups": built._groups,
        "lambda2": 5.0,
        "max_iter": 2,
        "weight_semantics": "prior",
        "separation": "record",
        "_published": True,
    }
    whole, _ = fit_irls_direct(**solve, record_diagnostics=True)
    end = Settled()
    lean, _ = fit_irls_direct(
        **solve,
        record_diagnostics=True,
        compute_rank_info=False,
        _compute_fit_statistics=False,
        _compute_reml_geometry=False,
        _settled=end,
    )
    assert end.result is lean and len(end.active_set) > 0
    published, _ = fit_irls_direct(**solve, **change_point_ops._start(lean), _settled=end)
    assert np.array_equal(published.beta, lean.beta)
    assert published.intercept == pytest.approx(lean.intercept, rel=1e-12)
    assert (published.n_iter, published.converged, published.termination_reason) == (
        lean.n_iter,
        lean.converged,
        lean.termination_reason,
    )
    assert [row.iteration for row in published.iteration_log] == [1, 2]
    assert published.deviance == pytest.approx(whole.deviance, rel=1e-12)
    assert published.effective_df == pytest.approx(whole.effective_df, rel=1e-10)
    assert published.phi == pytest.approx(whole.phi, rel=1e-10)
    assert published.log_det_H == pytest.approx(whole.log_det_H, rel=1e-10)
    assert published.rank_info.face.shape == whole.rank_info.face.shape


def test_rules_the_curve_already_meets_change_nothing():
    X, y, exposure = turn_book()
    point = sg.change_point(within=(20, 40))
    strong = {"penalty": 2000.0}
    fitted = model(C.decreasing.below(point), **strong).fit(
        X, y, offset=np.log(exposure), tol=1e-10
    )
    plain = model(None, **strong).fit(X, y, offset=np.log(exposure), tol=1e-10)
    found = fitted.change_point(point)
    assert found.changes_nothing and found.position == found.candidates[-1]
    assert found.cost == pytest.approx(0.0, abs=1e-6)
    predictions = [m.predict(X, offset=np.log(exposure)) for m in (fitted, plain)]
    np.testing.assert_allclose(*predictions, rtol=1e-8)


def test_a_tie_with_the_fit_without_the_rules_is_not_said_to_change_nothing():
    """At a weight of 2e-9 two positions tie with it, and the predictions still move."""
    point = sg.change_point()
    fitted, predict = sparse(point, scale=1e-8)
    plain, _ = sparse(None, scale=1e-8)
    found = fitted.change_point(point)
    assert len(found.tied) > 1
    assert np.max(np.abs(predict(fitted) - predict(plain))) > 20.0
    assert not found.changes_nothing


def test_a_rule_a_level_stretch_restates_is_not_said_to_change_nothing():
    """Its rows ask for less than they do without the level stretch, and the curve moves."""
    x = np.linspace(0.0, 1.0, 201)
    X, y = pd.DataFrame({"x": x}), x**2
    point = sg.change_point()
    fitted, plain = (
        sg.SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            spline_penalty=0.0,
            features={"x": sg.Spline(kind="ps", knots=[0.2, 0.4, 0.6, 0.8], constraint=rules)},
        ).fit(X, y)
        for rules in (C.increasing & C.flat.above(point), C.increasing)
    )
    found = fitted.change_point(point)
    assert found.position == 1.0 and found.no_stretch
    assert np.max(np.abs(fitted.predict(X) - plain.predict(X))) > 1e-3
    assert not found.changes_nothing


def test_a_rule_with_no_row_left_changes_nothing():
    """A found rule wholly inside a typed level stretch asks for nothing more."""
    X, y, exposure = turn_book(n=1500)
    point = sg.change_point(within=(60, 80))
    rules = C.flat.above(55) & C.increasing.above(point)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 55 is not a knot
        fitted = model(rules).fit(X, y, offset=np.log(exposure), tol=1e-10)
        plain = model(C.flat.above(55)).fit(X, y, offset=np.log(exposure), tol=1e-10)
    found = fitted.change_point(point)
    assert found.changes_nothing and found.located is False
    assert found.position == found.candidates[0]  # the longest stretch above it
    predictions = [m.predict(X, offset=np.log(exposure)) for m in (fitted, plain)]
    np.testing.assert_allclose(*predictions, rtol=1e-8)


# An ordered term.

# Eight levels whose order is not the alphabet's: the curve falls to "B" and rises after it.
LEVELS = ["H", "C", "A", "B", "G", "D", "F", "E"]


def bands():
    rng = np.random.default_rng(5)
    place = rng.integers(0, 8, 3000)
    z = rng.normal(size=3000)
    X = pd.DataFrame({"band": np.array(LEVELS)[place], "z": z})
    eta = 0.12 * (place - 3.0) ** 2 + 0.1 * z - 1.0
    return X, rng.poisson(np.exp(eta)).astype(float)


def ordered(rules, smoothing=None, levels=None, **kwargs):
    fixed = {} if smoothing is None else {"lambda_policy": FIXED(smoothing)}
    basis = sg.Spline(kind="ps", n_knots=5, constraint=rules, **fixed)
    return sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=1.0,
        features={
            "band": sg.OrderedCategorical(**(levels or {"order": LEVELS}), basis=basis),
            "z": sg.Spline(kind="ps", n_knots=5, **fixed),
        },
        **kwargs,
    )


@pytest.mark.parametrize("rule", [None, C.cap(0.5, 2.0), C.max_step(0.6)])
@pytest.mark.parametrize("method", ["fit", "fit_reml", "fixed"])
def test_a_turn_on_an_ordered_term(method, rule):
    """It falls to the planted level and rises after it, and the rule typed beside it holds."""
    X, y = bands()
    route, smoothing = ("fit_reml", 1.0) if method == "fixed" else (method, None)
    beside = (lambda p: turn(p)) if rule is None else (lambda p: turn(p) & rule)
    point = sg.change_point()
    fitted = ordered(beside(point), smoothing)
    getattr(fitted, route)(X, y)
    found = fitted.change_point(point)
    assert found.position == "B"
    assert found.candidates == tuple(LEVELS)
    levels = pd.DataFrame({"band": LEVELS, "z": 0.0})
    steps = np.diff(np.log(fitted.predict(levels)))
    assert np.all(steps[:3] <= 1e-9) and np.all(steps[3:] >= -1e-9)
    if rule is None:
        assert steps[:3].sum() < -1.0 and steps[3:].sum() > 1.5
    elif rule.kind == "max_step":
        ratios = np.exp(steps)
        assert ratios.max() <= 1.6 + 1e-9 and ratios.min() >= 0.4 - 1e-9
        assert ratios.max() > 1.59  # the step limit binds
    else:
        relativity = fitted.relativities()["band"]["relativity"]
        assert relativity.min() >= 0.5 - 1e-9 and relativity.max() <= 2.0 + 1e-9
    if method == "fit":
        inside = found.candidates[1:-1]
        typed = {p: criterion(ordered(beside(p)).fit(X, y, tol=1e-10)) for p in inside}
        rises = np.array(list(typed.values())) - min(typed.values())
        np.testing.assert_allclose(found.criterion[1:-1], rises, atol=1e-6)


@pytest.mark.parametrize("shape", ["turn", "knee"])
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_slope_limit_beside_a_change_point_on_an_ordered_term(method, discrete, shape):
    """Each step between levels stays inside the limit to the power of their distance."""
    at = np.array([1.0, 2.0, 4.0, 5.0, 7.0, 8.0, 11.0, 12.0])
    levels = {"values": dict(zip(LEVELS, at.tolist(), strict=True))}
    X, y = bands()
    if shape == "knee":
        place = X["band"].map({level: i for i, level in enumerate(LEVELS)}).to_numpy()
        y = np.random.default_rng(8).poisson(np.exp(0.4 * np.minimum(place, 4) - 1)).astype(float)
    shaped = turn if shape == "turn" else knee
    limit = C.max_step(0.2, 0.15, per=1)
    least, most = limit._slope

    def fit(rules, **kwargs):
        return getattr(ordered(rules, levels=levels, discrete=discrete), method)(X, y, **kwargs)

    def curve_of(fitted):
        return np.log(fitted.predict(pd.DataFrame({"band": LEVELS, "z": 0.0})))

    point = sg.change_point()
    fitted = fit(limit & shaped(point))
    found = fitted.change_point(point)
    here = LEVELS.index(found.position)
    assert 0 < here < 7
    rises = np.diff(curve_of(fitted))
    slope = rises / np.diff(at)
    assert slope.min() >= least - 1e-9 and slope.max() <= most + 1e-9
    assert slope.max() > most - 1e-6  # it binds
    if shape == "turn":
        assert slope.min() < least + 1e-6
        assert np.all(rises[:here] <= 1e-9) and np.all(rises[here:] >= -1e-9)
    else:
        assert np.all(rises[:here] >= -1e-9) and np.all(np.abs(rises[here:]) <= 1e-9)
    if method == "fit":
        searched = dict(zip(found.candidates, found.deviance, strict=True))
        inside = [level for level in LEVELS[1:-1] if level in searched]
        assert len(inside) >= 5  # a knee at the second level leaves no curve
        typed = [fit(limit & shaped(level), tol=1e-10)._result.deviance for level in inside]
        np.testing.assert_allclose([searched[x] for x in inside], typed, atol=1e-6)


def test_a_knee_on_an_ordered_term_counts_levels():
    """The longest level stretch is the one over the most levels."""
    rng = np.random.default_rng(8)
    place = rng.integers(0, 8, 4000)
    X = pd.DataFrame({"band": np.array(LEVELS)[place], "z": rng.normal(size=4000)})
    y = rng.poisson(np.exp(0.15 * np.minimum(place, 4) - 1.0)).astype(float)
    point = sg.change_point()
    found = ordered(knee(point)).fit(X, y).change_point(point)
    assert found.chosen_by == "longest_stretch"
    assert found.position == found.about_as_well[0]
    assert found.position in LEVELS[3:6]


# Every route a fit can take.


@pytest.fixture
def searches(monkeypatch):
    """The refits of each search that runs."""
    seen, real = [], change_point_search.search

    def search(*args, **kwargs):
        outcome = real(*args, **kwargs)
        seen.append(outcome)
        return outcome

    monkeypatch.setattr(change_point_search, "search", search)
    return seen


@pytest.fixture
def smoothing_searches(monkeypatch):
    seen, real = [], fit_ops.optimize_reml_best

    def optimize(*args, **kwargs):
        seen.append(None)
        return real(*args, **kwargs)

    monkeypatch.setattr(fit_ops, "optimize_reml_best", optimize)
    return seen


def dispersed(n=1500):
    """Two dips, the counts spread beyond Poisson's, so that the found rules cost the fit a dip."""
    X, y, exposure = turn_book(seed=5, n=n, truth="two")
    return X, np.random.default_rng(9).poisson(y * 2.5 * np.random.default_rng(8).gamma(
        2.0, 0.5, n
    )).astype(float), np.log(exposure)  # fmt: skip


def test_fit_reml_searches_after_its_smoothing(searches, smoothing_searches):
    """The smoothing is the plain model's, and held for the search."""
    X, y, exposure = turn_book(n=1500)
    plain = model(None).fit_reml(X, y, offset=np.log(exposure))
    point = sg.change_point()
    fitted = model(turn(point)).fit_reml(X, y, offset=np.log(exposure))
    assert len(searches) == 1 and len(smoothing_searches) == 2
    assert fitted._reml_lambdas == pytest.approx(plain._reml_lambdas, rel=1e-6)
    assert fitted.change_point(point).deviance[
        fitted.change_point(point).candidates.index(fitted.change_point(point).position)
    ] == pytest.approx(fitted.result.deviance, rel=1e-12)


def test_fit_reml_at_a_fixed_smoothing_searches(searches):
    X, y, exposure = turn_book(n=1500)
    point = sg.change_point()
    fixed = {"lambda_policy": FIXED(5.0)}
    fitted = model(turn(point), sg.Spline(kind="ps", n_knots=8, **fixed), x=fixed)
    fitted.fit_reml(X, y, offset=np.log(exposure))
    same = sg.change_point()
    by_fit = model(turn(same)).fit(X, y, offset=np.log(exposure))
    assert len(searches) == 2
    assert fitted.change_point(point).position == by_fit.change_point(same).position
    np.testing.assert_allclose(
        fitted.change_point(point).criterion, by_fit.change_point(same).criterion, atol=1e-5
    )


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_theta_auto_is_the_theta_without_the_found_rules(method, searches, smoothing_searches):
    """Pin that change-point estimation runs once after theta settles and excludes found rules from auto theta.

    If this fails, a discovered change point shifts the NB2 size (beyond the joint search's
    1e-3 relative tolerance under ``fit_reml``) or triggers extra searches; a typed position
    keeps its rules in every fit.
    """
    X, y, offset = dispersed()
    point = sg.change_point()

    def fit(rules):
        fitted = model(rules, family=sg.NegativeBinomial(theta="auto"))
        return getattr(fitted, method)(X, y, offset=offset)

    fitted = fit(turn(point))
    assert len(searches) == 1
    through_search = len(smoothing_searches)
    plain = fit(None)
    assert len(smoothing_searches) == 2 * through_search
    found = fitted.change_point(point)
    typed = fit(typed_turn(found, found.position))
    assert fitted.theta_ == pytest.approx(plain.theta_, rel=1e-3)
    if method == "fit":
        # Under fit_reml, the rules shift theta by less than the joint search's 1e-3 tolerance.
        assert abs(typed.theta_ - plain.theta_) > 3 * abs(fitted.theta_ - plain.theta_)
    assert fitted._nb_profile_result.converged
    assert fitted._nb_profile_result.theta_hat == fitted.theta_
    if method == "fit_reml":
        # Theta can differ within the joint search's 1e-3 tolerance, and smoothing follows it.
        assert fitted._reml_lambdas == pytest.approx(plain._reml_lambdas, rel=3e-3)
    assert "_change_points_wait" not in vars(fitted)


@pytest.mark.parametrize("refits", [0, 1])
def test_a_theta_out_of_refits_still_searches(refits, searches, monkeypatch):
    """The alternation stops short of its fixed point, and the last fit of it searches."""
    monkeypatch.setattr(fit_ops, "_NB_JOINT_MAX_REFITS", refits)
    monkeypatch.setattr(fit_ops, "_NB_JOINT_RELATIVE_TOL", 0.0)
    X, y, offset = dispersed()
    point = sg.change_point()
    fitted = model(turn(point), family=sg.NegativeBinomial(theta="auto"))
    with pytest.warns(UserWarning, match="did not reach a joint fixed point"):
        fitted.fit_reml(X, y, offset=offset)
    assert len(searches) == 1
    assert fitted.change_point(point).position is not None
    assert not fitted._nb_profile_result.converged


@pytest.mark.parametrize("retain_fit_state", [True, False])
@pytest.mark.parametrize("mode", ["fit", "reml"])
def test_estimate_p_is_the_power_without_the_found_rules(mode, retain_fit_state, searches):
    X, y, offset = dispersed(500)
    y = y * np.random.default_rng(3).gamma(4.0, 0.25, len(y))
    kwargs = {"family": sg.Tweedie(p=1.5), "retain_fit_state": retain_fit_state}
    point = sg.change_point(within=(30, 60))
    fitted, plain = model(turn(point), **kwargs), model(None, **kwargs)
    search = {"fit_mode": mode, "p_bounds": (1.2, 1.7), "xatol": 0.02}
    found = fitted.estimate_p(X, y, offset=offset, **search)
    assert len(searches) == 1
    assert found.p_hat == pytest.approx(plain.estimate_p(X, y, offset=offset, **search).p_hat)
    if mode == "reml" and retain_fit_state:
        found.interval(0.2)
        assert len(searches) == 1
    at = fitted.change_point(point)
    assert at.position is not None
    typed = model(turn(at.position), **kwargs).estimate_p(X, y, offset=offset, **search)
    assert typed.p_hat != found.p_hat
    pickle.loads(pickle.dumps(found))


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("mode", ["fit", "reml"])
def test_estimate_theta_is_the_theta_without_the_found_rules(mode, searches):
    """Pin that ``estimate_theta`` runs one change-point search after theta settles and excludes found rules from theta.

    If this fails, a discovered change point alters the estimated NB2 size or causes extra searches.
    """
    X, y, offset = dispersed()
    kwargs = {"family": sg.NegativeBinomial(theta=2.0)}
    point = sg.change_point()
    fitted = model(turn(point), **kwargs)
    found = fitted.estimate_theta(X, y, offset=offset, fit_mode=mode)
    assert len(searches) == 1
    plain = model(None, **kwargs).estimate_theta(X, y, offset=offset, fit_mode=mode)
    # A constrained fit computes the REML determinant derivative from Fisher working weights
    # while an unconstrained fit uses observed working weights (within 4.5e-4 here).
    assert found.theta_hat == pytest.approx(plain.theta_hat, rel=1e-6 if mode == "fit" else 1e-3)
    at = fitted.change_point(point)
    typed = model(typed_turn(at, at.position), **kwargs)
    assert typed.estimate_theta(X, y, offset=offset, fit_mode=mode).theta_hat != found.theta_hat


def test_a_second_fit_searches_again(searches):
    X, y, exposure = turn_book()
    point = sg.change_point()
    fitted = model(turn(point)).fit(X, y, offset=np.log(exposure))
    assert fitted.change_point(point).position == pytest.approx(40.16, abs=0.01)
    X, y, exposure = turn_book(truth="two")
    fitted.fit(X, y, offset=np.log(exposure))
    assert fitted.change_point(point).position == pytest.approx(67.85, abs=0.01)
    assert len(searches) == 2 and len(fitted.change_points) == 1


@pytest.mark.parametrize("where", ["a refit", "the published fit", "after it"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_failed_fit_keeps_the_last_positions(monkeypatch, method, where):
    class StoppedError(Exception):
        pass

    X, y, exposure = turn_book(n=1500)
    point = sg.change_point()
    fitted = model(turn(point))
    getattr(fitted, method)(X, y, offset=np.log(exposure))
    before = fitted.change_points, fitted.predict(X), str(fitted.summary())
    real = change_point_ops.fit_irls_direct

    def stop(*args, **kwargs):
        if where == "a refit" or kwargs.get("compute_rank_info", True):
            raise StoppedError
        return real(*args, **kwargs)

    if where == "after it":
        monkeypatch.setattr(fit_ops, "_install_fit_state", stop)
    else:
        monkeypatch.setattr(change_point_ops, "fit_irls_direct", stop)
    X2, y2, exposure2 = turn_book(n=1500, truth="two")
    with pytest.raises(StoppedError):
        getattr(fitted, method)(X2, y2, offset=np.log(exposure2))
    assert fitted.change_points == before[0]
    np.testing.assert_allclose(fitted.predict(X), before[1], rtol=1e-12)
    assert str(fitted.summary()) == before[2]


def test_two_clones_do_not_share():
    X, y, exposure = turn_book(truth="two")
    point = sg.change_point()
    first = model(turn(point))
    second = first.clone_unfitted()
    first.fit(X, y, offset=np.log(exposure))
    with pytest.raises(RuntimeError, match="fit the model first"):
        second.change_point(point)
    X, y, exposure = turn_book(truth="two", mirrored=True)
    second.fit(X, y, offset=np.log(exposure))
    assert first.change_point(point).position == pytest.approx(67.85, abs=0.01)
    assert second.change_point(point).position == pytest.approx(40.15, abs=0.01)


def test_each_fold_searches():
    """Two halves whose better dips differ: each fold's model finds its own."""
    books = [turn_book(truth="two", mirrored=mirrored) for mirrored in (False, True)]
    X = pd.concat([book[0] for book in books], ignore_index=True)
    y, exposure = (np.concatenate([book[k] for book in books]) for k in (1, 2))
    n = len(y) // 2

    class Halves:
        def split(self, X, y=None, groups=None):
            rows = np.arange(2 * n)
            yield rows[:n], rows[n:]
            yield rows[n:], rows[:n]

        def get_n_splits(self, X=None, y=None, groups=None):
            return 2

    point = sg.change_point()
    folds = sg.cross_validate(
        model(turn(point)), X, y, cv=Halves(), offset=np.log(exposure), return_estimators=True
    )
    positions = [fold.change_point(point).position for fold in folds.estimators]
    assert positions == pytest.approx([67.85, 40.15], abs=0.01)


def test_a_repair_after_the_fit_keeps_the_position():
    X, y, exposure = turn_book(n=1500)
    point = sg.change_point()
    repaired = sg.Spline(kind="ps", n_knots=8, constraint=sg.Constraint.postfit.increasing)
    fitted = model(turn(point), repaired).fit(X, y, offset=np.log(exposure))
    found = fitted.change_point(point)
    along = curve(fitted, np.linspace(20, 88, 50))
    fitted.apply_shape_postfit(X, offset=np.log(exposure))
    z = pd.DataFrame({"x": 50.0, "z": np.linspace(-2, 2, 200)})
    assert np.all(np.diff(np.log(fitted.predict(z))) >= -1e-9)
    assert fitted.change_points == (replace(found, edited_after_fit=True),)
    moved = curve(fitted, np.linspace(20, 88, 50)) - along
    assert np.ptp(moved) < 1e-9


@pytest.mark.parametrize("within", [None, (30, 60)])
def test_fit_path_runs_no_search_and_names_the_rules(within, searches):
    """A level stretch at a found end is left out with the rest; a typed one is in the basis."""
    X, y, exposure = turn_book(n=1500)
    point = sg.change_point(within=within)
    rules = C.increasing.below(point) & C.flat.above(point)
    path = sg.SuperGLM(
        family="poisson", features={"x": sg.Spline(kind="ps", n_knots=6, constraint=rules)}
    )
    with pytest.warns(ShapeConstraintIgnoredWarning) as caught:
        path.fit_path(X, y, offset=np.log(exposure), n_lambda=3)
    message = str(caught[0].message)
    at = repr(point)
    assert f"'x' (increasing.below({at}) & flat.above({at}))" in message
    assert "still holds" not in message
    assert np.ptp(curve(path, np.linspace(60, 88, 50))) > 1e-3
    assert searches == [] and path.change_points == ()
    with pytest.raises(RuntimeError, match=r"fit_path\(\) does not search a change point"):
        path.change_point(point)
    typed = sg.SuperGLM(
        family="poisson",
        features={
            "x": sg.Spline(
                kind="ps", n_knots=6, constraint=C.flat.below(30) & C.increasing.above(point)
            )
        },
    )
    with pytest.warns(ShapeConstraintIgnoredWarning) as caught:
        typed.fit_path(X, y, offset=np.log(exposure), n_lambda=3)
    message = next(str(w.message) for w in caught if "fit_path" in str(w.message))
    assert f"'x' (increasing.above({at}))" in message and "still holds" in message


def test_fit_ncv_refuses_a_waiting_term():
    X, y, exposure = turn_book(n=600)
    fitted = model(turn(sg.change_point()))
    with pytest.raises(ValueError, match=r"otherwise constrained terms \('x'\)"):
        fitted.fit_ncv(X, y, offset=np.log(exposure))


def test_the_structured_solver_takes_no_waiting_term():
    """Asked for by name it refuses the model, as it does one with a typed rule."""
    X, y, exposure = turn_book(n=1500)
    X["r"] = np.random.default_rng(1).choice(list("abcdefgh"), 1500)

    def fit(rules, how):
        return sg.SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            direct_solve=how,
            features={
                "x": sg.Spline(kind="ps", n_knots=8, constraint=rules),
                "r": sg.RandomEffect(),
            },
        ).fit_reml(X, y, offset=np.log(exposure))

    point = sg.change_point()
    for rules in (turn(45.0), turn(point)):
        with pytest.raises(ValueError, match="has coefficient constraints"):
            fit(rules, "structured")
    assert fit(turn(point), "auto").change_point(point).position is not None


# Reading the result.


def test_a_change_point_is_read_by_the_object_declared():
    X, y, exposure = turn_book(n=600)
    point = sg.change_point()
    fitted = model(turn(point))
    with pytest.raises(RuntimeError, match="fit the model first"):
        fitted.change_point(point)
    assert fitted.change_points == ()
    with pytest.raises(KeyError, match="not in the model's terms"):
        fitted.change_point(sg.change_point())
    fitted.fit(X, y, offset=np.log(exposure))
    assert fitted.change_point(copy.deepcopy(point)).point == point
    loaded = pickle.loads(pickle.dumps(fitted))
    assert loaded.change_points == fitted.change_points
    assert loaded.change_point(point).position == fitted.change_point(point).position
    assert isinstance(fitted.change_point(point), sg.FoundChangePoint)


def test_the_first_fit_after_a_pickle_searches_again():
    X, y, exposure = turn_book(truth="two")
    point = sg.change_point()
    fitted = model(turn(point)).fit(X, y, offset=np.log(exposure))
    loaded = pickle.loads(pickle.dumps(fitted))
    X, y, exposure = turn_book(truth="two", mirrored=True)
    loaded.fit(X, y, offset=np.log(exposure))
    assert loaded.change_point(point).position == pytest.approx(40.15, abs=0.01)
    assert fitted.change_point(point).position == pytest.approx(67.85, abs=0.01)


@pytest.mark.parametrize("retain_fit_state", [True, False])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_the_rules_hold_whatever_is_retained(method, retain_fit_state):
    X, y, exposure = turn_book(n=1500)
    point = sg.change_point()
    fitted = model(knee_after_fall(point), retain_fit_state=retain_fit_state)
    getattr(fitted, method)(X, y, offset=np.log(exposure))
    left, right = sides(fitted, fitted.change_point(point).position)
    assert np.all(np.diff(left) <= 1e-9) and np.ptp(right) <= 1e-8
    str(fitted.summary())


def knee_after_fall(p):
    return C.decreasing.below(p) & C.flat.above(p)


# What searches nothing.


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("rules", [None, turn(45.0)])
def test_a_model_without_a_change_point_does_no_search_work(monkeypatch, rules, method, discrete):
    def never(*args, **kwargs):
        raise AssertionError("a model with no change point searched")

    monkeypatch.setattr(declarations.Placements, "__init__", never)
    monkeypatch.setattr(change_point_search, "search", never)
    for name in ("fit_irls_direct", "build_penalty_matrix", "linear_predictor"):
        monkeypatch.setattr(change_point_ops, name, never)
    X, y, exposure = turn_book(n=600)
    fitted = model(rules, discrete=discrete)
    getattr(fitted, method)(X, y, offset=np.log(exposure))
    assert fitted.change_points == ()


# The script that times a search.


@pytest.mark.parametrize(
    "case, ends, left",
    [
        ("turn", [45.0], "decreasing.below(45) & increasing.above(45)"),
        ("turn", [18.0], "increasing"),
        ("knee", [90.0], "decreasing"),
        ("two", [30.0, 30.0], "decreasing.below(30) & increasing.above(30)"),
        ("two", [30.0, 90.0], "decreasing.below(30) & flat.above(30)"),
        ("two", [18.0, 30.0], "flat.below(30) & increasing.above(30)"),
    ],
)
def test_the_cost_script_types_the_rule_a_position_leaves(monkeypatch, case, ends, left):
    """An input on [18, 90]; a stretch of no length cannot be typed."""
    pytest.importorskip("resource", reason="the benchmarks read peak memory from it")
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "benchmarks")
    script = importlib.import_module("change_point_fit_cost")
    assert script.rule(case, ends, 18.0, 90.0).describe() == left
