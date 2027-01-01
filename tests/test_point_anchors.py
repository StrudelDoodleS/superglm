"""Fit-time point anchors constrain centred multipliers, not absolute predictions."""

from __future__ import annotations

import functools
import pickle
from dataclasses import replace
from operator import and_

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import BSpline, CubicSpline
from scipy.linalg import null_space

from superglm import (
    Categorical,
    Constraint,
    GammaLS,
    GaussianLS,
    OrderedCategorical,
    Piecewise,
    Spline,
    SuperGLM,
    SuperLSS,
    change_point,
    s,
)
from superglm.distributional.terms import found_change_points
from superglm.features.constraint import read_rules, rules_data

C = Constraint.fit


def _book():
    x = np.linspace(0.0, 10.0, 81)
    X = pd.DataFrame({"x": x})
    y = np.exp(0.7 + 0.06 * x + 0.2 * np.sin(x))
    weight = 1.0 + np.floor(x)
    weight[0] = 0.0
    return X, y, weight


@pytest.mark.parametrize("kind", ["bs", "ps", "cr"])
@pytest.mark.parametrize("reml", [False, True])
def test_glm_multiple_anchors_hold_with_shape_and_weighted_rows(kind, reml):
    """The two requested multipliers hold against the positive-row geometric mean.

    Mutation: ignoring the anchor rows fits different multipliers to this wavy book.
    """
    X, y, weight = _book()
    rules = C.increasing & C.anchor(at=2.0, value=0.85) & C.anchor(at=8.0, value=1.15)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"x": Spline(kind=kind, k=6, constraint=rules)},
    )
    fit = model.fit_reml if reml else model.fit
    fit(X, y, sample_weight=weight)
    mean_log = np.mean(np.log(model.predict(X)[weight > 0.0]))
    anchored = model.predict(pd.DataFrame({"x": [2.0, 8.0]})) / np.exp(mean_log)
    np.testing.assert_allclose(anchored, [0.85, 1.15], rtol=2e-7)
    assert np.min(np.diff(model.predict(X))) >= -1e-8
    assert not np.isclose(model.predict(pd.DataFrame({"x": [8.0]}))[0], 1.15)


def test_anchors_that_force_a_bend_leave_the_poisson_intercept_free():
    """A large penalty on the bend must not hide an unfinished intercept update.

    The intercept has no penalty and shifts none of the centred anchors. Its score
    vanishes when predicted and observed totals agree. The penalised change alone
    used to stop with 1,409.71 fitted events for 1,406 observed.
    """
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 10.0, 4000)
    X = pd.DataFrame({"x": x})
    y = rng.poisson(np.exp(-1.5 + 0.08 * x)).astype(float)
    rules = (
        C.anchor(at=2.0, value=0.82) & C.anchor(at=6.5, value=1.08) & C.anchor(at=8.0, value=0.74)
    )
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"x": Spline(kind="cr", k=8, constraint=rules)},
    ).fit_reml(X, y)
    assert model.result.converged
    assert model.predict(X).sum() == pytest.approx(y.sum(), rel=1e-6)


def test_increasing_anchored_curve_preserves_the_total_on_skewed_data():
    """A steep bend in the sparse tail used to leave a 5.6% excess at convergence."""
    rng = np.random.default_rng(0)
    x = np.minimum(rng.gamma(2.0, 2.5, 1500), 20.0)
    rng.normal(size=len(x))  # Keep the response stream of the two-predictor example.
    y = rng.poisson(np.exp(-0.5 + 0.04 * x)).astype(float)
    X = pd.DataFrame({"x": x})
    rules = (
        C.increasing
        & C.anchor(at=5.2, value=0.75)
        & C.anchor(at=6.8, value=0.8)
        & C.anchor(at=9.0, value=1.4)
    )
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"x": Spline(kind="ps", k=9, constraint=rules)},
    ).fit_reml(X, y)
    assert model.result.converged
    # Allow ten times the relative deviance tolerance for the intercept score.
    assert model.predict(X).sum() == pytest.approx(y.sum(), rel=1e-5)


def _relativity(model, at):
    """The printed multiplier of ``x`` at ``at``, against its training mean on the log scale."""
    term = model.term_inference("x", n_points=1001, with_se=False)
    return np.interp(at, term.x, term.relativity)


def test_an_unsmoothed_anchored_fit_is_the_constrained_maximum_likelihood_curve():
    """The reference knows only the knots: Newton's method over the curves that take the values.

    Those curves are one of them plus the null space of the anchors' rows (Nocedal and Wright
    2006, section 16.2).
    """
    X, y, weight = (each[1:] for each in _book())  # the rows of positive weight
    x, held, values = X["x"].to_numpy(), np.array([2.0, 8.0]), np.log([0.85, 1.4])
    rules = C.anchor(at=2, value=0.85) & C.anchor(at=8, value=1.4)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=0.0,
        tol=1e-12,
        features={"x": Spline(kind="bs", k=8, constraint=rules)},
    ).fit(X, y, sample_weight=weight)

    def basis(at):
        return BSpline.design_matrix(at, model._specs["x"]._knots, 3).toarray()

    B = basis(x)
    rows = basis(held) - B.mean(axis=0)
    free, curve = null_space(rows), np.linalg.lstsq(rows, values)[0]
    curve = curve + np.log(np.average(y, weights=weight))  # a level moves no centred value
    for _ in range(50):
        mean = np.exp(B @ curve)
        curvature = free.T @ (B.T * (weight * mean)) @ B @ free
        curve = curve + free @ np.linalg.solve(curvature, free.T @ B.T @ (weight * (y - mean)))
    np.testing.assert_allclose(model.predict(X), np.exp(B @ curve), rtol=1e-7)


@pytest.mark.parametrize("kind", ["bs", "ps", "cr"])
def test_an_anchor_the_free_curve_already_meets_leaves_the_fit_alone(kind):
    X, y, weight = _book()

    def fit(rule):
        spec = Spline(kind=kind, k=6, constraint=rule)
        model = SuperGLM(family="poisson", selection_penalty=0.0, tol=1e-12, features={"x": spec})
        return model.fit(X, y, sample_weight=weight)

    free = fit(None)
    curve = np.log(free.predict(X))
    at = float(np.log(free.predict(pd.DataFrame({"x": [6.5]})))[0])
    value = float(np.exp(at - curve[weight > 0.0].mean()))
    np.testing.assert_allclose(
        fit(C.anchor(at=6.5, value=value)).predict(X), free.predict(X), rtol=1e-8
    )


def test_anchors_hold_at_the_ends_on_a_cap_and_beside_a_flat_stretch():
    """An anchor states the value a cap's row also bounds, and one the level stretch takes."""
    X, y, _ = _book()
    rules = (
        C.increasing
        & C.cap(0.7, 1.4)
        & C.flat.within(4, 6)
        & C.anchor(at=0, value=0.7)
        & C.anchor(at=5, value=1.0)
        & C.anchor(at=10, value=1.4)
    )
    model = SuperGLM(  # knots at the whole numbers
        family="poisson", selection_penalty=0.0, features={"x": Spline(k=11, constraint=rules)}
    ).fit(X, y)
    assert model.result.converged
    np.testing.assert_allclose(_relativity(model, [0, 4, 5, 6, 10]), [0.7, 1, 1, 1, 1.4], rtol=1e-8)


@pytest.mark.parametrize("engine", ["glm", "lss"])
def test_an_anchor_holds_while_the_fit_finds_where_the_curve_turns(engine):
    x = np.linspace(0.0, 10.0, 200)
    noise = np.random.default_rng(0).gamma(20.0, 1 / 20.0, len(x))
    X, y = pd.DataFrame({"x": x}), np.exp(0.5 - 0.04 * (x - 6.0) ** 2) * noise
    turn = change_point()
    rules = C.increasing.below(turn) & C.decreasing.above(turn) & C.anchor(at=2, value=0.9)
    term = s("x", kind="ps", k=9, constraint=rules)
    if engine == "glm":
        model = SuperGLM(family="gamma", selection_penalty=0.0, terms=[term]).fit(X, y)
        curve, converged = np.log(model.predict(X)), model.result.converged
        at = np.log(model.predict(pd.DataFrame({"x": [2.0]})))[0]
    else:
        family = GammaLS()
        model = SuperLSS(family, family.mean(term), family.scale()).fit_reml(X, y)
        curve, converged = model.predict_link(X)["mean"].to_numpy(), model.result_.converged
        at = float(model.predict_link(pd.DataFrame({"x": [2.0]}))["mean"].iloc[0])
    assert converged
    np.testing.assert_allclose(np.exp(at - curve.mean()), 0.9, rtol=1e-8)
    steps = np.diff(curve)
    top = int(np.argmax(curve))
    assert 100 < top < 140
    assert steps[:top].min() >= -1e-8 and steps[top:].max() <= 1e-8


@pytest.mark.parametrize("bend", [C.convex, C.concave])
def test_a_line_the_smoothing_leaves_turns_to_meet_an_anchor(bend):
    """The best line through the anchor, whose curvature a rule on it leaves alone."""
    x = np.linspace(0.0, 10.0, 400)
    X, y = pd.DataFrame({"x": x}), np.exp(0.1 * x) * np.tile([0.7, 1.3, 1.3, 0.7], 100)
    family, term = GammaLS(), s("x", k=8, constraint=bend & C.anchor(at=8, value=1.1))
    model = SuperLSS(family, family.mean(term), family.scale()).fit_reml(X, y)
    slope = np.log(1.1) / 3
    line = np.log(np.mean(y * np.exp(-slope * x))) + slope * x
    np.testing.assert_allclose(model.predict_link(X)["mean"], line, atol=1e-6)


@pytest.mark.parametrize(
    "anchors", [{2: 0.82, 6.5: 1.08, 8: 0.74}, {2: 1.1, 8: 1.1}, {2: 0.9, 8: 1.0}]
)
def test_a_line_the_smoothing_leaves_takes_the_least_bend_that_meets_its_anchors(anchors):
    """No line takes these values, and the smoothing's strength on a bend is all but infinite.

    The curve is the natural cubic of least integrated squared curvature through them, solved here
    from its own equations, at the level where the Gamma score of the mean is zero.
    """
    x = np.linspace(0.0, 10.0, 400)
    X, y = pd.DataFrame({"x": x}), np.exp(0.1 * x) * np.tile([0.7, 1.3, 1.3, 0.7], 100)
    rules = functools.reduce(and_, (C.anchor(at=a, value=v) for a, v in anchors.items()))
    family, term = GammaLS(), s("x", k=8, constraint=rules)
    model = SuperLSS(family, family.mean(term), family.scale()).fit_reml(X, y)
    assert model.result_.converged

    state = model._require_fitted().fit_state
    knots = np.unique(state.compiled_predictors[0].compiled.specs["x"]._knots)
    knots = knots[(knots >= 0.0) & (knots <= 10.0)]
    hat, gaps = CubicSpline(knots, np.eye(len(knots)), bc_type="natural"), np.diff(knots)
    overlap = np.diag(np.r_[gaps, 0.0] + np.r_[0.0, gaps]) / 3
    overlap += np.diag(gaps, 1) / 6 + np.diag(gaps, -1) / 6
    curvature, basis = hat(knots, 2), hat(x)
    rows = np.vstack([hat(list(anchors)) - basis.mean(axis=0), basis.mean(axis=0)])
    values = np.r_[np.log(list(anchors.values())), 0.0]
    saddle = np.block(
        [[curvature.T @ overlap @ curvature, rows.T], [rows, np.zeros((len(rows), len(rows)))]]
    )
    curve = basis @ np.linalg.solve(saddle, np.r_[np.zeros(len(knots)), values])[: len(knots)]
    level = np.log(np.mean(y * np.exp(-curve)))
    np.testing.assert_allclose(model.predict_link(X)["mean"], level + curve, atol=1e-6)
    assert "the least one that meets them" in model.diagnose().render(detail="full")


def _above_its_mean(model, X, name="x"):
    """A term's log relativity at each row of ``X``, as the anchors and the cap on it read it."""
    eta = model.predict_link(X.assign(**{c: X[c].iloc[0] for c in X if c != name}))["mean"]
    return eta.to_numpy() - eta.mean()


@pytest.mark.parametrize("bend", [C.convex, C.concave])
@pytest.mark.parametrize(
    "basis, spread",
    [({"kind": "ps", "k": 8}, 0), ({"kind": "ps", "k": 20}, 0)]
    + [({"kind": kind, "k": 10, "knot_strategy": "quantile"}, 3) for kind in ("cr", "bs", "ps")],
)
def test_a_line_keeps_the_slope_its_anchor_gives_it_under_a_curvature_rule(bend, basis, spread):
    """On a P-spline, whose own limit is not quite a line, and on knots far apart."""
    x = np.linspace(0.0, 10.0, 1000)
    if spread:
        x = np.sort(np.exp(spread * np.random.default_rng(3).normal(size=1000)))
        x *= 10.0 / x[-1]
    X, y = pd.DataFrame({"x": x}), np.exp(0.1 * x) * np.tile([0.7, 1.3, 1.3, 0.7], 250)
    family, term = GammaLS(), s("x", constraint=bend & C.anchor(at=8, value=1.3), **basis)
    model = SuperLSS(family, family.mean(term), family.scale()).fit_reml(X, y)
    slope = np.log(1.3) / (8 - x.mean())
    line = np.log(np.mean(y * np.exp(-slope * x))) + slope * x
    np.testing.assert_allclose(model.predict_link(X)["mean"], line, atol=1e-6)
    assert model.result_.converged
    assert "need a bend" not in model.diagnose().render(detail="full")


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("rules", [C.convex, C.convex & C.cap(0.8, 1.2)])
@pytest.mark.parametrize("k", [8, 20])
def test_a_p_spline_bends_from_its_line_to_meet_two_anchors_in_shape(rules, k):
    """Keep both anchors and convexity when the line through the anchors lies above the
    term's mean. Where a cap is given, it still holds the end that the bend lifts."""
    x = np.linspace(0.0, 10.0, 401)
    X, y = pd.DataFrame({"x": x}), np.exp(0.1 * x) * np.resize([0.7, 1.3, 1.3, 0.7], 401)
    ruled = rules & C.anchor(at=2, value=0.9) & C.anchor(at=8, value=1.1)
    family, term = GammaLS(), s("x", kind="ps", k=k, constraint=ruled)
    model = SuperLSS(family, family.mean(term), family.scale()).fit_reml(X, y)
    curve = _above_its_mean(model, X)
    assert model.result_.converged
    np.testing.assert_allclose(curve[[80, 320]], np.log([0.9, 1.1]), atol=1e-9)
    assert np.diff(curve, 2).min() > -1e-12
    if rules is not C.convex:
        assert curve.max() == pytest.approx(np.log(1.2), abs=1e-9)
    assert "the least one that meets them" in model.diagnose().render(detail="full")


@pytest.mark.parametrize("uncertain", [1, 10_000])
def test_a_least_bend_the_solver_cannot_settle_is_disclosed_and_flattens_no_other_line(
    uncertain, monkeypatch
):
    """At the smoothing's strengths a P-spline's line costs its slope, so a neighbour of the term
    that bends would lose its own where the bend is not certified."""
    from superglm.distributional.solver import shape

    solve, calls = shape._qp_step, []

    def uncertified(*args, **kwargs):
        calls.append(None)
        found = solve(*args, **kwargs)
        return found if len(calls) > uncertain else replace(found, converged=False)

    monkeypatch.setattr(shape, "_qp_step", uncertified)
    x, z = (at.ravel() for at in np.meshgrid(*[np.linspace(0.0, 10.0, 25)] * 2))
    X = pd.DataFrame({"x": np.tile(x, 2), "z": np.tile(z, 2)})
    y = np.exp(0.05 * X["x"] + 0.3 * X["z"]).to_numpy() * np.repeat([0.7, 1.3], len(x))
    rules, family = C.convex & C.anchor(at=2.5, value=0.9) & C.anchor(at=7.5, value=1.1), GammaLS()
    terms = (s("x", kind="ps", k=8, constraint=rules), s("z", kind="ps", k=8, constraint=C.convex))
    model = SuperLSS(family, family.mean(*terms), family.scale())
    with pytest.warns(UserWarning, match="least bend that meets the rules could not be settled"):
        model.fit_reml(X, y)
    assert not model.result_.converged
    curve = _above_its_mean(model, X)
    np.testing.assert_allclose(curve[X["x"] == 2.5], np.log(0.9), atol=1e-9)
    np.testing.assert_allclose(curve[X["x"] == 7.5], np.log(1.1), atol=1e-9)
    np.testing.assert_allclose(_above_its_mean(model, X, "z"), 0.3 * (X["z"] - 5.0), atol=1e-6)


def test_a_turn_is_found_where_a_line_its_smoothing_left_bends_least():
    """Places are compared with the bend an anchor forces: a turn mid-range fits this book better,
    and costs a bend the smoothing rules out."""
    rng = np.random.default_rng([91, 9])
    x = np.sort(rng.uniform(0.0, 10.0, 200))
    y = np.exp(rng.normal(0.0, 0.03) * x) * rng.gamma(5.0, 0.2, len(x))
    turn, family = change_point(), GammaLS()
    rules = C.increasing.below(turn) & C.decreasing.above(turn) & C.anchor(at=3.50, value=1.144)
    term = s("x", kind="ps", k=8, constraint=rules)
    model = SuperLSS(family, family.mean(term), family.scale()).fit_reml(pd.DataFrame({"x": x}), y)
    (found,) = found_change_points(model._require_fitted())
    assert model.result_.converged
    assert found.position < 0.5


def test_an_anchor_holds_the_main_effect_beside_an_interaction():
    X, y, _ = _book()
    X["group"] = np.where(np.arange(len(X)) % 3 == 0, "a", "b")
    y = y * np.where(X["group"] == "a", 1.0 + 0.03 * X["x"], 1.0)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={
            "x": Spline(kind="ps", k=6, constraint=C.increasing & C.anchor(at=8, value=1.1)),
            "group": Categorical(),
        },
        interactions=[("x", "group")],
    ).fit(X, y)
    np.testing.assert_allclose(_relativity(model, 8.0), 1.1, rtol=1e-8)


@pytest.mark.parametrize("reml", [False, True])
@pytest.mark.parametrize("semantics", ["prior", "frequency"])
@pytest.mark.parametrize("discrete", [False, True])
def test_lss_anchor_uses_its_weighted_training_reference(reml, semantics, discrete):
    """An LSS mean multiplier uses the geometry-weighted training mean on the log scale."""
    X, y, weight = _book()
    family = GammaLS()
    model = SuperLSS(
        family,
        family.mean(s("x", kind="cr", k=6, constraint=C.increasing & C.anchor(at=8, value=1.1))),
        family.scale(),
        weight_semantics=semantics,
        discrete=discrete,
    )
    fit = model.fit_reml if reml else model.fit
    fit(X, y, sample_weight=weight, **({} if reml else {"lambdas": {"mean:x#wiggle": 1.0}}))
    eta = model.predict_link(X)["mean"].to_numpy()
    at = float(model.predict_link(pd.DataFrame({"x": [8.0]}))["mean"].iloc[0])
    reference = np.average(eta, weights=weight if semantics == "frequency" else weight > 0)
    np.testing.assert_allclose(np.exp(at - reference), 1.1, rtol=2e-7)
    assert np.min(np.diff(eta)) >= -1e-8


def test_anchor_roundtrips_plain_data_pickle_and_python():
    """An anchor at zero is retained by serialization and exported executable code."""
    X, y, _ = _book()
    rule = C.increasing & C.anchor(at=0, value=0.8)
    spec = Spline(kind="cr", k=6, constraint=rule)
    data = rules_data(spec, lambda x: x)
    assert data["rules"][1] == {
        "kind": "anchor",
        "lo": None,
        "hi": None,
        "at": 0.0,
        "value": 0.8,
    }
    assert read_rules(data)[0] == rule
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={"x": spec}).fit(X, y)
    text = model.to_python()
    assert "C.anchor(at=0, value=0.8)" in text
    scope = {"X": X, "y": y}
    exec(text, scope)
    for saved in (scope["model"], pickle.loads(pickle.dumps(model))):
        np.testing.assert_allclose(saved.predict(X), model.predict(X), rtol=1e-7)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "at,value", [(np.nan, 1.0), (np.inf, 1.0), (True, 1.0), (2, np.inf), (2, True)]
)
def test_anchor_rejects_nonfinite_positions_or_values(at, value):
    """Pins that ``anchor`` rejects non-finite or boolean ``at`` and ``value`` at construction.

    Without immediate validation, invalid anchor arguments defer failure until compilation.
    """
    with pytest.raises(ValueError, match="anchor"):
        C.anchor(at=at, value=value)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "rules",
    [
        lambda: C.increasing & C.anchor(at=2, value=1.2) & C.anchor(at=8, value=0.8),
        lambda: C.anchor(at=5, value=0.8) & C.anchor(at=5, value=1.2),
        lambda: C.cap(0.9, 1.1) & C.anchor(at=8, value=1.2),
        lambda: (
            C.convex
            & C.anchor(at=2, value=0.9)
            & C.anchor(at=5, value=1.2)
            & C.anchor(at=8, value=1.3)
        ),
    ],
)
def test_incompatible_anchors_are_refused_before_fitting(rules):
    """Keep rejecting anchors that contradict one another, a shape rule or a cap before fitting."""
    X, y, _ = _book()
    with pytest.raises(ValueError, match="nothing meets|infeasible|conflicting"):
        SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Spline(kind="cr", k=6, constraint=rules())},
        ).fit(X, y)


@pytest.mark.parametrize("value", [0, -1])
def test_anchor_rejects_nonpositive_factors_at_the_fit(value):
    """Non-positive anchor values are refused at fit time on a log link.

    Without link validation, taking the log of 0 or a negative factor fails or corrupts bounds.
    """
    X, y, _ = _book()
    basis = Spline(kind="cr", k=6, constraint=C.anchor(at=8, value=value))
    with pytest.raises(ValueError, match="anchor.*a factor; give a value above 0"):
        SuperGLM(family="poisson", selection_penalty=0.0, features={"x": basis}).fit(X, y)


@pytest.mark.parametrize("engine", ["glm", "lss"])
def test_anchor_holds_an_amount_on_additive_links(engine):
    """On an identity link, an anchor pins the centred curve to an additive amount at ``at``.

    Pins both ``SuperGLM`` and ``SuperLSS``; without additive handling, negative values are refused.
    """
    X, y, _ = _book()
    term = s("x", kind="cr", k=6, constraint=C.anchor(at=8, value=-0.1))
    if engine == "glm":
        model = SuperGLM(family="gaussian", selection_penalty=0.0, terms=[term]).fit(X, y)
    else:
        family = GaussianLS()
        model = SuperLSS(family, family.location(term), family.scale()).fit(X, y, lambdas=1.0)
    there = np.asarray(model.predict(X.iloc[:1].assign(x=8.0)))[0]
    assert there - np.mean(model.predict(X)) == pytest.approx(-0.1, abs=1e-8)


def test_anchor_rejects_points_outside_the_training_range():
    """An out-of-range anchor never clamps silently onto the nearest endpoint."""
    X, y, _ = _book()
    with pytest.raises(ValueError, match="anchor.*training range"):
        SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Spline(kind="cr", k=6, constraint=C.anchor(at=11, value=1.1))},
        ).fit(X, y)


@pytest.mark.parametrize("at, rules", [(11, C.increasing), (11, C.cap(0.5, 2.0)), (8, None)])
def test_superlss_refuses_an_anchor_it_cannot_hold_and_never_fits_without_it(at, rules):
    """Not dropped with a warning, which took the term's other rules off too: a point outside the
    training range, and a step curve."""
    X, y, _ = _book()
    anchor, family = C.anchor(at=at, value=1.1), GammaLS()
    term = (
        s("x", kind="ps", degree=0, m=1, constraint=anchor)
        if rules is None
        else s("x", kind="cr", k=6, constraint=rules & anchor)
    )
    with pytest.raises(ValueError, match=rf"anchor\(at={at}, value=1.1\)"):
        SuperLSS(family, family.mean(term), family.scale()).fit(X, y)


@pytest.mark.parametrize(
    "basis",
    [
        lambda rule: Categorical(constraint=rule),
        lambda rule: OrderedCategorical(
            order=list(range(11)), basis=Spline(kind="cr", k=6, constraint=rule)
        ),
        lambda rule: Piecewise(breaks=[0, 5, 10], constraint=rule),
        lambda rule: Spline(kind="ps", degree=0, m=1, constraint=rule),
        lambda rule: s("x", constraint=rule).jump(at=5),
    ],
)
def test_anchor_refuses_unsupported_terms(basis):
    """A different basis/reference or a discontinuity never silently changes anchor meaning."""
    X, y, _ = _book()
    with pytest.raises(ValueError, match="anchor.*continuous spline"):
        spec = basis(C.anchor(at=8, value=1.1))
        if hasattr(spec, "_spec"):
            model = SuperGLM(family="poisson", selection_penalty=0.0, terms=[spec])
        else:
            model = SuperGLM(family="poisson", selection_penalty=0.0, features={"x": spec})
        model.fit(X, y)


def test_anchor_refuses_interaction_reach_and_stretches():
    """A point equality belongs to the main effect and cannot be widened into a region."""
    with pytest.raises(ValueError, match="anchor.*main effect"):
        C.anchor(at=8, value=1.1).with_interactions
    with pytest.raises(ValueError, match="anchor.*takes no stretch"):
        C.anchor(at=8, value=1.1).below(9)
    with pytest.raises(ValueError, match=r"Drop \.with_interactions"):
        s("x", constraint=C.increasing.with_interactions & C.anchor(at=8, value=1.1))


def test_shifted_log_scale_anchor_applies_above_the_floor():
    """The anchored scale is a multiplier above its floor, not a ratio of standard deviations."""
    x = np.tile(np.linspace(0.0, 10.0, 41), 2)
    X = pd.DataFrame({"x": x})
    y = np.tile(1.0 + 0.1 * x[:41], 2) * np.repeat([-1.0, 1.0], 41)
    family = GaussianLS(scale_floor=0.5)
    model = SuperLSS(
        family,
        family.location(),
        family.scale(s("x", kind="cr", k=6, constraint=C.increasing & C.anchor(at=8, value=1.1))),
    ).fit(X, y, lambdas={"scale:x#wiggle": 1.0})
    fitted = model.predict_parameters(X)["scale"].to_numpy()
    at = float(model.predict_parameters(pd.DataFrame({"x": [8.0]}))["scale"].iloc[0])
    reference = np.exp(np.mean(np.log(fitted - 0.5)))
    np.testing.assert_allclose((at - 0.5) / reference, 1.1, rtol=2e-7)
    assert not np.isclose(at / np.exp(np.mean(np.log(fitted))), 1.1, rtol=1e-3)
