"""Shape rules on a term with a jump or a kink, read off its predictions."""

import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg

C = sg.Constraint.fit

AGE = np.random.default_rng(0).uniform(18, 80, 8000)
GRID = np.linspace(18.1, 79.9, 6181)  # every 0.01, the jump and the kinks among them


def fitted(term, curve, method="fit", discrete=False, weight=None):
    """A Poisson fit of ``term`` to counts whose log mean is ``curve``, and its curve on GRID."""
    y = np.random.default_rng(1).poisson(np.exp(curve(AGE))).astype(float)
    options = {"discrete": discrete, "n_bins": 64, "weight_semantics": "frequency"}
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=[term], **options)
    getattr(model, method)(pd.DataFrame({"age": AGE}), y, sample_weight=weight)
    return model, np.log(model.predict(pd.DataFrame({"age": GRID})))


def jump_at_25(eta):
    return np.diff(eta)[GRID[1:] < 25.005][-1]


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("discrete", [False, True])
def test_a_rule_covers_the_jump(method, discrete):
    term = sg.s("age", constraint=C.increasing).jump(at=25)
    _, eta = fitted(term, lambda x: 0.02 * x - 0.4 * (x >= 25), method, discrete)
    assert np.diff(eta).min() > -1e-9
    assert jump_at_25(eta) < 1e-3


def test_a_rule_on_each_side_leaves_the_jump_free():
    rules = C.increasing.below(25) & C.increasing.above(25)
    term = sg.s("age", constraint=rules).jump(at=25)
    _, eta = fitted(term, lambda x: 0.02 * x - 0.4 * (x >= 25), "fit_reml")
    assert jump_at_25(eta) < -0.2
    assert np.sort(np.diff(eta))[1] > -1e-9


@pytest.mark.parametrize("kind", ["cr", "ps", "bs"])
@pytest.mark.parametrize(
    ("rule", "curve", "left"),
    [
        # What is left of the rule at each step of the grid.
        (C.increasing, lambda x: 0.03 * (50 - np.abs(x - 50)) - 1, lambda eta: np.diff(eta)),
        (C.convex, lambda x: 0.03 * (50 - np.abs(x - 50)) - 1, lambda eta: np.diff(eta, 2)),
        (
            C.max_step(0.02, per=1),
            lambda x: 0.04 * np.maximum(x - 50, 0) - 1,
            lambda eta: 0.01 * np.log(1.02) - np.diff(eta),
        ),
    ],
    ids=["increasing", "convex", "max_step"],
)
def test_a_rule_holds_across_a_kink(kind, rule, curve, left):
    _, eta = fitted(sg.s("age", kind=kind, constraint=rule).kink(at=50), curve)
    assert left(eta).min() > -1e-9
    assert left(eta).min() < 1e-9  # the data break the rule, so it binds


@pytest.mark.parametrize("weight", [None, np.select([AGE < 22, AGE < 60], [0, 1], 5)])
def test_a_cap_is_on_the_printed_curve(weight):
    """The curve averages 1.0 over the rows of positive weight, whatever the weights are."""
    term = sg.s("age", constraint=C.cap(0.8, 1.25)).jump(at=25).kink(at=50)
    model, _ = fitted(term, lambda x: 0.03 * np.maximum(x - 50, 0) - 0.9 * (x >= 25), weight=weight)
    relativity = np.exp(model.term_inference("age", with_se=False).log_relativity)
    # Where the curve bends close to the cap, the cap may act 1% early.
    assert 0.8 - 1e-6 < relativity.min() < 0.808
    assert 1.238 < relativity.max() < 1.25 + 1e-6


def test_a_cap_holds_at_a_jump_on_the_highest_value():
    X = pd.DataFrame({"age": np.repeat(np.arange(18.0, 31.0), 100)})
    y = np.random.default_rng(1).poisson(np.where(X.age == 30, 3.0, 1.0)).astype(float)
    term = sg.s("age", constraint=C.cap(0.8, 1.25)).jump(at=30)
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=[term]).fit(X, y)
    relativity = model.relativities()["age"]["relativity"]
    assert relativity.max() == pytest.approx(1.25, rel=1e-3)


@pytest.mark.parametrize("discrete", [False, True])
def test_a_rule_on_an_interaction_holds_beside_a_jump(discrete):
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"age": AGE, "area": rng.choice(["A", "B"], AGE.size), "jump": AGE >= 25.0})
    y = rng.poisson(np.exp(0.5 * (X.area == "B") * np.sin(AGE / 8) - 0.4 * X.jump)).astype(float)
    age, area = sg.s("age"), sg.cat("area")
    models = []
    for term, by_hand in ((age.jump(at=25), []), (age, ["jump"])):
        capped = sg.interaction(term, area, constraint=C.cap(0.8, 1.25))
        terms = [term, *by_hand, area, capped]
        model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms, discrete=discrete)
        models.append(model.fit_reml(X.astype({"jump": float}), y))
    pointed, twin = models
    np.testing.assert_allclose(
        pointed.predict(X), twin.predict(X.astype({"jump": float})), rtol=1e-6
    )
    beta = pointed.result.beta[pointed._groups[-1].sl]
    own = np.exp(pointed._interaction_specs["age:area"].score(GRID, np.full(GRID.size, "B"), beta))
    assert own.min() == pytest.approx(0.8, rel=1e-3)
    assert own.max() == pytest.approx(1.25, rel=1e-3)


KNEE = C.increasing.below(60) & C.flat.above(60)


def test_a_level_stretch_with_a_corner():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the curve is level from 60 itself, whatever the knots
        _, eta = fitted(
            sg.s("age", constraint=KNEE).kink(at=60),
            lambda x: 0.04 * np.minimum(x, 60) - 2,
            "fit_reml",
        )
    slope = np.diff(eta) / 0.01
    assert np.abs(slope[GRID[1:] > 60.015]).max() < 1e-9
    assert slope[GRID[1:] < 60.005][-1] == pytest.approx(0.04, rel=0.2)


@pytest.mark.parametrize("end", [40, sg.change_point(within=(40, 50))], ids=["typed", "found"])
def test_a_level_stretch_from_a_found_place_ends_below_a_kink(end):
    rules = C.flat.within(sg.change_point(within=(20, 35)), end)
    age = sg.s("age", constraint=rules).kink(at=60)
    _, eta = fitted(age, lambda x: 0.04 * np.maximum(x - 60, 0) - 1)
    assert np.abs(np.diff(eta)[(GRID[1:] > 35) & (GRID[1:] < 40)]).max() < 1e-9


@pytest.mark.parametrize(
    "spline",
    [{"kind": "cr"}, {"kind": "ps"}, {"kind": "bs"}, {"knots": [30, 45, np.nextafter(60, 99)]}],
    ids=["cr", "ps", "bs", "a knot at 60 but for rounding"],
)
def test_a_curve_never_falls_to_its_level_stretch(spline):
    # The spline is level on the knot span that 60 is in, where only the kink can fall.
    term = sg.s("age", constraint=KNEE, **spline).kink(at=60)
    _, eta = fitted(term, lambda x: 0.03 * np.minimum(x, 45) - 0.06 * np.clip(x - 45, 0, 15))
    assert np.diff(eta).min() > -1e-9


def test_a_turn_the_fit_finds_is_kept_beside_a_jump():
    turn = sg.change_point()
    rules = C.decreasing.below(turn) & C.increasing.above(turn)
    term = sg.s("age", k=8, constraint=rules).jump(at=25)
    model, eta = fitted(term, lambda x: 0.0015 * (x - 50) ** 2 + 0.3 * (x >= 25) - 1, "fit_reml")
    at = model.change_point(turn).position
    assert 40 < at < 60
    assert np.diff(eta)[GRID[1:] < at].max() < 1e-9
    assert np.diff(eta)[GRID[:-1] > at].min() > -1e-9
