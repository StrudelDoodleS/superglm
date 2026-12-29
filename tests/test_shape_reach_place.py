"""A rule that reaches a term's interactions (``.with_interactions``) beside a place on the term.

The place is where the rule ends, found by the fit, or where the curve has a jump or a kink. The
tests read the prediction along the term at fixed values of every other input.
"""

import functools
import itertools

import numpy as np
import pandas as pd
import pytest

import superglm as sg

C = sg.Constraint.fit
ENGINES = ("fit", "binned reml", "superlss", "superlss binned")
GRID = np.sort(np.append(np.arange(401) / 40.0, np.nextafter(6.0, 0.0)))
SETTINGS = pd.DataFrame(itertools.product([0.0, 2.5, 3.9, 10.0], "NSE"), columns=["z", "r"])
CAP = (0.75, 1.3)


def _turn(at):
    return C.decreasing.below(at) & C.increasing.above(at)


@functools.cache
def _book(shape, n=500):
    """Rows whose curve of ``a`` breaks the rule in level E, which has no claims from 7 up."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({name: rng.integers(0, 101, n) / 10.0 for name in "az"})
    df["r"] = rng.choice(["N", "S", "E"], len(df))
    size = df["r"].map({"N": 1.0, "S": 0.2, "E": -0.6}) + 0.06 * (df["z"] - 5.0)
    eta = {
        "turn": size * ((df["a"] - 4.0) / 5.0) ** 2 - 0.2,
        "jump": 0.12 * size * (df["a"] - 5.0) + 0.35 * (df["a"] >= 6.0),
        "kink": size * ((df["a"] - 5.0) / 5.0) ** 2 + 0.25 * np.maximum(df["a"] - 6.0, 0.0),
        "rise": 3.0 + 0.1 * df["a"] + (1.0 - np.exp(np.minimum(6.0 - df["a"], 0.0))),
    }[shape]
    claims = rng.poisson(np.exp(eta)) * 1.0
    claims[(df["r"] == "E") & (df["a"] >= 7.0)] = 0.0
    return df, claims, rng.gamma(4.0, np.exp(eta) / 4.0)


def _fit(shape, rule, engine="fit", on="whole", point=None, *, n=None, knots=(2, 4, 6, 8)):
    """``a`` under ``rule``, interacting with a spline and a factor, whole or on stretches."""
    n = (1000 if shape == "turn" else 500) if n is None else n
    df, claims, amounts = _book(shape, n)
    a = sg.s("a", kind="ps", knots=list(knots), constraint=rule)
    a = a if point is None else point(a)
    z, r = sg.s("z", kind="ps", k=5), sg.cat("r", base="N")
    own, part = (a, z) if on == "whole" else (a.below(7), z.below(4))
    terms = [a, z, r, sg.interaction(a, part), sg.interaction(own, r)]
    if engine.startswith("superlss"):
        family = sg.GammaLS()
        model = sg.SuperLSS(
            family, family.mean(*terms), family.scale(), discrete=engine.endswith("binned")
        )
        fixed = {"lambdas": 1.0} if engine.endswith("fixed") else {}
        return (model.fit if fixed else model.fit_reml)(df, amounts, **fixed)
    binned = engine.startswith("binned")
    model = sg.SuperGLM(selection_penalty=0.0, discrete=binned, tol=1e-10, terms=terms)
    return getattr(model, "fit_reml" if binned else "fit")(df, claims)


def _slices(model):
    """The log prediction along ``a``: one row for each setting of the others."""
    frame = SETTINGS.merge(pd.DataFrame({"a": GRID}), how="cross")
    lss = isinstance(model, sg.SuperLSS)
    predicted = model.predict_parameters(frame)["mean"] if lss else model.predict(frame)
    return np.log(np.asarray(predicted)).reshape(len(SETTINGS), len(GRID))


def _breach(model, rule, at=None):
    """How far the slices break ``rule`` at their worst: about zero or less where they keep it."""
    lines = _slices(model)
    steps = np.diff(lines)
    if rule == "turn":
        return max(steps[:, GRID[1:] <= at].max(), -steps[:, GRID[:-1] >= at].min())
    if rule == "rising":
        return -steps.min()
    if rule == "convex":
        return -np.diff(lines[:, GRID != np.nextafter(6.0, 0.0)], 2).min()
    df, *_ = _book("jump")
    held = lines - (lines @ (df["a"].to_numpy()[:, None] == GRID).mean(axis=0))[:, None]
    return max(held.max() - np.log(CAP[1]), np.log(CAP[0]) - held.min())


@pytest.mark.parametrize("engine", ("fit", "binned reml", "superlss binned"))
def test_a_rule_ends_at_a_found_place_in_every_slice(engine):
    """The plain rule lets a slice break it. The reaching one is the fit with its place typed."""
    point, alone = sg.change_point(), sg.change_point()
    if not engine.startswith("superlss"):
        plain = _fit("turn", _turn(alone), engine, "stretches")
        assert _breach(plain, "turn", plain.change_point(alone).position) > 1e-4

    model = _fit("turn", _turn(point).with_interactions, engine, "stretches")
    found = model.change_point(point)
    assert set(found.state) == {"converged"} and 0.0 < found.position < 10.0
    assert _breach(model, "turn", found.position) <= 1e-9
    typed = _fit("turn", _turn(found.position).with_interactions, engine, "stretches")
    np.testing.assert_allclose(_slices(model), _slices(typed), rtol=1e-6, atol=1e-6)


def test_a_rule_reaches_an_interaction_that_stops_at_a_found_place():
    df, claims, _ = _book("jump")
    a, r = sg.s("a", constraint=C.increasing.with_interactions), sg.cat("r", base="N")
    terms = [a, r, sg.interaction(a.below(sg.change_point((3, 8))), r)]
    model = sg.SuperGLM(selection_penalty=0.0, terms=terms).fit(df, claims)
    assert _breach(model, "rising") <= 1e-9


def test_every_place_is_compared_under_the_rule_in_every_slice():
    point = sg.change_point()
    found = _fit("turn", _turn(point).with_interactions).change_point(point)
    inside = found.candidates[1:-1]
    typed = [_fit("turn", _turn(at).with_interactions).result.deviance for at in inside]
    np.testing.assert_allclose(found.deviance[1:-1], typed, atol=0.01)


POINTS = {
    "jump": ("jump", "rising", C.increasing, lambda a: a.jump(at=6)),
    "found jump": ("jump", "rising", C.increasing, lambda a: a.jump(at=sg.change_point((6, 6.5)))),
    "capped jump": ("jump", "cap", C.cap(*CAP), lambda a: a.jump(at=10)),
    "kink": ("kink", "convex", C.convex, lambda a: a.kink(at=6)),
}


@pytest.mark.parametrize(
    "case, engine, on",
    [
        ("jump", "fit", "stretches"),
        ("found jump", "fit", "stretches"),
        ("capped jump", "fit", "stretches"),
        ("kink", "fit", "stretches"),
        ("found jump", "binned reml", "whole"),
        ("found jump", "superlss", "stretches"),
        ("kink", "superlss", "stretches"),
        ("jump", "superlss binned", "whole"),
    ],
)
def test_a_rule_beside_a_jump_or_a_kink_holds_in_every_slice(case, engine, on):
    shape, rule, declared, point = POINTS[case]
    if not engine.startswith("superlss"):
        assert _breach(_fit(shape, declared, engine, on, point), rule) > 1e-5
    model = _fit(shape, declared.with_interactions, engine, on, point)
    assert _breach(model, rule) <= 1e-9


@pytest.mark.pins_behaviour
def test_a_rule_every_slice_keeps_changes_nothing_beside_a_kink():
    """Pins that a rule the fit already obeys leaves it alone: the curve rises throughout, and its
    spline without the kink would fall past it."""
    rules = [C.cap(1e-3, 1e3).with_interactions, C.increasing.with_interactions]
    free, kept = (
        _fit("rise", rule, "binned reml", point=lambda a: a.kink(at=6), n=2000, knots=range(1, 10))
        for rule in rules
    )
    assert _breach(free, "rising") <= 1e-9
    np.testing.assert_allclose(_slices(kept), _slices(free), atol=1e-6)


def test_the_reports_read_as_with_the_place_typed():
    point = sg.change_point()
    model = _fit("turn", _turn(point).with_interactions, "binned reml")
    at = model.change_point(point).position
    typed = _fit("turn", _turn(at).with_interactions, "binned reml")
    reach = [fit.summary().to_dict()["rule_reach"] for fit in (model, typed)]
    assert reach[0] == reach[1]
    for name in ("a", "a:r"):
        said = [fit.term_inference(name, with_se=False).monotone for fit in (model, typed)]
        assert said[0] == said[1]
    printed = " ".join(str(model.summary()).replace("║", " ").split())
    assert f"mono={said[1]}" in printed


def test_a_path_does_not_say_it_enforced_a_rule_that_waits_for_its_place():
    df, claims, _ = _book("turn")
    a, r = sg.s("a", constraint=_turn(sg.change_point()).with_interactions), sg.cat("r")
    model = sg.SuperGLM(selection_penalty=0.01, terms=[a, r, sg.interaction(a, r)])
    model.fit_path(df, claims, n_lambda=3)
    assert not model.summary().to_dict()["rule_reach"]["terms"]["a"]["enforced"]


def test_super_lss_reads_the_place_and_counts_a_jump_as_its_terms_own():
    rule = C.increasing.with_interactions
    model = _fit("jump", rule, "superlss fixed", point=lambda a: a.jump(at=6))
    assert [term.reached for term in model._model.fit_state.shape_fit.terms] == [("a:z", "a:r")]
    point = sg.change_point()
    model = _fit("turn", _turn(point).with_interactions, "superlss")
    at = f"{model.change_point(point).position:g}"
    notes = model.summary().set_index("term")["note"]
    assert notes["a:r[S]"] == f"held with a: decreasing.below({at}) & increasing.above({at})"
    assert notes["a"].count("decreasing") == 1


def test_a_found_level_stretch_that_reaches_is_refused():
    rule = C.flat.above(sg.change_point())
    with pytest.raises(ValueError, match="a level stretch that reaches the term's interactions"):
        _fit("turn", rule.with_interactions)
