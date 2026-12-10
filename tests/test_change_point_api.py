"""What a change point is, where it may go, and who owns the position a fit gives it."""

import copy
import itertools
import pickle
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.features.change_point import Placement, Placements
from superglm.features.constraint import ConstraintRules, ConstraintSpec

C = sg.Constraint.fit


def test_one_object_ties_two_rules_to_one_position():
    turn = sg.change_point()
    rules = C.decreasing.below(turn) & C.increasing.above(turn)
    assert rules.change_points == (turn,)
    typed, found = rules.placed({turn: 40.0})
    assert typed == ConstraintRules(())
    assert found.describe() == "decreasing.below(40) & increasing.above(40)"


def test_a_rule_waits_until_every_end_has_a_position():
    a, b = sg.change_point(), sg.change_point()
    rules = C.cap(0.7, 1.6) & C.flat.within(a, b)
    assert rules.change_points == (a, b)
    typed, found = rules.placed({a: 30.0})
    assert typed.describe() == "cap(0.7, 1.6)"
    assert found == ConstraintRules(())
    _, found = rules.placed({a: "B", b: "E"})
    assert found.describe() == "flat.within('B', 'E')"


def test_a_copy_and_a_pickle_are_the_same_change_point():
    turn = sg.change_point(within=(30, 60))
    assert copy.deepcopy(turn) == turn and pickle.loads(pickle.dumps(turn)) == turn
    assert hash(copy.deepcopy(turn)) == hash(turn)
    assert sg.change_point(within=(30, 60)) != turn  # the same range, another declaration
    spec = copy.deepcopy(sg.Spline(kind="ps", k=8, constraint=C.increasing.below(turn)))
    assert spec.constraint_rules.change_points == (turn,)


@pytest.mark.parametrize(
    "within, text",
    [
        (None, "change_point()"),
        ((30, 60), "change_point(within=(30, 60))"),
        ((np.float64(30.0), np.int64(60)), "change_point(within=(30, 60))"),
        (["B", "E"], "change_point(within=('B', 'E'))"),
    ],
)
def test_a_change_point_prints_the_call_that_made_it(within, text):
    turn = sg.change_point(within=within)
    assert repr(turn) == text
    assert repr(C.increasing.below(turn)) == f"Constraint.fit.increasing.below({text})"


@pytest.mark.parametrize("bad", [(30, np.inf), (30,), 30, (True, 60), "BE", (None, 60)])
def test_within_takes_two_ends(bad):
    with pytest.raises(ValueError, match=r"^within= takes two ends, each a finite number or a"):
        sg.change_point(within=bad)


def test_two_equal_ends_leave_nothing_to_search():
    with pytest.raises(ValueError, match=r"^change_point\(within=\(30, 30\)\) starts and ends at"):
        sg.change_point(within=(30, 30))
    sg.change_point(within=(60, 30))  # an ordered term's labels may run that way


@pytest.mark.parametrize(
    "rules, match",
    [
        (
            lambda t: C.increasing.below(t) & C.cap(0.5, 2) & C.increasing.above(t),
            r"^feature 'x': increasing\.below\(change_point\(\)\) & increasing\.above\(change_point\(\)\) is "
            r"the same rule on both sides of the change point, so it asks for the same shape "
            r"wherever the point lands; write increasing and drop the change point$",
        ),
        (
            lambda t: C.convex.within(t, 60) & C.convex.within(30, t),
            r"; write convex\.within\(30, 60\) and drop the change point$",
        ),
        (lambda t: C.flat.below(t) & C.flat.above(t), "a flat rule needs a stretch"),
    ],
)
def test_the_same_rule_on_both_sides_is_refused_at_the_fit(rules, match):
    x = np.linspace(0, 100, 200)
    term = sg.s("x", constraint=rules(sg.change_point()))
    with pytest.raises(ValueError, match=match):
        sg.SuperGLM(family="poisson", terms=[term]).fit(pd.DataFrame({"x": x}), x)


def test_a_post_fit_rule_takes_no_change_point():
    with pytest.raises(ValueError, match="a stretch is fit-time only"):
        sg.Constraint.postfit.increasing.below(sg.change_point())


@pytest.mark.parametrize(
    "declare",
    [
        lambda t: C.increasing.below(t).with_interactions,
        lambda t: C.increasing.with_interactions.below(t),
        lambda t: (C.increasing.below(t) & C.concave).with_interactions,
        lambda t: sg.s("x", constraint=C.concave.with_interactions & C.increasing.below(t)),
        lambda t: (C.max_step(0.02, per=1) & C.increasing.below(t)).with_interactions,
        lambda t: sg.s(
            "x", constraint=C.max_step(0.02, per=1).with_interactions & C.increasing.below(t)
        ),
        lambda t: sg.s(
            "x", constraint=ConstraintSpec("fit", "increasing", hi=t, interactions=True)
        ),
    ],
)
def test_a_reaching_rule_refuses_a_change_point_in_every_spelling(declare):
    with pytest.raises(
        ValueError,
        match=r"^increasing\.below\(change_point\(\)\): a rule that reaches the term's "
        r"interactions cannot end at a change point yet; type the position, or drop "
        r"\.with_interactions$",
    ):
        declare(sg.change_point())


@pytest.mark.parametrize(
    "declare, rule",
    [
        (lambda t: C.max_step(0.02, per=1).below(t), "0.02, per=1).below(change_point())"),
        (lambda t: C.max_step(0.02, per=1).within(20, t), "0.02, per=1).within(20, change_point"),
        (lambda t: C.max_step(0.15, 0.1).above(t), "0.15, 0.1).above(change_point())"),
        (
            lambda t: C.max_step(0.02, per=1).with_interactions.below(t),
            "0.02, per=1).below(change_point())",
        ),
    ],
)
def test_a_slope_limit_refuses_a_change_point(declare, rule):
    """Where it is written: the limit itself runs on both sides of one, or ends at a number."""
    with pytest.raises(
        ValueError,
        match=re.escape(f"max_step({rule}")
        + r".*: a max_step limit cannot end at a change point yet; type the position, or drop "
        r"the stretch to limit the whole curve$",
    ):
        declare(sg.change_point())
    turn = sg.change_point()
    sg.s("x", constraint=C.max_step(0.02, per=1) & C.decreasing.below(turn))
    sg.s("x", constraint=C.max_step(0.02, per=1).below(30) & C.decreasing.below(turn))


@pytest.mark.parametrize(
    "declare",
    [
        lambda t: sg.s("age").below(t),
        lambda t: sg.s("age").within(20, t),
        lambda t: sg.TensorInteraction("age", "power", stretch=((None, t), None)),
    ],
)
def test_a_terms_stretch_refuses_a_change_point(declare):
    with pytest.raises(
        ValueError,
        match=r"^(below|within)\(.*change_point\(\)\) is a stretch of a term ending at a change "
        r"point, which is not fitted yet; give the stretch a number$",
    ):
        declare(sg.change_point())


def test_one_stretch_takes_two_different_change_points():
    t = sg.change_point()
    with pytest.raises(ValueError, match="starts and ends at the same point"):
        C.flat.within(t, t)
    with pytest.raises(ValueError, match="already has a stretch"):
        C.flat.below(t).above(sg.change_point())
    with pytest.raises(ValueError, match="applies to the whole curve"):
        C.cap(0.5, 2).below(t)


AT_42 = SimpleNamespace(position=42.0)
NOWHERE = SimpleNamespace(position=None)
PLACEMENTS = {
    "waiting": Placement("waiting"),
    "placed": Placement("placed", 42.0),
    "found": Placement("found", 42.0, AT_42),
    "not_found": Placement("not_found", None, NOWHERE),
    "not_searched": Placement("not_searched"),
}
# The moves that lead to each status, and every move allowed from one.
ROUTES = {
    "waiting": (),
    "placed": ("placed",),
    "found": ("placed", "found"),
    "not_found": ("not_found",),
    "not_searched": ("not_searched",),
}
ALLOWED = {
    ("waiting", "placed"),
    ("placed", "found"),
    ("waiting", "not_found"),
    ("waiting", "not_searched"),
}


@pytest.mark.parametrize("before, after", list(itertools.product(PLACEMENTS, repeat=2)))
def test_placement_moves_follow_the_table(before, after):
    turn, other = sg.change_point(), sg.change_point()
    placements = Placements([turn, other])
    for status in ROUTES[before]:
        placements.move(turn, PLACEMENTS[status])
    if (before, after) in ALLOWED:
        placements.move(turn, PLACEMENTS[after])
        assert placements[turn] == PLACEMENTS[after]
    else:
        with pytest.raises(ValueError, match=f"cannot move from '{before}' to '{after}'"):
            placements.move(turn, PLACEMENTS[after])
        assert placements[turn] == PLACEMENTS[before]
    assert placements[other].status == "waiting"
    now = placements[turn]
    assert placements.positions == ({} if now.position is None else {turn: 42.0})
    assert placements.reports == (() if now.report is None else (now.report,))


@pytest.mark.parametrize(
    "status, position, report",
    [
        ("waiting", 42.0, None),
        ("waiting", None, NOWHERE),
        ("not_searched", 42.0, None),
        ("not_searched", None, NOWHERE),
        ("placed", None, None),
        ("placed", float("nan"), None),
        ("placed", 42.0, AT_42),
        ("found", 42.0, None),
        ("found", None, NOWHERE),
        ("found", 41.0, AT_42),
        ("not_found", 42.0, AT_42),
        ("not_found", None, None),
        ("not_found", None, AT_42),
    ],
)
def test_a_placement_refuses_a_payload_its_status_does_not_carry(status, position, report):
    with pytest.raises(ValueError, match="a change point"):
        Placement(status, position, report)


def test_a_placement_holds_a_number_or_a_level():
    assert Placement("placed", "C").position == "C"
    assert Placement("found", "C", SimpleNamespace(position="C")).report.position == "C"


def _book():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.uniform(0.0, 10.0, 200)})
    return X, rng.poisson(np.exp(0.1 * X["x"])).astype(float)


def test_a_model_without_a_change_point_has_no_placements():
    X, y = _book()
    spec = sg.Spline(kind="ps", k=8, constraint=C.increasing)
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, features={"x": spec}).fit(X, y)
    assert model._change_points is None


@pytest.mark.parametrize("method", ["fit", "fit_reml", "fit_path"])
def test_placements_wait_on_the_attempt_and_not_on_the_model(method, monkeypatch):
    """The fit under way holds them, and the model has none until that fit is installed.

    A path of fits searches for none.
    """
    import superglm.model.base as base

    class StoppedError(Exception):
        pass

    attempts = []

    def stop(model, *args, **kwargs):
        attempts.append(model)
        raise StoppedError

    turn = sg.change_point()
    rules = C.decreasing.below(turn) & C.increasing.above(turn)
    model = sg.SuperGLM(
        family="poisson", features={"x": sg.Spline(kind="ps", k=8, constraint=rules)}
    )
    monkeypatch.setattr(base, "model_build_design_matrix", stop)
    X, y = _book()
    with pytest.raises(StoppedError):
        getattr(model, method)(X, y)
    assert attempts[0] is not model
    status = "not_searched" if method == "fit_path" else "waiting"
    assert attempts[0]._change_points[turn].status == status
    assert not hasattr(model, "_change_points")
