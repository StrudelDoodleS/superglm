"""Where a change point may be placed, and the rows of a term's rules once it is."""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.features import _spline_subclass_ops
from superglm.features._change_point_rows import (
    always_level,
    candidates,
    change_point_rows,
    combinations,
    keeps_typed_rows,
    nesting,
    rows_at,
    stretch,
    where_it_asks_nothing,
)
from superglm.model.reml_setup import restore_qp_constraints, strip_qp_constraints
from superglm.solvers.constrained_qp import solve_constrained_qp
from superglm.solvers.irls_direct import fit_irls_direct
from superglm.solvers.irls_direct._fit import _IRLSDirectFit
from superglm.solvers.irls_direct._qp import _IRLSDirectQPStep
from superglm.solvers.mode_score import linear_predictor
from superglm.types import LinearConstraintSet
from tests._change_point_fixtures import turn_book

C = sg.Constraint.fit
PENALTY = 5.0


def design(X, y, offset=None, *, rules=None, spec=None, terms=None):
    """A model with its design built and nothing fitted: ``rules`` on ``x``, beside a plain ``z``."""
    if terms is None:
        spec = {"kind": "ps", "n_knots": 12} | (spec or {})
        terms = [sg.s("x", constraint=rules, **spec), sg.s("z", kind="ps", n_knots=8)]
    model = sg.SuperGLM(
        family="poisson", selection_penalty=0.0, spline_penalty=PENALTY, terms=terms
    )
    model._build_design_matrix(X, y, np.ones(len(y)), offset)
    return model


def fitted(model, y, offset):
    """The fit of a built design under the rows its groups hold: the predictor, and the result."""
    result, _ = fit_irls_direct(
        X=model._dm,
        y=y,
        weights=np.ones(len(y)),
        family=model._distribution,
        link=model._link,
        groups=model._groups,
        lambda2=PENALTY,
        offset=offset,
        tol=1e-10,
        convergence="deviance",
        weight_semantics="prior",
        _published=True,
    )
    assert result.converged
    return linear_predictor(model._dm, result, offset) - offset, result


def put(model, positions):
    """Give a built design's groups the rows its change points have at ``positions``."""
    rows = rows_at(model._specs, model._groups, model._dm.group_matrices, positions)
    for at, constraints in rows.items():
        model._groups[at].constraints = constraints


def group(model, name):
    return next(g for g in model._groups if g.feature_name == name)


def curve(model, result, grid, name="x"):
    """One term's fitted curve at ``grid``."""
    g = group(model, name)
    return model._specs[name].transform(grid) @ result.beta[g.start : g.end]


SHAPES = {
    "turn": lambda p: C.decreasing.below(p) & C.increasing.above(p),
    "bend": lambda p: C.convex.below(p) & C.concave.above(p),
    "knee": lambda p: C.increasing.below(p) & C.flat.above(p),
    "a level start, capped": lambda p: C.flat.below(p) & C.increasing.above(p) & C.cap(0.8, 1.3),
    "beside a typed level stretch": lambda p: C.flat.above(70) & C.flat.within(p, 60),
}


@functools.cache
def without_rules(kind, discrete):
    X, y, exposure = turn_book(n=1500, truth="two")
    offset = np.log(exposure)
    spec = {"kind": kind, "discrete": discrete, "n_bins": 23}
    return fitted(design(X, y, offset, spec=spec), y, offset)[0]


@pytest.mark.parametrize("kind", ["ps", "bs", "cr"])
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_rows_at_a_position_give_the_fit_the_same_position_typed_gives(kind, discrete, shape):
    """The typed fit holds a flat stretch in its basis, and the placed one by rows."""
    X, y, exposure = turn_book(n=1500, truth="two")
    offset = np.log(exposure)
    spec = {"kind": kind, "discrete": discrete, "n_bins": 23}
    point = sg.change_point()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the typed 60 and 70 are not knots
        waiting = design(X, y, offset, rules=SHAPES[shape](point), spec=spec)
        position = candidates(waiting._specs["x"], point)[4]
        typed = design(X, y, offset, rules=SHAPES[shape](position), spec=spec)
    put(waiting, {point: position})
    got, placed = fitted(waiting, y, offset)
    want, expected = fitted(typed, y, offset)
    np.testing.assert_allclose(got, want, atol=1e-8)
    assert placed.effective_df == pytest.approx(expected.effective_df, abs=1e-8)
    assert np.max(np.abs(got - without_rules(kind, discrete))) > 0.01  # the rules bind


def broken(values, direction):
    """How far a sequence goes against ``direction``, +1 for rising."""
    steps = direction * np.asarray(values)
    return float(np.max(np.maximum.accumulate(steps) - steps))


@pytest.mark.parametrize("mirrored, position", [(False, 67.85), (True, 40.15)])
def test_each_side_of_a_turn_holds(mirrored, position):
    """Two dips: without one side's rule the curve goes 0.60 against it."""
    X, y, exposure = turn_book(truth="two", mirrored=mirrored)
    offset = np.log(exposure)
    point = sg.change_point()
    sides = C.decreasing.below(point), C.increasing.above(point)
    model = design(X, y, offset, rules=sides[0] & sides[1])
    spec = model._specs["x"]
    at = min(candidates(spec, point), key=lambda knot: abs(knot - position))
    assert at == pytest.approx(position, abs=0.01)
    left, right = np.linspace(spec._lo, at, 1001), np.linspace(at, spec._hi, 1001)
    put(model, {point: at})
    _, result = fitted(model, y, offset)
    assert broken(curve(model, result, left), -1) < 1e-9
    assert broken(curve(model, result, right), 1) < 1e-9
    kept = sides[0] if mirrored else sides[1]
    model = design(X, y, offset, rules=kept & C.cap(0.01, 100))
    put(model, {point: at})
    _, result = fitted(model, y, offset)
    free, direction = (right, 1) if mirrored else (left, -1)
    assert broken(curve(model, result, free), direction) > 0.3


@pytest.mark.parametrize("mirrored", [False, True])
def test_a_level_stretch_is_held_from_either_side(mirrored):
    """A curve that goes on rising past a knee is stopped by one row, one that falls by its opposite."""
    X, y, exposure = turn_book(truth="rise", mirrored=mirrored)
    offset = np.log(exposure)
    point = sg.change_point()
    model = design(X, y, offset, rules=C.flat.above(point))
    at = candidates(model._specs["x"], point)[6]
    put(model, {point: at})
    _, result = fitted(model, y, offset)
    grid = np.linspace(18.0, 90.0, 1001)
    values = curve(model, result, np.clip(grid, X["x"].min(), X["x"].max()))
    assert np.ptp(values[grid >= at]) < 1e-9
    assert np.ptp(values[grid <= at]) > 0.2


@pytest.mark.parametrize("discrete", [False, True])
def test_a_waiting_term_keeps_its_typed_rules(discrete):
    """A cap beside a change point holds in the fit that leaves the change point out."""
    X, y, exposure = turn_book(n=800)
    point = sg.change_point()
    turn = SHAPES["turn"](point)
    spec = {"discrete": discrete}
    plain = design(X, y, spec=spec)
    waiting = design(X, y, rules=turn, spec=spec)
    capped = design(X, y, rules=C.cap(0.7, 1.6) & turn, spec=spec)
    cap = design(X, y, rules=C.cap(0.7, 1.6), spec=spec)
    assert group(waiting, "x").monotone_engine == group(capped, "x").monotone_engine == "qp"
    assert group(waiting, "x").constraints is None
    np.testing.assert_array_equal(group(capped, "x").constraints.A, group(cap, "x").constraints.A)
    np.testing.assert_array_equal(waiting._dm.toarray(), plain._dm.toarray())
    np.testing.assert_array_equal(capped._dm.toarray(), cap._dm.toarray())


@pytest.mark.parametrize("kind", ["ps", "cr"])
def test_a_level_stretch_the_basis_holds_already_adds_no_row(kind):
    """A found stretch inside a typed one, or that a natural end implies beside it, is held already."""
    X, y, _ = turn_book(n=800)
    plain = design(X, y, spec={"kind": kind, "n_knots": 7})._specs["x"]
    knots = candidates(plain)[1:]
    point = sg.change_point()
    typed = C.flat.within(knots[0], knots[2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a cr curve is level to its end as well
        spec = {"kind": kind, "n_knots": 7}
        spec = design(X, y, rules=typed & C.flat.below(point), spec=spec)._specs["x"]
    rows = change_point_rows(spec, {point: knots[0]}).rows
    # A cr curve has no curvature at its end, so it is level there already; a ps curve has a
    # slope coefficient of its own below the first knot.
    assert rows.n_constraints == {"cr": 0, "ps": 2}[kind]
    assert np.all(np.max(np.abs(rows.A), axis=1) == 1.0)


@pytest.mark.parametrize("ordered", [False, True])
def test_a_found_level_stretch_is_solved_out_of_the_qp(ordered):
    """Its rows stay marked in solver coordinates, beside a cap's and after another term's."""
    X, y, _ = turn_book(n=800)
    point = sg.change_point()
    spline = sg.Spline(kind="ps", n_knots=6, constraint=SHAPES["knee"](point) & C.cap(0.5, 2))
    at = 40.0
    if ordered:
        X, at = X.assign(x=np.digitize(X["x"], np.arange(20, 90, 8.0)).astype(str)), "4"
        spline = sg.OrderedCategorical(order=sorted(set(X["x"])), basis=spline)
    model = design(
        X, y, terms=[sg.s("z", kind="ps", n_knots=6, constraint=C.convex), sg.term("x", spline)]
    )
    at = at if ordered else candidates(model._specs["x"])[3]
    put(model, {point: at})
    held, before = group(model, "x").constraints, group(model, "z").constraints.n_constraints
    assert held.n_equal >= 4
    half = held.n_equal // 2
    np.testing.assert_allclose(held.A[:half], -held.A[half : held.n_equal], atol=1e-12)
    step = _IRLSDirectQPStep(model._groups, model._dm.p, model._distribution, model._link)
    equal = list(range(before, before + held.n_equal))
    assert step.qp_structure.equalities.rows == equal
    X, y, _ = turn_book(n=800)
    turn = design(X, y, rules=SHAPES["turn"](point))
    put(turn, {point: 40.0})
    step = _IRLSDirectQPStep(turn._groups, turn._dm.p, turn._distribution, turn._link)
    assert step.qp_structure.equalities is None


def test_the_restorer_takes_a_term_that_waits():
    """Beside a rule that reaches an interaction with that term, whose rows all come back."""
    X, y, _ = turn_book(n=800)
    point = sg.change_point()
    model = design(
        X,
        y,
        terms=[
            sg.s("z", kind="ps", n_knots=5, constraint=C.increasing.with_interactions),
            sg.s("x", kind="ps", n_knots=5, constraint=SHAPES["turn"](point)),
            sg.ti("z", "x"),
        ],
    )
    before = group(model, "z").constraints
    assert before.linked
    saved = strip_qp_constraints(model._groups)
    for _ in range(2):  # the second time with the design released
        restore_qp_constraints(model, saved)
        after = group(model, "z").constraints
        np.testing.assert_allclose(after.A, before.A, atol=1e-12)
        assert [name for name, _ in after.linked] == [name for name, _ in before.linked]
        assert group(model, "x").monotone_engine == "qp"
        assert group(model, "x").constraints is None
        model._dm = None


def test_the_restorer_gives_a_found_position_its_rows():
    X, y, _ = turn_book(n=800)
    point = sg.change_point()
    model = design(X, y, rules=SHAPES["turn"](point))
    at = candidates(model._specs["x"], point)[4]
    (rows,) = rows_at(model._specs, model._groups, model._dm.group_matrices, {point: at}).values()
    saved = strip_qp_constraints(model._groups)
    from superglm.features.change_point import Placement, Placements

    model._change_points = Placements([point])
    model._change_points.move(point, Placement("placed", at))
    restore_qp_constraints(model, saved)
    np.testing.assert_array_equal(group(model, "x").constraints.A, rows.A)


@pytest.mark.parametrize("kind", ["ps", "cr"])
@pytest.mark.parametrize("discrete", [False, True])
def test_candidates_are_the_knots_and_both_ends_inside_within(discrete, kind):
    X, y, _ = turn_book()
    spec = design(X, y, spec={"discrete": discrete, "kind": kind})._specs["x"]
    every = candidates(spec, sg.change_point())
    assert len(every) == 14
    assert (every[0], every[-1]) == (X["x"].min(), X["x"].max())
    inside = candidates(spec, sg.change_point(within=(30, 60)))
    np.testing.assert_allclose(inside, [34.62, 40.16, 45.70, 51.24, 56.77], atol=0.01)
    assert candidates(spec, sg.change_point(within=(every[2], every[4]))) == every[2:5]
    assert candidates(spec, sg.change_point(within=(60, 1000))) == every[8:]
    assert candidates(spec) == every


@pytest.mark.parametrize("kind", ["ps", "cr"])
@pytest.mark.parametrize(
    "rules, first, last",
    [
        (lambda p: C.decreasing.below(p) & C.increasing.above(p), C.increasing, C.decreasing),
        (lambda p: C.convex.below(p) & C.concave.above(p), C.concave, C.convex),
    ],
)
def test_a_rule_with_no_stretch_left_binds_nothing(rules, first, last, kind):
    """At an end a turn is a curve that only rises or only falls, stated as on a stretch.

    The rows a rule on the whole range has of its own ask for at least as much.
    """
    point = sg.change_point()
    spec = small(rules(point), kind=kind)
    for at, whole in ((0.0, first), (12.0, last)):
        (rows, widened, _), other = change_point_rows(spec, {point: at}), small(whole, kind=kind)
        assert widened == [] and rows.n_constraints > 0
        ends = spec._constraint_rows()
        typed = np.vstack([other._build_monotone_constraints_raw().A, ends, -ends])
        for draw in np.random.default_rng(0).normal(size=(40, rows.n_params)):
            solved = solve_constrained_qp(np.eye(len(draw)), draw, typed, np.zeros(len(typed)))
            assert solved.converged
            assert np.min(rows.A @ solved.beta) > -1e-8


def test_an_empty_stretch_between_two_change_points_binds_nothing():
    """Falls, level, rises with both ends at 6 is the turn at 6, and reads the turn's rows."""
    a, b, t = sg.change_point(), sg.change_point(), sg.change_point()
    level = small(C.decreasing.below(a) & C.flat.within(a, b) & C.increasing.above(b))
    turn = small(SHAPES["turn"](t))
    both = change_point_rows(level, {a: 6.0, b: 6.0}).rows
    np.testing.assert_array_equal(both.A, change_point_rows(turn, {t: 6.0}).rows.A)
    assert both.n_equal == 0
    assert change_point_rows(level, {a: 6.0, b: 7.5}).rows.n_equal > 0


def test_a_whole_range_rule_beside_a_found_level_stretch_is_compared_on_one_footing():
    """``increasing`` is stated on the stretch the level one leaves it, the whole range included.

    Its own rows ask more of a ``ps`` curve past the ends of the range, so a knee would be
    charged for what it is not asked.
    """
    point = sg.change_point()
    spec = small(C.increasing & C.flat.above(point), kind="ps")
    split = small(C.increasing.below(point) & C.flat.above(point), kind="ps")
    for at in candidates(spec, point)[1:]:
        rows, same = (change_point_rows(x, {point: at}).rows.A for x in (spec, split))
        np.testing.assert_array_equal(rows, same)
    beside = small(C.increasing & C.convex.below(point) & C.concave.above(point), kind="ps")
    whole = small(C.increasing, kind="ps")._build_monotone_constraints_raw().A
    rows = change_point_rows(beside, {point: 6.0}).rows.A
    assert all(np.any(np.all(rows == row, axis=1)) for row in whole)


def small(rules, kind="cr", n_knots=7, degree=3):
    """A built spline of ``n_knots`` interior knots on [0, 12] under ``rules``."""
    X = pd.DataFrame({"x": np.linspace(0.0, 12.0, 400)})
    spec = sg.Spline(kind=kind, n_knots=n_knots, degree=degree, constraint=rules)
    terms = [sg.term("x", spec)]
    return design(X, np.ones(400), terms=terms)._specs["x"]


def test_a_typed_rule_restated_beside_a_found_one_has_not_its_own_rows():
    """So a fit that meets the rows at a position need not be the fit there."""
    t = sg.change_point()
    bend = C.convex.below(t) & C.concave.above(t)
    for rules, at, kept in (
        (C.flat.above(t), 4.5, True),
        (C.increasing & C.flat.above(t), 4.5, False),
        (C.increasing & C.flat.above(t), 12.0, False),
        (C.increasing & bend, 4.5, True),
        (C.increasing & bend, 0.0, False),  # concave throughout, so increasing asks its end alone
        (C.convex & C.decreasing.below(t) & C.increasing.above(t), 4.5, True),
        (C.cap(0.5, 2) & C.max_step(0.3, per=1) & C.increasing.above(t), 4.5, True),
    ):
        assert keeps_typed_rows(small(rules), {t: at}) is kept


def test_combinations_that_cannot_be_placed_are_left_out():
    point = sg.change_point()
    knee = combinations(small(C.increasing.below(point) & C.flat.above(point)))
    assert len(knee.placeable) == 7  # and neither list has the end that leaves it level throughout
    ((positions, why),) = knee.left_out
    assert positions[point] == pytest.approx(1.5)
    assert "leaves the term with no effect" in why
    a, b = sg.change_point(), sg.change_point()
    level = combinations(small(C.decreasing.below(a) & C.flat.within(a, b) & C.increasing.above(b)))
    # 9 places each, in order or the same; 4 hold the cr curve level throughout, 3 of them from
    # an end
    assert len(level.placeable) == 41 and len(level.left_out) == 1
    assert all(p[a] <= p[b] for p in level.placeable)
    gap = combinations(small(C.decreasing.below(a) & C.increasing.above(b)))
    assert len(gap.placeable) == 45 and not gap.left_out  # one position for both is a turn
    assert all(p[a] <= p[b] for p in gap.placeable)
    typed = combinations(small(C.decreasing.below(6.2) & C.increasing.above(point)))
    assert len(typed.placeable) == 4 and len(typed.left_out) == 4
    assert all("both apply on" in why for _, why in typed.left_out)
    beside = C.decreasing.below(6.2) & C.increasing.above(a) & C.convex.below(b)
    two = combinations(small(beside))
    assert len(two.placeable) == 4 * 9
    assert [list(positions) for positions, _ in two.left_out] == [[a]] * 4  # whatever b is
    one = sg.change_point(within=(4, 5))
    with pytest.raises(ValueError, match=r"within=\(4, 5\)\) leaves 1 position to search \(4\.5\)"):
        small(C.decreasing.below(6.2) & C.increasing.above(a) & C.convex.below(one))


def test_placing_a_change_point_warns_of_nothing():
    point = sg.change_point()
    spec = small(C.flat.within(-5, point))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(combinations(spec).placeable) == 7
        change_point_rows(spec, {point: combinations(spec).placeable[0][point]})


def test_a_level_stretch_wider_than_named_is_said():
    point = sg.change_point()
    spec = small(C.flat.within(point, 6.0))
    knots = candidates(spec, point)[1:]
    wider = {p: change_point_rows(spec, {point: p}).widened for p in knots[:3]}
    assert [len(found) for found in wider.values()] == [1, 0, 0]
    (first,) = wider[knots[0]]
    assert (first.lo, first.hi) == pytest.approx((0.0, 6.0))
    assert first.said == f"flat.within({knots[0]}, 6)"
    assert "the boundary span its natural end holds flat" in first.reason
    ragged = small(C.flat.within(6.6, point))
    (only,) = change_point_rows(ragged, {point: knots[5]}).widened
    assert (only.lo, only.hi) == pytest.approx((6.0, 9.0))
    assert only.fixes == ("put a knot at 6.6 for exact edges",)
    beside = small(C.flat.within(6.6, 7.0) & C.increasing.below(point))
    assert change_point_rows(beside, {point: knots[1]}).widened == []  # the build warned of it


REFUSED = [
    (
        {"x": lambda t: C.increasing.below(t)},
        (5, 2),
        r"^feature 'x': change_point\(within=\(5, 2\)\) needs its first end below its second; swap",
    ),
    (
        {"x": lambda t: C.increasing.below(t)},
        ("B", "E"),
        r"^feature 'x': change_point\(within=\('B', 'E'\)\) names levels, and the term is a numeric",
    ),
    (
        {"x": lambda t: C.increasing.below(t)},
        (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-06-01")),
        r"names levels, and the term is a numeric spline; give numbers$",
    ),
    (
        {"x": lambda t: C.increasing.below(t)},
        (4, 5),
        r"^feature 'x': change_point\(within=\(4, 5\)\) leaves 1 position to search \(4\.5\); widen "
        r"within=, give the term more knots, or type the position$",
    ),
    (
        {"x": lambda t: C.flat.above(t)},
        (1, 4),
        r"leaves 1 position to search \(3\); .*, or type the position; 1\.5 could not be placed: "
        r"flat\.above\(1\.5\) holds the curve flat on \[0, 12\]",
    ),
    (
        {"x": lambda t: C.increasing & C.decreasing.above(t)},
        None,
        r"change_point\(\) leaves 1 position to search \(12\); give the term more knots, or type the "
        r"position; 1\.5 could not be placed: increasing and decreasing\.above\(1\.5\) both apply",
    ),
    (
        {"x": lambda t: C.increasing.below(t), "w": lambda t: C.increasing.above(t)},
        None,
        r"^change_point\(\) is used on 'x' and on 'w'; a change point is one position on one "
        r"input\. Declare a second change_point\(\) for 'w'$",
    ),
]


@pytest.mark.parametrize("rules, within, match", REFUSED)
def test_a_change_point_no_fit_can_place_is_refused(rules, within, match):
    grid = np.linspace(0.0, 12.0, 400)
    X = pd.DataFrame({"x": grid, "w": grid[::-1] ** 2})
    point = sg.change_point(within=within)
    terms = [
        sg.s(name, kind="cr", n_knots=7, constraint=rule(point)) for name, rule in rules.items()
    ]
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms)
    with pytest.raises(ValueError, match=match):
        model.fit(X, np.ones(400))


@pytest.mark.parametrize(
    "rule, degree, needed",
    [("increasing", 1, 2), ("decreasing", 1, 2), ("convex", 2, 3), ("concave", 2, 3)],
)
def test_a_degree_too_low_for_the_rule_is_refused(rule, degree, needed):
    with pytest.raises(ValueError, match=rf"^feature 'x': {rule}\.below.* degree {needed} or more"):
        small(getattr(C, rule).below(sg.change_point()), kind="ps", degree=degree)


@pytest.fixture
def no_fit(monkeypatch):
    def run(self):
        raise AssertionError("a coefficient fit ran")

    monkeypatch.setattr(_IRLSDirectFit, "run", run)


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("family", ["poisson", "theta"])
def test_more_than_500_combinations_is_refused_before_anything_is_fitted(method, family, no_fit):
    X, y, _ = turn_book(n=400)
    ends = C.increasing.within(sg.change_point(), sg.change_point())
    turn = SHAPES["turn"](sg.change_point())
    terms = [
        sg.s("x", kind="ps", n_knots=45, constraint=ends),
        sg.s("z", kind="ps", n_knots=45, constraint=turn),
    ]
    if family == "theta":
        family = sg.NegativeBinomial(theta="auto")
    model = sg.SuperGLM(family=family, selection_penalty=0.0, terms=terms)
    with pytest.raises(
        ValueError,
        match=r"^the change points on 'x' give more than 500 combinations of positions, and a fit "
        r"searches at most 500; narrow them with within=$",
    ):
        getattr(model, method)(X, y)


def test_only_combinations_that_can_be_placed_are_counted():
    """Two ends on one term of 29 knots and 2 ends: 496 of their 961 run the right way."""
    X, y, _ = turn_book(n=400)
    rules = C.increasing.within(sg.change_point(), sg.change_point())
    spec = design(X, y, rules=rules, spec={"n_knots": 29})._specs["x"]
    assert len(combinations(spec).placeable) == 496
    with pytest.raises(ValueError, match=r"^the change points on 'x' give more than 500 comb"):
        design(X, y, rules=rules, spec={"n_knots": 30})


def test_too_many_combinations_are_refused_without_building_them_all(monkeypatch):
    """Seven switches of 9 positions each: 4,782,969 tuples, 6,435 of them in order."""
    built = 0
    placed_pieces = _spline_subclass_ops.placed_pieces

    def count(*args):
        nonlocal built
        built += 1
        assert built < 2_000
        return placed_pieces(*args)

    points = [sg.change_point() for _ in range(7)]
    rules = C.increasing.below(points[0]) & C.decreasing.above(points[-1])
    for kind, *ends in zip((C.decreasing, C.increasing) * 3, points, points[1:]):
        rules = rules & kind.within(*ends)
    monkeypatch.setattr(_spline_subclass_ops, "placed_pieces", count)
    with pytest.raises(
        ValueError, match=r"^the change points on 'x' give more than 500 combinations of positions"
    ):
        small(rules)


def test_nesting_reads_every_rule_at_the_point():
    t, other = sg.change_point(), sg.change_point()
    assert nesting([C.decreasing.below(t) & C.increasing.above(t)], t) == "free"
    assert nesting([C.increasing.below(t) & C.flat.above(t)], t) == "stronger_above"
    assert nesting([C.flat.below(t) & C.convex.above(t)], t) == "stronger_below"
    rise = sg.s("x", constraint=C.increasing.below(t))._spec.constraint_rules
    assert nesting([rise], t) == "stronger_below"
    middle = C.decreasing.below(t) & C.flat.within(t, other) & C.increasing.above(other)
    assert (nesting([middle], t), nesting([middle], other)) == ("stronger_above", "stronger_below")
    knee = C.increasing.below(t) & C.flat.above(t)
    start = C.flat.below(t) & C.increasing.above(t)
    assert nesting([knee, start], t) == "free"
    assert nesting([knee, C.increasing.below(t) & C.concave.below(t) & C.flat.above(t)], t) == (
        "stronger_above"
    )


def test_a_stretch_is_as_long_as_the_stronger_rule_s():
    t, other = sg.change_point(), sg.change_point()
    above = small(C.increasing.below(t) & C.flat.above(t))
    assert stretch(above, t)({t: 4.5}) == pytest.approx(7.5)
    below = small(C.increasing.within(3, t))
    assert stretch(below, t)({t: 4.5}) == pytest.approx(1.5)
    typed = small(C.flat.within(t, 100))  # past the range, where the rule stops
    assert stretch(typed, t)({t: 4.5}) == pytest.approx(7.5)
    level, rise = C.flat.above(t), C.increasing.within(t, 9)
    for rules in (level & rise, rise & level):  # in either order, the level stretch
        assert stretch(small(rules), t)({t: 4.5}) == pytest.approx(7.5)
    level, rise = C.flat.within(t, 9), C.increasing.above(t)
    for rules in (level & rise, rise & level):
        assert stretch(small(rules), t)({t: 4.5}) == pytest.approx(4.5)
    bend, whole = C.concave.within(t, 9), C.increasing.above(t)
    for rules in (bend & whole, whole & bend):  # or the one that runs on
        assert stretch(small(rules), t)({t: 4.5}) == pytest.approx(7.5)
    two = small(C.decreasing.below(t) & C.flat.within(t, other) & C.increasing.above(other))
    for point in (t, other):
        assert stretch(two, point)({t: 4.5, other: 9.0}) == pytest.approx(4.5)


@pytest.mark.parametrize(
    "declared, want",
    [
        (lambda t, o: C.increasing.below(t) & C.flat.above(t), 12.0),
        (lambda t, o: C.flat.below(t) & C.convex.above(t), 0.0),
        (lambda t, o: C.increasing.below(t), 0.0),
        (lambda t, o: C.increasing & C.flat.above(t), 12.0),
        (lambda t, o: C.decreasing.below(t) & C.flat.within(t, 9) & C.increasing.above(9), 9),
        (lambda t, o: C.decreasing.below(t) & C.flat.within(t, o) & C.increasing.above(o), 10.5),
    ],
)
@pytest.mark.parametrize("kind", ["ps", "cr"])
def test_where_the_stronger_rule_asks_nothing_the_curve_loses_no_shape(declared, want, kind):
    """A curve any position allows is allowed there, so no cost is negative."""
    point, other = sg.change_point(), sg.change_point()
    rules = declared(point, other)
    spec = small(rules, kind=kind)
    at = {point: 4.5} | ({other: 10.5} if other in rules.change_points else {})
    nothing = where_it_asks_nothing(spec, point, at)
    assert nothing == pytest.approx(want)
    assert stretch(spec, point)({**at, point: nothing}) == 0.0
    first, after = (change_point_rows(spec, p).rows for p in (at, {**at, point: nothing}))
    # A cr spline's coefficients meet its natural boundary rows as well.
    ends = spec._constraint_rows()
    held = np.vstack([first.A, ends, -ends])
    rng = np.random.default_rng(0)
    for draw in rng.normal(size=(40, first.n_params)):
        solved = solve_constrained_qp(np.eye(len(draw)), draw, held, np.zeros(len(held)))
        assert solved.converged
        assert np.min(after.A @ solved.beta, initial=0.0) > -1e-8


@pytest.mark.parametrize(
    "rules, within, want",
    [
        (lambda t, o: C.increasing.below(t) & C.flat.above(t), (3, 6), (6.0, None)),
        (lambda t, o: C.flat.below(t) & C.increasing.above(t), (3, 6), (None, 3.0)),
        (lambda t, o: C.increasing.below(t) & C.flat.above(t), None, None),
        (lambda t, o: C.increasing.below(t) & C.flat.above(t), (3, 12), None),
        (lambda t, o: C.increasing.below(t) & C.flat.above(t), (0, 6), (6.0, None)),
        (lambda t, o: C.flat.within(t, 9), (3, 6), (6.0, 9.0)),
        (lambda t, o: C.flat.within(t, 9), None, None),
        (lambda t, o: C.flat.within(t, 9.5), None, (9.0, 9.5)),
        (lambda t, o: C.flat.within(t, o), (3, 6), None),
        (lambda t, o: C.increasing.below(t) & C.decreasing.above(t), (3, 6), None),
    ],
)
def test_a_level_stretch_every_position_has_is_held_in_the_basis(rules, within, want):
    """So the smoothing is chosen with it. With the end among the positions there is none."""
    point = sg.change_point(within=within)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a found stretch's width is said beside its position
        spec = small(rules(point, sg.change_point(within=within)), kind="ps")
    held = [rule.stretch for rule in always_level(spec)]
    assert held == ([] if want is None else [want])
    assert (len(spec._flat_rows) > 0) is (want is not None)


def test_rows_at_leaves_every_other_group_alone():
    X, y, _ = turn_book(n=400)
    point = sg.change_point()
    model = design(
        X,
        y,
        terms=[
            sg.s("x", kind="ps", n_knots=6, constraint=SHAPES["turn"](point)),
            sg.s("z", kind="ps", n_knots=6, constraint=C.increasing),
        ],
    )
    at = candidates(model._specs["x"], point)[2]
    rows = rows_at(model._specs, model._groups, model._dm.group_matrices, {point: at})
    assert [model._groups[i].feature_name for i in rows] == ["x"]
    assert all(isinstance(part, LinearConstraintSet) for part in rows.values())
    waiting = rows_at(model._specs, model._groups, model._dm.group_matrices, {})
    assert list(waiting.values()) == [None]
