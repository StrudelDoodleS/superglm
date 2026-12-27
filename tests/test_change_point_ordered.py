"""A change point on an ordered term: its positions are levels, and its rows those of typed levels."""

from __future__ import annotations

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.features._change_point_rows import (
    candidates,
    change_point_rows,
    combinations,
    rows_at,
    stretch,
)
from superglm.features.grouping import collapse_levels
from superglm.solvers.irls_direct import fit_irls_direct
from superglm.solvers.mode_score import linear_predictor

C = sg.Constraint.fit
# Eight levels whose order is not the alphabet's: the curve falls to "B" and rises after it.
ORDER = ["H", "C", "A", "B", "G", "D", "F", "E"]
SPECIALS = ["none", "unknown"]


def book(specials=()):
    rng = np.random.default_rng(5)
    band = rng.choice([*ORDER, *specials], 3000)
    effect = dict(zip(ORDER, 0.12 * (np.arange(8) - 3.0) ** 2, strict=True))
    eta = np.array([effect.get(level, 0.3) for level in band]) - 1.0
    z = rng.normal(size=3000)
    X = pd.DataFrame({"band": band, "z": z})
    return X, rng.poisson(np.exp(eta + 0.1 * z)).astype(float)


def ordered(rules, *, kind="ps", **kwargs):
    spec = {"order": ORDER} | kwargs
    return sg.OrderedCategorical(basis=sg.Spline(kind=kind, n_knots=5, constraint=rules), **spec)


def design(X, y, term):
    model = sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=1.0,
        terms=[sg.term("band", term), sg.s("z", kind="ps", n_knots=5)],
    )
    model._build_design_matrix(X, y, np.ones(len(y)), None)
    return model


def turn(point):
    return C.decreasing.below(point) & C.increasing.above(point)


def test_candidates_are_the_levels():
    X, y = book()
    spec = design(X, y, ordered(C.increasing))._specs["band"]
    assert candidates(spec, sg.change_point()) == tuple(ORDER)
    assert candidates(spec, sg.change_point(within=("A", "D"))) == ("A", "B", "G", "D")
    with pytest.raises(ValueError, match="needs its first level before its second in level order"):
        candidates(spec, sg.change_point(within=("D", "A")))
    with pytest.raises(ValueError, match="stretch end 'Z' is not one of the levels"):
        candidates(spec, sg.change_point(within=("A", "Z")))


def test_numeric_labels_are_searched_in_the_declared_order():
    """``order=[3, 1, 4, 2]``: 1 comes before 4, and ``within=(1, 4)`` keeps both."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"band": rng.choice([3, 1, 4, 2], 400), "z": rng.normal(size=400)})
    term = sg.OrderedCategorical(
        order=[3, 1, 4, 2], basis=sg.Spline(kind="ps", n_knots=3, constraint=C.increasing)
    )
    spec = design(X, np.ones(400), term)._specs["band"]
    assert list(map(int, candidates(spec, sg.change_point()))) == [3, 1, 4, 2]
    assert list(map(int, candidates(spec, sg.change_point(within=(1, 2))))) == [1, 4, 2]
    assert list(map(int, candidates(spec, sg.change_point(within=(3, 1))))) == [3, 1]
    with pytest.raises(ValueError, match="in level order"):
        candidates(spec, sg.change_point(within=(2, 1)))


def test_a_group_label_stands_for_its_levels_and_a_special_is_no_candidate():
    X, y = book(SPECIALS)
    grouping = collapse_levels(
        X["band"],
        groups={"low": ["C", "A"], "high": ["D", "F"]},
        order=[*ORDER, *SPECIALS],
    )
    term = ordered(C.increasing, specials=SPECIALS, grouping=grouping)
    spec = design(X, y, term)._specs["band"]
    assert candidates(spec, sg.change_point()) == ("H", "low", "B", "G", "high", "E")
    assert candidates(spec, sg.change_point(within=("B", "high"))) == ("B", "G", "high")
    with pytest.raises(ValueError, match="merges into group 'low'"):
        candidates(spec, sg.change_point(within=("C", "G")))
    with pytest.raises(ValueError, match="'none' is a special level"):
        candidates(spec, sg.change_point(within=("none", "G")))


@pytest.mark.parametrize("kind", ["ps", "cr"])
@pytest.mark.parametrize("level", ["B", "G"])
@pytest.mark.parametrize(
    "rules",
    [
        turn,
        lambda p: turn(p) & C.max_step(0.15),
        lambda p: C.decreasing.below(p) & C.flat.above(p),
        lambda p: turn(p) & C.cap(0.7, 1.4),
    ],
)
def test_rows_at_a_level_are_the_typed_level_s(kind, level, rules):
    """The relativities fitted are those of the same rules ended at that level."""
    X, y = book()
    point = sg.change_point()
    waiting = design(X, y, ordered(rules(point), kind=kind))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a typed level between knots holds whole knot spans
        typed = design(X, y, ordered(rules(level), kind=kind))
    rows = rows_at(waiting._specs, waiting._groups, waiting._dm.group_matrices, {point: level})
    for at, constraints in rows.items():
        waiting._groups[at].constraints = constraints
    np.testing.assert_allclose(fitted(waiting, y), fitted(typed, y), atol=1e-8)


def fitted(model, y):
    result, _ = fit_irls_direct(
        X=model._dm,
        y=y,
        weights=np.ones(len(y)),
        family=model._distribution,
        link=model._link,
        groups=model._groups,
        lambda2=1.0,
        tol=1e-10,
        convergence="deviance",
        weight_semantics="prior",
        _published=True,
    )
    assert result.converged
    return linear_predictor(model._dm, result, None)


def group(model):
    return next(g for g in model._groups if g.feature_name == "band")


def test_an_ordered_term_that_waits_has_the_tag():
    """Its curve's columns carry it, without rows; a special level's column is free."""
    X, y = book(SPECIALS)
    point = sg.change_point()
    model = design(X, y, ordered(turn(point), specials=SPECIALS))
    blocks = [g for g in model._groups if g.feature_name == "band"]
    assert [g.monotone_engine for g in blocks] == ["qp", None]
    assert [g.constraints for g in blocks] == [None, None]
    rows = rows_at(model._specs, model._groups, model._dm.group_matrices, {point: "A"})
    assert list(rows) == [model._groups.index(blocks[0])]
    X, y = book()
    capped = design(X, y, ordered(turn(point) & C.cap(0.7, 1.4)))
    typed = design(X, y, ordered(C.cap(0.7, 1.4)))
    assert group(capped).monotone_engine == "qp"
    np.testing.assert_array_equal(group(capped).constraints.A, group(typed).constraints.A)


@pytest.mark.parametrize("method", ["fit", "fit_reml", "fit_reml at a fixed smoothing"])
def test_a_fitted_ordered_term_keeps_the_tag(method):
    """REML fits without the term's rows, and puts its tag back with them."""
    X, y = book(SPECIALS)
    policy = sg.LambdaPolicy.fixed(1.0) if "fixed" in method else None
    basis = sg.Spline(
        kind="ps", n_knots=5, constraint=turn(sg.change_point()), lambda_policy=policy
    )
    term = sg.OrderedCategorical(order=ORDER, basis=basis, specials=SPECIALS)
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=[sg.term("band", term)])
    getattr(model, method.split()[0])(X, y)
    assert [g.monotone_engine for g in model._groups] == ["qp", None]


@pytest.mark.parametrize("lambda1", [0.1, None])
def test_a_waiting_ordered_term_is_refused_where_a_ruled_one_is(lambda1):
    X, y = book()
    model = sg.SuperGLM(
        family="poisson",
        selection_penalty=lambda1 or 0.0,
        terms=[sg.term("band", ordered(turn(sg.change_point())))],
    )
    if lambda1 is None:
        with pytest.raises(ValueError, match="fit_ncv does not support monotone"):
            model.fit_ncv(X, y)
    else:
        with pytest.raises(NotImplementedError, match="not supported with selection_penalty > 0"):
            model.fit(X, y)


def test_a_basis_that_takes_no_rule_takes_none_that_waits():
    X, y = book()
    basis = sg.Spline(kind="cr", n_knots=5, select=True, constraint=turn(sg.change_point()))
    with pytest.raises(NotImplementedError, match="not supported with select=True"):
        design(X, y, sg.OrderedCategorical(order=ORDER, basis=basis))


def test_refusals_read_in_levels():
    X, y = book()
    point = sg.change_point()
    rules = C.decreasing.below("B") & C.increasing.above(point)
    spec = design(X, y, ordered(rules))._specs["band"]
    found = combinations(spec)
    assert [p[point] for p in found.placeable] == ["B", "G", "D", "F", "E"]
    assert (
        "both apply from level 'A' to level 'B'"
        in dict((p[point], why) for p, why in found.left_out)["A"]
    )
    with pytest.raises(
        ValueError,
        match=r"^feature 'band': change_point\(within=\('C', 'A'\)\) leaves 0 positions to "
        r"search; widen within=, or name the level; 'C' could not be placed: decreasing\.below",
    ):
        design(
            X,
            y,
            ordered(
                C.decreasing.below("B") & C.increasing.above(sg.change_point(within=("C", "A")))
            ),
        )


def test_a_stretch_is_counted_in_levels():
    X, y = book()
    a, b = sg.change_point(), sg.change_point()
    knee = design(X, y, ordered(C.decreasing.below(a) & C.flat.above(a)))._specs["band"]
    assert stretch(knee, a)({a: "G"}) == 3  # G, D, F, E
    middle = C.decreasing.below(a) & C.flat.within(a, b) & C.increasing.above(b)
    both = design(X, y, ordered(middle))._specs["band"]
    assert stretch(both, a)({a: "A", b: "D"}) == 3
    assert stretch(both, b)({a: "A", b: "D"}) == 3


def test_a_level_stretch_names_the_levels_it_holds():
    """Between the inner spline's knots a level stretch holds on whole knot spans."""
    X, y = book()
    point = sg.change_point()
    spec = design(X, y, ordered(C.decreasing.below(point) & C.flat.above(point)))._specs["band"]
    widened = {
        at[point]: change_point_rows(spec, at).widened for at in combinations(spec).placeable
    }
    said = [found[0].said for found in widened.values() if found]
    assert said and all(f"flat.above({level!r})" in said for level, w in widened.items() if w)
    assert all("the levels" in found[0].held for found in widened.values() if found)


# What a user reads of a fitted ordered term: every position is a level.


def fitted_model(X, y, term, method="fit"):
    model = sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=1.0,
        terms=[sg.term("band", term), sg.s("z", kind="ps", n_knots=5)],
    )
    return getattr(model, method)(X, y)


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_planted_turn_on_levels_reads_in_labels(method):
    X, y = book()
    point = sg.change_point()
    model = fitted_model(X, y, ordered(turn(point)), method)
    found = model.change_point(point)
    assert found.position == "B" and found.about_as_well == ("B",)
    assert found.candidates == tuple(ORDER)
    assert found.rules == "decreasing.below('B') & increasing.above('B')"
    text = " ".join(str(model.summary()).split())
    assert "mono=decreasing.below('B') & increasing.above('B') (qp, " in text
    assert (
        "Change point on band: 'B', the position that fits best of the 8 searched, from 'H' to 'E'. "
        "Positions that fit about as well (within 3.84): 'B'. Standard errors"
    ) in text
    frame = found.to_frame()
    assert list(frame["position"]) == list(found.candidates)
    assert list(frame["position"][frame["about_as_well"]]) == ["B"]


def test_labels_survive_the_payload_and_a_reload():
    X, y = book()
    point = sg.change_point(within=("C", "D"))
    model = fitted_model(X, y, ordered(turn(point)))
    loaded = pickle.loads(pickle.dumps(model))
    (payload,) = json.loads(
        json.dumps(loaded.summary().to_dict()["change_points"], allow_nan=False)
    )
    assert payload["within"] == ["C", "D"] and payload["position"] == payload["label"] == "B"
    assert [p["label"] for p in payload["positions"]] == ["C", "A", "B", "G", "D"]
    spec = loaded._specs["band"]
    assert [p["place"] for p in payload["positions"]] == [
        spec._level_to_value[level] for level in ("C", "A", "B", "G", "D")
    ]
    assert loaded.change_point(point).position == "B"
    assert str(loaded.summary()) == str(model.summary())


def test_numeric_labels_are_read_in_the_declared_order():
    """``order=[3, 1, 4, 2, 5]``, rising throughout: 3 is the lowest level."""
    rng = np.random.default_rng(0)
    order = [3, 1, 4, 2, 5]
    place = rng.integers(0, 5, 2000)
    X = pd.DataFrame({"band": np.array(order)[place], "z": rng.normal(size=2000)})
    y = rng.poisson(np.exp(0.15 * place)).astype(float)
    point = sg.change_point()
    basis = sg.Spline(kind="ps", n_knots=3, constraint=turn(point))
    model = fitted_model(X, y, sg.OrderedCategorical(order=order, basis=basis))
    found = model.change_point(point)
    assert found.position == 3 and found.at_end == "lowest" and found.range_end
    assert (
        "The data put the change point at the end of the range (3), so the curve rises throughout."
    ) in found.sentences
    assert "of the 5 searched, from 3 to 5." in found.sentences[0]
    json.dumps(found.to_dict(), allow_nan=False)


def test_a_knee_on_levels_says_the_levels_it_holds_level():
    X, y = book()
    point = sg.change_point(within=("C", "B"))
    rules = C.decreasing.below(point) & C.flat.above(point)
    found = fitted_model(X, y, ordered(rules)).change_point(point)
    wide = found.held_level
    assert wide is not None
    assert (
        f"The curve is held level on {wide.held}, more than flat.above({found.position!r}) says: "
        "the whole knot spans it touches."
    ) in found.sentences


@pytest.mark.parametrize("slope", [0.15, -0.15])
def test_a_level_stretch_asked_of_levels_in_a_straight_line_is_not_used(slope):
    """Whatever the smoothing, it would take the input's effect away: here it is chosen by REML.

    With ``within=`` keeping the last level out, the smoothing is chosen with the shortest
    stretch in place.
    """
    place = np.random.default_rng(0).integers(0, 8, 3000)
    X = pd.DataFrame({"band": np.array(ORDER)[place], "z": np.zeros(3000)})
    y = np.random.default_rng(1).poisson(np.exp(slope * place - 0.5)).astype(float)

    def fit(point):
        moves = C.increasing if slope > 0 else C.decreasing
        rules = moves.below(point) & C.flat.above(point)
        model = sg.SuperGLM(
            family="poisson", selection_penalty=0.0, terms=[sg.term("band", ordered(rules))]
        ).fit_reml(X, y)
        steps = np.diff(np.log(model.predict(pd.DataFrame({"band": ORDER, "z": 0.0}))))
        return model.change_point(point), np.sign(slope) * steps

    found, steps = fit(sg.change_point())
    assert found.position == "E" and found.no_stretch
    assert "No level stretch is used: the shortest on offer, above 'F', costs " in " ".join(
        found.sentences
    )
    assert steps.sum() > 0.9 and steps.min() > 0.05
    inside, steps = fit(sg.change_point(within=("C", "D")))
    assert inside.position == "D" and not inside.no_stretch and inside.cost > 3.84
    assert steps[:5].sum() > 0.6
    np.testing.assert_allclose(steps[5:], 0.0, atol=1e-9)


@pytest.mark.parametrize("display", ["collapsed", "expanded"])
def test_a_plot_marks_a_level_where_its_curve_has_it(display):
    """A group of levels is at its own place on the curve, whichever labels the axis shows."""
    X, y = book()
    grouping = collapse_levels(X["band"], groups={"low": ["A", "B"]}, order=ORDER)
    point = sg.change_point()
    model = fitted_model(X, y, ordered(turn(point), grouping=grouping))
    found = model.change_point(point)
    assert found.position == "low"
    figure = model.plot("band", grouped_level_display=display)
    lines = {line.get_label(): line for line in figure.axes[0].get_lines()}
    place = model._specs["band"]._level_to_value["low"]
    assert set(lines["Change point"].get_xdata()) == {place}
    assert place in lines["Fits about as well"].get_xdata()
    page = model.plot(engine="plotly")
    assert any(t.name == "Change point" and tuple(t.x) == (place, place) for t in page.data)


@pytest.mark.parametrize("labels", ["dates", "intervals"])
def test_a_level_that_is_no_number_or_text_can_end_a_stretch(labels):
    rng = np.random.default_rng(1)
    order = {
        "dates": list(pd.date_range("2020-01-01", periods=6)),
        "intervals": [pd.Interval(i, i + 1) for i in range(6)],
    }[labels]
    place = rng.integers(0, 6, 1500)
    X = pd.DataFrame({"band": pd.Series([order[i] for i in place]), "z": rng.normal(size=1500)})
    y = rng.poisson(np.exp(0.2 * np.abs(place - 2.5) - 0.5)).astype(float)
    point = sg.change_point(within=(order[1], order[4]))
    basis = sg.Spline(kind="cr", n_knots=3, constraint=turn(point))
    model = fitted_model(X, y, sg.OrderedCategorical(order=order, basis=basis))
    found = model.change_point(point)
    assert found.position in order[1:-1] and list(found.candidates) == order[1:5]
    assert found.to_dict()["within"] == [str(order[1]), str(order[4])]
    assert f"decreasing.below({found.position!r})" in found.rules
    json.dumps(model.summary().to_dict()["change_points"], allow_nan=False)
    typed = sg.Spline(kind="cr", n_knots=3, constraint=turn(found.position))
    typed = fitted_model(X, y, sg.OrderedCategorical(order=order, basis=typed))
    np.testing.assert_allclose(typed.predict(X), model.predict(X), rtol=1e-6)
