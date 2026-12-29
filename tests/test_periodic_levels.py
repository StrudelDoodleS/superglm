"""Regression tests for ``OrderedCategorical`` with a closed ``Spline(period=...)`` basis."""

import ast
import functools
import pickle
import re

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import (
    Constraint,
    OrderedCategorical,
    Spline,
    Structure,
    SuperGLM,
    change_point,
    collapse_levels,
)
from superglm.features._spline_ranges import PolynomialRange
from tests.test_periodic_readers import _rows
from tests.test_periodic_spline import _book, _months, _predict, _said
from tests.test_periodic_spline import _fit as _fit_numbers
from tests.test_rating_table_prediction_equivalence import _predict_from_payload

C = Constraint.fit
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _term(order=MONTHS, *, values=None, grouping=None, specials=None, **settings):
    return OrderedCategorical(
        order=order if values is None else None,
        values=values,
        basis=Spline(**{"period": 12} | settings),
        grouping=grouping,
        specials=specials,
    )


def _fit(term, levels=MONTHS, *, effect=None, rows=400, **model):
    """Fit ``term`` on the month book (``rows=None`` matches ``_months()``), or on ``effect`` counts."""
    X, claims, offset = _book(rows)
    place = (X["month"].to_numpy(dtype=int) - 1) % len(levels)
    X = pd.DataFrame({"x": pd.Series(levels, dtype=object)[place].to_numpy()})
    if effect is not None:
        claims = np.random.default_rng(3).poisson(np.exp(offset + np.asarray(effect)[place]))
        claims = claims.astype(float)
    model = SuperGLM(family="poisson", features={"x": term}, **model)
    return model.fit_reml(X, claims, offset=offset), X


def _season(peak):
    """Return 12 monthly log-effects peaking ``peak`` months after January with 1.2 peak-to-trough range."""
    return 0.6 * np.cos(2 * np.pi * (np.arange(12) - peak) / 12)


def _logs(model, levels=MONTHS):
    return np.log(model.predict(pd.DataFrame({"x": pd.Series(levels, dtype=object)})))


def _order_in(refusal):
    """Parse the suggested ``order=[...]`` list from a join-crossing refusal message."""
    return ast.literal_eval(re.search(r"order=(\[.*?\])", str(refusal.value))[1])


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("levels", [MONTHS, list(range(1, 13))], ids=["names", "numbers"])
def test_months_as_levels_are_the_curve_of_the_numbers(levels, discrete):
    """Months as ordered levels match numeric months in predictions and rating tables and refuse out-of-set values."""
    model, X = _fit(_term(levels), levels, rows=None, discrete=discrete)
    rows, claims, offset = _book()
    np.testing.assert_allclose(
        model.predict(X), _predict(_months(discrete), rows["month"]), rtol=1e-9
    )
    expected = model.predict(X, offset=offset)
    for kind in ("binned", "ppform"):
        payload = model.rating_table_payload(X, claims, offset=offset, continuous_kind=kind)
        assert len(payload.main_effects[0].table) == 12
        rated = _predict_from_payload(
            payload, X, per_unit_offsets={"Offset Multiplier": np.exp(offset)}
        )
        np.testing.assert_allclose(rated, expected, rtol=1e-12)
    for level in (0, 13, 99):
        with pytest.raises(ValueError, match=str(level)):
            model.predict(pd.DataFrame({"x": pd.Series([level], dtype=object)}))


@pytest.mark.parametrize("discrete", [False, True])
def test_a_crossing_by_name_is_the_crossing_of_the_numbers(discrete):
    """Interactions with named closed months match numeric months (tensor interactions stay unbinned for levels)."""
    X, claims, offset, _ = _rows(350)
    method, penalty = ("fit_reml", {}) if discrete else ("fit", {"spline_penalty": 1.0})
    named = X.assign(month=np.array(MONTHS)[X["month"].to_numpy(dtype=int) - 1])
    predicted = []
    for rows, month in ((X, sg.s("month", period=12)), (named, sg.term("month", _term()))):
        region, age = sg.cat("region"), sg.s("age")
        crossed = [sg.interaction(month, region)]
        crossed += [] if discrete else [sg.interaction(age, month)]
        terms = [month, region, age, *crossed]
        model = SuperGLM(family="poisson", terms=terms, discrete=discrete, **penalty)
        predicted.append(getattr(model, method)(rows, claims, offset=offset).predict(rows))
    np.testing.assert_allclose(*predicted, rtol=1e-9)


def test_weekdays_and_the_code_written_from_them_say_nothing():
    fitted = []
    assert not _said(lambda: fitted.append(_fit(_term(DAYS, period=7), DAYS)))
    ((model, X),) = fitted
    assert len(model.result.beta) == 6  # 7 free weekday values less the centred intercept
    _, claims, offset = _book(len(X))
    run = {"X": X, "y": claims, "sample_weight": None, "offset": offset}
    assert not _said(lambda: exec(model.to_python(), run))
    np.testing.assert_allclose(run["model"].predict(X), model.predict(X), rtol=1e-9)


# -- Level placement -----------------------------------------------------------------


@functools.cache
def _base_month_logs():
    return _logs(_fit(_term())[0])


@pytest.mark.parametrize("cut", [3, 10])
def test_the_curve_does_not_depend_on_where_the_levels_are_cut(cut):
    """Cutting the circle with ``boundary=`` or rotating ``order=`` leaves fitted month effects unchanged."""
    expected = _base_month_logs()
    for term in (_term(boundary=(cut, cut + 12)), _term([*MONTHS[cut:], *MONTHS[:cut]])):
        fitted = []
        assert not _said(lambda t=term, out=fitted: out.append(_fit(t)[0]))
        np.testing.assert_allclose(_logs(fitted[0]), expected, atol=1e-6)
        assert term._ordered_levels == [*MONTHS[cut:], *MONTHS[:cut]]


def test_values_beyond_the_circle_are_read_round_it_and_said_at_the_declaration():
    values = {month: 12.0 + i for i, month in enumerate(MONTHS, 1)}
    terms = []
    (said,) = _said(lambda: terms.append(_term(values=values)))
    assert "12 of 12 levels" in said and "13 as 1 (1 level)" in said
    assert not _said(lambda: terms.append(_term(values=values, extrapolation="wrap")))
    expected = _base_month_logs()
    for term in terms:
        np.testing.assert_allclose(_logs(_fit(term)[0]), expected, atol=1e-9)
    with pytest.raises(ValueError, match="outside training range"):
        _fit(_term(values=values, extrapolation="error"))
    assert not _said(
        lambda: _term(values={month: i for i, month in enumerate(["Dec", *MONTHS[:11]])})
    )
    (said,) = _said(lambda: _term(period=365))
    assert "the levels cover 11 of the 365" in said


@pytest.mark.parametrize(
    "settings, one, other",
    [
        ({"period": 6}, "Jan", "Jul"),
        ({"period": 11}, "Jan", "Dec"),
        ({"values": {"a": 0, "b": 5, "c": 12}}, "a", "c"),
    ],
)
def test_two_levels_at_one_place_are_refused(settings, one, other):
    with pytest.raises(ValueError, match="one place") as refused:
        _term(**settings)
    assert repr(one) in str(refused.value) and repr(other) in str(refused.value)


def test_a_freed_level_keeps_its_place():
    """Holding out a special level leaves other months at their calendar positions whether listed first or last."""
    term = _term(specials=["Aug"])
    places = term._level_to_value
    assert (places["Jul"], places["Sep"], places["Dec"]) == (7.0, 9.0, 12.0)
    for order in ([*MONTHS, "Unknown"], ["Unknown", *MONTHS]):
        terms = []
        assert not _said(lambda o=order: terms.append(_term(o, specials=["Unknown"])))
        assert terms[0]._level_to_value == {m: float(i) for i, m in enumerate(MONTHS, 1)}


WEEK = [0.0, 0.1, 0.15, 0.1, 0.2, 0.5, 0.6]


@pytest.mark.parametrize(
    "rule", [None, C.flat.below("Wed"), C.flat.above("Fri"), C.increasing.within("Mon", "Wed")]
)
def test_weekdays_counted_from_0_keep_their_order(rule):
    """Zero-based weekdays keep Monday first rather than wrapping it behind Sunday, matching ``order=``."""
    logs = []
    for declared in ({"values": {day: i for i, day in enumerate(DAYS)}}, {"order": DAYS}):
        term = _term(**declared, period=7, constraint=rule)
        assert term._ordered_levels == DAYS
        logs.append(_logs(_fit(term, DAYS, effect=WEEK)[0], DAYS))
    np.testing.assert_allclose(*logs, atol=1e-9)


def test_the_call_for_too_many_knots_is_of_a_closed_curve():
    """Warning for excess ``n_knots`` gives a closed ``Spline(period=...)`` call that runs without warning."""
    (told,) = _said(lambda: _term(n_knots=20))
    call, again = re.search(r"basis=(Spline\(.*?\)) instead", told)[1], []
    assert not _said(lambda: again.append(OrderedCategorical(order=MONTHS, basis=eval(call))))
    assert (again[0]._spline.period, again[0]._spline.n_knots) == (12, 11)


def test_a_knot_by_name_at_the_join_is_refused():
    assert not _said(lambda: _fit(_term(knots=["Mar", "Jun", "Sep"])))
    with pytest.raises(ValueError, match="strictly inside"):
        _fit(_term(knots=["Mar", "Dec"]))


# -- Rules by name -------------------------------------------------------------------


def _level(logs, held):
    held = [MONTHS.index(month) for month in held]
    np.testing.assert_allclose(logs[held], logs[held[0]], atol=1e-9)
    others = np.delete(logs, held)
    assert np.min(np.abs(others - logs[held[0]])) > 1e-4


WINTER = ["Nov", "Dec", "Jan", "Feb"]


@pytest.mark.parametrize(
    "rule",
    [
        C.flat.within("Nov", "Feb"),
        C.flat.within("Nov", "Dec") & C.flat.within("Jan", "Feb"),
        C.flat.above("Nov") & C.flat.below("Feb"),
    ],
    ids=["one stretch", "two halves", "two open halves"],
)
def test_a_flat_winter_by_name_is_refused_with_the_order_that_holds_it(rule):
    with pytest.raises(ValueError, match="reaches or crosses the join") as refused:
        _term(constraint=rule)
    assert repr(WINTER) in str(refused.value)
    assert "with Constraint.fit.flat.within('Nov', 'Feb')" in str(refused.value)
    held = _term(_order_in(refused), constraint=C.flat.within("Nov", "Feb"))
    _level(_logs(_fit(held)[0]), WINTER)


@pytest.mark.parametrize("last", ["Mar", change_point(within=("Dec", "Mar"))], ids=["Mar", "found"])
def test_a_rise_across_the_join_by_name_is_refused_with_the_order_that_holds_it(last):
    rise = C.increasing.within("Oct", last)
    with pytest.raises(ValueError, match="reaches or crosses the join") as refused:
        _term(constraint=rise)
    assert "['Oct', 'Nov', 'Dec', 'Jan', 'Feb', 'Mar']" in str(refused.value)
    order = _order_in(refused)
    logs = _logs(_fit(_term(order, constraint=rise))[0], order)
    steps = np.diff(logs)[order.index("Oct") : order.index("Mar")]
    assert len(steps) == 5 and steps[: 5 if last == "Mar" else 2].min() > -1e-9


def test_a_range_by_name_at_the_join_is_refused_with_the_order_that_holds_it():
    """A named polynomial range ending at December (the join) is refused with a rotated ``order=`` that fits."""
    autumn = [PolynomialRange("Oct", "Dec", 0)]
    with pytest.raises(ValueError, match="reaches or crosses the join") as refused:
        _term(polynomial_ranges=autumn)
    held = _term(_order_in(refused), polynomial_ranges=autumn)
    _level(_logs(_fit(held)[0]), ["Oct", "Nov", "Dec"])


def test_a_range_by_number_at_the_join_is_refused_with_the_boundary_that_holds_it():
    """A numeric polynomial range at the join suggests shifting ``boundary=`` rather than rotating ``order=``."""
    with pytest.raises(ValueError, match="reaches or crosses the join") as refused:
        _term(polynomial_ranges=[PolynomialRange(10, 12, 0)])
    held = re.search(r"write (.*) with (.*)$", str(refused.value)).groups()
    term = eval(f"_term({', '.join(held)})")
    _level(_logs(_fit(term)[0]), ["Oct", "Nov", "Dec"])


def test_a_place_found_by_name_leaves_the_other_side_of_the_join_alone():
    """One-sided named stretches and change points stop at the first or last level without spilling across the join."""
    early, peak = change_point(within=("Feb", "May")), change_point()
    logs = _logs(_fit(_term(constraint=C.flat.below(early)), effect=_season(peak=2), rows=None)[0])
    assert logs[0] == pytest.approx(logs[1], abs=1e-9) and logs[0] - logs[11] > 0.1
    one_peak = C.increasing.below(peak) & C.decreasing.above(peak)
    found = _logs(_fit(_term(constraint=one_peak), effect=_season(peak=6), rows=None)[0])
    top = MONTHS[int(np.argmax(found))]
    named = C.increasing.below(top) & C.decreasing.above(top)
    typed = _logs(_fit(_term(constraint=named), effect=_season(peak=6), rows=None)[0])
    np.testing.assert_allclose(found, typed, atol=1e-6)
    assert found[11] - found[0] > 0.01


def test_levels_that_do_not_fill_a_turn_are_refused_with_the_boundary_that_holds_them():
    season, rule = MONTHS[:9], C.flat.within("Sep", "Jan")
    with pytest.raises(ValueError, match="reaches or crosses the join") as refused:
        _term(season, constraint=rule)
    assert "['Sep', 'Jan']" in str(refused.value)
    cut = eval(f"dict({re.search(r'write (.*) in the basis with', str(refused.value))[1]})")
    terms = []
    assert not _said(lambda: terms.append(_term(season, **cut, constraint=rule)))
    (term,) = terms
    effect = [0.0, 0.2, 0.4, 0.6, 0.6, 0.5, 0.4, 0.2, 0.3]
    logs = _logs(_fit(term, season, effect=effect, rows=800)[0], season)
    assert logs[8] == pytest.approx(logs[0], abs=1e-9)
    assert np.ptp(logs) > 0.3


def test_a_stretch_that_leaves_a_closed_curve_no_room_is_refused():
    """Named rules leaving too few knots to return to the start are refused instead of silently flattening the curve."""
    _fit(_term(constraint=C.flat.within("Jan", "Sep")))
    short = [C.flat.within("Jan", "Oct"), C.flat.within("Jan", "Dec"), C.flat.above("Jan")]
    for rule in (*short, C.increasing.within("Jan", "Dec")):
        with pytest.raises(ValueError, match="only a flat curve.*shorten a stretch"):
            _fit(_term(constraint=rule))


JANUARY_FIRST = {"Winter": ["Dec", "Jan", "Feb"]}


@pytest.mark.parametrize("discrete", [False, True])
def test_a_group_across_the_join_is_one_level_at_its_own_place(discrete):
    """Grouping December, January, and February places them at January and matches starting the list in July."""
    listed = [*MONTHS[6:], *MONTHS[:6]]
    logs = []
    for order in (MONTHS, listed):
        term = _term(order, grouping=collapse_levels(order, groups=JANUARY_FIRST))
        logs.append(_logs(_fit(term, discrete=discrete)[0]))
    _level(logs[0], ["Dec", "Jan", "Feb"])
    np.testing.assert_allclose(*logs, atol=1e-6)


@pytest.mark.parametrize("rule", [C.flat.within("Jan", "Mar"), C.flat.below("Mar")])
def test_january_to_march_flat_leaves_december_alone(rule):
    model, _ = _fit(_term(constraint=rule))
    _level(_logs(model), ["Jan", "Feb", "Mar"])


def test_a_flat_stretch_that_reaches_the_join_says_that_december_is_held():
    """A widened flat stretch that reaches the join names December (or 12) among the held levels."""
    fitted = []
    said = _said(
        lambda: fitted.append(_fit(_term(n_knots=5, constraint=C.flat.within("Jan", "Mar")))[0])
    )
    (told,) = [text for text in said if "holds" in text]
    named = ast.literal_eval(re.search(r"the levels (\[.*?\])", told)[1])
    assert set(named) == {"Dec", "Jan", "Feb", "Mar", "Apr"}
    _level(_logs(fitted[0]), named)
    by_number = Spline(period=12, n_knots=5, constraint=C.flat.within(1, 3))
    (told,) = [text for text in _said(lambda: _fit_numbers(by_number)) if "holds" in text]
    assert re.search(r"\[0, 4\][^,]*\b12\b", told)


# -- Step limits ---------------------------------------------------------------------


def _steps(logs):
    return np.diff(np.append(logs, logs[0]))


FIRST_DAYS = dict(zip(MONTHS, pd.date_range("2026-01-01", periods=12, freq="MS").dayofyear))


@pytest.mark.parametrize(
    "declared",
    [
        {},
        {"grouping": collapse_levels(MONTHS, groups={"a": ["Jan", "Feb"], "b": ["Nov", "Dec"]})},
        {"values": FIRST_DAYS, "period": 366},
    ],
    ids=["months", "a group on each side", "days of the year"],
)
def test_a_step_limit_holds_from_december_to_january(declared):
    season = _season(peak=2.5)
    free = _steps(_logs(_fit(_term(**declared), effect=season, rows=800)[0]))
    assert free[-1] > 0.15  # Steepest unconstrained step lies across December to January.
    held = _steps(
        _logs(_fit(_term(**declared, constraint=C.max_step(0.05)), effect=season, rows=800)[0])
    )
    assert held.min() > np.log(0.95) - 1e-9 and held.max() < np.log(1.05) + 1e-9
    assert held[-1] > np.log(1.05) - 1e-6


def test_a_step_limit_on_a_stretch_leaves_december_to_january_free():
    eleven = C.max_step(0.05).within("Jan", "Dec")
    part = _steps(_logs(_fit(_term(constraint=eleven), effect=_season(peak=2.5))[0]))
    assert part[:-1].max() < np.log(1.05) + 1e-9 < part[-1]


def test_a_step_limit_does_not_hold_from_friday_to_monday():
    """A step limit skips the weekend gap from Friday to Monday but enforces Sunday to Monday on a full week."""
    rise, limit = [0.0, 0.1, 0.2, 0.3, 0.4], C.max_step(0.02)
    term = _term(DAYS[:5], period=7, constraint=limit)
    steps = _steps(_logs(_fit(term, DAYS[:5], effect=rise)[0], DAYS[:5]))
    assert steps[:-1].max() < np.log(1.02) + 1e-9 and steps[-1] < 2 * np.log(0.98)
    whole = _term(DAYS, period=7, constraint=limit)
    steps = _steps(_logs(_fit(whole, DAYS, effect=[*rise, 0.5, 0.6])[0], DAYS))
    assert np.log(0.98) - 1e-9 < steps.min() and steps.max() < np.log(1.02) + 1e-9


@pytest.mark.parametrize("beside", ["region", "age"])
def test_a_crossings_step_limit_holds_from_december_to_january(beside):
    X, claims, offset, _ = _rows()
    month_num = X["month"].to_numpy()
    X = X.assign(month=np.array(MONTHS)[month_num.astype(int) - 1])
    turn = 0.5 * np.sin(2 * np.pi * month_num / 12) * (X["age"] > 45)
    claims = np.random.default_rng(4).poisson(np.exp(offset + turn + 0.5)).astype(float)
    X = X.assign(region=np.where(X["age"] > 45, "South", "North"))
    other = sg.s("age") if beside == "age" else sg.cat("region", base="North")
    month = sg.term("month", _term())
    crossed = sg.interaction(month, other, constraint=C.max_step(0.02))
    model = SuperGLM(family="poisson", terms=[month, other, crossed])
    model.fit_reml(X, claims, offset=offset)
    if beside == "region":  # Interaction contribution in South up to an additive constant.
        rows = pd.DataFrame({"month": MONTHS * 2, "region": ["South"] * 12 + ["North"] * 12})
        table = -np.diff(np.log(model.predict(rows)).reshape(2, 12), axis=0)
    else:
        table = np.log(np.atleast_2d(model.reconstruct_feature(crossed.name)["relativity"]))
        table = table if table.shape[1] == 12 else table.T
    steps = np.diff(table[:, [*range(12), 0]], axis=1)
    assert np.log(0.98) - 1e-9 < steps.min() and steps.max() < np.log(1.02) + 1e-9
    assert max(np.abs(steps[:, -1])) > 0.019


# -- Copies --------------------------------------------------------------------------


def _again(model, X):
    _, claims, offset = _book(len(X))
    run = {"X": X, "y": claims, "sample_weight": None, "offset": offset}
    exec(model.to_python(), run)
    return run["model"]


def _pickled(model, X):
    return pickle.loads(pickle.dumps(model))


def _cloned(model, X):
    _, claims, offset = _book(len(X))
    return model.clone_unfitted().fit_reml(X, claims, offset=offset)


SUMMER = collapse_levels(MONTHS, groups={"Summer": ["Jun", "Jul"]})
# Base term settings and extra structure-file additions tested across round-trips.
DECLARED = {
    "order": ({"order": [*MONTHS[9:], *MONTHS[:9]], "constraint": C.max_step(0.2)}, {}),
    "a cut elsewhere": ({"boundary": (3, 15), "n_knots": 6}, {}),
    "values": ({"values": {m: i / 2 for i, m in enumerate(MONTHS, 1)}, "period": 6}, {}),
    "a freed level": ({"constraint": C.flat.within("Sep", "Oct")}, {"specials": ["Aug"]}),
    "a group": ({}, {"grouping": SUMMER}),
    "a group across the join": ({}, {"grouping": collapse_levels(MONTHS, groups=JANUARY_FIRST)}),
}


@functools.cache
def _declared(how):
    declared, added = DECLARED[how]
    return _fit(_term(**declared, **added))


@pytest.mark.parametrize("how", ["order", "values", "a freed level", "a group across the join"])
def test_a_structure_file_gives_the_same_curve(how):
    model, X = _declared(how)
    _, claims, offset = _book(len(X))
    plain = SuperGLM(family="poisson", features={"x": _term(**DECLARED[how][0])})
    again = Structure.from_model(model).apply(plain).fit_reml(X, claims, offset=offset)
    assert again._specs["x"]._level_to_value == model._specs["x"]._level_to_value
    np.testing.assert_allclose(again.predict(X), model.predict(X), rtol=1e-9)


COPIED = {_again: "to_python", _cloned: "clone", _pickled: "pickle"}


# Include "values" in pickle checks: only it has fractional positions that pickling could round.
@pytest.mark.parametrize(
    "how, copied",
    [
        *((how, _again) for how in DECLARED),
        *((how, _cloned) for how in ("order", "a freed level", "a group across the join")),
        *(
            (how, _pickled)
            for how in ("order", "values", "a freed level", "a group across the join")
        ),
    ],
    ids=lambda v: v if isinstance(v, str) else COPIED[v],
)
def test_a_copy_of_a_term_by_name_is_the_same_curve(how, copied):
    model, X = _declared(how)
    again = copied(model, X)
    assert again._specs["x"]._level_to_value == model._specs["x"]._level_to_value
    np.testing.assert_allclose(again.predict(X), model.predict(X), rtol=1e-9)
