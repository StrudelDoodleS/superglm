"""A cap against a given curve: ``C.cap(0.9, 1.1, against=last_years_model)``."""

import copy
import functools
import pickle
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import LinearConstraint, minimize

import superglm as sg
from superglm.diagnostics.separation import SeparationWarning
from superglm.editor import edit
from superglm.editor.lss.rules import _on_overdispersion
from superglm.editor.payloads import session_payload

C = sg.Constraint.fit
EPS = 1e-9


def _ages(seed, log_relativity, n=4000):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.uniform(17, 90, n)})
    return X, rng.poisson(np.exp(log_relativity(X["age"].to_numpy()) - 0.5)).astype(float)


@functools.cache
def _this_year():
    return _ages(2, lambda a: 1.25 * np.exp(-(a - 17) / 9) + 0.1 * np.sin(a / 6))


@functools.cache
def _last_year():
    X, y = _ages(1, lambda a: 0.9 * np.exp(-(a - 17) / 12) + 0.5 / (1 + np.exp(-(a - 72) / 5)))
    return sg.SuperGLM(family="poisson", terms=[sg.s("age", k=14)]).fit_reml(X, y)


def _fit(constraint, *, kind="cr", method="fit", discrete=False, data=None):
    X, y = data or _this_year()
    term = sg.s("age", kind=kind, k=12, constraint=constraint)
    return getattr(sg.SuperGLM(family="poisson", terms=[term], discrete=discrete), method)(X, y)


def _over(new, given, X, at=None):
    """The fitted relativity over the given one, each from its own average on ``X``."""
    at = np.linspace(X["age"].min(), X["age"].max(), 4001) if at is None else at
    here, rows = (pd.DataFrame({"age": ages}) for ages in (np.asarray(at), X["age"]))
    logs = [np.log(read(here)) - np.mean(np.log(read(rows))) for read in (new.predict, given)]
    return np.exp(logs[0] - logs[1])


def _inside(ratio, lo, hi):
    assert ratio.min() >= lo * (1 - EPS) and ratio.max() <= hi * (1 + EPS)


@pytest.mark.parametrize(
    "kind, method, discrete",
    [("cr", "fit", False), ("cr", "fit_reml", 1), ("ps", "fit_reml", 1), ("bs", "fit_reml", False)],
)
def test_a_spline_stays_within_ten_percent_of_last_years(kind, method, discrete):
    X, old = _this_year()[0], _last_year()
    free = _over(_fit(None, kind=kind, method=method, discrete=bool(discrete)), old.predict, X)
    assert free.min() < 0.89 and free.max() > 1.2
    cap = C.cap(0.9, 1.1, against=old)
    model = _fit(cap, kind=kind, method=method, discrete=bool(discrete))
    held = _over(model, old.predict, X)
    assert model.result.converged
    _inside(held, 0.9, 1.1)
    assert held.min() < 0.91 and held.max() > 1.09


def test_the_printed_relativity_is_held_from_the_average_of_the_rows_that_count():
    X, y = _this_year()
    weight = (X["age"].to_numpy() < 60).astype(float)
    term = sg.s("age", k=12, constraint=C.cap(0.9, 1.1, against=_last_year()))
    model = sg.SuperGLM(family="poisson", terms=[term]).fit(X, y, sample_weight=weight)
    printed = model.term_inference("age", with_se=False)
    last = np.log(_last_year().predict(pd.DataFrame({"age": printed.x})))
    centre = np.log(_last_year().predict(X))[weight > 0].mean()
    ratio = printed.relativity / np.exp(last - centre)
    _inside(ratio, 0.9, 1.1)


def test_a_table_of_bands_is_held_on_both_sides_of_a_step_and_at_the_first_age():
    """Ages are whole, so the band up to 17 holds the youngest alone."""
    edges, values = [0, 17, 30, 60, 100], np.array([1.5, 1.3, 1.15, 1.05])
    bands = pd.Series(values, index=pd.IntervalIndex.from_breaks(edges))
    X = np.floor(_this_year()[0])
    y = np.random.default_rng(5).poisson(0.6, len(X)).astype(float)
    model = _fit(C.cap(0.8, 1.25, against=bands), data=(X, y))
    given = lambda rows: values[np.searchsorted(edges[1:-1], rows["age"])]  # noqa: E731
    ratio = _over(model, given, X, [17, 17.001, 30, 30.001, 60, 60.001, 89])
    assert np.min(ratio) == pytest.approx(0.8)
    assert np.max(ratio) <= 1.25


def test_a_table_of_numbers_is_joined_on_the_log_scale():
    at, values = [17, 30, 60, 90], np.array([2.0, 1.2, 1.0, 1.3])
    X = _this_year()[0]
    model = _fit(C.cap(0.85, 1.15, against=dict(zip(at, values, strict=True))))
    ratio = _over(model, lambda rows: np.exp(np.interp(rows["age"], at, np.log(values))), X)
    _inside(ratio, 0.85, 1.15)
    assert ratio.max() > 1.1


def test_it_joins_with_a_turn_the_fit_finds():
    X, y = _ages(2, lambda a: 1.25 * np.exp(-(a - 17) / 9) + 0.1 * np.sin(a / 6), n=1800)
    turn = sg.change_point()
    rules = C.decreasing.below(turn) & C.increasing.above(turn)
    model = _fit(rules & C.cap(0.9, 1.1, against=_last_year()), method="fit_reml", data=(X, y))
    ratio = _over(model, _last_year().predict, X)
    _inside(ratio, 0.9, 1.1)
    at = np.linspace(X["age"].min(), X["age"].max(), 2001)
    slope = np.diff(np.log(model.predict(pd.DataFrame({"age": at}))))
    found = model.change_point(turn).position
    assert slope[at[1:] <= found].max() <= EPS and slope[at[:-1] >= found].min() >= -EPS


@pytest.mark.parametrize("given", ["a model", "bands"])
def test_it_joins_with_a_jump_where_the_given_curve_has_one(given):
    """No curve without a jump is near one that jumps by a half at 30."""
    last = _ages(3, lambda a: 0.4 * (a < 30))
    this = _ages(4, lambda a: 0.4 * (a < 30) + 0.2 * np.sin(a / 6))
    if given == "a model":
        against = sg.SuperGLM(family="poisson", terms=[sg.s("age", k=6).jump(at=30)])
        read = against.fit_reml(*last).predict
    else:
        edges = pd.IntervalIndex.from_breaks([0, 30, 100], closed="left")
        against = pd.Series([1.5, 1.0], index=edges)
        read = lambda rows: np.where(rows["age"] < 30, 1.5, 1.0)  # noqa: E731
    term = sg.s("age", k=12, constraint=C.cap(0.9, 1.1, against=against)).jump(at=30)
    model = sg.SuperGLM(family="poisson", terms=[term]).fit_reml(*this)
    ages = this[0]["age"]
    ratio = _over(
        model, read, this[0], [*np.linspace(ages.min(), ages.max(), 4001), np.nextafter(30, 0), 30]
    )
    _inside(ratio, 0.9, 1.1)
    assert ratio.max() > 1.09


def test_it_holds_on_both_sides_of_the_edges_of_last_years_bands():
    """A relativity cap against a step-function (degree-0) model would be breached just below its knots."""
    age = np.repeat(np.arange(21.0), 60)
    X, claim = pd.DataFrame({"age": age}), np.arange(len(age)) % 60 < np.where(age < 7, 15, 18)
    bands = sg.term("age", sg.Spline(kind="ps", degree=0, m=1, knots=[7.0, 14.0]))
    old = sg.SuperGLM(family="poisson", terms=[bands], spline_penalty=0.0).fit(X, claim * 1.0)
    rate = np.exp(-1.25 - 0.5 * np.cos((age - 6) * 0.48))
    this = X, np.random.default_rng(0).poisson(rate).astype(float)
    _inside(_over(_fit(C.cap(0.9, 1.1, against=old), data=this), old.predict, X), 0.9, 1.1)


@pytest.mark.parametrize("engine, method", [("GLM", "fit_reml"), ("LSS", "fit_reml")])
def test_it_joins_with_a_jump_the_fit_finds(engine, method):
    """A relativity cap that requires a searched jump to become feasible would be refused before the change-point search runs."""
    (X0, y0), (X1, y1) = (_ages(seed, lambda a: 0.4 * (a < 40), n=1800) for seed in (3, 4))
    last, this = (np.floor(X0), y0), (np.floor(X1), y1)
    old = sg.SuperGLM(family="poisson", terms=[sg.s("age", k=6).jump(at=40)]).fit(*last)

    def fit(**within):
        place = sg.change_point(**within)
        terms = [sg.s("age", k=6, constraint=C.cap(0.9, 1.1, against=old)).jump(at=place)]
        if engine == "GLM":
            model = sg.SuperGLM(family="poisson", terms=terms)
        else:
            model = sg.SuperLSS(sg.PoissonLS(), mean=terms)
        return getattr(model, method)(*this).change_point(place).position

    assert fit(within=(35, 45)) == 40
    with pytest.raises(ValueError, match="nothing meets cap"):
        fit(within=(60, 70))


def test_what_no_curve_meets_is_refused_and_says_by_how_much():
    step = lambda r: pd.Series([1, r], index=pd.IntervalIndex.from_breaks([0, 40, 100]))  # noqa: E731
    # The widest step a curve can follow is 1.1 / 0.9.
    assert _fit(C.cap(0.9, 1.1, against=step(1.22))).result.converged
    for method in ("fit", "fit_reml"):
        with pytest.raises(ValueError, match=r"nothing meets cap\(0.9, 1.1, against=table\)"
                           r"\. The closest misses by 5.1%"):  # fmt: skip
            _fit(C.cap(0.9, 1.1, against=step(1.35)), method=method)
    with pytest.raises(ValueError, match="nothing meets increasing & cap"):
        _fit(C.increasing & C.cap(0.9, 1.1, against=_last_year()))
    # Levels with no rows this year are read at C, the nearest with some.
    X, y = _areas(2, EFFECTS)
    kept, old = X["area"].isin(list("CDE")), dict(zip("ABCDE", (2, 2, 1, 1, 1), strict=True))
    with pytest.raises(ValueError, match="nothing meets cap"):
        _ordered(C.cap(0.9, 1.1, against=old), base="C", data=(X[kept], y[kept]))


def test_a_cap_other_knots_cannot_meet_is_met_on_last_years():
    """Refusing a narrow cap on different knots advises matching knots and boundary.

    If this fails, a curve with fewer knots than the comparator omits the knot-matching
    advice or still misses the cap when given the comparator's ``knot_summary()`` knots.
    """
    old, (X, y) = _last_year(), _this_year()

    def fit(**knots):
        term = sg.s("age", constraint=C.cap(0.999, 1.001, against=old), **knots)
        return sg.SuperGLM(family="poisson", terms=[term]).fit(X, y)

    with pytest.raises(ValueError, match="nothing meets cap.* same knots= and boundary= in both"):
        fit(k=6)
    own = old.knot_summary()["age"]
    model = fit(knots=own["interior_knots"], boundary=own["boundary"])
    _inside(_over(model, old.predict, X), 0.999, 1.001)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("what", ["a factor", "another rule"])
def test_the_knots_are_not_blamed_where_they_cannot_help(what):
    """Unmeetable caps on a factor or a combined rule do not blame knots, which cannot help."""
    rng = np.random.default_rng(5)
    X = pd.DataFrame(
        {
            "region": rng.choice(["North", "South", "West"], 2000),
            "age": rng.integers(18, 80, 2000).astype(float),
        }
    )
    move = X["region"].map({"North": 0.0, "South": 0.5, "West": -0.3}) + 0.4 * np.sin(X["age"] / 9)
    y = rng.poisson(np.exp(move - 1.0)).astype(float)
    knots = {"knots": np.linspace(24, 74, 6), "boundary": (18.0, 79.0)}
    region, age = sg.cat("region", base="North"), sg.s("age", **knots)
    cap = C.cap(0.95, 1.05, against=sg.SuperGLM(family="poisson", terms=[region, age]).fit(X, y))
    if what == "a factor":
        rest = sg.collapse_levels(X["region"], groups={"rest": ["South", "West"]})
        region = sg.cat("region", base="North", grouping=rest, constraint=cap)
    else:
        age = sg.s("age", **knots, constraint=C.increasing & cap)
    with pytest.raises(ValueError, match="nothing meets") as refusal:
        sg.SuperGLM(family="poisson", terms=[region, age]).fit(X, y)
    assert "knots=" not in str(refusal.value)


# --- in every slice -----------------------------------------------------------------------------

AT = {"age": np.linspace(17, 90, 147), "power": np.linspace(1, 5, 21)}
AT |= {"area": list("ABC"), "band": list("pqrs")}


@functools.cache
def _year(phase, n=1200):
    """Counts whose curve along age differs by area, power and band, and moves with ``phase``."""
    rng = np.random.default_rng(phase)
    X = pd.DataFrame({"age": rng.integers(17, 91, n), "power": rng.integers(10, 51, n) / 10})
    X = X.assign(area=rng.choice(AT["area"], n), band=rng.choice(AT["band"], n))
    by = X["area"].map({"A": 0, "B": 0.6, "C": -0.3}) + 0.5 * np.cos(X["power"])
    by += X["band"].map({"p": 0, "q": 0.5, "r": -0.4, "s": 0.2})
    return X, rng.poisson(np.exp(by * np.sin(X["age"] / 12 + phase) - 0.5)).astype(float)


def _term(name, cap=None, k=8, base="A"):
    if name == "area":
        return sg.cat("area", base=base, constraint=cap)
    if name in ("age", "power"):
        return sg.s(name, k=k, constraint=cap)
    basis = sg.Spline(kind="cr", k=4, constraint=cap)
    return sg.term("band", sg.OrderedCategorical(order=AT["band"], basis=basis, base="p"))


def _crossed(own, other, cap=None, part=False, **shape):
    """Two terms and their interaction, or with ``part`` a jump at 40 and parts of both crossed."""
    own, across = _term(own, cap, **shape), _term(other, **shape)
    if not part:
        return [own, across, sg.interaction(own, across)]
    own = own.jump(at=40)
    crossed = sg.interaction(own.below(60), across.below(4) if other == "power" else across)
    return [own, across, crossed]


def _counts(terms, data, method="fit_reml", **options):
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms, **options)
    return getattr(model, method)(*data)


def _slices(new, old, own, other):
    """Predictions along ``own`` over last year's, from its average or first level, by ``other``."""

    def over(values):
        n, at = len(values), AT[other]
        rows = pd.DataFrame({own: np.tile(values, len(at)), other: np.repeat(at, n)})
        return (np.log(new.predict(rows)) - np.log(old.predict(rows))).reshape(-1, n)

    start = _year(2)[0]["age"] if own == "age" else AT[own][:1]
    return np.exp(over(AT[own]) - over(start).mean(axis=1, keepdims=True))


@functools.cache
def _old_crossed(own, other, part=False, last=3, k=10, base="B"):
    if (own, other, part, last) == ("area", "age", False, 3):  # Same terms as age by area.
        return _old_crossed("age", "area", part, last)
    return _counts(_crossed(own, other, part=part, k=k, base=base)[:last], _year(1))


def _held_in_every_slice(own, other, *, method="fit_reml", discrete=True, last=3, part=False):
    """Last year on other knots and another base level; ``last`` is how many of its terms."""
    old = _old_crossed(own, other, part, last)
    cap = C.cap(0.9, 1.1, against=old)
    plain, held = (
        _slices(_counts(terms, _year(2), method, discrete=discrete), old, own, other)
        for terms in (_crossed(own, other, rule, part) for rule in (cap, cap.with_interactions))
    )
    assert plain.min() < 0.85 and plain.max() > 1.15
    _inside(held, 0.9, 1.1)
    assert held.min() < 0.91 and held.max() > 1.09


@pytest.mark.parametrize(
    "other, last, method, discrete",
    [
        ("area", 3, "fit", False),
        ("area", 2, "fit_reml", 1),
        ("power", 3, "fit_reml", False),
        ("band", 3, "fit_reml", 1),
    ],
)
def test_every_slice_stays_within_ten_percent_of_last_years(other, last, method, discrete):
    _held_in_every_slice("age", other, method=method, discrete=bool(discrete), last=last)


@pytest.mark.parametrize(
    "own, other, part",
    [("age", "power", True), ("area", "age", False), ("band", "age", False)],
)
def test_it_does_across_a_jump_and_a_stretch_and_for_levels(own, other, part):
    _held_in_every_slice(own, other, method="fit", discrete=False, part=part)


@pytest.mark.parametrize("other", ["area", "power"])
def test_a_fit_within_a_thousandth_of_the_same_model(other):
    old = _counts(_crossed("age", other, base="B"), _year(2), method="fit")
    cap = C.cap(0.999, 1.001, against=old).with_interactions
    model = _counts(_crossed("age", other, cap), _year(2), method="fit")
    _inside(_slices(model, old, "age", other), 0.999, 1.001)


@functools.cache
def _old_held_slice():
    X, y = _year(1, n=2000)
    y = np.where((X["area"] == "B") & (X["age"] > 32), 0.0, y)
    return _counts(_crossed("age", "area"), (X, y)), X, y


def test_a_slice_with_no_responses_past_an_age_stays_near_last_years():
    """Its curve would be held flat there, and last year's is not flat."""
    (X, y), old = _year(2), _old_crossed("age", "area", False, 3, 8, "A")
    cap = C.cap(0.95, 1.05, against=old).with_interactions
    y = np.where((X["area"] == "B") & (X["age"] > 60), 0.0, y)
    held = _slices(_counts(_crossed("age", "area", cap), (X, y)), old, "age", "area")
    _inside(held, 0.95, 1.05)


@pytest.mark.parametrize("reaches", [False, True])
def test_a_slice_follows_last_years_that_was_held_flat_past_its_last_claim(reaches):
    """A narrow relativity cap against a comparator curve held flat past a level's data support would be refused instead of holding that slice flat."""
    old, _, _ = _old_held_slice()
    this = _year(2)
    cap = C.cap(0.97, 1.03, against=old)
    age, area, by_area = _crossed("age", "area", cap.with_interactions if reaches else None)
    if not reaches:
        by_area = sg.interaction(age, area, constraint=cap)
    held = np.log(_slices(_counts([age, area, by_area], this), old, "age", "area"))
    # A cap on the interaction holds each area's curve less A's.
    _inside(np.exp(held if reaches else held[1:] - held[0]), 0.97, 1.03)


@pytest.mark.pins_behaviour
def test_a_jump_in_both_years_keeps_a_slice_free_where_the_cap_can_be_met():
    """Pins that a shared jump counts toward cap feasibility so a level's curve stays free when the cap can be met without holding it flat."""
    X, _ = _year(2)
    step = np.exp(-1.0 + 0.8 * (X["age"] < 40) + 0.3 * np.sin(X["age"] / 15) * (X["area"] == "B"))
    then, now = (np.random.default_rng(seed).poisson(step).astype(float) for seed in (5, 6))
    then = np.where((X["area"] == "B") & (X["age"] > 32), 0.0, then)

    def fit(y, cap=None):
        age, area = sg.s("age", k=8, constraint=cap).jump(at=40), sg.cat("area", base="A")
        return _counts([age, area, sg.interaction(age, area)], (X, y), "fit")

    old = fit(then)
    held = _slices(fit(now, C.cap(0.8, 1.2, against=old).with_interactions), old, "age", "area")
    _inside(held, 0.8, 1.2)
    # Last year's B less A is level past 32, so B less A follows it exactly only where held.
    assert np.ptp(np.log(held[1] / held[0])[-20:]) > 1e-3


@pytest.mark.pins_behaviour
def test_two_interactions_of_last_year_with_one_factor_are_compared_together():
    """Pins that a reaching cap against a comparator with two stretch interactions on the same factor compares them together and fits cleanly."""
    data, area = _year(1, n=6000), sg.cat("area", base="A")

    def fit(parts, cap=None):
        age = sg.s("age", k=8, constraint=cap)
        crossed = [sg.interaction(part(age), area, name=name) for name, part in parts.items()]
        return _counts([age, area, *crossed], data, "fit")

    old = fit({"young": lambda age: age.below(35), "old": lambda age: age.above(65)})
    cap = C.cap(0.6, 1.4, against=old).with_interactions
    _inside(_slices(fit({"all": lambda age: age}, cap), old, "age", "area"), 0.6, 1.4)


@pytest.mark.parametrize("capped", [False, True])
def test_a_held_slice_does_not_depend_on_which_row_comes_first(capped):
    """A missing covariate value in a held interaction slice would fail with a length mismatch or change predictions depending on row order."""
    old, X, y = _old_held_slice()
    cap = C.cap(0.97, 1.03, against=old) if capped else None
    X, y = _year(2, n=2000) if capped else (X, y)
    X = X.assign(age=X["age"].astype(float).where(np.arange(len(X)) % 500 != 499))
    age, area = sg.s("age", k=8, missing="average"), sg.cat("area", base="A")
    rates = []
    for first in "AB":
        rows = np.argsort(X["area"].to_numpy() != first, kind="stable")
        data = X.iloc[rows].reset_index(drop=True), y[rows]
        model = _counts([age, area, sg.interaction(age, area, constraint=cap)], data, "fit")
        assert model._interaction_specs["age:area"]._level_clip
        rates.append(model.predict(X))
    np.testing.assert_allclose(*rates, rtol=1e-8)


@pytest.mark.parametrize("by_region", [False, True])
def test_a_jump_at_the_last_value_is_read_from_its_own_side(by_region):
    """Keep a cap against last year's model on its own side of a jump at the top of the scale.

    Without this, a curve capped within 5% of last year's prices either breaches the cap at the
    top value (by 42% when the cap reaches regions) or is wrongly refused when it does not.
    """
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {"ncd": np.repeat(np.arange(10.0), 120), "region": rng.choice(["A", "B"], 1200)}
    )
    rate = 0.3 * np.exp(-0.05 * X.ncd - 0.3 * (X.ncd == 9.0))
    then, now = (rng.poisson(rate).astype(float) for _ in range(2))

    def fit(y, rule=None):
        line = sg.s("ncd", kind="bs", degree=1, m=1, knots=[3.0, 6.0], constraint=rule).jump(at=9)
        region = sg.cat("region", base="A")
        terms = [line, region, sg.interaction(line, region)] if by_region else [line]
        model = sg.SuperGLM(
            family="poisson", terms=terms, selection_penalty=0.0, spline_penalty=0.0
        )
        return model.fit(X, y)

    last = fit(then)
    cap = C.cap(0.95, 1.05, against=last)
    model = fit(now, cap.with_interactions if by_region else cap)

    # In each region the values 0 to 9, then the price just below 9.
    ncd, top = np.append(np.arange(10.0), np.nextafter(9.0, 0.0)), np.eye(11)[9]
    line = np.column_stack([np.interp(ncd, [0, 3, 6, 9], hat) for hat in np.eye(4)])
    own = np.kron(np.eye(2) if by_region else np.ones((2, 1)), line)
    columns = np.column_stack([own, np.tile(top, 2)])
    cells = pd.DataFrame({"region": np.repeat(["A", "B"], 11), "ncd": np.tile(ncd, 2)})
    at = 11 * (X.region == "B") + X.ncd.astype(int)
    rows, claims = np.bincount(at, minlength=22), np.bincount(at, now, minlength=22)
    from_average = np.kron(np.eye(2), np.eye(11) - np.append(np.full(10, 0.1), 0.0))
    old = from_average @ np.log(last.predict(cells))

    def loss(eta):
        return rows @ np.exp(eta) - claims @ eta

    best = minimize(
        lambda beta: loss(columns @ beta),
        np.append(np.full(own.shape[1], -1.2), 0.0),
        jac=lambda beta: columns.T @ (rows * np.exp(columns @ beta) - claims),
        constraints=LinearConstraint(from_average @ columns, *(old + np.log([[0.95], [1.05]]))),
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    assert best.success
    ratio = np.exp(from_average @ np.log(model.predict(cells)) - old)
    _inside(ratio, 0.95, 1.05)
    assert ratio.max() > 1.0499
    assert 2 * loss(np.log(model.predict(cells))) == pytest.approx(2 * best.fun, abs=1e-3)


def test_what_every_slice_refuses():
    X, y = _year(1)
    some = X["area"] != "C"
    smooth = [_term("age"), sg.interaction(sg.FactorSmooth("age", group="area"))]
    old = _old_crossed("age", "area", False, 3, 8, "A")
    lacking = _counts(_crossed("age", "area"), (X[some], y[some]))
    for against, pairs, message in [
        (old, lambda a, b, c: [(a, b), (a, c)], "drop 'age:area' or 'age:power', or drop"),
        (old, lambda a, b, c: [(a, c)], "interaction of 'age' and 'area', and this one has none"),
        (old, lambda a, b, c: [(a.below(60), b)], "nothing meets cap.*closest misses by"),
        (lacking, lambda a, b, c: [(a, b)], r"no estimate of it for \['C'\] of 'area'"),
        (_counts(smooth, (X, y)), lambda a, b, c: [(a, b)], "'age' crossed alike in both models"),
    ]:
        cap = C.cap(0.9, 1.1, against=against).with_interactions
        terms = _term("age", cap), _term("area"), _term("power")
        with pytest.raises(ValueError, match=message):
            _counts([*terms, *(sg.interaction(*pair) for pair in pairs(*terms))], _year(2))
    area, sex = sg.cat("area"), sg.cat("band")
    old = _counts([area, sex, sg.interaction(area, sex)], (X, y))
    area = sg.cat("area", constraint=C.cap(0.9, 1.1, against=old).with_interactions)
    with pytest.raises(ValueError, match="two factors crossed; give the cap to 'area' and to the"):
        _counts([area, sex, sg.interaction(area, sex)], _year(2))


def test_a_fit_is_not_refused_for_the_curve_of_a_level_that_is_gone():
    """Last year's own curve is that of its base level, B, which rises where the rule falls."""
    X, y = _year(1)
    up = np.where(X["area"] == "B", 1.0, -1.0) * (X["age"] - 45.0) / 30.0
    y = np.random.default_rng(1).poisson(np.exp(up)).astype(float)
    old, kept = _counts(_crossed("age", "area", base="B"), (X, y)), X["area"] != "B"
    cap = (C.decreasing & C.cap(0.8, 1.25, against=old)).with_interactions
    model = _counts(_crossed("age", "area", cap), (X[kept], y[kept]))
    assert model.result.converged


# --- levels -------------------------------------------------------------------------------------

EFFECTS = {"A": 0.0, "B": 0.1, "C": 0.6, "D": -0.4, "E": -0.3}


def _areas(seed, effects, n=2500):
    rng = np.random.default_rng(seed)
    area = rng.choice(list(effects), n).astype(object)
    eta = -0.5 + pd.Series(area).map(effects).to_numpy()
    return pd.DataFrame({"area": area}), rng.poisson(np.exp(eta)).astype(float)


def _levels(constraint, base="A", data=None, **kwargs):
    term = sg.cat("area", base=base, constraint=constraint, **kwargs)
    return sg.SuperGLM(family="poisson", terms=[term]).fit(*(data or _areas(2, EFFECTS)))


def _ordered(constraint, base="A", data=None, **kwargs):
    spline = sg.Spline(kind="cr", n_knots=3, constraint=constraint)
    term = sg.OrderedCategorical(order=list("ABCDE"), basis=spline, base=base, **kwargs)
    model = sg.SuperGLM(family="poisson", features={"area": term})
    return model.fit(*(data or _areas(2, EFFECTS)))


def _table(model):
    return model.relativities()["area"].set_index("level")["relativity"]


@functools.cache
def _last_years_areas():
    return _areas(1, EFFECTS | {"B": 0.5, "C": 0.2, "E": 0.1})


@pytest.mark.parametrize("fit", [_levels, _ordered])
def test_every_level_stays_near_last_years_whichever_base_it_had(fit):
    old = fit(None, base="C", data=_last_years_areas())
    for base in "AB":
        new = _table(fit(C.cap(0.95, 1.05, against=old), base=base))
        ratio = (new / new[base]) / (_table(old) / _table(old)[base])
        assert ratio.min() == pytest.approx(0.95) and ratio.max() == pytest.approx(1.05)


def test_a_group_of_levels_stays_near_each_of_them():
    old = {"A": 1.0, "B": 1.3, "C": 0.9, "D": 0.7, "E": 0.7}
    grouping = sg.collapse_levels(_areas(2, EFFECTS)[0]["area"], groups={"BC": ["B", "C"]})
    fitted = _table(_levels(C.cap(0.8, 1.25, against=old), grouping=grouping))
    assert fitted["BC"] == pytest.approx(0.9 * 1.25)


def test_numbers_as_levels_are_read_through_a_group():
    X, y = _areas(2, EFFECTS)
    X["area"] = X["area"].map(dict(zip("ABCDE", (1.0, 2.0, 3.0, 4.0, 5.0), strict=True)))
    grouping = sg.collapse_levels(X["area"], groups={"2+3": [2.0, 3.0]})
    old = {1: 1.0, 2: 1.3, 3: 0.9, 4: 0.7, 5: 0.7}
    cap = C.cap(0.8, 1.25, against=old)
    fitted = _table(_levels(cap, base="1.0", data=(X, y), grouping=grouping))
    assert fitted["2+3"] == pytest.approx(0.9 * 1.25)


def test_a_group_may_bear_the_name_of_another_groups_level():
    """Group "D" holds B and C, so last year's D says nothing about it."""
    old = {"A": 1.0, "B": 1.3, "C": 0.9, "D": 0.7, "E": 0.7}
    levels, tables = _areas(2, EFFECTS)[0]["area"], []
    for names in (("BC", "DE"), ("D", "E")):
        groups = dict(zip(names, (["B", "C"], ["D", "E"]), strict=True))
        cap = C.cap(0.8, 1.25, against=old)
        fitted = _levels(cap, grouping=sg.collapse_levels(levels, groups=groups))
        tables.append(_table(fitted)[["A", *names]].to_numpy())
    np.testing.assert_allclose(tables[1], tables[0], rtol=1e-9)


def test_a_group_of_new_levels_is_free_whatever_its_name():
    """Last year had neither B nor C, so nothing holds their group, even when named after its D."""
    levels, kept = _areas(2, EFFECTS)[0]["area"], {level: EFFECTS[level] for level in "ADE"}
    old, tables = _levels(None, data=_areas(1, kept)), []
    for names in (("BC", "DE"), ("D", "E")):
        groups = dict(zip(names, (["B", "C"], ["D", "E"]), strict=True))
        cap = C.cap(0.8, 1.25, against=old)
        with pytest.warns(UserWarning, match=rf"no relativity for \['{names[0]}'\]"):
            fitted = _levels(cap, grouping=sg.collapse_levels(levels, groups=groups))
        tables.append(_table(fitted)[["A", *names]].to_numpy())
    np.testing.assert_allclose(tables[1], tables[0], rtol=1e-9)


@pytest.mark.parametrize("silent", ["AB", "CD"])
def test_a_group_without_claims_last_year_holds_nothing_whatever_its_name(silent):
    """Both years merge alike, and last year's group without claims has no value to be near."""
    (X, y), tables = _last_years_areas(), []
    y = np.where(X["area"].isin(list(silent)), 0.0, y)
    for names in (("AB", "CD"), ("A", "B")):
        groups = dict(zip(names, (["A", "B"], ["C", "D"]), strict=True))
        grouping = sg.collapse_levels(X["area"], groups=groups)
        old = _levels(None, base="E", data=(X, y), grouping=grouping)
        with pytest.warns(UserWarning, match="no relativity for"):
            fitted = _levels(C.cap(0.8, 1.25, against=old), base="E", grouping=grouping)
        tables.append(_table(fitted)[[*names, "E"]].to_numpy())
    np.testing.assert_allclose(tables[1], tables[0], rtol=1e-9)


@pytest.mark.parametrize("fit", [_levels, _ordered])
def test_a_table_may_give_the_groups_by_their_new_names(fit):
    """The table has none of the old names that are no longer group names (C, D), so its "B" is
    the group of C and D."""
    levels, tables = _areas(2, EFFECTS)[0]["area"], []
    for names in (("AB", "CD"), ("A", "B")):
        groups = dict(zip(names, (["A", "B"], ["C", "D"]), strict=True))
        cap = C.cap(0.95, 1.05, against=dict(zip([*names, "E"], (1.0, 0.8, 1.1), strict=True)))
        grouping = sg.collapse_levels(levels, groups=groups)
        tables.append(_table(fit(cap, base=names[0], grouping=grouping))[[*names, "E"]].to_numpy())
    np.testing.assert_allclose(tables[1], tables[0], rtol=1e-9)
    assert tables[1][1] == pytest.approx(0.8 * 1.05) and tables[1][2] == pytest.approx(1.1 * 0.95)


def _by_area(kind, seed, groups, against=None, merged=False, areas="ABCDE"):
    """Fit Poisson claims on area by sex or age with areas grouped by ``groups``.

    When ``merged`` is true the column is pre-merged instead of using ``collapse_levels``;
    ``against`` caps the interaction (or the reaching area term) against a reference fit.
    """
    rng, of = (
        np.random.default_rng(seed),
        {area: name for name, own in groups.items() for area in own},
    )
    X = pd.DataFrame({"area": rng.choice(list(areas), 5000).astype(object)})
    X["sex"], X["age"] = rng.choice(["F", "M"], 5000), rng.uniform(20, 70, 5000)
    slope = X["area"].map(dict(A=0.0, B=0.5, C=0.4, D=-0.6, E=-0.5)).to_numpy(float) * (3 - seed)
    along = X["sex"].eq("M") if kind in ("factors", "area") else (X["age"] - 45) / 25
    y = rng.poisson(np.exp(slope * along.to_numpy(float) - 0.3)).astype(float)
    X, grouping = (X.assign(area=X["area"].map(of)), None) if merged else (X, groups)
    grouping = grouping and sg.collapse_levels(X["area"], groups=grouping)
    cap = None if against is None else C.cap(0.95, 1.05, against=against)
    own = {"area": cap, "area reaches": cap and cap.with_interactions}.get(kind)
    area = sg.cat("area", base=of["A"], grouping=grouping, constraint=own)
    other = sg.cat("sex", base="F") if kind in ("factors", "area") else sg.s("age", kind="cr", k=5)
    pair = sg.interaction(other, area, constraint=None if own else cap)
    return sg.SuperGLM(family="poisson", terms=[other, area, pair]).fit(X, y), X


@pytest.mark.parametrize("kind", ["factors", "spline", "area reaches"])
def test_an_interactions_cap_reads_merged_areas_by_the_areas_in_them(kind):
    """An interaction cap over identically merged areas must match pre-merging the column.

    Matching by group name instead of constituent areas would refuse fresh names or cap against
    the wrong reference levels.
    """
    parts, prices = (["A"], ["B", "C"], ["D", "E"]), []
    for last, this in (
        (("a", "p", "q"), None),
        (("A", "BC", "DE"), "ADB"),
        (("E", "A", "C"), "BEA"),
    ):
        merged, now = this is None, last if this is None else this
        old, _ = _by_area(kind, 1, dict(zip(last, parts)), merged=merged)
        new, X = _by_area(kind, 2, dict(zip(now, parts)), against=old, merged=merged)
        prices.append(new.predict(X))
    np.testing.assert_allclose(prices[1:], [prices[0]] * 2, rtol=1e-8)


@pytest.mark.parametrize("kind", ["factors", "spline", "area reaches"])
def test_an_interactions_cap_has_nothing_for_areas_that_differed_last_year(kind):
    """Merging areas that differed in the reference model must be refused under every group name.

    Reusing an old area's name must not silently cap the merged group against that unrelated area.
    """
    alone = {area: [area] for area in "ABCDE"}
    old, _ = _by_area(kind, 1, alone, merged=True)
    for names in (("a", "BC", "DE"), ("A", "D", "B")):
        with pytest.raises(ValueError, match="no relativity for|relativities missing|no estimate"):
            _by_area(kind, 2, dict(zip(names, (["A"], ["B", "C"], ["D", "E"]))), against=old)


@pytest.mark.parametrize("kind", ["factors", "area"])
def test_a_new_group_is_not_held_to_last_years_group_of_the_same_name(kind):
    """A new group reusing a reference group name for unseen areas must be left free with a warning.

    An ungrouped level bearing that name still matches the reference group without warning.
    """
    old, _ = _by_area("factors", 1, {"A": ["A"], "other": ["B", "C"], "D": ["D"]}, areas="ABCD")
    prices, alone = [], {area: [area] for area in "ABCD"}
    for name in ("other", "new"):
        with pytest.warns(UserWarning, match="which it leaves free"):
            new, X = _by_area(kind, 2, {**alone, name: ["E"]}, against=old)
        prices.append(new.predict(X))
    free, _ = _by_area(kind, 2, {**alone, "E": ["E"]})
    np.testing.assert_array_equal(*prices)
    if kind == "factors":
        its = X["area"].eq("E").to_numpy()
        np.testing.assert_allclose(prices[0][its], free.predict(X)[its], rtol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Held: nothing to say.
        _by_area(kind, 2, {**alone, "other": ["E"]}, against=old, merged=True)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("last", [1.0, 2.0])
@pytest.mark.parametrize("area_first", [True, False])
def test_a_merged_pair_is_held_to_the_value_its_areas_shared(area_first, last):
    """Control: pins that a merged-pair cap holds regardless of factor order or float64 rounding.

    B and C share the same reference relativity up to rounding, so their merged group is capped at
    1.05 times that value whichever factor the interaction names first.
    """
    X = pd.DataFrame(
        [(a, b) for a in "ABCD" for b in "PQ" for _ in range(60)], columns=["area", "type"]
    )
    y = np.repeat([1.0, 1.0, 1.0, 5.0, 1.0, 5.0, 1.0, 1.0], 60)
    merged = sg.collapse_levels(X["area"], groups={"A": ["A"], "B": ["B", "C"], "D": ["D"]})

    def fitted(y, grouping=None, cap=None):
        pair = sg.cat("area", base="A", grouping=grouping), sg.cat("type", base="P")
        crossed = sg.interaction(*(pair if area_first else pair[::-1]), constraint=cap)
        return sg.SuperGLM(family="poisson", terms=[*pair, crossed]).fit(X, y)

    old = fitted(np.where(y == 5.0, last, 1.0))
    price = fitted(y, merged, C.cap(0.95, 1.05, against=old)).predict(X)[::60]
    assert price[3] * price[0] / (price[1] * price[2]) == pytest.approx(1.05 * last, rel=1e-6)


def test_a_level_with_no_rows_last_year_is_free():
    spline = sg.Spline(kind="cr", n_knots=3)
    term = sg.OrderedCategorical(order=list("ABCDE"), specials=["F"], basis=spline, base="A")
    old = sg.SuperGLM(family="poisson", features={"area": term}).fit(*_last_years_areas())
    X, y = _areas(2, EFFECTS)
    X.loc[:60, "area"] = "F"
    with pytest.warns(UserWarning, match=r"no relativity for \['F'\]"):
        _levels(C.cap(0.9, 1.1, against=old), data=(X, y))


def test_a_new_level_is_free_and_the_fit_says_so_once():
    """A new level with no claims is unbounded, so it is still reported as separated."""
    X, y = _areas(2, EFFECTS)
    X.loc[:60, "area"], y[:61] = "F", 0.0
    old = _levels(None, data=_last_years_areas())
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = _levels(C.cap(0.95, 1.05, against=old), data=(X, y))
    free = [
        w for w in said if "has no relativity for ['F'], which it leaves free" in str(w.message)
    ]
    assert len(free) == 1 and any(w.category is SeparationWarning for w in said)
    assert np.isnan(pickle.loads(pickle.dumps(model)).term_inference("area").se_log_relativity[-1])
    assert _table(model)["B"] == pytest.approx(0.95 * _table(old)["B"])
    # What the claims did not determine is not held on to next year.
    with pytest.warns(UserWarning, match=r"no relativity for \['F'\]"):
        _levels(C.cap(0.95, 1.05, against=model), data=(X, y))


# --- the word -----------------------------------------------------------------------------------


def test_a_capped_level_with_no_claims_is_held_beside_a_free_one():
    X, y = _areas(2, EFFECTS)
    X, y = X.assign(x=np.linspace(0, 1, len(X))), np.where(X["area"] == "C", 0.0, y)
    cap = C.cap(0.9, 1.1, against={"A": 1.0, "C": 1.1})
    terms = [sg.cat("area", base="A", constraint=cap), sg.s("x", k=6)]
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms)
    with pytest.warns(UserWarning, match="no relativity for"), warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        model.fit_reml(X, y)
    assert _table(model)["C"] == pytest.approx(0.9 * 1.1)


def test_the_rule_keeps_what_it_read_and_not_the_model():
    """This year's ages run past last year's, whose curve is flat there."""
    X, y = _ages(3, lambda a: 0.02 * a, n=500)
    X, y = X[X["age"].between(25, 70)], y[X["age"].between(25, 70)]
    old = sg.SuperGLM(family="poisson", terms=[sg.s("age", k=8)]).fit(X, y)
    rule = C.cap(0.9, 1.1, against=old)
    assert repr(copy.deepcopy(rule)) == "Constraint.fit.cap(0.9, 1.1, against=SuperGLM)"
    assert len(pickle.dumps(rule)) < 10_000 < len(pickle.dumps(old))
    saved = pickle.loads(pickle.dumps(_fit(rule, data=(X, y))))
    assert "cap(0.9, 1.1, against=SuperGLM)" in str(saved.summary())
    ratio = _over(saved.fit(*_this_year()), old.predict, _this_year()[0])
    _inside(ratio, 0.9, 1.1)


def test_a_superlss_is_read_as_its_mean():
    X, y = _ages(3, lambda a: np.sin(a / 9))
    family = sg.GammaLS()
    old = sg.SuperLSS(family, family.mean(sg.s("age", k=10)), family.scale()).fit_reml(X, y + 0.5)
    ratio = _over(_fit(C.cap(0.9, 1.1, against=old)), old.predict, _this_year()[0])
    _inside(ratio, 0.9, 1.1)


# --- SuperLSS -----------------------------------------------------------------------------------


@functools.cache
def _claims(seed, shift, n=600):
    """Gamma rows whose mean and CV turn with age in opposite ways, and their counts."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.uniform(17, 90, n), "area": rng.choice(list("ABC"), n)})
    wave = np.sin((X["age"] + shift) / 12)
    cv = np.exp(-0.7 - 0.5 * wave)
    mean = np.exp(1 + 0.4 * wave + X["area"].map({"A": 0.0, "B": shift / 20, "C": 0.3}))
    return X, rng.gamma(cv**-2, mean * cv**2), np.where(X["age"] > 60, 3.0, 1.0)


def _lss(cap=None, *, method="fit_reml", shift=8, **kwargs):
    X, y, count = _claims(int(shift), shift)
    family = sg.GammaLS()
    age = sg.s("age", k=10, constraint=cap)
    mean = family.mean(age, sg.cat("area", base="A", constraint=cap))
    model = sg.SuperLSS(family, mean, family.scale(age), weight_semantics="frequency", **kwargs)
    if method == "fit_reml":
        return model.fit_reml(X, y, sample_weight=count)
    return model.fit(
        X, y, sample_weight=count, lambdas={"mean:age#wiggle": 1, "scale:age#wiggle": 1}
    )


@functools.cache
def _last_years_lss():
    return _lss(shift=0)


def _lss_over(new, parameter, area="A", old=None):
    """A parameter over last year's, each from its average over the rows as they count."""
    X, _, count = _claims(8, 8)
    at = np.linspace(X["age"].min(), X["age"].max(), 2001)
    rows = pd.DataFrame({"age": np.append(at, X["age"]), "area": area})
    new, old = (m.predict_link(rows)[parameter].to_numpy() for m in (new, old or _last_years_lss()))
    gap = new - old
    return np.exp(gap[:2001] - np.average(gap[2001:], weights=count))


@pytest.mark.parametrize(
    "method, discrete", [("fit_reml", False), ("fit_reml", True), ("fit", False)]
)
def test_superlss_holds_each_parameter_to_its_own_curve(method, discrete):
    old = _last_years_lss()
    model = _lss(C.cap(0.9, 1.1, against=old), method=method, discrete=discrete)
    assert model.result_.converged
    for parameter in ("mean", "scale"):
        held = _lss_over(model, parameter)
        _inside(held, 0.9, 1.1)
        assert held.min() < 0.91 and held.max() > 1.09
    area = [each.term_inference("mean", "area").multiplier for each in (model, old)]
    assert (area[0] / area[1]).max() == pytest.approx(1.1)


@pytest.mark.parametrize("method, discrete", [("fit_reml", True)])
def test_superlss_holds_every_slice_of_each_parameter(method, discrete):
    family, area = sg.GammaLS(), sg.cat("area", base="A")

    def fit(year, cap=None, **options):
        X, y, count = _claims(year, year)
        age = sg.s("age", k=10, constraint=cap)
        terms = [age, area, sg.interaction(age, area)]
        predictors = family.mean(*terms), family.scale(*terms)
        model = sg.SuperLSS(family, *predictors, weight_semantics="frequency", **options)
        return getattr(model, method)(X, y, sample_weight=count)

    old = fit(0)
    model = fit(8, C.cap(0.9, 1.1, against=old).with_interactions, discrete=discrete)
    assert model.result_.converged
    for parameter in ("mean", "scale"):
        held = np.array([_lss_over(model, parameter, level, old) for level in "ABC"])
        _inside(held, 0.9, 1.1)
        assert held.min() < 0.91 and held.max() > 1.09


def test_superlss_holds_the_cap_where_the_smoothing_chose_a_straight_line():
    """Four responses at each age, whose average is a line: no curve in them, whatever the rounding."""
    X = pd.DataFrame({"age": np.repeat(np.linspace(17, 90, 400), 4)})
    y = np.exp(0.01 * X["age"].to_numpy()) * np.tile([1.6, 0.4, 1.3, 0.7], 400)
    at = np.linspace(17, 90, 25)
    table = np.exp(0.35 * np.sin(at / 9))
    family, cap = sg.GammaLS(), C.cap(0.9, 1.1, against=dict(zip(at, table, strict=True)))
    free, model = (
        sg.SuperLSS(family, family.mean(sg.s("age", k=12, constraint=rule)), family.scale())
        for rule in (None, cap)
    )
    line = free.fit_reml(X, y).predict_link(pd.DataFrame({"age": at}))["mean"]
    assert np.ptp(np.diff(line)) < 1e-9
    assert model.fit_reml(X, y).result_.converged
    ratio = _over(model, lambda rows: np.exp(np.interp(rows["age"], at, np.log(table))), X)
    _inside(ratio, 0.9, 1.1)


def test_superlss_names_the_rule_and_the_editor_keeps_to_it():
    cap = C.cap(0.9, 1.1, against=_last_years_lss())
    model = _lss(cap)
    text = "cap(0.9, 1.1, against=SuperLSS)"
    assert f"The rule '{text}' on scale:age binds" in model.diagnose().render(detail="full")
    session = edit(model, train_data=(*_claims(8, 8), None))
    assert session_payload(session)["mean:age"]["rules"]["text"] == text
    curve = session.terms["mean:age"].edited_log_effect
    session.set_values("mean:age", np.arange(5), curve[:5] + 1.0)
    _inside(_lss_over(session.to_model(), "mean"), 0.9, 1.1)
    # Last year's curve turns over with the rule where the overdispersion, 1/theta, is drawn.
    assert _on_overdispersion(cap) == "cap(0.909, 1.11, against=SuperLSS)"


def test_superlss_refuses_rather_than_drops_the_cap():
    """A rule its own term's build refuses is otherwise dropped in SuperLSS."""
    X, y, _ = _claims(8, 8)
    family = sg.GammaLS()
    step = pd.Series([1, 1.35], index=pd.IntervalIndex.from_breaks([0, 40, 100]))
    old = sg.SuperGLM(family="gamma", link="log", terms=[sg.s("age")]).fit(X, y)
    cap = lambda against: sg.s("age", constraint=C.cap(0.9, 1.1, against=against))  # noqa: E731
    area = sg.cat("area", base="A", constraint=C.cap(0.9, 1.1, against={"B": 1, "C": 1}))
    for message, mean, scale in [
        (r"nothing meets cap\(0.9, 1.1, against=table\)\. The closest misses", cap(step), None),
        ("no curve for this term on the scale", None, cap(old)),
        ("relativity for the base level, 'A'", area, None),
    ]:
        terms = (family.mean(*[mean] * bool(mean)), family.scale(*[scale] * bool(scale)))
        with pytest.raises(ValueError, match=message):
            sg.SuperLSS(family, *terms).fit_reml(X, y)
    normal = sg.GaussianLS()
    with pytest.raises(ValueError, match="bounds that contain 0"):
        sg.SuperLSS(normal, normal.location(cap(step)), normal.scale()).fit_reml(X, y)


def test_what_against_refuses():
    rule = C.cap(0.9, 1.1, against={"B": 1.1, "C": 1.2})
    by_area = sg.SuperGLM(family="gaussian", terms=[sg.cat("area")]).fit(*_areas(2, EFFECTS))
    gaps = pd.Series([1, 2], index=pd.IntervalIndex.from_tuples([(0, 1), (2, 3)]))
    age, area = sg.s("age"), sg.cat("area")
    terms = [age, area, sg.interaction(age, area, constraint=rule)]
    crossed = sg.SuperGLM(family="gamma", link="log", terms=terms)
    terms = [age, area, sg.interaction(age, area)]
    last = sg.SuperGLM(family="gamma", link="log", terms=terms).fit(*_claims(8, 8)[:2])
    terms = [age, area, sg.interaction(age, area, constraint=C.cap(1, None, against=last))]
    above = sg.SuperGLM(family="gamma", link="log", terms=terms)
    for error, message, write in [
        (TypeError, "got 'last year'", lambda: C.cap(0.9, 1.1, against="last year")),
        (ValueError, "two or more", lambda: C.cap(0.9, 1.1, against={})),
        (ValueError, "above 0", lambda: _fit(C.cap(0.9, 1.1, against={1: 1.0, 2: 0.0}))),
        (ValueError, "that meet", lambda: C.cap(0.9, 1.1, against=gaps)),
        (RuntimeError, "Not fitted", lambda: C.cap(0.9, 1.1, against=sg.SuperGLM())),
        (ValueError, "a table does not say what the curve is", lambda: rule.with_interactions),
        (ValueError, "nothing to follow on the mean", lambda: crossed.fit(*_claims(8, 8)[:2])),
        (ValueError, "at most one cap", lambda: sg.interaction(age, area, constraint=rule & rule)),
        (
            ValueError,
            "only be what it is against",
            lambda: above.fit(*_claims(8, 8)[:2]),
        ),
        (ValueError, "has no curve for this term", lambda: _fit(rule)),
        (ValueError, "needs a relativity for the base level, 'A'", lambda: _levels(rule)),
        # A comparator on an additive link produces amounts rather than factors.
        (ValueError, "shows an amount added", lambda: _levels(C.cap(0.9, 1.1, against=by_area))),
    ]:
        with pytest.raises(error, match=re.escape(message)):
            write()
