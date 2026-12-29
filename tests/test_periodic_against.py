"""Regression tests for relativity caps on closed curves against prior models or tables."""

import functools
import re

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import Constraint, OrderedCategorical, Spline, SuperGLM
from tests.test_periodic_levels import MONTHS
from tests.test_periodic_spline import _book, _closes, _said

C = Constraint.fit
LOW, HIGH = 0.95, 1.05


@functools.cache
def _last_book():
    """Return prior-year synthetic rows with a shifted seasonal peak and a downward year-end drift."""
    X, _, offset = _book()
    season = 0.4 * np.cos(2 * np.pi * (X["month"] - 1.5) / 12) - 0.02 * X["month"]
    return X, np.random.default_rng(9).poisson(np.exp(offset + season)).astype(float), offset


_FIT_ROWS = 1000


def _fit(book, month, **model):
    X, claims, offset = book()
    X, claims, offset = X.iloc[:_FIT_ROWS], claims[:_FIT_ROWS], offset[:_FIT_ROWS]
    fitted = SuperGLM(family="poisson", features={"x": month}, **model)
    rows = X["month"].to_numpy()
    if isinstance(month, OrderedCategorical):
        rows = np.array(MONTHS)[rows.astype(int) - 1]
    return fitted.fit_reml(pd.DataFrame({"x": rows}), claims, offset=offset)


def _over(model, last, at):
    """Return ``model``'s relativity ratio over ``last``'s log curve, each centred on the training rows."""
    rows = _book()[0]["month"].to_numpy()[:_FIT_ROWS]

    def own(x):
        return np.log(model.predict(pd.DataFrame({"x": x})))

    return np.exp(own(at) - own(rows).mean() - last(at) + last(rows).mean())


def _held(ratio, binds=True):
    assert ratio.min() > LOW * (1 - 1e-6) and ratio.max() < HIGH * (1 + 1e-6)
    assert not binds or ratio.max() - ratio.min() > 0.09


def _round(curve, first=1.0, last=12.0, turn=12.0):
    """Return ``curve`` read once round the circle with a straight bridge from ``last`` to ``first``."""

    def read(x):
        at = first + np.mod(np.asarray(x) - first, turn)
        ends = np.interp(at, [last, first + turn], curve(np.array([last, first])))
        return np.where(at <= last, curve(np.minimum(at, last)), ends)

    return read


LAST = {
    "a curve with two ends": lambda: Spline(),
    "a closed curve": lambda: Spline(period=12),
    "a closed curve, cut at 3": lambda: Spline(period=12, boundary=(3, 15)),
}


@functools.cache
def _last(how):
    return _fit(_last_book, LAST[how]())


@pytest.mark.parametrize(
    "how, discrete",
    [
        ("a curve with two ends", False),
        ("a closed curve", False),
        ("a closed curve, cut at 3", False),
        ("a closed curve", True),
    ],
)
def test_a_cap_against_last_years_curve_holds_all_the_way_round(how, discrete):
    """A closed curve capped against last year's open or closed model stays within bounds everywhere without warning."""
    fitted, last = [], _last(how)
    cap = C.cap(LOW, HIGH, against=last)
    month = Spline(period=12, constraint=cap)
    assert not _said(lambda: fitted.append(_fit(_book, month, discrete=discrete)))
    _closes(fitted[0])
    curve = lambda x: np.log(last.predict(pd.DataFrame({"x": np.asarray(x, dtype=float)})))  # noqa: E731
    curve = _round(curve) if how == "a curve with two ends" else curve
    _held(_over(fitted[0], curve, np.linspace(0.0, 12.0, 2401)))


def test_a_cap_on_a_curve_with_two_ends_reads_last_years_circle_wherever_it_is_cut():
    """An open curve capped against a shifted closed model stays within bounds on months 1..12."""
    last = _last("a closed curve, cut at 3")
    model = _fit(_book, Spline(constraint=C.cap(LOW, HIGH, against=last)))
    at = np.linspace(1.0, 12.0, 221)
    _held(_over(model, lambda x: np.log(last.predict(pd.DataFrame({"x": x}))), at))


RELATIVITY = np.exp(0.4 * np.cos(2 * np.pi * (np.arange(1, 13) - 1.5) / 12) - 0.02 * np.arange(12))


def _bands(first, closed):
    return pd.IntervalIndex.from_breaks(np.arange(first, first + 13.0), closed=closed)


@pytest.mark.parametrize(
    "table, by",
    [
        (pd.Series(RELATIVITY, index=range(1, 13)), 0.1),
        (pd.Series(np.roll(RELATIVITY, 1), index=range(12)), 0.1),
        # A closed curve must satisfy both sides of each band step (38% across December to January).
        (pd.Series(RELATIVITY, index=_bands(0, "right")), 0.2),
        (pd.Series(RELATIVITY, index=_bands(1, "left")), 0.2),
    ],
    ids=["1 to 12", "0 to 11", "bands (0, 1] to (11, 12]", "bands [1, 2) to [12, 13)"],
)
def test_a_cap_against_last_years_table_holds_at_every_month(table, by):
    cap = C.cap(1 - by, 1 + by, against=table)
    model = _fit(_book, Spline(period=12, constraint=cap))
    months = np.arange(1.0, 13.0)
    ratio = _over(model, lambda x: np.log(RELATIVITY[np.asarray(x).astype(int) - 1]), months)
    assert ratio.min() > (1 - by) * (1 - 1e-6) and ratio.max() < (1 + by) * (1 + 1e-6)
    assert ratio.max() - ratio.min() > 1.2 * by


@pytest.mark.parametrize("cut", [0, 3, 6])
def test_a_cap_against_bands_takes_each_months_own(cut):
    """Capping against ``[1, 2)``..``[12, 13)`` bands reads December's own band regardless of where the circle is cut."""
    months = np.arange(1.0, 13.0)
    logs = -0.14 * np.sin(np.pi * months / 6)
    cap = C.cap(LOW, HIGH, against=pd.Series(np.exp(logs), index=_bands(1, "left")))
    turn = {"period": 12, "boundary": (cut, cut + 12), "extrapolation": "wrap"}
    model = _fit(_book, Spline(**turn, constraint=cap))
    _held(_over(model, lambda x: logs[np.asarray(x).astype(int) - 1], months))


def test_a_cap_by_name_holds_at_every_month():
    table = dict(zip(MONTHS, RELATIVITY, strict=True))
    cap = C.cap(LOW, HIGH, against=table)
    month = OrderedCategorical(order=MONTHS, basis=Spline(period=12, constraint=cap))
    model = _fit(_book, month)
    ratio = model.predict(pd.DataFrame({"x": MONTHS})) / RELATIVITY
    _held(ratio / ratio[MONTHS.index(model._specs["x"]._base_level)])


def _two_years():
    X, claims, offset = _last_book()
    X, claims, offset = X.iloc[:_FIT_ROWS], claims[:_FIT_ROWS], offset[:_FIT_ROWS]
    months = X["month"] + 12.0 * (np.arange(len(X)) % 2)
    return SuperGLM(family="poisson", features={"x": Spline()}).fit_reml(
        pd.DataFrame({"x": months}), claims, offset=offset
    )


@pytest.mark.parametrize(
    "against, spans",
    [
        (lambda: pd.Series(np.tile(RELATIVITY, 2), index=range(1, 25)), "1 to 24"),
        (_two_years, "1 to 24"),
        (
            lambda: pd.Series(
                [1.0, 1.1, 1.2], index=pd.IntervalIndex.from_breaks([-np.inf, 3, 6, np.inf])
            ),
            "-inf to inf",
        ),
    ],
    ids=["a table of 24 months", "a curve of 24 months", "bands with no outer edge"],
)
def test_a_comparator_longer_than_one_turn_is_refused_with_the_ways_out(against, spans):
    month = Spline(period=12, constraint=C.cap(LOW, HIGH, against=against()))
    with pytest.raises(ValueError, match=f"against {spans}, more than one turn") as refused:
        _fit(_book, month)
    assert "period=12" in str(refused.value) and "table of one turn" in str(refused.value)


def test_a_cap_no_closed_curve_meets_names_last_years_jump_and_the_way_out():
    """An infeasible cap against an open prior curve reports the join step and notes the closed curve cannot stay within the limits on those knots."""
    rng = np.random.default_rng(2)
    day = np.repeat(np.arange(1.0, 366.0), 4)
    X = pd.DataFrame({"x": day})
    claims = rng.poisson(np.exp(0.35 * day / 365)).astype(float)

    def fit(spec):
        return SuperGLM(family="poisson", features={"x": spec}).fit_reml(X, claims)

    last = fit(Spline())
    ends = last.predict(pd.DataFrame({"x": [365.0, 1.0]}))
    with pytest.raises(ValueError, match="nothing meets cap") as refused:
        fit(Spline(period=365, constraint=C.cap(LOW, HIGH, against=last)))
    change, last_end, first = re.search(
        r"changes by (.*)% from (.*) to (.*), across the join", str(refused.value)
    ).groups()
    assert (last_end, first) == ("365", "1")
    assert float(change) == pytest.approx(100 * (ends[1] / ends[0] - 1), rel=0.05)
    assert "a curve with period=365 runs through and cannot stay within the limits" in str(
        refused.value
    )
    again = fit(Spline(period=365))
    assert fit(Spline(period=365, constraint=C.cap(LOW, HIGH, against=again))).result.converged


# -- Interactions and companion circles ----------------------------------------------


@functools.cache
def _by_age(seed):
    """Return synthetic age-by-month-by-region rows whose prior-year drift exceeds a 25% join step."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "age": rng.integers(18, 81, 2500) * 1.0,
            "month": rng.integers(1, 13, 2500) * 1.0,
            "region": rng.choice(["N", "S"], 2500),
        }
    )
    season = 0.3 * np.cos(2 * np.pi * (X["month"] - 1) / 12)
    season = season - 0.055 * X["month"] + 0.36 if seed == 1 else season + 0.3
    share = np.where(X["region"] == "S", 1.0, 0.0) + np.tanh((X["age"] - 49) / 12)
    return X, rng.poisson(np.exp(0.5 + season * share)).astype(float)


def _crossed(seed, month, cap=None, beside="age", own=None):
    other = sg.s("age", k=8, constraint=cap) if beside == "age" else sg.cat("region")
    terms = [other, month, sg.interaction(other, month, constraint=own)]
    return SuperGLM(family="poisson", terms=terms).fit_reml(*_by_age(seed))


@functools.cache
def _crossed_last(beside, closed):
    month = sg.s("month", period=12) if closed else sg.s("month", k=8)
    return _crossed(1, month, beside=beside)


def test_a_cap_that_reaches_a_closed_month_reads_last_years_month_once_round():
    """An age cap reaching a closed month bridges last year's open month linearly from December to January."""
    last = _crossed_last("age", False)
    cap = C.cap(0.8, 1.25, against=last).with_interactions
    model = _crossed(2, sg.s("month", period=12, n_knots=5), cap)
    ages, rows = np.linspace(18.0, 80.0, 63), _by_age(2)[0]["age"].to_numpy()

    def slice_(of, month):
        logs = np.log(of.predict(pd.DataFrame({"age": np.append(ages, rows), "month": month})))
        return logs[: len(ages)] - logs[len(ages) :].mean()

    ratios = []
    for month in np.arange(0.25, 12.1, 0.25):
        share = 1.0 - month if month < 1 else 0.0  # Weight on December along the (12, 13) bridge.
        given = share * slice_(last, 12.0) + (1 - share) * slice_(last, max(month, 1.0))
        ratios.append(np.exp(slice_(model, month) - given))
    assert np.min(ratios) > 0.8 * (1 - 1e-6) and np.max(ratios) < 1.25 * (1 + 1e-6)
    assert np.max(ratios) - np.min(ratios) > 0.3


def test_a_closed_months_cap_that_reaches_a_crossing_reads_last_year_once_round():
    last = _crossed_last("region", False)
    cap = C.cap(0.8, 1.25, against=last).with_interactions
    model = _crossed(2, sg.s("month", period=12, constraint=cap), beside="region")
    at, rows = np.linspace(0.0, 12.0, 481), _by_age(2)[0]["month"].to_numpy()

    def ratio(region):
        """Return ``region``'s curve ratio over last year's, each centred on the training rows."""

        def curve(of):
            return lambda x: np.log(of.predict(pd.DataFrame({"month": x, "region": region})))

        now, before = curve(model), _round(curve(last))
        return np.exp(now(at) - now(rows).mean() - before(at) + before(rows).mean())

    ratios = [ratio("N"), ratio("S")]
    assert np.min(ratios) > 0.8 * (1 - 1e-6) and np.max(ratios) < 1.25 * (1 + 1e-6)
    assert np.max(ratios) - np.min(ratios) > 0.3


@pytest.mark.parametrize("closed", [False, True])
def test_a_crossings_own_cap_reads_last_years_crossing_once_round(closed):
    month = sg.s("month", period=12)
    last = _crossed_last("region", closed)
    model = _crossed(2, month, beside="region", own=C.cap(0.9, 1.1, against=last))
    at, rows = np.linspace(0.0, 12.0, 481), _by_age(2)[0]["month"].to_numpy()

    def table(of):
        """Return the centred log contrast of region S over N along the month axis."""

        def curve(x):
            both = [of.predict(pd.DataFrame({"month": x, "region": r})) for r in ("S", "N")]
            return np.log(both[0] / both[1])

        read = _round(curve) if of is last and not closed else curve
        return read(at) - read(rows).mean()

    ratio = np.exp(table(model) - table(last))
    assert ratio.min() > 0.9 * (1 - 1e-6) and ratio.max() < 1.1 * (1 + 1e-6)
    assert ratio.max() - ratio.min() > 0.05
