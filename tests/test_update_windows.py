"""``SuperGLM.update`` on rolling windows, where levels, blanks, offsets and dates come and go.

After each of several updates in a row the model must be the one ``fit_reml`` gives on the rows
kept, whatever the first fit saw: which levels and blanks have rows is a fact about the window.
"""

from __future__ import annotations

import datetime
import decimal
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import cat
from superglm.model.squeezed_rows import level_rows
from tests._update_reference import (
    CLOSE,
    assert_same,
    curve,
    number,
    ordered,
    pair,
    poly,
    slopes,
)

SHARES = 20
# The dates each update brings, and how many are then kept: "x" leaves, is gone and comes back.
CUTS, LAST = (14, 22, 28, 33, 40), (12, 8, 9, 10)
F = {"base": "u", "levels": ["u", "v", "w", "x"]}


@pytest.fixture(scope="module")
def book():
    """40 dates of 20 rows; from date 14 to 28 a level, a base, the blanks and the offset are away."""
    rng = np.random.default_rng(8)
    n = 40 * SHARES
    day = np.repeat(np.arange(40), SHARES)
    away, last = (day >= 14) & (day < 28), (day >= 14) & (day < 20)
    a, b, z = rng.random(n), rng.random(n), rng.normal(2, 1, n)
    f, g = rng.choice(list("uvwx"), n, p=[0.4, 0.3, 0.2, 0.1]), rng.choice(list("pqr"), n)
    o = rng.choice(["lo", "mid", "hi", "top"], n)
    blank = rng.random(n) < 0.2
    a[:4], b[:4] = [0, 1, 0, 1], [0, 0, 1, 1]
    start = np.arange(0, n, SHARES)
    b[start], b[start + 1], blank[start], blank[start + 1] = 0.0, 1.0, False, False
    columns = {"day": day, "a": a, "b": b, "z": z, "g": g}
    columns["f"] = np.where(away & (f == "x"), "v", f)
    columns["fu"] = np.where(away & (f == "u"), "v", f)  # The base level leaves instead.
    columns["f1"] = np.where(
        away & (f == "x") & (np.arange(n) % 3 > 0), "v", f
    )  # Or all but a few.
    columns["o"] = np.where(away & (o == "top"), "lo", o)
    columns["ends"] = np.where(away & np.isin(o, ["mid", "top"]), "lo", o)
    columns["low"] = np.where(away & (o == "hi"), "lo", o)
    gap = blank & ~away
    columns |= {"c": np.where(gap, np.nan, b), "zc": np.where(gap, np.nan, z)}
    columns |= {"fc": np.where(gap, None, columns["f"]), "oc": np.where(gap, None, o), "every": o}
    late = blank & ~last & (day >= 8)
    columns["fl"] = np.where(late, None, columns["f"])
    columns["z1"] = np.where(away & (f == "x"), 0.4, z)
    # While away "q" is never at "u", so its pairs repeat the levels' own columns; "x" never is
    # at "p", from the start, so the first fit leaves out the pair of "x" and "r".
    apart = np.where(columns["f"] != "u", "q", np.where(g == "q", "r", g))
    columns["nested"] = np.where(away, apart, g)
    columns["inside"] = np.where((columns["f"] == "x") & (g == "p"), "q", g)
    columns["f2"] = np.where(away & (f != "u"), "v", f)
    columns["flag"] = (rng.random(n) < 0.4) * 1.0
    # A feed that stands still from date 20 to 32, a number and one for curves.
    stuck = (day >= 20) & (day < 33)
    columns["zs"], columns["bs"] = np.where(stuck, 0.7, z), np.where(stuck, 0.3, b)
    columns["zsc"] = np.where(gap, np.nan, columns["zs"])
    columns["late"] = np.where(day < 14, 0.0, columns["flag"])  # A flag that no date had at first.
    codes = np.random.default_rng(80).choice(4, n, p=[0.55, 0.15, 0.15, 0.15])
    columns["code"] = codes  # Its base is 0, and that of "yes" is False.
    columns["yes"] = codes == 1
    y = np.sin(5 * a) + b + 0.3 * z * (f == "v") + (f == "x") * (1 + b) + 0.5 * gap
    y = y + 0.3 * rng.standard_normal(40)[day] + rng.standard_normal(n)
    weights = np.where(rng.random(n) < 0.15, 0.0, rng.choice([0.5, 1.0, 2.0], n))
    weights[start], weights[start + 1] = 1.0, 1.0
    return SimpleNamespace(
        frame=pd.DataFrame(columns), y=y, day=day, weights=weights, offset=0.2 * rng.normal(size=n)
    )


def by_factor(first, column="f"):
    return pair(first, cat(column, **F))


WINDOWS = {
    "factor": lambda: [curve("a"), cat("f", **F)],
    "base": lambda: [curve("a"), cat("fu", **F)],
    "special": lambda: [ordered("top", basis=sg.Polynomial(2)), "z"],
    "ordered lines": lambda: [
        ordered(column="every", basis=sg.Piecewise(["hi"], base="first")),
        "z",
    ],
    "curve by factor": lambda: by_factor(curve("b")),
    "curve by base": lambda: by_factor(curve("b"), "fu"),
    "curve on few rows": lambda: by_factor(curve("b"), "f1"),
    "slope by factor": lambda: by_factor(number("z")),
    "polynomial by factor": lambda: by_factor(poly("b", 2)),
    "factors": lambda: [*by_factor(cat("g", base="p")), "z"],
    "nested factors": lambda: [*by_factor(cat("nested", base="p")), "z"],
    "nested from the start": lambda: [*by_factor(cat("inside", base="p")), "z"],
    "nested with blanks": lambda: [
        *pair(cat("nested", base="p"), cat("fl", missing="average", **F)),
        "z",
    ],
    "flag by one level": lambda: by_factor(number("flag"), "f2"),
    "line by one level": lambda: by_factor(poly("flag", 1), "f2"),
    "slopes at one value": lambda: slopes(curve("a"), number("z1"), cat("f1", **F)),
    "blank level": lambda: [curve("c", missing="level"), number("z")],
    "blank average": lambda: [curve("c", missing="average"), number("zc", missing="average")],
    "blank polynomial": lambda: [poly("c", 2, missing="average"), number("z")],
    "blank factor": lambda: [cat("fc", missing="average", **F), curve("a")],
    "blank factor level": lambda: [cat("fc", missing="level", **F), curve("a")],
    "blank ordered": lambda: [ordered(column="oc", missing="level", basis=sg.Polynomial(1)), "z"],
    "blank ordered average": lambda: [
        ordered("top", column="oc", missing="average", basis=sg.Polynomial(1)),
        "z",
    ],
    "curve by blank factor": lambda: pair(curve("b"), cat("fc", missing="average", **F)),
    "still number": lambda: [curve("a"), number("zs"), cat("f", **F)],
    "still number with blanks": lambda: [curve("a"), number("zsc", missing="level")],
    "still number by factor": lambda: [*by_factor(number("zs")), curve("a")],
    "curve by still number": lambda: pair(curve("a"), number("zs")),
    "curve by late flag": lambda: pair(curve("a"), number("late")),
    "slopes on a late flag": lambda: slopes(curve("a"), number("late"), cat("f", **F)),
    "whole-number levels": lambda: [curve("a"), cat("code")],
    "true or false": lambda: [curve("a"), cat("yes")],
    "late blanks by factor": lambda: pair(cat("fl", missing="average", **F), cat("g", base="p")),
    "ordered line at its ends": lambda: [
        ordered("top", column="ends", basis=sg.Polynomial(1)),
        "z",
    ],
    "ordered line of two levels": lambda: [
        ordered("top", column="low", basis=sg.Polynomial(1)),
        "z",
    ],
}


def fit(kind, book, rows, weights=None, **options):
    model = sg.SuperGLM(family="gaussian", terms=WINDOWS[kind](), cluster="day", **options)
    extra = {} if weights is None else {"sample_weight": weights[rows]}
    return model.fit_reml(book.frame[rows], book.y[rows], **extra)


def experience(found):
    """The rows of the coefficient table and the data behind each, blank rows and pairs of levels."""
    names = ("name", "level_n_obs", "quasi_separated", "level_exposure_share")
    said = [[getattr(row, name) for name in names] for row in found.summary()._coef_rows]
    for spec in found._specs.values():
        if (blank := getattr(spec, "_blank", None)) is not None:
            said.append([blank.fitted, blank.n_rows, *(blank.claims or (None,))])
    for spec in found._interaction_specs.values():
        if isinstance(spec, sg.CategoricalInteraction):
            said.append([spec._pairs, spec._pruned_pairs, spec._seen_cells_at_fit.tolist()])
    return [[pytest.approx(x) if isinstance(x, float) else x for x in row] for row in said]


@pytest.mark.parametrize("kind", WINDOWS)
def test_what_leaves_a_window_comes_back(kind, book):
    """Four updates in a row, each against ``fit_reml`` on the dates it keeps."""
    weights = book.weights if list(WINDOWS).index(kind) % 2 else None
    options = {} if weights is None else {"weight_semantics": "frequency", "horizon": 2}
    found = fit(kind, book, book.day < CUTS[0], weights, **options)
    for low, high, last in zip(CUTS[:-1], CUTS[1:], LAST, strict=True):
        new, kept = ((book.day >= day) & (book.day < high) for day in (low, high - last))
        extra = {} if weights is None else {"sample_weight": weights[new]}
        found.update(book.frame[new], book.y[new], last=last, **extra)
        expected = fit(kind, book, kept, weights, **options)
        its = kept if weights is None else kept & (weights > 0)
        assert_same(found, expected, book.frame[its][::5])
        assert experience(found) == experience(expected)


@pytest.mark.parametrize("cluster", ["day", None])
@pytest.mark.parametrize("kind", ["curve", "curve with blanks", "curve by factor", "surface"])
def test_a_curve_whose_feed_stands_still_leaves_the_others_alone(kind, cluster, book):
    """A curve on a still column (one value over the rows) converges to the fit without it.

    Away from that value its standard errors are wide or withheld, and the next update with
    varying values restores the curve.
    """
    a, still, by = curve("a"), curve("bs"), cat("g", base="p")
    frame = book.frame.assign(
        gaps=np.where(book.frame.c.isna() & (book.day < 14), np.nan, book.frame.bs)
    )
    terms, without = {
        "curve": ([a, still], [a]),
        "curve with blanks": ([a, curve("gaps", missing="average")], [a]),
        "curve by factor": ([a, *pair(still, by)], [a, by]),
        "surface": ([a, still, sg.ti("a", "bs")], [a]),
    }[kind]

    def fit_on(rows, terms):
        model = sg.SuperGLM(family="gaussian", terms=terms, cluster=cluster)
        return model.fit_reml(frame[rows], book.y[rows])

    stuck, back = (book.day >= 20) & (book.day < 33), book.day >= 33
    if cluster is None:  # Every row stays, so the first fit starts inside the stretch.
        found = fit_on(stuck & (book.day < 26), terms)
        found.update(frame[stuck & (book.day >= 26)], book.y[stuck & (book.day >= 26)])
    else:
        found = fit_on(book.day < 14, terms)
        new = (book.day >= 14) & (book.day < 33)
        found.update(frame[new], book.y[new], last=13)
    assert found.reml_diagnostics()["converged"]
    expected, at = fit_on(stuck, without), frame[stuck][::5]
    (mean, error), (its, own) = (m.predict_link(at, se_fit=True) for m in (expected, found))
    np.testing.assert_allclose(own, error, rtol=CLOSE)
    assert np.max(np.abs(its - mean) / error) < CLOSE
    moved = found.predict_link(at.assign(bs=0.8, gaps=0.8), se_fit=True)[1]
    assert not np.any(moved < 5 * error)  # Far wider, or withheld.
    found.update(frame[back], book.y[back])
    rows = stuck | back
    (mean, error), (its, own) = (
        m.predict_link(frame[rows][::5], se_fit=True) for m in (fit_on(rows, terms), found)
    )
    np.testing.assert_allclose(own, error, rtol=CLOSE)
    assert np.max(np.abs(its - mean) / error) < CLOSE


def test_a_feed_that_hardly_moves_is_no_still_one():
    """6,000 rows tell a curve's slope over 2e-5 of its range; the 60 squeezed ones stand for them."""
    rng = np.random.default_rng(3)
    day, place = np.repeat(np.arange(6), 1000), rng.random(6000)
    y = 3 * place + 0.2 * rng.normal(size=6)[day] + rng.normal(size=6000)
    frame, first = pd.DataFrame({"day": day, "a": 0.5 + 2e-5 * place}), day < 3

    def fit_on(rows):
        model = sg.SuperGLM(family="gaussian", terms=[curve("a")], cluster="day")
        return model.fit_reml(frame[rows], y[rows])

    found, expected = fit_on(first).update(frame[~first], y[~first]), fit_on(day < 6)
    (mean, error), (its, own) = (
        m.predict_link(frame[::300], se_fit=True) for m in (expected, found)
    )
    np.testing.assert_allclose(own, error, rtol=CLOSE)  # Withheld nowhere.
    assert np.max(np.abs(its - mean) / error) < CLOSE


def test_a_number_that_stands_still_has_no_spread(book):
    """At any value: an average of its squares less its average squared is seldom zero."""
    for value in (0.1, 0.3, 0.7, 1.1, 3.3):
        frame = book.frame.assign(zs=np.where(book.day < 14, book.frame.z, value))
        same = SimpleNamespace(**{**vars(book), "frame": frame})
        found = fit("curve by still number", same, book.day < 14)
        new = (book.day >= 14) & (book.day < 24)
        found.update(frame[new], book.y[new], last=10)
        assert found._interaction_specs["a:zs"]._number.spread == 0.0


@pytest.mark.parametrize("still", ["p", "q"])
def test_a_surface_reads_the_rows_with_both_values(still, book):
    """One input stands still on them, and moves only where the other is blank."""
    rng = np.random.default_rng(12)
    p, q = rng.random((2, len(book.y)))
    p[book.frame.c.isna()], q[rng.random(len(q)) < 0.1] = np.nan, np.nan
    first, other = (p, q) if still == "p" else (q, p)
    first[~np.isnan(first) & ~np.isnan(other) & (book.day >= 14)] = 0.7
    frame = book.frame.assign(p=p, q=q)
    both = [curve(name, missing="average") for name in "pq"]

    def fit_on(rows, terms):
        model = sg.SuperGLM(family="gaussian", terms=terms, cluster="day")
        return model.fit_reml(frame[rows], book.y[rows])

    found, new = fit_on(book.day < 14, [*both, sg.ti("p", "q")]), book.day >= 14
    found.update(frame[new], book.y[new], last=26)
    expected, at = fit_on(new, both), frame[new][::7]
    (mean, error), (its, own) = (m.predict_link(at, se_fit=True) for m in (expected, found))
    np.testing.assert_allclose(own, error, rtol=1e-2)
    assert np.max(np.abs(its - mean) / error) < 1e-2


@pytest.mark.pins_behaviour
def test_a_surface_of_two_that_hardly_move_is_no_still_one(book):
    """Pins that a surface whose inputs both vary on a 2e-7 span is not still after ``update``.

    A still margin holds one value over the rows. Here each input spans 2e-7 of its range, above
    ``STILL`` on its own even though their product falls below it, so the bilinear slope survives.
    """
    rng = np.random.default_rng(42)
    one, other = rng.uniform(-1, 1, (2, len(book.y)))
    frame = book.frame.assign(p=0.5 + 1e-7 * one, q=0.5 + 1e-7 * other)
    y, first = 4 * one * other + 0.1 * book.y, book.day < 14
    model = sg.SuperGLM(
        family="gaussian", terms=[curve("p"), curve("q"), sg.ti("p", "q")], cluster="day"
    )
    found = model.fit_reml(frame[first], y[first]).update(frame[~first], y[~first])
    np.testing.assert_allclose(np.polyfit(one * other, found.predict(frame), 1)[0], 4, atol=0.05)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("number_then", ["hardly moves", "is far away"])
def test_a_still_curve_by_a_number_in_another_range(number_then, book):
    """Pins that a still curve by a rescaled or shifted number matches the fit without it.

    A still curve holds one value over the window's rows. Whether the numeric partner's new spread
    shrinks to 1e-4 of the first fit's or its level shifts by 1e6, ``update`` writes exact zeros
    for the interaction instead of fitting the curve's rounding.
    """
    rows, z = book.day >= 14, book.frame.z
    later = 2 + 1e-4 * (z - 2) if number_then == "hardly moves" else z + 1e6
    frame = book.frame.assign(k=np.where(rows, 0.31, book.frame.a), zn=np.where(rows, later, z))
    plain = [curve("b"), number("zn")]
    found, expected = (
        sg.SuperGLM(family="gaussian", terms=terms, cluster="day")
        for terms in ([curve("b"), *pair(curve("k", kind="ps"), number("zn"))], plain)
    )
    found.fit_reml(frame[~rows], book.y[~rows]).update(frame[rows], book.y[rows], last=26)
    expected, at = expected.fit_reml(frame[rows], book.y[rows]), frame[rows][::7]
    mean, error = expected.predict_link(at, se_fit=True)
    assert np.max(np.abs(found.predict_link(at) - mean) / error) < CLOSE


def test_a_level_whose_curve_reads_only_blanks(book):
    """The level still has rows, but every row of its spline covariate is blank."""
    terms = pair(curve("c", missing="average"), cat("g", base="p"))
    c = np.where((book.day >= 14) & (book.frame.g == "r"), np.nan, book.frame.c)
    same = SimpleNamespace(**{**vars(book), "frame": book.frame.assign(c=c)})

    def fit_on(rows):
        model = sg.SuperGLM(family="gaussian", terms=terms, cluster="day")
        return model.fit_reml(same.frame[rows], book.y[rows])

    found, new = fit_on(book.day < 14), (book.day >= 14) & (book.day < 34)
    found.update(same.frame[new], book.y[new], last=20)
    assert_same(found, fit_on(new), same.frame[new][::7])


def test_numbers_as_text_with_blanks(book):
    """What a frame read from a file can hold: the same model as from numbers."""
    terms = lambda: [curve("c", missing="average"), "z"]  # noqa: E731
    text = book.frame.assign(c=book.frame.c.astype("string"))
    first, new, made = book.day < 14, book.day >= 14, []
    for frame in (text, book.frame):
        model = sg.SuperGLM(family="gaussian", terms=terms(), cluster="day")
        made.append(model.fit_reml(frame[first], book.y[first]))
        made[-1].update(frame[new], book.y[new])
    np.testing.assert_array_equal(made[0].result.beta, made[1].result.beta)


def test_a_level_at_one_value_has_no_curve(book):
    """Level at one value, then varying, then at one value again: matches ``fit_reml``."""
    single = (book.frame.f == "v") & ((book.day < 20) | (book.day >= 33))
    frame = book.frame.assign(b=np.where(single, 0.5, book.frame.b))
    same = SimpleNamespace(**{**vars(book), "frame": frame})
    found = fit("curve by factor", same, book.day < 14)
    for low, high, last, without in ((14, 18, 9, ["v"]), (18, 33, 12, []), (33, 40, 6, ["v"])):
        new, kept = ((book.day >= day) & (book.day < high) for day in (low, high - last))
        found.update(frame[new], book.y[new], last=last)
        expected = fit("curve by factor", same, kept)
        for its in (found, expected):
            assert [*its._interaction_specs["b:f"]._unseen] == without
        assert [g.size for g in found._groups] == [g.size for g in expected._groups]
        at = pd.DataFrame({"b": [0.1, 0.5, 0.9] * 3, "f": np.repeat(list("vwx"), 3)})
        (mean, error), (its, own) = (m.predict_link(at, se_fit=True) for m in (expected, found))
        np.testing.assert_allclose(own, error, rtol=CLOSE)  # Withheld at the same places, too.
        assert np.nanmax(np.abs(its - mean) / error) < CLOSE


def test_a_break_without_rows_is_refused_as_in_a_fit(book):
    """The highest level of an ordered line leaves, and with it the slope to it."""
    terms = [ordered(basis=sg.Piecewise(["hi"], base="first")), "z"]
    model = lambda: sg.SuperGLM(family="gaussian", terms=terms, cluster="day")  # noqa: E731
    first, new, kept = book.day < 14, (book.day >= 14) & (book.day < 26), (book.day >= 18)
    found = model().fit_reml(book.frame[first], book.y[first])
    with pytest.raises(ValueError, match="zero hat mass"):
        model().fit_reml(book.frame[kept & new], book.y[kept & new])
    with pytest.raises(ValueError, match="do not reach every break"):
        found.update(book.frame[new], book.y[new], last=8)


def test_the_few_rows_of_one_level():
    """Rows at one value are given back as one, at two as two; many keep their sums."""
    rng = np.random.default_rng(1)
    basis = np.column_stack([rng.random(60), rng.random(60), np.zeros(60)])
    basis = np.column_stack([basis, 1.0 - basis.sum(axis=1)])
    weights = rng.random(60) + 0.1
    for places in ([4], [4, 9], [*range(40)]):
        on = basis[np.resize(places, 40)]
        whole = np.vstack([on, np.zeros((20, 4))])
        turn = np.linalg.qr(rng.normal(size=(60, 60)))[0]  # Rows of all levels, mixed.
        mixed = turn @ (np.sqrt(weights)[:, None] * whole)
        rows, mass = level_rows(mixed, np.ones(60), min(len(places), 3))
        assert len(rows) == min(len(places), 5)
        np.testing.assert_allclose(rows.sum(axis=1), 1.0)
        np.testing.assert_allclose(rows.T @ (mass[:, None] * rows), mixed.T @ mixed, atol=1e-12)
        np.testing.assert_allclose(mass.sum(), weights[:40].sum())
        assert not rows[:, 2].any()  # A column no row reaches stays zero.


@pytest.mark.parametrize("kind", ["blank average", "blank polynomial", "blank factor"])
def test_an_average_outlives_its_fading_rows(kind, book):
    """55 dates of blanks at half-life 1: non-blank weight is tiny beside 1, yet averages hold."""
    rng = np.random.default_rng(5)
    first, n = book.day < 14, 60 * 6
    later = book.frame.iloc[rng.integers(0, len(book.y), n)].reset_index(drop=True)
    later = later.assign(day=100 + np.arange(n) // 6, c=np.nan, zc=np.nan, fc=None)
    y = rng.normal(size=n)
    found = fit(kind, book, first).update(later, y, half_life=1.0)
    frame = pd.concat([book.frame[first], later], ignore_index=True)
    ages = pd.factorize(frame.day)[0]
    model = sg.SuperGLM(
        family="gaussian", terms=WINDOWS[kind](), cluster="day", weight_semantics="frequency"
    )
    expected = model.fit_reml(
        frame, np.append(book.y[first], y), sample_weight=0.5 ** (ages.max() - ages)
    )
    at = book.frame[first][::7]
    for name, spec in expected._specs.items():
        if getattr(spec, "_blank", None) is not None:
            its = found._specs[name]._blank.row
            np.testing.assert_allclose(its, spec._blank.row, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(found.predict(at), expected.predict(at), rtol=CLOSE, atol=CLOSE)


# ── dates and corrections ─────────────────────────────────────────────────────


def line(X, y, **extra):
    model = sg.SuperGLM(family="gaussian", terms=[number("z")], cluster="day")
    return model.fit_reml(X, y, **extra)


def test_weights_of_zero_withdraw_a_date(book):
    """Alone or beside other dates; without ``replace=True`` a date held is refused all the same."""
    held, new = book.day < 14, np.isin(book.day, [5, 14])
    withdrawn = np.where(book.day[new] == 5, 0.0, 1.0)
    args = book.frame[new], book.y[new]
    found = line(book.frame[held], book.y[held])
    with pytest.raises(ValueError, match="already in the fit"):
        found.update(*args, sample_weight=withdrawn)
    found.update(*args, sample_weight=withdrawn, replace=True)
    kept = (book.day < 15) & (book.day != 5)
    assert_same(found, line(book.frame[kept], book.y[kept]), book.frame[::9])
    only = book.day == 7
    with pytest.raises(ValueError, match="sample_weight"):
        found.update(book.frame[only], book.y[only], sample_weight=np.zeros(3), replace=True)
    found.update(book.frame[only], book.y[only], sample_weight=np.zeros(only.sum()), replace=True)
    assert_same(found, line(book.frame[kept & ~only], book.y[kept & ~only]), book.frame[::9])


def test_a_row_of_weight_zero_needs_no_label(book):
    frame = book.frame.assign(day=np.where(np.arange(len(book.y)) % 100 == 3, np.nan, book.day))
    weights = np.where(frame.day.isna(), 0.0, 1.0)
    first = book.day < 30
    found = line(frame[first], book.y[first], sample_weight=weights[first])
    found.update(frame[~first], book.y[~first], sample_weight=weights[~first])
    on = weights > 0
    expected = line(frame[on], book.y[on])
    assert found.predict(book.frame[::9]) == pytest.approx(expected.predict(book.frame[::9]))
    with pytest.raises(ValueError, match="missing label"):
        found.update(frame[~first], book.y[~first])


@pytest.mark.parametrize(
    "first, then",
    [("int64", "int32"), ("M8[ns]", "M8[us]"), ("M8[us]", "M8[s]"), ("int64", "float64")],
)
def test_labels_compare_by_what_they_are(first, then, book):
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(book.day, unit="D")
    labels = np.asarray(dates) if first.startswith("M8") else book.day
    old, new = book.day < 20, book.day >= 19
    frames = [
        book.frame[on].assign(day=labels[on].astype(kind))
        for on, kind in ((old, first), (new, then))
    ]
    found = line(frames[0], book.y[old])
    with pytest.raises(ValueError, match="already in the fit"):
        found.update(frames[1], book.y[new])
    found.update(frames[1], book.y[new], replace=True, last=25)
    assert_same(found, line(book.frame[book.day >= 15], book.y[book.day >= 15]), book.frame[::9])


def test_labels_too_small_to_squeeze_are_refused_past_max_memory(book, monkeypatch):
    """Two rows a label: every row would be held, which costs more than a fit from rows."""
    small = SimpleNamespace(**{**vars(book), "frame": book.frame.assign(day=np.arange(800) // 2)})
    first = np.arange(800) < 700
    found = fit("factor", small, first)
    monkeypatch.setenv("SUPERGLM_MAX_MEMORY", "300K")
    with pytest.raises(ValueError, match="would hold 700 of 700 rows"):
        found.update(small.frame[~first], book.y[~first])
    monkeypatch.delenv("SUPERGLM_MAX_MEMORY")
    found.update(small.frame[~first], book.y[~first])


def test_labels_without_an_order_are_refused(book):
    """Non-comparable label types (date vs Decimal), and text labels that do not sort in time."""
    old, new = book.day < 20, book.day >= 20
    dates = np.array([datetime.date(2024, 1, 1) + datetime.timedelta(int(d)) for d in book.day])
    found = line(book.frame[old].assign(day=dates[old]), book.y[old])
    others = book.frame[new].assign(day=[decimal.Decimal(int(d)) for d in book.day[new]])
    with pytest.raises(ValueError, match="Decimal labels and the rows kept hold date"):
        found.update(others, book.y[new])
    quarters = [f"Q{d % 4 + 1}_{2000 + d // 4}" for d in range(40)]
    named = pd.Categorical(np.array(quarters)[book.day], categories=quarters, ordered=True)
    for labels in (named, np.asarray(named, dtype=object)):
        found = line(book.frame[old].assign(day=labels[old]), book.y[old])
        for window in ({"last": 10}, {"half_life": 5.0}):
            with pytest.raises(ValueError, match="do not sort in time"):
                found.update(book.frame[new].assign(day=labels[new]), book.y[new], **window)
        found.update(book.frame[new].assign(day=labels[new]), book.y[new])  # Adding needs no order.


# ── offsets, weights and what a model says of its rows ────────────────────────


def test_an_offset_expires_with_its_dates(book):
    first, later = book.day < 14, book.day >= 14
    found = line(book.frame[first], book.y[first], offset=book.offset[first])
    found.update(book.frame[later], book.y[later], last=30)
    assert found._fit_used_offset and "offset=offset" in found.to_python()
    again = book.day == 39
    found.update(book.frame[again], book.y[again], last=20, replace=True)
    assert not found._fit_used_offset and "offset=offset" not in found.to_python()


def test_weights_of_zero_are_weights(book):
    weights = np.where(np.arange(len(book.y)) % 3 == 0, 0.0, 1.0)
    first = book.day < 14
    found = line(book.frame[first], book.y[first], sample_weight=weights[first])
    found.update(book.frame[~first], book.y[~first], sample_weight=weights[~first])
    assert "sample_weight=sample_weight" in found.to_python()


def test_twenty_copies_are_not_thin(book):
    """20 of 154 copies: their share of the weight times the weight rounds to less than 20."""
    assert 20 / 154 * 154 < 20
    row = np.arange(154)
    frame = book.frame[:154].assign(f=np.where(row >= 134, "w", np.where(row % 7 < 4, "u", "v")))
    model = sg.SuperGLM(family="gaussian", terms=[cat("f", base="u")], weight_semantics="frequency")
    found = model.fit_reml(frame[:140], book.y[:140]).update(frame[140:], book.y[140:154])
    level = next(row for row in found.summary()._coef_rows if row.name == "f[w]")
    assert level.level_n_obs == 20 and not level.quasi_separated


def test_an_offset_smooth_takes_a_single_row(book):
    def model():
        smooth = sg.offset_smooth(knots=[-0.1, 0.1], boundary=(-1, 1))
        return sg.SuperGLM(family="gaussian", terms=[number("z"), smooth])

    first = np.arange(len(book.y)) < 300
    one = np.arange(len(book.y)) == 300
    found = model().fit_reml(book.frame[first], book.y[first], offset=book.offset[first])
    found.update(book.frame[one], book.y[one], offset=book.offset[one])
    both = first | one
    expected = model().fit_reml(book.frame[both], book.y[both], offset=book.offset[both])
    assert_same(found, expected, book.frame[both][::9], book.offset[both][::9])


def test_the_base_of_the_first_fit_stays_when_a_wider_table_bound_another(book):
    """``update`` keeps the first fit's base level when ``bind_levels`` pinned an absent one.

    ``bind_levels`` pins ``"late"``, the most common level over all dates, which the first fit
    never sees and replaces with ``"u"``. The update window also lacks ``"late"`` and has more
    ``"v"`` than ``"u"``. Keeping ``"u"`` prevents falling back to ``"v"`` and crashing.
    """
    rng, n = np.random.default_rng(3), len(book.y)
    early, then = (rng.choice(list("uvw"), n, p=p) for p in ([0.6, 0.3, 0.1], [0.2, 0.5, 0.3]))
    f = np.where(book.day < 14, early, np.where(book.day < 26, then, "late"))
    frame, first = book.frame.assign(f=f), book.day < 14
    new = ~first & (book.day < 26)
    model = sg.SuperGLM(family="gaussian", terms=[curve("a"), cat("f")], cluster="day")
    model.bind_levels(frame)
    model.fit_reml(frame[first], book.y[first])
    assert model._specs["f"]._pinned_base == "late" and model._specs["f"]._base_level == "u"
    model.update(frame[new], book.y[new], last=12)
    levels = {"base": "u", "levels": ["late", "u", "v", "w"]}
    expected = sg.SuperGLM(
        family="gaussian", terms=[curve("a"), cat("f", **levels)], cluster="day"
    ).fit_reml(frame[new], book.y[new])
    assert_same(model, expected, frame[new][::9])


@pytest.mark.parametrize("contract", ["prior", "frequency"])
def test_a_perfect_fit_has_no_likelihood(contract, book):
    y, first = 1.0 + 2.0 * book.frame.z.to_numpy(), book.day < 14
    model = sg.SuperGLM(family="gaussian", terms=[number("z")], weight_semantics=contract)
    found = model.fit_reml(book.frame[first], y[first]).update(book.frame[~first], y[~first])
    assert math.isnan(found._fit_stats.log_likelihood)
    assert "unavailable" in str(found.summary())


def test_a_blank_row_without_weight_is_no_levels(book):
    """The first fit gave blanks a level; the only ones left do not count, and it has gone."""
    new, kept = ((book.day >= day) & (book.day < 28) for day in (14, 20))
    fc = np.where(new & (book.weights == 0.0), None, book.frame.fc)
    same = SimpleNamespace(**{**vars(book), "frame": book.frame.assign(fc=fc)})
    found = fit("blank factor level", same, book.day < 14, book.weights)
    found.update(same.frame[new], book.y[new], sample_weight=book.weights[new], last=8)
    assert experience(found) == experience(fit("blank factor level", same, kept, book.weights))


def test_two_factors_at_one_value_are_refused(book):
    """Slopes of one number by two factors, each with a level at one value of it."""
    late, r = book.day > 13, book.frame.g == "r"
    frame = book.frame.assign(f=np.where(late & r, "u", book.frame.f1))
    z = np.where(late & r, 1.0, np.where(late & (frame.f == "x"), 0.4, frame.z))
    frame, first, new = frame.assign(z=z), ~late, late & (book.day < 26)
    terms = slopes(curve("a"), number("z"), cat("f", **F), cat("g", base="p"))
    model = sg.SuperGLM(family="gaussian", terms=terms, cluster="day")
    model.fit_reml(frame[first], book.y[first])
    with pytest.raises(ValueError, match="cannot leave out together"):
        model.update(frame[new], book.y[new], last=8)
