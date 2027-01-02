"""``SuperGLM.update`` against one ``fit_reml`` on all the rows kept, with the same stated knots.

Everything a user reads must agree to a millionth of a standard error (or relative), for each kind
of term, however the rows arrive. The sums behind it are checked on their own first.
"""

from __future__ import annotations

import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import cat, interaction, s, term, ti
from superglm._frame import as_eager_frame
from superglm.model import squeezed_rows
from superglm.model.learned_terms import own_columns
from superglm.model.squeezed_layout import facts_of, first_rows
from superglm.model.squeezed_rows import joined, squeeze, summed
from tests._update_reference import (
    CLOSE,
    KNOTS,
    assert_same,
    curve,
    number,
    ordered,
    pair,
    poly,
    slopes,
)

DATES, SHARES = 36, 25


@pytest.fixture(scope="module")
def book():
    """36 dates of 25 rows whose columns drift, so the first dates' averages are not the last ones'."""
    rng = np.random.default_rng(3)
    n = DATES * SHARES
    day = np.repeat(np.arange(DATES), SHARES)
    a, b = rng.random(n), rng.random(n) ** 2 * (0.5 + day / DATES)
    b = np.clip(b, 0, 1)
    a[:4], b[:4] = [0, 1, 0, 1], [0, 0, 1, 1]
    z = rng.normal(2, 1, n) + day / 18
    z[:2] = z.min() - 1, z.max() + 1
    f, g = rng.choice(list("uvwx"), n, p=[0.4, 0.3, 0.2, 0.1]), rng.choice(list("pqr"), n)
    o = rng.choice(["lo", "mid", "hi", "top"], n)
    blank = rng.random(n) < 0.05 + day / DATES / 4
    y = np.sin(5 * a) + a * b**2 + 0.3 * z * (f == "v") + np.cos(6 * a) * (f == "w")
    y = y + 0.4 * blank + 0.3 * rng.standard_normal(DATES)[day] + rng.standard_normal(n)
    columns = {"day": day, "a": a, "b": b, "z": z, "f": f, "g": g, "o": o}
    columns |= {"flag": (rng.random(n) < 0.3) * 1.0, "c": np.where(blank, np.nan, b)}
    columns |= {"zb": np.where(blank, np.nan, z), "fb": np.where(blank, None, f)}
    columns |= {"ob": np.where(blank, None, o), "flagb": np.where(blank, np.nan, columns["flag"])}
    columns["h"] = np.where(o == "lo", "k", "l")
    return SimpleNamespace(
        frame=pd.DataFrame(columns),
        y=y,
        day=day,
        weights=rng.choice([0.0, 0.5, 1.0, 2.0, 3.0], n),
        offset=0.2 * rng.standard_normal(n),
    )


NONE = np.zeros(16 * SHARES)
F, G = {"base": "u"}, {"base": "p"}
KINDS = {
    "cr": lambda: [curve("a"), curve("b")],
    "ps": lambda: [curve("a", kind="ps"), curve("b", kind="ps", m=(1, 2))],
    "bs, ns": lambda: [curve("a", kind="bs"), curve("b", kind="ns")],
    "select": lambda: [curve("a", select=True), curve("b", kind="cr_cardinal")],
    "cyclic": lambda: [s("a", knots=KNOTS["knots"], period=1.0), curve("b")],
    "blank level": lambda: [curve("a"), curve("c", missing="level")],
    "blank average": lambda: [curve("c", missing="average"), number("zb", missing="average")],
    "blank flag": lambda: [curve("a"), number("flagb", missing="average")],
    "blank polynomial": lambda: [curve("a"), poly("c", 3, missing="average")],
    "jump": lambda: [curve("a").jump(at=0.5), curve("b").kink(at=0.3)],
    "jump, blanks": lambda: [curve("c", missing="average").jump(at=0.5), "z"],
    "blank factor": lambda: [curve("a"), cat("fb", missing="average", **F)],
    "factor, number": lambda: [cat("f", **F), "z", "flag"],
    "polynomial": lambda: [poly("a", 3), curve("b")],
    "piecewise": lambda: [term("a", sg.Piecewise([0.3, 0.6])), curve("b")],
    "ordered": lambda: [ordered(), "z"],
    "special level": lambda: [ordered("top"), "z"],
    "ti": lambda: [curve("a"), curve("b"), ti("a", "b")],
    "ti, split": lambda: [
        curve("a", kind="ps"),
        curve("b", kind="ps"),
        ti("a", "b", decompose=True),
    ],
    "ti, blanks": lambda: [curve("a"), curve("c", missing="average"), ti("a", "c")],
    "curve by factor": lambda: pair(curve("b"), cat("f", **F), "z"),
    "curve by number": lambda: pair(curve("b"), number("z")),
    "slopes on a number": lambda: slopes(curve("a"), number("z"), cat("f", **F), number("b")),
    "number by factor": lambda: pair(number("z"), cat("f", **F), curve("a")),
    "polynomial by factor": lambda: pair(poly("b", 2), cat("f", **F)),
    "lines": lambda: [poly("z", 1), *pair(poly("flag", 1), cat("h", base="k"))],
    "polynomials": lambda: pair(poly("a", 2), poly("b", 2)),
    "factors": lambda: pair(cat("g", **G), cat("f", **F)),
    "numbers": lambda: pair(number("b"), number("z")),
}


def model(kind, **options):
    return sg.SuperGLM(family="gaussian", terms=KINDS[kind](), **options)


def pieces(book, *cuts):
    """The rows of consecutive stretches of dates as boolean masks."""
    ends = [0, *cuts, DATES]
    return [(book.day >= lo) & (book.day < hi) for lo, hi in zip(ends, ends[1:], strict=False)]


def given(book, rows, weighted=True):
    """The arguments of a fit or an update on ``rows``."""
    extra = {"sample_weight": book.weights[rows], "offset": book.offset[rows]} if weighted else {}
    return (book.frame[rows], book.y[rows]), extra


def fitted(kind, book, rows, weighted=True, **options):
    args, extra = given(book, rows, weighted)
    return model(kind, **options).fit_reml(*args, **extra)


def updated(kind, book, cuts=(12, 24), weighted=True, window=None, **options):
    """A first fit on the first piece of dates, then one update a piece, the last with ``window``."""
    first, *rest = pieces(book, *cuts)
    found = fitted(kind, book, first, weighted, **options)
    for j, rows in enumerate(rest):
        args, extra = given(book, rows, weighted)
        found.update(*args, **extra, **(window or {} if j == len(rest) - 1 else {}))
    return found


# ── the sums ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", KINDS)
def test_raw_rows_in_a_fitted_terms_coordinates_are_its_design_blocks(kind, book):
    rows = book.weights > 0
    found = fitted(kind, book, rows, weighted=False)
    frame, nothing = as_eager_frame(book.frame[rows]), np.zeros(rows.sum())
    every = np.zeros(rows.sum(), dtype=np.intp), pd.Index([0])
    layout, kept = first_rows(found, frame, book.y[rows], nothing + 1.0, None, *every)
    raw, facts = (
        layout.rows_of(frame, np.arange(rows.sum()), nothing)[0],
        facts_of(layout, kept, np.ones(1), False),
    )
    blocks = dict(zip([g.name for g in found._groups], found._dm.group_matrices, strict=True))
    for name, spec in {**found._specs, **found._interaction_specs}.items():
        own, start = own_columns(layout.first(name), spec, facts[name], raw[:, layout.at[name]]), 0
        for block in layout.blocks[name]:
            matrix, whole = blocks[block.group.name], isinstance(spec, sg.TensorInteraction)
            columns = own if whole else own[:, start : start + block.width]
            columns = columns @ matrix.R_inv if block.kind == "curve" else columns
            np.testing.assert_allclose(columns, matrix.toarray(), atol=1e-12)
            start += block.width


def sums(rows, response, weights):
    whole = np.column_stack([np.ones(len(rows)), rows, response])
    return whole.T @ (weights[:, None] * whole)


def test_squeezed_rows_have_the_sums_of_the_real_ones():
    """Uneven labels, a small label, a constant column and a column zero across one label."""
    rng = np.random.default_rng(0)
    codes = np.repeat([0, 1, 2, 3], [400, 3, 90, 7])
    rows = np.column_stack([rng.normal(1e3, 1, 500), np.full(500, 7.0), rng.random((500, 3))])
    rows[codes == 2, 3] = 0.0
    response, weights = rng.normal(5, 2, 500), rng.lognormal(0, 2, 500)
    averaged = rng.random((500, 2))
    found = summed(list("pqrs"), codes, rows, averaged, rows[:, :1], response, weights)
    assert found.sizes.tolist() == [7, 3, 7, 7]  # At most the columns and two more.
    assert found.counts.tolist() == [400, 3, 90, 7]
    for label in range(4):
        own, its = codes == label, found.label_of == label
        expected = sums(rows[own], response[own], weights[own])
        size = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
        got = sums(found.basis[its], found.response[its], found.weights[its])
        np.testing.assert_allclose(got, expected, atol=1e-13 * size.max(), rtol=1e-12)
        assert found.logs[label] == pytest.approx(np.log(weights[own]).sum())
        whole = np.column_stack([rows, averaged])[own]
        np.testing.assert_allclose(found.plain[label], whole.sum(axis=0))
        np.testing.assert_allclose(found.heavy[label], weights[own] @ whole)
    np.testing.assert_allclose(found.weights[:7], weights[codes == 0].sum() / 7)
    np.testing.assert_array_equal(found.basis[found.label_of == 1], rows[codes == 1])


def test_joining_squeezed_rows_is_squeezing_all_of_them():
    rng = np.random.default_rng(1)
    rows, response, weights = rng.random((300, 4)), rng.random(300), rng.random(300) + 0.1
    codes, odd = np.repeat(np.arange(3), 100), np.arange(300) % 2 == 1
    flag = (rows[:, 0] > 0.5) * 1.0
    # Two values, two in one part and one between them in the other, and many.
    singles = np.column_stack([flag, np.where(odd, 0.5, flag), rows[:, 1]])

    def part(on):
        its = codes[on], rows[on], rows[on, :1], singles[on], response[on], weights[on]
        return summed(pd.Index([10, 20, 30]), *its)

    whole, both = part(odd | True), joined([part(odd), part(~odd)])
    assert both.labels.tolist() == [10, 20, 30]
    assert both.between.tolist() == [[False, True, True]] * 3
    for name in ("sizes", "counts", "plain", "heavy", "mass", "logs", "ends", "between"):
        np.testing.assert_allclose(getattr(both, name), getattr(whole, name))
    for label in range(3):
        on = both.label_of == label
        got = sums(both.basis[on], both.response[on], both.weights[on])
        own = codes == label
        np.testing.assert_allclose(got, sums(rows[own], response[own], weights[own]))
    assert whole.latest(2).labels.tolist() == [20, 30]
    assert whole.without(pd.Index([20])).labels.tolist() == [10, 30]
    few = squeeze(rows[:5], response[:5], weights[:5])
    assert len(few[0]) == 5  # Fewer rows than columns and two stay as they are.


# ── one fit, however the rows arrive ──────────────────────────────────────────


@pytest.mark.parametrize("kind", KINDS)
def test_update_is_fit_reml_on_all_rows(kind, book):
    expected = fitted(kind, book, np.ones(len(book.y), dtype=bool), weighted=False)
    found = updated(kind, book, weighted=False)
    assert_same(found, expected, book.frame[::9])
    assert str(found.summary()) == str(expected.summary())
    held = found._squeezed_rows.rows
    assert len(held.weights) <= held.basis.shape[1] + 2
    assert found._fit_X_ref is None and found._dm is None


@pytest.mark.parametrize("kind", KINDS)
def test_update_with_dates_weights_and_offset(kind, book):
    """Both supported weight contracts, with shared noise within a date and across two."""
    contract = ("prior", "frequency")[list(KINDS).index(kind) % 2]
    options = {"cluster": "day", "horizon": 2, "weight_semantics": contract}
    expected = fitted(kind, book, np.ones(len(book.y), dtype=bool), **options)
    found = updated(kind, book, **options)
    assert_same(found, expected, book.frame[::9], book.offset[::9])
    assert str(found.summary()) == str(expected.summary())
    held = found._squeezed_rows.rows
    assert held.sizes.max() <= held.basis.shape[1] + 2


def test_the_errors_of_a_curve_by_factor_agree_to_rounding(book):
    """Shared noise reads each level's block as a build scales it, by that level's own weight."""
    every, options = np.ones(len(book.y), dtype=bool), {"weighted": False, "cluster": "day"}
    found = updated("curve by factor", book, **options)
    expected = fitted("curve by factor", book, every, **options)
    errors = [fit.predict_link(book.frame[::9], se_fit=True)[1] for fit in (found, expected)]
    np.testing.assert_allclose(*errors, rtol=1e-9)


def test_rows_are_read_in_pieces(book, monkeypatch):
    """A piece ends with a label, and a label longer than a piece is read in several."""
    monkeypatch.setattr(squeezed_rows, "ROWS_AT_ONCE", 60)
    codes = np.repeat([0, 1, 2, 3], [25, 25, 150, 30])
    found = [rows.tolist() for rows in squeezed_rows.pieces(np.append(codes, -1))]
    assert [len(rows) for rows in found] == [50, 60, 60, 60]
    assert sum(found, []) == list(range(230))
    expected = fitted("cr", book, np.ones(len(book.y), dtype=bool))
    assert_same(updated("cr", book), expected, book.frame[::9], book.offset[::9])


def test_the_first_fits_arguments_are_used_again(book):
    every = np.ones(len(book.y), dtype=bool)
    first, *rest = pieces(book, 20)
    fits = [model("ti").fit_reml(*given(book, on)[0], max_reml_iter=1) for on in (first, every)]
    found = fits[0].update(*given(book, rest[0])[0])
    assert_same(found, fits[1], book.frame[::9])


def test_thirty_updates_saved_between_are_one_fit(book):
    options = {"cluster": "day", "discrete": True}
    every = np.ones(len(book.y), dtype=bool)
    rounded = copy.copy(book)
    rounded.frame = book.frame.round({"a": 2, "b": 2, "z": 1})  # Few values: a bin holds one.
    found = fitted("curve by factor", rounded, book.day < 6, **options)
    for date in range(6, DATES):
        args, extra = given(rounded, book.day == date)
        found = pickle.loads(pickle.dumps(found)).update(*args, **extra)
    expected = fitted("curve by factor", rounded, every, **options)
    assert_same(found, expected, rounded.frame[::9], book.offset[::9])


@pytest.mark.parametrize("kind", ["cr", "curve by number"])
def test_last_keeps_the_newest_labels(kind, book):
    options = {"cluster": "day", "horizon": 2}
    found = updated(kind, book, window={"last": 20}, **options)
    expected = fitted(kind, book, book.day >= DATES - 20, **options)
    assert_same(found, expected, book.frame[::9], book.offset[::9])
    assert len(found._squeezed_rows.rows.labels) == 20


@pytest.mark.parametrize("contract", ["prior", "frequency"])
def test_half_life_counts_an_old_date_for_less(contract, book):
    """Fading is a count of rows under both contracts, so its reference has frequency weights."""
    every, copies = np.ones(len(book.y), dtype=bool), {"weight_semantics": "frequency"}
    found = updated(
        "curve by factor",
        book,
        weighted=False,
        window={"half_life": 9.5},
        cluster="day",
        weight_semantics=contract,
    )
    faded = 0.5 ** ((DATES - 1 - book.day) / 9.5)
    expected = model("curve by factor", cluster="day", **copies)
    expected.fit_reml(book.frame, book.y, sample_weight=faded)
    assert_same(found, expected, book.frame[::9])
    args, extra = given(book, book.day == DATES - 1, weighted=False)
    found.update(*args, **extra, replace=True)  # The sums themselves are kept unfaded.
    expected = fitted("curve by factor", book, every, weighted=False, cluster="day")
    assert_same(found, expected, book.frame[::9])


def test_replace_puts_corrected_rows_in_place(book):
    """Two corrected dates, one from the first fit, and rows that arrive out of order."""
    wrong, late = copy.copy(book), np.isin(book.day, [5, 17, 30])
    wrong.y = np.where(np.isin(book.day, [5, 30]), book.y + 5.0, book.y)
    options = {"cluster": "day", "horizon": 2}
    first = (book.day < 20) & (book.day != 17)
    found = fitted("ti", wrong, first, **options)
    args, extra = given(wrong, ~first & (book.day != 17))
    found.update(*args, **extra)
    args, extra = given(book, late)
    found.update(*args, **extra, replace=True)
    expected = fitted("ti", book, np.ones(len(book.y), dtype=bool), **options)
    assert_same(found, expected, book.frame[::9], book.offset[::9])


def test_dates_as_dates_and_as_text(book):
    when = pd.Timestamp("2024-01-01") + pd.to_timedelta(book.day, unit="D")
    for labels in (when, when.strftime("%Y-%m-%d")):
        dated = copy.copy(book)
        dated.frame = book.frame.assign(day=labels)
        found = updated("cr", dated, window={"last": 30}, cluster="day", horizon=3)
        expected = fitted("cr", dated, book.day >= 6, cluster="day", horizon=3)
        assert_same(found, expected, dated.frame[::9], book.offset[::9])


# ── what a user reads and what is refused ─────────────────────────────────────


def test_an_updated_model_reads_like_a_released_fit(book):
    every = np.ones(len(book.y), dtype=bool)
    found = updated("blank average", book, cluster="day")
    expected = fitted("blank average", book, every, cluster="day")
    said, code = found.to_python().split("import superglm", 1)
    assert (
        "This model was updated" in said
        and code == expected.to_python().split("import superglm", 1)[1]
    )
    assert found.reml_diagnostics()["objective"] == pytest.approx(
        expected.reml_diagnostics()["objective"], CLOSE
    )
    assert type(found.plot()) is type(expected.plot())
    read = book.frame[::9], book.y[::9]
    ours, theirs = found.metrics(*read), expected.metrics(*read)
    assert (ours.aic, ours.bic) == pytest.approx((theirs.aic, theirs.bic), CLOSE)
    readers = found.design_summary, found.curve_check, lambda: found.screen_interactions(*read)
    for reader in readers:
        with pytest.raises((RuntimeError, ValueError), match=r"^((?!retain_fit).)*update\(\)"):
            reader()
    before = found.__dict__
    found.fit_reml(book.frame, book.y)  # From rows again: the sums are gone.
    assert found._squeezed_rows is before["_squeezed_rows"] is None and found._dm is not None
    expected = fitted("blank average", book, every, weighted=False, cluster="day")
    assert_same(found, expected, book.frame[::9])


def refusals():
    """Name, model options, terms, first fit, new rows, window and the message of each refusal."""
    curves, day = KINDS["cr"], {"cluster": "day"}
    rule = [curve("a", constraint=sg.Constraint.fit.increasing), curve("b")]
    yield "poisson", {"family": "poisson"}, curves(), {}, None, {}, "every row again"
    other = {"family": "gamma", "link": "identity"}
    yield "gamma", other, curves(), {}, None, {}, "every row again"
    yield "log link", {"link": "log"}, curves(), {}, None, {}, "every row again"
    yield "fit", {}, curves(), {"method": "fit"}, None, {}, "starts from a model fitted by"
    yield "released", {"retain_fit_state": False}, curves(), {}, None, {}, "released its rows"
    yield "shape rule", {}, rule, {}, None, {}, "shape rules"
    yield "re", {}, [curve("a"), sg.re("g")], {}, None, {}, "RandomEffect"
    yield "new level", {}, [cat("f"), "z"], {}, lambda x: x.assign(f="new"), {}, "no coefficient"
    yield "last", {}, curves(), {}, None, {"last": 3}, "count labels of the cluster"
    yield "half life", {}, curves(), {}, None, {"half_life": 3}, "count labels of the cluster"
    yield "replace", {}, curves(), {}, None, {"replace": True}, "count labels of the cluster"
    yield "last below one", day, curves(), {}, None, {"last": 0}, "at least 1"
    yield "half life below zero", day, curves(), {}, None, {"half_life": -1}, "positive number"
    yield "blank label", day, curves(), {}, lambda x: x.assign(day=np.nan), {}, "missing label"
    yield "held label", day, curves(), {}, lambda x: x.assign(day=3), {}, "replace=True"
    yield "other labels", day, curves(), {}, lambda x: x.assign(day="x"), {}, "convert it"
    yield "replace as text", day, curves(), {}, None, {"replace": "False"}, "True or False"
    yield "text infinity", {}, curves(), {}, lambda x: x.assign(a="inf"), {}, "finite"
    dates = pd.Timestamp("2024-01-01")
    yield "dates for numbers", {}, curves(), {}, lambda x: x.assign(a=dates), {}, "holds dates"
    seen = [cat("f", missing="level", unseen="base", **F), "z"]
    yield "new level, no blank", {}, seen, {}, lambda x: x.assign(f="new"), {}, "no coefficient"
    never = {"rows": lambda x: x.assign(f=x.f.where(x.f != "x", "u"))}
    known = [cat("f", missing="level", levels=[*"uvwx"], **F), "z"]
    yield "level without rows", {}, known, never, None, {}, "no coefficient"
    gone, blank_c = [curve("c", missing="average"), "z"], lambda x: x.assign(c=np.nan)
    yield "no value left", day, gone, {}, blank_c, {"last": 4}, "did a join fail"
    yield "blank input", {}, curves(), {}, lambda x: x.assign(a=np.nan), {}, "'a'"
    first_blank = [curve("a", missing="level")]
    yield "first blank", {}, first_blank, {}, lambda x: x.assign(a=np.nan), {}, "no coefficient"
    yield "no weight", {}, curves(), {}, None, {"sample_weight": NONE}, "all zero"
    case = {"weight_semantics": "case"}
    yield "case weights", case, curves(), {}, None, {"sample_weight": NONE + 2}, "row by row"
    turn = [curve("a").kink(at=sg.change_point())]
    yield "change point", {}, turn, {}, None, {}, "change point to find"
    by, factor = curve("b"), cat("f", **F)
    part = [by, factor, interaction(by.within(0.2, 1.0), factor)]
    yield "stretch", {}, part, {}, None, {}, "on a stretch"
    held = [curve("c", missing="level"), number("zb", missing="level")]
    yield "held blank level", {}, held, {}, None, {}, "another column holds"
    blanks = number("zb", missing="average")
    by_number = [blanks, factor, interaction(blanks, factor)]
    yield "number with blanks", {}, by_number, {}, None, {}, "a parent takes blanks"
    for partner in curve("a"), poly("a", 2), cat("g", **G):
        averaged = pair(partner, cat("fb", missing="average", **F))
        yield "averaged factor", {}, averaged, {}, None, {}, "blank rows read its levels' average"
        own = pair(partner, cat("fb", missing="level", **F))
        filled = lambda x: x.assign(fb=x.fb.fillna("u"))  # noqa: E731
        yield "no blank left", day, own, {}, filled, {"last": 4}, "too few blanks in 'fb'"
    other = cat("g", **G)
    pairs = [factor, other, interaction(factor, other)]
    never = {"rows": lambda x: x.assign(g=np.where(x.f == "w", "p", x.g))}
    yield "new pair", {}, pairs, never, None, {}, "pairs of levels"
    alone = lambda x: x.assign(g=np.where(x.f != "u", "p", x.g))  # noqa: E731
    yield "no pair left", day, pairs, {}, alone, {"last": 4}, "nothing to estimate"
    curved = pair(*(poly(column, 2, missing="average") for column in ("c", "zb")))
    odd = lambda x: np.arange(len(x)) % 2 == 1  # noqa: E731
    apart = lambda x: x.assign(c=x.c.where(odd(x)), zb=x.zb.where(~odd(x)))  # noqa: E731
    yield "no numbers together", day, curved, {}, apart, {"last": 4}, "value in both"


@pytest.mark.parametrize("case", [*refusals()], ids=lambda case: case[0])
def test_a_refused_update_leaves_the_model_as_it_was(case, book):
    _, options, terms, fit, changed, window, message = case
    first, rest = pieces(book, 20)
    found = sg.SuperGLM(**{"family": "gaussian", **options}, terms=terms)
    y = np.exp(book.y / 4) if {"link", "family"} & set(options) else book.y
    seen = fit.get("rows", lambda frame: frame)(book.frame[first])
    getattr(found, fit.get("method", "fit_reml"))(seen, y[first])
    before, held = found.predict(book.frame[::9]), dict(found.__dict__)
    new = book.frame[rest] if changed is None else changed(book.frame[rest])
    with pytest.raises((ValueError, TypeError), match=message):
        found.update(new, y[rest], **window)
    assert found.__dict__ == held
    np.testing.assert_array_equal(found.predict(book.frame[::9]), before)


def test_rows_changed_after_the_first_fit_are_not_added_up(book):
    first, rest = pieces(book, 20)
    frame = book.frame[first].copy()
    found = model("cr").fit_reml(frame, book.y[first])
    frame.loc[0, "a"] = 0.5
    with pytest.raises(RuntimeError, match="mutated after fitting"):
        found.update(*given(book, rest, weighted=False)[0])
