"""``SuperGLM.update`` against one ``fit_reml`` on all the rows kept, with the same stated knots.

Everything a user reads must agree to a millionth of a standard error (or relative), for each kind
of term, however the rows arrive. The sums behind it are checked on their own first.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import cat, interaction, s, term, ti
from superglm._frame import as_eager_frame
from superglm.model.learned_terms import own_columns
from superglm.model.squeezed_layout import first_rows
from superglm.model.squeezed_rows import joined, squeeze, summed

DATES, SHARES = 36, 25
KNOTS = {"knots": [0.2, 0.4, 0.6, 0.8], "boundary": (0, 1)}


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
    return SimpleNamespace(
        frame=pd.DataFrame(columns),
        y=y,
        day=day,
        weights=rng.choice([0.0, 0.5, 1.0, 2.0, 3.0], n),
        offset=0.2 * rng.standard_normal(n),
    )


def curve(column, **options):
    return s(column, **{**KNOTS, **options})


def pair(first, second, *rest):
    return [first, second, interaction(first, second), *rest]


def poly(column, degree, **options):
    return term(column, sg.Polynomial(degree, **options))


def number(column, **options):
    return term(column, sg.Numeric(**options))


ORDERED = {"order": ["lo", "mid", "hi", "top"], "base": "mid"}
F, G = {"base": "u"}, {"base": "p"}
KINDS = {
    "cr": lambda: [curve("a"), curve("b")],
    "ps": lambda: [curve("a", kind="ps"), curve("b", kind="ps", m=(1, 2))],
    "bs, ns": lambda: [curve("a", kind="bs"), curve("b", kind="ns")],
    "select": lambda: [curve("a", select=True), curve("b", kind="cr_cardinal")],
    "cyclic": lambda: [s("a", knots=KNOTS["knots"], period=1.0), curve("b")],
    "blank level": lambda: [curve("a"), curve("c", missing="level")],
    "blank average": lambda: [curve("c", missing="average"), number("zb", missing="average")],
    "blank polynomial": lambda: [curve("a"), poly("c", 3, missing="average")],
    "blank factor": lambda: [curve("a"), cat("fb", missing="average", **F)],
    "factor, number": lambda: [cat("f", **F), "z", "flag"],
    "polynomial": lambda: [poly("a", 3), curve("b")],
    "piecewise": lambda: [term("a", sg.Piecewise([0.3, 0.6])), curve("b")],
    "ordered": lambda: [term("o", sg.OrderedCategorical(**ORDERED)), "z"],
    "ti": lambda: [curve("a"), curve("b"), ti("a", "b")],
    "ti, split": lambda: [
        curve("a", kind="ps"),
        curve("b", kind="ps"),
        ti("a", "b", decompose=True),
    ],
    "ti, blanks": lambda: [curve("a"), curve("c", missing="average"), ti("a", "c")],
    "curve by factor": lambda: pair(curve("b"), cat("f", **F), "z"),
    "curve by number": lambda: pair(curve("b"), number("z")),
    "number by factor": lambda: pair(number("z"), cat("f", **F), curve("a")),
    "polynomial by factor": lambda: pair(poly("b", 2), cat("f", **F)),
    "polynomials": lambda: pair(poly("a", 2), poly("b", 2)),
    "factors": lambda: pair(cat("g", **G), cat("f", **F)),
    "numbers": lambda: pair(number("b"), number("z")),
}


def model(kind, **options):
    return sg.SuperGLM(family="gaussian", terms=KINDS[kind](), **options)


def given(book, rows, weighted=True):
    """The arguments of a fit or an update on ``rows``."""
    extra = {"sample_weight": book.weights[rows], "offset": book.offset[rows]} if weighted else {}
    return (book.frame[rows], book.y[rows]), extra


def fitted(kind, book, rows, weighted=True, **options):
    args, extra = given(book, rows, weighted)
    return model(kind, **options).fit_reml(*args, **extra)


# ── the sums ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", KINDS)
def test_raw_rows_in_a_fitted_terms_coordinates_are_its_design_blocks(kind, book):
    rows = book.weights > 0
    found = fitted(kind, book, rows, weighted=False)
    frame, nothing = as_eager_frame(book.frame[rows]), np.zeros(rows.sum())
    layout, _ = first_rows(found, frame, book.y[rows], nothing + 1.0, nothing, None)
    raw = layout.rows_of(frame, np.arange(rows.sum()), nothing)[0]
    blocks = dict(zip([g.name for g in found._groups], found._dm.group_matrices, strict=True))
    for name, spec in {**found._specs, **found._interaction_specs}.items():
        own, start = own_columns(spec, raw[:, layout.at[name]]), 0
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
    """Uneven labels, one with fewer rows than columns, a constant column, one zero in a label."""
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
    codes, flag = np.repeat(np.arange(3), 100), (rows[:, :1] > 0.5) * 1.0

    def part(on):
        its = codes[on], rows[on], rows[on, :1], flag[on], response[on], weights[on]
        return summed(pd.Index([10, 20, 30]), *its)

    odd = np.arange(300) % 2 == 1
    whole, both = part(odd | True), joined([part(odd), part(~odd)])
    assert both.labels.tolist() == [10, 20, 30] and not both.between.any()
    for name in ("sizes", "counts", "plain", "heavy", "logs", "ends"):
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
