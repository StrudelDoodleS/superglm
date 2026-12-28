"""Tests for the joint Wald test line printed in ``SuperGLM.summary()`` above factors, categorical interactions and slopes by level."""

from __future__ import annotations

import io
import re
import sys

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.diagnostics.separation import SeparationWarning
from superglm.editor import EditorSession

ROWS = 1200


@pytest.fixture(scope="module")
def book():
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {
            "area": rng.choice(list("ABCD"), ROWS, p=[0.4, 0.3, 0.2, 0.1]),
            "gas": rng.choice(["Diesel", "Regular"], ROWS),
            "value": rng.uniform(0.0, 1.0, ROWS),
            "broker": rng.integers(0, 40, ROWS),
        }
    )
    log_mean = X["area"].map({"A": 0.0, "B": 0.3, "C": -0.2, "D": 0.5}) - 0.4 * X["value"]
    return X, rng.poisson(np.exp(log_mean + 0.2 * (X["gas"] == "Diesel"))).astype(float)


def _fit(X, claims, *terms, **model):
    return sg.SuperGLM("poisson", terms=[*terms], **model).fit(X, claims, tol=1e-12)


AREA, GAS = sg.cat("area", base="A"), sg.cat("gas", base="Regular")
VALUE = sg.term("value", sg.Numeric())


@pytest.fixture(scope="module")
def model(book):
    crossed = [sg.interaction(AREA, GAS), sg.interaction(VALUE, AREA)]
    return _fit(*book, AREA, GAS, VALUE, *crossed)


def _tests(summary):
    """Map each group name to its attached block-test heading row."""
    return {row.group: row.heading for row in summary._coef_rows if row.heading is not None}


@pytest.mark.parametrize(
    ("term", "line", "first"),
    [
        ("area", r"\[factor, 3 params, chi2\(3\.0\)=", "area[A]"),
        ("gas", r"\[factor, 1 params, chi2\(1\.0\)=", "gas[Diesel]"),
        ("area:gas", r"\[cells, 3 params, chi2\(3\.0\)=", "area:gas[B:Diesel]"),
        ("value:area", r"\[slopes, 3 params, chi2\(3\.0\)=", "value:area[B]"),
    ],
)
def test_a_test_line_stands_above_the_levels_the_cells_and_the_slopes(model, term, line, first):
    """A factor, categorical interaction or numeric-by-level slope would lack its joint test heading directly above its rows in text or HTML."""
    summary = model.summary()
    text = [row.strip("║ ") for row in str(summary).splitlines()]
    (at,) = [i for i, row in enumerate(text) if re.match(rf"{re.escape(term)} +{line}", row)]
    assert text[at + 1].startswith(first)
    html = summary._repr_html_()
    assert len(re.findall(line.replace("chi2", "&chi;&sup2;"), html)) == str(summary).count(
        re.search(line, text[at])[0]
    )
    assert "rank=" not in str(summary)  # Each coefficient has its own row below.


def test_the_line_is_no_row_and_the_line_of_two_levels_is_their_z(model, book):
    """The joint test heading would appear as an extra coefficient row in exports or disagree with ``z**2`` and ``p`` for a two-level factor."""
    summary = model.summary()
    names = [row.name for row in summary._coef_rows]
    assert "gas[Diesel]" in names and "gas" not in names
    (diesel,) = [row for row in summary._coef_rows if row.name == "gas[Diesel]"]
    assert diesel.heading.wald_chi2 == pytest.approx(diesel.z**2, rel=1e-9)
    assert diesel.heading.wald_p == pytest.approx(diesel.p, rel=1e-9)
    terms = model.rating_table_payload(*book).summary.terms
    assert [row.term for row in terms if row.group == "gas"] == ["gas[Diesel]"]


@pytest.mark.parametrize("level_display", ["expanded", "grouped"])
def test_the_line_is_printed_once_when_levels_are_grouped(book, level_display):
    """A collapsed factor would print duplicate headings or count original levels instead of fitted groups in its degrees of freedom."""
    X, claims = book
    grouping = sg.collapse_levels(X["area"], groups={"B+C": ["B", "C"]})
    summary = _fit(X, claims, sg.cat("area", base="A", grouping=grouping)).summary(
        level_display=level_display
    )
    assert str(summary).count("[factor, 2 params, chi2(2.0)=") == 1
    assert summary._repr_html_().count("[factor, 2 params, &chi;&sup2;(2.0)=") == 1


def test_the_line_reads_the_robust_errors_in_use(model, book):
    """The joint test heading would ignore clustered sandwich covariance or report a test when tested levels reach the number of clusters."""
    X = book[0]
    # Area has per-level slopes in value, so its joint test evaluates each level at the average value.
    slopes = next(group.sl for group in model._groups if group.name == "value:area")
    average = X["value"].mean()
    robust = model.sandwich_covariance(X["broker"])
    got = _tests(model.summary(covariance=robust))
    for group in model._groups:
        if group.name == "value":
            continue
        read = np.eye(len(model.result.beta))[group.sl]
        if group.name == "area":
            read[:, slopes] = average * np.eye(3)
        own, block = read @ model.result.beta, read @ np.asarray(robust.covariance)[1:, 1:] @ read.T
        assert got[group.name].wald_chi2 == pytest.approx(own @ np.linalg.solve(block, own))
        assert got[group.name].ref_df == group.size
    few = model.summary(covariance=model.sandwich_covariance(X["broker"] % 3))
    assert "[factor, 3 params, active]" in str(few)
    assert _tests(few)["area"].wald_chi2 is None


@pytest.mark.parametrize("term", ["area", "area:gas"])
def test_a_level_or_a_cell_without_a_claim_is_left_out(book, term):
    """A separated level or interaction cell would remain in the joint test instead of matching a fit without its rows."""
    X, claims = book
    empty = X["area"] == "D"
    terms = [AREA, GAS]
    if term == "area:gas":
        empty &= X["gas"] == "Diesel"
        terms.append(sg.interaction(AREA, GAS))
    with pytest.warns(SeparationWarning):
        got = _tests(_fit(X, np.where(empty, 0.0, claims), *terms).summary())[term]
    without = _tests(_fit(X[~empty], claims[~empty], *terms).summary())[term]
    assert got.ref_df == without.ref_df == 2
    assert got.wald_chi2 == pytest.approx(without.wald_chi2, rel=1e-6)


def test_a_factor_whose_levels_the_fit_does_not_settle_has_no_test(book):
    """A factor shrunk or dropped by a selection penalty, or collinear with another factor, would print a spurious test instead of its status."""
    X, claims = book
    shrunk = str(_fit(X, claims, AREA, GAS, selection_penalty=1e-3).summary())
    assert "[factor, 3 params, active]" in shrunk
    dropped = str(_fit(X, claims, AREA, GAS, selection_penalty=1e3).summary())
    assert "[factor, 3 params, inactive]" in dropped
    twin = X.assign(zone=X["area"].str.lower())
    same = str(_fit(twin, claims, AREA, sg.cat("zone", base="a")).summary())
    assert same.count("[factor, 3 params, active]") == 2


def test_an_edited_model_has_no_test_line(model):
    """An editor-modified model would display a stale fit-time joint test line above hand-edited levels."""
    session = EditorSession.from_model(model, terms=["area"], with_se=False)
    session.select_indices("area", [1])
    session.shift("area", 0.35)
    assert "[factor, 3 params" in str(model.summary())
    assert "[factor, 3 params" not in str(session.to_model().summary())


def test_a_summary_prints_where_the_box_characters_do_not_exist(model, monkeypatch):
    """Redirecting ``print(model.summary())`` to a cp1252 output stream on Windows would raise ``UnicodeEncodeError`` instead of using an ASCII box."""
    boxed = str(model.summary())
    written = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(written, encoding="cp1252", newline="\n"))
    print(model.summary(), flush=True)
    text = written.getvalue().decode("cp1252")
    assert [len(row) for row in text.splitlines()] == [len(row) for row in boxed.splitlines()]
    assert re.sub(r"[^\w.()]", "", text) == re.sub(r"[^\w.()]", "", boxed)


def test_a_significant_line_on_thin_levels_is_said():
    """A significant Gamma or Tweedie factor test with fewer than 10 non-zero responses per tested coefficient would miss its warning note in ``summary()`` or ``metrics().summary()``, or a well-populated or Gaussian fit would display it falsely."""
    cases = [  # family, rows, share of rows with a non-zero response, told
        ("gamma", 200, 1.0, True),
        ("gamma", 2000, 1.0, False),
        (sg.Tweedie(p=1.5), 1000, 0.2, True),
        ("gaussian", 200, 1.0, False),
    ]
    for family, rows, claimed, told in cases:
        level = np.arange(rows) % 40
        X = pd.DataFrame({"site": level.astype(str)})
        y = np.random.default_rng(3).gamma(2.0, np.exp(level % 2), rows)
        y *= np.arange(rows) < claimed * rows
        fit = sg.SuperGLM(family, terms=[sg.cat("site")], selection_penalty=0.0).fit(X, y)
        for table in (fit.summary(), fit.metrics(X, y).summary()):
            assert _tests(table)["site"].wald_p < 0.05
            said = re.sub(r"\W+", " ", str(table))
            assert ("site 5 1 non zero responses" in said) == told
            assert ("drop1" in said) == told


@pytest.mark.parametrize("model_has", ["variance component", "interaction"])
def test_a_thin_line_drop1_cannot_test_is_sent_elsewhere(model_has):
    """The thin-factor note would recommend ``drop1()`` for an interaction cell test or a model containing a random effect, where ``drop1()`` cannot test that term on its own."""
    row = np.arange(200)
    X = pd.DataFrame({"a": (row % 5).astype(str), "b": (row // 5 % 8).astype(str)})
    X["site"], X["h"] = (row % 40).astype(str), (row % 7).astype(str)
    y = np.random.default_rng(3).gamma(2.0, np.exp(1.3 * (row % 40 % 2)))
    if model_has == "interaction":
        factors = {"a": sg.Categorical(), "b": sg.Categorical()}
        fit = sg.SuperGLM("gamma", features=factors, interactions=[("a", "b")]).fit(X, y)
    else:
        fit = sg.SuperGLM("gamma", terms=[sg.cat("site"), sg.re("h")]).fit_reml(X, y)
    said = re.sub(r"\W+", " ", str(fit.summary()))
    assert "non zero responses" in said and "held out" in said
    assert "drop1" not in said
