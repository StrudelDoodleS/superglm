"""Tests for the structured report displayed by ``SuperLSS.summary()`` and the summary DataFrame underneath it."""

from __future__ import annotations

import copy
import dataclasses
import io
import math
import pickle
import re
import sys
import warnings
from html import escape

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import superglm as sg
from superglm.distributional import summary_table

ROWS = 1500
BANDS = ["0", "1-3", "4-6", "7+"]
HELD = sg.Constraint.fit
# Baseline covariate values at every term's base level or knot.
BASE = {
    "age": 30.0,
    "miles": 5.0,
    "power": 4.0,
    "value": 0.0,
    "area": "A",
    "gas": "Regular",
    "band": "0",
    "broker": "b0",
    "team": "p",
}
# Maps each term name to the covariate change represented by a printed level, cell, slope or knot.
MOVED = {
    "area": lambda name: {"area": name},
    "gas": lambda name: {"gas": name},
    "band": lambda name: {"band": name},
    "power": lambda name: {"power": float(name.removeprefix("at "))},
    "value": lambda name: {"value": 1.0},
    "area:gas": lambda name: dict(zip(("area", "gas"), name.split(", "), strict=True)),
    "value:area": lambda name: {"value": 1.0, "area": name},
}


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def _ordered(**options):
    order = sg.OrderedCategorical(
        order=BANDS, specials=["Unknown"], base="0", basis=sg.Spline(k=4), **options
    )
    return sg.term("band", order)


def _gaussian(X, y, *location, scale=(), **options):
    family = sg.GaussianLS()
    model = sg.SuperLSS(family, family.location(*location), family.scale(*scale))
    return _quiet(model.fit_reml, X, y, **options)


@pytest.fixture(scope="module")
def book():
    rng = np.random.default_rng(11)
    X = pd.DataFrame(
        {
            "age": rng.integers(18, 81, ROWS).astype(float),
            "miles": rng.uniform(1.0, 9.0, ROWS).round(2),
            "power": rng.integers(4, 13, ROWS).astype(float),
            "value": rng.uniform(0.0, 2.0, ROWS).round(2),
            "area": rng.choice(list("ABCD"), ROWS, p=[0.4, 0.3, 0.2, 0.1]),
            "gas": rng.choice(["Diesel", "Regular"], ROWS),
            "band": rng.choice([*BANDS, "Unknown"], ROWS),
            "broker": rng.choice([f"b{i}" for i in range(8)], ROWS),
            "team": rng.choice(list("pqr"), ROWS),
        }
    )
    X = X[(X["area"] != "D") | (X["gas"] != "Diesel")].reset_index(drop=True)
    log_mean = (
        0.4 * np.sin(X["age"] / 12.0)
        + 0.3 * (X["age"] >= 40.0)
        + 0.05 * X["power"]
        + X["area"].map({"A": 0.0, "B": 0.3, "C": -0.2, "D": 0.5})
        + X["band"].map({"0": 0.0, "1-3": 0.1, "4-6": 0.2, "7+": 0.4, "Unknown": 0.7})
        + 0.2 * X["value"] * (X["area"] != "B")
        + 0.05 * X["miles"] * (X["gas"] == "Diesel")
    )
    return X, np.exp(log_mean) * rng.gamma(4.0, 0.25, len(X))


@pytest.fixture(scope="module")
def every_kind(book):
    """Fitted Gamma SuperLSS model combining all supported term kinds, with level E and cell (D, Diesel) absent."""
    X, y = book
    area = sg.cat("area", base="A", levels=list("ABCDE"))
    gas, miles = sg.cat("gas", base="Regular"), sg.s("miles", k=5)
    value = sg.term("value", sg.Numeric())
    family = sg.GammaLS()
    mean = family.mean(
        sg.s("age", k=6).jump(at=40),
        miles,
        area,
        gas,
        _ordered(),
        sg.term("power", sg.Piecewise(breaks=[6, 9], base=4.0)),
        value,
        sg.re("broker"),
        sg.interaction(area, gas),
        sg.interaction(value, area),
        sg.interaction(miles, gas),
        sg.interaction(sg.FactorSmooth("miles", group="team", basis="fs", k=5)),
    )
    return _quiet(sg.SuperLSS(family, mean, family.scale(gas)).fit_reml, X, y)


def _lines(table, parameter=0):
    return table._report.parameters[parameter].lines


def _said(table, parameter=0):
    """Return the stripped lines inside the text summary box."""
    return [row.strip("║ ") for row in str(table).splitlines()]


@pytest.mark.parametrize("covariance", ["fixed", "corrected"])
def test_every_printed_value_is_term_contributions(every_kind, book, covariance):
    """Printed level, cell, slope, knot, numeric and intercept estimates or standard errors would disagree with ``term_contributions()``."""
    table = every_kind.summary(covariance=covariance)
    text, html = str(table), table._repr_html_()
    term, asked = None, []
    for line in _lines(table):
        if line.kind in ("test", "value") and not line.under:
            term = line.name
        if line.kind == "value" and term in MOVED:
            asked.append((term, line, {**BASE, **MOVED[term](line.name)}))
    assert {term for term, _, _ in asked} == set(MOVED)
    rows, base = pd.DataFrame([row for _, _, row in asked]), pd.DataFrame([BASE])
    options = {"se_fit": True, "covariance": covariance}
    effects, errors = _quiet(every_kind.term_contributions, rows, reference=base, **options)
    # Each area has a per-level slope in value, so its levels are printed at average value.
    average = {"value": book[0]["value"].mean()}
    whole, its = _quiet(
        every_kind.predict_link, rows.assign(**average), reference=base.assign(**average), **options
    )
    for i, (term, line, _) in enumerate(asked):
        coef, se = effects["mean", term].iloc[i], errors["mean", term].iloc[i]
        if term == "area":
            coef, se = whole["mean"].iloc[i], its["mean"].iloc[i]
        if line.words == "base":
            assert coef == 0.0
        elif line.words:
            assert np.isnan(se) and np.isfinite(coef)
        else:
            assert abs(line.coef - coef) < 1e-9 * se and line.se == pytest.approx(se, rel=1e-9)
            ends = [f"{end:.3f}" for end in (coef - 1.959964 * se, coef + 1.959964 * se)]
            assert list(line.figures[:2] + line.figures[-2:]) == [f"{coef:.4f}", f"{se:.4f}", *ends]
            drawn = " +".join(re.escape(part) for part in (line.name, *line.figures) if part)
            assert re.search(rf"^║ +{drawn}", text, re.MULTILINE)
            cells = "".join(f"<td>{escape(part)}</td>" for part in line.figures)
            assert re.search(rf"<td>(<b>)?{re.escape(line.name)}(</b>)?</td>{cells}", html)
    effects, errors = every_kind.term_contributions(rows[:1], reference=None, **options)
    first, at = _lines(table)[0], ("mean", "Intercept")
    assert first.name == "Intercept"
    assert (first.coef, first.se) == pytest.approx((effects[at][0], errors[at][0]), rel=1e-9)
    assert ("Errors:" in text) == ("allow for smoothing" in text) == (covariance == "corrected")


def test_every_level_and_cell_is_there_and_an_empty_one_says_so(every_kind):
    """The text report would exceed 80 columns, drop a level or cell, or fail to disclose absent levels and omitted interaction cells."""
    table = every_kind.summary()
    lines, words = _lines(table), {}
    for line in lines:
        if line.kind == "test":
            words[line.name] = names = []
        elif line.kind == "value" and line.under:
            names.append((line.name, line.words))
    empty = "no training rows: read as the base"
    assert words["area"] == [("A", "base"), ("B", ""), ("C", ""), ("D", ""), ("E", empty)]
    assert words["band"] == [(name, "base" if name == "0" else "") for name in BANDS]
    assert words["special levels"] == [("Unknown", "")]
    assert any("ordered levels' average" in line.words for line in lines if line.kind == "note")
    assert [name for name, _ in words["area:gas"]] == ["B, Diesel", "C, Diesel"]
    rows = _said(table)
    assert {len(row) for row in str(table).splitlines()} == {80}
    assert "1 cell has no coefficient and is read as 0: D, Diesel" in rows


def test_a_test_line_has_the_figures_of_the_tables_row(every_kind):
    """Term test lines or single-coefficient lines in the report would disagree with the underlying summary table rows."""
    table = every_kind.summary()
    heads = [
        line
        for parameter in table._report.parameters
        for line in parameter.lines
        if line.kind == "test" or (line.kind == "value" and not line.under)
    ]
    rows = table[~table["term"].str.contains("jump")]
    assert len(heads) == len(rows)
    for line, row in zip(heads, rows.itertuples(), strict=True):
        if line.kind == "value":
            assert (line.coef, line.se) == (row.estimate, row.se)
            continue
        rank = f"{row.rank:.1f}".removesuffix(".0")
        p = "p <0.001" if row.p_value < 0.001 else f"p = {row.p_value:.3f}"
        # An "fs" term reports its simulated likelihood ratio rather than a chi-square test.
        law = "simulated likelihood ratio" if row.term.endswith(":fs") else f"chi2({rank})"
        assert line.words.endswith(f"{law} = {row.statistic:,.1f}, {p}")
    (jump,) = [line for line in _lines(table) if line.name == "jump at 40"]
    assert jump.under and jump.words == ""
    assert (jump.coef, jump.se) == tuple(table.loc[2, ["estimate", "se"]])


def test_the_frame_is_the_plain_table(every_kind, book):
    """``SuperLSS.summary()`` would disagree with ``summary_table()``, leak its subclass through pandas operations or pickling, or break frame comparisons."""
    table = every_kind.summary()
    saved = pd.DataFrame(table)
    assert isinstance(table, pd.DataFrame) and str(table).startswith("╔")
    assert_frame_equal(
        saved, summary_table(every_kind._require_fitted(), book[0]), check_exact=True
    )
    made = [
        table.copy(),
        table[table["edf"] > 1.0],
        table.round(3),
        table.head(2),
        table.assign(x=1),
        pd.concat([table, table]),
        copy.deepcopy(table),
        pickle.loads(pickle.dumps(table)),
    ]
    assert {type(frame) for frame in made} == {pd.DataFrame}
    assert_frame_equal(made[-1], saved, check_exact=True)
    assert_frame_equal(table, saved)
    assert_frame_equal(saved, table)
    assert table.compare(saved).empty
    assert table.compare(saved.assign(edf=0.0)).columns.levels[0].tolist() == ["edf"]


def test_a_changed_table_shows_itself(every_kind):
    """Modifying a returned summary DataFrame in place would hide the user's changes behind the stale report display."""
    for change in (
        lambda table: table.insert(0, "mine", 1.0),
        lambda table: table.__setitem__("edf", 0.0),
    ):
        table = every_kind.summary()
        plain = pd.DataFrame(table)
        assert repr(table).startswith("╔") and table._repr_html_() != plain._repr_html_()
        change(table)
        change(plain)
        assert repr(table) == repr(plain) and table._repr_html_() == plain._repr_html_()


def test_the_displays_that_cannot_show_the_report_show_the_table(every_kind, monkeypatch):
    """Disabling notebook HTML display would still emit HTML, or redirecting ``print(summary)`` to a cp1252 file on Windows would crash instead of printing the plain table."""
    table = every_kind.summary()
    with pd.option_context("display.notebook_repr_html", False):
        assert table._repr_html_() is None
    narrow = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", narrow)
    print(table)
    narrow.flush()
    printed = narrow.buffer.getvalue().decode("cp1252")
    assert printed.split() == pd.DataFrame(table).to_string().split()


def test_a_model_from_a_file_prints_the_same_report(every_kind, book):
    """A pickled and reloaded model would print a different summary report from the original fit."""
    loaded = pickle.loads(pickle.dumps(every_kind))
    assert str(loaded.summary(X_train=book[0])) == str(every_kind.summary())
    assert str(loaded.summary(X_train=book[0])).startswith("╔")


def test_a_frame_without_rows_is_refused_by_name(every_kind, book):
    """Passing an empty ``X_train`` DataFrame to ``summary()`` would fail with an opaque NumPy reduction error instead of naming the empty frame."""
    with pytest.raises(ValueError, match="the frame has no rows"):
        every_kind.summary(X_train=book[0].iloc[:0])


def test_a_changed_coefficient_is_marked_by_hand(every_kind):
    """Hand-edited coefficients would hide the original fitted estimate or alter the untouched lines and fit-time errors."""
    fitted = every_kind._require_fitted()
    beta = np.array(fitted.coefficients)
    beta[fitted.layout.term_slices["mean:area"].start] += 0.25
    edited = every_kind._with_revised_coefficients(beta, edited_terms=["mean:area"])
    before, after = _lines(every_kind.summary()), _lines(_quiet(edited.summary))
    says = "edited by hand: the test and the errors are the fit's, from before the edit"
    kept = [line for line in after if line.words != says]
    assert len(before) == len(kept) == len(after) - 1
    pairs = zip(before, kept, strict=True)
    ((old, new),) = [
        (old, new) for old, new in pairs if (old.figures, old.words) != (new.figures, new.words)
    ]
    assert old.name == new.name == "B" and new.coef == pytest.approx(old.coef + 0.25)
    assert new.words == f"by hand; the fit gave {old.coef:.4f}, error {old.se:.4f}"
    assert "edited after the fit" in str(_quiet(edited.summary))


@pytest.fixture(scope="module")
def claims():
    """Negative binomial count model where level ``<b>none</b>`` and one interaction cell have all-zero responses."""
    rng = np.random.default_rng(5)
    long = "a level whose name is longer than the column that the names stand in"
    X = pd.DataFrame(
        {
            "use": rng.choice(["<b>none</b>", "work, town", long, "home"], 1200),
            "gas": rng.choice(["Diesel", "Regular"], 1200),
        }
    )
    y = rng.poisson(1.2, 1200).astype(float)
    y[(X["use"] == "<b>none</b>") | ((X["use"] == long) & (X["gas"] == "Diesel"))] = 0.0
    use, gas = sg.cat("use", base="home"), sg.cat("gas", base="Regular")
    family = sg.NegativeBinomialLS()
    mean = family.mean(use, gas, sg.interaction(use, gas))
    return _quiet(sg.SuperLSS(family, mean, family.theta(gas)).fit, X, y), long, (X, y)


def test_a_level_without_a_claim_has_no_error_and_no_part_in_the_test(claims):
    """A separated level or interaction cell would display a bogus standard error or fail to report how many separated entries were excluded from the joint test."""
    model, long, _ = claims
    table = model.summary()
    said = "\n".join(_said(table))
    assert re.search(r"^<b>none</b> +-\d+\.\d+ +SEP: no finite estimate$", said, re.MULTILINE)
    assert "the test leaves out 1 level marked SEP, with no finite estimate" in said
    cells = [line for line in _lines(table) if line.words == "SEP: no finite estimate"][1:]
    assert f"{long}, Diesel" in [line.name for line in cells]
    assert f"the test leaves out {len(cells)} cell" in said
    assert "'work, town', Diesel" in said  # Quote levels containing ", " so cells stay unambiguous.


def test_a_level_reads_as_its_relativity_in_the_rating_table(claims):
    """Printed level coefficients would not match rating-table relativities (``exp(coef)`` for ``mean`` and ``exp(-coef)`` for ``theta`` overdispersion)."""
    model, _, rows = claims
    table = model.summary()
    blocks = _quiet(model.rating_table_payload, *rows).blocks()
    for at, key, sign in ((0, "mean:gas", 1.0), (1, "theta:gas", -1.0)):
        filed = blocks[key].table.set_index("gas")["Relativity"]
        (diesel,) = [line for line in _lines(table, at) if line.name == "Diesel"]
        assert math.exp(sign * diesel.coef) == pytest.approx(filed["Diesel"], rel=1e-9)


def test_a_tweedie_power_is_printed_on_its_own_scale():
    """A Tweedie ``SuperLSS`` summary would show the power intercept only on the bounded link scale instead of also printing the fitted power between 1 and 2 in the heading."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"g": rng.choice(list("ab"), 1000)})
    y = np.array([rng.gamma(2.0, 500.0, k).sum() for k in rng.poisson(0.5, 1000)])
    model = _quiet(sg.SuperLSS(sg.TweedieLSS(), mean=[sg.cat("g")]).fit, X, y)
    power = model.predict_parameters(X)["power"].iloc[0]
    assert f"power {power:.3f}" in " ".join(_said(model.summary(), 2))


def test_names_are_escaped_and_a_long_one_stands_above_its_figures(claims):
    """HTML special characters in level names would render unescaped, or long level names would overflow 80 columns instead of wrapping above their figures."""
    model, long, _ = claims
    table = model.summary()
    html, rows = table._repr_html_(), str(table).splitlines()
    assert "&lt;b&gt;none&lt;/b&gt;" in html and "<b>none</b>" not in html
    assert max(map(len, rows)) == 80
    at = next(i for i, row in enumerate(_said(table)) if row == long)
    assert re.fullmatch(r"║ +-?\d\.\d{4} .*║", rows[at + 1])


def test_a_fit_that_stopped_early_says_so_once(book):
    """An unconverged fit would repeat its non-convergence notice on every term instead of flagging ``Converged: NO`` and showing the warning once at the top."""
    X, y = book
    model = _gaussian(X, y, sg.s("age", k=6), sg.cat("area"), max_reml_iter=1)
    table = model.summary()
    assert table["note"].str.contains("fit not converged").all()
    text = str(table)
    assert text.count("Fit not converged") == 1 and "fit not converged" not in text
    assert re.search(r"Converged: +NO ", text)
    assert "class='warn'>Fit not converged" in table._repr_html_()


@pytest.mark.parametrize("how", ["truncated", "censored"])
def test_a_fit_to_cut_rows_says_what_its_parameters_describe(book, how):
    """A fit with truncated or censored rows would omit its cut-row notice, making parameter descriptions read as describing the cut rows rather than the uncut response."""
    X, y = book
    kept, family = y > 0.5, sg.GammaLS()
    options = {"truncation": (0.5, None)} if how == "truncated" else {"censored": y >= 3.0}
    rows, response = (X[kept], y[kept]) if how == "truncated" else (X, np.minimum(y, 3.0))
    model = sg.SuperLSS(family, family.mean(sg.cat("area")), family.scale())
    count = len(response) if how == "truncated" else int((y >= 3.0).sum())
    text = str(_quiet(model.fit, rows, response, **options).summary())
    assert f"{count:,} {how} rows" in text and "uncut" in text


def test_a_place_found_on_the_rows_has_no_test(book):
    """A searched change point would display invalid z-values or intervals, a constrained curve would omit its binding-checkpoint count, or unavailable corrected errors would repeat on every term."""
    X, y = book
    model = _gaussian(
        X,
        y,
        sg.s("age", k=5).jump(at=sg.change_point(within=(35, 45))),
        sg.term("power", sg.Piecewise(breaks=[sg.change_point(within=(6, 10))])),
        sg.s("value", k=5, constraint=HELD.decreasing),
    )
    table = model.summary()
    lines = _lines(table)
    (jump,) = [line for line in lines if line.name.startswith("jump at")]
    assert jump.words == "no test: place found on these rows" and len(jump.figures) == 2
    row = table[table["term"].str.startswith("age[jump at")].iloc[0]
    assert (jump.coef, jump.se) == (row["estimate"], row["se"])
    assert any(line.words == "no test: a break was found on these rows" for line in lines)
    knots = [line for line in lines if line.name.startswith("at ") and line.words != "base"]
    assert knots and {len(line.figures) for line in knots} == {2}
    assert re.search(r"held to decreasing: [1-9]\d* of \d+ checkpoints bind", str(table))
    text = str(_quiet(model.summary, covariance="corrected"))
    assert text.count("corrected covariance unavailable: fixed shown") == 1
    assert "allow for smoothing" not in text
    state = model._require_fitted().fit_state
    unruled = dataclasses.replace(state.shape_fit, unruled=True)
    object.__setattr__(state, "shape_fit", unruled)
    assert "decreasing could not be applied" in str(model.summary())


def test_two_factors_that_say_the_same_have_no_errors(book):
    """Collinear factors would display spurious level errors or joint tests instead of marking levels undetermined and printing ``no test``."""
    X, y = book
    twins = X.assign(zone=X["area"].str.lower())
    table = _gaussian(twins, y, sg.cat("area", base="A"), sg.cat("zone", base="a")).summary()
    lines = _lines(table)
    levels = [line for line in lines if line.under and line.words != "base"]
    assert len(levels) == 6
    assert {line.words for line in levels} == {"not determined by the training rows"}
    assert all(line.words.endswith("no test") for line in lines if line.kind == "test")
    assert str(table).count("no test: the training rows do not tell it from the other") == 2


def test_a_factor_with_one_level_held_out_prints_the_test_of_the_others(book):
    """A factor with one level dropped on its own would print ``no test`` instead of testing the remaining levels and noting how many were left out."""
    X, _ = book
    rng = np.random.default_rng(3)
    rows = X.assign(area=rng.choice(["A", "B", "C"], len(X)))
    zero = rng.random(len(X)) < rows["area"].map({"A": 0.3, "B": 0.35, "C": 0.0})
    y = np.where(zero, 0, rng.poisson(1.5, len(X)))
    y[(rows["area"] == "C") & (y == 0)] = 1
    model = _quiet(sg.SuperLSS(sg.ZIP(), extra_zero=[sg.cat("area", base="A")]).fit_reml, rows, y)
    table = model.summary()
    test = model.term_test("extra_zero", "area")
    words = {line.name: line.words for line in _lines(table, 1) if line.kind != "note"}
    assert test.rank == 1.0
    assert words["area"] == f"3 levels, chi2(1) = {test.statistic:.1f}, p = {test.p_value:.3f}"
    assert (words["B"], words["C"]) == ("", "not determined by the training rows")
    assert "the test leaves out 1 level not determined by the training rows" in str(table)


@pytest.mark.pins_behaviour
def test_a_broken_line_beside_the_curves_of_a_thin_level(book):
    """Piecewise knots beside an ``sz`` factor smooth would miss the shared smooth contribution or show a test when a group's curve is undetermined.

    Pins the summary report for an unbounded severity fit where unidentified curves remain.
    """
    X, y = book
    # Two of three teams sit at one value each, leaving only one curve, so all three keep curves and two remain unidentified.
    thin = X.assign(power=X["team"].map({"q": 6.0, "r": 8.0}).fillna(X["power"]))
    line = sg.term("power", sg.Piecewise(breaks=[6, 9], base=4.0))
    smooth = sg.interaction(sg.FactorSmooth("power", group="team", basis="sz", k=5))
    for frame in (X, thin):
        model = _gaussian(frame, y, line, smooth)
        knots = [line for line in _lines(model.summary()) if line.name.startswith("at ")]
        rows = pd.DataFrame({**BASE, "power": [float(line.name[3:]) for line in knots]})
        effects, errors = _quiet(
            model.term_contributions, rows, reference=rows.iloc[[0]], se_fit=True
        )
        want, se = effects["location", "power"].to_numpy(), errors["location", "power"].to_numpy()
        np.testing.assert_allclose([line.coef for line in knots], want, atol=1e-9)
        shown = [line.se if not line.words or line.words == "base" else np.nan for line in knots]
        np.testing.assert_allclose(shown, se, rtol=1e-9)
        assert ("no test" in str(model.summary())) == (frame is thin)


@pytest.mark.parametrize("missing", ["level", "average"])
def test_a_blanks_level_stands_once_under_its_term(book, missing):
    """A term's ``(missing)`` line would duplicate or disagree with ``term_inference(...).missing``, appear under ``missing="average"``, or fail to fold a 31-level factor in HTML."""
    X, y = book
    rng = np.random.default_rng(3)
    gone = {name: rng.random(len(X)) < 0.05 for name in ("age", "value", "area", "band")}
    blank = X.assign(**{name: X[name].mask(at) for name, at in gone.items()})
    blank["many"] = [f"m{int(v):02d}" for v in np.arange(len(X)) % 31]
    model = _gaussian(
        blank,
        y,
        sg.s("age", k=5, missing=missing),
        sg.term("value", sg.Numeric(missing=missing)),
        sg.cat("area", base="A", missing=missing),
        _ordered(missing=missing),
        scale=[sg.cat("many")],
    )
    table = model.summary()
    lines = _lines(table)
    levels = [line for line in lines if line.name == "(missing)"]
    if missing == "average":
        assert levels == []
        return
    found = [
        model.term_inference("location", name, simultaneous=False).missing
        for name in ("age", "value", "area", "band")
    ]
    want = [(level.log_relativity, level.se_log_relativity) for level in found]
    np.testing.assert_allclose([(line.coef, line.se) for line in levels], want, rtol=1e-9)
    # A numeric term's blank-row level is measured from 0 and omits z- and p-values.
    assert [line.figures[2:4] == ("", "") for line in levels] == [False, True, False, False]
    html = table._repr_html_()
    assert html.count("<details>") == 1 and "show 31 lines" in html
    assert sum(line.under for line in _lines(table, 1)) == 31


def test_both_summaries_name_terms_the_rows_cannot_tell_apart():
    """When two factors cannot be told apart on the training rows, both ``SuperGLM.summary()`` and ``SuperLSS.summary()`` name the pair and stay silent for unrelated or distinct factors."""
    rng = np.random.default_rng(8)
    fleet, moved = rng.random(3000) < 0.2, rng.random(3000) < 0.1
    X = pd.DataFrame(
        {"use": np.where(fleet, "company", "private"), "area": rng.choice(list("AB"), 3000)}
    )
    y = rng.gamma(2.0, np.exp(0.3 * fleet) / 2.0)
    said = "use and ncd: terms the training rows cannot tell apart"
    for other, named in ((fleet, ["use", "ncd"]), (fleet ^ moved, [])):
        X["ncd"] = np.where(other, "none", "earned")
        terms, family = [sg.cat(name) for name in ("use", "ncd", "area")], sg.GammaLS()
        lss = _quiet(sg.SuperLSS(family, family.mean(*terms), family.scale()).fit, X, y).summary()
        glm = sg.SuperGLM(family="gamma", link="log", selection_penalty=0.0, terms=terms).fit(X, y)
        own = glm.summary()
        for shown in (str(lss), lss._repr_html_(), str(own), own._repr_html_()):
            assert (said in shown) is bool(named) and "area: terms" not in shown
        assert list(lss["term"][lss["note"].str.contains(said)]) == named
