"""Tests for blank values (``missing=``) in ``SuperLSS`` summary and term-inference reports.

References: ``predict_parameters``, manual indicator twins for standard errors, and non-blank
fits for the main curve.
"""

import json

import numpy as np
import openpyxl
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional import GammaLS, GaussianLS
from superglm.distributional import terms as lss_terms
from superglm.distributional.posterior import posterior_covariance
from superglm.distributional.prediction_design import build_joint_prediction_design

from .test_missing_level import EITHER, NUMBER, SMOOTH, book, by_hand, in_turn, model, warned
from .test_missing_level_factors import bands
from .test_missing_level_lss import counts, severity
from .test_missing_level_reports import FACTOR, FACTORS, LEVEL, NUMBERS, notes

PARAMETERS = "mean", "scale"


def on(parameter, *terms, discrete=False):
    """Build a ``GammaLS`` model with ``terms`` on ``parameter`` and ``cat('area')`` on mean."""
    family = GammaLS()
    mean, scale = (terms if name == parameter else () for name in PARAMETERS)
    return sg.SuperLSS(
        family, family.mean(*mean, sg.cat("area")), family.scale(*scale), discrete=discrete
    )


def error(model, parameter, at, against):
    """Return the posterior error of the predictor at ``at`` minus its mean on ``against``."""
    fitted = model._require_fitted()
    frame = pd.concat([at, against], ignore_index=True)
    joint = build_joint_prediction_design(frame, fitted.compiled_predictors, fitted.layout)
    design = joint.local[parameter]
    contrast = design[0] - design[1:].mean(axis=0)
    (own,) = (p.coefficient_slice for p in fitted.layout.predictors if p.name == parameter)
    return float(np.sqrt(contrast @ posterior_covariance(fitted)[own, own] @ contrast))


def summary_row(model, parameter, term):
    table = model.summary()
    (row,) = table[(table.parameter == parameter) & (table.term == term)].itertuples()
    return row


@in_turn("kind, missing, parameter, discrete", NUMBERS, PARAMETERS, EITHER)
def test_a_number_terms_level_is_one_number_in_every_report(kind, missing, parameter, discrete):
    """Number-term blank levels and errors agree across ``term_inference``, ``summary``, and ``predict_parameters``.

    For a linear slope, the level is reported against 0 without a Wald test and paired with its
    ratio against the training average in the summary note.
    """
    X, _, _ = book()
    y, term = severity(X), NUMBER[kind](missing=missing)
    fitted = on(parameter, term, discrete=discrete).fit_reml(X, y)
    found = fitted.term_inference(parameter, "age", n_points=60)
    average = float(X.age.mean())
    pair = X[:4].assign(age=[np.nan, found.x[31], 0.0, average], area="A")
    eta = np.log(fitted.predict_parameters(pair)[parameter].to_numpy())
    level = eta[0] - eta[2] if kind == "slope" else eta[0] - eta[1] + found.effect[31]
    assert found.missing.log_relativity == pytest.approx(level, abs=1e-11)
    assert found.missing.relativity == pytest.approx(np.exp(level))
    if missing == "average":
        assert found.missing.se_log_relativity is None
        assert not fitted.summary().term.str.contains("missing").any()
        return
    twin = on(parameter, NUMBER[kind](), "blank", discrete=discrete).fit_reml(by_hand(X), y)
    at = by_hand(pair[:1])
    valued = by_hand(X[X.age.notna()]).assign(area="A")
    zero, middle, knot = (at.assign(blank=0.0, age=age) for age in (0.0, average, 50.0))
    against = {"slope": zero, "line": knot}.get(kind, valued)
    expected = error(twin, parameter, at, against)
    row = summary_row(fitted, parameter, f"age[{LEVEL}]")
    assert row.estimate == pytest.approx(level, abs=1e-11)
    assert (found.missing.se_log_relativity, row.se) == pytest.approx((expected,) * 2, rel=1e-5)
    if kind != "slope":
        assert (row.statistic, row.rank) == pytest.approx(((row.estimate / row.se) ** 2, 1.0))
        return
    assert np.isnan([row.statistic, row.rank, row.p_value]).all()
    own, se = found.missing.log_against_average, found.missing.se_against_average
    assert own == pytest.approx(eta[0] - eta[3], abs=1e-11)
    assert se == pytest.approx(error(twin, parameter, at, middle), rel=1e-5)
    low, high = np.exp([own - 1.959964 * se, own + 1.959964 * se])
    assert f"{average:.6g}: {np.exp(own):.4g} ({low:.4g} to {high:.4g})" in row.note


@in_turn("kind, missing, parameter", FACTORS, PARAMETERS)
def test_a_factors_level_is_one_number_in_every_report(kind, missing, parameter):
    X, _, _ = bands()
    y, term = np.random.default_rng(4).gamma(3.0, 0.3, len(X)), FACTOR[kind](missing=missing)
    X["area"] = np.where(np.arange(len(X)) % 2, "A", "B")
    fitted = on(parameter, term).fit_reml(X, y, reml_tol=1e-9)
    found = fitted.term_inference(parameter, "region")
    pair = X[:2].assign(region=[None, "3"], area="A")
    eta = np.log(fitted.predict_parameters(pair)[parameter].to_numpy())
    assert found.levels[-1] == LEVEL
    reports = np.array([found.missing.log_relativity, found.effect[-1]])
    np.testing.assert_allclose(reports, eta[0] - eta[1], atol=1e-11)
    if missing == "average":
        assert found.missing.se_log_relativity is None and np.isnan(found.se[-1])
        assert np.isfinite(found.se[:-1]).all() and np.isfinite(found.upper_simultaneous[0])
        return
    hand = X.assign(region=X.region.fillna("3"), blank=X.region.isna() * 1.0)
    twin = on(parameter, FACTOR[kind](), "blank").fit_reml(hand, y, reml_tol=1e-9)
    level = hand[:1].assign(region="3", blank=1.0)
    expected = error(twin, parameter, level, level.assign(blank=0.0))
    errors = np.array([found.missing.se_log_relativity, found.se[-1]])
    np.testing.assert_allclose(errors, expected, rtol=1e-5)
    if kind != "factor":
        row = summary_row(fitted, parameter, f"region[{LEVEL}]")
        assert (row.estimate, row.se) == pytest.approx((reports[0], errors[0]), rel=1e-10)
        assert row.statistic == pytest.approx((row.estimate / row.se) ** 2)


@pytest.mark.parametrize("kind", ["points", "polynomial"])
def test_the_only_terms_curve_prints_as_on_the_rows_with_a_value(kind):
    """A free blank level on every parameter leaves the main curve's summary and inference unchanged.

    Estimates, standard errors, EDF, and tests match fitting on the non-blank rows alone.
    """
    X, _, _ = book()
    y, family, seen = severity(X), GammaLS(), X.age.notna().to_numpy()
    numbers, simulated = [], []
    for keep, option in ((np.ones(len(X), dtype=bool), {"missing": "level"}), (seen, {})):
        term = NUMBER[kind](**option)
        fitted = sg.SuperLSS(family, family.mean(term), family.scale(term))
        fitted = fitted.fit_reml(X[keep], y[keep], reml_tol=1e-9)
        table = fitted.summary()
        table = table[table.term.str.contains("age") & ~table.term.str.contains("missing")]
        part = [table[["edf", "statistic", "rank", "p_value", "estimate", "se"]].to_numpy()]
        for parameter in PARAMETERS:
            found = fitted.term_inference(parameter, "age")
            part += [found.effect, found.se, found.upper, found.edf]
            part.append([(point.size, point.se) for point in found.points])
            simulated.append(found.critical_value)
        numbers.append(np.concatenate([np.ravel(np.asarray(v, dtype=float)) for v in part]))
    np.testing.assert_allclose(numbers[0], numbers[1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(simulated[:2], simulated[2:], rtol=0.05)


def test_a_number_the_data_do_not_determine_has_no_error():
    """Two numeric terms blank on opposite rows in ``SuperLSS`` withhold both blank standard errors and advise ``"average"`` on one of them."""
    X, y, _ = book()
    rng = np.random.default_rng(3)
    X["fleet"] = np.where(X.age.isna(), rng.uniform(1.0, 9.0, len(X)), np.nan)
    terms = NUMBER["cr"](missing="level"), sg.s("fleet", k=5, missing="level")
    fitted, _, _ = warned(lambda: counts(*terms).fit_reml(X, y))
    for name in ("age", "fleet"):
        found = fitted.term_inference("mean", name)
        assert np.isnan([found.missing.se_log_relativity, found.missing.ci_lower]).all()
        assert np.isfinite(found.effect).all()
        row = summary_row(fitted, "mean", f"{name}[{LEVEL}]")
        assert np.isnan([row.se, row.p_value]).all()
        assert "\"average\" on one of 'age', 'fleet'" in row.note


def test_a_slopes_level_beside_its_average_value_without_a_log_link():
    """On an identity link, a slope's blank note reports the additive difference from its average.

    With no log link, ``relativity`` is ``None`` and the summary note stays in parameter units.
    """
    X, _, _ = book()
    y = np.random.default_rng(2).normal(0.02 * X.age.fillna(90.0), 0.3)
    family = GaussianLS()
    slope = NUMBER["slope"](missing="level")
    fitted = sg.SuperLSS(family, family.location(slope), family.scale()).fit(X, y)
    found = fitted.term_inference("location", "age").missing
    pair = X[:2].assign(age=[np.nan, found.average])
    own = -np.diff(fitted.predict_parameters(pair).location)[0]
    note = summary_row(fitted, "location", f"age[{LEVEL}]").note
    assert found.relativity is None and f"{found.average:.6g}: {own:.4g} (" in note


def test_two_flags_blank_on_the_same_rows_have_no_error():
    """Two one-level flags blank on the same rows withhold errors and advise dropping one column.

    Because a one-level flag has no average to fall back on, the note never suggests ``"average"``.
    """
    X, y, _ = book()
    X["fleet"] = X["tracker"] = np.where(X.age.isna(), None, "yes")
    flags = [sg.cat(name, missing="level") for name in ("fleet", "tracker")]
    fitted, said = counts(*flags).fit(X, y), notes(model(*flags).fit(X, y))
    for name in ("fleet", "tracker"):
        row = summary_row(fitted, "mean", name)
        found = fitted.term_inference("mean", name).missing.se_log_relativity
        assert np.isnan([found, row.se, row.statistic, row.p_value]).all()
        said.append(row.note)
    for note in said:
        assert "one of 'fleet', 'tracker'" in note and "average" not in note


def test_blank_rows_can_be_the_base_level(tmp_path):
    """Using ``(missing)`` as the base level prints as a reference level in summaries and workbooks.

    Neither class raises a ``KeyError`` or emits a low-level warning note for the reference level.
    """
    X, y, _ = bands()
    y = np.where(X.region.isna(), y // 3, y + 1.0)
    term = sg.cat("region", base=LEVEL, missing="level")
    assert summary_row(counts(term).fit(X, y), "mean", "region").note == ""
    fitted = model(term).fit(X, y)
    assert notes(fitted) == []
    (line,) = (line for line in str(fitted.summary()).splitlines() if f"[{LEVEL}]" in line)
    assert line.split()[2:4] == ["0.0000", "ref"]
    fitted.export_rating_tables(tmp_path / "book.xlsx", X, y)
    sheet = openpyxl.load_workbook(tmp_path / "book.xlsx").worksheets[0]
    (row,) = (row for row in sheet.iter_rows(values_only=True) if LEVEL in row)
    assert row[row.index(LEVEL) + 1] == 1.0


@pytest.mark.parametrize("kind", ["factor", "yes or no"])
def test_a_level_read_against_what_runs_off_has_no_error(kind):
    """A blank level contrasted against a separated base or zero value withholds its standard error and joins notes without ``".;"``."""
    at = np.repeat([0, 1, 2], [500, 200, 120])
    y = np.random.default_rng(42).poisson(np.array([0.0, 1.0, 0.6])[at]).astype(float)
    if kind == "factor":
        values = np.array(["A", "B", None], dtype=object)
        term = sg.cat("region", base="A", missing="level")
    else:
        values, term = np.array([0.0, 1.0, np.nan]), sg.term("region", sg.Numeric(missing="level"))
    X = pd.DataFrame({"region": values[at]})
    fitted, _, _ = warned(lambda: counts(term, separation="warn").fit(X, y))
    level = fitted.term_inference("mean", "region").missing
    assert np.isnan([level.se_log_relativity, level.ci_lower, level.ci_upper]).all()
    row = fitted.summary().query("parameter == 'mean'").iloc[-1]
    assert np.isnan([row.se, row.p_value]).all()
    assert "SEP" in row.note and 'average"' not in row.note and ".;" not in row.note


def test_a_factors_blank_is_read_from_two_rows(monkeypatch):
    """Summarising a categorical blank level evaluates two single rows rather than a full level grid.

    If this fails, ``summary()`` triggers unnecessary predictor-design builds across all levels.
    """
    X, y, _ = bands()
    fitted = counts(sg.cat("region", missing="level")).fit(X, y)
    built, build = [], lss_terms.build_predictor_design
    monkeypatch.setattr(
        lss_terms, "build_predictor_design", lambda *a: built.append(len(a[0])) or build(*a)
    )
    fitted.summary()
    assert built == []


@pytest.mark.parametrize("kind", ["cr", "slope", "factor"])
def test_a_summary_says_what_the_blank_rows_are(kind):
    """``SuperLSS`` summary notes cover absent blanks, zero-response blanks, averages, and holders.

    Observed-versus-expected totals appear only on the first parameter's note, not on ``theta``.
    """
    X, y, _ = book() if kind in NUMBER else bands()
    declare, name = NUMBER.get(kind) or FACTOR[kind], X.columns[0]
    gap = X[name].isna().to_numpy()
    seen = X.assign(**{name: X[name].where(~gap, X[name][~gap].iloc[0])})
    fitted = counts(declare(missing="level")).fit_reml(seen, y)
    assert "no row was blank" in summary_row(fitted, "mean", name).note
    fitted, _, _ = warned(
        lambda: counts(declare(missing="level")).fit_reml(X, np.where(gap, 0.0, y))
    )
    note = summary_row(fitted, "mean", name).note
    assert "no level" in note and ": 0 seen" in note and "come to be blank" in note
    beside = {"theta": (declare(missing="average"),)}
    fitted = counts(declare(missing="average"), "blank", **beside)
    fitted.fit_reml(X.assign(blank=y * 0.1), y)
    expected = fitted.predict(X.assign(blank=y * 0.1))[gap].sum()
    note, later = (summary_row(fitted, on, name).note for on in ("mean", "theta"))
    assert f"{y[gap].sum():.6g} seen, {expected:.6g} expected" in note
    assert "blank rows" in later and "expected" not in later
    flagged = X.assign(flag=np.where(gap, "yes", "no"))
    fitted = counts(declare(missing="level"), sg.cat("flag")).fit_reml(flagged, y)
    assert "level is in 'flag'" in summary_row(fitted, "mean", name).note


def test_a_factors_row_says_whose_interval_lies_low():
    """On a ``SuperLSS`` categorical row, the low-interval note names the blank rows' interval explicitly because no separate ``(missing)`` row appears."""
    X, y, _ = bands()
    y = np.where(X.region.isna() & (np.arange(len(X)) % 8 != 0), 0.0, y)
    fitted = counts(sg.cat("region", missing="level")).fit(X, y)
    note = summary_row(fitted, "mean", "region").note
    assert "come to be blank" in note and "interval of the blank rows" in note


def test_a_summary_says_a_level_stands_on_its_cap():
    X, y, _ = book()
    y = y + 2.0 * X.age.isna()
    cap = sg.Constraint.fit.cap(0.8, 1.25)
    fitted = counts(sg.s("age", **SMOOTH, constraint=cap, missing="level")).fit_reml(X, y)
    row = summary_row(fitted, "mean", f"age[{LEVEL}]")
    assert "on the term's cap" in row.note
    assert row.estimate == pytest.approx(np.log(1.25), abs=1e-6)


def test_a_repaired_terms_level_has_no_error():
    """After post-fit shape repair, the blank level keeps its point estimate and withholds its error.

    Because the interval is withheld, the interval-below-curve note is omitted as well.
    """
    X, y, _ = book()
    y = np.where(X.age.isna() & (np.arange(len(X)) % 8 != 0), 0.0, y)
    curve = {"kind": "ps", "knots": [30.0, 45.0, 60.0], "boundary": (18.0, 80.0)}
    age = sg.s("age", **curve, missing="level", constraint=sg.Constraint.postfit.increasing)
    fitted = counts(age, sg.cat("area")).fit_reml(X, y)
    assert "come to be blank" in summary_row(fitted, "mean", f"age[{LEVEL}]").note
    warned(fitted.apply_shape_postfit)
    found = warned(lambda: fitted.term_inference("mean", "age"))[0].missing
    row = warned(lambda: summary_row(fitted, "mean", f"age[{LEVEL}]"))[0]
    assert np.isnan([found.se_log_relativity, row.se]).all() and np.isfinite(found.relativity)
    assert "come to be blank" not in row.note


def test_a_term_effect_with_a_level_is_plain_json():
    X, _, _ = book()
    fitted = on("mean", NUMBER["cr"](missing="level")).fit_reml(X, severity(X))
    found = fitted.term_inference("mean", "age", n_points=5)
    payload = json.loads(json.dumps(found.to_json(), allow_nan=False))
    assert payload["missing"]["log_relativity"] == found.missing.log_relativity
    assert payload["missing"]["n_rows"] == int(X.age.isna().sum())


@pytest.mark.parametrize("lss", [True, False])
def test_a_blank_level_beside_its_own_slope_is_reported_where_the_others_are(lss):
    """Pin that a fitted blank level with a per-level numeric slope reports at the numeric average.

    Without the fix, ``SuperLSS`` evaluated ``missing`` at 0 (flipping its sign here) and both
    classes compared levels at 0 in the summary note.
    """
    rng, count = np.random.default_rng(42), 900
    blank, number = np.arange(count) % 3 == 0, rng.choice([-1.0, 1.0], count)
    kind = np.where(blank, None, rng.choice(list("abc"), count))
    y = rng.normal(size=count) + blank * (1 + 2 * number)
    slopes = sg.interaction(sg.NumericCategorical("number", "kind"))
    terms = [sg.cat("kind", base="a", missing="level"), sg.term("number", sg.Numeric()), slopes]
    frame = pd.DataFrame({"kind": kind, "number": number + 5.0})
    if lss:
        model = sg.SuperLSS(GaussianLS(), location=terms).fit(frame, y)
        its = model.term_inference("location", "kind", simultaneous=False)
        effect, error = its.effect, its.se
        said = " ".join(model.summary()["note"])
    else:
        model = sg.SuperGLM(family="gaussian", terms=terms).fit(frame, y)
        its = model.term_inference("kind")
        effect, error = its.log_relativity, its.se_log_relativity
        said = " ".join(str(model.summary()).split())
    at, found = list(its.levels).index(LEVEL), its.missing
    assert effect[at] == pytest.approx(1.0, abs=0.3)
    np.testing.assert_allclose(found.log_relativity, effect[at], rtol=1e-9)
    np.testing.assert_allclose(found.se_log_relativity, error[at], rtol=1e-9)
    assert "below every value" not in said


@pytest.mark.parametrize("lss", [True, False])
def test_a_blank_row_that_reads_a_factors_average_reads_its_slopes(lss):
    """An averaged blank row beside per-level slopes is reported as ``predict()`` prices it.

    If this fails, the reported blank row leaves out the levels' slopes and shows the reference
    level's price. One zero-claim blank row is too few for a level and raises no provenance note.
    """
    number = np.append(np.tile([4.0, 6.0], 2000), 5.0)
    kind = np.append(np.repeat(["a", "b"], 2000).astype(object), None)
    y = np.r_[np.ones(2000), np.tile([2.0, 0.0, 2.0, 1.0], 500), 0.0]
    slopes = sg.interaction(sg.NumericCategorical("number", "kind"))
    terms = [sg.cat("kind", base="a", missing="level"), sg.term("number", sg.Numeric()), slopes]
    frame = pd.DataFrame({"kind": kind, "number": number})
    if lss:
        fitted = sg.SuperLSS(sg.PoissonLS(), mean=terms).fit(frame, y)
        its = fitted.term_inference("mean", "kind", simultaneous=False)
        effect, said = its.effect, " ".join(fitted.summary()["note"])
    else:
        fitted = sg.SuperGLM(family="poisson", terms=terms, selection_penalty=0.0).fit(frame, y)
        its = fitted.term_inference("kind")
        effect, said = its.log_relativity, " ".join(str(fitted.summary()).replace("║", " ").split())
    assert "1 blank row" in said and "How did these rows come to be blank" not in said
    blank, base = np.log(fitted.predict(pd.DataFrame({"kind": [None, "a"], "number": 5.0})))
    wanted = [blank - base] * 2
    shown = [effect[list(its.levels).index(LEVEL)], its.missing.log_relativity]
    np.testing.assert_allclose(shown, wanted, rtol=1e-6)
    np.testing.assert_allclose(shown, np.mean(effect[:2]), rtol=1e-6)
