"""Tests for blank values (``missing=``) in ``SuperGLM`` summaries, inference, and relativities.

References: ``predict``, manual indicator twins for standard errors, and non-blank fits for the
main curve.
"""

import re

import numpy as np
import pandas as pd
import pytest

import superglm as sg

from .test_missing_level import (
    EITHER,
    NUMBER,
    OPTION,
    SHORT,
    SMOOTH,
    book,
    by_hand,
    in_turn,
    model,
    warned,
)
from .test_missing_level_factors import BANDS, ORDERED, bands, ordered

LEVEL = "(missing)"
MISSING = pytest.mark.parametrize("missing", OPTION)
FACTOR = {
    **{kind: lambda kind=kind, **o: ordered(kind, **o) for kind in ORDERED},
    "factor": lambda **o: sg.cat("region", base="3", **o),
}


def error(fitted, at, against, weights=None, robust=False):
    """Return the standard error of the linear predictor at ``at`` minus its mean on ``against``."""
    rows = [
        np.hstack([fitted._specs[name].transform(frame[name].to_numpy()) for name in fitted._specs])
        for frame in (at, against)
    ]
    contrast = rows[0][0] - np.average(rows[1], axis=0, weights=weights)
    covariance = fitted._coef_covariance[0]
    if robust:
        covariance = fitted.sandwich_covariance().slope_covariance
    return float(np.sqrt(contrast @ covariance @ contrast))


def row_of(summary, name):
    (row,) = (row for row in summary._coef_rows if row.name == name)
    return row


def printed(fitted, name, **options):
    """Return ``term_inference`` and an array of ``(log_relativity, se)`` across all three report views."""
    found = fitted.term_inference(name, **options)
    frames = found.to_dataframe(), fitted.relativities(with_se=True, **options)[name]
    reports = [(found.missing.log_relativity, found.missing.se_log_relativity)]
    reports += [tuple(frame.iloc[-1][["log_relativity", "se_log_relativity"]]) for frame in frames]
    return found, np.array(reports, dtype=float)


NUMBERS = [*((kind, "level") for kind in SHORT), ("cr", "average"), ("slope", "average")]


@in_turn("kind, missing, discrete", NUMBERS, EITHER)
def test_a_number_terms_level_is_one_number_in_every_report(kind, missing, discrete):
    """Number-term blank levels and errors agree across ``term_inference``, ``relativities``, ``summary``, and ``predict``.

    Under ``missing="average"``, standard errors and intervals are omitted and no summary row is added.
    """
    X, y, rows = book()
    fitted = model(NUMBER[kind](missing=missing), sg.cat("area"), discrete=discrete).fit_reml(
        X, y, **rows
    )
    found, reports = printed(fitted, "age")
    at = 3 if kind == "line" else 70
    value, beside = (1.0, found.log_relativity) if kind == "slope" else (found.x[at], None)
    beside = float(found.log_relativity[at] if beside is None else np.squeeze(beside))
    pair = X[:2].assign(age=[np.nan, value], area="A")
    step = np.log(fitted.predict(pair))
    np.testing.assert_allclose(reports[:, 0], step[0] - step[1] + beside, atol=1e-11)
    assert found.missing.relativity == pytest.approx(np.exp(found.missing.log_relativity))
    names = [row.name for row in fitted.summary()._coef_rows]
    if missing == "average":
        assert np.isnan(reports[1:, 1]).all() and found.missing.se_log_relativity is None
        assert found.missing.ci_lower is None and "age[(missing)]" not in names
        return
    twin = model(NUMBER[kind](), "blank", sg.cat("area"), discrete=discrete)
    twin.fit_reml(by_hand(X), y, **rows)
    live = X.age.notna().to_numpy() & (rows["sample_weight"] > 0.0)
    against, weights = by_hand(X)[live].assign(area="A"), None
    if kind == "polynomial":
        weights = rows["sample_weight"][live]
    elif kind in ("slope", "line"):
        against, weights = against[:1].assign(age=0.0 if kind == "slope" else 50.0), None
    expected = error(twin, by_hand(pair), against, weights)
    np.testing.assert_allclose(reports[:, 1], expected, rtol=1e-7)
    for summary in (fitted.summary(), fitted.metrics(X, y, **rows).summary()):
        row = row_of(summary, "age[(missing)]")
        assert (row.coef, row.se) == pytest.approx(tuple(reports[0]), rel=1e-10)
        assert row.level_n_obs == (X.age.isna() & (rows["sample_weight"] > 0.0)).sum()
        # The blank level row shares the summary group heading of its parent term.
        assert row.group in {other.group for other in summary._coef_rows if other is not row}
    half = 1.959963984540054 * found.missing.se_log_relativity
    ends = np.log([found.missing.ci_lower, found.missing.ci_upper]) - found.missing.log_relativity
    np.testing.assert_allclose(ends, [-half, half])


def test_a_slopes_level_is_not_tested_and_stands_beside_its_average_value():
    """A linear slope's blank row omits z-scores and p-values while its note gives the ratio against the average.

    Testing a blank against value 0 is uninformative; users read the average-value contrast instead.
    """
    X, y, rows = book()
    fitted = model(NUMBER["slope"](missing="level"), sg.cat("area")).fit_reml(X, y, **rows)
    twin = model(NUMBER["slope"](), "blank", sg.cat("area")).fit_reml(by_hand(X), y, **rows)
    level = fitted.term_inference("age").missing
    pair = X[:2].assign(age=[np.nan, level.average], area="A")
    own = -np.diff(np.log(fitted.predict(pair)))[0]
    se = error(twin, by_hand(pair[:1]), by_hand(pair[1:]))
    found = level.log_against_average, level.se_against_average
    assert found == pytest.approx((own, se), rel=1e-7)
    row = row_of(fitted.summary(), f"age[{LEVEL}]")
    assert (row.z, row.p) == (None, None) and row.se > 0.0
    low, high = np.exp([own - 1.959964 * se, own + 1.959964 * se])
    (note,) = notes(fitted)
    assert f"{level.average:.6g}: {np.exp(own):.4g} ({low:.4g} to {high:.4g})" in note
    lines = str(fitted.summary()).splitlines()
    assert not any("*" in line for line in lines if f"age[{LEVEL}]  " in line)


def test_a_slopes_blank_level_is_noted_as_it_acts_on_the_link():
    """Pin summary blank-row notes to the link's action: additive on identity, odds ratio on logit.

    Without this, an identity-link note prints exp(effect) (8.916 for 2.188) instead of the
    added amount.
    """
    rng = np.random.default_rng(3)
    age = np.where(np.arange(900) % 7, rng.uniform(0.0, 4.0, 900), np.nan)
    eta = np.where(np.isnan(age), 1.5, 0.4 * age - 0.5)
    drawn = {
        "gaussian": (eta + rng.normal(0.0, 0.1, 900), float),
        "binomial": ((rng.uniform(size=900) < 1.0 / (1.0 + np.exp(-eta))).astype(float), np.exp),
    }
    for family, (y, acts) in drawn.items():
        term = sg.term("age", sg.Numeric(missing="level"))
        fitted = sg.SuperGLM(family=family, selection_penalty=0.0, terms=[term])
        fitted.fit(pd.DataFrame({"age": age}), y)
        level = fitted.term_inference("age").missing
        own, half = level.log_against_average, 1.959964 * level.se_against_average
        low, high = acts(own - half), acts(own + half)
        (note,) = notes(fitted)
        assert f"{level.average:.6g}: {acts(own):.4g} ({low:.4g} to {high:.4g})" in note


FACTORS = [("curve", "level"), ("free level", "level"), ("factor", "level"), ("factor", "average")]


@pytest.mark.parametrize(("kind", "missing"), FACTORS)
def test_a_factors_level_is_one_number_in_every_report(kind, missing):
    X, y, rows = bands()
    gap = np.flatnonzero(X.region.isna())
    rows["sample_weight"][gap[:2]] = 0.0
    fitted = model(FACTOR[kind](missing=missing), "age").fit_reml(X, y, **rows)
    found, reports = printed(fitted, "region")
    pair = X[:2].assign(region=[None, "3"], age=40.0)
    step = np.log(fitted.predict(pair))
    assert found.levels[-1] == LEVEL
    np.testing.assert_allclose(reports[:, 0], step[0] - step[1], atol=1e-12)
    rows_ = [row.name for row in fitted.summary()._coef_rows]
    if missing == "average":
        assert np.isnan(reports[1:, 1]).all() and f"region[{LEVEL}]" not in rows_
        return
    terms = [FACTOR[kind](), "blank", "age"]
    hand = X.assign(region=X.region.fillna("3"), blank=X.region.isna() * 1.0)
    twin = model(*terms).fit_reml(hand, y, **rows)
    level = hand[:1].assign(region="3", blank=1.0, age=40.0)
    expected = error(twin, level, level.assign(blank=0.0))
    np.testing.assert_allclose(reports[:, 1], expected, rtol=1e-6)
    row = row_of(fitted.summary(), f"region[{LEVEL}]")
    assert (row.coef, row.se) == pytest.approx(tuple(reports[0]), rel=1e-10)
    assert row.level_n_obs == len(gap) - 2 and (row.level_fit == "free") == (kind == "free level")


@pytest.mark.parametrize("kind", ["points", "polynomial", "line"])
def test_a_level_moves_with_a_curve_centred_on_its_grid(kind):
    X, y, rows = book()
    fitted = model(NUMBER[kind](missing="level"), sg.cat("area")).fit_reml(X, y, **rows)
    native, _ = printed(fitted, "age", centering="native")
    found, reports = printed(fitted, "age", centering="mean")
    moved = native.missing.log_relativity - found.centering_shift
    np.testing.assert_allclose(reports[:, 0], moved, atol=1e-12)
    twin = model(NUMBER[kind](), "blank", sg.cat("area")).fit_reml(by_hand(X), y, **rows)
    blank = pd.DataFrame({"age": [50.0], "blank": 1.0, "area": "A"})
    grid = pd.DataFrame({"age": found.x, "blank": 0.0, "area": "A"})
    np.testing.assert_allclose(reports[:, 1], error(twin, blank, grid), rtol=1e-7)


@pytest.mark.parametrize("kind", ["curve", "free level", "factor"])
def test_a_blank_read_at_the_average_does_not_move_the_centre(kind):
    X, y, rows = bands()
    fitted = model(FACTOR[kind](missing="average"), "age").fit_reml(X, y, **rows)
    found, reports = printed(fitted, "region", centering="mean")
    if kind == "factor":
        assert np.mean(found.log_relativity[:-1]) == pytest.approx(0.0, abs=1e-14)
    frame = fitted.relativities(centering="mean", with_se=True)["region"]
    assert frame.log_relativity[:-1].mean() == pytest.approx(0.0, abs=1e-14)
    assert np.isfinite(found.se_log_relativity[:-1]).all()
    six = pd.DataFrame({"region": BANDS, "age": 50.0})
    expected = [error(fitted, six[at : at + 1], six) for at in range(len(BANDS))]
    errors = frame.set_index("level").se_log_relativity[BANDS]
    np.testing.assert_allclose(errors, expected, rtol=1e-6)


@pytest.mark.parametrize("kind", ["cr", "slope", "factor"])
def test_a_levels_robust_error_is_the_twins(kind):
    X, y, rows = book() if kind in NUMBER else bands()
    declare, name = NUMBER.get(kind) or FACTOR[kind], X.columns[0]
    fitted = model(declare(missing="level")).fit_reml(X, y, **rows)
    value, seen = {"slope": 0.0}.get(kind, 50.0) if kind in NUMBER else "3", X[name].notna()
    hand = X.assign(**{name: X[name].where(seen, value)}, blank=1.0 - seen)
    twin = model(declare(), "blank").fit_reml(hand, y, **rows)
    at = hand[:1].assign(**{name: value, "blank": 1.0})
    # Curves contrast against positive-weight non-blank rows; slopes and factors against one value.
    against = hand[seen & (rows["sample_weight"] > 0.0)] if kind == "cr" else at.assign(blank=0.0)
    expected = error(twin, at, against, robust=True)
    robust = fitted.sandwich_covariance()
    _, reports = printed(fitted, name, covariance=robust)
    np.testing.assert_allclose(reports[:, 1], expected, rtol=1e-6)
    row = row_of(fitted.summary(covariance=robust), f"{name}[{LEVEL}]")
    assert row.se == pytest.approx(expected, rel=1e-6)


@MISSING
def test_beside_groups_a_blank_has_the_twins_errors_and_its_cluster_is_said(missing):
    """Beside random effects and factor smooths, blank errors match the manual twin and flag thin clusters.

    Verifies model-based, cluster-robust, and random-effect posterior errors, plus the thin-cluster
    disclosure for ``region``.
    """
    rng = np.random.default_rng(4)
    office = np.repeat(np.arange(20), 40)
    X = pd.DataFrame({"age": rng.uniform(20.0, 70.0, len(office)), "office": office})
    X["make"] = rng.choice(list("KLM"), len(office))
    X["region"] = np.where(office == 3, "one", rng.choice(["A", "B"], len(office)))
    X.loc[::7, "region"] = None
    y = rng.gamma(2.0, np.exp(rng.normal(0.0, 0.4, 20)[office] + 0.3 * X.region.isna()))
    gap, columns = X.region.isna(), pd.get_dummies(X.region, dtype=float)[["B", "one"]]
    if missing == "average":
        columns[gap] = columns[~gap].mean()
    else:
        columns["blank"] = gap * 1.0
    curves = sg.interaction(sg.FactorSmooth("age", group="make", k=5))
    groups = [sg.term("office", sg.RandomEffect()), curves]
    fitted, twin = (
        sg.SuperGLM(family="gamma", selection_penalty=0.0, terms=[*terms, *groups])
        for terms in ([sg.cat("region", base="A", missing=missing)], list(columns))
    )
    hand = X.join(columns)
    fitted.fit_reml(X, y)
    twin.fit_reml(hand, y)
    robust, twins = (each.sandwich_covariance(office) for each in (fitted, twin))
    for own, its in ((None, None), (robust, twins)):
        found = fitted.predict_link(X, se_fit=True, covariance=own)
        expected = twin.predict_link(hand, se_fit=True, covariance=its)
        np.testing.assert_allclose(found, expected, rtol=1e-7)
    found, expected = (each.random_effects("office").table for each in (fitted, twin))
    np.testing.assert_allclose(found.posterior_se, expected.posterior_se, rtol=1e-7)
    assert f"1 of the {len(columns.columns) + 1} levels of 'region'" in robust.message


def test_blanks_grouped_with_a_level_print_that_groups_number():
    """When a grouping merges ``(missing)`` into a level, blanks share that group's estimate with no blank note.

    ``term_inference.missing`` is ``None`` because blanks belong to the merged group rather than a separate level.
    """
    X, y, rows = bands()
    grouping = sg.collapse_levels(X.region, groups={"rest": ["5", LEVEL]})
    term = sg.cat("region", base="3", grouping=grouping, missing="level")
    fitted = model(term, "age").fit_reml(X, y, **rows)
    found = fitted.term_inference("region")
    assert found.missing is None and not notes(fitted)
    table = found.to_dataframe().set_index("level").loc[[LEVEL, "5"]]
    price = np.log(fitted.predict(X[:3].assign(region=[None, "5", "3"], age=40.0)))
    np.testing.assert_allclose(table.log_relativity, price[:2] - price[2], atol=1e-12)
    assert table.se_log_relativity.nunique() == 1 and (table.se_log_relativity > 0.0).all()


@pytest.mark.parametrize("separation, unread", [("warn", ["5", LEVEL]), ("ignore", [LEVEL])])
def test_a_level_without_a_claim_has_no_error_beside_an_average(separation, unread):
    X, y, rows = bands()
    term = sg.cat("region", base="3", missing="average")
    without = np.where(X.region == "5", 0.0, y)
    fitted, _, _ = warned(lambda: model(term, separation=separation).fit(X, without, **rows))
    found = fitted.term_inference("region")
    assert list(np.array(found.levels)[np.isnan(found.se_log_relativity)]) == unread


def curve_numbers(fitted, X, y, rows):
    """Collect all reported numbers for ``age`` except its blank row, plus the simultaneous critical value."""
    found = fitted.term_inference("age", simultaneous=True)
    numbers = [found.edf or 0.0]
    for field in ("x", "log_relativity", "se_log_relativity", "ci_lower", "ci_upper"):
        numbers.append(getattr(found, field))
    numbers += [[point.size, point.se] for point in found.points]
    for summary in (fitted.summary(), fitted.metrics(X, y, **rows).summary()):
        for row in summary._coef_rows:
            if row.group.startswith("age") and LEVEL not in row.name:
                kept = (row.coef, row.se, row.p, row.edf, row.wald_chi2, row.wald_p, row.ref_df)
                numbers.append([0.0 if value is None else value for value in kept])
    # Normalise ``feature_se`` because metrics dispersion scales over all rows, including blanks.
    errors = fitted.metrics(X, y, **rows).feature_se("age")
    numbers += [errors[at] / np.max(errors[at]) for at in sorted(errors) if at.startswith("se")]
    numbers.append(fitted.relativities(with_se=True)["age"].query("x == x").se_log_relativity)
    numbers = [np.ravel(np.asarray(value, dtype=float)) for value in numbers if value is not None]
    return np.concatenate(numbers), found.critical_value_simultaneous or 0.0


@in_turn(
    "kind, weights, discrete",
    ["cr", "select", "points", "increasing", "polynomial", "line"],
    ["none", "frequency", "prior"],
    EITHER,
)
def test_the_only_terms_curve_prints_as_on_the_rows_with_a_value(kind, weights, discrete):
    """A free blank level on a single-term model leaves every non-blank curve report unchanged.

    Estimates, standard errors, EDF, and Wald tests match fitting on non-blank rows across weight modes.
    """
    X, y, rows = book()
    weight = {"none": None, "frequency": np.ceil(rows["sample_weight"])}.get(
        weights, rows["sample_weight"]
    )
    options = {"discrete": discrete}
    if weights != "none":
        options["weight_semantics"] = weights
    seen, frames = X.age.notna().to_numpy(), []
    for keep, option in ((np.ones(len(X), dtype=bool), {"missing": "level"}), (seen, {})):
        given = {} if weight is None else {"sample_weight": weight[keep]}
        term = NUMBER[kind](**option)
        fitted = model(term, **options).fit_reml(X[keep], y[keep], reml_tol=1e-10, **given)
        frames.append(curve_numbers(fitted, X[keep], y[keep], given))
    np.testing.assert_allclose(frames[0][0], frames[1][0], rtol=1e-5, atol=1e-6)
    # Simultaneous critical values come from Monte Carlo draws.
    assert frames[0][1] == pytest.approx(frames[1][1], rel=0.01)


@pytest.mark.parametrize("kind", ["select", "slope"])
def test_a_terms_importance_counts_its_level(kind):
    X, y, rows = book()
    fitted = model(NUMBER[kind](missing="level"), sg.cat("area")).fit_reml(X, y, **rows)
    weight = rows["sample_weight"]
    share = np.log(fitted.predict(X.assign(area="A")))
    spread = np.average((share - np.average(share, weights=weight)) ** 2, weights=weight)
    table = fitted.term_importance(X, weight).set_index("term")
    assert list(table.index) == ["age", "area"]
    assert table.variance_eta["age"] == pytest.approx(spread, rel=1e-9)
    edf = sum(fitted._group_edf[g.name] for g in fitted._groups if g.feature_name == "age")
    assert table.edf["age"] == pytest.approx(edf)


def test_a_dropped_term_takes_its_level_with_it():
    """Dropping an opted-in term in ``term_drop_diagnostics`` removes its blank level as well.

    ``delta_aic`` and ``delta_bic`` match refitting the model with the remaining term alone.
    """
    X, y, rows = book()
    X["area"] = X.area.where(np.arange(len(X)) % 9 != 0, None)
    age, area = NUMBER["cr"](missing="level"), sg.cat("area", missing="level")
    whole, rest = model(age, area).fit_reml(X, y, **rows), model(area).fit(X, y, **rows)
    was, now = (fitted.metrics(X, y, **rows) for fitted in (whole, rest))
    row = whole.term_drop_diagnostics(X, y, **rows).set_index("feature").loc["age"]
    assert row.delta_aic == pytest.approx(now.aic - was.aic, abs=1e-5)
    assert row.delta_bic == pytest.approx(now.bic - was.bic, abs=1e-5)


def test_the_text_of_a_term_shows_the_option_where_it_is_given():
    for declare in (*NUMBER.values(), *FACTOR.values()):
        assert "missing='average'" in repr(declare(missing="average").spec)
        assert "missing" not in repr(declare().spec)


@pytest.mark.parametrize("term", ["cr", "slope", "factor"])
def test_a_level_on_five_rows_is_flagged(term):
    X, y, rows = book() if term in NUMBER else bands()
    name, declared = X.columns[0], NUMBER.get(term) or FACTOR[term]
    keep = X[name].notna().to_numpy(copy=True)
    keep[np.flatnonzero(~keep)[:5]] = True
    X, y = X[keep], y[keep] + X[name].isna()[keep]
    fitted = model(declared(missing="level")).fit_reml(X, y)
    row = row_of(fitted.summary(), f"{name}[{LEVEL}]")
    assert (row.level_n_obs, row.quasi_separated, row.advisory_trigger) == (5, True, "thin_level")
    assert f"{name}[{LEVEL}]" in str(fitted.summary()).partition("experience")[2]


# -- what a summary says -----------------------------------------------------------------


def notes(fitted):
    return fitted.summary()._info.get("blank_notes", [])


def test_a_number_the_data_do_not_determine_has_no_error():
    """Two numeric terms blank on opposite rows withhold blank standard errors across all reports and advise opting one into ``"average"``.

    Beside a capped factor marking the same rows, the note names only the numeric term so users do not remove every blank level.
    """
    X, y, rows = book()
    rng = np.random.default_rng(3)
    X["fleet"] = np.where(X.age.isna(), rng.uniform(1.0, 9.0, len(X)), np.nan)
    for second in (
        sg.s("fleet", k=5, missing="level"),
        sg.term("fleet", sg.Numeric(missing="level")),
        sg.term("fleet", sg.Piecewise([3.0, 6.0], missing="level")),
    ):
        fitted, _, _ = warned(
            lambda s=second: model(NUMBER["cr"](missing="level"), s).fit_reml(X, y)
        )
        for name in ("age", "fleet"):
            _, reports = printed(fitted, name)
            assert np.isnan(reports[:, 1]).all()
            assert row_of(fitted.summary(), f"{name}[{LEVEL}]").estimable is False
        said = notes(fitted)
        assert ["\"average\" on one of 'age', 'fleet'" in note for note in said] == [True, True]
    X["mark"] = np.where(X.age.isna(), "in", "out")
    mark = sg.cat("mark", constraint=sg.Constraint.fit.cap(0.5, 2.0))
    fitted, _, _ = warned(lambda: model(NUMBER["cr"](missing="level"), mark).fit_reml(X, y))
    (note,) = notes(fitted)
    assert "\"average\" on 'age'" in note


def test_a_level_almost_without_weight_is_named_by_the_fit():
    """Blank rows carrying near-zero row weight (``1e-14``) are flagged as weakly identified by name.

    Users see ``region[(missing)]`` in the weak-identification warning and model diagnostics.
    """
    X, y, _ = bands()
    weight = np.where(X.region.isna(), 1e-14, 1.0)
    term = ordered("curve", missing="level")
    fitted, said, _ = warned(lambda: model(term).fit_reml(X, y, sample_weight=weight))
    (named,) = (text for text in said if "only at the noise level" in text)
    assert f": region[{LEVEL}]. They stay" in named
    assert fitted.diagnostics()["_model"]["weakly_identified"] == [f"region[{LEVEL}]"]


@pytest.mark.parametrize("kind", ["cr", "slope", "factor"])
def test_a_summary_says_what_the_blank_rows_are(kind):
    """``SuperGLM`` summary notes cover absent blanks, zero-response blanks, averages, and holders.

    When a holder differs on extra zero-response rows, the note reports both disagreement counts.
    """
    X, y, rows = book() if kind in NUMBER else bands()
    declare, name = NUMBER.get(kind) or FACTOR[kind], X.columns[0]
    gap = X[name].isna().to_numpy()
    seen = X.assign(**{name: X[name].where(~gap, X[name][~gap].iloc[0])})
    fitted = model(declare(missing="level")).fit_reml(seen, y)
    (note,) = notes(fitted)
    assert note.startswith(f"{name}[{LEVEL}]") and "no row was blank" in note
    fitted, said, _ = warned(
        lambda: model(declare(missing="level")).fit_reml(X, np.where(gap, 0.0, y))
    )
    (note,) = notes(fitted)
    assert "no level" in note and ": 0 seen" in note and "come to be blank" in note
    # Only the no-level warning fires, not a second separation warning.
    assert len(said) == 1
    weight = np.where(np.arange(len(X)) % 3, 1.0, 2.0)
    given = {"sample_weight": weight}
    fitted = model(declare(missing="average"), "blank")
    fitted.fit_reml(X.assign(blank=1.0 * (y > 2)), y, **given)
    (note,) = notes(fitted)
    seen, expected = (
        weight[gap] @ values[gap] for values in (y, fitted.predict(X.assign(blank=1.0 * (y > 2))))
    )
    assert f"{gap.sum()} blank rows" in note
    assert f"{seen:.6g} seen, {expected:.6g} expected" in note
    assert note in " ".join(str(fitted.summary()).split())
    mark = gap.copy()
    mark[np.flatnonzero(gap & (y == 0.0))[:2]] = False
    mark[np.flatnonzero(~gap & (y == 0.0))[:1]] = True
    flagged = X.assign(flag=np.where(mark, "yes", "no"))
    fitted = model(declare(missing="level"), sg.cat("flag")).fit_reml(flagged, y)
    (note,) = notes(fitted)
    assert "level is in 'flag'" in note and "(differing on 2 blank, 1 non-blank)" in note


@pytest.mark.parametrize("kind", ["cr", "slope", "factor"])
def test_a_summary_asks_where_events_were_expected_and_none_seen(kind):
    """Zero-event blank rows trigger the provenance question when ``3 / expected`` falls below the term's lowest relativity to its average.

    Stays silent under ``missing="average"`` and on Tweedie amounts where response units vary.
    """
    X, y, _ = book() if kind in NUMBER else bands()
    declare, name = NUMBER.get(kind) or FACTOR[kind], X.columns[0]
    whole, at, asked = X[name].fillna(X[name].dropna().iloc[0]), np.arange(len(X)), []

    def asks(blank, missing="level", family="poisson"):
        frame, none = X.assign(**{name: whole.where(at >= blank)}), np.where(at < blank, 0.0, y)
        term = declare(missing=missing)
        fitted = sg.SuperGLM(family=family, selection_penalty=0.0, terms=[term])
        warned(lambda: fitted.fit(frame, none))
        (note,), read = notes(fitted), fitted.predict(frame)
        assert ": 0 seen" in note
        return "come to be blank" in note, 3.0 / read[:blank].sum() < read[blank:].min() / read[0]

    for blank in (2, 3, 5, 8):  # Threshold flips inside this range for each term kind.
        said, low = asks(blank)
        assert said == low
        asked.append(said)
    assert asked[0] is False and asked[-1] is True
    assert not asks(300, missing="average")[0]
    assert not asks(300, family=sg.families.tweedie(p=1.5))[0]


def test_a_summary_asks_how_rows_came_to_be_blank():
    """Blank levels whose interval lies wholly below every non-blank value trigger the same provenance note across curves, slopes, and factors.

    Random blanks stay silent, while blanks concentrated on zero-response rows ask how those rows became blank.
    """
    X, y, _ = book(6000)
    gap = X.age.isna().to_numpy() | (np.random.default_rng(6).random(len(X)) < 0.3)
    rng, ages = np.random.default_rng(7), np.random.default_rng(8).integers(18, 81, len(X))
    age = pd.Series(ages * 1.0)
    y = rng.poisson(0.3 * np.exp(0.2 * np.sin(age / 9))).astype(float)
    asked = []
    for filled in (0.0, 0.9):
        blank = gap & ~((y > 0) & (rng.random(len(X)) < filled))
        band = (age // 15).astype(str).mask((age > 78) & (y == 0), "none")
        X = pd.DataFrame({"age": age.where(~blank), "band": band.where(~blank)})
        numbers = (NUMBER[kind](missing="level") for kind in ("cr", "slope"))
        for term in (*numbers, sg.cat("band", missing="level")):
            said = " ".join(notes(model(term).fit_reml(X, y))).lower()
            asked.append(re.findall(r"([^.:]*)\. how did these rows come to be blank", said))
    assert asked[:3] == [[]] * 3 and asked[3] == asked[4] == asked[5]
    assert "blank rows" in asked[3][0] and "curve" not in asked[3][0]


def test_a_summary_says_a_level_stands_on_its_cap():
    X, y, rows = book()
    y = y + 2.0 * X.age.isna()
    cap = sg.Constraint.fit.cap(0.8, 1.25)
    for term in (
        sg.s("age", **SMOOTH, constraint=cap, missing="level"),
        sg.cat("age_band", constraint=cap, missing="level"),
    ):
        frame = X.assign(age_band=(X.age // 20).astype(str).where(X.age.notna()))
        fitted = model(term, sg.cat("area")).fit_reml(frame, y, **rows)
        (note,) = notes(fitted)
        assert "on the term's cap" in note


def test_a_blank_at_the_average_is_not_in_the_centre_beside_a_base_without_a_claim():
    """Mean centring excludes both an averaged blank level and a separated base level.

    If either entered the mean centre, the non-base identified levels would not average to zero.
    """
    X, y, rows = bands()
    y[X.region == "3"] = 0.0
    term = FACTOR["factor"](missing="average")
    fitted, _, _ = warned(lambda: model(term, "age").fit_reml(X, y, **rows))
    found = fitted.term_inference("region", centering="mean")
    valued = [level not in ("3", LEVEL) for level in found.levels]
    assert found.log_relativity[valued].mean() == pytest.approx(0.0, abs=1e-12)
