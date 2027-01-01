"""Verify every reader of a ``cluster=`` fit when few clusters back a coefficient or mean.

Fits, coverage and refusals live in ``tests/test_cluster_fit.py``; numerical definitions are
checked against dense references in ``tests/test_cluster_noise.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

import superglm as sg
from superglm.distributional.prediction_design import DesignRows
from superglm.model import cluster_rows
from superglm.model.shared_noise import design_row
from superglm.reml import cluster_noise
from superglm.types import LambdaPolicy


def _sites(sites=30, rows=10, seed=2):
    """Simulate visits to ``sites`` clusters sharing noise; return ``(site, x, y)``."""
    rng = np.random.default_rng(seed)
    site = np.repeat(np.arange(sites), rows)
    y = rng.standard_normal(sites)[site] + rng.standard_normal(len(site))
    return site, rng.random(len(site)), y


def _fit(frame, y, terms, *, method="fit", cluster="site", family="gaussian", **options):
    model = sg.SuperGLM(family=family, terms=terms, cluster=cluster, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(model, method)(frame, y)


def _rows(model):
    return {row.name: row for row in model.summary()._coef_rows}


def _left_out_mean(site, y, sites):
    """Return the mean over equal sites and its leave-one-site-out SE across ``sites``."""
    means = pd.Series(y).groupby(site).mean().to_numpy()
    moved = (means - means.mean()) / (len(means) - 1)
    return means.mean(), np.sqrt((1.0 - 1.0 / sites) * (moved @ moved))


# ── a random effect for the clusters themselves ───────────────────────────────


@pytest.mark.parametrize(("horizon", "rows", "own"), [(1, 100, 0.1), (5, 30, 1.0)])
def test_a_level_for_each_cluster_leaves_a_slope_its_error(horizon, rows, own):
    """In a balanced design, ``re("day")`` leaves a between-day slope and its SE unchanged."""
    days = 60
    rng = np.random.default_rng(4)
    shared = rng.standard_normal((days + horizon - 1, 1))
    each = shared + own * rng.standard_normal((days + horizon - 1, rows))
    total = np.vstack([np.zeros(rows), each.cumsum(axis=0)])
    y = (total[horizon:] - total[:-horizon]).ravel()
    day = np.repeat(np.arange(days), rows)
    frame = pd.DataFrame({"day": day, "side": np.where(day < days // 2, -1.0, 1.0)})
    options = {"cluster": "day", "horizon": horizon}
    plain = _fit(frame, y, ["side"], **options)
    beside = _fit(frame, y, ["side", sg.re("day")], method="fit_reml", **options)
    assert _rows(beside)["side"].se == pytest.approx(_rows(plain)["side"].se, rel=1e-6)


def test_the_spread_between_levels_includes_the_noise_it_was_chosen_with():
    """Smoothing selected with noise factor ``c`` implies level variance ``phi c / lambda``."""
    rng = np.random.default_rng(43)
    site = np.repeat(np.arange(100), 20)
    who = site // 5
    y = rng.standard_normal(20)[who] + rng.standard_normal(100)[site] + rng.standard_normal(2000)
    model = _fit(pd.DataFrame({"site": site, "who": who}), y, [sg.re("who")], method="fit_reml")
    spread = model.random_effects("who")
    factor = model.summary()["clusters"]["noise"]["who"]
    # 20 groups of 100 visits across 5 sites each: between-group variance minus sampling error.
    means = pd.Series(y).groupby(who).mean()
    within = pd.Series(y).groupby(site).mean().groupby(np.arange(100) // 5).var().mean() / 5
    assert factor > 5.0
    assert spread.tau_squared == pytest.approx(means.var() - within, rel=0.1)
    with pytest.warns(UserWarning, match="unseen level"):
        _, error = model.predict_link(
            pd.DataFrame({"who": [20]}), reference={"who": 21}, se_fit=True
        )
    assert error[0] == pytest.approx(np.sqrt(2.0 * spread.tau_squared), rel=1e-6)


def test_a_level_inside_one_run_of_labels_keeps_the_models_own_error():
    """Leaving out a run that holds all of a site's visits says nothing about that site's error."""
    rng, sites = np.random.default_rng(42), 60
    day, truth = np.repeat(np.arange(2 * sites), 30), rng.standard_normal(sites)
    daily = 0.1 * rng.standard_normal((2 * sites + 1, 30))
    y = truth[day // 2] + ((daily[1:] + daily[:-1]) / np.sqrt(2)).ravel()
    frame = pd.DataFrame({"day": day, "site": day // 2})
    model = _fit(frame, y, [sg.re("site")], method="fit_reml", cluster="day", horizon=2)
    mean, error = model.predict_link(frame.iloc[::60], se_fit=True)
    missed = np.sqrt(np.mean((mean - truth) ** 2))
    assert missed / 2 < error.max() < 2 * missed


def test_a_level_declared_without_rows_has_the_error_of_an_unseen_one():
    rng = np.random.default_rng(3)
    site = np.repeat(np.arange(60), 5)
    who = site % 5
    y = 2.0 * rng.standard_normal(5)[who] + rng.standard_normal(60)[site] + rng.random(300)
    frame = pd.DataFrame({"site": site, "who": who})
    model = _fit(frame, y, [sg.re("who", levels=list(range(7)))], method="fit_reml")
    declared, unseen = pd.DataFrame({"who": [5]}), pd.DataFrame({"who": [8]})
    errors = []
    for rows, beside in ((declared, 6), (unseen, 9)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            errors.append(model.predict_link(rows, reference={"who": beside}, se_fit=True)[1][0])
    assert errors[0] == pytest.approx(errors[1], rel=1e-6)


def test_an_empty_level_changes_nothing():
    """Declared levels with no training rows (as in grouped CV folds) lie in no cluster."""
    rng = np.random.default_rng(43)
    site = np.repeat(np.arange(100), 5)
    y = rng.standard_normal(20)[site // 5] + rng.standard_normal(100)[site] + rng.random(500)
    frame = pd.DataFrame({"site": site, "who": site // 5})
    fits = [
        _fit(frame, y, [sg.re("who", levels=list(range(count)))], method="fit_reml")
        for count in (20, 23)
    ]
    assert fits[1]._reml_lambdas == pytest.approx(fits[0]._reml_lambdas, rel=1e-6)
    np.testing.assert_allclose(fits[1].predict(frame), fits[0].predict(frame), rtol=1e-6)

    unshrunk = sg.re("site", lambda_policy=LambdaPolicy.fixed(0.0))
    model = sg.SuperGLM(family="gaussian", terms=[unshrunk], cluster="site")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y, sample_weight=(site > 0).astype(float))
    assert model.result.converged


@pytest.mark.parametrize("rows", [5, 20])
def test_an_unshrunk_level_inside_one_site_errs_as_the_mean_of_its_rows(rows):
    """Their mean errs by the noise they share as well as their own, with a curve or not."""
    site, x, y = _sites(60, rows)
    frame = pd.DataFrame({"site": site, "who": np.where(site < 2, site, 2 + site % 6), "x": x})
    unshrunk = sg.re("who", lambda_policy=LambdaPolicy.fixed(0.0))
    for terms in ([unshrunk], [unshrunk, sg.s("x", k=8)]):
        model = _fit(frame, y, terms, method="fit_reml")
        _, error = model.predict_link(frame.iloc[[0, rows]], se_fit=True)
        np.testing.assert_allclose(error, np.sqrt(1.0 + 1.0 / rows), rtol=0.2)


def test_solving_out_a_random_effect_changes_no_count(monkeypatch):
    site, x, y = _sites(40, 15)
    who = np.where(site < 2, "c", np.random.default_rng(0).choice(["a", "b"], len(site)))
    frame = pd.DataFrame({"site": site, "who": who, "x": x})
    solved = _fit(frame, y, [sg.re("who"), "x"], method="fit_reml")
    monkeypatch.setattr(cluster_rows, "wide_terms", lambda design: [])
    dense = _fit(frame, y, [sg.re("who"), "x"], method="fit_reml")
    means = solved._shared_noise.means
    assert means.clusters(design_row(means.centre)) == pytest.approx(40.0)
    np.testing.assert_allclose(solved._shared_noise.clusters, dense._shared_noise.clusters, 1e-2)
    want = dense.mean_interval(frame.iloc[::50])
    found = solved.mean_interval(frame.iloc[::50])
    np.testing.assert_allclose(found, want, atol=2e-3)


# ── one site, or a few, behind a number ───────────────────────────────────────


@pytest.mark.parametrize("rows", [1, 10])
def test_what_one_site_alone_decides_has_no_error_in_any_reader(rows):
    """Every reader withholds errors for a single-site treatment while keeping all other errors."""
    site, _, y = _sites(rows=rows)
    frame = pd.DataFrame({"site": site, "arm": np.where(site == 0, "new", "old")})
    model = _fit(frame, y, [sg.cat("arm", base="old")])
    old = site > 0

    table, term = _rows(model), model.term_inference("arm")
    assert table["arm[new]"].se is None or np.isnan(table["arm[new]"].se)
    assert np.isnan(term.se_log_relativity[list(term.levels).index("new")])
    few = 5 * rows
    for some, its in ((frame, y), (frame.iloc[:few], y[:few])):  # Training rows and a subset.
        assert np.isnan(model.metrics(some, its).coefficient_se["arm"]).all()
    both = pd.DataFrame({"arm": ["new", "old"]})
    with pytest.warns(UserWarning, match="arm"):
        _, error = model.predict_link(both, reference={"arm": "old"}, se_fit=True)
        _, parts = model.term_contributions(both, reference=None, se_fit=True)
        interval = model.mean_interval(both)
    np.testing.assert_array_equal(np.isnan(error), [True, False])
    np.testing.assert_array_equal(np.isnan(parts["arm"]), [True, False])
    np.testing.assert_array_equal(interval["mean_lower"].isna(), [True, False])
    np.testing.assert_allclose(interval["mean"], [y[~old].mean(), y[old].mean()])

    # The intercept is the mean of the 29 control sites, with their SE and Student's t.
    mean, error = _left_out_mean(site[old], y[old], 30)
    row = table["Intercept"]
    assert row.coef == pytest.approx(mean)
    assert row.ci_high - row.coef == pytest.approx(t.ppf(0.975, 28) * row.se, rel=1e-6)
    assert row.se == pytest.approx(error, rel=1e-6)
    assert interval["mean_upper"][1] == pytest.approx(row.ci_high, rel=1e-6)


@pytest.mark.parametrize("unit", [1.0, 1e7])
def test_units_do_not_decide_whether_one_site_settles_a_number(unit):
    """A grant paid at one site has no error in thousands or in pence, beside a small rate."""
    site, _, y = _sites(60, 10)
    rate = 0.01 * np.tile(np.linspace(-1.0, 1.0, 10), 60)
    frame = pd.DataFrame({"site": site, "grant": unit * (site == 0), "rate": rate})
    model = _fit(frame, y, ["grant", "rate"])
    assert _rows(model)["grant"].se is None or np.isnan(_rows(model)["grant"].se)
    with pytest.warns(UserWarning, match="'grant'"):
        interval = model.mean_interval(frame.iloc[[0, 10]])
    np.testing.assert_array_equal(interval["mean_lower"].isna(), [True, False])


@pytest.mark.parametrize(("sites", "horizon"), [(2, 1), (40, 10)])
def test_an_intercept_one_stretch_settles_has_no_error(sites, horizon):
    """The two halves of a series set the intercept and the slope between them, half each."""
    site, _, y = _sites(sites)
    frame = pd.DataFrame({"site": site, "side": np.where(site < sites // 2, -1.0, 1.0)})
    model = _fit(frame, y, ["side"], horizon=horizon)
    for report in (model.summary(), model.metrics(frame, y).summary()):
        for row in report._coef_rows:
            assert row.se is None or np.isnan(row.se), row.name


def test_a_base_level_at_one_site_leaves_the_intercept_without_an_error():
    """A single-site base level leaves the intercept with no SE while other levels keep theirs."""
    site, _, y = _sites()
    frame = pd.DataFrame({"site": site, "arm": np.where(site == 0, "one", "many")})
    model = _fit(frame, y, [sg.cat("arm", base="one")])
    assert _rows(model)["Intercept"].se is None
    for some, its in ((frame, y), (frame.iloc[:50], y[:50])):  # Training rows and a subset.
        assert np.isnan(model.metrics(some, its).intercept_se)
    _, error = model.predict_link(pd.DataFrame({"arm": ["many"]}), se_fit=True)
    assert error[0] == pytest.approx(_left_out_mean(site[site > 0], y[site > 0], 30)[1], rel=1e-6)


@pytest.mark.parametrize(("horizon", "run"), [(5, 10), (15, 20)])
def test_a_level_inside_one_stretch_of_overlapping_labels_has_no_error(horizon, run):
    """A run left out covers twice the horizon, up to half of the 40 labels."""
    day, _, y = _sites(40, 5)
    frame = pd.DataFrame({"day": day, "arm": np.where((day > 9) & (day < 18), "new", "old")})
    model = sg.SuperGLM(
        family="gaussian", terms=[sg.cat("arm", base="old")], cluster="day", horizon=horizon
    )
    with pytest.warns(UserWarning, match=f"1 coefficient.* a single stretch of {run} labels"):
        model.fit(frame, y)
    rows = _rows(model)
    assert rows["arm[new]"].se is None or np.isnan(rows["arm[new]"].se)
    assert rows["Intercept"].se > 0.0


@pytest.mark.parametrize("first", [5, 6])
def test_a_stretch_has_no_error_wherever_it_starts(first):
    """Runs of 42 labels start 6 apart, and this level's 38 lie within one of them or between."""
    day, _, y = _sites(120, 3)
    arm = np.where((day >= first) & (day < first + 38), "new", "old")
    terms = [sg.cat("arm", base="old")]
    row = _rows(_fit(pd.DataFrame({"site": day, "arm": arm}), y, terms, horizon=21))["arm[new]"]
    assert row.se is None or np.isnan(row.se)


@pytest.mark.parametrize("rows", [4, 20])
def test_a_dose_given_at_one_site_leaves_the_other_rows_their_errors(rows):
    """Only rows with a non-zero single-site dose lose their SE, regardless of cluster size."""
    site, x, y = _sites(rows=rows)
    rng = np.random.default_rng(6)
    dose = np.where(site == 0, rng.random(len(site)) + 1.0, 0.0)
    others = {f"z{i}": rng.standard_normal(len(site)) for i in range(4)}
    frame = pd.DataFrame({"site": site, "x": x, "dose": dose, **others})
    model = _fit(frame, y, ["x", "dose", *others])
    with pytest.warns(UserWarning, match="'dose'"):
        found = model.mean_interval(frame.iloc[[0, rows, 2 * rows]])
    np.testing.assert_array_equal(found["mean_upper"].isna(), [True, False, False])


def test_a_mean_at_a_treatment_given_as_0_or_1_stands_on_its_sites():
    site, _, y = _sites()
    frame = pd.DataFrame({"site": site, "treated": (site < 3).astype(float)})
    model = _fit(frame, y, ["treated"])
    rows = pd.DataFrame({"treated": [1.0, 0.0]})
    interval, (_, error) = model.mean_interval(rows), model.predict_link(rows, se_fit=True)
    reach = (interval["mean_upper"] - interval["mean"]) / error
    np.testing.assert_allclose(reach, t.ppf(0.975, [2, 26]), rtol=1e-6)
    # Coded 1 and 2, the intercept is twice the treated mean less the other: 3 sites pull by 2/3
    # each and 27 by 1/27.
    coded = _fit(frame.assign(treated=2.0 - frame["treated"]), y, ["treated"])
    row, shares = _rows(coded)["Intercept"], np.repeat([4 / 9, 1 / 729], [3, 27])
    df = shares.sum() ** 2 / (shares @ shares) - 1.0
    assert row.ci_high - row.coef == pytest.approx(t.ppf(0.975, df) * row.se, rel=1e-6)


def test_a_factor_and_its_0_or_1_columns_give_a_mean_the_same_interval():
    """Two control sites stand behind the control mean, however the three arms are written down."""
    site, _, y = _sites(60, 10)
    arm = np.where(site < 2, "control", np.where(site < 31, "a", "b"))
    frame = pd.DataFrame({"site": site, "arm": arm, "a": arm == "a", "b": arm == "b"})
    frame = frame.astype({"a": float, "b": float})
    found = []
    for terms in ([sg.cat("arm", base="control")], ["a", "b"]):
        model = _fit(frame, y, terms)
        row, interval = _rows(model)["Intercept"], model.mean_interval(frame.head(1))
        assert row.ci_high - row.coef == pytest.approx(t.ppf(0.975, 1) * row.se, rel=1e-6)
        found.append([row.ci_low, row.ci_high, *interval.iloc[0, -2:]])
    np.testing.assert_allclose(found[1], found[0], rtol=1e-9)


def test_an_ordered_terms_intercept_is_the_mean_at_its_base():
    """Two sites hold the base grade, so the printed intercept has one degree of freedom."""
    site, _, y = _sites(60, 10)
    frame = pd.DataFrame({"site": site, "grade": np.where(site < 2, "A", "B")})
    line = sg.OrderedCategorical(order=["A", "B"], base="A", basis=sg.Polynomial(degree=1))
    model = _fit(frame, y, [sg.term("grade", line)])
    row, interval = _rows(model)["Intercept"], model.mean_interval(frame.head(1))
    assert row.ci_high - row.coef == pytest.approx(t.ppf(0.975, 1) * row.se, rel=1e-6)
    np.testing.assert_allclose([row.ci_low, row.ci_high], interval.iloc[0, -2:], rtol=1e-6)


def test_a_blank_ordered_level_and_a_centred_curve_use_their_own_degrees_of_freedom():
    site, _, y = _sites(60, 10)
    grade = np.where(site < 2, None, np.tile(list("ABCDE"), 120))
    basis = {"order": list("ABCDE"), "base": "C", "basis": sg.Spline(n_knots=3)}
    blank = sg.term("grade", sg.OrderedCategorical(**basis, missing="level"))
    model = _fit(pd.DataFrame({"site": site, "grade": grade}), y, [blank], method="fit_reml")
    row, level = _rows(model)["grade[(missing)]"], model.term_inference("grade").missing
    np.testing.assert_allclose(
        np.log([level.ci_lower, level.ci_upper]), [row.ci_low, row.ci_high], rtol=1e-6
    )

    basis |= {"order": list("ABCDEZ"), "specials": ["Z"]}
    frame = pd.DataFrame({"site": site, "grade": np.where(site < 2, "Z", grade)})
    model = _fit(frame, y, [sg.term("grade", sg.OrderedCategorical(**basis))], method="fit_reml")
    term = model.term_inference("grade", centering="mean")
    curve, ends = term.smooth_curve, [list(term.levels).index(level) for level in "AE"]
    for name in ("ci_lower", "ci_upper"):
        want, found = np.asarray(getattr(term, name))[ends], np.asarray(getattr(curve, name))
        np.testing.assert_allclose(found[[0, -1]], want, rtol=1e-6)


def test_a_level_for_each_cluster_keeps_the_models_own_interval():
    """A random effect level inside one cluster keeps the model's own normal interval."""
    site, _, y = _sites(45, 12)
    model = _fit(pd.DataFrame({"site": site}), y, [sg.re("site")], method="fit_reml")
    term = model.term_inference("site")
    half = np.log(term.ci_upper) - term.log_relativity
    np.testing.assert_allclose(half, 1.959964 * term.se_log_relativity, rtol=1e-6)


def test_the_printed_intercept_stands_on_its_base_levels_sites():
    """With two sites at the base level, the intercept uses one df while other rows keep theirs."""
    site, _, y = _sites(60)
    frame = pd.DataFrame({"site": site, "arm": np.where(site < 2, "rare", "common")})
    model = _fit(frame, y, [sg.cat("arm", base="rare")])
    row = _rows(model)["Intercept"]
    assert row.ci_high - row.coef == pytest.approx(t.ppf(0.975, 1) * row.se, rel=1e-6)
    # Rows at the well-observed level do not inherit the base level's two sites.
    interval = model.mean_interval(pd.DataFrame({"arm": ["common"]}))
    _, error = model.predict_link(pd.DataFrame({"arm": ["common"]}), se_fit=True)
    half = float((interval["mean_upper"] - interval["mean"]).iloc[0])
    assert half == pytest.approx(t.ppf(0.975, 57) * error[0], rel=1e-6)


def test_the_intercept_beside_a_level_for_each_site_stands_on_all_of_them():
    """One site has 200 rows and 19 have 10, but the levels make every site weigh much the same."""
    rng = np.random.default_rng(5)
    site = np.repeat(np.arange(20), [200] + [10] * 19)
    y = rng.standard_normal(20)[site] + 0.3 * rng.standard_normal(len(site))
    model = _fit(pd.DataFrame({"site": site}), y, [sg.re("site")], method="fit_reml")
    row = _rows(model)["Intercept"]
    assert (row.ci_high - row.coef) / row.se == pytest.approx(t.ppf(0.975, 19), rel=0.01)


def test_a_level_at_one_large_site_and_a_small_one_keeps_one_degree_of_freedom():
    """Two unequal sites have under two equal clusters and keep 1 df rather than losing SEs."""
    site = np.repeat(np.arange(30), [60, 5] + [60] * 28)
    y = np.random.default_rng(1).standard_normal(30)[site] + np.random.default_rng(2).random(
        len(site)
    )
    x = np.random.default_rng(3).random(len(site))
    frame = pd.DataFrame({"site": site, "x": x, "arm": np.where(site < 2, "new", "old")})
    model = _fit(frame, y, [sg.cat("arm", base="old"), "x"])
    # Far out on ``x`` the slope's many sites weigh in, but add nothing to the two of a level.
    rows = pd.DataFrame({"arm": ["new", "new", "old"], "x": [x.mean(), 9.0, x.mean()]})
    interval, (_, error) = model.mean_interval(rows), model.predict_link(rows, se_fit=True)
    reach = (interval["mean_upper"] - interval["mean"]) / error
    np.testing.assert_allclose(reach, t.ppf(0.975, [1, 1, 27]), rtol=1e-3)
    row = _rows(model)["arm[new]"]
    assert row.ci_high - row.coef == pytest.approx(t.ppf(0.975, 1) * row.se, rel=1e-6)


@pytest.mark.parametrize("treated", [[0, 1, 2], [3, 23, 43], [7, 20, 59]])
def test_few_sites_among_many_stay_few_whatever_their_labels(treated, monkeypatch):
    """Only 20 rows of the sites' shares are kept, and sites 20 labels apart fall in one."""
    site, _, y = _sites(60, 5)
    frame = pd.DataFrame({"site": site, "arm": np.where(np.isin(site, treated), "new", "old")})
    monkeypatch.setattr(cluster_noise, "_SHARE_ROWS", 20)
    model = _fit(frame, y, [sg.cat("arm", base="old")])
    rows = pd.DataFrame({"arm": ["new", "old"]})
    interval, (_, error) = model.mean_interval(rows), model.predict_link(rows, se_fit=True)
    reach = (interval["mean_upper"] - interval["mean"]) / error
    np.testing.assert_allclose(reach, t.ppf(0.975, [2, 56]), rtol=1e-6)


def test_sites_whose_shares_cancel_do_not_lend_a_mean_degrees_of_freedom(monkeypatch):
    """Four sites decide a row, two each way, and each pair of them falls in one kept row."""
    site, _, y = _sites(60, 5)
    arm, later = np.isin(site, [0, 1, 20, 21]), np.isin(site, [0, 1])
    frame = pd.DataFrame({"site": site, "arm": arm.astype(str), "later": later.astype(str)})
    monkeypatch.setattr(cluster_noise, "_SHARE_ROWS", 20)
    model = _fit(frame, y, [sg.cat("arm", base="False"), sg.cat("later", base="False")])
    row = pd.DataFrame({"arm": ["False"], "later": ["True"]})
    interval, (_, error) = model.mean_interval(row), model.predict_link(row, se_fit=True)
    assert (interval["mean_upper"] - interval["mean"]).iloc[0] / error[0] > t.ppf(0.975, 4)


@pytest.mark.parametrize("term", [sg.Piecewise, sg.Numeric], ids=["knots", "number"])
def test_a_mean_where_the_value_is_blank_stands_on_the_sites_with_blanks(term):
    """Two sites of 30 leave the dose blank, and those rows are on no curve of it."""
    site, x, y = _sites(30, 15)
    dose, weight = np.where(site < 2, np.nan, 10.0 * x), 1.0 + 4.0 * x
    options = {"breaks": [2.0, 5.0, 8.0]} if term is sg.Piecewise else {}
    model = sg.SuperGLM(
        family="gaussian", terms=[sg.term("dose", term(missing="level", **options))], cluster="site"
    )
    model.fit(pd.DataFrame({"site": site, "dose": dose}), y, sample_weight=weight)
    row = pd.DataFrame({"dose": [np.nan]})
    interval, (_, error) = model.mean_interval(row), model.predict_link(row, se_fit=True)
    reach = (interval["mean_upper"] - interval["mean"]).iloc[0] / error[0]
    assert reach == pytest.approx(t.ppf(0.975, 1.0), rel=0.02)


def test_rows_of_another_arm_do_not_decide_how_many_sites_stand_behind_a_mean():
    """Two sites have 50 treated patients each and 38 have one. Only the control numbers differ."""
    treated = np.array([50, 50] + [1] * 38)
    shock, found = np.random.default_rng(3).standard_normal(40), []
    for controls in (50 - treated, treated**2 - treated):
        site = np.repeat(np.arange(40), treated + controls)
        arm = np.concatenate([np.arange(a + b) < a for a, b in zip(treated, controls)])
        frame = pd.DataFrame({"site": site, "arm": arm.astype(float)})
        model = _fit(frame, shock[site], ["arm"])
        found.append(model.mean_interval(pd.DataFrame({"arm": [1.0]})).iloc[0].to_numpy())
    np.testing.assert_allclose(found[1], found[0], rtol=1e-6)


def test_noise_in_another_arm_does_not_lend_a_mean_its_degrees_of_freedom():
    """Six sites settle the curve away from 0, however wild the other arm's sites are."""
    rng, reach = np.random.default_rng(6), []
    site = np.repeat(np.arange(60), 10)
    arm, x = (
        np.where(site < 30, "a", "b"),
        np.where(site < 6, np.tile(np.linspace(0, 1, 10), 60), 0),
    )
    noise = rng.standard_normal(60)[site] + rng.standard_normal(600)
    curve = sg.s("x", k=5, lambda_policy=LambdaPolicy.fixed(1.0))
    for spread in (1.0, 50.0):
        frame = pd.DataFrame({"site": site, "arm": arm, "x": x})
        y, terms = np.where(arm == "b", spread, 1.0) * noise, [sg.cat("arm", base="a"), curve]
        model, row = _fit(frame, y, terms, method="fit_reml"), frame.iloc[[9]]
        interval, (_, error) = model.mean_interval(row), model.predict_link(row, se_fit=True)
        reach.append((interval["mean_upper"] - interval["mean"]).iloc[0] / error[0])
    assert reach[1] == pytest.approx(reach[0], rel=0.05)


def test_two_event_days_far_apart_are_two_in_a_long_series():
    """Runs of four days are left out, and every day lies in some of them."""
    rng = np.random.default_rng(1)
    day, reach = np.arange(2500), []
    y = np.convolve(rng.standard_normal(2501), [1.0, 1.0], "valid")
    for events in ([1, 6], [2, 1007]):
        frame = pd.DataFrame({"day": day, "event": np.where(np.isin(day, events), "yes", "no")})
        model = _fit(frame, y, [sg.cat("event", base="no")], cluster="day", horizon=2)
        row = pd.DataFrame({"event": ["yes"]})
        interval, (_, error) = model.mean_interval(row), model.predict_link(row, se_fit=True)
        reach.append((interval["mean_upper"] - interval["mean"]).iloc[0] / error[0])
    np.testing.assert_allclose(reach, t.ppf(0.975, 1.4), rtol=0.1)


@pytest.mark.parametrize("ratio", [0.5, 1, 2, 4, 12])
def test_a_short_series_of_overlapping_responses_has_few_degrees_of_freedom(ratio):
    """A mean of ``ratio`` times 21 responses: the exact degrees of freedom of its variance."""
    days, horizon = int(21 * ratio), 21
    x, y = np.random.default_rng(0).standard_normal((2, days))
    frame = pd.DataFrame({"day": np.arange(days), "x": x})
    model = _fit(frame, y, ["x"], cluster="day", horizon=horizon)
    clusters = cluster_noise.Clusters(np.arange(days), days, horizon)
    pieces = np.arange(days) // clusters.step
    ends = np.arange(1 - clusters.cover, pieces[-1] + 1)[:, None]
    runs = ((pieces >= ends) & (pieces < ends + clusters.cover)).astype(float)
    size = runs.sum(axis=1, keepdims=True)
    moved = (runs - size / days) / (days - size)
    apart = np.abs(np.subtract.outer(np.arange(days), np.arange(days)))
    product = moved.T @ moved @ np.maximum(1.0 - apart / horizon, 0.0)
    exact = np.trace(product) ** 2 / np.trace(product @ product)
    middle = pd.DataFrame({"x": [frame["x"].mean()]})
    interval, (_, error) = model.mean_interval(middle), model.predict_link(middle, se_fit=True)
    reach = (interval["mean_upper"] - interval["mean"]).iloc[0] / error[0]
    assert reach == pytest.approx(t.ppf(0.975, exact), rel=0.12) or reach > t.ppf(0.975, exact)


def test_a_grouped_ordered_term_is_drawn_with_each_groups_own_count():
    """The explorer shows one entry a group, and its interval is the one the table gives."""
    site, x, y = _sites(40)
    grade = np.where(site < 4, "9", np.tile(["1", "2", "3", "4", "5"], len(site) // 5))
    groups = sg.collapse_levels(pd.Series(grade), groups={"12": ["1", "2"]})
    basis = sg.Polynomial(degree=1)
    ordered = sg.OrderedCategorical(
        order=list("12345"), specials=["9"], grouping=groups, basis=basis
    )
    frame = pd.DataFrame({"site": site, "grade": grade, "x": x})
    model = _fit(frame, y, [sg.term("grade", ordered), "x"])
    table = model.term_inference("grade")
    assert np.unique(np.round(table.interval_df, 6)).size > 1
    drawn = [trace.customdata for trace in model.plot(engine="plotly").data]
    upper = np.concatenate([rows for rows in drawn if rows is not None])[:, 2].astype(float)
    expected = np.log(table.ci_upper[[0, 2, 3, 4, 5]])
    np.testing.assert_allclose(upper, expected, rtol=1e-6, atol=1e-12)


def test_a_mean_centred_ordered_term_counts_the_sites_of_the_levels_it_averages():
    """A separated special level at one site is excluded from the mean centre and cluster df."""
    site, _, _ = _sites(50)
    grade = np.where(site == 0, "none", np.tile(["1", "2", "3", "4", "5"], len(site) // 5))
    claims = np.random.default_rng(6).poisson(np.where(site == 0, 0.0, 2.0)).astype(float)
    ordered = sg.OrderedCategorical(order=list("12345"), specials=["none"], basis=sg.Spline(k=4))
    frame, terms = pd.DataFrame({"site": site, "grade": grade}), [sg.term("grade", ordered)]
    model = _fit(frame, claims, terms, family="poisson")
    centred = model.term_inference("grade", centering="mean")
    assert centred.interval_df == pytest.approx(48.0, rel=0.02)
    bare = model.term_inference("grade", centering="mean", with_se=False)
    assert bare.interval_df == centred.interval_df
    curve = centred.smooth_curve
    reach = np.log(curve.ci_upper / curve.relativity) / curve.se_log_relativity
    np.testing.assert_allclose(reach, t.ppf(0.975, centred.interval_df), rtol=1e-6)


def test_a_mean_far_out_on_a_column_uses_the_sites_that_move_it():
    """A predicted mean's df weights a numeric slope's df by its share of the variance."""
    site, _, y = _sites(40)
    dose = np.where(site < 4, 1.0 + site, 0.0)
    model = _fit(pd.DataFrame({"site": site, "dose": dose}), y, ["dose"])
    rows = pd.DataFrame({"dose": [0.0, dose.mean(), 4.0]})
    interval, (_, error) = model.mean_interval(rows), model.predict_link(rows, se_fit=True)
    reach = ((interval["mean_upper"] - interval["mean"]) / error).to_numpy()
    slope = _rows(model)["dose"]
    own = t.ppf(0.975, model._shared_noise.clusters[1] - 1.0)
    assert slope.ci_high - slope.coef == pytest.approx(own * slope.se, rel=1e-6)
    # Welch--Satterthwaite: (a + b)^2 / (a^2 / df_a + b^2 / df_b), at most the overall mean's 39.
    part, mean = ((rows["dose"] - dose.mean()) * slope.se) ** 2, error[1] ** 2
    df = (part + mean) ** 2 / (part**2 / (model._shared_noise.clusters[1] - 1.0) + mean**2 / 39)
    np.testing.assert_allclose(reach, t.ppf(0.975, np.minimum(df, 39)), rtol=1e-6)
    assert t.ppf(0.975, 39) < 2.03 < 2.5 < reach[2] < own


def test_a_mean_far_out_on_a_curve_uses_the_sites_that_move_it():
    """The curve's own degrees of freedom weigh in by its share of the variance, as a slope's do."""
    site, x, y = _sites(40)
    dose = np.where(site < 3, 1.0 + 4.0 * x, 0.05 * x)
    frame = pd.DataFrame({"site": site, "dose": dose})
    model = _fit(frame, y, [sg.s("dose", k=6)], method="fit_reml")
    rows = pd.DataFrame({"dose": [0.02, 2.0, 4.5]})
    interval, (_, error) = model.mean_interval(rows), model.predict_link(rows, se_fit=True)
    reach = ((interval["mean_upper"] - interval["mean"]) / error).to_numpy()
    _, curve = model.term_contributions(rows, reference=None, se_fit=True)
    part, own = curve["dose"].to_numpy() ** 2, model.term_inference("dose").interval_df
    mean = _rows(model)["Intercept"].se ** 2  # a curve averages nought over the rows
    df = (part + mean) ** 2 / (part**2 / own + mean**2 / 39.0)
    np.testing.assert_allclose(reach, t.ppf(0.975, np.minimum(df, 39.0)), rtol=1e-6)
    assert reach[0] < 2.1 < 3.0 < reach[2] <= t.ppf(0.975, own)


def test_a_population_mean_counts_no_level_and_no_curve_of_a_level():
    site, x, y = _sites(40)
    dose = np.where(site < 3, 1.0 + 4.0 * x, 0.05 * x)
    frame = pd.DataFrame({"site": site, "dose": dose, "x": x, "who": np.arange(len(site)) % 4})
    each = sg.interaction(sg.FactorSmooth("x", group="who", k=5, basis="fs"))
    model = _fit(frame, y, [sg.s("dose", k=6), each], method="fit_reml")
    rows, options = frame.iloc[:40:10], {"random_effects": "population"}
    interval = model.mean_interval(rows, **options)
    _, error = model.predict_link(rows, se_fit=True, **options)
    raw = np.column_stack([np.ones(4), np.asarray(model._dm.toarray())[:40:10]])
    levels = next(g for g in model._groups if g.feature_name != "dose")
    raw[:, 1 + levels.start : 1 + levels.end] = 0.0
    shared = model._shared_noise
    df = shared.means.of(DesignRows(raw, np.arange(raw.shape[1]), (), raw.shape[1]), shared.errors)
    reach = (interval["mean_upper"] - interval["mean"]) / error
    np.testing.assert_allclose(reach, t.ppf(0.975, df), rtol=1e-6)
    assert reach.iloc[0] > 2.5 > reach.iloc[-1]


def test_a_population_mean_does_not_stand_on_a_rare_levels_two_sites():
    site, x, y = _sites(40)
    frame = pd.DataFrame({"site": site, "x": x, "who": np.where(site < 2, "rare", "common")})
    each = sg.interaction(sg.FactorSmooth("x", group="who", k=5, basis="fs"))
    model = _fit(frame, y, [each], method="fit_reml")
    row, options = frame.iloc[[-1]], {"random_effects": "population"}
    interval = model.mean_interval(row, **options)
    _, error = model.predict_link(row, se_fit=True, **options)
    reach = (interval["mean_upper"] - interval["mean"]).iloc[0] / error[0]
    assert reach == pytest.approx(t.ppf(0.975, 39), rel=0.05)


def test_the_knots_of_a_piecewise_term_stand_on_their_own_sites():
    """Site 0 alone lies above 7: no band there, and the other knots keep their sites' multiplier."""
    from superglm.plotting.common import piecewise_display_term

    site, x, y = _sites(12, 15)
    frame = pd.DataFrame({"site": site, "x": np.where(site == 0, 7.5 + 2.5 * x, 6.5 * x)})
    model = _fit(frame, y, [sg.term("x", sg.Piecewise(breaks=[3.0, 7.0]))])
    found = model.term_inference("x")
    drawn = piecewise_display_term(found)
    beyond = (drawn.x > 7.0) & (drawn.x < drawn.x[-1])
    assert np.all(np.isnan(drawn.se_log_relativity[beyond]))
    first = model.summary()._coef_rows[1]
    assert np.log(found.ci_upper[0]) == pytest.approx(first.ci_high, rel=1e-9)
    assert np.log(drawn.ci_upper[0]) == pytest.approx(first.ci_high, rel=1e-9)
    assert first.ci_high - first.coef < 2.4 * first.se
    # Between two knots the band has the fewer degrees of freedom of the two.
    after = np.searchsorted(found.x, drawn.x)
    between = ~np.isin(drawn.x, found.x)
    fewer = np.minimum(found.interval_df[after - 1], found.interval_df[after])
    np.testing.assert_allclose(drawn.interval_df[between], fewer[between])


@pytest.mark.parametrize("rare", [0, 2])
def test_a_rare_last_knot_leaves_a_mean_at_another_knot_alone(rare):
    """Every dose is a knot: 30 clinics give each of the first eight, and two the ninth."""
    dose = np.repeat(np.arange(240 + rare) // 30, 6)
    clinic = np.repeat(np.arange(240 + rare), 6)
    y = np.random.default_rng(1).standard_normal(240 + rare)[clinic]
    doses = sg.term("dose", sg.Piecewise(breaks=list(range(1, dose.max()))))
    model = _fit(pd.DataFrame({"dose": dose, "site": clinic}), y, [doses])
    row = pd.DataFrame({"dose": [1.0]})
    mean, (_, error) = model.mean_interval(row), model.predict_link(row, se_fit=True)
    assert (mean["mean_upper"] - mean["mean"]).iloc[0] / error[0] == pytest.approx(2.0, abs=0.05)


def test_a_level_at_a_columns_average_stands_on_the_sites_of_its_slope_too():
    """Arm b's slope rests on two sites and decides most of its effect at the average age."""
    site, x, y = _sites(30)
    arm = np.where(np.arange(len(site)) % 2 == 0, "a", "b")
    age = np.where(arm == "a", 48.0 + 4.0 * x, np.where(site < 2, 4.0 * x - 2.0, 0.0))
    factor, number = sg.cat("arm", base="a"), sg.term("age", sg.Numeric())
    terms = [factor, number, sg.interaction(factor, number)]
    model = _fit(pd.DataFrame({"site": site, "arm": arm, "age": age}), y, terms)
    row, term = _rows(model)["arm[b]"], model.term_inference("arm")
    assert row.interval_df < 2.0
    assert np.log(term.ci_upper[list(term.levels).index("b")]) == pytest.approx(row.ci_high)


def test_each_level_of_a_random_effect_stands_on_its_own_sites():
    """One level is seen at two of the 57 sites and every other at five."""
    site, _, y = _sites(57)
    who = np.where(site < 2, 0, 1 + site % 11)
    y = y + 2.0 * np.random.default_rng(6).standard_normal(12)[who]
    frame = pd.DataFrame({"site": site, "who": who})
    model = _fit(frame, y, [sg.re("who", levels=list(range(13)))], method="fit_reml")
    rows, term = pd.DataFrame({"who": np.arange(12)}), model.term_inference("who")
    interval, (_, error) = model.mean_interval(rows), model.predict_link(rows, se_fit=True)
    assert [int(level) for level in term.levels] == list(range(13))
    # One that is never seen has the spread between levels as its error, and that spread's sites.
    assert term.interval_df[12] == pytest.approx(model._shared_noise.carried["who"] - 1.0)
    for reach in (
        (interval["mean_upper"] - interval["mean"]).to_numpy() / error,
        ((np.log(term.ci_upper) - term.log_relativity) / term.se_log_relativity)[:12],
    ):
        assert t.ppf(0.975, 1.5) < reach[0] <= t.ppf(0.975, 1.0)
        np.testing.assert_allclose(reach[1:], t.ppf(0.975, 4.0), rtol=0.1)


def _thin_term(kind, site, x):
    """Build a term with one single-site level or block, plus its data and well-observed levels."""
    if kind == "factor":
        arm = np.where(site == 0, "thin", np.where(site % 2 == 0, "b", "a"))
        return {"v": arm}, sg.cat("v", base="a"), ["b"]
    if kind == "ordered factor":
        grade = np.where(site == 0, 6, 1 + np.arange(len(site)) % 5)
        ordered = sg.OrderedCategorical(
            order=[1, 2, 3, 4, 5, 6], specials=[6], basis=sg.Spline(n_knots=3)
        )
        return {"v": grade}, sg.term("v", ordered), [2, 4]
    return {"v": np.where(site == 0, np.nan, x)}, sg.s("v", k=6, missing="level"), None


@pytest.mark.parametrize("kind", ["factor", "ordered factor", "curve with a blank level"])
def test_a_thin_level_leaves_the_rest_of_its_term_alone(kind):
    """Well-observed levels keep their own equal-cluster df beside a single-site level."""
    site, x, y = _sites()
    columns, term, levels = _thin_term(kind, site, x)
    model = _fit(pd.DataFrame({"site": site, **columns}), y, [term], method="fit_reml")
    found = model.term_inference("v")
    at = slice(None) if levels is None else [list(found.levels).index(level) for level in levels]
    half = np.log(np.asarray(found.ci_upper)[at]) - np.asarray(found.log_relativity)[at]
    reach = half / np.asarray(found.se_log_relativity)[at]
    assert np.all((reach > 1.96) & (reach < t.ppf(0.975, 15)))
    table = _rows(model)
    for level in levels or ():
        row, j = table[f"v[{level}]"], list(found.levels).index(level)
        assert np.exp(row.ci_high) == pytest.approx(found.ci_upper[j], rel=1e-9)


# ── every interval uses the same Student's t ──────────────────────────────────


def test_a_band_for_the_whole_curve_is_wider_than_one_for_a_point():
    site, x, y = _sites(4, 20)
    model = _fit(pd.DataFrame({"site": site, "x": x}), y, [sg.s("x", k=5)], method="fit_reml")
    term, bands = model.term_inference("x", simultaneous=True), model.simultaneous_bands("x")
    assert np.all(term.ci_upper_simultaneous > term.ci_upper)
    np.testing.assert_allclose(bands["ci_upper_pointwise"], term.ci_upper, rtol=1e-9)
    np.testing.assert_allclose(bands["ci_upper_simultaneous"], term.ci_upper_simultaneous)


def test_level_curves_and_blank_levels_use_students_t():
    from superglm.plotting.common import link_interval

    site, x, y = _sites(12, 20)
    who = np.tile(["a", "b", "c"], len(site) // 3)
    z = np.where(np.arange(len(site)) % 5 == 0, np.nan, x)
    frame = pd.DataFrame({"site": site, "x": x, "who": who, "z": z})
    curves = sg.interaction(sg.FactorSmooth("x", group="who", k=5, basis="fs"))
    model = _fit(frame, y, [curves], method="fit_reml")
    group = model._groups[0]
    own = model._shared_noise.clusters[1 + group.start : 1 + group.end].reshape(3, 5).min(axis=1)
    drawn = model.factor_smooth(group.name).curves
    reach = (drawn["upper"] - drawn["effect"]) / drawn["posterior_se"]
    np.testing.assert_allclose(reach, np.repeat(t.ppf(0.975, own - 1.0), 100), rtol=1e-9)

    model = _fit(frame, y, [sg.term("z", sg.Numeric(missing="level"))])
    row, level = _rows(model)["z[(missing)]"], model.term_inference("z").missing
    assert row.ci_high - row.coef > 1.97 * row.se
    assert link_interval(level, 0.05)[1] == pytest.approx(row.ci_high, rel=1e-9)
    # drop1 falls back to Student's t for a level printed without a p-value.
    assert np.isfinite(model.drop1(frame, y)["p_value"]).all()


def test_the_bands_of_interaction_plots_use_students_t():
    from superglm.plotting.number_slope import slope_panel

    site, x, y = _sites(6, 20)
    frame = pd.DataFrame({"site": site, "x": x, "who": np.tile(["a", "b"], 60), "z": y[::-1]})
    smooth = sg.interaction(sg.FactorSmooth("x", group="who", k=5, basis="fs"))
    model = _fit(frame, y, [smooth], method="fit_reml")
    name = model._groups[0].name
    curve = model.factor_smooth(name, grid=50).curves.query("level == 'a'")
    figure = model.plot(name, engine="plotly", n_points=50)
    band = next(trace for trace in figure.data if trace.fill == "toself")
    np.testing.assert_allclose(band.y[:50], curve["upper"], rtol=1e-9)
    drawn = model.plot_data(name, n_points=50)["effect"].query("who == 'a'")
    np.testing.assert_allclose(drawn["se_log_relativity"], curve["posterior_se"], rtol=1e-9)

    curve, number = sg.s("x", k=5), sg.term("z", sg.Numeric())
    model = _fit(frame, y, [curve, number, sg.interaction(curve, number)], method="fit_reml")
    options = {"n_points": 20, "with_ci": True, "alpha": 0.05, "X": None, "sample_weight": None}
    slope = slope_panel(model, "x:z", **options)["slope"]
    error = model.term_inference("x:z", n_points=20).se_log_total_relativity
    reach = (np.log(slope.ci_upper) - slope.log_relativity) / error
    assert np.all(reach >= t.ppf(0.975, 5) - 1e-9)


@pytest.mark.parametrize("shown", ["total", "extra"])
def test_a_slope_panel_stands_on_the_sites_of_the_terms_it_shows(shown):
    """An arm of two sites counts where the slope averages over the arms, and nowhere else."""
    from superglm.plotting.number_slope import slope_panel

    site, x, y = _sites(40, 20)
    z = np.random.default_rng(3).standard_normal(len(site))
    frame = pd.DataFrame({"site": site, "x": x, "z": z, "same": z})
    frame["arm"] = np.where(site < 2, "rare", "common")
    curve, number, arm = sg.s("x", k=5), sg.term("z", sg.Numeric()), sg.cat("arm", base="common")
    terms = [curve, number, sg.interaction(curve, number)]
    # A second copy of the number leaves its overall slope open, and only the extra one is shown.
    terms += (
        [arm, sg.interaction(arm, number)] if shown == "total" else [sg.term("same", sg.Numeric())]
    )
    model = _fit(frame, y, terms, method="fit_reml")
    options = {"n_points": 20, "with_ci": True, "alpha": 0.05, "X": None, "sample_weight": None}
    slope, read = (
        slope_panel(model, "x:z", **options)["slope"],
        model.term_inference("x:z", n_points=20),
    )
    error = read.se_log_total_relativity if shown == "total" else read.se_log_extra_relativity
    reach = (np.log(slope.ci_upper) - slope.log_relativity) / error
    assert np.all(reach > 4.0) if shown == "total" else np.all(reach < 2.4)


def test_a_separated_level_does_not_widen_the_centred_intervals_of_the_others():
    """Centring averages over the levels it reports, which leaves out one without a claim."""
    site, _, _ = _sites()
    arm = np.where(site == 0, "none", np.where(site % 2 == 0, "b", "a"))
    claims = np.random.default_rng(3).poisson(np.where(arm == "none", 0.0, 1.5)).astype(float)
    frame = pd.DataFrame({"site": site, "arm": arm})
    model = _fit(frame, claims, [sg.cat("arm", base="a")], family="poisson")
    term = model.term_inference("arm", centering="mean")
    at = [list(term.levels).index(level) for level in "ab"]
    reach = (np.log(term.ci_upper) - term.log_relativity) / term.se_log_relativity
    assert np.all(reach[at] < 2.1)


def test_the_note_on_blank_rows_reads_the_printed_interval():
    """Blank rows at two sites have an interval that reaches the other levels, so there is no note."""
    site, x, _ = _sites()
    arm = np.where(site < 2, None, np.where(site % 2 == 0, "b", "a"))
    y = 0.3 * np.random.default_rng(19).standard_normal(30)[site] + x - 1.2 * (site < 2)
    frame = pd.DataFrame({"site": site, "arm": arm})
    model = _fit(frame, y, [sg.cat("arm", base="a", missing="level")])
    row = _rows(model)["arm[(missing)]"]
    assert row.coef + 1.96 * row.se < 0.0 < row.ci_high
    assert "blank_notes" not in model.summary()._info


def test_the_note_on_blank_rows_at_one_site_blames_the_site():
    site, x, y = _sites()
    frame = pd.DataFrame({"site": site, "x": np.where(site == 0, np.nan, x)})
    model = _fit(frame, y, [sg.s("x", k=6, missing="level")], method="fit_reml")
    (note,) = model.summary()._info["blank_notes"]
    assert "single cluster" in note and "other terms" not in note


@pytest.mark.parametrize("kind", ["re", "fs"])
def test_no_overstated_spread_where_the_noise_was_measured(kind):
    """A shift shared by a site cancels between the levels within it, which is no misfit."""
    rng = np.random.default_rng(5)
    site, who = np.repeat(np.arange(60), 40), np.tile(np.arange(5), 480)
    y = 5.0 * rng.standard_normal(60)[site] + 0.3 * rng.standard_normal(5)[who]
    y = y + 0.5 * rng.standard_normal(len(site))
    frame = pd.DataFrame({"site": site, "who": who, "x": np.arange(len(site)) // 5 % 8 / 7.0})
    curves = sg.interaction(sg.FactorSmooth("x", group="who", k=5, basis="fs"))
    model = _fit(frame, y, [sg.re("who") if kind == "re" else curves], method="fit_reml")
    assert max(model._shared_noise.factors.values()) < 0.2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.random_effects("who") if kind == "re" else model.factor_smooth(model._groups[0].name)


def _free_levels(frame, y, *beside):
    """Fit ordered ``grade`` with its base at 1; return the model and what the editor draws."""
    from superglm.editor import EditorSession

    ordered = sg.OrderedCategorical(order=[1, 2, 3, 4, 5], base=1, basis=sg.Spline(n_knots=3))
    terms = [sg.term("grade", ordered), *beside]
    model = sg.SuperGLM(family="gaussian", terms=terms, cluster="site")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y, compare_free_levels=True)
        widget = EditorSession.from_model(model, train_data=(frame, y)).widget()
        drawn = widget._free_level_comparison("grade")
        widget.close()
    return model, drawn


@pytest.mark.parametrize("beside", [[], [sg.re("who")]], ids=["alone", "with a random effect"])
def test_the_editor_draws_no_free_level_that_one_site_settles(beside):
    site, _, y = _sites(40, 12)
    row = np.arange(len(site))
    grade = np.where(site == 0, 5, 1 + row % 4)
    frame = pd.DataFrame({"site": site, "grade": grade, "who": row % 60})
    drawn = _free_levels(frame, y, *beside)[1]
    assert [str(level) for level in drawn["levels"]] == ["1", "2", "3", "4"]
    assert "for 5: comparing its value with the other levels rests on a single" in drawn["notice"]


def test_the_editor_draws_nothing_where_one_site_decides_every_comparison():
    site, _, y = _sites(40, 12)
    frame = pd.DataFrame({"site": site, "grade": np.minimum(site + 1, 5)})
    drawn = _free_levels(frame, y)[1]
    assert drawn["levels"] == [] and "every comparison of two levels" in drawn["notice"]


def test_the_editors_free_levels_against_another_base_stand_on_their_own_sites():
    """The base grade is at one site alone, so grade 2, at the 39 others, takes its place."""
    site, _, y = _sites(40, 12)
    grade = np.where(site == 0, 1, 2 + np.arange(len(site)) % 4)
    model, drawn = _free_levels(pd.DataFrame({"site": site, "grade": grade}), y)
    rows = pd.DataFrame({"grade": [3, 2]})
    _, error = model.free_levels_model_.predict_link(
        rows.iloc[[0]], reference=rows.iloc[[1]], se_fit=True
    )
    assert [str(level) for level in drawn["levels"]] == ["2", "3", "4", "5"]
    reach = 0.5 * (drawn["upper"][1] - drawn["lower"][1]) / error[0]
    assert reach == pytest.approx(t.ppf(0.975, 38), rel=1e-3)


def test_the_editors_free_levels_use_students_t():
    site, _, y = _sites(10, 20)
    frame = pd.DataFrame({"site": site, "grade": 1 + np.arange(len(site)) % 5})
    model, drawn = _free_levels(frame, y)
    rows = _rows(model.free_levels_model_)
    for level, value, upper in zip(drawn["levels"], drawn["y"], drawn["upper"], strict=True):
        row = rows.get(f"grade[{level}]")
        if row is not None and row.se:
            assert upper - value == pytest.approx(row.ci_high - row.coef, rel=1e-6)


# ── units, weights and labels that must not matter ────────────────────────────


def test_the_unit_of_another_column_does_not_move_a_curves_error():
    site, x, y = _sites(60, 12)
    rng = np.random.default_rng(5)
    beside, other = np.sin(6 * x) + 0.2 * rng.standard_normal(len(x)), rng.standard_normal(len(x))
    frame = pd.DataFrame({"site": site, "x": x, "beside": beside, "other": other})
    y = y + 0.3 * np.sin(6 * x) + 0.8 * beside
    terms = [sg.s("x", k=8), "beside", "other"]
    small = _fit(frame, y, terms, method="fit_reml")
    large = _fit(frame.assign(other=1e6 * other), y, terms, method="fit_reml")
    want = small.term_inference("x").se_log_relativity
    np.testing.assert_allclose(large.term_inference("x").se_log_relativity, want, rtol=1e-5)


def test_dates_without_weight_are_no_part_of_a_run():
    """Zero-weight labels do not count as labels or alter overlapping runs."""
    days, horizon = 100, 5
    rng = np.random.default_rng(7)
    day = np.repeat(np.arange(days), 6)
    noise = np.convolve(rng.standard_normal(days + horizon - 1), np.ones(horizon), "valid")
    frame = pd.DataFrame({"day": day, "x": rng.random(days)[day]})
    y = noise[day] + rng.standard_normal(len(day))
    kept = (day % 3 > 0) & (day < 60)
    terms, options = [sg.s("x", k=6)], {"cluster": "day", "horizon": horizon}
    whole = sg.SuperGLM(family="gaussian", terms=terms, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        whole.fit_reml(frame, y, sample_weight=kept.astype(float))
        part = sg.SuperGLM(family="gaussian", terms=terms, **options).fit_reml(frame[kept], y[kept])
    assert whole._shared_noise.factors == pytest.approx(part._shared_noise.factors, rel=1e-6)
    np.testing.assert_allclose(whole._shared_noise.errors, part._shared_noise.errors, rtol=1e-5)


# ── what is said ──────────────────────────────────────────────────────────────


def test_a_curve_is_not_labelled_with_its_interactions_noise():
    site, z, y = _sites(45, 12)
    frame = pd.DataFrame({"site": site, "x": np.random.default_rng(0).random(45)[site], "z": z})
    x, z = sg.s("x", k=5), sg.s("z", k=5)
    model = _fit(frame, y, [x, z, sg.interaction(x, z)], method="fit_reml")
    factors, rows = model.summary()["clusters"]["noise"], _rows(model)
    assert rows["x"].noise == (factors["x"], factors["x"])
    assert rows["x"].equal_clusters == model._shared_noise.carried["x"]


def test_an_exported_summary_names_the_clusters():
    from superglm.export.summary import build_summary_export_payload

    site, x, y = _sites()
    frame = pd.DataFrame({"site": site, "x": x})
    model = _fit(frame, y, [sg.s("x", k=5)], horizon=2)
    errors = model.metrics(frame, y).summary().to_dict()["standard_errors"]
    assert errors["coefficient_se_scale"] == errors["rendered_coefficient_se_scale"] == "clusters"
    payload = build_summary_export_payload(model)
    overview = {row.metric: row.value for row in payload.overview}
    assert overview["Cluster column"] == "site"
    assert (overview["Cluster labels"], overview["Horizon"]) == (30, 2)
    assert any("'site'" in note for note in payload.notes)
    assert not any("likelihood ratio" in note for note in payload.notes)


def test_a_script_that_fixes_the_smoothing_says_its_errors_are_smaller():
    site, x, y = _sites()
    frame = pd.DataFrame({"site": site, "x": x})
    searched = _fit(frame, y, [sg.s("x", k=5)], method="fit_ncv").to_python()
    assert "but not their standard errors" in searched.split("import")[0].replace("\n# ", " ")
    assert "standard errors" not in _fit(frame, y, [sg.s("x", k=5)]).to_python()


def test_overlapping_responses_are_never_held_out_one_label_at_a_time():
    """``fit_ncv`` rejects single-label ``groups=`` for ``horizon > 1``, allowing ``horizon=1``."""
    site, x, y = _sites()
    frame, terms = pd.DataFrame({"site": site, "x": x}), [sg.s("x", k=5)]
    model = sg.SuperGLM(family="gaussian", terms=terms, cluster="site", horizon=3)
    with pytest.raises(ValueError, match="neighbours="):
        model.fit_ncv(frame, y, groups=site)
    one, none = (_fit(frame, y, terms, method="fit_ncv", horizon=h) for h in (1, None))
    assert one._reml_lambdas == none._reml_lambdas
