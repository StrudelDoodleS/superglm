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
from superglm.model import cluster_ops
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


def test_beside_a_random_effect_the_overall_count_is_that_of_every_row(monkeypatch):
    """Solving out a random effect leaves ``overall`` and mean intervals unchanged."""
    site, x, y = _sites(40, 15)
    who = np.where(site < 2, "c", np.random.default_rng(0).choice(["a", "b"], len(site)))
    frame = pd.DataFrame({"site": site, "who": who, "x": x})
    solved = _fit(frame, y, [sg.re("who"), "x"], method="fit_reml")
    monkeypatch.setattr(cluster_ops, "has_levels", lambda design: False)
    dense = _fit(frame, y, [sg.re("who"), "x"], method="fit_reml")
    assert solved._shared_noise.means.overall == pytest.approx(40.0)
    assert solved._shared_noise.clusters[0] == dense._shared_noise.clusters[0]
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
    site, x, y = _sites()
    frame = pd.DataFrame({"site": site, "x": x, "treated": (site < 3).astype(float)})
    model = _fit(frame, y, ["x", "treated"])
    rows = pd.DataFrame({"x": [0.5, 0.5], "treated": [1.0, 0.0]})
    interval, (_, error) = model.mean_interval(rows), model.predict_link(rows, se_fit=True)
    reach = (interval["mean_upper"] - interval["mean"]) / error
    np.testing.assert_allclose(reach, t.ppf(0.975, [2, 26]), rtol=1e-6)
    # Coded 1 and 2, the intercept extrapolates past both values and uses the smaller count.
    coded = _fit(frame.assign(treated=2.0 - frame["treated"]), y, ["x", "treated"])
    row = _rows(coded)["Intercept"]
    assert row.ci_high - row.coef == pytest.approx(t.ppf(0.975, 2) * row.se, rel=1e-6)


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


def test_a_level_at_one_large_site_and_a_small_one_keeps_one_degree_of_freedom():
    """Two unequal sites have under two equal clusters and keep 1 df rather than losing SEs."""
    site = np.repeat(np.arange(30), [60, 5] + [60] * 28)
    y = np.random.default_rng(1).standard_normal(30)[site] + np.random.default_rng(2).random(
        len(site)
    )
    frame = pd.DataFrame({"site": site, "arm": np.where(site < 2, "new", "old")})
    model = _fit(frame, y, [sg.cat("arm", base="old")])
    arms = pd.DataFrame({"arm": ["new", "old"]})
    interval, (_, error) = model.mean_interval(arms), model.predict_link(arms, se_fit=True)
    reach = (interval["mean_upper"] - interval["mean"]) / error
    np.testing.assert_allclose(reach, t.ppf(0.975, [1, 27]), rtol=1e-6)
    row = _rows(model)["arm[new]"]
    assert row.ci_high - row.coef == pytest.approx(t.ppf(0.975, 1) * row.se, rel=1e-6)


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
    own = model._shared_noise.clusters[1 + group.start : 1 + group.end].min() - 1.0
    drawn = model.factor_smooth(group.name).curves
    reach = (drawn["upper"] - drawn["effect"]) / drawn["posterior_se"]
    np.testing.assert_allclose(reach, t.ppf(0.975, own), rtol=1e-9)

    model = _fit(frame, y, [sg.term("z", sg.Numeric(missing="level"))])
    row, level = _rows(model)["z[(missing)]"], model.term_inference("z").missing
    assert row.ci_high - row.coef > 1.97 * row.se
    assert link_interval(level, 0.05)[1] == pytest.approx(row.ci_high, rel=1e-9)
    # drop1 falls back to Student's t for a level printed without a p-value.
    assert np.isfinite(model.drop1(frame, y)["p_value"]).all()


def test_the_editors_free_levels_use_students_t():
    from superglm.editor import EditorSession

    site, _, y = _sites(10, 20)
    frame = pd.DataFrame({"site": site, "grade": 1 + np.arange(len(site)) % 5})
    ordered = sg.term(
        "grade", sg.OrderedCategorical(order=[1, 2, 3, 4, 5], basis=sg.Spline(n_knots=3))
    )
    model = sg.SuperGLM(family="gaussian", terms=[ordered], cluster="site")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y, compare_free_levels=True)
        widget = EditorSession.from_model(model, train_data=(frame, y)).widget()
        drawn = widget._free_level_comparison("grade")
        widget.close()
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
    model = _fit(pd.DataFrame({"site": site, "x": x}), y, [sg.s("x", k=5)], horizon=2)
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
    assert "standard errors" in searched.split("import")[0]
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
