"""End-to-end tests for ``cluster=`` and ``horizon=``: curves, errors, tests, blanks and refusals.

Uses simulated ground truths and closed-form formulas; the numerical definition itself is
checked against dense references in ``tests/test_cluster_noise.py``.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional.prediction_design import DesignRows
from superglm.model import cluster_search, fit_ops
from superglm.types import LambdaPolicy

GRID = np.linspace(0.03, 0.97, 40)


def _related(seed, *, clusters=60, rows=20, shared=0.5, curve=np.sin):
    """Simulate ``clusters`` groups: null cluster-level ``u``, curved ``v`` and shared noise."""
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(clusters), rows)
    n = len(group)
    frame = pd.DataFrame({"group": group, "u": rng.random(clusters)[group], "v": rng.random(n)})
    noise = np.sqrt(shared) * rng.standard_normal(clusters)[group]
    noise = noise + np.sqrt(1 - shared) * rng.standard_normal(n)
    return frame, curve(2 * np.pi * frame["v"].to_numpy()) + noise


def _fit(frame, y, *, cluster="group", terms=None, method="fit_reml", **options):
    terms = [sg.s("u"), sg.s("v")] if terms is None else terms
    options = {"family": "gaussian", **options}
    return getattr(sg.SuperGLM(terms=terms, cluster=cluster, **options), method)(frame, y)


def _row(model, name):
    return next(row for row in model.summary()._coef_rows if row.name == name)


def _blank(row):
    return row.se is None or np.isnan(row.se)


@pytest.fixture(scope="module")
def panel():
    """Simulated dataset covering all summary term types, fitted with weekly clusters."""
    rng = np.random.default_rng(3)
    week = np.repeat(np.arange(50), 16)
    n = len(week)
    frame = pd.DataFrame(
        {
            "week": pd.Timestamp("2024-01-01") + pd.to_timedelta(7 * week, unit="D"),
            "temp": rng.random(50)[week],
            "x": rng.random(n),
            "kind": rng.choice(list("abc"), n),
            "z": rng.standard_normal(n),
            "who": rng.choice([f"w{i}" for i in range(12)], n),
        }
    )
    eta = 0.5 * np.sin(6 * frame["temp"]) + 0.4 * np.cos(5 * frame["x"]) + 0.1 * frame["z"]
    eta = eta + 0.2 * (frame["kind"] == "b") + 0.5 * rng.standard_normal(50)[week]
    y = eta.to_numpy() + 0.6 * rng.standard_normal(n)
    terms = [sg.s("temp"), sg.s("x"), sg.cat("kind"), "z"]
    model = sg.SuperGLM(family="gaussian", terms=terms, cluster="week").fit_reml(frame, y)
    return SimpleNamespace(frame=frame, y=y, terms=terms, model=model)


# ── what the fit gets right ───────────────────────────────────────────────────


def test_related_rows_no_longer_bend_a_curve_that_is_not_there():
    """Without ``cluster=``, a null cluster-constant covariate chases shared cluster noise."""
    found = {"group": [], None: []}
    for seed in range(12):
        frame, y = _related(seed)
        for cluster in found:
            model = _fit(frame, y, cluster=cluster)
            row = _row(model, "u")
            curve = model.term_inference("u").log_relativity
            found[cluster].append((row.edf, np.sqrt(np.mean(curve**2)), row.wald_p < 0.05))
    edf, size, called = np.mean(found["group"], axis=0)
    plain_edf, plain_size, plain_called = np.mean(found[None], axis=0)
    assert edf < 2.0 < 5.0 < plain_edf
    assert size < 0.7 * plain_size
    assert called <= 0.2 < 0.9 <= plain_called


def test_bands_hold_a_curve_estimated_from_related_rows():
    """Pointwise 95% confidence bands cover a cluster-constant true curve near 95% of the time."""
    held = {"group": [], None: []}
    for seed in range(12):
        rng = np.random.default_rng([seed, 5])
        group = np.repeat(np.arange(60), 20)
        frame = pd.DataFrame({"group": group, "u": rng.random(60)[group]})
        y = np.sin(2 * np.pi * frame["u"]) + np.sqrt(0.5) * rng.standard_normal(60)[group]
        y = y + np.sqrt(0.5) * rng.standard_normal(len(group))
        at = pd.DataFrame({"u": GRID, "group": 0})
        truth = np.sin(2 * np.pi * GRID)
        for cluster in held:
            model = _fit(frame, y, cluster=cluster, terms=[sg.s("u")])
            band = model.mean_interval(at)
            low, high = band.iloc[:, -2].to_numpy(), band.iloc[:, -1].to_numpy()
            held[cluster].append(np.mean((low <= truth) & (truth <= high)))
    assert np.mean(held["group"]) > 0.9
    assert np.mean(held[None]) < 0.75


def test_clusters_that_share_nothing_leave_the_curves_as_they_were():
    ratios = []
    for seed in range(12):
        frame, y = _related(seed, shared=0.0)
        truth = np.sin(2 * np.pi * GRID)
        errors = []
        for cluster in ("group", None):
            at = pd.DataFrame({"u": 0.5, "v": GRID, "group": 0})
            curve = np.asarray(_fit(frame, y, cluster=cluster).predict(at))
            errors.append(np.sqrt(np.mean((curve - curve.mean() - truth + truth.mean()) ** 2)))
        ratios.append(errors[0] / errors[1])
    assert np.mean(ratios) == pytest.approx(1.0, abs=0.03)


def test_overlapping_responses_get_the_error_their_overlap_gives():
    """Ten-day rolling sums over 400 daily rows behave like roughly 40 independent stretches."""
    days, horizon = 400, 10
    side = np.repeat([-1.0, 1.0], days // 2)
    window = np.ones(horizon) / np.sqrt(horizon)
    truth = np.linalg.norm(np.convolve(side / days, window))
    rng = np.random.default_rng(11)
    errors, held = [], []
    for _ in range(60):
        y = np.convolve(rng.standard_normal(days + horizon - 1), window, "valid")
        frame = pd.DataFrame({"side": side, "day": np.arange(days)})
        model = _fit(frame, y, cluster="day", horizon=horizon, terms=["side"], method="fit")
        row = _row(model, "side")
        errors.append(row.se)
        held.append(row.ci_low <= 0.0 <= row.ci_high)
    assert np.sqrt(np.mean(np.square(errors))) == pytest.approx(truth, rel=0.12)
    assert np.mean(held) >= 0.88


# ── levels inside one cluster ─────────────────────────────────────────────────


def test_a_slope_between_clusters_keeps_its_error_beside_a_level_for_each_cluster():
    """With ``re("site")``, a between-cluster slope matches the textbook 30-site-mean SE."""
    sites, visits = 30, 20
    side = np.repeat([-1.0, 1.0], sites // 2)
    site = np.repeat(np.arange(sites), visits)
    rng = np.random.default_rng(5)
    ratios, levels = [], []
    for _ in range(8):
        y = 0.4 * side[site] + rng.standard_normal(sites)[site] + rng.standard_normal(len(site))
        frame = pd.DataFrame({"side": side[site], "site": site})
        model = _fit(frame, y, cluster="site", terms=["side", sg.re("site")])
        means = pd.Series(y).groupby(site).mean().to_numpy()
        rest = means - np.polyval(np.polyfit(side, means, 1), side)
        ratios.append(_row(model, "side").se / np.sqrt(rest @ rest / (sites * (sites - 2))))
        # A random effect level's SE follows the random-effects model (20 visits plus site-mean SE).
        spread, noise = model.result.phi / model._reml_lambdas["site"], model.result.phi / visits
        own = spread * noise / (spread + noise)
        pull = spread / (spread + noise)
        about = own + pull**2 * 2 * (rest @ rest) / (sites * (sites - 2))
        printed = model.random_effects("site").table["posterior_se"]
        levels.append(np.mean(printed) / np.sqrt(about))
        # No smoothing allowance is added for site variance: cluster deletion already captures it.
        np.testing.assert_array_equal(model._shared_noise.errors, model._shared_noise.tests)
    np.testing.assert_allclose(ratios, 1.0, atol=0.06)
    np.testing.assert_allclose(levels, 1.0, atol=0.05)


def test_levels_inside_one_cluster_count_for_little_beside_others():
    """They cannot tell their cluster's noise from their effect, so the others set the spread."""
    rng = np.random.default_rng(8)
    site = np.repeat(np.arange(30), 30)
    who = np.where(np.arange(900) % 3 == 0, 100 + np.arange(900) % 5, site)
    y = 0.3 * rng.standard_normal(105)[who] + rng.standard_normal(30)[site] + rng.random(900)
    frame = pd.DataFrame({"who": who, "site": site})
    model = _fit(frame, y, cluster="site", terms=[sg.re("who")])
    fit, weight = model._solver_pirls_result(), model._reml_lambdas["who"]
    rows = pd.Series(who).value_counts().sort_index()
    inside = rows.index.to_numpy() < 100
    # REML's step for lambda, over the levels' degrees of freedom and squared effects.
    data = np.diag(rows.to_numpy()) - np.outer(rows, rows) / len(y)
    df = 1.0 - weight * np.diag(np.linalg.inv(data + weight * np.eye(len(rows))))
    # Together they count as 1 / (1 + f) of a level beside f degrees of freedom of the others.
    counted = np.where(inside, 1.0 / inside.sum() / (1.0 + df[~inside].sum()), 1.0)
    factor = model._shared_noise.factors["who"]
    noise = counted * df @ np.where(inside, 1.0, factor)
    size = counted @ fit.beta**2
    assert inside.sum() == 30 and factor > 1.5
    assert fit.phi * noise / size == pytest.approx(weight, rel=0.006)
    spread = model.random_effects("who").tau_squared
    assert spread == pytest.approx(size / (counted @ df), rel=0.006)


@pytest.mark.parametrize("horizon", [None, 10])
def test_one_level_inside_one_cluster_leaves_the_smoothing_of_the_others(horizon):
    """One share seen on a single day must not hand every other share's effect back to REML."""
    rng = np.random.default_rng(0)
    days, shares, ahead = 200, 30, horizon or 1
    noise = rng.standard_normal((days + ahead, shares)) + rng.standard_normal((days + ahead, 1))
    total = np.vstack([np.zeros(shares), noise.cumsum(axis=0)])
    y = (total[ahead:] - total[:-ahead])[:days].ravel()
    frame = pd.DataFrame(
        {"day": np.repeat(np.arange(days), shares), "share": np.tile(np.arange(shares), days)}
    )
    options = {"cluster": "day", "horizon": horizon, "terms": [sg.re("share")]}
    thin = (frame["share"] != 0) | (frame["day"] == 7)
    whole = _fit(frame, y, **options)
    model = _fit(frame[thin], y[thin], **options)
    assert model._shared_noise.priors == pytest.approx(whole._shared_noise.priors, rel=0.1)
    spread = [np.std(fitted.result.beta[1:]) for fitted in (whole, model)]
    assert spread[1] == pytest.approx(spread[0], abs=0.02)


@pytest.mark.parametrize("sizes", [[15] * 12, [60] + [5] * 11], ids=["equal", "one large"])
def test_a_level_seen_in_one_cluster_shows_no_error(sizes):
    """A level needs a second cluster for an SE, however small that cluster is."""
    rng = np.random.default_rng(2)
    site = np.repeat(np.arange(12), sizes)
    y = rng.standard_normal(12)[site] + rng.standard_normal(len(site))
    for treated in (1, 2, 7):
        frame = pd.DataFrame({"site": site, "arm": np.where(site < treated, "new", "old")})
        shown = treated > 1
        with contextlib.nullcontext() if shown else pytest.warns(UserWarning, match="single"):
            model = _fit(frame, y, cluster="site", terms=[sg.cat("arm", base="old")], method="fit")
        row = _row(model, "arm[new]")
        assert _blank(row) is not shown
        assert row.coef == pytest.approx(y[site < treated].mean() - y[site >= treated].mean())
        term = model.term_inference("arm")
        assert np.isnan(term.se_log_relativity[list(term.levels).index("new")]) == (not shown)


# ── smoothing the user gave, few clusters, a search that does not settle ──────


def test_smoothing_the_user_gave_is_kept_and_adds_no_allowance():
    frame, y = _related(1)
    terms = [sg.s("v", lambda_policy=LambdaPolicy.fixed(3.0))]
    model = _fit(frame, y, terms=terms)
    assert list(model._reml_lambdas.values()) == [3.0]
    np.testing.assert_array_equal(model._shared_noise.errors, model._shared_noise.tests)


@pytest.mark.parametrize(
    ("clusters", "options", "few"),
    [(8, {}, True), (25, {"horizon": 5}, True), (12, {}, False), (60, {"horizon": 3}, False)],
)
def test_a_curve_carried_by_few_clusters_is_named_once(clusters, options, few):
    """The count that matters is of equal clusters behind the curve, not of labels."""
    frame, y = _related(0, clusters=clusters)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _fit(frame, y, terms=[sg.s("v")], **options)
    found = [str(w.message) for w in caught if "cluster" in str(w.message)]
    assert (model._shared_noise.carried["v"] < 10.0) == few
    assert len(found) == few
    assert not few or "fewer than 10 equal clusters carry 'v'" in found[0]


def test_a_level_without_claims_is_not_blamed_on_the_clusters():
    frame, eta = _related(0, rows=25)
    rng = np.random.default_rng(1)
    frame["kind"] = rng.choice(list("abc"), len(frame))
    claims = np.where(frame["kind"] == "b", 0, rng.poisson(np.exp(0.5 * eta - 0.5))).astype(float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kind = sg.cat("kind", base="a")
        model = _fit(frame, claims, terms=[sg.s("v"), kind], family="poisson")
    assert not [w for w in caught if "cluster" in str(w.message)]
    assert _row(model, "Intercept").se > 0.0


def test_the_search_settles_with_two_random_effects_that_share_their_rows():
    """36 of 40 workers work at one site each, so neither effect can move without the other."""
    rng = np.random.default_rng([77, 212])
    sites = [np.full(16, rng.integers(40)) for _ in range(36)]
    sites += [np.repeat(rng.choice(40, 4, replace=False), 4) for _ in range(4)]
    frame = pd.DataFrame({"who": np.repeat(np.arange(40), 16), "site": np.concatenate(sites)})
    y = 0.4 * rng.standard_normal(40)[frame["who"]]
    y += np.sqrt(0.2) * rng.standard_normal(40)[frame["site"]] + 0.9 * rng.standard_normal(640)
    model = _fit(frame, y, cluster="site", terms=[sg.re("who"), sg.re("site")])
    assert model.result.converged and model._shared_noise.steps < 40


@pytest.mark.parametrize("seed", [1, 2])
def test_a_curve_that_the_noise_of_the_clusters_hid_from_reml_is_found(seed):
    """Ten hours of each day around that day's level: REML draws a line and has no step back."""
    rng = np.random.default_rng([802, seed])
    day, hour = np.repeat(np.arange(50), 10), np.tile(np.linspace(0.0, 1.0, 10), 50)
    curve = 0.3 * np.sin(4.0 * np.pi * hour)
    y = 5.0 * rng.standard_normal(50)[day] + curve + 0.1 * rng.standard_normal(500)
    frame = pd.DataFrame({"day": day, "hour": hour})
    model = _fit(frame, y, cluster="day", terms=[sg.s("hour", k=12)])
    found = model.predict(frame) - np.mean(model.predict(frame))
    assert np.sqrt(np.mean((found - curve + curve.mean()) ** 2)) < 0.06  # 0.21 for a line.


@pytest.mark.parametrize("seed", [8, 51, 58])
def test_the_search_settles_with_patients_at_one_clinic_beside_others_at_two(seed):
    """What the fit has absorbed moves with every step, so late steps must measure it afresh."""
    rng = np.random.default_rng(seed)
    patient = np.repeat(np.arange(80), [24] * 20 + [4] * 60)
    clinic = [np.full(24, rng.integers(40)) for _ in range(20)]
    clinic += [np.repeat(rng.choice(40, 2, replace=False), 2) for _ in range(60)]
    frame = pd.DataFrame({"patient": patient, "clinic": np.concatenate(clinic)})
    y = 0.3 * rng.standard_normal(80)[patient] + 0.6 * rng.standard_normal(40)[frame["clinic"]]
    y += 0.8 * rng.standard_normal(720)
    model = _fit(frame, y, cluster="clinic", terms=[sg.re("patient")])
    assert model.result.converged and model._shared_noise.steps < 20


def test_the_spread_in_a_gamma_fit_rests_on_the_noise_the_rows_show():
    """Rows with heavier tails than a gamma: REML's own dispersion takes the rest for spread."""
    found = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        frame = pd.DataFrame(
            {"who": rng.integers(40, size=3000), "site": rng.integers(60, size=3000)}
        )
        effect = 0.3 * rng.standard_normal(40)
        y = np.exp(effect[frame["who"]] + 1.2 * rng.standard_normal(3000))
        model = _fit(frame, y, family="gamma", link="log", cluster="site", terms=[sg.re("who")])
        found.append(model.random_effects("who").tau_squared / np.var(effect))
    assert np.mean(found) < 1.4  # 3.2 with REML's smoothing read against the rows' own noise.


def test_a_search_that_does_not_settle_says_so(monkeypatch):
    frame, y = _related(4)
    monkeypatch.setattr(cluster_search, "_MOST_STEPS", 1)
    with pytest.warns(UserWarning, match="did not converge.*cluster="):
        model = _fit(frame, y)
    assert not model.result.converged
    assert model.reml_diagnostics()["termination_reason"] == "shared_noise_unsettled"
    monkeypatch.undo()
    model = _fit(frame, y)
    assert model.result.converged
    assert model.reml_diagnostics()["termination_reason"] == "shared_noise_settled"


@pytest.mark.parametrize("seed", [4, 31])
def test_a_curve_carried_by_few_clusters_is_not_flattened(seed):
    """With 15 clusters, absorption shifts each step so early readings must be refreshed.

    Keeping an early absorption estimate would collapse a genuine curve to a straight line.
    """
    frame, noise = _related(seed, clusters=15, curve=np.zeros_like)
    y = noise + 0.8 * np.sin(2 * np.pi * frame["u"])
    assert _fit(frame, y, terms=[sg.s("u")]).term_inference("u").edf > 2.5


def test_the_search_leaves_a_straight_line_for_a_curve_that_bends(monkeypatch):
    """Steps back toward a curve are small there and must not stop the search.

    A margin of a surface starts so, because its likelihood gives no better place.
    """
    frame, noise = _related(0, clusters=40, curve=np.zeros_like)
    y = noise + 0.8 * np.sin(2 * np.pi * frame["u"])
    model = _fit(frame, y, terms=[sg.s("u")])

    def from_a_line(fitted, best, *given, **options):
        start = {name: 1e12 * weight for name, weight in best.lambdas.items()}
        best = dataclasses.replace(best, lambdas=start, converged=False)
        return cluster_search.settle(fitted, best, *given, **options)

    monkeypatch.setattr(fit_ops, "settle", from_a_line)
    monkeypatch.setattr(cluster_search, "likeliest", lambda *given: np.inf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = _fit(frame, y, terms=[sg.s("u")])
    straight, curve = (m.term_inference("u").edf for m in (again, model))
    assert curve > 2.0
    assert straight == pytest.approx(curve, abs=0.05)


# ── every reader ──────────────────────────────────────────────────────────────


def test_every_reader_prints_the_same_errors(panel):
    model, frame = panel.model, panel.frame
    shared = model._shared_noise.errors
    want = {g.name: np.sqrt(np.diag(shared)[1 + g.start : 1 + g.end]) for g in model._groups}

    summary = model.summary()["standard_errors"]["coefficient_se"]
    training = model.metrics(frame, panel.y).coefficient_se
    other = model.metrics(frame.head(200), panel.y[:200]).coefficient_se
    for name, errors in want.items():
        for read in (summary, training, other):
            np.testing.assert_allclose(read[name], errors, rtol=1e-9)
    assert _row(model, "z").se == pytest.approx(want["z"][0])
    levels = model.term_inference("kind")
    np.testing.assert_allclose(np.sort(levels.se_log_relativity)[1:], np.sort(want["kind"]))

    rows = frame.head(5)
    raw = np.column_stack([np.ones(5), np.asarray(model._dm.toarray())[:5]])
    link = np.sqrt(np.einsum("ij,jk,ik->i", raw, shared, raw))
    _, errors = model.predict_link(rows, se_fit=True)
    np.testing.assert_allclose(errors, link, rtol=1e-9)
    assert link.min() > 1.5 * np.min(
        sg.SuperGLM(family="gaussian", terms=panel.terms)
        .fit_reml(frame, panel.y)
        .predict_link(rows, se_fit=True)[1]
    )


def test_tests_use_the_clusters_behind_each_term(panel):
    """Tests and intervals use Student's t on equal clusters minus one, matching ``drop1``."""
    from scipy.stats import t

    model = panel.model
    row = _row(model, "z")
    behind = model._shared_noise.clusters[1 + next(g for g in model._groups if g.name == "z").start]
    assert row.p == pytest.approx(2 * t.sf(abs(row.coef / row.se), behind - 1))
    assert row.ci_high - row.coef == pytest.approx(row.se * t.ppf(0.975, behind - 1))
    dropped = model.drop1(panel.frame, panel.y).set_index("feature")["p_value"]
    assert dropped["z"] == pytest.approx(row.p)
    assert dropped["temp"] == pytest.approx(_row(model, "temp").wald_p)
    text = str(model.summary())
    assert "week" in text
    assert "P>|t|" in text

    # Curve p-values omit the smoothing-estimation allowance that widens confidence bands.
    shared = model._shared_noise
    wider = copy.deepcopy(model)
    wider._shared_noise = dataclasses.replace(shared, errors=4.0 * shared.errors)
    for name in ("_coef_covariance", "_fit_inference_info"):
        wider.__dict__.pop(name, None)
    wider._summary_cache = None
    assert _row(wider, "temp").wald_p == pytest.approx(_row(model, "temp").wald_p)
    assert _row(wider, "temp").curve_se_max == pytest.approx(2 * _row(model, "temp").curve_se_max)


def test_bands_and_intervals_of_a_mean_use_students_t(panel):
    """Intervals use Student's t on equal clusters minus one; robust covariances use normal.

    A curve has one count, each factor level has its own, and so has each predicted mean
    (``tests/test_cluster_noise.py`` checks the counts against their definition).
    """
    from scipy.stats import norm, t

    model, shared, week = panel.model, panel.model._shared_noise, panel.frame["week"]
    robust = model.sandwich_covariance(cluster=week)
    own = {name: slice(1 + g.start, 1 + g.end) for g in model._groups for name in [g.feature_name]}
    curve = t.ppf(0.95, np.min(shared.clusters[own["temp"]]) - 1)
    kind = model.term_inference("kind")
    levels = dict(
        zip(
            [lev for lev in kind.levels if lev != model._specs["kind"]._base_level],
            t.ppf(0.95, shared.clusters[own["kind"]] - 1),
        )
    )
    reach = np.array([levels.get(level, 0.0) for level in kind.levels])
    for name, quantile in (("temp", curve), ("kind", reach)):
        for each, options in ((quantile, {}), (norm.ppf(0.95), {"covariance": robust})):
            term = model.term_inference(name, alpha=0.1, **options)
            half = np.log(term.ci_upper) - term.log_relativity
            np.testing.assert_allclose(half, each * term.se_log_relativity, rtol=1e-9)
        centred = model.term_inference(name, alpha=0.1, centering="mean")
        half = np.log(centred.ci_upper) - centred.log_relativity
        most = np.max(quantile)  # A centred level depends on all levels.
        np.testing.assert_allclose(half, most * centred.se_log_relativity, rtol=1e-9)

    rows = panel.frame.head(5)
    raw = np.column_stack([np.ones(5), np.asarray(model._dm.toarray())[:5]])
    df = shared.means.of(DesignRows(raw, np.arange(raw.shape[1]), (), raw.shape[1]), shared.errors)
    assert np.all((df > 20) & (df < 49))
    for quantile, options in (
        (t.ppf(0.95, df), {}),
        (norm.ppf(0.95), {"covariance": robust}),
    ):
        mean, error = model.predict_link(rows, se_fit=True, **options)
        interval = model.mean_interval(rows, level=0.9, **options)
        np.testing.assert_allclose(interval["mean_upper"], mean + quantile * error, rtol=1e-9)


def test_the_same_numbers_after_saving_releasing_and_copying(panel):
    rows = panel.frame.head(5)
    want = panel.model.mean_interval(rows)
    saved = pickle.loads(pickle.dumps(panel.model))
    released = sg.SuperGLM(
        family="gaussian", terms=panel.terms, cluster="week", retain_fit_state=False
    ).fit_reml(panel.frame, panel.y)
    for model in (saved, released):
        pd.testing.assert_frame_equal(model.mean_interval(rows), want)
        assert _row(model, "temp").wald_p == pytest.approx(_row(panel.model, "temp").wald_p)

    again = panel.model.clone_unfitted().fit_reml(panel.frame, panel.y)
    pd.testing.assert_frame_equal(again.mean_interval(rows), want)
    space = {"X": panel.frame, "y": panel.y}
    exec(panel.model.to_python(), space)  # noqa: S102
    pd.testing.assert_frame_equal(space["model"].mean_interval(rows), want)


def test_a_model_without_clusters_reads_its_errors_as_before(panel):
    """Post-fit ``sandwich_covariance(cluster=)`` beside ``re()`` starts from independent errors."""
    held = {"lambda_policy": LambdaPolicy.fixed(5.0)}
    terms = [sg.s("temp", **held), sg.re("who", **held)]
    fits = [
        sg.SuperGLM(family="gaussian", terms=terms, cluster=c).fit_reml(panel.frame, panel.y)
        for c in ("week", None)
    ]
    errors = [m.sandwich_covariance(cluster=panel.frame["week"]).covariance for m in fits]
    np.testing.assert_allclose(errors[0], errors[1], rtol=1e-8)


def test_fit_ncv_holds_the_clusters_out_and_curve_check_reads_them(panel):
    terms = [sg.s("temp"), sg.s("x")]
    model = _fit(panel.frame, panel.y, cluster="week", terms=terms, method="fit_ncv")
    plain = sg.SuperGLM(family="gaussian", terms=terms)
    plain.fit_ncv(panel.frame, panel.y, groups=panel.frame["week"])
    assert model._reml_lambdas == pytest.approx(plain._reml_lambdas, rel=1e-6)
    assert _row(model, "temp").se is None or model._shared_noise.factors["temp"] > 2.0

    own = panel.model.curve_check()
    pd.testing.assert_frame_equal(own, panel.model.curve_check(cluster=panel.frame["week"]))


def test_the_cluster_column_is_no_feature_unless_asked_for():
    frame, y = _related(3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        model = sg.SuperGLM(family="gaussian", splines=["v"], cluster="group")
    assert set(model.fit_reml(frame, y)._specs) == {"u", "v"}


# ── refusals ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("horizon", [0, 2.5, True])
def test_a_horizon_is_a_whole_number_of_labels(horizon):
    with pytest.raises(ValueError, match="horizon"):
        sg.SuperGLM(terms=["u"], cluster="group", horizon=horizon)


def test_a_horizon_needs_its_clusters():
    from superglm.sklearn import SuperGLMClassifier, SuperGLMRegressor

    with pytest.raises(ValueError, match="cluster"):
        sg.SuperGLM(terms=["u"], horizon=5)
    frame, y = _related(0, clusters=25)
    for wrapper in (SuperGLMRegressor(family="gaussian", horizon=5), SuperGLMClassifier(horizon=5)):
        with pytest.raises(ValueError, match="cluster"):
            wrapper.fit(frame, y > 0)


def _one_label(frame):
    return frame.assign(group=1)


def _text_date(frame, form):
    days = pd.Timestamp("2024-01-20") + pd.to_timedelta(frame["group"], unit="D")
    return days.dt.strftime(form)


def _blank_label(frame):
    return frame.assign(group=frame["group"].astype(float).where(frame.index != 5))


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda frame: frame.drop(columns="group"), "no column 'group'"),
        (_blank_label, "1 positive-weight row"),
        (_one_label, "two different labels"),
        (lambda frame: frame.assign(group=_text_date(frame, "%d/%m/%Y")), "sort in time"),
    ],
)
def test_labels_a_fit_cannot_use_are_named(change, said):
    frame, y = _related(0)
    with pytest.raises(ValueError, match=said):
        _fit(change(frame), y, horizon=2)


def test_text_that_sorts_in_time_is_read_as_the_dates_it_names():
    frame, y = _related(0)
    dates = _fit(frame.assign(group=pd.to_datetime(_text_date(frame, "%Y-%m-%d"))), y, horizon=2)
    text = _fit(frame.assign(group=_text_date(frame, "%Y-%m-%d")), y, horizon=2)
    np.testing.assert_array_equal(dates._shared_noise.errors, text._shared_noise.errors)


@pytest.mark.parametrize("horizon", [None, 2])
@pytest.mark.parametrize(
    "kind", ["curve", "curve by factor", "surface", "curve by number", "curve beside levels"]
)
def test_a_column_with_one_value_leaves_the_rest_as_without_it(kind, horizon):
    """A rate that never moved: no crash, errors as without it, and none away from its value."""
    frame, y = _related(5, clusters=20, shared=0.2)
    frame["rate"], frame["kind"] = 0.3, np.tile(list("abcd"), len(frame) // 4)
    frame["who"] = np.random.default_rng(1).integers(0, 40, len(frame))
    v, rate = sg.s("v"), sg.s("rate", knots=[0.25, 0.5, 0.75], boundary=(0, 1))
    number, by = sg.term("rate", sg.Numeric()), sg.cat("kind")
    whole, without = {
        "curve": ([v, rate], [v]),
        "curve by factor": ([v, rate, by, sg.interaction(rate, by)], [v, by]),
        "surface": ([v, rate, sg.ti("v", "rate")], [v]),
        "curve by number": ([v, number, sg.interaction(v, number)], [v]),
        "curve beside levels": ([v, rate, sg.re("who")], [v, sg.re("who")]),
    }[kind]
    options = {"horizon": horizon, "direct_solve": "gram"}
    found, expected = (_fit(frame, y, terms=terms, **options) for terms in (whole, without))
    (mean, error), (its, own) = (m.predict_link(frame, se_fit=True) for m in (expected, found))
    np.testing.assert_allclose(own, error, rtol=1e-2)
    assert np.max(np.abs(its - mean) / error) < 1e-2
    assert np.isnan(found.predict_link(frame[:5].assign(rate=0.8), se_fit=True)[1]).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_errors_of_a_level_seen_at_one_value_do_not_hang_on_the_order_of_the_rows(seed):
    """A level seen at one value has its curve spanned by the level indicator.

    Rounding in its penalised part must neither move standard errors with row order nor inflate
    them.
    """
    frame, y = _related(5, clusters=20, shared=0.2)
    frame["kind"] = np.tile(list("abcd"), len(frame) // 4)
    frame.loc[frame["kind"] == "b", "v"] = 0.4
    v, kind = sg.s("v", knots=[0.25, 0.5, 0.75], boundary=(0, 1)), sg.cat("kind")
    terms, order = [v, kind, sg.interaction(v, kind)], np.random.default_rng(seed).permutation(400)
    one, other = (_fit(frame.iloc[rows], y[rows], terms=terms) for rows in (np.arange(400), order))
    errors = [model.predict_link(frame, se_fit=True)[1] for model in (one, other)]
    np.testing.assert_allclose(*errors, rtol=1e-8)
    found, expected = (model._shared_noise for model in (one, other))
    assert found.factors == pytest.approx(expected.factors, rel=1e-8)
    assert found.carried == pytest.approx(expected.carried, rel=1e-8)
    assert found.carried["v:kind[b]"] == 0.0  # No cluster noise is measured on a spanned curve.
    plain = sg.SuperGLM(family="gaussian", terms=terms).fit_reml(frame, y)
    printed = [_row(model, "kind[b]").se for model in (one, other, plain)]
    assert printed == pytest.approx(
        [printed[-1]] * 3, rel=0.1
    )  # Printed ~9,829 instead of ~0.37 before the fix.


@pytest.mark.parametrize(
    "kind",
    [
        "line",
        "line beside its number",
        "curve beside its levels",
        "with selection beside its levels",
    ],
)
def test_a_curve_whose_bend_no_row_tells_errs_as_the_model_without_it(kind):
    """Curves whose penalised part carries no data information match the model without them.

    Rounding in the uninformed penalised directions must not move SEs, confidence bands or p-values
    across row orders.
    """
    frame, y = _related(5, clusters=25, shared=0.2)
    rng, options = np.random.default_rng(1), {"knots": [0.25, 0.5, 0.75], "boundary": (0, 1)}
    frame["on"] = frame["copy"] = (rng.random(len(frame)) < 0.4) * 1.0
    frame["hour"] = rng.integers(0, 3, len(frame)) / 2.0
    frame["at"] = frame["hour"].astype(str)
    v, line, number = sg.s("v"), sg.s("on", **options), sg.term("copy", sg.Numeric())
    curve, levels = sg.s("hour", select="selection" in kind, **options), sg.cat("at")
    whole, without = {
        "line": ([v, line], [v, number]),
        "line beside its number": ([v, line, number], [v, number]),
    }.get(kind, ([v, curve, levels], [v, levels]))
    expected = _fit(frame, y, terms=without)
    for rows in (np.arange(len(frame)), rng.permutation(len(frame))):
        found = _fit(frame.iloc[rows], y[rows], terms=whole)
        its, own = (model.predict_link(frame, se_fit=True) for model in (found, expected))
        np.testing.assert_allclose(its, own, rtol=1e-6)
        its, own = (model.mean_interval(frame) for model in (found, expected))
        np.testing.assert_allclose(its, own, rtol=1e-6)
        if kind == "line":
            assert _row(found, "on").wald_p == pytest.approx(_row(expected, "copy").p, rel=0.05)


@pytest.mark.parametrize("term", ["factor", "special levels"])
def test_blank_rows_of_no_weight_leave_the_bands_as_without_them(term):
    """Zero-weight blank rows under ``missing='average'`` must not change level confidence bands.

    Those level blocks are stored densely, so they must still count clusters by level rather than
    as a numeric slope.
    """
    frame, y = _related(5, clusters=9, shared=0.3)
    row = np.arange(len(frame))
    blank, rare = row % 7 == 0, np.where(frame["group"] < 4, "c", "d")
    seen = np.where(row % 3 == 0, rare, np.where(row % 2, "a", "b"))
    frame["kind"] = np.where(blank, None, seen)
    kind = {
        "factor": sg.cat("kind", missing="average"),
        "special levels": sg.term(
            "kind",
            sg.OrderedCategorical(
                order=["a", "b", "c", "d"],
                specials=["c", "d"],
                basis=sg.Polynomial(1),
                missing="average",
            ),
        ),
    }[term]
    terms = [sg.s("v", knots=[0.25, 0.5, 0.75], boundary=(0, 1)), kind]
    expected = _fit(frame[~blank], y[~blank], terms=terms)
    model = sg.SuperGLM(family="gaussian", terms=terms, cluster="group")
    found = model.fit_reml(frame, y, sample_weight=np.where(blank, 0.0, 1.0))
    its, own = (each.mean_interval(frame[~blank]) for each in (found, expected))
    np.testing.assert_allclose(its, own, rtol=1e-6)


def test_a_column_that_repeats_another_does_not_blank_the_intercept():
    frame, y = _related(6)
    frame["twice"] = 2 * frame["v"]
    model = _fit(frame, y, terms=[sg.term("v", sg.Numeric()), sg.term("twice", sg.Numeric())])
    assert _row(model, "Intercept").se > 0.0
    assert _blank(_row(model, "v"))


@pytest.mark.parametrize(
    ("options", "method", "said"),
    [
        ({"terms": [sg.s("v", constraint=sg.Constraint.fit.increasing)]}, "fit_reml", "'v'"),
        ({"terms": [sg.s("v", constraint=sg.Constraint.postfit.increasing)]}, "fit_reml", "'v'"),
        ({"selection_penalty": 0.1}, "fit", "selection_penalty"),
        ({}, "fit_path", "fit_path"),
        ({"horizon": 3}, "fit_ncv", "neighbours="),
        (
            {"terms": ["v", sg.interaction(sg.FactorSmooth("v", group="group", basis="sz"))]},
            "fit_reml",
            "basis='sz'",
        ),
    ],
)
def test_what_clusters_cannot_do_yet_is_refused_before_a_solve(options, method, said):
    frame, y = _related(0, clusters=25)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=said):
            _fit(frame, y, method=method, **options)
