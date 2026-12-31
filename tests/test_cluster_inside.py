"""Levels whose rows all lie in one cluster, beside levels that span several.

Leaving out its only cluster leaves nothing of such a level, so its error is worked out from what
the other levels show: the spread between levels, and how alike rows of one cluster are.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

import superglm as sg
from superglm.types import LambdaPolicy
from tests._cluster_reference import Dense


def _fit(frame, y, terms, *, cluster="site", **options):
    model = sg.SuperGLM(family="gaussian", terms=terms, cluster=cluster, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit_reml(frame, y)


def _workers(rng, sites=20, single=12, several=12, visits=20, horizon=1, each=5):
    """Visits by workers at one site (or stretch of labels) and by workers at ``each`` sites."""
    who = np.repeat(np.arange(single + several), visits)
    site = np.empty(len(who), dtype=int)
    for worker in range(single + several):
        first = rng.integers(sites - 2 * horizon + 1)
        its = first + rng.integers(2 * horizon if horizon > 1 else 1, size=visits)
        if worker >= single:
            its = np.repeat(rng.choice(sites, each, replace=False), visits // each)
        site[who == worker] = its
    return pd.DataFrame({"who": who, "site": site})


def _row_noise(dense, who, near):
    """Return dense-matrix row-noise moments on workers 12..23 before sign clamping.

    Returns ``((a, b), only_own, only_alike, common, typical)`` from worker-demeaned residuals,
    scaled to average curvature ``typical``: own noise ``a``, same-worker shared noise ``b``,
    single-component fallbacks when the other is zero, and cross-worker shared noise ``common``.
    """
    on = who >= 12
    typical = np.mean(dense.curvature[on])
    root = np.sqrt(dense.curvature / typical)
    mean = (root[:, None] * np.equal.outer(who, np.arange(12, 24)))[on]
    mean = mean / np.linalg.norm(mean, axis=0)
    M = np.eye(on.sum()) - mean @ mean.T
    r = M @ (dense.score / np.sqrt(dense.curvature))[on] / np.sqrt(dense.phi)
    # The moments of the residuals and of their pairs, with one more pair beside the data.
    each, one = r @ r / np.trace(M), np.equal.outer(who, who)[np.ix_(on, on)]
    Q = np.outer(root[on], root[on]) * near[np.ix_(on, on)]
    # Visits of two workers: as if the workers' means had taken the same share from every visit.
    share = np.trace(Q * one @ M) / on.sum()
    common = (r @ (Q * ~one) @ r + 2.0 * each) / (share**2 * np.sum(Q**2 * ~one) + 2.0)
    common = np.clip(common, 0.0, each)
    Q = Q * one
    pairs, size = Q - np.diag(np.diag(Q)), r @ r + 2.0 * each
    first = np.trace(M) + 2.0, np.trace(Q @ M) + 2.0
    second = np.trace(pairs @ M), np.trace(pairs @ M @ Q @ M) + 2.0
    found = np.linalg.solve([first, second], [size, r @ pairs @ r + 2.0 * common])
    return found, size / first[0], size / first[1], common, typical


@pytest.mark.parametrize(
    ("seed", "options", "rule"),
    [
        (3, {}, None),
        (3, {"horizon": 3}, None),
        (3, {"each": 20}, None),
        (7, {"shocks": 0}, "own"),
        (2, {"horizon": 3, "shocks": 3, "apart": 0.0}, "shared"),
        (3, {"sites": "random"}, "phi"),
        (3, {"sites": "fixed"}, "phi"),
        (3, {"counts": True}, None),
        (0, {"counts": True, "sites": "random"}, "own"),
    ],
    ids=[
        "both",
        "overlap",
        "each site once",
        "own",
        "shared",
        "beside random sites",
        "beside fixed sites",
        "counts",
        "counts beside random sites",
    ],
)
def test_errors_of_single_cluster_levels_match_their_definition(seed, options, rule):
    """What rows share of the noise and each level's variance, from dense matrices over the rows."""
    given = {"horizon": 1, "each": 5, "shocks": 30, "apart": 1.0, "sites": None, "counts": False}
    horizon, each, shocks, apart, sites, counts = {**given, **options}.values()
    rng = np.random.default_rng(seed)
    frame = _workers(rng, sites=30, horizon=horizon, each=each)
    who, site, weights = frame["who"].to_numpy(), frame["site"].to_numpy(), rng.random(480) + 0.5
    y = 0.4 * rng.standard_normal(24)[who] + apart * rng.random(480)
    if shocks:
        y += 0.6 * rng.standard_normal(shocks)[site * shocks // 30]
    if counts:
        y = rng.poisson(np.exp(y + rng.standard_normal(480))).astype(float)
    family = "poisson" if counts else "gaussian"
    terms = {None: [], "random": [sg.re("site")], "fixed": [sg.cat("site")]}[sites]
    terms = [sg.re("who"), *terms]
    model = sg.SuperGLM(family=family, terms=terms, cluster="site", horizon=horizon)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y, sample_weight=weights)

    dense, shared = Dense(model, site, y, weights, horizon), model._shared_noise
    labels = np.unique(site, return_inverse=True)[1]
    near = np.maximum(1.0 - np.abs(np.subtract.outer(labels, labels)) / horizon, 0.0)
    (own, alike), only_own, only_alike, common, typical = _row_noise(dense, who, near)
    decided = "own" if alike < 0.0 else "shared" if own < 0.0 else None
    own, alike = {"own": (only_own, 0.0), "shared": (0.0, only_alike)}.get(decided, (own, alike))
    if own < 1.0 - alike:
        own, decided = 1.0 - alike, "phi"  # Noise that other terms took up is still noise.
    assert decided == rule and (own > 1.5) == counts

    # Given the other coefficients, each of these levels errs by the noise of its rows and by its
    # penalty, and moves with the others. A fixed effect that one site settles is as unknown.
    rows = np.column_stack([np.ones(480), dense.raw])
    whole = rows.T @ (dense.curvature[:, None] * rows) + dense.S
    inside, of_sites = np.arange(1, 13), np.arange(25, len(whole))
    if sites == "random":
        inside = np.append(inside, of_sites)
    unknown = np.concatenate([inside, [0], of_sites]) if sites == "fixed" else inside
    rest = np.setdiff1d(np.arange(len(whole)), unknown)
    solve = np.linalg.inv(whole[np.ix_(unknown, unknown)])
    alone, h = rows[who < 12][:, unknown], dense.curvature[who < 12]
    common = min(common, alike)
    K = common * near + (alike - common) * near * np.equal.outer(who, who)
    K = np.outer(h, h) / typical * K[np.ix_(who < 12, who < 12)]
    beyond = alone.T @ ((own - 1.0) * np.diag(h) + K) @ alone
    beyond[:12, :12] += (shared.priors["who"] - 1.0) * dense.S[1:13, 1:13]
    moves = solve @ whole[np.ix_(unknown, rest)]
    want = dense.phi * (solve + solve @ beyond @ solve)
    want = (want + moves @ shared.tests[np.ix_(rest, rest)] @ moves.T)[: len(inside), : len(inside)]
    np.testing.assert_allclose(shared.tests[np.ix_(inside, inside)], want, atol=2e-3 * want.max())
    assert np.all(np.isinf(shared.clusters[inside])) and np.all(np.isfinite(shared.clusters[rest]))


def test_single_site_workers_hold_their_means_beside_workers_at_several_sites():
    """Sites share 80% of the noise, and 12 workers of 24 work at a single one."""
    held, spreads = [], []
    for seed in range(25):
        rng = np.random.default_rng([5, seed])
        frame, effect = _workers(rng), 0.4 * rng.standard_normal(24)
        y = effect[frame["who"]] + 0.9 * rng.standard_normal(20)[frame["site"]]
        model = _fit(frame, y + 0.45 * rng.standard_normal(480), [sg.re("who")])
        workers = pd.DataFrame({"who": np.arange(24)})
        mean, (_, error) = model.mean_interval(workers), model.predict_link(workers, se_fit=True)
        held.append((mean["mean_lower"] <= effect) & (effect <= mean["mean_upper"]))
        spreads.append(model.random_effects("who").tau_squared)
        # Their own site is no count of the sites behind them.
        assert np.max((mean["mean_upper"] - mean["mean"])[:12] / error[:12]) < 2.4
    held = np.array(held)
    assert held[:, :12].mean() > 0.88 and held[:, 12:].mean() > 0.88
    assert np.mean(spreads) < 0.45  # 0.16 is true, and their sites' noise would add 0.8


def test_two_workers_at_one_site_differ_by_their_own_noise_alone():
    """Their site's noise is in both. Nine other workers see every site and show how much it is."""
    held, sizes = [], []
    for seed in range(20):
        rng = np.random.default_rng([6, seed])
        who, site = np.repeat(np.arange(49), 20), np.empty(980, dtype=int)
        site[:800], site[800:] = np.repeat(np.arange(20), 40), np.tile(np.arange(20), 9)
        effect = 0.5 * rng.standard_normal(49)
        y = effect[who] + rng.standard_normal(20)[site] + 0.5 * rng.standard_normal(980)
        model = _fit(pd.DataFrame({"who": who, "site": site}), y, [sg.re("who")])
        one, two = (pd.DataFrame({"who": np.arange(first, 40, 2)}) for first in (0, 1))
        gap, error = model.predict_link(one, reference=two, se_fit=True)
        off = gap - effect[:40:2] + effect[1:40:2]
        held.append(np.abs(off) <= 1.96 * error)
        sizes.append(np.sqrt(np.mean(error**2) / np.mean(off**2)))
    assert np.mean(held) > 0.9 and np.mean(sizes) < 1.4  # 4.6 with a site for each of them.


def test_one_stray_row_does_not_change_how_every_other_level_is_judged():
    """29 workers at a site each, and one with a single visit elsewhere: nothing jumps."""
    rng = np.random.default_rng(8)
    site = np.repeat(np.arange(30), 20)
    y = rng.standard_normal(30)[site] + rng.standard_normal(600)
    whole = _fit(pd.DataFrame({"site": site, "who": site}), y, [sg.re("who")])
    moved = np.where(np.arange(600) == 599, 0, site)
    stray = _fit(pd.DataFrame({"site": moved, "who": site}), y, [sg.re("who")])
    errors = [np.sqrt(np.diag(model._shared_noise.errors))[1:30] for model in (whole, stray)]
    np.testing.assert_allclose(errors[1], errors[0], rtol=0.3)
    assert stray._reml_lambdas["who"] == pytest.approx(whole._reml_lambdas["who"], rel=0.2)


@pytest.mark.parametrize("sites", [5, 20])
def test_an_unused_level_leaves_the_errors_of_the_others_alone(sites):
    """Its own interval, the spread between levels, rests on no site of its own."""
    rng = np.random.default_rng(1)
    site = np.repeat(np.arange(sites), 20)
    y = rng.standard_normal(sites)[site] + rng.standard_normal(len(site))
    frame = pd.DataFrame({"site": site})
    rows = frame.drop_duplicates()
    plain, more = (
        _fit(frame, y, [sg.re("site", levels=list(range(count)))]) for count in (sites, sites + 1)
    )
    want = plain.predict_link(rows, se_fit=True)[1]
    np.testing.assert_allclose(more.predict_link(rows, se_fit=True)[1], want, rtol=1e-6)
    assert np.all(np.isinf(more.term_inference("site").interval_df))


def test_workers_at_one_site_alone_keep_the_spread_that_their_smoothing_stands_for():
    """Beside a curve that the sites do judge, every spread is read against the search's noise."""
    rng = np.random.default_rng(1)
    site, who, x = (
        np.repeat(np.arange(14), 8),
        np.repeat(np.arange(28), 4),
        np.tile(np.linspace(0, 1, 4), 28),
    )
    y = 0.6 * rng.standard_normal(28)[who] + 1.5 * rng.standard_normal(14)[site] * (x - 0.5)
    y += np.sin(6 * x) + 0.3 * rng.standard_normal(112)
    frame = pd.DataFrame({"site": site, "who": who, "x": x})
    model = _fit(frame, y, [sg.s("x", k=4), sg.re("who")])
    dense = Dense(model, site, y, np.ones(112))
    name, columns, _, weight = next(part for part in dense.parts if part[0] == "who")
    own = slice(1 + columns.start, 1 + columns.stop)
    df = 28 - weight * np.trace(dense.B[own, own])
    size = np.sum(model._solver_pirls_result().beta[columns] ** 2)
    assert model._shared_noise.carried == pytest.approx({"x": 14.0, "who": 0.0}, rel=1e-6)
    assert model.random_effects("who").tau_squared == pytest.approx(size / df, rel=0.006)


def test_the_noise_of_a_factor_smooths_constant_stays_out_of_its_slopes():
    """Two workers seen only at x = 0, at one site and at two, know the same of their slopes."""
    rng = np.random.default_rng(4)
    site = np.repeat(np.arange(44), 20)
    who = np.where(site < 2, 0, np.where(site < 4, 1, 2 + (site - 4) // 5))
    site[:40] = 0
    x = np.where(who < 2, 0.0, np.tile(np.linspace(-1.0, 1.0, 20), 44))
    y = rng.standard_normal(10)[who] + rng.standard_normal(44)[site] + 0.25 * rng.random(880)
    fixed = {"wiggle": LambdaPolicy.fixed(10.0), "null_1": LambdaPolicy.fixed(0.1)}
    smooth = sg.FactorSmooth("x", group="who", k=5, basis="fs", lambda_policy=fixed)
    model = _fit(pd.DataFrame({"site": site, "who": who, "x": x}), y, [sg.interaction(smooth)])
    ends = [pd.DataFrame({"who": [0, 1], "x": [end, end]}) for end in (1.0, -1.0)]
    error = model.predict_link(ends[0], reference=ends[1], se_fit=True)[1]
    assert error[0] == pytest.approx(error[1], rel=1e-3)


def test_a_factor_smooths_level_stands_on_its_own_sites():
    """Worker 0 is seen at three sites of 43, and each of the other four at ten."""
    rng = np.random.default_rng(2)
    site = np.repeat(np.arange(43), 24)
    who, x = np.where(site < 3, 0, 1 + site % 4), np.tile(np.linspace(-1.0, 1.0, 24), 43)
    y = rng.standard_normal(5)[who] + rng.standard_normal(43)[site] + rng.random(len(site))
    smooth = sg.interaction(sg.FactorSmooth("x", group="who", k=5, basis="fs"))
    model = _fit(pd.DataFrame({"site": site, "who": who, "x": x}), y, [smooth])
    behind = model._shared_noise.clusters[1::5]
    assert behind[0] < 4.0 and np.all(behind[1:] > 9.0)
    middle = pd.DataFrame({"who": np.arange(5), "x": 0.0})
    mean, (_, error) = model.mean_interval(middle), model.predict_link(middle, se_fit=True)
    reach = (mean["mean_upper"] - mean["mean"]) / error
    np.testing.assert_allclose(reach, t.ppf(0.975, behind - 1.0), rtol=0.02)


def test_a_level_at_one_site_does_not_take_another_levels_degrees_of_freedom():
    """One worker at two sites leaves the 1.96 of 28 workers with a site of their own."""
    rng = np.random.default_rng(11)
    site = np.repeat(np.arange(30), 10)
    who = np.minimum(site, 28)
    y = rng.standard_normal(29)[who] + 0.5 * rng.standard_normal(30)[site] + rng.random(300)
    model = _fit(pd.DataFrame({"site": site, "who": who}), y, [sg.re("who")])
    term = model.term_inference("who")
    reach = (np.log(term.ci_upper) - term.log_relativity) / term.se_log_relativity
    at = np.array([int(level) for level in term.levels])
    np.testing.assert_allclose(reach[at < 28], 1.959964, rtol=1e-6)
    assert reach[at == 28] > t.ppf(0.975, 2)
