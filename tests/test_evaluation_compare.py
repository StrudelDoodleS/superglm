"""Paired comparison of any two models, the mean Murphy diagram, and the share a refit undid.

References: statsmodels' weighted least squares (HC1 and cluster covariances), exact
quadrature of the elementary scores, simulation from known laws, and numbers pinned from
master before the change.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

import superglm as sg
import superglm.evaluation._moments as moments
from superglm import Categorical, GammaLS, Numeric, SuperGLM, SuperLSS, cat, s
from superglm.evaluation import Forecast, elementary_mean_scores, refit_undo
from superglm.evaluation._bregman import BregmanScore
from superglm.evaluation._law import row_law
from superglm.evaluation._moments import PairedUnits, paired_summary

U = 2.0**-53


def _book(n: int, seed: int):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.uniform(18.0, 80.0, n), "region": rng.choice(list("abcd"), n)})
    e = rng.uniform(0.1, 1.0, n)
    rate = (
        0.08
        * np.exp(0.6 * np.exp(-(X["age"] - 18.0) / 10.0))
        * np.where(X["region"] == "a", 1.3, 1.0)
    )
    return X, e, rng.poisson(rate * e) / e


@pytest.fixture(scope="module")
def two_glms():
    X, e, y = _book(4000, 31)
    full = SuperGLM(family="poisson", features={"age": Numeric(), "region": Categorical()}).fit(
        X, y, sample_weight=e
    )
    small = SuperGLM(family="poisson", features={"region": Categorical()}).fit(
        X, y, sample_weight=e
    )
    return full, small, X, e, y


# --------------------------------------------------------------------------- #
# Row 7: the paired mean and its HC1 standard error; frequency weights replicate
# --------------------------------------------------------------------------- #


def test_the_paired_difference_is_statsmodels_weighted_least_squares(two_glms) -> None:
    sm = pytest.importorskip("statsmodels.api")
    full, small, X, e, y = two_glms
    result = sg.compare(full, small, X, y, sample_weight=e, by="region")
    score = BregmanScore(1.0)
    d = score.loss(full.predict(X), y) - score.loss(small.predict(X), y)
    reference = sm.WLS(d, np.ones(len(d)), weights=e).fit(cov_type="HC1")
    assert result.overall["mean_diff"] == pytest.approx(reference.params[0], rel=1e-12, abs=0)
    assert result.overall["se"] == pytest.approx(reference.bse[0], rel=1e-10, abs=0)
    assert result.overall["n"] == len(d)
    assert result.averaged == "per_unit_weight" and result.score == "poisson"
    for region, row in result.by_segment.iterrows():
        inside = (X["region"] == region).to_numpy()
        part = sm.WLS(d[inside], np.ones(inside.sum()), weights=e[inside]).fit(cov_type="HC1")
        assert row["mean_diff"] == pytest.approx(part.params[0], rel=1e-12, abs=0)
        assert row["se"] == pytest.approx(part.bse[0], rel=1e-10, abs=0)


def test_frequency_weights_equal_duplicated_rows() -> None:
    rng = np.random.default_rng(32)
    n = 600
    X = pd.DataFrame({"g": rng.choice(list("abc"), n), "x": rng.uniform(0, 1, n)})
    counts = rng.integers(1, 4, n).astype(float)
    y = rng.poisson(0.2 * np.exp(X["x"].to_numpy())).astype(float)
    model = lambda features: SuperGLM(  # noqa: E731
        family="poisson", features=features, weight_semantics="frequency"
    ).fit(X, y, sample_weight=counts)
    a = model({"g": Categorical(), "x": Numeric()})
    b = model({"g": Categorical()})
    compressed = sg.compare(a, b, X, y, sample_weight=counts, by="g")
    repeat = np.repeat(np.arange(n), counts.astype(int))
    expanded = sg.compare(a, b, X.iloc[repeat], y[repeat], by="g")
    for key in ("mean_diff", "se", "t"):
        assert compressed.overall[key] == pytest.approx(expanded.overall[key], rel=1e-12, abs=0)
    assert compressed.overall["n"] == expanded.overall["n"] == int(counts.sum())
    pd.testing.assert_frame_equal(compressed.by_segment, expanded.by_segment, rtol=1e-12)


# --------------------------------------------------------------------------- #
# Row 8: clusters
# --------------------------------------------------------------------------- #


def test_frequency_weights_and_duplicated_rows_agree_on_a_heavy_tail() -> None:
    """Grouped frequency-weighted rows would trigger a false heavy-tail note that disappears when the same observations are expanded one per row."""
    rng = np.random.default_rng(522)
    size = np.where(np.arange(100) % 17 == 0, 2400, 60)
    X = pd.DataFrame({"x": np.repeat(np.linspace(-1.0, 1.0, 100), 2)})
    X["z"] = np.repeat(rng.normal(size=100), 2)
    chance = 1.0 / (1.0 + np.exp(1.8 - 0.4 * X["x"][::2] - 0.3 * X["z"][::2]))
    lapsed = rng.binomial(size, chance)
    y, w = np.tile([0.0, 1.0], 100), np.column_stack([size - lapsed, lapsed]).ravel()
    a, b = (
        SuperGLM(
            family="binomial",
            features={name: Numeric()},
            selection_penalty=0.0,
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=w)
        for name in ("x", "z")
    )
    each = np.repeat(np.arange(200), w)
    for which in ("squared_error", "log"):
        grouped = sg.compare(a, b, X, y, which=which, sample_weight=w)
        single = sg.compare(a, b, X.iloc[each].reset_index(drop=True), y[each], which=which)
        assert grouped.notes == single.notes == ()


def test_the_cluster_standard_error_is_statsmodels_cluster_covariance(two_glms) -> None:
    sm = pytest.importorskip("statsmodels.api")
    full, small, X, e, y = two_glms
    policy = np.arange(len(y)) // 4
    result = sg.compare(full, small, X, y, sample_weight=e, clusters=policy)
    score = BregmanScore(1.0)
    d = score.loss(full.predict(X), y) - score.loss(small.predict(X), y)
    reference = sm.WLS(d, np.ones(len(d)), weights=e).fit(
        cov_type="cluster", cov_kwds={"groups": policy}
    )
    assert result.overall["se"] == pytest.approx(reference.bse[0], rel=1e-10, abs=0)
    assert result.clusters["groups"] == 1000 and result.clusters["df"] == 999
    t = result.overall["t"]
    assert result.clusters["p"] == pytest.approx(2 * stats.t.sf(abs(t), 999), rel=1e-12, abs=0)


@pytest.mark.slow
def test_clustering_holds_the_size_that_ignoring_repeated_policies_breaks() -> None:
    """Two exchangeable forecasts whose errors are fixed per policy over six years: the true
    mean difference is zero. Rows of one policy share their score differences, so a test that
    treats them as independent rejects too often; the clustered one keeps its size."""
    rng = np.random.default_rng(20261203)
    policies, years = 300, 6
    unclustered = clustered = 0
    for _ in range(400):
        truth = np.repeat(rng.gamma(2.0, 0.5, policies), years)
        noise_a = np.repeat(rng.normal(0.0, 0.7, policies), years)
        noise_b = np.repeat(rng.normal(0.0, 0.7, policies), years)
        y = rng.poisson(truth).astype(float)
        a, b = truth * np.exp(noise_a), truth * np.exp(noise_b)
        policy = np.repeat(np.arange(policies), years)
        plain = sg.compare(a, b, None, y, which="poisson")
        grouped = sg.compare(a, b, None, y, which="poisson", clusters=policy)
        unclustered += abs(plain.overall["t"]) > stats.norm.ppf(0.975)
        clustered += grouped.clusters["p"] < 0.05
    assert unclustered / 400 > 0.10
    assert 0.02 <= clustered / 400 <= 0.08


# --------------------------------------------------------------------------- #
# Row 9: the mean Murphy diagram
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(("x", "y"), [(0.3, 1.7), (2.5, 0.4), (1.2, 0.0), (0.05, 3.0)])
def test_elementary_scores_mix_into_each_deviance(x: float, y: float) -> None:
    """``int L_theta(x, y) phi''(theta) d theta``: weight 1 gives half the squared error,
    ``2 / theta`` the Poisson deviance, ``2 theta^-p`` the Tweedie deviance."""
    low, high = min(x, y), max(x, y)

    def mixed(curvature) -> float:
        def integrand(theta: float) -> float:
            return elementary_mean_scores([x], [y], [theta])[0, 0] * curvature(theta)

        return integrate.quad(integrand, low, high, epsabs=0.0, epsrel=1e-13, limit=200)[0]

    assert mixed(lambda t: 1.0) == pytest.approx(0.5 * (y - x) ** 2, rel=1e-10, abs=0)
    poisson = 2.0 * ((y * np.log(y / x) if y > 0 else 0.0) - (y - x))
    assert mixed(lambda t: 2.0 / t) == pytest.approx(poisson, rel=1e-10, abs=0)
    p = 1.5
    tweedie = 2.0 * (
        y ** (2 - p) / ((1 - p) * (2 - p)) - y * x ** (1 - p) / (1 - p) + x ** (2 - p) / (2 - p)
    )
    assert mixed(lambda t: 2.0 * t**-p) == pytest.approx(tweedie, rel=1e-10, abs=0)
    assert BregmanScore(1.5).loss(np.array([x]), np.array([y]))[0] == pytest.approx(
        tweedie, rel=1e-10, abs=0
    )


def _exchangeable(rng, n: int):
    truth = rng.gamma(2.0, 0.1, n)
    y = rng.poisson(truth).astype(float)
    return truth * np.exp(rng.normal(0, 0.3, n)), truth * np.exp(rng.normal(0, 0.3, n)), y


@pytest.mark.slow
def test_the_sup_t_band_covers_zero_for_equal_models() -> None:
    """Exchangeable forecasts score the same in expectation at every cut-off. The sup-t band
    covers zero at every cut-off in at least 93% of 400 books; the pointwise band, at
    ``1.96`` standard errors, in under 60%."""
    rng = np.random.default_rng(20261204)
    grid = np.geomspace(0.05, 0.6, 40)
    simultaneous = pointwise = 0
    for book in range(400):
        a, b, y = _exchangeable(rng, 2000)
        murphy = sg.compare(
            a, b, None, y, which="poisson", murphy="mean", thresholds=grid, seed=book
        ).murphy
        reach = np.abs(murphy.difference)
        simultaneous += np.all(reach <= murphy.sup_t * murphy.difference_se)
        pointwise += np.all(reach <= 1.96 * murphy.difference_se)
    assert simultaneous / 400 >= 0.93
    assert pointwise / 400 < 0.60


def test_the_sup_t_value_is_one_whatever_basis_an_eigensolver_returns(monkeypatch) -> None:
    """A correlation of six identical 2 x 2 blocks has two eigenvalues, each six times, and the
    identity one, twelve times; any orthonormal basis of an eigenspace is a correct
    eigendecomposition, and another LAPACK may return another. The sup-t value is the same
    from each basis to rounding, since its draws go through the principal root, and the
    identity's is within Monte Carlo error of Sidak's exact ``z_{(1 + 0.95^(1/12)) / 2}``.
    Mutation check: drawing through ``vectors sqrt(values)`` moves it with the basis, from 2.861
    to 2.825 on the blocks."""
    from superglm.evaluation.murphy import sup_t_critical

    m, rho = 6, 0.6
    low = np.kron(np.eye(m), [[1.0], [-1.0]]) / np.sqrt(2.0)
    high = np.kron(np.eye(m), [[1.0], [1.0]]) / np.sqrt(2.0)
    rotation, _ = np.linalg.qr(np.random.default_rng(5).standard_normal((m, m)))
    cases = (
        (
            np.kron(np.eye(m), [[1.0, rho], [rho, 1.0]]),
            np.repeat([1.0 - rho, 1.0 + rho], m),
            lambda q: np.hstack([low @ q, high @ q]),
        ),
        (np.eye(2 * m), np.ones(2 * m), lambda q: np.kron(np.eye(2), q)),
    )
    for correlation, values, basis in cases:
        found = []
        for q in (np.eye(m), rotation):
            eigh = lambda *_, v=values, b=basis(q), **__: (v.copy(), b.copy())  # noqa: E731
            monkeypatch.setattr(np.linalg, "eigh", eigh)
            found.append(sup_t_critical(correlation, alpha=0.05, seed=42))
        assert found[1] == pytest.approx(found[0], rel=64 * U, abs=0)
    sidak = stats.norm.ppf((1.0 + 0.95 ** (1.0 / (2 * m))) / 2.0)
    assert found[0] == pytest.approx(sidak, rel=0.02, abs=0)


def test_the_mean_murphy_curves_and_power_sweep(two_glms) -> None:
    sm = pytest.importorskip("statsmodels.api")
    full, small, X, e, y = two_glms
    grid = np.geomspace(0.06, 0.3, 12)
    result = sg.compare(full, small, X, y, sample_weight=e, murphy="mean", thresholds=grid)
    murphy = result.murphy
    a_scores = elementary_mean_scores(full.predict(X), y, grid)
    b_scores = elementary_mean_scores(small.predict(X), y, grid)
    np.testing.assert_allclose(murphy.a, e @ a_scores / e.sum(), rtol=1e-12)
    np.testing.assert_allclose(murphy.difference, e @ (a_scores - b_scores) / e.sum(), rtol=1e-12)
    for j in (0, 5, 11):
        d = a_scores[:, j] - b_scores[:, j]
        reference = sm.WLS(d, np.ones(len(d)), weights=e).fit(cov_type="HC1")
        assert murphy.difference_se[j] == pytest.approx(reference.bse[0], rel=1e-9, abs=0)
    assert murphy.functional == "mean" and murphy.sup_t > 1.96
    assert murphy.unit == "per unit of sample weight"

    sweep = {entry["power"]: entry for entry in result.power_sweep}
    assert sweep[2.0]["defined"] is False and "positive outcomes" in sweep[2.0]["note"]
    assert sweep[1.0]["mean_diff"] == pytest.approx(result.overall["mean_diff"], rel=1e-14)
    assert sweep[0.0]["score"] == "squared_error" and sweep[0.0]["defined"]
    decoded = json.loads(json.dumps(result.to_json()))
    assert decoded["murphy"]["sup_t"] == pytest.approx(murphy.sup_t, rel=0, abs=0)
    assert decoded["power_sweep"][-1]["mean_diff"] is None


def test_mean_murphy_blocks_that_never_split_a_cluster_give_the_one_block_answer(
    monkeypatch,
) -> None:
    """Moments read in blocks of a few rows (cluster edges respected) equal one block: the
    sums differ only in the order BLAS adds them."""
    rng = np.random.default_rng(33)
    a, b, y = _exchangeable(rng, 300)
    w = rng.uniform(0.2, 1.0, 300)
    policy = rng.integers(0, 70, 300)
    grid = np.geomspace(0.05, 0.5, 9)
    whole = sg.compare(
        a,
        b,
        None,
        y,
        sample_weight=w,
        which="poisson",
        clusters=policy,
        murphy="mean",
        thresholds=grid,
    )
    monkeypatch.setattr(moments, "_BLOCK_CELLS", 9 * 13)
    blocked = sg.compare(
        a,
        b,
        None,
        y,
        sample_weight=w,
        which="poisson",
        clusters=policy,
        murphy="mean",
        thresholds=grid,
    )
    np.testing.assert_allclose(blocked.murphy.difference, whole.murphy.difference, rtol=1e-12)
    np.testing.assert_allclose(blocked.murphy.difference_se, whole.murphy.difference_se, rtol=1e-12)
    assert blocked.overall["se"] == pytest.approx(whole.overall["se"], rel=1e-12, abs=0)


# --------------------------------------------------------------------------- #
# Row 10: SuperLSS.compare(murphy_quantile=) keeps its old JSON
# --------------------------------------------------------------------------- #


@pytest.mark.pins_behaviour
def test_superlss_quantile_murphy_comparison_keeps_its_old_json() -> None:
    """Pins the JSON fields and numbers of ``SuperLSS.compare(..., by=, murphy_quantile=)``
    on REML fits whose coefficient of variation is estimated by REML: every existing key
    keeps its value and new keys only add."""
    rng = np.random.default_rng(20261202)
    n = 400
    x = rng.uniform(0.0, 1.0, n)
    g = rng.choice(["a", "b"], n)
    y = rng.gamma(2.0, np.exp(0.5 + 0.8 * x + np.where(g == "a", 0.2, 0.0)) / 2.0)
    X = pd.DataFrame({"x": x, "g": g})
    family = GammaLS()
    a = SuperLSS(family, family.mean(s("x", kind="cr", k=5), cat("g")), family.scale())
    b = SuperLSS(family, family.mean(cat("g")), family.scale())
    result = (
        a.fit_reml(X, y)
        .compare(
            b.fit_reml(X, y), X, y, by="g", murphy_quantile=0.5, thresholds=np.linspace(1, 5, 5)
        )
        .to_json()
    )
    pinned = {
        "kind": "comparison",
        "schema_version": 1,
        "score": "log",
        "overall": {
            "mean_diff": -0.020319487422687212,
            "se": 0.009503796257951133,
            "t": -2.1380390394719773,
            "n": 400,
        },
    }
    for key, value in pinned.items():
        assert result[key] == (pytest.approx(value, rel=1e-6) if key == "overall" else value)
    assert [row["segment"] for row in result["by_segment"]] == ["a", "b"]
    assert result["by_segment"][0]["mean_diff"] == pytest.approx(-0.024654442825623776, rel=1e-6)
    murphy = result["murphy"]
    assert murphy["a"] == [0.09625, 0.22375, 0.16, 0.08875, 0.055]
    assert murphy["difference"] == [0.0, -0.00875, 0.0, 0.0, 0.0]
    assert murphy["difference_se"][1] == pytest.approx(0.015874542402577407, rel=1e-12)
    assert set(murphy) >= {
        "kind",
        "schema_version",
        "level",
        "n_observations",
        "thresholds",
        "a",
        "b",
        "difference",
        "difference_se",
    }


def test_superlss_compare_takes_clusters_and_the_mean_murphy() -> None:
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(34)
    n = 600
    X = pd.DataFrame({"g": rng.choice(list("ab"), n), "policy": np.arange(n) // 3})
    y = rng.gamma(2.0, np.where(X["g"] == "a", 3.0, 2.0) / 2.0)
    family = GammaLS()
    a = SuperLSS(family, family.mean(cat("g")), family.scale()).fit(X, y)
    b = SuperLSS(family, family.mean(), family.scale()).fit(X, y)
    result = a.compare(b, X, y, clusters="policy", murphy="mean")
    log_a = a.scores(X, y, which=("log",))["log"].to_numpy()
    log_b = b.scores(X, y, which=("log",))["log"].to_numpy()
    reference = sm.OLS(log_a - log_b, np.ones(n)).fit(
        cov_type="cluster", cov_kwds={"groups": X["policy"]}
    )
    assert result.overall["se"] == pytest.approx(reference.bse[0], rel=1e-10, abs=0)
    assert result.clusters == {
        "by": "policy",
        "groups": 200,
        "df": 199,
        "p": pytest.approx(result.clusters["p"]),
    }
    assert result.murphy.functional == "mean" and result.murphy.sup_t is not None
    with pytest.raises(ValueError, match="one Murphy diagram"):
        a.compare(b, X, y, murphy="mean", murphy_quantile=0.5)


# --------------------------------------------------------------------------- #
# The share of an edit a refit undid
# --------------------------------------------------------------------------- #


def test_the_share_a_refit_undid_by_hand_on_two_terms() -> None:
    """Log mean = a + b x1 + c x2 over four rows, Poisson weights ``w mu``. The edit adds
    ``k x1``; refitting the intercept and ``x2`` with it held fixed moves them by the weighted
    projection of the edit onto ``(1, x2)``, which undoes that share of it."""
    x1 = np.array([0.0, 1.0, 0.0, 1.0])
    x2 = np.array([0.0, 0.0, 1.0, 1.0])
    log_mu = -2.0 + 0.3 * x1 + 0.5 * x2
    original = np.exp(log_mu)
    delta = 0.4 * x1
    edited = original * np.exp(delta)
    weight = original  # w = 1, V(mu) = mu: W = mu
    design = np.column_stack((np.ones(4), x2))
    gram = design.T @ (weight[:, None] * design)
    coefficients = np.linalg.solve(gram, design.T @ (weight * delta))
    refit = edited * np.exp(-design @ coefficients)
    result = refit_undo(original, edited, refit, power=1.0)
    projected = design @ coefficients
    share = np.dot(weight, delta * projected) / np.dot(weight, delta * delta)
    assert result.share == pytest.approx(share, rel=1e-13, abs=0)
    assert 0.0 < result.share < 1.0
    np.testing.assert_allclose(result.weights, weight, rtol=4 * U)


def test_the_share_and_its_standard_error_are_statsmodels_weighted_slope() -> None:
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(35)
    n = 500
    original = rng.gamma(2.0, 0.1, n)
    delta = rng.normal(0.0, 0.2, n)
    edited = original * np.exp(delta)
    refit = edited * np.exp(-0.35 * delta + rng.normal(0.0, 0.02, n))
    exposure = rng.uniform(0.2, 1.0, n)
    result = refit_undo(original, edited, refit, sample_weight=exposure, power=1.0)
    weights = exposure * original
    reference = sm.WLS(np.log(refit) - np.log(edited), delta, weights=weights).fit()
    assert result.share == pytest.approx(-reference.params[0], rel=1e-12, abs=0)
    assert result.se == pytest.approx(reference.bse[0], rel=1e-10, abs=0)
    assert result.to_json()["n_rows"] == n


def test_a_share_under_frequency_weights_is_the_expanded_rows_share() -> None:
    """Under frequency weights a row stands for that many identical rows, so the share and its
    standard error are those of the rows expanded: 100 rows of weight 10 read by a model fitted
    with ``weight_semantics="frequency"`` give statsmodels' weighted slope on the 1,000 rows
    they stand for. Mutation check: counting the 100 rows in the slope's degrees of freedom
    gives 3.2 times its SE (Sol's case on #832)."""
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(36)
    n, repeat = 100, 10
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n), "g": rng.choice(list("abc"), n)})
    y = rng.poisson(np.exp(0.2 + X["x"].to_numpy())) * 1.0
    weight = np.full(n, float(repeat))
    model = SuperGLM(
        family="poisson",
        weight_semantics="frequency",
        features={"x": Numeric(), "g": Categorical()},
    ).fit(X, y, sample_weight=weight)
    mu = model.predict(X)
    edited = mu * np.exp(0.3 * X["x"].to_numpy())
    refit = edited * np.exp(-0.1 * X["x"].to_numpy() + rng.normal(0.0, 0.05, n))
    result = refit_undo(model, edited, refit, X, sample_weight=weight)
    rows = np.repeat(np.arange(n), repeat)
    reference = sm.WLS(
        np.log(refit / edited)[rows], np.log(edited / mu)[rows], weights=mu[rows]
    ).fit()
    assert result.share == pytest.approx(-reference.params[0], rel=1e-12, abs=0)
    assert result.se == pytest.approx(reference.bse[0], rel=1e-10, abs=0)
    assert result.n_rows == n * repeat


def test_the_share_reads_a_glm_family_and_refuses_an_empty_edit(two_glms) -> None:
    full, _, X, e, _ = two_glms
    mu = full.predict(X)
    with pytest.raises(ValueError, match="changes no prediction"):
        refit_undo(full, mu, mu, X, sample_weight=e)
    result = refit_undo(full, mu * 1.1, mu * 1.05, X, sample_weight=e)
    assert result.share == pytest.approx(1.0 - np.log(1.05) / np.log(1.1), rel=1e-12, abs=0)
    np.testing.assert_allclose(result.weights, e * mu, rtol=8 * U)


def test_the_share_never_predicts_a_row_of_weight_zero() -> None:
    """A row of weight zero carries no mass, so its unseen level cannot stop the share: the
    share on three rows (the third, weight 0, has a level the fit never saw) equals the share
    on the first two (Codex's case on #828).

    Mutation check: predicting every input row before reading the weights raises the model's
    unseen-level refusal.
    """
    import pandas as pd

    from superglm import Categorical, SuperGLM

    X = pd.DataFrame({"g": np.tile(["a", "b"], 20)})
    y = np.tile([1.0, 3.0], 20)
    model = SuperGLM(family="poisson", features={"g": Categorical()}, selection_penalty=0.0)
    model.fit(X, y)
    rows = pd.DataFrame({"g": ["a", "b", "not_in_training"]})
    mu = np.append(model.predict(rows.iloc[:2]), np.nan)
    edited, refit = mu * [1.2, 0.9, 1.0], mu * [1.1, 0.95, 1.0]
    weight = np.array([1.0, 1.0, 0.0])
    result = refit_undo(model, edited, refit, rows, sample_weight=weight)
    reference = refit_undo(model, edited[:2], refit[:2], rows.iloc[:2], sample_weight=weight[:2])
    assert result.share == pytest.approx(reference.share, rel=8 * U, abs=0)
    assert result.n_rows == 2 and result.weights[2] == 0.0


def test_pandas_series_of_predictions_are_read_as_predictions(two_glms) -> None:
    full, small, X, e, y = two_glms
    mu = pd.Series(full.predict(X), index=X.index)
    by_series = refit_undo(full, mu * 1.1, mu * 1.05, X, sample_weight=e)
    assert by_series.share == pytest.approx(1.0 - np.log(1.05) / np.log(1.1), rel=1e-12, abs=0)
    from_series = sg.compare(mu, small, X, y, sample_weight=e, which="poisson")
    from_model = sg.compare(full, small, X, y, sample_weight=e, which="poisson")
    assert from_series.overall == from_model.overall


def test_zero_weight_rows_leave_the_paired_summary_unchanged() -> None:
    """Rows of weight zero are not rows: the mean, the HC1 SE, ``n`` and the degrees of freedom
    equal those of the rows of weight alone, and the weighted HC1 on them (written out, and
    statsmodels' where it is installed), under prior or frequency masses and with clusters of
    such rows."""
    rng = np.random.default_rng(41)
    d, w = rng.normal(size=60), rng.uniform(0.5, 2.0, 60)
    junk, zeros = np.array([1e6, -1e6, 3.0]), np.zeros(3)
    kept = paired_summary(d, PairedUnits(w, np.ones(60)))
    padded = paired_summary(np.r_[d, junk], PairedUnits(np.r_[w, zeros], np.ones(63)))
    assert (padded["n"], padded["df"]) == (kept["n"], kept["df"]) == (60, 59)
    for key in ("mean_diff", "se", "t", "p"):
        assert padded[key] == pytest.approx(kept[key], rel=1e-12, abs=0)
    hc1 = np.sqrt(60 / 59 * np.sum(w**2 * (d - np.average(d, weights=w)) ** 2)) / w.sum()
    assert kept["se"] == pytest.approx(hc1, rel=1e-12)
    try:
        import statsmodels.api as sm
    except ImportError:  # the written-out HC1 above stands in
        sm = None
    if sm is not None:
        reference = sm.WLS(d, np.ones(60), weights=w).fit(cov_type="HC1")
        assert kept["se"] == pytest.approx(reference.bse[0], rel=1e-9)
    frequency = paired_summary(np.r_[d, junk], PairedUnits(np.r_[w, zeros], np.r_[w, zeros]))
    assert frequency["n"] == round(w.sum()) and np.isfinite(frequency["se"])
    labels = np.r_[np.arange(60) // 3, [100, 101, 102]]
    clustered = paired_summary(np.r_[d, junk], PairedUnits(np.r_[w, zeros], np.ones(63), labels))
    alone = paired_summary(d, PairedUnits(w, np.ones(60), labels[:60]))
    assert clustered["df"] == alone["df"] == 19
    assert clustered["se"] == pytest.approx(alone["se"], rel=1e-12)


def _exchangeable_quantiles(rng, n: int):
    """Two forecasts of the median, each the true median times its own noise: neither is
    better at any cut-off in expectation."""
    median = rng.gamma(2.0, 1.0, n)
    y = median * rng.exponential(1.0, n) / np.log(2.0)
    return median * np.exp(rng.normal(0, 0.3, n)), median * np.exp(rng.normal(0, 0.3, n)), y


@pytest.mark.slow
def test_quantile_sup_t_band_covers_zero_for_equal_models() -> None:
    """The quantile Murphy diagram carries the mean diagram's sup-t band: over 400 books of
    exchangeable median forecasts it covers zero at every cut-off in at least 93%; the
    pointwise band at 1.96 SEs in under 60%."""
    from superglm.evaluation.murphy import murphy_diagram

    rng = np.random.default_rng(20261205)
    grid = np.geomspace(0.3, 6.0, 40)
    simultaneous = pointwise = 0
    for _ in range(400):
        a, b, y = _exchangeable_quantiles(rng, 2000)
        murphy = murphy_diagram(a, b, y, level=0.5, thresholds=grid)
        reach = np.abs(murphy.difference)
        simultaneous += np.all(reach <= murphy.sup_t * murphy.difference_se)
        pointwise += np.all(reach <= 1.96 * murphy.difference_se)
    assert simultaneous / 400 >= 0.93
    assert pointwise / 400 < 0.60


def test_paired_summary_of_one_row_has_no_standard_error() -> None:
    summary = paired_summary(np.array([0.5]), PairedUnits(np.ones(1), np.ones(1)))
    assert summary["n"] == 1 and np.isnan(summary["se"])


# --------------------------------------------------------------------------- #
# Every route takes alpha, seed and clusters; large common losses; mixed candidates
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def two_gamma_lss():
    rng = np.random.default_rng(34)
    n = 600
    X = pd.DataFrame({"g": rng.choice(list("ab"), n)})
    y = rng.gamma(2.0, np.where(X["g"] == "a", 3.0, 2.0) / 2.0)
    family = GammaLS()
    a = SuperLSS(family, family.mean(cat("g")), family.scale()).fit(X, y)
    b = SuperLSS(family, family.mean(), family.scale()).fit(X, y)
    return a, b, X, y


def test_alpha_and_seed_reach_the_superlss_mean_murphy(two_gamma_lss) -> None:
    """Two SuperLSS means compared row by row get the sup-t band their stored predictions
    get, at any level and seed, through ``compare`` and ``SuperLSS.compare`` alike."""
    a, b, X, y = two_gamma_lss
    grid = [2.2, 2.7]
    for alpha, seed in ((0.01, 42), (0.05, 7)):
        stored = sg.compare(
            a.predict(X),
            b.predict(X),
            None,
            y,
            murphy="mean",
            thresholds=grid,
            alpha=alpha,
            seed=seed,
        )
        routed = sg.compare(
            a, b, X, y, which="log", murphy="mean", thresholds=grid, alpha=alpha, seed=seed
        )
        method = a.compare(b, X, y, murphy="mean", thresholds=grid, alpha=alpha, seed=seed)
        for result in (routed, method):
            assert result.murphy.sup_t == pytest.approx(stored.murphy.sup_t, rel=1e-12, abs=0)


def test_clusters_reach_the_quantile_murphy_standard_error(monkeypatch) -> None:
    """100 policies seen four times with the same outcome: each cut-off's elementary-score
    difference has statsmodels' cluster standard error, in one row block or many."""
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(5)
    policy = np.repeat(np.arange(100), 4)
    g = np.repeat(rng.choice(list("ab"), 100), 4)
    y = np.repeat(rng.gamma(2.0, np.where(g[::4] == "a", 3.0, 2.0) / 2.0), 4)
    X = pd.DataFrame({"g": g, "policy": policy})
    family = GammaLS()
    a = SuperLSS(family, family.mean(cat("g")), family.scale()).fit(X, y)
    b = SuperLSS(family, family.mean(), family.scale()).fit(X, y)
    grid = np.array([1.8, 2.0, 2.3])
    result = sg.compare(a, b, X, y, murphy_quantile=0.5, thresholds=grid, clusters="policy")

    def elementary(q: np.ndarray) -> np.ndarray:
        under = (y[:, None] <= grid) & (grid < q[:, None])
        over = (q[:, None] <= grid) & (grid < y[:, None])
        return 0.5 * under + 0.5 * over

    d = elementary(a.predict_quantile(X, 0.5)) - elementary(b.predict_quantile(X, 0.5))
    for j in range(len(grid)):
        reference = sm.OLS(d[:, j], np.ones(len(y))).fit(
            cov_type="cluster", cov_kwds={"groups": policy}
        )
        assert result.murphy.difference[j] == pytest.approx(reference.params[0], rel=1e-12)
        assert result.murphy.difference_se[j] == pytest.approx(reference.bse[0], rel=1e-10)
    assert np.all(result.murphy.difference_se > 0.0)
    monkeypatch.setattr(moments, "_BLOCK_CELLS", 3 * len(grid) * 4)
    blocked = sg.compare(a, b, X, y, murphy_quantile=0.5, thresholds=grid, clusters="policy")
    np.testing.assert_allclose(
        blocked.murphy.difference_se, result.murphy.difference_se, rtol=1e-12, atol=0
    )


def _gamma_n(n: int) -> float:
    return n * U / (1.0 - n * U)


@pytest.mark.pins_behaviour
def test_counted_quantile_murphy_is_its_definition(monkeypatch) -> None:
    """Pins the counted quantile Murphy diagram to its definition: the elementary scores formed
    as a rows-by-cut-offs matrix, their mass-weighted means, and the covariance of their
    differences about the mean that the sup-t band reads. Unsorted cut-offs hold a tie, both
    infinities, an outcome and a forecast; rows carry frequency masses of 1 to 3.

    Each figure is a sum of ``n`` row terms, which the definition and the count take in other
    orders: both are within ``gamma_{n + 4}`` of the terms' magnitudes, so they agree within
    twice that (eight times for the covariance, whose count subtracts three such sums)."""
    from superglm.evaluation import murphy

    rng = np.random.default_rng(268)
    n, level = 53, 0.3
    y = rng.gamma(2.0, 1.0, n)
    a = y + rng.normal(scale=0.5, size=n)
    b = 0.8 * y + 0.3
    mass = rng.integers(1, 4, n).astype(float)
    grid = np.concatenate((rng.uniform(-0.5, 5.0, 9), [2.0, 2.0, np.inf, -np.inf, y[3], a[5]]))
    seen = []
    monkeypatch.setattr(
        murphy, "sup_t_critical", lambda covariance, **_: seen.append(covariance) or 2.0
    )
    counted = murphy._murphy_diagram(a, b, y, level=level, thresholds=grid, aggregation_mass=mass)

    def scores(x):
        below_y, below_x = y[:, None] <= grid, x[:, None] <= grid
        return np.where(below_y != below_x, np.where(below_y, 1.0 - level, level), 0.0)

    count = int(mass.sum())
    s_a, s_b = scores(a), scores(b)
    gap = s_a - s_b
    difference = mass @ gap / count
    centred = gap - difference
    covariance = (centred * mass[:, None]).T @ centred / (count * (count - 1))
    size = mass @ (s_a + s_b) / count
    for name, reference in (("a", mass @ s_a / count), ("b", mass @ s_b / count)):
        assert np.all(np.abs(getattr(counted, name) - reference) <= 2 * _gamma_n(n + 4) * size)
    assert np.all(np.abs(counted.difference - difference) <= 2 * _gamma_n(n + 4) * size)
    np.testing.assert_allclose(
        counted.difference_se, np.sqrt(np.diag(covariance)), rtol=2 * _gamma_n(n + 4), atol=0
    )
    spread = np.abs(gap) + np.abs(difference)
    bound = 8 * _gamma_n(n + 4) * (spread * mass[:, None]).T @ spread / (count * (count - 1))
    assert np.all(np.abs(seen[0] - covariance) <= bound)
    assert counted.sup_t == 2.0 and counted.n_observations == count


def test_quantile_murphy_never_forms_a_rows_by_cut_offs_matrix(monkeypatch) -> None:
    """The quantile Murphy diagram of 20,000 rows over 101 cut-offs allocates well under one
    rows-by-cut-offs matrix of doubles (16 MB): its sums are counted on intervals of the
    sorted cut-offs and on rectangles of pairs of them. The sup-t draws, which grow with the
    cut-offs and not the rows, are left out."""
    import tracemalloc

    from superglm.evaluation import murphy

    monkeypatch.setattr(murphy, "sup_t_critical", lambda covariance, **_: 2.0)
    rng = np.random.default_rng(5)
    n = 20_000
    y = rng.gamma(2.0, 1.0, n)
    a, b = y * rng.uniform(0.5, 1.5, n), y * rng.uniform(0.5, 1.5, n)
    grid = np.linspace(0.1, 6.0, 101)
    tracemalloc.start()
    try:
        murphy._murphy_diagram(a, b, y, level=0.9, thresholds=grid, aggregation_mass=None)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 101 * n * 8 / 4


def test_mean_murphy_forms_each_row_block_once(monkeypatch) -> None:
    """The mean diagram's elementary scores are the costly part, so each row block is formed
    once: its sandwich is taken about the block's own centre and merged, and the curves and
    covariance equal those read in one block."""

    class Reads(np.ndarray):
        taken = 0

        def __getitem__(self, key):
            if isinstance(key, np.ndarray):
                Reads.taken += 1
            return np.asarray(super().__getitem__(key))

    rng = np.random.default_rng(33)
    a, b, y = _exchangeable(rng, 300)
    w = rng.uniform(0.2, 1.0, 300)
    grid = np.geomspace(0.05, 0.5, 9)
    units = PairedUnits(w, np.ones(300))
    whole = sg.evaluation.murphy.mean_murphy_diagram(a, b, y, units, thresholds=grid, unit="")
    monkeypatch.setattr(moments, "_BLOCK_CELLS", 9 * 13)
    blocks = len(units._bounds(9)) - 1
    blocked = sg.evaluation.murphy.mean_murphy_diagram(
        a, b, y.view(Reads), units, thresholds=grid, unit=""
    )
    assert blocks == 24 and Reads.taken == blocks
    np.testing.assert_allclose(blocked.difference, whole.difference, rtol=1e-12)
    np.testing.assert_allclose(blocked.difference_se, whole.difference_se, rtol=1e-12)
    assert blocked.sup_t == pytest.approx(whole.sup_t, rel=1e-9)


@pytest.mark.pins_behaviour
def test_mean_murphy_cluster_errors_are_cv1_in_one_pass(monkeypatch) -> None:
    """Pins the mean diagram's cluster standard errors, now merged from blocks in one pass, to
    CV1 written out here over 70 policies in blocks of a few clusters each: ``G / (G - 1)``
    times ``sum_g S_g^2 / (sum w)^2``, with ``S_g = sum_{i in g} w_i (d_i - D)``."""
    rng = np.random.default_rng(34)
    a, b, y = _exchangeable(rng, 300)
    w = rng.uniform(0.2, 1.0, 300)
    policy = rng.integers(0, 70, 300)
    grid = np.geomspace(0.05, 0.5, 9)
    monkeypatch.setattr(moments, "_BLOCK_CELLS", 9 * 13)
    units = PairedUnits(w, np.ones(300), policy)
    got = sg.evaluation.murphy.mean_murphy_diagram(a, b, y, units, thresholds=grid, unit="")
    d = elementary_mean_scores(a, y, grid) - elementary_mean_scores(b, y, grid)
    mean = w @ d / w.sum()
    codes = np.unique(policy, return_inverse=True)[1]
    sums = np.zeros((codes.max() + 1, len(grid)))
    np.add.at(sums, codes, w[:, None] * (d - mean))
    groups = len(sums)
    reference = np.sqrt(groups / (groups - 1) * np.sum(sums**2, axis=0)) / w.sum()
    assert len(units._bounds(9)) > 3
    np.testing.assert_allclose(got.difference_se, reference, rtol=1e-12)


def test_a_paired_gain_survives_a_large_common_loss() -> None:
    """Predictions 1 to 4 against outcomes a million million times larger: each squared
    error is about 1e24 and the pair differ by about 1e7. The paired mean and standard error
    equal exact rational arithmetic, under the score and in the power sweep; the Poisson
    difference equals a 60-digit reference."""
    import math
    from fractions import Fraction

    mp = pytest.importorskip("mpmath")
    a = np.arange(1.0, 5.0)
    b = a + 1e-6
    y = a * 1e12
    exact = [
        (Fraction(r) - Fraction(f)) ** 2 - (Fraction(r) - Fraction(g)) ** 2
        for f, g, r in zip(a, b, y, strict=True)
    ]
    mean = sum(exact) / 4
    se = math.sqrt(float(sum((value - mean) ** 2 for value in exact) / 12))
    result = sg.compare(a, b, None, y, murphy="mean", thresholds=[2.0, 3.0])
    assert result.overall["mean_diff"] == pytest.approx(float(mean), rel=1e-12, abs=0)
    assert result.overall["se"] == pytest.approx(se, rel=1e-12, abs=0)
    squared = result.power_sweep[0]
    assert squared["power"] == 0.0
    assert squared["mean_diff"] == pytest.approx(float(mean), rel=1e-12, abs=0)

    mp.mp.dps = 60
    near = a * (1.0 + 2.0**-40)

    def deviance(x: float, outcome: float):
        x, outcome = mp.mpf(x), mp.mpf(outcome)
        return 2 * (outcome * mp.log(outcome / x) - (outcome - x))

    poisson = [deviance(f, r) - deviance(g, r) for f, g, r in zip(a, near, y, strict=True)]
    result = sg.compare(a, near, None, y, which="poisson")
    assert result.overall["mean_diff"] == pytest.approx(float(sum(poisson) / 4), rel=1e-10, abs=0)


@pytest.mark.parametrize(
    "power",
    [
        pytest.param(0.0, marks=pytest.mark.pins_behaviour),
        1.0,
        1.2,
        1.5,
        1.8,
        pytest.param(2.0, marks=pytest.mark.pins_behaviour),
    ],
)
def test_predictions_far_apart_keep_a_finite_difference(power: float) -> None:
    """One candidate predicts far below the other (``b / a`` from 1e-20 to 0.49) or a hair
    above it. Each row's score difference equals a 60-digit reference to 64 u, and the
    reviewer's three rows give the finite mean the reference gives, on every score. The
    squared error and Gamma gaps take no logarithm; those two cases pin that they still match."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60

    def loss(x: float, outcome: float):
        x, outcome, p = mp.mpf(x), mp.mpf(outcome), mp.mpf(power)
        if power == 0.0:
            return (outcome - x) ** 2
        if power == 1.0:
            return 2 * (outcome * mp.log(outcome / x) - (outcome - x)) if outcome else 2 * x
        if power == 2.0:
            return 2 * (mp.log(x / outcome) + outcome / x - 1)
        term = outcome ** (2 - p) / ((1 - p) * (2 - p)) if outcome else 0
        return 2 * (term - outcome * x ** (1 - p) / (1 - p) + x ** (2 - p) / (2 - p))

    def reference(a, b, y):
        return [loss(f, r) - loss(g, r) for f, g, r in zip(a, b, y, strict=True)]

    a = np.array([1.0, 2.0, 1e6, 1e6, 1e6])
    b = np.array([1e-20, 2e-6, 3e5, 4.9e5, 1e6 * (1.0 + 2.0**-30)])
    y = np.array([2.5, 5.0, 2.5e6, 2.5e6, 3e6])
    got = BregmanScore(power).difference(a, b, y)
    for value, exact in zip(got, reference(a, b, y), strict=True):
        assert abs(mp.mpf(value) - exact) <= 64 * U * abs(exact)

    a, b = np.array([1.0, 2.0, 3.0]), np.array([1e-20, 0.2, 0.3])
    y = np.array([0.0, 1.0, 2.0]) if power < 2.0 else np.array([0.5, 1.0, 2.0])
    exact = sum(reference(a, b, y)) / 3
    result = sg.compare(a, b, None, y, which=power)
    assert abs(mp.mpf(result.overall["mean_diff"]) - exact) <= 64 * U * abs(exact)
    assert np.isfinite(result.overall["se"])


def test_forecasts_that_read_weights_differently_are_refused() -> None:
    """Weights of 4 read as prior weights are four rows; read as frequency weights, sixteen.
    Such a pair is refused in either order; read alike, swapping them only flips the sign."""
    outcomes = [0.0, 1.0, 0.0, 1.0]
    prior = Forecast.from_arrays([0.1, 0.2, 0.3, 0.4], outcomes, sample_weight=[4.0] * 4)
    frequency = Forecast.from_arrays(
        [0.2, 0.3, 0.4, 0.5], outcomes, sample_weight=[4.0] * 4, weight_semantics="frequency"
    )
    for first, second in ((prior, frequency), (frequency, prior)):
        with pytest.raises(ValueError, match="same weight_semantics"):
            sg.compare(first, second)
    alike = Forecast.from_arrays(
        [0.1, 0.2, 0.3, 0.4], outcomes, sample_weight=[4.0] * 4, weight_semantics="frequency"
    )
    forward, backward = sg.compare(alike, frequency), sg.compare(frequency, alike)
    assert forward.overall["n"] == backward.overall["n"] == 16
    assert forward.overall["mean_diff"] == pytest.approx(
        -backward.overall["mean_diff"], rel=1e-14, abs=0
    )
    assert forward.overall["se"] == pytest.approx(backward.overall["se"], rel=1e-14, abs=0)


def test_a_forecast_compares_with_stored_predictions() -> None:
    """``y`` goes to the stored predictions, the Forecast keeps its own rows, and the two
    must read the same outcomes."""
    forecast = Forecast.from_arrays([0.1, 0.2], [0.0, 1.0])
    reference = sg.compare([0.1, 0.2], [0.2, 0.3], None, [0.0, 1.0])
    assert sg.compare(forecast, [0.2, 0.3], y=[0.0, 1.0]).overall == reference.overall
    swapped = sg.compare([0.2, 0.3], forecast, y=[0.0, 1.0])
    assert swapped.overall["mean_diff"] == pytest.approx(
        -reference.overall["mean_diff"], rel=1e-14, abs=0
    )
    with pytest.raises(ValueError, match="same rows, outcomes and weights"):
        sg.compare(forecast, [0.2, 0.3], y=[1.0, 1.0])
    with pytest.raises(ValueError, match="already holds its rows"):
        sg.compare(forecast, forecast, y=[0.0, 1.0])


def test_a_row_of_zero_weight_is_never_read() -> None:
    """A row given weight zero, with no prediction at all, leaves the share that of the
    other rows."""
    result = refit_undo(
        [1.0, np.nan], [2.0, np.nan], [np.sqrt(2.0), np.nan], sample_weight=[1.0, 0.0], power=1.0
    )
    alone = refit_undo([1.0], [2.0], [np.sqrt(2.0)], power=1.0)
    assert result.share == alone.share == pytest.approx(0.5, rel=4 * U, abs=0)
    assert result.n_rows == 1 and result.weights.tolist() == [1.0, 0.0]


def _mp_loss(x: float, outcome: float, power: float):
    """The Tweedie unit deviance of power ``power`` in 60-digit arithmetic."""
    import mpmath as mp

    x, outcome, p = mp.mpf(x), mp.mpf(outcome), mp.mpf(power)
    if power == 0.0:
        return (outcome - x) ** 2
    if power == 1.0:
        return 2 * (outcome * mp.log(outcome / x) - (outcome - x)) if outcome else 2 * x
    if power == 2.0:
        return 2 * (mp.log(x / outcome) + outcome / x - 1)
    term = outcome ** (2 - p) / ((1 - p) * (2 - p)) if outcome else 0
    return 2 * (term - outcome * x ** (1 - p) / (1 - p) + x ** (2 - p) / (2 - p))


@pytest.mark.parametrize("power", [0.0, 1.0, 1.2, 1.5, 1.8, 1.9, 2.0])
def test_an_outcome_beside_one_prediction_keeps_its_difference(power: float) -> None:
    """The reviewer's rows: one candidate predicts 1e-20 for an outcome of 1e-20, the other 1.
    The mean difference is -30.03447 under the Gamma deviance and -6.59259 at power 1.9, and
    reversing the candidates negates it exactly. Outcomes below, between and above two
    predictions far apart match a 60-digit reference in both orders, to 64 u of the
    difference outside the predictions and of the two losses between them."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    rows = [
        (1e-20, 1.0, 1e-20),
        (1e-20, 1.0, 1e-21),
        (1e-20, 1.0, 0.0),
        (1.0, 1e6, 0.7),
        (1e-20, 1.0, 2e-20),
        (1e-20, 1.0, 0.5),
        (1.0, 1e6, 5e5),
        (1e8, 1e8 + 2.0, 1e8 + 1.0),
        (1e-20, 1.0, 2.0),
        (1.0, 1e6, 3e6),
        (1.0, 2.0, 1e12),
    ]
    a, b, y = np.array([row for row in rows if power < 2.0 or row[2] > 0.0]).T
    score = BregmanScore(power)
    forward, backward = score.difference(a, b, y), score.difference(b, a, y)
    assert np.array_equal(backward, -forward)
    for got, f, g, r in zip(forward, a, b, y, strict=True):
        first, second = _mp_loss(f, r, power), _mp_loss(g, r, power)
        between = min(f, g) < r < max(f, g)
        scale = first + second if between else abs(first - second)
        assert abs(mp.mpf(got) - (first - second)) <= 64 * U * scale, (f, g, r)

    a, b, y = [1e-20, 0.2, 0.3], [1.0, 0.2, 0.3], [1e-20, 0.2, 0.3]
    exact = sum(_mp_loss(f, r, power) - _mp_loss(g, r, power) for f, g, r in zip(a, b, y)) / 3
    there = sg.compare(a, b, None, y, which=power).overall["mean_diff"]
    back = sg.compare(b, a, None, y, which=power).overall["mean_diff"]
    assert abs(mp.mpf(there) - exact) <= 64 * U * abs(exact)
    assert back == -there
    quoted = {2.0: -30.03447, 1.9: -6.59259}
    if power in quoted:
        assert there == pytest.approx(quoted[power], rel=1e-6, abs=0)


def _pad(value, extra):
    """``value`` (an array, or a mapping of arrays) followed by three rows of ``extra``."""
    if isinstance(value, dict):
        return {key: np.append(column, extra) for key, column in value.items()}
    return np.append(value, extra)


def _unread_rows_change_nothing(a, b, X, y, **row_args) -> None:
    """``compare`` and ``mean_reliability`` read the book with three rows of weight zero after
    it (an unseen level and no outcome; a missing offset; a missing exposure) as they read the
    book alone."""
    n = len(y)
    padded = {
        name: _pad(value, [1.0, 1.0, np.nan] if name == "exposure" else [0.0, np.nan, 0.0])
        for name, value in row_args.items()
    }
    full_a, full_b = (m if hasattr(m, "predict") else _pad(m, [np.nan] * 3) for m in (a, b))
    bad = {"g": ["unseen", "a", "b"], "log_e": [0.0, np.nan, 0.0]}
    full_X = None if X is None else pd.concat([X, pd.DataFrame(bad)[list(X.columns)]])
    weight = np.append(np.ones(n), np.zeros(3))
    full_y = _pad(y, [np.nan, 1.0, 1.0])
    read = sg.compare(full_a, full_b, full_X, full_y, sample_weight=weight, **padded)
    alone = sg.compare(a, b, X, y, sample_weight=np.ones(n), **row_args)
    assert read.overall == alone.overall
    chart = sg.mean_reliability(
        full_a, full_X, full_y, sample_weight=weight, n_redraws=19, **padded
    )
    reference = sg.mean_reliability(a, X, y, sample_weight=np.ones(n), n_redraws=19, **row_args)
    assert json.dumps(chart.to_json()) == json.dumps(reference.to_json())


def test_every_adapter_leaves_a_zero_weight_row_unread() -> None:
    """A SuperGLM (the reviewer's unseen level), a SuperLSS, a Splice and stored predictions,
    each given rows of weight zero that carry an unseen level, a missing outcome, a missing
    offset or a missing exposure, read the other rows only."""
    from superglm import GeneralizedParetoLSS, Splice

    rng = np.random.default_rng(44)
    n = 600
    e = rng.uniform(0.5, 1.5, n)
    X = pd.DataFrame({"g": rng.choice(["a", "b"], n), "log_e": np.log(e)})
    risk = np.where(X["g"] == "a", 0.4, 0.8)
    counts = rng.poisson(risk * e).astype(float)
    offset = np.log(e)
    glm = SuperGLM(family="poisson", features={"g": Categorical()}).fit(X, counts, offset=offset)
    flat = SuperGLM(family="poisson", features={}).fit(X, counts, offset=offset)
    _unread_rows_change_nothing(glm, flat, X, counts, offset=offset, exposure=e)

    amounts = rng.gamma(2.0, 50.0 * risk * e)
    family = GammaLS()
    lss, lss_flat = (
        SuperLSS(family, family.mean(*terms, offset="log_e"), family.scale()).fit(X, amounts)
        for terms in ((cat("g"),), ())
    )
    _unread_rows_change_nothing(lss, lss_flat, X, amounts, exposure=e)

    body, tail = GammaLS(), GeneralizedParetoLSS()
    claims = np.where(rng.random(n) < 0.2, 150.0 + rng.pareto(3.0, n) * 40.0, amounts / e)
    splices = []
    for exceedance in ({"g": Categorical()}, {}):
        splice = Splice.from_models(
            body=SuperLSS(body, body.mean(), body.scale(), weight_semantics="frequency"),
            tail=SuperLSS(tail, tail.scale(), tail.shape(), weight_semantics="frequency"),
            exceedance=SuperGLM(
                family="binomial", features=exceedance, weight_semantics="frequency"
            ),
            threshold=150.0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            splice.fit(X, claims)
        splices.append(splice)
    _unread_rows_change_nothing(*splices, X, claims, exposure=e)

    _unread_rows_change_nothing(risk * e, np.full(n, counts.mean()), None, counts, exposure=e)


@pytest.fixture(scope="module")
def two_exposed_lss():
    """Two negative binomial laws of claim counts fitted with log-exposure offsets."""
    from superglm import NegativeBinomialLS

    rng = np.random.default_rng(45)
    n = 600
    e = rng.uniform(0.2, 2.0, n)
    X = pd.DataFrame({"x": rng.normal(size=n), "g": rng.choice(list("pq"), n), "log_e": np.log(e)})
    mean = e * np.exp(0.3 * X["x"].to_numpy())
    y = rng.negative_binomial(5.0, 5.0 / (5.0 + mean)).astype(float)
    family = NegativeBinomialLS()
    fits = [
        SuperLSS(
            family,
            family.mean(*terms, offset="log_e"),
            family.theta(),
            weight_semantics="frequency",
        ).fit(X, y)
        for terms in (("x",), ())
    ]
    return *fits, X, y, e


def test_exposure_reaches_the_mean_murphy_on_every_route(two_exposed_lss) -> None:
    """The reviewer's case: with ``exposure=``, the log and CRPS routes' mean Murphy diagram
    is the mean-score route's, per unit of exposure, and differs from the one without it."""
    a, b, X, y, e = two_exposed_lss
    grid = [0.8, 1.0, 1.2]
    common = dict(murphy="mean", thresholds=grid)
    reference = sg.compare(a, b, X, y, which="poisson", exposure=e, **common).murphy
    assert reference.unit == "per unit of exposure"
    for which in ("log", "crps"):
        routed = sg.compare(a, b, X, y, which=which, exposure=e, **common).murphy
        for field in ("difference", "difference_se", "a", "b"):
            np.testing.assert_allclose(
                getattr(routed, field), getattr(reference, field), rtol=1e-12, atol=0
            )
        assert routed.sup_t == pytest.approx(reference.sup_t, rel=1e-12, abs=0)
        assert routed.unit == reference.unit
        method = a.compare(b, X, y, which=which, exposure=e, **common).murphy
        np.testing.assert_allclose(method.difference, reference.difference, rtol=1e-12, atol=0)
        without = sg.compare(a, b, X, y, which=which, **common).murphy
        assert not np.allclose(without.difference, reference.difference)


def test_every_comparison_route_reads_or_refuses_each_argument(two_exposed_lss) -> None:
    """On the mean-score, log and CRPS routes, each documented row argument either changes
    the comparison or is refused with a sentence: none is dropped silently. A SuperGLM's
    offset is refused on every route, and offsets that repeat a declared column are too."""
    a, b, X, y, e = two_exposed_lss
    n = len(y)
    arguments = {
        "exposure": e,
        "clusters": np.arange(n) // 3,
        "by": "g",
        "alpha": 0.01,
        "seed": 7,
        "sample_weight": np.where(np.arange(n) % 2 == 0, 1.0, 2.0),
        "offsets": {"mean": np.zeros(n)},
        "a_offsets": {"mean": np.zeros(n)},
        "offset": np.zeros(n),
        "a_offset": np.zeros(n),
        "b_offset": np.zeros(n),
    }
    for which in ("poisson", "log", "crps"):
        common = dict(which=which, murphy="mean")
        plain = json.dumps(sg.compare(a, b, X, y, **common).to_json())
        for name, value in arguments.items():
            try:
                read = sg.compare(a, b, X, y, **common, **{name: value})
            except ValueError:
                continue
            assert json.dumps(read.to_json()) != plain, (which, name)
        for name in ("offset", "a_offset", "b_offset"):
            with pytest.raises(ValueError, match="offsets="):
                sg.compare(a, b, X, y, **common, **{name: arguments[name]})
        with pytest.raises(ValueError, match="no diagram was asked for"):
            sg.compare(a, b, X, y, which=which, thresholds=[1.0])


@pytest.mark.parametrize("name", ["GeneralizedParetoLSS", "LomaxLSS"])
def test_a_family_whose_support_includes_zero_is_scored_at_a_zero_outcome(name) -> None:
    """GPD and Lomax admit y = 0. The Gamma score is undefined there, so their default score for
    the mean is Tweedie 1.5, and compare and mean reliability both read a book that holds a
    zero. Two such ``SuperLSS`` models default to the log score unless ``exposure`` is passed."""
    rng = np.random.default_rng(828)
    n = 1500
    X = pd.DataFrame({"x": np.zeros(n)})
    y = stats.lomax.rvs(4.0, scale=100.0, size=n, random_state=rng)
    y[0] = 0.0
    family = getattr(sg, name)()
    model = SuperLSS(family, family.scale(), family.shape())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)

    assert sg.compare(model, model, X, y).score == "log"
    assert sg.compare(model, model, X, y, exposure=np.ones(n)).score == "tweedie(1.5)"
    # Neither law places mass at 0, so truncation=(0, None) removes no probability mass.
    kept = y > 0.0
    crps = sg.compare(model, model, X[kept], y[kept], truncation=(0.0, None), which="crps")
    assert crps.score == "crps"
    replicates = rng.permuted(np.tile(y, (19, 1)), axis=1)
    chart = sg.mean_reliability(model, X, y, replicates=replicates)
    assert chart.score == "tweedie(1.5)"


def test_the_function_and_the_method_take_the_same_default_score(two_gamma_lss) -> None:
    """``sg.compare(a, b)`` and ``a.compare(b)`` would choose different default scores instead of both taking the log score for same-measure ``SuperLSS`` models and a mean score across mixed measures."""
    a, b, X, y = two_gamma_lss
    result = sg.compare(a, b, X, y)
    assert result.score == "log"
    assert result.to_json() == a.compare(b, X, y).to_json()

    y = np.where(np.arange(len(y)) % 3 == 0, 0.0, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tweedie = SuperLSS(sg.TweedieLSS(), mean=[cat("g")]).fit(X, y)
        gaussian = SuperLSS(sg.GaussianLS(), location=[cat("g")]).fit(X, y)
    result = sg.compare(gaussian, tweedie, X, y)
    assert result.score == "squared_error"
    assert result.to_json() == gaussian.compare(tweedie, X, y).to_json()


def test_a_log_score_across_two_measures_says_it_does_not_rank() -> None:
    """Comparing log scores across a density and a point mass at 0 would silently flip sign when outcomes are rescaled instead of warning and noting the mixed measures across every route.

    CRPS, strictly positive rows and left-censored zeros stay quiet.
    """
    rng = np.random.default_rng(247)
    X = pd.DataFrame({"x": rng.normal(size=600)})
    y = rng.gamma(rng.poisson(0.3 * np.exp(0.2 * X["x"])), 1000.0)
    gains = []
    for unit in (1.0, 1e4):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            glms = [
                SuperGLM(family=family, features={"x": Numeric()}, selection_penalty=0.0).fit(
                    X, y / unit
                )
                for family in ("gaussian", sg.distributions.Tweedie(p=1.5))
            ]
        with pytest.warns(UserWarning, match="different measures"):
            result = sg.compare(*glms, X, y / unit, which="log")
        assert any("different measures" in note for note in result.notes)
        gains.append(result.overall["mean_diff"])
    assert gains[0] > 0.0 > gains[1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = SuperLSS(sg.GaussianLS(), location=["x"]).fit(X, y)
        b = SuperLSS(sg.TweedieLSS(), mean=["x"]).fit(X, y)
    for call in (
        lambda: sg.compare(a, b, X, y, which="log"),
        lambda: a.compare(b, X, y, which="log"),
        lambda: sg.score_ladder({"a": a, "b": b}, X, y),
    ):
        with pytest.warns(UserWarning, match="different measures"):
            call()
    for rows, which in ((y > 0.0, "log"), (y >= 0.0, "crps")):
        result = a.compare(b, X[rows], y[rows], which=which)
        assert not any("different measures" in note for note in result.notes)

    # A left-censored 0 is scored by its interval probability under both laws.
    for first, second in ((a, b), (b, a)):
        result = first.compare(second, X, y, censored=np.where(y == 0.0, "left", "none"))
        assert result.score == "log"
        assert not any("different measures" in note for note in result.notes)
        with pytest.warns(UserWarning, match="different measures"):
            first.compare(second, X, y, censored=np.where(y > 2000.0, "right", "none"))


def _pair(families, X, y, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [
            SuperLSS(family, **{family.parameters[0].name: ["x"]}, **options).fit(X, y)
            for family in families
        ]


def _both_routes(a, b, X, y, **kwargs):
    """``sg.compare(a, b)``, after checking that ``a.compare(b)`` says the same."""
    result = sg.compare(a, b, X, y, **kwargs)
    assert result.to_json() == a.compare(b, X, y, **kwargs).to_json()
    return result


def test_two_probabilities_of_a_zero_are_compared_by_the_log_score() -> None:
    """Comparing Poisson and Tweedie on all-zero outcomes would warn or fall back to a mean score instead of taking the unwarned log-score difference of ``-log P(Y = 0)``."""
    rng = np.random.default_rng(550)
    X = pd.DataFrame({"x": rng.normal(size=400)})
    counts = rng.poisson(0.7 * np.exp(0.3 * X["x"])).astype(float)
    poisson = _pair([sg.PoissonLS()], X, counts)[0]
    tweedie = _pair([sg.TweedieLSS()], X, rng.gamma(counts, 1.0))[0]
    rows = X[:100]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _both_routes(poisson, tweedie, rows, np.zeros(100))
    mean, dispersion, power = tweedie.predict_parameters(rows).to_numpy().T
    rate = mean ** (2.0 - power) / (dispersion * (2.0 - power))
    assert result.score == "log"
    expected = np.mean(poisson.predict(rows) - rate)
    assert result.overall["mean_diff"] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("which", [0.0, "gamma"])
def test_the_method_takes_a_score_for_the_mean(two_gamma_lss, which) -> None:
    """``SuperLSS.compare(..., which=...)`` would reject mean scores or treat ``which=0.0`` (squared error) as the default."""
    a, b, X, y = two_gamma_lss
    result = _both_routes(a, b, X, y, which=which)
    first, second = a.predict(X), b.predict(X)
    if which == 0.0:
        expected = (y - first) ** 2 - (y - second) ** 2
    else:
        expected = 2.0 * (np.log(first / second) + y / first - y / second)
    assert result.overall["mean_diff"] == pytest.approx(np.mean(expected), rel=1e-9)


def test_a_heavy_tail_is_noted_on_every_route() -> None:
    """Heavy-tailed log-score differences would omit the heavy-tail caution on complete rows or under an open lower bound."""
    rng = np.random.default_rng(49)
    X = pd.DataFrame({"x": rng.normal(size=1500)})
    gamma, lognormal = _pair([GammaLS(), sg.LogNormalLS()], X, rng.gamma(2.0, 50.0, 1500))
    y = stats.lomax.rvs(1.3, scale=100.0, size=1500, random_state=rng) + 1.0
    for bounds in (None, (0.0, None), (0.5, None)):
        result = _both_routes(gamma, lognormal, X, y, truncation=bounds)
        assert result.score == "log"
        assert sum("heavy tail" in note for note in result.notes) == 1


def test_a_row_outside_a_bound_that_changes_nothing_is_refused(two_gamma_lss) -> None:
    """An uncensored 0 under ``truncation=(0, None)`` would be scored under a mean score instead of being refused as outside the truncation bounds."""
    a, b, X, y = two_gamma_lss
    y = np.where(np.arange(len(y)) == 3, 0.0, y)
    for route in (sg.compare, SuperLSS.compare):
        with pytest.raises(ValueError, match="outside the truncation bounds"):
            route(a, b, X, y, truncation=(0.0, None), which="squared_error")


def test_rows_without_a_log_score_default_to_a_score_for_the_mean() -> None:
    """``SuperLSS`` pairs whose weights or outcomes have no valid log-likelihood would fail instead of falling back to a mean score, or differ for a scalar outcome."""
    rng = np.random.default_rng(550)
    X = pd.DataFrame({"x": rng.normal(size=400)})
    y = rng.gamma(2.0, np.exp(0.3 * X["x"]))
    laws = _pair([GammaLS(), sg.LogNormalLS()], X, y)
    assert _both_routes(*laws, X, y).score == "log"
    assert _both_routes(*laws, X, y, sample_weight=rng.integers(1, 5, 400)).score == "gamma"

    counts = rng.poisson(np.exp(0.3 * X["x"])).astype(float)
    poisson = _pair([sg.PoissonLS()], X, counts)[0]
    assert _both_routes(poisson, poisson, X, counts / 2.0).score == "poisson"

    laws = _pair([sg.GaussianLS(), sg.TweedieLSS()], X, rng.gamma(counts, 1.0))
    scalar = _both_routes(*laws, X, 0.0)
    assert scalar.score == "squared_error"
    assert scalar.to_json() == _both_routes(*laws, X, np.zeros(400)).to_json()


# --------------------------------------------------------------------------- #
# The law routes: log and CRPS for any pair that is not two SuperLSS
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def law_pairs(two_exposed_lss):
    """Pairs ``compare`` scores through each row's law, with the row arguments each reads: two
    Poisson SuperGLMs and a SuperGLM with a negative binomial SuperLSS on log-exposure
    counts, and a Splice with a Gamma SuperGLM on amounts."""
    from superglm import GeneralizedParetoLSS, Splice

    nb, _, X, y, e = two_exposed_lss
    n = len(y)
    glm, flat = (
        SuperGLM(family="poisson", features=features, weight_semantics="frequency").fit(
            X, y, offset=np.log(e)
        )
        for features in ({"x": Numeric(), "g": Categorical()}, {})
    )
    rows = {
        "clusters": np.arange(n) // 3,
        "by": "g",
        "sample_weight": np.where(np.arange(n) % 2 == 0, 1.0, 2.0),
        "exposure": e,
        "offset": np.full(n, 0.1),
        "a_offset": np.full(n, 0.1),
        "b_offset": np.full(n, 0.1),
        "offsets": {"mean": np.full(n, 0.1)},
        "a_offsets": {"mean": np.full(n, 0.1)},
        "b_offsets": {"mean": np.full(n, 0.1)},
    }
    rng = np.random.default_rng(46)
    Xs = pd.DataFrame({"g": rng.choice(["a", "b"], n)})
    amounts = np.where(
        rng.random(n) < 0.2, 150.0 + rng.pareto(3.0, n) * 40.0, rng.gamma(2.0, 30.0, n)
    )
    body, tail = GammaLS(), GeneralizedParetoLSS()
    splice = Splice.from_models(
        body=SuperLSS(body, body.mean(), body.scale(), weight_semantics="frequency"),
        tail=SuperLSS(tail, tail.scale(), tail.shape(), weight_semantics="frequency"),
        exceedance=SuperGLM(
            family="binomial", features={"g": Categorical()}, weight_semantics="frequency"
        ),
        threshold=150.0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice.fit(Xs, amounts)
    gamma = SuperGLM(family="gamma", features={"g": Categorical()}, weight_semantics="frequency")
    gamma.fit(Xs, amounts)
    spliced = {
        **rows,
        **{name: {"body.mean": np.full(n, 0.1)} for name in ("offsets", "a_offsets", "b_offsets")},
    }
    return {
        "glm, glm": (glm, flat, X, y, rows),
        "glm, lss": (glm, nb, X, y, rows),
        "splice, glm": (splice, gamma, Xs, amounts, spliced),
    }


def test_every_law_route_reads_or_refuses_each_argument(law_pairs) -> None:
    """On the log and CRPS routes of a SuperGLM pair, a SuperGLM with a SuperLSS and a Splice
    with a SuperGLM, each documented row argument changes the comparison or is refused with a
    sentence. ``exposure=`` is refused on every one (it reads means per unit of exposure), and
    an offset of a kind no model of the pair takes is refused, as are offsets that repeat the
    SuperLSS's declared column. ``alpha`` and ``seed`` set a band, which these routes do not
    draw, so they are not walked."""
    refused = {
        "glm, glm": {"exposure", "offsets", "a_offsets", "b_offsets"},
        "glm, lss": {"exposure", "a_offsets", "b_offset", "offsets", "b_offsets"},
        "splice, glm": {"exposure", "a_offset", "b_offsets"},
    }
    for label, (a, b, X, y, arguments) in law_pairs.items():
        for which in ("log", "crps"):
            plain = json.dumps(sg.compare(a, b, X, y, which=which).to_json())
            seen = set()
            for name, value in arguments.items():
                try:
                    read = sg.compare(a, b, X, y, which=which, **{name: value})
                except ValueError:
                    seen.add(name)
                    continue
                assert json.dumps(read.to_json()) != plain, (label, which, name)
            assert seen == refused[label], (label, which)


def test_every_law_route_leaves_a_zero_weight_row_unread(law_pairs) -> None:
    """Three rows of weight zero after the book (an unseen level, a missing input and outcome,
    a missing offset) change neither ``compare``'s log and CRPS routes nor
    ``crps_by_threshold``: a SuperGLM's rows of weight zero are left out before it predicts,
    as a SuperLSS's and a Splice's are."""
    for a, b, X, y, rows in law_pairs.values():
        n = len(y)
        offsets = {"offset": rows["offset"]} if isinstance(a, SuperGLM) else {}
        bad = pd.DataFrame({"g": ["unseen", "a", "b"], "x": [0.0, np.nan, 0.0]})
        bad["log_e"] = [0.0, np.nan, 0.0]
        full_X = pd.concat([X, bad[list(X.columns)]], ignore_index=True)
        full_y = _pad(y, [np.nan, np.nan, 1.0])
        weight = np.append(np.ones(n), np.zeros(3))
        padded = {name: _pad(value, [0.0, np.nan, np.nan]) for name, value in offsets.items()}
        for which in ("log", "crps"):
            read = sg.compare(a, b, full_X, full_y, which=which, sample_weight=weight, **padded)
            alone = sg.compare(a, b, X, y, which=which, sample_weight=np.ones(n), **offsets)
            assert read.overall == alone.overall
        common = dict(b=b, decompose=True, n_redraws=19)
        chart = sg.crps_by_threshold(a, full_X, full_y, sample_weight=weight, **common, **padded)
        reference = sg.crps_by_threshold(a, X, y, sample_weight=np.ones(n), **common, **offsets)
        assert json.dumps(chart.to_json()) == json.dumps(reference.to_json())


@pytest.mark.pins_behaviour
def test_a_count_family_is_compared_on_its_law(law_pairs) -> None:
    """Against a SuperGLM the log score of NegativeBinomialLS is SciPy's negative binomial pmf
    and the route returns, and ``crps_by_threshold`` reads its counts' CDF, SciPy's at a size
    that is not whole: the area under the curve is the CRPS, for it and for an NB2 SuperGLM of
    size 3.5."""
    glm, nb, X, y, _ = law_pairs["glm, lss"]
    theta = nb.predict_parameters(X)
    size = theta["theta"].to_numpy()
    own = -stats.nbinom.logpmf(y, size, size / (size + theta["mean"].to_numpy()))
    other = -stats.poisson.logpmf(y, glm.predict(X))
    result = sg.compare(nb, glm, X, y, which="log")
    assert result.overall["mean_diff"] == pytest.approx(np.mean(own - other), rel=1e-10, abs=0)
    assert np.isfinite(sg.compare(nb, glm, X, y, which="crps").overall["mean_diff"])
    nb2 = SuperGLM(family=sg.families.nb2(theta=3.5), features={"x": Numeric()}).fit(X, y)
    chart = sg.crps_by_threshold(nb, X, y, b=nb2)
    assert chart.lattice
    for model in ("a", "b"):
        assert abs(chart.totals[model]["gap"]) <= 1e-9 * chart.totals[model]["crps"]
    law = row_law(nb, X, y)
    reference = stats.nbinom.cdf(2, size, size / (size + theta["mean"].to_numpy()))
    np.testing.assert_allclose(law.cdf(2.0, np.arange(len(y))), reference, rtol=1e-12, atol=0)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("name", ["GeneralizedParetoLSS", "LomaxLSS"])
def test_the_law_routes_read_a_zero_outcome_where_the_support_holds_it(name) -> None:
    """Control: pins that the law routes score a book holding y = 0 for GPD and Lomax, whose
    support includes it, as #828's mean routes now do. ``compare``'s log and CRPS routes
    against a Tweedie 1.5 SuperGLM and ``crps_by_threshold`` return finite numbers; they
    choose no score for the mean, so no default is involved."""
    rng = np.random.default_rng(828)
    n = 1500
    X = pd.DataFrame({"x": np.zeros(n)})
    y = stats.lomax.rvs(4.0, scale=100.0, size=n, random_state=rng)
    y[0] = 0.0
    family = getattr(sg, name)()
    model = SuperLSS(family, family.scale(), family.shape())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    tweedie = SuperGLM(family=sg.families.tweedie(p=1.5), features={}).fit(X, y)
    for which in ("log", "crps"):
        assert np.isfinite(sg.compare(model, tweedie, X, y, which=which).overall["mean_diff"])
    chart = sg.crps_by_threshold(model, X, y, b=tweedie, decompose=True)
    assert np.isfinite(chart.totals["a"]["crps"]) and np.isfinite(chart.totals["b"]["mcb"])


def test_compare_models_refuses_below_support_outcomes_across_lss_families() -> None:
    """Two SuperLSS models compared via ``sg.compare``, ``SuperLSS.compare`` or
    ``compare_models``, and direct SuperLSS CRPS routes (``scores.crps``,
    ``threshold_weighted_crps``, ``score_table``, ``SuperLSS.scores``), refuse any retained
    outcome below a law's support before scoring, with #837's exact sentence naming the rows
    and support; zero-weight rows are omitted, ``y = 0`` follows each family's support, and
    full-real-line families (``GaussianLS``, ``TwoPieceNormalLSS``) keep scoring negative
    outcomes.
    """
    from superglm.distributional.checks.compare import compare_models
    from superglm.distributional.checks.scores import (
        crps,
        score_table,
        threshold_weighted_crps,
    )
    from superglm.distributional.families import (
        GaussianLS,
        GeneralizedGammaLSS,
        GeneralizedParetoLSS,
        LogLogisticLSS,
        LogNormalLS,
        LomaxLSS,
        NegativeBinomialLS,
        TweedieLSS,
        TwoPieceLogNormalLSS,
        TwoPieceNormalLSS,
    )

    rng = np.random.default_rng(841)
    n = 80
    X = pd.DataFrame({"g": rng.choice(["a", "b"], n)})
    X_eval = X.iloc[:4].reset_index(drop=True)
    y_pos = rng.gamma(2.5, 1.5, n)
    y_count = rng.negative_binomial(3, 0.5, n).astype(float)
    y_tw = np.where(rng.random(n) < 0.3, 0.0, rng.gamma(2.0, 2.0, n))
    y_real = rng.normal(0.5, 1.2, n)

    positive_specs = (
        (
            "GammaLS",
            GammaLS(),
            lambda f: (f.mean(cat("g")), f.scale()),
            lambda f: (f.mean(), f.scale()),
            y_pos,
            True,
            False,
        ),
        (
            "LogNormalLS",
            LogNormalLS(),
            lambda f: (f.mean(cat("g")), f.scale()),
            lambda f: (f.mean(), f.scale()),
            y_pos,
            True,
            False,
        ),
        (
            "GeneralizedGammaLSS",
            GeneralizedGammaLSS(),
            lambda f: (f.mean(cat("g")), f.scale(), f.shape()),
            lambda f: (f.mean(), f.scale(), f.shape()),
            y_pos,
            True,
            False,
        ),
        (
            "LogLogisticLSS",
            LogLogisticLSS(),
            lambda f: (f.scale(cat("g")), f.shape()),
            lambda f: (f.scale(), f.shape()),
            y_pos,
            True,
            False,
        ),
        (
            "TwoPieceLogNormalLSS",
            TwoPieceLogNormalLSS(),
            lambda f: (f.mean(cat("g")), f.scale(), f.skew()),
            lambda f: (f.mean(), f.scale(), f.skew()),
            y_pos,
            False,
            False,
        ),
        (
            "GeneralizedParetoLSS",
            GeneralizedParetoLSS(),
            lambda f: (f.scale(cat("g")), f.shape()),
            lambda f: (f.scale(), f.shape()),
            y_pos,
            True,
            True,
        ),
        (
            "LomaxLSS",
            LomaxLSS(),
            lambda f: (f.scale(cat("g")), f.shape()),
            lambda f: (f.scale(), f.shape()),
            y_pos,
            True,
            True,
        ),
        (
            "NegativeBinomialLS",
            NegativeBinomialLS(),
            lambda f: (f.mean(cat("g")), f.theta()),
            lambda f: (f.mean(), f.theta()),
            y_count,
            True,
            True,
        ),
        (
            "TweedieLSS",
            TweedieLSS(),
            lambda f: (f.mu(cat("g")), f.phi(), f.p()),
            lambda f: (f.mu(), f.phi(), f.p()),
            y_tw,
            True,
            True,
        ),
    )

    fitted_gamma = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, fam, pa, pb, y_fit, has_crps, zero_in_log in positive_specs:
            a = SuperLSS(fam, *pa(fam)).fit(X, y_fit)
            b = SuperLSS(fam, *pb(fam)).fit(X, y_fit)
            if name == "GammaLS":
                fitted_gamma = a
            y_eval = np.array([2.0, -1.0, 3.0, 4.0])
            refusal = (
                rf"^1 of 4 rows have an outcome below 0, where a {name} law gives no probability "
                r"\(rows \[1\]\), so neither its log score nor its CRPS is defined there\. "
                r"Check those outcomes, or give those rows weight zero\.$"
            )
            for which in ("crps", "log"):
                with pytest.raises(ValueError, match=refusal):
                    sg.compare(a, b, X_eval, y_eval, which=which)
                with pytest.raises(ValueError, match=refusal):
                    a.compare(b, X_eval, y_eval, which=which)
                with pytest.raises(ValueError, match=refusal):
                    compare_models(
                        a._require_fitted(), b._require_fitted(), X_eval, y_eval, which=which
                    )
            # Direct SuperLSS CRPS scoring routes also refuse below-support rows before scoring.
            a_fit = a._require_fitted()
            with pytest.raises(ValueError, match=refusal):
                crps(a_fit, X_eval, y_eval)
            with pytest.raises(ValueError, match=refusal):
                threshold_weighted_crps(a_fit, X_eval, y_eval, 1.0)
            with pytest.raises(ValueError, match=refusal):
                score_table(a_fit, X_eval, y_eval, which=("crps",))
            with pytest.raises(ValueError, match=refusal):
                a.scores(X_eval, y_eval, which=("crps",))
            # Giving the out-of-support row weight zero omits it before scoring.
            w = np.array([1.0, 0.0, 1.0, 1.0])
            assert np.isfinite(
                sg.compare(a, b, X_eval, y_eval, which="log", sample_weight=w).overall["mean_diff"]
            )
            if has_crps:
                assert np.isfinite(
                    sg.compare(a, b, X_eval, y_eval, which="crps", sample_weight=w).overall[
                        "mean_diff"
                    ]
                )
                assert np.all(np.isfinite(crps(a_fit, X_eval, y_eval, sample_weight=w)[[0, 2, 3]]))
                assert np.all(
                    np.isfinite(
                        a.scores(X_eval, y_eval, which=("crps",), sample_weight=w)[
                            "crps"
                        ].to_numpy()[[0, 2, 3]]
                    )
                )
            # y = 0: non-negative families allow log and CRPS; strictly-positive allow CRPS
            # (matching #837's _lss_law) and refuse log via the family's own likelihood check.
            y_zero = np.array([2.0, 0.0, 3.0, 4.0])
            if has_crps:
                assert np.isfinite(
                    sg.compare(a, b, X_eval, y_zero, which="crps").overall["mean_diff"]
                )
            if zero_in_log:
                assert np.isfinite(
                    sg.compare(a, b, X_eval, y_zero, which="log").overall["mean_diff"]
                )
            else:
                with pytest.raises(ValueError):
                    sg.compare(a, b, X_eval, y_zero, which="log")

        # Full-real-line families keep scoring negative outcomes.
        gauss = GaussianLS()
        g_a = SuperLSS(gauss, gauss.location(cat("g")), gauss.scale()).fit(X, y_real)
        g_b = SuperLSS(gauss, gauss.location(), gauss.scale()).fit(X, y_real)
        y_neg_real = np.array([-5.0, -1.0, 0.0, 3.0])
        for which in ("crps", "log"):
            assert np.isfinite(
                sg.compare(g_a, g_b, X_eval, y_neg_real, which=which).overall["mean_diff"]
            )
            assert np.isfinite(
                compare_models(
                    g_a._require_fitted(), g_b._require_fitted(), X_eval, y_neg_real, which=which
                ).overall["mean_diff"]
            )
        g_fit = g_a._require_fitted()
        assert np.all(np.isfinite(crps(g_fit, X_eval, y_neg_real)))
        assert np.all(np.isfinite(threshold_weighted_crps(g_fit, X_eval, y_neg_real, 0.0)))
        assert np.all(np.isfinite(score_table(g_fit, X_eval, y_neg_real, which=("crps",))["crps"]))
        assert np.all(np.isfinite(g_a.scores(X_eval, y_neg_real, which=("crps",))["crps"]))

        tpn = TwoPieceNormalLSS()
        t_a = SuperLSS(tpn, tpn.location(cat("g")), tpn.scale(), tpn.skew()).fit(X, y_real)
        t_b = SuperLSS(tpn, tpn.location(), tpn.scale(), tpn.skew()).fit(X, y_real)
        assert np.isfinite(
            sg.compare(t_a, t_b, X_eval, y_neg_real, which="log").overall["mean_diff"]
        )

        # Mixed pair (real-line a vs positive b): refuses naming b's family and the bad row.
        assert fitted_gamma is not None
        mixed_refusal = (
            r"^1 of 4 rows have an outcome below 0, where a GammaLS law gives no probability "
            r"\(rows \[1\]\)"
        )
        for which in ("crps", "log"):
            with pytest.raises(ValueError, match=mixed_refusal):
                sg.compare(g_a, fitted_gamma, X_eval, np.array([2.0, -1.0, 3.0, 4.0]), which=which)


def test_score_table_refuses_below_support_before_log_column_with_original_rows() -> None:
    """Default ``SuperLSS.scores()`` (``which=("log", "crps")``) and
    ``scores(which=("log",), thresholds=[...])`` refuse retained below-support outcomes before
    evaluating the ``log`` column, naming the original input row indices after zero-weight rows
    are omitted."""
    from superglm.distributional.checks.scores import score_table

    rng = np.random.default_rng(8410)
    n = 80
    X = pd.DataFrame({"g": rng.choice(["a", "b"], n)})
    y = rng.gamma(2.5, 1.5, n)
    family = GammaLS()
    model = SuperLSS(family, family.mean(cat("g")), family.scale()).fit(X, y)
    fitted = model._require_fitted()

    X_eval = X.iloc[:4].reset_index(drop=True)
    y_eval = np.array([-5.0, 2.0, -1.0, 2.0])
    w = np.array([0.0, 1.0, 1.0, 1.0])
    refusal = (
        r"^1 of 3 rows have an outcome below 0, where a GammaLS law gives no probability "
        r"\(rows \[2\]\), so neither its log score nor its CRPS is defined there\. "
        r"Check those outcomes, or give those rows weight zero\.$"
    )
    with pytest.raises(ValueError, match=refusal):
        model.scores(X_eval, y_eval, sample_weight=w)
    with pytest.raises(ValueError, match=refusal):
        model.scores(X_eval, y_eval, which=("log",), thresholds=(1.0,), sample_weight=w)
    with pytest.raises(ValueError, match=refusal):
        score_table(fitted, X_eval, y_eval, sample_weight=w)
    with pytest.raises(ValueError, match=refusal):
        score_table(fitted, X_eval, y_eval, which=("log",), thresholds=(1.0,), sample_weight=w)
    # Omitting both negative rows via zero weights allows default scores() and thresholded scores.
    w_ok = np.array([0.0, 1.0, 0.0, 1.0])
    default_tbl = model.scores(X_eval, y_eval, sample_weight=w_ok)
    assert np.all(np.isnan(default_tbl.iloc[[0, 2]].to_numpy()))
    assert np.all(np.isfinite(default_tbl.iloc[[1, 3]].to_numpy()))
    tw_tbl = model.scores(X_eval, y_eval, which=("log",), thresholds=(1.0,), sample_weight=w_ok)
    assert np.all(np.isnan(tw_tbl.iloc[[0, 2]].to_numpy()))
    assert np.all(np.isfinite(tw_tbl.iloc[[1, 3]].to_numpy()))
