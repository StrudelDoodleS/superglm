"""Body choice on held-out rows: the log-score ladder, bounded comparison and the GG map.

The references are independent of superglm's kernels: each body's truncated
log-likelihood is SciPy's ``logpdf - logcdf(U)`` at the fitted parameters,
converted by the families' published definitions (the two-piece law from the
normal pieces of Mudholkar and Hutson 2000); the bounded comparison is the
paired mean of ``SuperLSS.scores(truncation=)`` columns; and the GG map's delta
method is checked against a central-difference Jacobian of the model's own
predictions under perturbed coefficients.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import superglm as sg
from superglm.distributional.kernels.generalized_gamma import (
    GeneralizedGammaInitializationWarning,
)

U = 8_000.0
WINDOW = (None, U)
# A generalized gamma body (sigma 1, Q 0.3, mean 2500): heavier than the gamma,
# lighter than the log-normal, so no rung's fit runs to a boundary.
SIGMA, Q, MEAN = 1.0, 0.3, 2_500.0
RUNGS = ("gg", "lognormal", "gamma", "loglogistic", "lomax", "twopiece")


def _gg_body(n: int, seed: int) -> np.ndarray:
    a, c = 1.0 / Q**2, Q / SIGMA
    scale = MEAN * math.exp(special.gammaln(a) - special.gammaln(a + 1.0 / c))
    draws = stats.gengamma.rvs(a, c, scale=scale, size=3 * n, random_state=seed)
    return draws[draws <= U][:n]


def _intercept_only(name: str) -> sg.SuperLSS:
    families = {
        "gg": (sg.GeneralizedGammaLSS(), ("mean", "scale", "shape")),
        "lognormal": (sg.LogNormalLS(), ("mean", "scale")),
        "gamma": (sg.GammaLS(), ("mean", "scale")),
        "loglogistic": (sg.LogLogisticLSS(), ("scale", "shape")),
        "lomax": (sg.LomaxLSS(), ("scale", "shape")),
        "twopiece": (sg.TwoPieceLogNormalLSS(), ("mean", "scale", "skew")),
    }
    family, parameters = families[name]
    return sg.SuperLSS(family, *(getattr(family, p)() for p in parameters))


@pytest.fixture(scope="module")
def body():
    claims = _gg_body(4_000, seed=20261202)
    X = pd.DataFrame({"one": np.zeros(len(claims))})
    train, test = slice(0, 2_000), slice(2_000, None)
    fits = {
        name: _intercept_only(name).fit(X[train], claims[train], truncation=WINDOW)
        for name in RUNGS
    }
    return fits, X[test].reset_index(drop=True), claims[test]


def _scipy_truncated_log_likelihood(name: str, theta: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``logpdf(y) - logcdf(U)`` from SciPy at one row's natural parameters."""
    if name == "twopiece":
        mean, sigma, eps = theta
        lo, hi = 1.0 - eps, 1.0 + eps
        # E[exp(sigma W)] for the epsilon-skew normal W, by its two half-normal pieces.
        moment = lo * math.exp(0.5 * (sigma * lo) ** 2) * stats.norm.cdf(
            -sigma * lo
        ) + hi * math.exp(0.5 * (sigma * hi) ** 2) * stats.norm.cdf(sigma * hi)
        mu = math.log(mean) - math.log(moment)

        def log_density(v: np.ndarray) -> np.ndarray:
            w = (np.log(v) - mu) / sigma
            piece = np.where(w < 0.0, lo, hi)
            return stats.norm.logpdf(w / piece) - math.log(sigma) - np.log(v)

        w_upper = (math.log(U) - mu) / sigma
        log_cdf = (
            math.log(lo) + stats.norm.logcdf(w_upper / lo)
            if w_upper < 0.0
            else math.log1p(-hi * stats.norm.sf(w_upper / hi))
        )
        return log_density(y) - log_cdf
    if name == "gg":
        mean, sigma, q = theta
        a, c = 1.0 / q**2, q / sigma
        law = stats.gengamma(
            a, c, scale=mean * math.exp(special.gammaln(a) - special.gammaln(a + 1.0 / c))
        )
    elif name == "lognormal":
        mean, sigma = theta
        law = stats.lognorm(sigma, scale=mean * math.exp(-0.5 * sigma**2))
    elif name == "gamma":
        mean, cv = theta
        law = stats.gamma(1.0 / cv**2, scale=mean * cv**2)
    elif name == "loglogistic":
        median, shape = theta
        law = stats.fisk(shape, scale=median)
    else:
        scale, shape = theta
        law = stats.lomax(shape, scale=scale)
    return law.logpdf(y) - law.logcdf(U)


# --------------------------------------------------------------------------
# Row 12: the ladder
# --------------------------------------------------------------------------


def test_intercept_only_rungs_score_scipy_truncated_log_likelihood(body):
    fits, X, y = body
    ladder = sg.score_ladder(fits, X, y, truncation=WINDOW)
    reference = {
        name: -_scipy_truncated_log_likelihood(
            name, fits[name].predict_parameters(X.iloc[:1]).to_numpy()[0], y
        )
        for name in RUNGS
    }
    magnitude = max(float(np.mean(np.abs(v))) for v in reference.values())
    scores = {rung.name: rung.mean_score for rung in ladder.rungs}
    for name in RUNGS:
        assert scores[name] == pytest.approx(
            float(np.mean(reference[name])), rel=0, abs=1e-12 * magnitude
        )

    best = min(RUNGS, key=lambda name: float(np.mean(reference[name])))
    assert ladder.best == best
    assert [rung.name for rung in ladder.rungs] == sorted(
        RUNGS, key=lambda name: float(np.mean(reference[name]))
    )
    critical = stats.norm.ppf(0.975)
    for rung in ladder.rungs:
        d = reference[rung.name] - reference[best]
        gap = float(np.mean(d))
        assert rung.gap == pytest.approx(gap, rel=0, abs=1e-12 * magnitude)
        if rung.name == best:
            assert (rung.gap, rung.se) == (0.0, 0.0)
            assert math.isnan(rung.t)
            continue
        se = float(np.std(d, ddof=1) / math.sqrt(len(d)))
        assert rung.se == pytest.approx(se, rel=1e-9, abs=0)
        assert rung.t == pytest.approx(gap / se, rel=1e-9, abs=0)
        assert (rung.lower, rung.upper) == pytest.approx(
            (gap - critical * se, gap + critical * se), rel=1e-9, abs=0
        )
        # A held-out claim is exp(-gap) times as likely under the rung as under the best.
        assert rung.relative_likelihood == pytest.approx(math.exp(-gap), rel=1e-9, abs=0)
        assert rung.less_likely == pytest.approx(-math.expm1(-gap), rel=1e-9, abs=0)


def test_ladder_reports_each_rungs_convergence_and_edf(body):
    fits, X, y = body
    ladder = sg.score_ladder(fits, X, y, truncation=WINDOW)
    for rung in ladder.rungs:
        result = fits[rung.name].result_
        assert rung.converged is bool(result.converged)
        assert rung.edf == result.total_effective_df
        assert rung.family == type(fits[rung.name].family).__name__
    assert ladder.n_observations == len(y)
    assert ladder.bounded is True
    frame = ladder.to_frame()
    assert list(frame.index) == [rung.name for rung in ladder.rungs]
    payload = json.loads(json.dumps(ladder.to_json()))
    assert payload["kind"] == "score_ladder" and payload["best"] == ladder.best
    assert payload["rungs"][0]["t"] is None


def test_ladder_gaps_equal_compare_with_truncation(body):
    fits, X, y = body
    ladder = sg.score_ladder(fits, X, y, truncation=WINDOW)
    for rung in ladder.rungs[1:]:
        paired = sg.compare(fits[rung.name], fits[ladder.best], X, y, truncation=WINDOW)
        assert paired.overall["mean_diff"] == pytest.approx(rung.gap, rel=1e-15, abs=0)
        assert paired.overall["se"] == pytest.approx(rung.se, rel=1e-15, abs=0)
        assert paired.overall["t"] == pytest.approx(rung.t, rel=1e-15, abs=0)


# --------------------------------------------------------------------------
# Row 13: compare on bounded rows
# --------------------------------------------------------------------------


def test_compare_on_truncated_and_censored_rows_equals_difference_of_scores(body):
    fits, X, y = body
    window = (200.0, U)
    keep = y > 200.0
    Xb, yb = X[keep].reset_index(drop=True), y[keep].copy()
    # Every fifth claim is right-censored at 70% of its amount (an open claim's reserve).
    censored = np.zeros(len(yb), dtype=bool)
    censored[::5] = True
    yb[::5] *= 0.7
    yb[::5] = np.maximum(yb[::5], 250.0)
    a, b = fits["gg"], fits["lognormal"]
    result = sg.compare(a, b, Xb, yb, truncation=window, censored=censored, by=censored)

    def column(model):
        return model.scores(Xb, yb, which=("log",), truncation=window, censored=censored)[
            "log"
        ].to_numpy()

    d = column(a) - column(b)
    assert result.score == "log"
    assert result.overall["n"] == len(d)
    assert result.overall["mean_diff"] == pytest.approx(float(np.mean(d)), rel=1e-12, abs=0)
    assert result.overall["se"] == pytest.approx(
        float(np.std(d, ddof=1) / math.sqrt(len(d))), rel=1e-9, abs=0
    )
    for flag, segment in result.by_segment.iterrows():
        part = d[censored == flag]
        assert segment["n"] == len(part)
        assert segment["mean_diff"] == pytest.approx(float(np.mean(part)), rel=1e-12, abs=0)


def test_compare_clusters_bounded_rows_as_statsmodels_does(body):
    """The bounded log route takes ``clusters=``: its standard error is statsmodels' cluster
    covariance of the paired score columns, on ``G - 1`` degrees of freedom."""
    sm = pytest.importorskip("statsmodels.api")
    fits, X, y = body
    a, b = fits["gg"], fits["lognormal"]
    policy = np.arange(len(y)) // 3
    result = sg.compare(a, b, X, y, truncation=WINDOW, clusters=policy)
    d = (
        a.scores(X, y, which=("log",), truncation=WINDOW)["log"]
        - b.scores(X, y, which=("log",), truncation=WINDOW)["log"]
    ).to_numpy()
    reference = sm.OLS(d, np.ones(len(d))).fit(cov_type="cluster", cov_kwds={"groups": policy})
    groups = len(np.unique(policy))
    assert result.overall["se"] == pytest.approx(reference.bse[0], rel=1e-10, abs=0)
    assert result.clusters["groups"] == groups and result.clusters["df"] == groups - 1


def test_superlss_compare_reads_bounds_as_the_top_level_compare(body):
    """``SuperLSS.compare`` given the rows' bounds is ``sg.compare`` on them; given none, it
    reads a bounded fit's rows as complete and its warning names the bounds to pass."""
    fits, X, y = body
    a, b = fits["gg"], fits["lognormal"]
    segment = np.arange(len(y)) % 2
    method = a.compare(b, X, y, truncation=WINDOW, by=segment)
    function = sg.compare(a, b, X, y, truncation=WINDOW, by=segment)
    assert method.to_json() == function.to_json()
    with pytest.warns(UserWarning, match="pass the same truncation= and censored= for training"):
        a.compare(b, X, y)


def test_bounds_omitted_refuse_the_ladder_and_warn_in_compare(body):
    """A ladder of bounded fits given no bounds is refused; ``compare`` reads such rows as
    complete with a warning that names the bounds to pass. The CRPS and a score for the mean
    read no bounds, so given them they are refused; ``truncation=(None, None)`` says the rows
    are complete, and every score then reads them silently."""
    fits, X, y = body
    with pytest.raises(ValueError, match=r"fitted with \d+ truncated and 0 censored rows"):
        sg.score_ladder(fits, X, y)
    with pytest.warns(UserWarning, match=r"pass the rows' truncation= and censored= to compare"):
        sg.compare(fits["gg"], fits["gamma"], X, y, which="log")
    with pytest.raises(NotImplementedError, match="complete rows only"):
        sg.compare(fits["gg"], fits["gamma"], X, y, which="crps", truncation=WINDOW)
    with pytest.raises(ValueError, match="reads no truncation or censoring"):
        sg.compare(fits["gg"], fits["gamma"], X, y, which="gamma", truncation=WINDOW)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        complete = sg.compare(fits["gg"], fits["gamma"], X, y, which="log", truncation=(None, None))
        means = sg.compare(fits["gg"], fits["gamma"], X, y, which="gamma", truncation=(None, None))
    unbounded = fits["gg"].scores(X, y, which=("log",), truncation=(None, None))["log"]
    other = fits["gamma"].scores(X, y, which=("log",), truncation=(None, None))["log"]
    assert complete.overall["mean_diff"] == pytest.approx(
        float(np.mean(unbounded - other)), rel=1e-12, abs=0
    )
    assert means.score == "gamma"


# --------------------------------------------------------------------------
# Row 14: the generalized gamma map
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def grouped_gg():
    rng = np.random.default_rng(14)
    group = rng.integers(0, 3, 3_000)
    sigma = np.array([0.7, 0.9, 1.1])[group]
    q = np.array([0.2, 0.6, 1.0])[group]
    a, c = 1.0 / q**2, q / sigma
    claims = stats.gengamma.rvs(a, c, scale=1_000.0, random_state=rng)
    X = pd.DataFrame({"grp": pd.Categorical(group.astype(str))})
    family = sg.GeneralizedGammaLSS()
    model = sg.SuperLSS(
        family, family.mean(sg.cat("grp")), family.scale(sg.cat("grp")), family.shape(sg.cat("grp"))
    )
    # The pooled start and the intercept-only null model are not what is checked here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GeneralizedGammaInitializationWarning)
        warnings.simplefilter("ignore", sg.ConvergenceWarning)
        model.fit(X, claims)
    return model, X


def _finite_difference_errors(model, X_points):
    """Standard errors of sigma, Q and Q - sigma from a central-difference Jacobian."""
    names = list(model.result_.coefficient_names)
    beta = np.asarray(model._require_fitted().prediction_coefficients, dtype=np.float64)
    terms = tuple(
        sorted({name.split("[")[0] for name in names if not name.endswith("(intercept)")})
    )
    step = 1.0e-6
    columns = []
    for j in range(len(beta)):
        moved = []
        for sign in (1.0, -1.0):
            revised = beta.copy()
            revised[j] += sign * step
            edited = model._with_revised_coefficients(
                revised, edited_terms=terms, refresh_training_rows=False
            )
            moved.append(edited.predict_parameters(X_points)[["scale", "shape"]].to_numpy())
        columns.append((moved[0] - moved[1]) / (2.0 * step))
    jacobian = np.stack(columns, axis=-1)  # (points, [sigma, Q], coefficients)
    V = model.covariance_
    j_sigma, j_q = jacobian[:, 0, :], jacobian[:, 1, :]
    j_gap = j_q - j_sigma

    def se(J):
        return np.sqrt(np.einsum("ij,jk,ik->i", J, V, J))

    return se(j_sigma), se(j_q), se(j_gap)


def test_gg_map_delta_method_matches_finite_difference_jacobian(grouped_gg):
    model, X = grouped_gg
    body = sg.gg_map(model, X)
    assert body.n_rows == len(X)
    assert len(body.rows) == 3
    parameters = model.predict_parameters(X)
    points = parameters.drop_duplicates(["scale", "shape"]).sort_values(["scale", "shape"])
    np.testing.assert_array_equal(body.sigma, points["scale"].to_numpy())
    np.testing.assert_array_equal(body.q, points["shape"].to_numpy())
    X_points = X.loc[points.index].reset_index(drop=True)
    se_sigma, se_q, se_gap = _finite_difference_errors(model, X_points)
    critical = stats.norm.ppf(0.975)
    # Central differences at step 1e-6 carry about 1e-10 relative error.
    assert (body.q_upper - body.q) / critical == pytest.approx(se_q, rel=1e-7, abs=0)
    assert (body.sigma_upper - body.sigma) / critical == pytest.approx(se_sigma, rel=1e-7, abs=0)
    assert body.line("log-normal").z == pytest.approx(body.q / se_q, rel=1e-7, abs=0)
    assert body.line("Weibull").z == pytest.approx((body.q - 1.0) / se_q, rel=1e-7, abs=0)
    assert body.line("gamma").z == pytest.approx((body.q - body.sigma) / se_gap, rel=1e-7, abs=0)
    for line in body.lines:
        assert line.rows_inside == int(body.rows[np.abs(line.z) <= critical].sum())


def test_gg_map_intercept_only_reads_the_covariance_block():
    rng = np.random.default_rng(3)
    claims = 2_500.0 * rng.weibull(1.0 / 0.6, 3_000)
    X = pd.DataFrame({"one": np.zeros(len(claims))})
    family = sg.GeneralizedGammaLSS()
    model = sg.SuperLSS(family, family.mean(), family.scale(), family.shape()).fit(X, claims)
    body = sg.gg_map(model)  # the training rows
    names = list(model.result_.coefficient_names)
    V = model.covariance_
    s, q = names.index("scale:(intercept)"), names.index("shape:(intercept)")
    sigma = float(body.sigma[0])
    # sigma = floor + exp(eta), so d sigma / d eta = sigma - floor (the scale floor, 0.01).
    se_sigma = (sigma - family.scale_floor) * math.sqrt(V[s, s])
    se_q = math.sqrt(V[q, q])
    critical = stats.norm.ppf(0.975)
    assert body.rows.tolist() == [3_000]
    assert body.q_upper[0] - body.q[0] == pytest.approx(critical * se_q, rel=1e-12, abs=0)
    assert body.sigma_upper[0] - sigma == pytest.approx(critical * se_sigma, rel=1e-12, abs=0)
    gap_se = math.sqrt(se_q**2 + se_sigma**2 - 2.0 * (sigma - family.scale_floor) * V[q, s])
    assert body.line("gamma").z[0] == pytest.approx((body.q[0] - sigma) / gap_se, rel=1e-12, abs=0)
    payload = json.loads(json.dumps(body.to_json()))
    assert payload["kind"] == "gg_map" and payload["n_rows"] == 3_000
    assert [line["rule"] for line in payload["lines"]] == ["Q = 0", "Q = 1", "Q = sigma"]


def test_gg_map_refuses_another_family(body):
    fits, X, _ = body
    with pytest.raises(
        TypeError, match=r"\(GeneralizedGammaLSS\); this model's family is LogNormalLS"
    ):
        sg.gg_map(fits["lognormal"], X)


@pytest.mark.slow
def test_gg_map_q_interval_covers_the_weibull_shape():
    """Q's 95% Wald interval covers Q = 1 on at least 90% of 200 Weibull books."""
    covered = 0
    X = pd.DataFrame({"one": np.zeros(1_500)})
    family = sg.GeneralizedGammaLSS()
    for seed in range(200):
        rng = np.random.default_rng(1_000 + seed)
        claims = 2_500.0 * rng.weibull(1.0 / 0.6, len(X))
        model = sg.SuperLSS(family, family.mean(), family.scale(), family.shape()).fit(X, claims)
        body = sg.gg_map(model, X)
        covered += int(body.line("Weibull").rows_inside == len(X))
    assert covered >= 180, f"Q's interval covered Q = 1 on {covered} of 200 books"
