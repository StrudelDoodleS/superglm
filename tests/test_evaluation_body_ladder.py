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
from superglm.evaluation import ladder as ladder_module
from tests._one_system import one_system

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
    with pytest.warns(UserWarning, match="pass the rows' truncation= and censored= to compare"):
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
@one_system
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


# --------------------------------------------------------------------------
# Rows, offsets, joint responses, constant gaps, the level and the bounds
# --------------------------------------------------------------------------

ROUNDOFF = np.finfo(np.float64).eps / 2


def _weibull_rows(seed: int = 42, n: int = 3_000) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.normal(size=n)})
    return X, 2_500.0 * rng.weibull(1.0 / 0.6, n)


@pytest.fixture(scope="module")
def shape_on_x():
    """A generalized gamma whose shape has a slope in ``x``, fitted to Weibull claims."""
    X, claims = _weibull_rows()
    family = sg.GeneralizedGammaLSS()
    return sg.SuperLSS(family, family.mean(), family.scale(), family.shape("x")).fit(X, claims)


@pytest.fixture(scope="module")
def shape_offset():
    """A generalized gamma whose shape reads a different array offset at every row."""
    X, claims = _weibull_rows()
    offset = np.linspace(-0.15, 0.15, len(X))
    family = sg.GeneralizedGammaLSS()
    model = sg.SuperLSS(family, family.mean(), family.scale(), family.shape(offset=offset))
    return model.fit(X, claims), X, offset


def test_gg_map_reads_each_row_at_its_own_design_row(shape_on_x, monkeypatch):
    """Rows an offset brings to one ``(sigma, Q)`` keep the intervals and line distances of
    their own design rows, which are ``predict_link``'s at each row; rows with one design row
    and offset are one entry; and the map is the same in any row order, and when every row
    hashes alike, so that its rows are grouped by their bytes."""
    model = shape_on_x
    Z = pd.DataFrame({"x": [0.0, 4.0, 4.0, 0.0, 4.0]})
    offset = 0.8 - model.predict_link(Z)["shape"].to_numpy()
    _, link_se = model.predict_link(Z, offsets={"shape": offset}, se_fit=True)
    q = model.predict_parameters(Z, offsets={"shape": offset})["shape"].to_numpy()
    q_se = link_se["shape"].to_numpy()  # Q's link is the identity
    critical = stats.norm.ppf(0.975)
    maps = [
        sg.gg_map(model, Z.iloc[order], offsets={"shape": offset[order]})
        for order in ([0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [2, 0, 4, 3, 1])
    ]
    for body in maps[1:]:
        assert body.to_json() == maps[0].to_json()
    body = maps[0]
    # Two design rows: x = 0 at rows 0 and 3, x = 4 at rows 1, 2 and 4.
    assert sorted(body.rows.tolist()) == [2, 3]
    for count, row in ((2, 0), (3, 1)):
        entry = int(np.flatnonzero(body.rows == count)[0])
        assert body.q[entry] == pytest.approx(q[row], rel=4 * ROUNDOFF, abs=0)
        half = body.q_upper[entry] - body.q[entry]
        assert half / critical == pytest.approx(q_se[row], rel=1e-12, abs=0)
        z = body.line("Weibull").z[entry]
        assert z == pytest.approx((q[row] - 1.0) / q_se[row], rel=1e-12, abs=0)
    # Only the x = 4 rows' intervals reach Q = 1.
    inside = int(np.count_nonzero(np.abs(q - 1.0) <= critical * q_se))
    assert body.line("Weibull").rows_inside == inside == 3
    monkeypatch.setattr(
        ladder_module, "_row_hash_multipliers", lambda p: np.zeros(p, dtype=np.uint64)
    )
    assert sg.gg_map(model, Z, offsets={"shape": offset}).to_json() == body.to_json()


def test_gg_map_training_rows_read_the_offsets_the_fit_read(shape_offset):
    """``gg_map(model)`` reads the training rows with the array offset the fit read: it is
    the map of those rows given that offset. Explicit rows keep prediction offsets, which an
    array source must be given, and an offset without rows is refused."""
    model, X, offset = shape_offset
    training = sg.gg_map(model)
    assert training.to_json() == sg.gg_map(model, X, offsets={"shape": offset}).to_json()
    q = model.predict_parameters(X, offsets={"shape": offset})["shape"].to_numpy()
    # One design row for every row, and each row's own offset: each row is its own entry.
    assert training.rows.tolist() == [1] * len(X)
    np.testing.assert_allclose(training.q, np.sort(q), rtol=4 * ROUNDOFF, atol=0)
    with pytest.raises(ValueError, match="offset for 'shape' needs replacement new-row values"):
        sg.gg_map(model, X)
    with pytest.raises(ValueError, match="no X was passed"):
        sg.gg_map(model, offsets={"shape": offset})


def test_ladder_refuses_a_joint_response_read_in_two_component_orders():
    """A positional joint response gives laws fitted in two component orders different
    outcomes, which ``compare`` refuses and the ladder now refuses too; named columns give
    each law its own components, and two fits of one law then tie."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"one": np.zeros(180)})
    y = pd.DataFrame(rng.dirichlet([1.0, 3.0, 8.0], size=len(X)), columns=["red", "green", "blue"])

    def fit(order):
        family = sg.DirichletLSS(order)
        model = sg.SuperLSS(family, *(family.alpha(c) for c in order), weight_semantics="frequency")
        return model.fit(X, y)

    fits = {"rgb": fit(("red", "green", "blue")), "bgr": fit(("blue", "green", "red"))}
    with pytest.raises(ValueError, match=r"rungs 'rgb' and 'bgr' .* matching component order"):
        sg.score_ladder(fits, X, y.to_numpy())
    ladder = sg.score_ladder(fits, X, y)
    assert abs(ladder.rungs[1].gap) <= 1e-9 * abs(ladder.rungs[0].mean_score)


def test_constant_score_differences_have_no_standard_error():
    """An exactly constant per-row difference has standard error 0 and no ``t`` on every
    route through the shared paired summary (the bounded comparison, the ladder and the
    comparison of means), as the complete comparison of two laws already gives."""
    rng = np.random.default_rng(8)
    X = pd.DataFrame({"one": np.zeros(200)})
    y = rng.lognormal(7.0, 0.8, len(X))
    lognormal, gamma = sg.LogNormalLS(), sg.GammaLS()
    a = sg.SuperLSS(lognormal, lognormal.mean(), lognormal.scale()).fit(X, y)
    b = sg.SuperLSS(gamma, gamma.mean(), gamma.scale()).fit(X, y)
    Z, v, window = X.iloc[:63], np.full(63, 1_000.0), (None, 10_000.0)

    def log_scores(model):
        return model.scores(Z, v, which=("log",), truncation=window)["log"].to_numpy()

    d = log_scores(a) - log_scores(b)
    assert np.all(d == d[0])
    bounded = sg.compare(a, b, Z, v, truncation=window).overall
    assert (bounded["mean_diff"], bounded["se"]) == (d[0], 0.0)
    assert math.isnan(bounded["t"])
    rung = sg.score_ladder({"a": a, "b": b}, Z, v, truncation=window).rungs[1]
    assert (rung.gap, rung.se, rung.lower, rung.upper) == (-d[0], 0.0, -d[0], -d[0])
    assert math.isnan(rung.t)
    means = sg.compare(np.full(63, 0.9), np.full(63, 1.3), None, np.ones(63), which="poisson")
    assert means.overall["se"] == 0.0
    assert math.isnan(means.overall["t"])


def test_intervals_at_the_largest_level_below_one(body):
    """``level`` one rounding below 1 gives the critical value of its reflected lower tail
    ``(1 - level) / 2``, on the ladder and on the map, rather than an error."""
    fits, X, y = body
    level = float(np.nextafter(1.0, 0.0))
    critical = stats.norm.isf(0.5 * (1.0 - level))
    ladder = sg.score_ladder(fits, X, y, truncation=WINDOW, level=level)
    for rung in ladder.rungs[1:]:
        assert rung.upper - rung.gap == pytest.approx(critical * rung.se, rel=1e-12, abs=0)
        assert rung.gap - rung.lower == pytest.approx(critical * rung.se, rel=1e-12, abs=0)
    usual = sg.gg_map(fits["gg"], X)
    q_se = (usual.q_upper - usual.q) / stats.norm.ppf(0.975)
    wide = sg.gg_map(fits["gg"], X, level=level)
    assert wide.q_upper - wide.q == pytest.approx(critical * q_se, rel=1e-12, abs=0)


#: Bound forms, the rows they leave, and what every route does with them.
BOUND_FORMS = {
    "omitted": (lambda n: {}, "omitted"),
    "open pair": (lambda n: {"truncation": (None, None)}, "complete"),
    "infinite pair": (lambda n: {"truncation": (-np.inf, np.inf)}, "complete"),
    "uncensored flag": (lambda n: {"censored": False}, "complete"),
    "open rows": (
        lambda n: {"truncation": (np.full(n, -np.inf), None), "censored": ["none"] * n},
        "complete",
    ),
    "window from the support's end": (lambda n: {"truncation": (0.0, None)}, "complete"),
    "window": (lambda n: {"truncation": (None, U)}, "bounded"),
    "window with an infinite side": (lambda n: {"truncation": (-np.inf, U)}, "bounded"),
    "malformed pair": (lambda n: {"truncation": [None]}, "refused"),
}


def test_a_zero_weight_bounded_row_leaves_the_rows_complete(body):
    """A censored or truncated row of weight zero is not scored, so it does not make the rows
    bounded: both compare routes take the CRPS, equal to the mean difference of ``scores``
    over the scored rows, as ``scores`` reads them. Mutation check: choosing the
    route from every row refuses the CRPS as "complete rows only"."""
    fits, X, y = body
    a, b = fits["lognormal"], fits["gamma"]
    weight = np.ones(len(y))
    weight[[3, 7]] = 0.0
    censored = np.zeros(len(y), dtype=bool)
    censored[3] = True
    lower = np.full(len(y), -np.inf)
    lower[7] = 0.5 * float(np.median(y))
    for bounds in ({"censored": censored}, {"truncation": (lower, None)}):
        d = (
            a.scores(X, y, which=("crps",), sample_weight=weight, **bounds).crps.to_numpy()
            - b.scores(X, y, which=("crps",), sample_weight=weight, **bounds).crps.to_numpy()
        )[weight > 0]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = sg.compare(a, b, X, y, which="crps", sample_weight=weight, **bounds)
            method = a.compare(b, X, y, which="crps", sample_weight=weight, **bounds)
        assert result.score == "crps" and method.to_json() == result.to_json()
        magnitude = float(np.mean(np.abs(d)))
        assert result.overall["mean_diff"] == pytest.approx(
            float(np.mean(d)), rel=0, abs=64 * ROUNDOFF * magnitude
        )


@pytest.mark.parametrize("form", list(BOUND_FORMS))
def test_bound_dispatch_reads_bounds_as_scores_reads_them(body, form):
    """Each form of bounds is complete, bounded or refused on every route as
    ``SuperLSS.scores`` reads it. Complete rows take the CRPS silently, equal to the mean
    difference of ``scores``, and the ladder calls them unbounded; bounded rows are compared
    by the log score and refuse the CRPS; a malformed pair is refused in ``scores``' words;
    and bounds omitted on bounded fits still warn in ``compare`` and refuse the ladder."""
    fits, X, y = body
    a, b = fits["lognormal"], fits["gamma"]
    make, reading = BOUND_FORMS[form]
    bounds = make(len(y))
    ladder = lambda: sg.score_ladder({"a": a, "b": b}, X, y, **bounds)  # noqa: E731
    if reading == "refused":
        message = r"truncation must be a \(lower, upper\) pair; use None for an open side"
        for call in (
            lambda: a.scores(X, y, which=("log",), **bounds),
            lambda: sg.compare(a, b, X, y, **bounds),
            lambda: a.compare(b, X, y, **bounds),
            ladder,
        ):
            with pytest.raises(TypeError, match=message):
                call()
        return
    if reading == "omitted":
        with pytest.raises(ValueError, match="pass truncation= and censored= for these rows"):
            ladder()
        with pytest.warns(UserWarning, match="pass the rows' truncation= and censored="):
            sg.compare(a, b, X, y, which="crps")
        return

    def column(model, score):
        return model.scores(X, y, which=(score,), **bounds)[score].to_numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ladder().bounded is (reading == "bounded")
        if reading == "bounded":
            for call in (sg.compare, lambda *args, **kw: args[0].compare(*args[1:], **kw)):
                with pytest.raises(NotImplementedError, match="complete rows only"):
                    call(a, b, X, y, which="crps", **bounds)
            d = column(a, "log") - column(b, "log")
            result = sg.compare(a, b, X, y, **bounds)
            assert result.score == "log"
        else:
            d = column(a, "crps") - column(b, "crps")
            result = sg.compare(a, b, X, y, which="crps", **bounds)
            assert a.compare(b, X, y, which="crps", **bounds).to_json() == result.to_json()
            assert result.score == "crps"
    magnitude = float(np.mean(np.abs(d)))
    assert result.overall["mean_diff"] == pytest.approx(
        float(np.mean(d)), rel=0, abs=64 * ROUNDOFF * magnitude
    )
