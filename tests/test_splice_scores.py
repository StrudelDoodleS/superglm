"""A splice's proper scores, its paired comparison, residuals and actual over expected.

Acceptance rows 15 to 17 of the model-checking scope. The references are independent of the
closed form under test: a SciPy mixture of the same body and tail integrated by
``scipy.integrate.quad``, the gallery lesson 13c's quadrature over thresholds (ported here),
``predict_pdf``, ``predict_cdf`` and ``predict_survival``, and numbers the lessons printed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special, stats
from sklearn.model_selection import KFold

import superglm as sg
from superglm.distributional.splice_scores import splice_variance

U = 1.0e4


@pytest.fixture(autouse=True)
def _quiet_experimental():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sg.ExperimentalWarning)
        yield


def _amounts(rng: np.random.Generator, n: int, groups: np.ndarray) -> np.ndarray:
    level = np.where(groups == "a", 6.6, np.where(groups == "b", 7.0, 7.4))
    body = np.minimum(np.exp(level + rng.normal(0.0, 1.0, n)), U)
    tail = U + stats.genpareto.rvs(0.3, scale=4000.0, size=n, random_state=rng)
    return np.where(rng.random(n) < 0.06, tail, body)


@pytest.fixture(scope="module")
def flat_splice():
    """An intercept-only splice: one law for every row, so SciPy can write it down."""
    rng = np.random.default_rng(15)
    n = 3000
    y = _amounts(rng, n, np.full(n, "b"))
    X = pd.DataFrame({"g": np.zeros(n)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sg.Splice(sg.LogNormalLS(), threshold=U).fit(X, y), X, y


@pytest.fixture(scope="module")
def grouped_splice():
    """A splice whose body, tail and exceedance move with a three-level factor."""
    rng = np.random.default_rng(16)
    n = 4000
    g = rng.choice(["a", "b", "c"], n)
    y = _amounts(rng, n, g)
    X = pd.DataFrame({"g": g})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.Splice(sg.LogNormalLS(), threshold=U, terms=[sg.cat("g")]).fit(X, y)
    return model, X, y


def _scipy_mixture(splice, X):
    """The intercept-only splice's law built from SciPy pieces: CDF and density."""
    family, _, body, tail, q, mass, _ = splice._law(X.iloc[:1], None)
    mean, sigma = body[0]
    log_normal = stats.lognorm(sigma, scale=np.exp(np.log(mean) - 0.5 * sigma * sigma))
    pareto = stats.genpareto(tail[0, 1], scale=tail[0, 0])
    reach, below, above = log_normal.cdf(U), mass[0], q[0]

    def cdf(z):
        return np.where(
            z <= U, below * log_normal.cdf(z) / reach, below + above * pareto.cdf(z - U)
        )

    def pdf(z):
        return np.where(z <= U, below * log_normal.pdf(z) / reach, above * pareto.pdf(z - U))

    return cdf, pdf


def _quad_crps(cdf, y: float, threshold: float = 0.0) -> float:
    """``int_threshold^inf (F(z) - 1{y <= z})^2 dz`` by adaptive quadrature, split at y and U."""

    def integrand(z):
        return (float(cdf(z)) - (1.0 if y <= z else 0.0)) ** 2

    edges = sorted({threshold, *(e for e in (y, U) if e > threshold)})
    total = sum(
        integrate.quad(integrand, lo, hi, limit=400, epsabs=0.0, epsrel=1e-12)[0]
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    )
    return total + integrate.quad(integrand, edges[-1], np.inf, limit=400, epsrel=1e-12)[0]


def test_an_intercept_only_splice_scores_as_the_scipy_mixture_of_its_pieces(flat_splice):
    """Row 15: the log score is ``-log`` of the mixture's density and the CRPS and tail CRPS
    are the quadrature of its CDF, to the quadrature's ``1e-9`` of the score."""
    splice, X, _ = flat_splice
    cdf, pdf = _scipy_mixture(splice, X)
    y = np.array([35.0, 900.0, 5000.0, U, 1.5e4, 9.0e4])
    rows = X.iloc[: len(y)]
    table = splice.scores(rows, y, thresholds=(U, 3000.0))
    np.testing.assert_allclose(table["log"], -np.log(pdf(y)), rtol=1e-12)
    for column, threshold in (("crps", 0.0), ("twcrps_10000", U), ("twcrps_3000", 3000.0)):
        reference = [_quad_crps(cdf, value, threshold) for value in y]
        np.testing.assert_allclose(table[column], reference, rtol=1e-9, atol=0)


def _lesson_13c_quadrature(splice, X, y, per_decade: int):
    """Lesson 13c's rule: thresholds geometric from 1 to 1e9 with U a node, F linear between
    them, each claim's own step placed exactly (ported from the lesson's script)."""
    lower = np.geomspace(1.0, U, round(np.log10(U) * per_decade) + 1)
    upper = np.geomspace(U, 1e9, round(np.log10(1e9 / U) * per_decade) + 1)
    z = np.r_[lower[:-1], U, upper[1:]]
    n = len(y)
    frames = []
    for start in range(0, len(z), 2000):
        block = z[start : start + 2000]
        tiled = pd.concat([X] * len(block), ignore_index=True)
        frames.append(splice.predict_cdf(tiled, np.repeat(block, n)).reshape(len(block), n))
    F = np.vstack(frames)
    a, b = z[:-1, None], z[1:, None]
    fa, fb = F[:-1], F[1:]
    at = np.clip((y[None, :] - a) / (b - a), 0.0, 1.0)
    fy = fa + (fb - fa) * at
    left = (b - a) * at * (fa * fa + fa * fy + fy * fy) / 3.0
    gy, gb = 1.0 - fy, 1.0 - fb
    right = (b - a) * (1.0 - at) * (gy * gy + gy * gb + gb * gb) / 3.0
    return np.sum(left + right, axis=0)


def test_the_crps_is_lesson_13cs_quadrature_and_a_finer_node_count_agrees(grouped_splice):
    """Row 15: on a splice that moves with its inputs, each row's CRPS equals the lesson's
    quadrature at 1,600 thresholds a decade, whose own 4x finer grid agrees with it to 1e-6
    (the rule's error falls as the square of the spacing, so the finer grid's is about 16
    times smaller again); and the body integral at four times its nodes agrees to 1e-6."""
    splice, X, y = grouped_splice
    pick = np.r_[np.argsort(y)[[0, 1, 2000, 3998, 3999]], np.flatnonzero(X["g"] == "a")[:4]]
    rows, outcome = X.iloc[pick].reset_index(drop=True), y[pick]
    coarse = _lesson_13c_quadrature(splice, rows, outcome, 1600)
    fine = _lesson_13c_quadrature(splice, rows, outcome, 6400)
    np.testing.assert_allclose(fine, coarse, rtol=1e-6, atol=0)
    scores = splice.scores(rows, outcome, which=("crps",))["crps"].to_numpy()
    np.testing.assert_allclose(scores, fine, rtol=1e-7, atol=0)
    finer = splice.scores(rows, outcome, which=("crps",), n_nodes=48)["crps"].to_numpy()
    np.testing.assert_allclose(finer, scores, rtol=1e-6, atol=0)


def test_log_scores_read_the_density_and_censored_rows_their_survival(grouped_splice):
    """Row 15: a complete row's log score is ``-log predict_pdf``; a censored row's is
    ``-log predict_survival`` at its limit, and its CRPS is refused with what to do."""
    splice, X, y = grouped_splice
    censored = np.zeros(len(y), dtype=bool)
    censored[::50] = True
    table = splice.scores(X, y, which=("log",), censored=censored)
    np.testing.assert_allclose(
        table["log"][~censored], -np.log(splice.predict_pdf(X, y))[~censored], rtol=1e-12
    )
    np.testing.assert_allclose(
        table["log"][censored], -np.log(splice.predict_survival(X, y))[censored], rtol=1e-12
    )
    with pytest.raises(ValueError, match=r"80 rows are censored.*which=\('log',\)"):
        splice.scores(X, y, censored=censored)


def test_a_count_of_claims_multiplies_the_score_and_a_count_of_zero_leaves_the_row_out(
    grouped_splice,
):
    """Row 15: a row of count three holds three times its score, as SuperLSS.scores does."""
    splice, X, y = grouped_splice
    counts = np.ones(len(y))
    counts[:10], counts[10:20] = 3.0, 0.0
    single = splice.scores(X, y, thresholds=(U,))
    weighted = splice.scores(X, y, thresholds=(U,), sample_weight=counts)
    np.testing.assert_allclose(weighted.iloc[:10], 3.0 * single.iloc[:10], rtol=1e-15)
    assert weighted.iloc[10:20].isna().all().all()
    # the same rows' scores, read from a different set of retained rows
    np.testing.assert_allclose(weighted.iloc[20:], single.iloc[20:], rtol=64 * 2.0**-53, atol=0)


def test_compare_pairs_the_splices_crps_with_a_superlss_row_by_row(grouped_splice):
    """Row 16: ``compare(splice, lss, which="crps")`` is the paired mean of the two models'
    own per-row scores with its HC1 standard error, ``sqrt(n / (n - 1) sum (d - D)^2) / n``,
    worked here by hand."""
    splice, X, y = grouped_splice
    family = sg.LogNormalLS()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lss = sg.SuperLSS(family, family.mean(sg.cat("g")), family.scale()).fit(X, y)
    n = len(y)
    for which in ("crps", "log"):
        result = sg.compare(splice, lss, X, y, which=which)
        d = (
            splice.scores(X, y, which=(which,))[which].to_numpy()
            - lss.scores(X, y, which=(which,))[which].to_numpy()
        )
        se = np.sqrt(n / (n - 1) * np.sum((d - d.mean()) ** 2)) / n
        assert result.overall["mean_diff"] == pytest.approx(d.mean(), rel=1e-12, abs=0)
        assert result.overall["se"] == pytest.approx(se, rel=1e-10, abs=0)
        assert result.score == which and result.averaged == "per_row"
    method = splice.compare(lss, X, y, which="crps")
    assert method.overall == sg.compare(splice, lss, X, y, which="crps").overall


def test_compare_refuses_a_law_score_of_stored_means_in_words(grouped_splice):
    splice, X, y = grouped_splice
    with pytest.raises(ValueError, match="stored predictions carry only a mean"):
        sg.compare(splice, np.full(len(y), y.mean()), X, y, which="crps")


def test_cross_validating_a_splice_is_refused_with_what_to_do_instead(flat_splice):
    """Mutation check: without the refusal it stops with an ``AttributeError`` on ``_Config``."""
    _, X, y = flat_splice
    with pytest.raises(TypeError, match=r"does not support a Splice yet.*splice\.scores\(X, y\)"):
        sg.cross_validate(sg.Splice(sg.LogNormalLS(), threshold=U), X, y, cv=KFold(3))


def test_residuals_are_the_normal_quantile_of_the_cdf_and_censored_ones_lie_above(grouped_splice):
    """Row 17: ``residuals`` is ``Phi^-1(predict_cdf)``, read as ``-Phi^-1(predict_survival)``
    above the median, each side clipped at SuperLSS's ``1e-12``; a censored row's PIT is drawn
    above ``F(c)``, so its residual is never below the complete reading."""
    from superglm.distributional.residuals import _PROBABILITY_CEILING, _PROBABILITY_FLOOR

    splice, X, y = grouped_splice
    cdf, survival = splice.predict_cdf(X, y), splice.predict_survival(X, y)
    reference = np.where(
        cdf <= 0.5,
        stats.norm.ppf(np.maximum(cdf, _PROBABILITY_FLOOR)),
        stats.norm.isf(np.maximum(survival, 1.0 - _PROBABILITY_CEILING)),
    )
    np.testing.assert_allclose(splice.residuals(X, y), reference, rtol=1e-13, atol=1e-15)
    censored = np.zeros(len(y), dtype=bool)
    censored[::7] = True
    pit = splice.residuals(X, y, kind="pit", censored=censored)
    floor = splice.predict_cdf(X, y)
    assert np.all(pit[censored] >= floor[censored]) and np.all(pit[censored] <= 1.0)
    np.testing.assert_array_equal(pit[~censored], floor[~censored])
    assert np.any(pit[censored] > floor[censored])


def test_a_loss_far_in_the_tail_keeps_its_residual_from_the_survival(flat_splice):
    """Losses far past the threshold, whose ``F`` rounds to 1, keep the residual of their
    survival, SciPy's ``norm.isf`` of ``q`` times the generalized Pareto survival; a loss in
    the body keeps ``norm.ppf`` of its CDF. Each side is clipped at SuperLSS's ``1e-12``, so a
    loss past it (a body CDF that underflows at ``1e-300``, a tail survival below ``1e-12``)
    reads SuperLSS's residual there, about 7.03, not an infinity. A censored loss far in the
    tail draws its survival below ``S(c)``, so its residual is finite and not below the
    complete one. Mutation check: ``Phi^-1(F)`` read on every row gives ``inf`` past
    about ``u + 1e4 s`` and is off by 2.8e-3 at ``1e8``; no clip gives ``-inf`` and ``inf``."""
    from superglm.distributional.residuals import _PROBABILITY_CEILING, _PROBABILITY_FLOOR

    splice, X, _ = flat_splice
    y = np.array([1e-300, 1.0, 3000.0, 2.0e4, 1e6, 1e8, 1e10, 1e30, 1e300])
    rows = pd.DataFrame({"g": np.zeros(len(y))})
    _, _, body, tail, q, mass, _ = splice._law(rows.iloc[:1], None)
    mean, sigma = body[0]
    log_normal = stats.lognorm(sigma, scale=np.exp(np.log(mean) - 0.5 * sigma * sigma))
    pareto = stats.genpareto(tail[0, 1], scale=tail[0, 0])
    lower = mass[0] * log_normal.cdf(y) / log_normal.cdf(U)
    upper = q[0] * pareto.sf(y - U)
    residuals = splice.residuals(rows, y)
    body_rows, tail_rows = slice(1, 3), slice(3, 8)
    np.testing.assert_allclose(
        residuals[body_rows], stats.norm.ppf(lower[body_rows]), rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        residuals[tail_rows],
        stats.norm.isf(np.maximum(upper[tail_rows], 1.0 - _PROBABILITY_CEILING)),
        rtol=1e-12,
        atol=0,
    )
    # F sits within rounding of 1 there, so it cannot carry the survival's digits.
    assert np.all(1.0 - splice.predict_cdf(rows, y)[6:8] <= 4.0 * np.finfo(np.float64).eps)
    assert residuals[6] == -special.ndtri(1.0 - _PROBABILITY_CEILING)
    assert residuals[0] == special.ndtri(_PROBABILITY_FLOOR)
    assert residuals[-1] == -special.ndtri(1.0 - _PROBABILITY_CEILING)
    censored = np.zeros(len(y), dtype=bool)
    censored[6] = True
    drawn = splice.residuals(rows, y, censored=censored)
    assert np.isfinite(drawn[6]) and drawn[6] >= residuals[6]


def test_actual_over_expected_is_the_ratio_of_sums_with_the_laws_variance(
    flat_splice, grouped_splice
):
    """Row 17: each level's ratio is ``sum y / sum mu``; its standard error is the law's,
    whose variance is the SciPy mixture's to quadrature accuracy."""
    splice, X, y = grouped_splice
    table = splice.actual_expected(X, y, "g")
    mean = splice.predict(X)
    for i, level in enumerate(table.levels):
        inside = X["g"].to_numpy() == level
        assert table.ratio[i] == pytest.approx(y[inside].sum() / mean[inside].sum(), rel=1e-13)
    flat, Xf, _ = flat_splice
    cdf, pdf = _scipy_mixture(flat, Xf)
    first = integrate.quad(lambda z: z * pdf(z), 0, U, limit=400)[0]
    first += integrate.quad(lambda z: z * pdf(z), U, np.inf, limit=400)[0]
    second = integrate.quad(lambda z: z * z * pdf(z), 0, U, limit=400)[0]
    second += integrate.quad(lambda z: z * z * pdf(z), U, np.inf, limit=400)[0]
    variance = splice_variance(flat._law(Xf.iloc[:1], None), U)[0]
    assert variance == pytest.approx(second - first * first, rel=1e-8)


def test_a_body_far_above_the_threshold_reads_its_truncated_cdf_in_logs(flat_splice):
    """Offsets move two rows' log-normal body to a mean of 1e8 with a scale near 0.1, so its
    mass below the threshold 1e4 and its CDF at every amount below it underflow to 0; the
    third row keeps its fitted body. Below the threshold each row's law is ``m B(z) / B(u)``,
    which ``predict_cdf`` reads from log windows and SciPy's log CDF gives as
    ``m exp(log B(z) - log B(u))``: the law's CDF and ``crps_by_threshold``'s Brier curve
    are those, so its curve, area and gap are finite. Mutation check: dividing the two
    exponentiated probabilities returns NaN on the two rows and a NaN area."""
    from superglm.evaluation._law import row_law

    splice, X, _ = flat_splice
    rows = X.iloc[:3]
    fitted = splice._law(rows, None)[2]
    far = np.array([True, True, False])
    offsets = {
        "body.mean": pd.Series(np.where(far, np.log(1e8 / fitted[:, 0]), 0.0), index=rows.index),
        "body.scale": pd.Series(np.where(far, np.log(0.1 / fitted[:, 1]), 0.0), index=rows.index),
    }
    _, _, body, _, _, mass, _ = splice._law(rows, offsets)
    sigma = body[:, 1]
    log_normal = stats.lognorm(sigma, scale=np.exp(np.log(body[:, 0]) - 0.5 * sigma * sigma))
    assert np.all(np.exp(log_normal.logcdf(U))[far] == 0.0)
    y = np.array([5.0, 8.0, 1.2e4])
    z = np.array([0.0, 5.0, 3000.0, 9990.0])
    reference = mass * np.exp(log_normal.logcdf(z[:, None]) - log_normal.logcdf(U))
    law = row_law(splice, rows, y, offsets=offsets)
    adapter = np.array([law.cdf(level, np.arange(3)) for level in z])
    np.testing.assert_allclose(adapter, reference, rtol=1e-10, atol=0)
    np.testing.assert_allclose(adapter[3], splice.predict_cdf(rows, 9990.0, offsets=offsets))
    chart = sg.crps_by_threshold(splice, rows, y, offsets=offsets, thresholds=[*z, U, 2.0 * U])
    brier = np.mean((reference - (y[None, :] <= z[:, None])) ** 2, axis=1)
    np.testing.assert_allclose(chart.brier_a[: len(z)], brier, rtol=1e-10, atol=0)
    assert np.all(np.isfinite(chart.brier_a))
    assert np.isfinite(chart.totals["a"]["area"]) and np.isfinite(chart.totals["a"]["gap"])


def test_every_splice_score_checks_an_offsets_index_against_x_as_predict_does(flat_splice):
    """A replacement offset indexed ``[2, 1, 0]`` against rows ``[0, 1, 2]``: ``predict``
    refuses it, and so does every route that scores the splice's rows (``scores``,
    ``residuals``, ``actual_expected``, ``compare`` and ``crps_by_threshold``), in the same
    words, rather than apply it by position to the wrong rows. An aligned Series reads as its
    values, with a row of count zero left out after the check. Mutation check: converting the
    offsets to arrays before the check lets all five through."""
    splice, X, y = flat_splice
    rows, outcomes = X.iloc[:3], y[:3]
    values = np.array([0.5, 0.0, -0.5])
    reversed_rows = {"body.mean": pd.Series(values[::-1], index=[2, 1, 0])}
    routes = {
        "predict": lambda o: splice.predict(rows, offsets=o),
        "scores": lambda o: splice.scores(rows, outcomes, offsets=o),
        "residuals": lambda o: splice.residuals(rows, outcomes, offsets=o),
        "actual_expected": lambda o: splice.actual_expected(rows, outcomes, "g", offsets=o),
        "compare": lambda o: sg.compare(splice, splice, rows, outcomes, which="crps", offsets=o),
        "crps_by_threshold": lambda o: sg.crps_by_threshold(splice, rows, outcomes, offsets=o),
    }
    for route in routes.values():
        with pytest.raises(ValueError, match="index must match X on the original rows"):
            route(reversed_rows)
    aligned = {"body.mean": pd.Series(values, index=rows.index)}
    counts = np.array([1.0, 0.0, 2.0])
    table = splice.scores(rows, outcomes, sample_weight=counts, offsets=aligned)
    plain = splice.scores(rows, outcomes, sample_weight=counts, offsets={"body.mean": values})
    pd.testing.assert_frame_equal(table, plain)


def test_a_tail_a_row_never_reaches_adds_nothing_to_its_law(flat_splice):
    """Exceedance offsets of -800 give two rows ``q = 0``, with tail shapes of about 0.92 and
    the last float below 1, whose tail variance is infinite; +800 gives a fourth row a body
    mass of 0; the third keeps its fitted pieces. A tail of probability 0 is absent, so the
    first two rows' law is the body truncated at ``u``, and the fourth's is ``u`` plus the
    tail. Their variance, CRPS, mean excess and residual are those laws' by SciPy quadrature,
    ``actual_expected``'s ``ratio_se`` is finite on every row, and ``crps_by_threshold``'s
    CRPS and area are finite. Mutation check: ``q Var_G`` without asking whether ``q`` is 0
    gives the first two rows a NaN variance and ratio standard error, as the review found."""
    from superglm.distributional.splice_scores import splice_crps

    splice, X, _ = flat_splice
    rows = X.iloc[:4].reset_index(drop=True)
    offsets = {
        "exceedance": np.array([-800.0, -800.0, 0.0, 800.0]),
        "tail.shape": np.array([3.0, 800.0, 0.0, 0.0]),
    }
    law = splice._law(rows, offsets)
    _, _, body, tail, q, mass, valid = law
    assert valid.all() and q[0] == q[1] == mass[3] == 0.0
    assert 0.5 < tail[0, 1] < tail[1, 1] < 1.0
    y = np.array([3000.0, 3000.0, 3000.0, 2.0e4])
    sigma = body[:, 1]
    medians = np.exp(np.log(body[:, 0]) - 0.5 * sigma * sigma)
    pareto = stats.genpareto(tail[3, 1], scale=tail[3, 0])

    def cdf(i):
        if i == 3:
            return lambda z: pareto.cdf(z - U)
        body_law = stats.lognorm(sigma[i], scale=medians[i])
        return lambda z: min(body_law.cdf(z) / body_law.cdf(U), 1.0)

    variance = splice_variance(law, U)
    crps = splice_crps(law, U, y)
    excess = splice.predict_mean_excess(rows, 2000.0, offsets=offsets)
    for i in (0, 1):
        body_law = stats.lognorm(sigma[i], scale=medians[i])
        first, second = (
            integrate.quad(lambda z, m=m: z**m * body_law.pdf(z), 0, U, limit=400)[0]
            / body_law.cdf(U)
            for m in (1, 2)
        )
        assert variance[i] == pytest.approx(second - first * first, rel=1e-8, abs=0)
        survival = integrate.quad(lambda z, i=i: 1.0 - cdf(i)(z), 2000.0, U, limit=400)[0]
        assert excess[i] == pytest.approx(survival / (1.0 - cdf(i)(2000.0)), rel=1e-8, abs=0)
    assert variance[3] == pytest.approx(pareto.var(), rel=1e-8, abs=0)
    for i in (0, 1, 3):
        assert crps[i] == pytest.approx(_quad_crps(cdf(i), y[i]), rel=1e-9, abs=0)
    residuals = np.asarray(splice.residuals(rows, y, offsets=offsets))
    reference = [stats.norm.ppf(cdf(i)(y[i])) for i in (0, 1, 3)]
    np.testing.assert_allclose(residuals[[0, 1, 3]], reference, rtol=1e-9, atol=0)
    table = splice.actual_expected(rows, y, np.array(["a", "b", "c", "d"]), offsets=offsets)
    assert table.ratio_se.shape == (4,) and np.all(np.isfinite(table.ratio_se))
    chart = sg.crps_by_threshold(splice, rows, y, offsets=offsets)
    assert np.isfinite(chart.totals["a"]["crps"]) and np.isfinite(chart.totals["a"]["area"])


def test_a_censored_log_score_deep_in_a_body_with_no_tail_is_its_log_survival(flat_splice):
    """Offsets give four rows a log-normal body of mean 1 and scale near 0.1; an exceedance
    offset of -800 gives the first two ``q = 0``. A row censored at 1000, far in that body's
    upper tail and below the threshold, has ``P(Y > 1000)`` near ``exp(-2015)``, below the
    smallest float, but a finite log: ``scores`` and the law's log score are SciPy's
    ``-log(m P_B(c < Y <= u) / B(u) + q)``, formed in logs, there, at an ordinary censoring
    point, beside a tail of positive ``q``, and above the threshold. Mutation check: adding
    the body's and the tail's parts as probabilities gives the first row an infinite score."""
    from superglm.evaluation._law import row_law

    splice, X, _ = flat_splice
    rows = X.iloc[:4].reset_index(drop=True)
    fitted = splice._law(rows, None)[2]
    offsets = {
        "exceedance": np.array([-800.0, -800.0, 0.0, 0.0]),
        "body.mean": np.log(1.0 / fitted[:, 0]),
        "body.scale": np.log(0.1 / fitted[:, 1]),
    }
    _, _, body, tail, q, mass, _ = splice._law(rows, offsets)
    assert q[0] == q[1] == 0.0 and np.all(q[2:] > 0.0)
    c = np.array([1000.0, 1.2, 1000.0, 2.0e4])
    sigma, inside = body[:3, 1], c[:3]
    body_law = stats.lognorm(sigma, scale=np.exp(np.log(body[:3, 0]) - 0.5 * sigma * sigma))
    log_window = body_law.logsf(inside) + np.log1p(
        -np.exp(body_law.logsf(U) - body_law.logsf(inside))
    )
    with np.errstate(divide="ignore"):
        log_body = np.log(mass[:3]) + log_window - body_law.logcdf(U)
        reference = -np.logaddexp(log_body, np.log(q[:3]))
    above = stats.genpareto.logsf(c[3] - U, tail[3, 1], scale=tail[3, 0])
    reference = np.append(reference, -(np.log(q[3]) + above))
    assert 2000.0 < reference[0] < 2100.0
    censored = np.ones(4, dtype=bool)
    table = splice.scores(rows, c, which=("log",), censored=censored, offsets=offsets)
    law = row_law(splice, rows, c, offsets=offsets, censored=censored)
    for scores in (table["log"].to_numpy(), law.log_score()):
        np.testing.assert_allclose(scores, reference, rtol=64 * 2.0**-53, atol=0)


@pytest.fixture(scope="module")
def layer_splice():
    """An intercept-only Gamma layer splice for log-space survival regression checks."""
    rng = np.random.default_rng(91)
    n = 400
    y = _amounts(rng, n, np.full(n, "b"))
    X = pd.DataFrame({"g": np.zeros(n)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sg.Splice(sg.GammaLS(), threshold=U, method="layer").fit(X, y), X, y


def _shift_for_log_q(family, base_body: np.ndarray, u: float, target_log_q: float) -> float:
    """Bisect a log-mean offset so ``family.log_window_probability(u, inf) == target_log_q``."""
    lo, hi = -25.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        shifted = base_body.copy()
        shifted[:, 0] *= np.exp(mid)
        val = float(family.log_window_probability(np.array([u]), np.array([np.inf]), shifted)[0])
        if val < target_log_q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_layer_log_scores_keep_log_survival_when_q_underflows(layer_splice):
    """In a layer splice whose body survival at ``u`` underflows float64 (``q == 0``),
    complete tail log scores and censored log scores still read ``log q`` in log space."""
    from superglm.distributional.splice_law import SplicedFit
    from superglm.evaluation._law import row_law

    splice, X_fit, _ = layer_splice
    rows = X_fit.iloc[:4].reset_index(drop=True)
    offsets = {"body.mean": np.full(4, -8.0)}
    law = splice._law(rows, offsets)
    family, _, body, tail, q, _, valid = law
    assert valid.all() and np.all(q == 0.0)

    log_q = family.log_window_probability(np.full(4, U), np.full(4, np.inf), body)
    assert np.all(np.isfinite(log_q)) and np.all(log_q < -1000.0)

    # Complete tail log scores match -(log_q + log g(y - u)) against independent SciPy GPD logpdf.
    y_tail = np.array([U + 500.0, U + 2000.0, U + 1.0e4, U + 5.0e4])
    expected_complete = -(log_q + stats.genpareto.logpdf(y_tail - U, tail[:, 1], scale=tail[:, 0]))
    table = splice.scores(rows, y_tail, which=("log",), offsets=offsets)
    rl = row_law(splice, rows, y_tail, offsets=offsets)
    for got in (table["log"].to_numpy(), rl.log_score()):
        assert np.all(np.isfinite(got))
        np.testing.assert_allclose(got, expected_complete, rtol=1e-12, atol=0.0)

    # Censored log scores below, at, and above u match independent body/tail log survivals
    # and agree with SplicedLaw.log_window_probability.
    c = np.array([0.5 * U, U, 1.5 * U, 5.0 * U])
    censored = np.ones(4, dtype=bool)
    expected_censored = np.empty(4, dtype=np.float64)
    expected_censored[0] = -float(
        family.log_window_probability(np.array([c[0]]), np.array([np.inf]), body[:1])[0]
    )
    expected_censored[1:] = -(
        log_q[1:] + stats.genpareto.logsf(c[1:] - U, tail[1:, 1], scale=tail[1:, 0])
    )
    assert np.all(np.isfinite(expected_censored)) and np.all(expected_censored > 1000.0)
    reading = SplicedFit.of(splice)
    theta = reading.predict_eta(rows, offsets=offsets)
    law_win = -reading.family.log_window_probability(c, np.inf, theta)
    cens_table = splice.scores(rows, c, which=("log",), censored=censored, offsets=offsets)
    cens_rl = row_law(splice, rows, c, offsets=offsets, censored=censored)
    for got in (cens_table["log"].to_numpy(), cens_rl.log_score(), law_win):
        np.testing.assert_allclose(got, expected_censored, rtol=1e-12, atol=0.0)


def test_layer_predict_pdf_and_predict_layer_keep_log_q_when_q_underflows(layer_splice):
    """When ``q`` underflows to 0 in a layer splice, ``predict_pdf`` and ``predict_layer``
    keep representable tail densities and tail layer costs via ``log_q``."""
    splice, X_fit, _ = layer_splice
    row = X_fit.iloc[:1].reset_index(drop=True)
    family, _, base_body, base_tail, _, _, _ = splice._law(row, None)

    # Target log_q = -755 (q == 0.0 in float64) independently of fitted CV.
    mean_shift = _shift_for_log_q(family, base_body, U, -755.0)
    scale_shift = np.log(1e-12 / base_tail[0, 0])
    pdf_offsets = {"body.mean": np.array([mean_shift]), "tail.scale": np.array([scale_shift])}
    pdf_law = splice._law(row, pdf_offsets)
    assert pdf_law[4][0] == 0.0
    log_q_pdf = float(
        family.log_window_probability(np.array([U]), np.array([np.inf]), pdf_law[2])[0]
    )
    assert abs(log_q_pdf - (-755.0)) < 1e-6

    y_pdf = np.array([np.nextafter(U, np.inf)])
    log_g_pdf = float(
        stats.genpareto.logpdf(y_pdf - U, pdf_law[3][0, 1], scale=pdf_law[3][0, 0])[0]
    )
    expected_pdf = np.exp(log_q_pdf + log_g_pdf)
    assert expected_pdf > 0.0 and np.isfinite(expected_pdf)
    got_pdf = splice.predict_pdf(row, y_pdf, offsets=pdf_offsets)
    assert got_pdf[0] > 0.0
    np.testing.assert_allclose(
        got_pdf, [expected_pdf], rtol=1e-12, atol=8.0 * np.spacing(expected_pdf)
    )

    # predict_layer above u with log_q = -750, scale = limit = 1e308, shape = 0.5:
    # closed-form integral of (1 + 0.5 * t / s)^(-2) from 0 to s is s * (2/3), times exp(-750).
    mean_shift_layer = _shift_for_log_q(family, base_body, U, -750.0)
    layer_offsets = {
        "body.mean": np.array([mean_shift_layer]),
        "tail.scale": np.array([np.log(1e308 / base_tail[0, 0])]),
        "tail.shape": np.array([0.0 - np.log(base_tail[0, 1] / (1.0 - base_tail[0, 1]))]),
    }
    layer_law = splice._law(row, layer_offsets)
    assert layer_law[4][0] == 0.0
    scale_l, shape_l = layer_law[3][0]
    assert np.isclose(shape_l, 0.5, rtol=1e-12)
    # Exact layer cost for GPD(s, xi=0.5) on [0, L] is q * s / (1 - xi) * (1 - (1 + xi L / s)^((xi-1)/xi))
    # = exp(-750) * 2 * s * (1 - 1 / (1 + 0.5 * L / s)) = exp(-750) * (2/3) * 1e308 when L == s.
    expected_layer = np.exp(-750.0 + np.log(2.0 / 3.0) + np.log(scale_l))
    got_layer = splice.predict_layer(row, attachment=U, limit=scale_l, offsets=layer_offsets)
    assert got_layer[0] > 0.0 and np.isfinite(got_layer[0])
    np.testing.assert_allclose(got_layer, [expected_layer], rtol=1e-11, atol=0.0)


def test_book_excess_and_mean_excess_stay_finite_with_underflowed_rows(layer_splice):
    """Deep-tail rows below and above ``u`` keep finite mean excess and never poison
    ``_book_excess`` with ``0 / 0 = NaN``."""
    from superglm.distributional.splice import _log_survival_and_mean_excess
    from superglm.distributional.tail_checks import _book_excess

    splice, X_fit, _ = layer_splice
    rows = X_fit.iloc[:2].reset_index(drop=True)
    family, tail_family, base_body, base_tail, _, _, _ = splice._law(rows, None)

    # Mixed exponential bodies (Gamma cv=1, means 8 and 1) at u=1000, v=800:
    # row 1 has survival ~ exp(-800) == 0 in float64 while row 0 has survival ~ exp(-100).
    u_exp = 1000.0
    body_exp = np.array([[8.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    tail_exp = np.array([[50.0, 0.2], [50.0, 0.2]], dtype=np.float64)
    q_exp = np.exp(family.log_window_probability(np.full(2, u_exp), np.full(2, np.inf), body_exp))
    mass_exp = np.exp(family.log_window_probability(np.zeros(2), np.full(2, u_exp), body_exp))
    assert q_exp[0] > 0.0 and q_exp[1] == 0.0
    law_exp = (family, tail_family, body_exp, tail_exp, q_exp, mass_exp, np.array([True, True]))

    # Public predict_mean_excess on row 1 alone (where linear survival underflows below u)
    # via the splice's own below-threshold solver.
    offsets_deep = {
        "body.mean": np.array([np.log(1.0 / base_body[0, 0])]),
        "body.scale": np.array([np.log(1.0 / base_body[0, 1])]),
    }
    got_me = splice.predict_mean_excess(rows.iloc[:1], 800.0, offsets=offsets_deep)
    assert np.isfinite(got_me[0]) and got_me[0] == pytest.approx(1.0, rel=1e-6)

    # Mixed-row _book_excess below u must stay ~8.0 (row 1 must not poison with 0 / 0 = NaN).
    above_b, mean_b = _book_excess(
        u_exp, np.array([800.0]), law_exp, np.ones(2, dtype=np.float64), method="layer"
    )
    assert np.isfinite(mean_b[0]) and mean_b[0] == pytest.approx(8.0, rel=1e-6)
    assert above_b[0] > 0.0

    # Layer _log_survival_and_mean_excess and _book_excess above u when q == 0 on every row.
    rows4 = X_fit.iloc[:4].reset_index(drop=True)
    offsets4 = {"body.mean": np.full(4, -8.0)}
    law4 = splice._law(rows4, offsets4)
    _, _, body4, tail4, q4, _, _ = law4
    assert np.all(q4 == 0.0)
    log_q4 = family.log_window_probability(np.full(4, U), np.full(4, np.inf), body4)
    log_surv, excess = _log_survival_and_mean_excess(U, np.full(4, 1.5 * U), law4, method="layer")
    expected_log_surv = log_q4 + stats.genpareto.logsf(0.5 * U, tail4[:, 1], scale=tail4[:, 0])
    np.testing.assert_allclose(log_surv, expected_log_surv, rtol=1e-12, atol=0.0)
    expected_excess = (tail4[:, 0] + tail4[:, 1] * (0.5 * U)) / (1.0 - tail4[:, 1])
    np.testing.assert_allclose(excess, expected_excess, rtol=1e-12, atol=0.0)

    grid = np.array([U, 1.5 * U, 3.0 * U])
    above, book_mean = _book_excess(U, grid, law4, np.ones(4, dtype=np.float64), method="layer")
    assert np.all(above == 0.0) and np.all(np.isfinite(book_mean))
    ref_book = (tail4[0, 0] + tail4[0, 1] * (grid - U)) / (1.0 - tail4[0, 1])
    np.testing.assert_allclose(book_mean, ref_book, rtol=1e-12, atol=0.0)


def test_gpd_log_survival_crps_and_tail_windows_across_extreme_scales(flat_splice):
    """Range-safe ``_gpd_log_survival`` and ``_log_excess_window`` keep CRPS and log windows
    finite on extreme scales, reject invalid tail parameters, and propagate ``NaN`` ends."""
    from superglm.distributional.splice_law import SplicedFit
    from superglm.distributional.splice_scores import _gpd_log_survival, _tail_term, splice_crps

    # Overflowed t / scale with moderate shape: finite log survival and finite CRPS.
    t_big = np.array([1e305])
    scale_small = np.array([1e-4])
    shape_mod = np.array([0.25])
    log_s = _gpd_log_survival(t_big, scale_small, shape_mod)
    expected_log_s = -(np.log(0.25) + np.log(1e305) - np.log(1e-4)) / 0.25
    np.testing.assert_allclose(log_s, [expected_log_s], rtol=1e-13, atol=0.0)

    crps_tail = _tail_term(t_big, np.array([0.2]), scale_small, shape_mod)
    assert np.all(np.isfinite(crps_tail))
    np.testing.assert_allclose(crps_tail, t_big, rtol=1e-13, atol=0.0)

    # Overflowed t / scale with tiny shape where xi * t / s = 1e4 is still O(1): finite log S.
    log_s_mid = _gpd_log_survival(t_big, scale_small, np.array([1e-305]))
    np.testing.assert_allclose(log_s_mid, [-np.log1p(1e4) / 1e-305], rtol=1e-12, atol=0.0)

    # Overflowed t / scale with xi == 0 gives -inf (never NaN) and finite _tail_term.
    assert np.array_equal(_gpd_log_survival(t_big, scale_small, np.array([0.0])), [-np.inf])
    np.testing.assert_allclose(
        _tail_term(t_big, np.array([0.2]), scale_small, np.array([0.0])),
        t_big,
        rtol=1e-13,
        atol=0.0,
    )

    # Boundary t == 0, t == inf, and invalid domain inputs (scale <= 0 or t < 0 -> NaN).
    assert np.array_equal(_gpd_log_survival(np.array([0.0]), scale_small, shape_mod), [0.0])
    assert np.array_equal(_gpd_log_survival(np.array([np.inf]), scale_small, shape_mod), [-np.inf])
    assert np.isnan(_gpd_log_survival(np.array([1.0]), np.array([-10.0]), shape_mod)[0])
    assert np.isnan(_gpd_log_survival(np.array([-1.0]), scale_small, shape_mod)[0])

    # End-to-end splice_crps (plain and threshold >= u) and SplicedLaw.log_window_probability.
    splice, X, _ = flat_splice
    rows = X.iloc[:1].reset_index(drop=True)
    family, tail_family, body, _, q, mass, valid = splice._law(rows, None)
    law = (family, tail_family, body, np.array([[1e-4, 0.25]]), q, mass, valid)
    y_huge = np.array([U + 1e305])
    np.testing.assert_allclose(splice_crps(law, U, y_huge), [1e305], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(
        splice_crps(law, U, y_huge, threshold=U + 1e304), [9e304], rtol=1e-12, atol=0.0
    )

    reading = SplicedFit.of(splice)
    theta = reading.predict_eta(rows).copy()
    theta[0, 2], theta[0, 3] = 1e-4, 0.25
    got_win = reading.family.log_window_probability(U + 1e305, np.inf, theta)
    np.testing.assert_allclose(
        got_win, [np.log(theta[0, 4]) + expected_log_s], rtol=1e-13, atol=0.0
    )

    # Narrow positive tail window whose width / scale is subnormal or underflows to 0 keeps
    # full log-mass precision (both subnormal d at U=1e4 and exact zero d at width=eps).
    from superglm.distributional.splice_scores import _log_excess_window

    theta_wide = theta.copy()
    theta_wide[0, 2], theta_wide[0, 3], theta_wide[0, 4], theta_wide[0, 5] = 1e308, 0.25, 0.5, 0.5
    hi_narrow = np.nextafter(U, np.inf)
    got_narrow = reading.family.log_window_probability(U, hi_narrow, theta_wide)
    expected_narrow = np.log(0.5) + np.log(hi_narrow - U) - np.log(1e308)
    np.testing.assert_allclose(got_narrow, [expected_narrow], rtol=1e-13, atol=0.0)

    eps_width = np.array([np.nextafter(1.0, np.inf) - 1.0])
    got_zero_d = np.log(0.5) + _log_excess_window(
        np.array([0.0]), eps_width, np.array([[1e308, 0.25]])
    )
    expected_zero_d = np.log(0.5) + np.log(eps_width[0]) - np.log(1e308)
    np.testing.assert_allclose(got_zero_d, [expected_zero_d], rtol=1e-13, atol=0.0)

    # NaN window ends propagate NaN rather than -inf.
    assert np.isnan(reading.family.log_window_probability(np.nan, np.inf, theta)[0])
    assert np.isnan(reading.family.log_window_probability(U, np.nan, theta)[0])

    # Invalid tail scale (<= 0) is still rejected by GeneralizedParetoLSS validation.
    theta_bad = theta.copy()
    theta_bad[0, 2] = -1.0
    with pytest.raises(ValueError):
        reading.family.log_window_probability(U + 1.0, np.inf, theta_bad)


# --------------------------------------------------------------------------- #
# The lessons' own numbers (slow: the gallery book's fits)
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def gallery():
    from . import _gallery_book as book

    _, train = book.book(book.SEED)
    _, held = book.book(book.SEED + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = {
            "A": book.severity_lss(train, spread_by_age=True),
            "S": book.splice(train, age=True),
            "S_noage": book.splice(train, age=False),
        }
    return fits, held


@pytest.mark.slow
def test_the_splice_beats_the_log_normal_by_lesson_13cs_crps(gallery):
    """Row 16: lesson 13c's paired CRPS, splice minus log-normal, -2.9990 (t = -4.081), and
    its tail CRPS above 25k, -0.8853 (t = -3.019), from its seed. The lesson's quadrature
    moved each model's mean CRPS by up to 4e-4 between its grid and the 4x grid, so the
    difference is held to 1e-3 of it and t to 0.005."""
    from . import _gallery_book as book

    fits, held = gallery
    X, y = held[["driver_age", "vehicle_power"]], held["amount"].to_numpy()
    assert len(y) == 8846
    crps = sg.compare(fits["S"], fits["A"], X, y, which="crps").overall
    assert crps["mean_diff"] == pytest.approx(-2.9990, abs=1e-3)
    assert crps["t"] == pytest.approx(-4.081, abs=5e-3)
    tail = f"twcrps_{book.U:g}"
    s = fits["S"].scores(X, y, which=("crps",), thresholds=(book.U,))
    a = fits["A"].scores(X[["driver_age"]], y, which=("crps",), thresholds=(book.U,))
    d = (s[tail] - a[tail]).to_numpy()
    assert d.mean() == pytest.approx(-0.8853, abs=1e-3)
    assert d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) == pytest.approx(-3.019, abs=5e-3)
    assert s["crps"].mean() == pytest.approx(1750.0019, abs=1e-3)


@pytest.mark.slow
def test_severity_by_age_finds_the_missing_factor_the_pure_premium_chart_misses(gallery):
    """Row 17: lessons 16 and 17. Without driver age, the 18-21 band's actual over expected
    claim size has its 95% interval above 1 (lesson 17: 1.365); with age it holds 1. Control:
    the pure-premium CORP of the same severity on the 120,000-policy held-out book flags no
    step of its whole-graph band (lesson 16: MCB 0.379 against its luck 0.497). Frequency is
    the book's true rate here, so the control reads the severity alone; its MCB then sits at
    its luck line (0.437 against 0.436) rather than under it, and no step leaves the band."""
    from . import _gallery_book as book

    fits, held = gallery
    X, y = held[["driver_age", "vehicle_power"]], held["amount"].to_numpy()
    bands = pd.cut(
        held["driver_age"], [18, 21, 24, 27, 30, 35, 40, 50, 60, 70, 85.01], right=False
    ).astype(str)
    without = fits["S_noage"].actual_expected(X, y, bands.to_numpy(), name="age band")
    young = without.levels.index("[18.0, 21.0)")
    assert without.ratio[young] == pytest.approx(1.365, abs=5e-3)
    assert without.ratio[young] - 1.96 * without.ratio_se[young] > 1.0
    with_age = fits["S"].actual_expected(X, y, bands.to_numpy(), name="age band")
    assert abs(with_age.ratio[young] - 1.0) < 1.96 * with_age.ratio_se[young]

    policies, claims = book.book(book.SEED + 1)
    exposure = policies["exposure"].to_numpy()
    rate = np.exp(
        book.log_rate(policies["driver_age"], policies["vehicle_power"], policies["region"])
    )
    frame = policies[["driver_age", "vehicle_power"]]
    severity = fits["S_noage"]
    premium = rate * severity.predict(frame)
    cost = np.bincount(claims["policy"], weights=claims["amount"], minlength=len(policies))

    def redraw(rng):
        counts = rng.poisson(rate * exposure)
        index = np.repeat(np.arange(len(counts)), counts)
        amounts = severity.predict_quantile(frame.iloc[index], rng.random(len(index)))
        return np.bincount(index, weights=amounts, minlength=len(counts)) / exposure

    chart = sg.mean_reliability(
        premium, None, cost / exposure, sample_weight=exposure, sampler=redraw, score=1.5
    )
    assert chart.outside == 0


def _count_body_windows(model, X, monkeypatch) -> list[int]:
    """The rows of each read of the body's window from 0 to the threshold, as calls record."""
    body_type = type(model._law(X.iloc[:1], None)[0])
    original = body_type.log_window_probability
    reads: list[int] = []

    def counted(self, lower, upper, theta, *args, **kwargs):
        if np.all(np.asarray(lower) == 0.0) and np.all(np.asarray(upper) == U):
            reads.append(len(theta))
        return original(self, lower, upper, theta, *args, **kwargs)

    monkeypatch.setattr(body_type, "log_window_probability", counted)
    return reads


def test_redraws_read_the_bodys_mass_below_the_threshold_once(grouped_splice, monkeypatch):
    """A redraw asks one law at new probabilities, so the body's window from 0 to the threshold
    is read for the rows once, whatever the number of redraws, and the band at any number of
    workers is the same."""
    from superglm._parallel import parallel_config

    model, X, y = grouped_splice
    reads = _count_body_windows(model, X, monkeypatch)
    sg.mean_reliability(model, X, y, n_redraws=19)
    few = len(reads)
    reads.clear()
    charts = []
    for workers in (1, 4):
        with parallel_config(n_jobs=workers):
            charts.append(sg.mean_reliability(model, X, y, n_redraws=39))
    assert len(reads) == 2 * few
    assert np.array_equal(charts[0].lower, charts[1].lower)
    assert np.array_equal(charts[0].upper, charts[1].upper)
    assert charts[0].mcb_luck == charts[1].mcb_luck


def test_a_variance_the_tail_makes_infinite_reads_no_body_quadrature(flat_splice, monkeypatch):
    """Where the tail has a chance and a shape of 1/2 or more, the variance is infinite whatever
    the body's, so the body's quantile quadrature reads only the other rows."""
    model, X, _ = flat_splice
    family, tail_family, body, tail, q, mass, valid = model._law(X.iloc[:4], None)
    heavy = tail.copy()
    heavy[:2, 1] = 0.7
    assert np.all(q > 0.0)
    rows: list[int] = []
    original = type(family).quantile_from_log_probability

    def counted(self, log_p, theta, upper):
        rows.append(len(theta))
        return original(self, log_p, theta, upper)

    monkeypatch.setattr(type(family), "quantile_from_log_probability", counted)
    variance = splice_variance((family, tail_family, body, heavy, q, mass, valid), U)
    assert np.isinf(variance[:2]).all() and np.isfinite(variance[2:]).all()
    assert rows and set(rows) == {2}
