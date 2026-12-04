"""The tail checks of a splice: shape likelihood, mean excess, tail Q-Q and chance above.

References are independent of the code under test: SciPy's generalized Pareto likelihood
maximised and profiled in the test; each row's survival rebuilt from its pieces' parameters with
SciPy and integrated by quadrature; SciPy's Beta quantiles and tails for the Q-Q band; and the
bands' redraws rebuilt in the test through the public ``predict_quantile`` and
``predict_survival``, with the library's own envelope and posterior draws, which have tests of
their own.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, stats

import superglm as sg
from superglm import GammaLS, Splice, cat
from superglm.distributional.posterior import posterior_draws, posterior_parameters
from superglm.evaluation.reliability import directional_envelope

U = 2.0**-53
THRESHOLD = 8000.0
LEVELS = ["a", "b", "c"]
#: Uniforms the redraws read stay this far inside (0, 1), as the library's samplers keep them.
MARGIN = 1e-12


@pytest.fixture(autouse=True)
def _label_already_shown(monkeypatch):
    monkeypatch.setattr("superglm._experimental._announced", True)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _book(n=4000, seed=20261204):
    """A gamma body truncated at the threshold, a generalized Pareto excess above it (shape
    0.25), and a chance above, body mean and tail scale that move with one input of 3 levels."""
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 3, n)
    above = rng.uniform(size=n) < np.array([0.06, 0.10, 0.15])[g]
    scale = 2000.0 * np.array([1.0, 1.3, 1.7])[g]
    excess = scale * np.expm1(-0.25 * np.log(rng.uniform(size=n))) / 0.25
    mean = 1500.0 * np.array([1.0, 1.2, 1.4])[g]
    shape = 1.0 / 0.8**2
    law = stats.gamma(shape, scale=mean / shape)
    body = law.ppf(rng.uniform(size=n) * law.cdf(THRESHOLD))
    X = pd.DataFrame({"g": pd.Categorical(np.asarray(LEVELS)[g], categories=LEVELS)})
    return X, np.where(above, THRESHOLD + excess, body)


@pytest.fixture(scope="module")
def book():
    return _book()


@pytest.fixture(scope="module", params=["split", "layer"])
def splice(request, book):
    X, y = book
    model = Splice(GammaLS(), threshold=THRESHOLD, terms=[cat("g")], method=request.param)
    return _quiet(model.fit, X, y)


def _clean(payload) -> dict:
    """The payload's JSON, which must hold no NaN or infinity."""
    return json.loads(json.dumps(payload.to_json(), allow_nan=False))


@pytest.mark.parametrize(
    "name", ["shape_likelihood", "splice_mean_excess", "tail_qq", "chance_above"]
)
def test_each_entry_point_warns_on_its_first_call(name, book, monkeypatch):
    X, y = book
    model = _quiet(Splice(GammaLS(), threshold=THRESHOLD, terms=[cat("g")]).fit, X, y)
    calls = {
        "shape_likelihood": lambda: sg.shape_likelihood(y, THRESHOLD),
        "splice_mean_excess": lambda: sg.splice_mean_excess(model, X, y, redraws=19),
        "tail_qq": lambda: sg.tail_qq(model, X, y),
        "chance_above": lambda: sg.chance_above(model, X, y, redraws=19),
    }
    monkeypatch.setattr("superglm._experimental._announced", False)
    with pytest.warns(sg.ExperimentalWarning, match=rf"^{name} is experimental"):
        calls[name]()


# --------------------------------------------------------------------------- #
# Shape likelihood
# --------------------------------------------------------------------------- #


def _excesses(seed=3, n=500, shape=0.3, sigma=1000.0):
    rng = np.random.default_rng(seed)
    excess = sigma * np.expm1(-shape * np.log(rng.uniform(size=n))) / shape
    body = rng.uniform(1.0, 5000.0, 2 * n)
    return np.concatenate([5000.0 + excess, body])


def _scipy_profile(excess, level):
    """SciPy's maximum likelihood shape and its profile interval, profiling the log scale."""

    def negative(xi, log_scale):
        return -float(np.sum(stats.genpareto.logpdf(excess, xi, scale=math.exp(log_scale))))

    c, _, s = stats.genpareto.fit(excess, floc=0.0)
    best = optimize.minimize(
        lambda p: negative(*p),
        [c, math.log(s)],
        method="Nelder-Mead",
        options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000},
    )
    l_max = -best.fun

    def deviance(xi):
        fit = optimize.minimize_scalar(
            lambda ls: negative(xi, ls), bracket=(best.x[1] - 0.5, best.x[1] + 0.5), tol=1e-12
        )
        return 2.0 * (l_max + fit.fun)

    cut = stats.chi2.ppf(level, 1)
    xi = best.x[0]
    lower = optimize.brentq(lambda t: deviance(t) - cut, 1e-6, xi, xtol=1e-14)
    upper = optimize.brentq(lambda t: deviance(t) - cut, xi, 0.999, xtol=1e-14)
    return xi, math.exp(best.x[1]), l_max, (lower, upper)


@pytest.mark.parametrize("level", [0.95, 0.8])
def test_the_shape_profile_and_its_interval_are_scipys_likelihood(level):
    y = _excesses()
    result = sg.shape_likelihood(y, 5000.0, level=level)
    xi, sigma, l_max, interval = _scipy_profile(y[y > 5000.0] - 5000.0, level)
    assert result.n_above == 500
    assert result.shape == pytest.approx(xi, rel=1e-6, abs=0)
    assert result.scale == pytest.approx(sigma, rel=1e-6, abs=0)
    assert result.log_likelihood == pytest.approx(l_max, rel=1e-12, abs=0)
    assert result.interval == pytest.approx(interval, rel=1e-7, abs=0)
    assert result.interval_at_wall == (False, False)
    assert result.at_wall is None
    assert result.cut == pytest.approx(stats.chi2.ppf(level, 1), rel=4 * U, abs=0)
    _clean(result)


def test_the_surface_is_the_deviance_of_scipys_density_and_frames_the_largest_contour():
    y = _excesses()
    result = sg.shape_likelihood(y, 5000.0, points=9, scale_points=7)
    excess = y[y > 5000.0] - 5000.0
    for j in (0, 3, 6):
        for i in (0, 4, 8):
            reference = -np.sum(
                stats.genpareto.logpdf(
                    excess, result.surface_shape[i], scale=result.surface_scale[j]
                )
            )
            expected = 2.0 * (result.log_likelihood + reference)
            assert result.surface[j, i] == pytest.approx(expected, rel=1e-10, abs=1e-9)
    outer = result.contours[-1][1]
    assert [level for level, _ in result.contours] == [0.68, 0.95, 0.99]
    assert outer == pytest.approx(stats.chi2.ppf(0.99, 2), rel=4 * U, abs=0)
    # Every edge of the frame lies outside the 99% contour: the frame holds it whole.
    edges = np.concatenate(
        [result.surface[0], result.surface[-1], result.surface[:, 0], result.surface[:, -1]]
    )
    assert np.all(edges > outer)
    assert result.profile["deviance"].min() >= 0.0


def test_counts_read_as_repeated_values():
    y = _excesses(n=200)
    counts = np.where(np.arange(len(y)) % 3 == 0, 2, 1)
    weighted = sg.shape_likelihood(y, 5000.0, sample_weight=counts)
    repeated = sg.shape_likelihood(np.repeat(y, counts), 5000.0)
    assert weighted.to_json() == repeated.to_json()


def test_a_shape_below_the_lower_wall_is_held_there_and_says_so():
    y = _excesses(shape=-0.2)
    result = sg.shape_likelihood(y, 5000.0)
    assert result.shape == 0.0
    assert result.at_wall == "lower"
    assert result.interval[0] == 0.0
    assert result.interval_at_wall == (True, False)
    excess = y[y > 5000.0] - 5000.0
    # At the wall the law is the exponential, whose scale is the mean excess.
    assert result.scale == pytest.approx(excess.mean(), rel=1e-12, abs=0)


def test_the_wald_band_is_threshold_stabilitys_fit_at_the_threshold():
    y = _excesses()
    result = sg.shape_likelihood(y, 5000.0)
    row = sg.threshold_stability(None, y, [5000.0]).table.iloc[0]
    # The same fit of the same values, read once as counts and once row by row.
    for key, column in (("shape", "shape"), ("lower", "shape_lower"), ("upper", "shape_upper")):
        assert result.wald[key] == pytest.approx(row[column], rel=1e-9, abs=0)
    assert result.wald["shape"] == pytest.approx(result.shape, rel=1e-5, abs=0)


def test_shape_likelihood_refuses_too_few_values_above():
    with pytest.raises(ValueError, match="needs 20 or more values above"):
        sg.shape_likelihood(_excesses(n=10), 5000.0)


# --------------------------------------------------------------------------- #
# Mean excess of a splice
# --------------------------------------------------------------------------- #


def _piece_laws(splice, rows):
    """Each row's survival function rebuilt from its pieces' parameters with SciPy."""
    u = splice.threshold
    q = splice.predict_survival(rows, u)
    mean, cv = splice.body_.predict_parameters(rows).to_numpy().T
    k = 1.0 / cv**2
    body = stats.gamma(k, scale=mean / k)
    sigma, xi = splice.tail_.predict_parameters(rows).to_numpy().T
    tail = stats.genpareto(xi, scale=sigma)

    def survival(t):
        if t < u:
            return (1.0 - q) * (body.cdf(u) - body.cdf(t)) / body.cdf(u) + q
        return q * tail.sf(t - u)

    def integral(v):
        """``int_v^inf S(t) dt`` per row: quadrature below the threshold, the tail above it."""
        if v >= u:
            return q * integrate.quad_vec(tail.sf, v - u, np.inf, epsrel=1e-12)[0]
        part = integrate.quad_vec(survival, v, u, epsrel=1e-12, epsabs=0)[0]
        return part + q * tail.mean()

    return survival, integral


def test_the_splices_curve_integrates_each_rows_survival(book, splice):
    X, y = book
    grid = np.array([500.0, 2500.0, 6000.0, 7990.0, THRESHOLD, 11000.0, 20000.0])
    result = sg.splice_mean_excess(splice, X, y, thresholds=grid, min_above=20, redraws=19)
    rows = pd.DataFrame({"g": pd.Categorical(LEVELS, categories=LEVELS)})
    n = X["g"].value_counts().reindex(LEVELS).to_numpy()
    survival, integral = _piece_laws(splice, rows)
    expected = [n @ integral(v) / (n @ survival(v)) for v in grid]
    assert result.table["threshold"].tolist() == grid.tolist()
    assert result.table["splice"].to_numpy() == pytest.approx(expected, rel=1e-9, abs=0)
    above = [n @ survival(v) for v in grid]
    assert result.table["expected_above"].to_numpy() == pytest.approx(above, rel=1e-9, abs=0)


def test_the_band_is_the_envelope_of_redraws_through_the_splices_quantile(book, splice):
    X, y = book
    result = sg.splice_mean_excess(splice, X, y, redraws=39, seed=11)
    grid = result.table["threshold"].to_numpy()
    rng = np.random.default_rng(11)
    curves = []
    for _ in range(39):
        drawn = splice.predict_quantile(X, rng.uniform(MARGIN, 1.0 - MARGIN, len(X)))
        curves.append([np.mean(drawn[drawn > v] - v) for v in grid])
    observed = result.figure.table["mean_excess"].to_numpy()
    lower, upper, scale = directional_envelope(np.asarray(curves), 0.05, observed=observed)
    assert result.band_points == len(grid)
    assert result.table["band_lower"].to_numpy() == pytest.approx(lower, rel=1e-9, abs=0)
    assert result.table["band_upper"].to_numpy() == pytest.approx(upper, rel=1e-9, abs=0)
    assert result.band_scale == pytest.approx(scale, rel=1e-9, abs=0)
    assert result.outside == int(np.sum((observed < lower) | (observed > upper)))
    assert result.figure.line is not None and result.figure.line.threshold == THRESHOLD
    _clean(result)


def test_values_above_far_beyond_the_splice_leave_the_band(book, splice):
    X, y = book
    stretched = np.where(y > THRESHOLD, THRESHOLD + 4.0 * (y - THRESHOLD), y)
    result = sg.splice_mean_excess(splice, X, stretched, redraws=19)
    first_above = result.table.index[result.table["threshold"] > THRESHOLD][:5]
    assert result.flagged
    assert result.table.loc[first_above, "outside"].all()


def test_counts_read_as_repeated_rows(book, splice):
    X, y = book
    counts = np.where(np.arange(len(y)) % 5 == 0, 2, 1)
    weighted = sg.splice_mean_excess(splice, X, y, sample_weight=counts, redraws=19)
    index = np.repeat(np.arange(len(y)), counts)
    repeated = sg.splice_mean_excess(
        splice, X.iloc[index].reset_index(drop=True), y[index], redraws=19
    )
    # A count multiplies a row's survival where repeated rows add it: the sums agree to rounding.
    for column in ("splice", "expected_above"):
        assert weighted.table[column].to_numpy() == pytest.approx(
            repeated.table[column].to_numpy(), rel=64 * U, abs=0
        )
    exact = ["threshold", "band_lower", "band_upper", "outside"]
    assert weighted.table[exact].equals(repeated.table[exact])
    assert weighted.figure.to_json() == repeated.figure.to_json()
    assert weighted.band_scale == repeated.band_scale


# --------------------------------------------------------------------------- #
# Tail Q-Q plot
# --------------------------------------------------------------------------- #


def _tail_values(splice, X, y):
    """Each value above the threshold on its row's tail scale, by SciPy, sorted."""
    above = y > splice.threshold
    sigma, xi = splice.tail_.predict_parameters(X.loc[above]).to_numpy().T
    excess = y[above] - splice.threshold
    return np.sort(-stats.genpareto.logsf(excess, xi, scale=sigma))


def _beta_levels(e):
    n = len(e)
    i = np.arange(1, n + 1)
    p = -np.expm1(-e)
    return 2.0 * np.minimum(stats.beta.cdf(p, i, n + 1 - i), stats.beta.sf(p, i, n + 1 - i))


def test_the_tail_scale_and_the_band_are_scipys(book, splice):
    X, y = book
    result = sg.tail_qq(splice, X, y, max_points=10_000)
    e = _tail_values(splice, X, y)
    n = len(e)
    i = np.arange(1, n + 1)
    eta = sg.equal_local_levels_band(n, alpha=0.05).local_level
    assert result.n == n and result.index.tolist() == list(range(n))
    assert result.level_source == "known" and result.local_level == eta
    assert result.observed == pytest.approx(e, rel=1e-12, abs=0)
    assert result.theoretical == pytest.approx(
        -np.log1p(-stats.beta.median(i, n + 1 - i)), rel=1e-9, abs=0
    )
    lower = -np.log1p(-stats.beta.ppf(eta / 2.0, i, n + 1 - i))
    upper = -np.log(stats.beta.ppf(eta / 2.0, n + 1 - i, i))
    assert result.band_lower == pytest.approx(lower, rel=1e-9, abs=0)
    assert result.band_upper == pytest.approx(upper, rel=1e-9, abs=0)
    assert result.outside == int(np.sum(_beta_levels(e) < eta))
    _clean(result)


def test_values_beyond_their_tail_are_outside_exactly_where_their_beta_tail_is_below_the_level(
    book, splice
):
    X, y = book
    stretched = np.where(y > THRESHOLD, THRESHOLD + 5.0 * (y - THRESHOLD), y)
    result = sg.tail_qq(splice, X, stretched, max_points=50)
    e = _tail_values(splice, X, stretched)
    outside = _beta_levels(e) < result.local_level
    assert result.flagged and result.outside == int(outside.sum())
    assert result.shown_outside.tolist() == outside[result.index].tolist()
    # Outside points are sent evenly by rank, up to max_points of them.
    assert result.shown_outside.sum() >= min(int(outside.sum()), 50)


def test_on_held_out_rows_the_level_is_barnards_over_posterior_replicates(book, splice):
    X, y = book
    held_X, held_y = _book(n=1500, seed=99)
    result = sg.tail_qq(splice, held_X, held_y, parameter_uncertainty=True, redraws=39, seed=7)
    above = held_y > THRESHOLD
    rows = held_X.loc[above].reset_index(drop=True)
    excess = held_y[above] - THRESHOLD
    fitted = splice.tail_._require_fitted()
    draws = posterior_draws(fitted, 39, covariance="fixed", seed=7)
    theta = np.concatenate(
        [block for _, block in posterior_parameters(fitted, rows, draws, name_levels=False)],
        axis=1,
    )
    sigma, xi = splice.tail_.predict_parameters(rows).to_numpy().T
    uniforms = np.random.default_rng(np.random.SeedSequence(7, spawn_key=(1,)))
    levels = uniforms.uniform(MARGIN, 1.0 - MARGIN, (39, len(excess)))
    statistics = []
    for b in range(39):
        redrawn = stats.genpareto.ppf(levels[b], theta[b, :, 1], scale=theta[b, :, 0])
        scored = stats.genpareto.cdf(redrawn, xi, scale=sigma)
        statistics.append(sg.order_statistic_level(np.sort(scored)))
    # Barnard's rank at 5% of 39 replicates is the floor(0.05 * 40) = 2nd smallest.
    assert result.level_source == "simulated" and result.n_draws == 39
    assert result.local_level == pytest.approx(np.sort(statistics)[1], rel=1e-8, abs=0)
    assert result.observed == pytest.approx(
        np.sort(-stats.genpareto.logsf(excess, xi, scale=sigma)), rel=1e-12, abs=0
    )
    _clean(result)


def test_tail_qq_refuses_rows_with_nothing_above_and_a_model_that_is_not_a_splice(book, splice):
    X, y = book
    below = y <= THRESHOLD
    with pytest.raises(ValueError, match="No value in these rows lies above the threshold"):
        sg.tail_qq(splice, X.loc[below].reset_index(drop=True), y[below])
    with pytest.raises(TypeError, match="reads a fitted Splice"):
        sg.tail_qq(splice.tail_, X, y)


# --------------------------------------------------------------------------- #
# Chance above the threshold
# --------------------------------------------------------------------------- #


def test_steps_hold_tied_chances_whole_and_read_shares_by_counts(book, splice):
    X, y = book
    counts = np.where(np.arange(len(y)) % 4 == 0, 3, 1)
    result = sg.chance_above(splice, X, y, sample_weight=counts, redraws=19)
    q = splice.predict_survival(X, THRESHOLD)
    frame = pd.DataFrame({"q": q, "w": counts, "above": counts * (y > THRESHOLD)})
    groups = frame.groupby("q").sum()
    steps = result.steps
    assert len(steps) == 3
    assert steps["rows"].tolist() == groups["w"].tolist()
    assert steps["predicted"].to_numpy() == pytest.approx(groups.index, rel=1e-12, abs=0)
    assert steps["observed"].to_numpy() == pytest.approx(
        (groups["above"] / groups["w"]).to_numpy(), rel=1e-12, abs=0
    )
    assert result.observed_share == pytest.approx(
        frame["above"].sum() / counts.sum(), rel=1e-12, abs=0
    )
    assert result.predicted_share == pytest.approx(counts @ q / counts.sum(), rel=1e-12, abs=0)
    assert result.source == ("exceedance model" if splice.method == "split" else "body")
    _clean(result)


def test_the_band_is_the_envelope_of_binomial_redraws_at_the_fitted_chances(book, splice):
    X, y = book
    result = sg.chance_above(splice, X, y, redraws=39, seed=5)
    q = splice.predict_survival(X, THRESHOLD)
    _, codes = np.unique(q, return_inverse=True)
    size = np.bincount(codes)
    rng = np.random.default_rng(np.random.SeedSequence(5, spawn_key=(1,)))
    sims = np.array([np.bincount(codes, rng.binomial(1, q)) / size for _ in range(39)])
    lower, upper, scale = directional_envelope(
        sims, 0.05, observed=result.steps["observed"].to_numpy()
    )
    assert result.band_source == "model_law"
    assert result.steps["band_lower"].to_numpy() == pytest.approx(lower, rel=1e-12, abs=0)
    assert result.steps["band_upper"].to_numpy() == pytest.approx(upper, rel=1e-12, abs=0)
    assert result.band_scale == pytest.approx(scale, rel=1e-12, abs=0)


def test_rows_with_nothing_above_leave_the_band_in_every_step(book, splice):
    X, y = book
    # A value equal to the threshold belongs to the body, so no row is above it.
    result = sg.chance_above(splice, X, np.minimum(y, THRESHOLD), redraws=19)
    assert result.observed_share == 0.0 and result.n_above == 0
    assert result.flagged and result.steps["outside"].all()
    assert (result.steps["band_lower"] > 0.0).all()


def test_held_out_redraws_draw_the_chances_from_the_posterior(book, splice):
    X, y = book
    held_X, held_y = _book(n=1500, seed=99)
    plug_in = sg.chance_above(splice, held_X, held_y, redraws=39)
    posterior = sg.chance_above(splice, held_X, held_y, redraws=39, parameter_uncertainty=True)
    assert posterior.band_source == "holdout_predictive" and posterior.note is None
    width = posterior.steps["band_upper"] - posterior.steps["band_lower"]
    plain = plug_in.steps["band_upper"] - plug_in.steps["band_lower"]
    assert width.sum() > plain.sum()
    assert posterior.steps["observed"].tolist() == plug_in.steps["observed"].tolist()


def test_chance_above_refuses_no_steps_and_no_redraws(book, splice):
    X, y = book
    with pytest.raises(ValueError, match="steps must be 1 or more"):
        sg.chance_above(splice, X, y, steps=0)
    with pytest.raises(ValueError, match="redraws must be a whole number"):
        sg.chance_above(splice, X, y, redraws=0)
