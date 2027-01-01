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
from scipy import integrate, optimize, special, stats

import superglm as sg
from superglm import GammaLS, Splice, cat
from superglm.distributional.posterior import posterior_draws, posterior_parameters
from superglm.evaluation.reliability import directional_envelope
from superglm.inference.checks import _coefficient_shifts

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


def _scipy_contour_scales(excess, l_max, cut, shapes):
    """The least and largest scale inside the deviance contour at ``cut``, over ``shapes``, by
    SciPy's log density: at each shape whose best scale is inside, each end by ``brentq`` in
    the log scale on its side of the best."""

    def deviance(xi, log_scale):
        density = stats.genpareto.logpdf(excess, xi, scale=math.exp(log_scale))
        return 2.0 * (l_max - float(np.sum(density)))

    low, high = math.inf, -math.inf
    for xi in shapes:
        best = optimize.minimize_scalar(lambda t, xi=xi: deviance(xi, t), bracket=(5.0, 9.0))
        if best.fun > cut:
            continue
        low = min(low, optimize.brentq(lambda t, xi=xi: deviance(xi, t) - cut, best.x - 30, best.x))
        high = max(
            high, optimize.brentq(lambda t, xi=xi: deviance(xi, t) - cut, best.x, best.x + 30)
        )
    return math.exp(low), math.exp(high)


def test_two_shapes_still_frame_the_largest_contour():
    """The documented least number of shapes: the frame's scales are read at shapes of their
    own across the contour and at the maximum, so they are the default frame's and hold the
    99% contour SciPy's density draws."""
    y = _excesses()
    sparse = sg.shape_likelihood(y, 5000.0, points=2)
    dense = sg.shape_likelihood(y, 5000.0)
    outer = sparse.contours[-1][1]
    shapes = np.linspace(sparse.surface_shape[0], sparse.surface_shape[-1], 61)
    low, high = _scipy_contour_scales(y[y > 5000.0] - 5000.0, sparse.log_likelihood, outer, shapes)
    assert sparse.surface_shape.tolist() == [dense.surface_shape[0], dense.surface_shape[-1]]
    assert sparse.surface_scale.tolist() == dense.surface_scale.tolist()
    assert sparse.surface_scale[0] < low and high < sparse.surface_scale[-1]
    assert np.all(sparse.surface[[0, -1]] > outer)
    _clean(sparse)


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


@pytest.fixture(scope="module")
def quotes(book):
    X, y = book
    return X.iloc[:600], y[:600]


def test_the_splices_curve_integrates_each_rows_survival(quotes, splice):
    X, y = quotes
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


def test_the_band_is_the_envelope_of_redraws_through_the_splices_quantile(quotes, splice):
    X, y = quotes
    result = sg.splice_mean_excess(splice, X, y, redraws=39, seed=11)
    grid = result.table["threshold"].to_numpy()
    rng = np.random.default_rng(11)
    curves = []
    for _ in range(39):
        drawn = splice.predict_quantile(X, rng.uniform(MARGIN, 1.0 - MARGIN, len(X)))
        curves.append([np.mean(drawn[drawn > v] - v) for v in grid])
    observed = np.array([np.mean(y[y > v] - v) for v in grid])
    assert result.table["mean_excess"].to_numpy() == pytest.approx(observed, rel=1e-10, abs=0)
    lower, upper, scale = directional_envelope(np.asarray(curves), 0.05, observed=observed)
    assert result.band_points == len(grid)
    assert result.table["band_lower"].to_numpy() == pytest.approx(lower, rel=1e-9, abs=0)
    assert result.table["band_upper"].to_numpy() == pytest.approx(upper, rel=1e-9, abs=0)
    assert result.band_scale == pytest.approx(scale, rel=1e-9, abs=0)
    assert result.outside == int(np.sum((observed < lower) | (observed > upper)))
    assert result.figure.line is not None and result.figure.line.threshold == THRESHOLD
    _clean(result)


def test_the_default_thresholds_are_drawn_from_the_splice_never_from_y(quotes, splice):
    """The default grid is mean_excess's default candidates of one draw of the rows from the
    splice, on the seed's second stream: other amounts on the same rows read the same grid, so
    the data's curve is exchangeable with its redraws. The data's columns are plain counts and
    means of y."""
    X, y = quotes
    result = sg.splice_mean_excess(splice, X, y, redraws=19, seed=3)
    rng = np.random.default_rng(np.random.SeedSequence(3, spawn_key=(1,)))
    drawn = splice.predict_quantile(X, rng.uniform(MARGIN, 1.0 - MARGIN, len(X)))
    grid = sg.mean_excess(drawn, max_points=60, min_above=30).table["threshold"].to_numpy()
    other = splice.predict_quantile(X, np.random.default_rng(8).uniform(MARGIN, 0.999, len(X)))
    again = sg.splice_mean_excess(splice, X, other, redraws=19, seed=3)
    table = result.table
    assert table["threshold"].to_numpy() == pytest.approx(grid, rel=4 * U, abs=0)
    assert again.table["threshold"].tolist() == table["threshold"].tolist()
    assert table["n_above"].tolist() == [int(np.sum(y > v)) for v in table["threshold"]]
    plain = [np.mean(y[y > v] - v) for v in table["threshold"]]
    assert table["mean_excess"].to_numpy() == pytest.approx(plain, rel=1e-10, abs=0)


def test_a_threshold_the_data_never_pass_stays_in_the_table_without_a_band(quotes, splice):
    """A threshold enters the band only where every curve, the data's and each redraw's, has a
    value above it: one rule for all of them. The band over the others is the envelope of the
    same redraws there."""
    X, y = quotes
    below = np.minimum(y, THRESHOLD)
    grid = np.array([2000.0, 5000.0, 9000.0])
    result = sg.splice_mean_excess(splice, X, below, thresholds=grid, redraws=19, seed=5)
    table = result.table
    assert table["threshold"].tolist() == grid.tolist()
    assert table["n_above"].tolist() == [int(np.sum(below > v)) for v in grid]
    assert table[["mean_excess", "band_lower", "band_upper"]].iloc[2].isna().all()
    assert result.band_points == 2 and not table["outside"].iloc[2]
    rng = np.random.default_rng(5)
    curves = []
    for _ in range(19):
        drawn = splice.predict_quantile(X, rng.uniform(MARGIN, 1.0 - MARGIN, len(X)))
        curves.append([np.mean(drawn[drawn > v] - v) for v in grid[:2]])
    observed = np.array([np.mean(below[below > v] - v) for v in grid[:2]])
    lower, upper, _ = directional_envelope(np.asarray(curves), 0.05, observed=observed)
    assert table["band_lower"].iloc[:2].to_numpy() == pytest.approx(lower, rel=1e-9, abs=0)
    assert table["band_upper"].iloc[:2].to_numpy() == pytest.approx(upper, rel=1e-9, abs=0)


def test_a_finite_mean_excess_stays_finite_where_every_survival_underflows(book):
    """Far past the threshold of a nearly exponential tail every row's survival is below
    float64's range, so the expected count is 0, while the mean excess, weighted by those
    survivals, is the softmax of their logs against the tails' closed forms."""
    X, y = book
    tail = sg.GeneralizedParetoLSS(shape_upper=1e-5)
    model = _quiet(Splice(GammaLS(), threshold=THRESHOLD, terms=[cat("g")], tail=tail).fit, X, y)
    rows = X.iloc[:60].reset_index(drop=True)
    sigma, xi = model.tail_.predict_parameters(rows).to_numpy().T
    v = THRESHOLD + 800.0 * sigma.max()
    log_survival = np.log(model.predict_survival(rows, THRESHOLD)) + stats.genpareto.logsf(
        v - THRESHOLD, xi, scale=sigma
    )
    assert np.all(log_survival < np.log(np.finfo(np.float64).tiny)) and np.ptp(sigma) > 0.0
    reference = special.softmax(log_survival) @ ((sigma + xi * (v - THRESHOLD)) / (1.0 - xi))
    values = v + 100.0 + np.arange(60.0)
    result = _quiet(sg.splice_mean_excess, model, rows, values, thresholds=[v])
    assert result.table["splice"].to_numpy() == pytest.approx([reference], rel=1e-10, abs=0)
    assert result.table["expected_above"].tolist() == [0.0]
    assert _clean(result)["table"]


@pytest.mark.pins_behaviour
def test_above_the_threshold_the_mean_excess_does_not_see_the_chance(book):
    """Pins the guide's reading that the mean excess above the threshold says nothing about
    the chance of getting there: with one chance on every row it cancels from
    ``sum w q S e / sum w q S``, so a chance moved by an exceedance offset moves the expected
    count and leaves the curve, the tails' closed forms by SciPy with no chance in them."""
    X, y = book
    model = _quiet(
        Splice(GammaLS(), threshold=THRESHOLD, terms=[cat("g")], exceedance_terms=[]).fit, X, y
    )
    grid = np.array([9000.0, 12000.0, 20000.0])
    plain = sg.splice_mean_excess(model, X, y, thresholds=grid, redraws=19)
    moved = {"exceedance": np.full(len(X), 2.0)}
    shifted = sg.splice_mean_excess(model, X, y, thresholds=grid, redraws=19, offsets=moved)
    rows = pd.DataFrame({"g": pd.Categorical(LEVELS, categories=LEVELS)})
    n = X["g"].value_counts().reindex(LEVELS).to_numpy()
    sigma, xi = model.tail_.predict_parameters(rows).to_numpy().T
    x = grid[:, None] - THRESHOLD
    sf = stats.genpareto.sf(x, xi, scale=sigma)
    reference = (sf * (sigma + xi * x) / (1.0 - xi)) @ n / (sf @ n)
    assert plain.table["splice"].to_numpy() == pytest.approx(reference, rel=1e-10, abs=0)
    assert shifted.table["splice"].to_numpy() == pytest.approx(reference, rel=1e-10, abs=0)
    q = model.predict_survival(X.iloc[:1], THRESHOLD)[0]
    q_moved = model.predict_survival(X.iloc[:1], THRESHOLD, offsets={"exceedance": [2.0]})[0]
    ratio = (shifted.table["expected_above"] / plain.table["expected_above"]).to_numpy()
    assert ratio == pytest.approx(np.full(3, q_moved / q), rel=1e-10, abs=0)
    assert q_moved > 4.0 * q


def test_values_above_far_beyond_the_splice_leave_the_band(book, splice):
    X, y = book
    stretched = np.where(y > THRESHOLD, THRESHOLD + 4.0 * (y - THRESHOLD), y)
    result = sg.splice_mean_excess(splice, X, stretched, redraws=19)
    first_above = result.table.index[result.table["threshold"] > THRESHOLD][:5]
    assert result.flagged
    assert result.table.loc[first_above, "outside"].all()


def test_counts_read_as_repeated_rows(quotes, splice):
    X, y = quotes
    counts = np.where(np.arange(len(y)) % 5 == 0, 2, 1)
    weighted = sg.splice_mean_excess(splice, X, y, sample_weight=counts, redraws=19)
    index = np.repeat(np.arange(len(y)), counts)
    repeated = sg.splice_mean_excess(
        splice, X.iloc[index].reset_index(drop=True), y[index], redraws=19
    )
    # A count multiplies a row's survival where repeated rows add it: two sums of the same
    # positive terms in another order agree to (n - 1) u relative (Higham 2002, section 4.2).
    for column in ("splice", "expected_above"):
        assert weighted.table[column].to_numpy() == pytest.approx(
            repeated.table[column].to_numpy(), rel=len(index) * U, abs=0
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


def test_held_out_excesses_twice_the_tails_leave_the_band_when_its_shape_is_at_0():
    """With a tail lighter than exponential the fitted shape sits at its lower wall, 0. Its
    replicates' shapes were drawn at 0 or 1, and no held-out excess could leave their band."""

    def light(n, seed):
        X, y = _book(n, seed)
        above = y > THRESHOLD
        p = np.random.default_rng(seed).uniform(size=np.count_nonzero(above))
        y[above] = THRESHOLD + stats.genpareto.ppf(p, -0.1, scale=2000.0)
        return X, y

    X, y = light(3000, 1)
    model = _quiet(Splice(GammaLS(), threshold=THRESHOLD, terms=[cat("g")]).fit, X, y)
    assert model.tail_.predict_parameters(X.iloc[:1])["shape"].iloc[0] < 1e-6
    held_X, held_y = light(1500, 2)
    doubled = np.where(held_y > THRESHOLD, 2.0 * held_y - THRESHOLD, held_y)
    right = sg.tail_qq(model, held_X, held_y, parameter_uncertainty=True)
    wrong = sg.tail_qq(model, held_X, doubled, parameter_uncertainty=True)
    assert right.level_source == wrong.level_source == "simulated"
    assert not right.flagged
    assert wrong.flagged


@pytest.fixture(scope="module")
def wide_tail():
    """A splice whose tail scale moves with an input ``x`` and whose shape is held near 0: far
    out in ``x`` the scale's posterior draws spread over orders of magnitude."""
    X, y = _book(n=2500)
    X = X.assign(x=np.random.default_rng(42).standard_normal(len(y)))
    tail = sg.GeneralizedParetoLSS(shape_upper=0.001)
    return _quiet(Splice(GammaLS(), tail.scale("x"), threshold=THRESHOLD, tail=tail).fit, X, y)


@pytest.mark.parametrize("x", [50.0, 75.0])
@pytest.mark.parametrize("gap, outside", [(1.0, 1), (-1.0, 0)])
def test_scores_past_the_resolution_of_one_keep_a_finite_level_and_edge(wide_tail, x, gap, outside):
    """A replicate's score past about 37 has a tail probability that rounds to 1, and its level
    is read from the survival side, so the band's edge is finite and a value one past it is
    outside, one short of it inside. One row: each statistic is Beta(1, 1)'s two-sided tail,
    ``2 min(p, 1 - p)``, in logs, with the replicates rebuilt by SciPy; Barnard's 5th of 99.
    At ``x = 75`` the level is below float64's range and is read in logs."""
    fitted = wide_tail.tail_._require_fitted()
    row = pd.DataFrame({"x": [x]})
    draws = posterior_draws(fitted, 99, covariance="fixed", seed=42)
    blocks = posterior_parameters(fitted, row, draws, name_levels=False)
    theta = np.concatenate([block for _, block in blocks], axis=1)[:, 0, :]
    sigma, xi = wide_tail.tail_.predict_parameters(row).to_numpy()[0]
    uniforms = np.random.default_rng(np.random.SeedSequence(42, spawn_key=(1,)))
    levels = uniforms.uniform(MARGIN, 1.0 - MARGIN, (99, 1))[:, 0]
    redrawn = stats.genpareto.ppf(levels, theta[:, 1], scale=theta[:, 0])
    e = -stats.genpareto.logsf(redrawn, xi, scale=sigma)
    assert np.count_nonzero(-np.expm1(-e) == 1.0) > 5
    expected = np.sort(math.log(2.0) + np.minimum(np.log(-np.expm1(-e)), -e))[4]
    edge = math.log(2.0) - expected
    value = THRESHOLD + sigma * np.expm1(xi * (edge + gap)) / xi
    result = sg.tail_qq(wide_tail, row, [value], parameter_uncertainty=True)
    assert result.level_source == "simulated"
    assert result.log_local_level == pytest.approx(expected, rel=1e-9, abs=0)
    assert result.band_upper == pytest.approx([edge], rel=1e-9, abs=0)
    assert result.outside == outside
    _clean(result)


def _log_order_statistic_levels(e):
    """Each row's least two-sided tail over its order statistics, in logs, for exponential
    scores ``e`` sorted along the row: ``P(U_(i) <= p) = P(Binomial(n, p) >= i)``, each tail a
    sum of binomial terms ``C(n, k) p^k (1 - p)^(n - k)`` taken in logs from ``log p`` and
    ``log(1 - p) = -e``, so neither side rounds away."""
    n = e.shape[1]
    k = np.arange(n + 1.0)
    log_p, log_q = np.log(-np.expm1(-e))[..., None], -e[..., None]
    choose = special.gammaln(n + 1.0) - special.gammaln(k + 1.0) - special.gammaln(n + 1.0 - k)
    terms = choose + k * log_p + (n - k) * log_q
    rank = np.arange(1, n + 1)[:, None]
    lower = special.logsumexp(np.where(k >= rank, terms, -np.inf), axis=-1)
    upper = special.logsumexp(np.where(k < rank, terms, -np.inf), axis=-1)
    return np.min(math.log(2.0) + np.minimum(lower, upper), axis=-1)


@pytest.mark.parametrize("span", [(20.0, 30.0), (36.0, 46.0)])
def test_twenty_scores_past_the_resolution_of_one_read_barnards_level_exactly(wide_tail, span):
    """Twenty rows far out in ``x``: many replicate scores have tail probabilities that round
    to 1, so the screen and the reads of every order statistic go through the survival side;
    the level is Barnard's 5th of 99 of the closed-form statistics. From 20 to 30 the level is
    a normal float (about ``e^-160``); from 36 to 46 it is below float64's range and read in
    logs."""
    fitted = wide_tail.tail_._require_fitted()
    rows = pd.DataFrame({"x": np.linspace(*span, 20)})
    draws = posterior_draws(fitted, 99, covariance="fixed", seed=42)
    blocks = posterior_parameters(fitted, rows, draws, name_levels=False)
    theta = np.concatenate([block for _, block in blocks], axis=1)
    sigma, xi = wide_tail.tail_.predict_parameters(rows).to_numpy().T
    uniforms = np.random.default_rng(np.random.SeedSequence(42, spawn_key=(1,)))
    levels = uniforms.uniform(MARGIN, 1.0 - MARGIN, (99, 20))
    redrawn = stats.genpareto.ppf(levels, theta[..., 1], scale=theta[..., 0])
    e = np.sort(-stats.genpareto.logsf(redrawn, xi, scale=sigma), axis=1)
    assert np.count_nonzero(-np.expm1(-e[:, -1]) == 1.0) > 5
    expected = np.sort(_log_order_statistic_levels(e))[4]
    result = sg.tail_qq(wide_tail, rows, THRESHOLD + sigma, parameter_uncertainty=True)
    assert result.log_local_level == pytest.approx(expected, rel=1e-9, abs=0)
    assert np.all(np.isfinite(result.band_upper))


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


def test_the_band_of_few_rows_stays_between_0_and_1(splice):
    """A share is a chance, so its band ends at 0 and 1 however few rows a step holds."""
    X, y = _book(n=60, seed=3)
    steps = sg.chance_above(splice, X, y, redraws=39).steps
    assert steps["band_lower"].tolist() == [0.0, 0.0, 0.0] and (steps["band_upper"] <= 1.0).all()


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


#: Each link's map from the chance to the linear predictor and back, by SciPy.
_LINKS = {
    "probit": (special.ndtri, special.ndtr),
    "cloglog": (lambda q: np.log(-np.log1p(-q)), lambda eta: -np.expm1(-np.exp(eta))),
    "logit": (special.logit, special.expit),
}


@pytest.mark.parametrize("link", ["probit", "cloglog", "logit"])
def test_held_out_chances_are_redrawn_on_the_exceedance_models_own_link(book, link):
    """The posterior's coefficient shifts move the exceedance model's linear predictor, read
    back from its public chance by SciPy's link, and its own inverse link maps them to chances:
    the band is the envelope of binomial redraws at those."""
    X, y = book
    body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
    model = _quiet(
        Splice.from_models(
            body=sg.SuperLSS(body, body.mean(), body.scale()),
            tail=sg.SuperLSS(tail, tail.scale(), tail.shape()),
            exceedance=sg.SuperGLM(family="binomial", link=link, terms=[cat("g")]),
            threshold=THRESHOLD,
        ).fit,
        X,
        y,
    )
    held_X, held_y = _book(n=1500, seed=99)
    result = sg.chance_above(model, held_X, held_y, redraws=39, seed=5, parameter_uncertainty=True)
    predictor, inverse = _LINKS[link]
    q = model.predict_survival(held_X, THRESHOLD)
    shifts = _coefficient_shifts(model.exceedance_, held_X, 39, np.random.default_rng(5))
    chances = inverse(predictor(q) + shifts)
    _, codes = np.unique(q, return_inverse=True)
    size = np.bincount(codes)
    rng = np.random.default_rng(np.random.SeedSequence(5, spawn_key=(1,)))
    sims = np.array([np.bincount(codes, rng.binomial(1, chances[b])) / size for b in range(39)])
    observed = result.steps["observed"].to_numpy()
    lower, upper, scale = directional_envelope(sims, 0.05, observed=observed)
    assert result.band_source == "holdout_predictive" and len(result.steps) == 3
    assert result.steps["band_lower"].to_numpy() == pytest.approx(lower, rel=1e-12, abs=0)
    assert result.steps["band_upper"].to_numpy() == pytest.approx(upper, rel=1e-12, abs=0)
    assert result.band_scale == pytest.approx(scale, rel=1e-12, abs=0)


def test_chance_above_refuses_no_steps_and_no_redraws(book, splice):
    X, y = book
    with pytest.raises(ValueError, match="steps must be 1 or more"):
        sg.chance_above(splice, X, y, steps=0)
    with pytest.raises(ValueError, match="redraws must be a whole number"):
        sg.chance_above(splice, X, y, redraws=0)


@pytest.mark.parametrize("name", ["splice_mean_excess", "tail_qq", "chance_above"])
@pytest.mark.parametrize(
    "bad, words",
    [
        ({"alpha": -1.0}, r": alpha must lie in \[1e-12, 0.5\]"),
        ({"redraws": 1}, r" at alpha=0.05 needs 19 or more redraws"),
    ],
)
def test_every_band_refuses_a_level_or_redraws_it_cannot_rank_on_any_path(
    book, splice, name, bad, words
):
    """The level and the redraws are checked before anything is read, so a call that draws no
    band refuses them too: a mean excess at a threshold no redraw passes, and a tail Q-Q at the
    known-parameter level."""
    X, y = book
    calls = {
        "splice_mean_excess": lambda: sg.splice_mean_excess(
            splice, X, np.full(len(y), 1e9), thresholds=[1e8], **bad
        ),
        "tail_qq": lambda: sg.tail_qq(splice, X, y, **bad),
        "chance_above": lambda: sg.chance_above(splice, X, y, **bad),
    }
    with pytest.raises(ValueError, match=name + words):
        calls[name]()


def test_the_tail_checks_guide_runs():
    """The "How to draw it" block of docs/how-to/read-tail-checks.md runs as written on simulated
    rows with its columns (age, group), split into training and held-out rows, and each payload
    it names answers. The docs harness exempts the page for this test."""
    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "docs" / "how-to" / "read-tail-checks.md"
    text = page.read_text(encoding="utf-8")
    block = text.split("## How to draw it", 1)[1].split("```python", 1)[1].split("```", 1)[0]
    rng = np.random.default_rng(7)
    X, y = _book(n=4000, seed=11)
    X = pd.DataFrame({"age": rng.uniform(18.0, 80.0, len(y)), "group": X["g"]})
    y = np.where(y > THRESHOLD, 10_000.0 + (y - THRESHOLD), np.minimum(y, 9_999.0))
    namespace = {
        "X_train": X.iloc[:3000].reset_index(drop=True),
        "y_train": y[:3000],
        "X_valid": X.iloc[3000:].reset_index(drop=True),
        "y_valid": y[3000:],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(block, str(page), "exec"), namespace)
    for name in ("excess", "shape", "qq", "chance"):
        json.dumps(namespace[name].to_json(), allow_nan=False)
    assert namespace["shape"].interval is not None


def test_mean_excess_with_too_few_values_above_still_answers(splice):
    """Three held-out values that leave fewer than 2 above every threshold of the grid get a
    payload without the pointwise figure, which needs 2 for its standard error; the table and
    the whole-curve band still read. Mutation check: computing the figure whatever the counts
    raises "No candidate threshold leaves 2 or more claims above it"."""
    X, _ = _book(n=3, seed=5)
    result = _quiet(
        sg.splice_mean_excess, splice, X, np.array([10.0, 20.0, 30.0]), min_above=2, redraws=19
    )
    assert result.figure is None
    assert (result.table["n_above"] < 2).all()
    payload = result.to_json()
    assert payload["figure"] is None
    json.dumps(payload, allow_nan=False)


def test_mean_excess_redraws_read_the_bodys_mass_below_the_threshold_once(book, monkeypatch):
    """The band's redraws ask one law at new probabilities, so the body's window from 0 to the
    threshold is read for the rows a fixed number of times, whatever the number of redraws."""
    X, y = book
    model = _quiet(Splice(GammaLS(), threshold=THRESHOLD, terms=[cat("g")]).fit, X, y)
    original = GammaLS.log_window_probability
    reads: list[int] = []

    def counted(self, lower, upper, theta, *args, **kwargs):
        if np.all(np.asarray(lower) == 0.0) and np.all(np.asarray(upper) == THRESHOLD):
            reads.append(len(theta))
        return original(self, lower, upper, theta, *args, **kwargs)

    monkeypatch.setattr(GammaLS, "log_window_probability", counted)
    sg.splice_mean_excess(model, X, y, redraws=19)
    few = len(reads)
    reads.clear()
    sg.splice_mean_excess(model, X, y, redraws=39)
    assert len(reads) == few
