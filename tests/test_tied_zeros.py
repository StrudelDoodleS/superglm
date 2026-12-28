"""Tests for ``tied=True``: likelihood definitions, unpenalised maxima and boundary fits.

Checks the log-likelihood against So (2024) and the untied family, unpenalised estimates and
covariance against the likelihood written from its definition, optional constant predictors,
and behaviour when data have no extra zeros or a claim-free level. Higher-order derivatives
and distribution functions are covered in ``tests/test_zero_laws.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit, gammaln, logit

import superglm as sg
from superglm import SuperLSS, bind_predictor, cat, s
from tests.test_zero_laws import COUNT, LAWS, _plan

FORMS = pytest.mark.parametrize("form", ["mean", "base"])
LEVEL, SLOPE = -0.4, 0.9


def _book(law, form="mean", extra=True, n=3000, seed=3):
    """Generate a deterministic synthetic count book with optional tied extra zeros.

    Uses uniform draws transformed via ``ppf`` so the dataset is identical across platforms.
    """
    draws = np.random.default_rng(seed).random((5, n))
    x, z = np.round(2 * draws[0] - 1, 2), (draws[1] < 0.4).astype(float)
    cover = np.log(np.round(0.2 + 0.8 * draws[2], 2))
    mean = np.exp(0.4 + 0.5 * x + 0.4 * z + cover)
    chance = expit(LEVEL - SLOPE * np.log(mean)) if extra else np.zeros(n)
    y = law(mean / (1 - chance) if form == "mean" else mean).ppf(draws[3])
    group = np.where(z > 0, "b", "a")
    frame = pd.DataFrame({"x": x, "z": z, "cover": cover, "group": group, "first": mean})
    return frame, np.where(draws[4] < chance, 0.0, y)


def _model(family, *terms, **options):
    size = [family.theta()] if hasattr(getattr(family, "base", family), "theta") else []
    return SuperLSS(family, family.mean(*terms, offset="cover"), *size, **options)


# -- the law ---------------------------------------------------------------------------------------


def test_level_zero_is_the_published_loss():
    """Base-form ``ZIP(tied=True)`` at level 0 would disagree with the published loss in So (2024, arXiv:2307.07771, eq. 17) plus ``log(y!)``."""
    y, mu, gamma = np.array([0.0, 0.0, 1.0, 4.0]), np.array([0.07, 2.5, 0.07, 2.5]), 0.6
    odds = mu**gamma
    zero = np.log1p(odds) - np.log1p(odds * np.exp(-mu))
    above = np.log1p(odds) - gamma * np.log(mu) + mu - y * np.log(mu)
    family = sg.ZIP(tied=True, parametrisation="base")
    theta = np.column_stack([mu, np.zeros(4), np.full(4, gamma)])
    found = family.evaluate_natural(y, theta, _plan(family, y)).reported_log_likelihood
    np.testing.assert_allclose(-found, np.where(y == 0, zero, above + gammaln(y + 1)), rtol=1e-13)


@FORMS
@pytest.mark.parametrize("name", ["inflated Poisson", "inflated NB", "inflated Tweedie"])
def test_slope_zero_is_one_chance_for_the_book(name, form):
    """At ``zero_slope == 0``, log-likelihoods and base-law scores would diverge from the untied family with a constant extra-zero probability."""
    two, _, _, own, above = LAWS[name]
    y, theta, chance = np.array([above, 0.0]), np.tile(own, (2, 1)), np.full(2, 0.2)
    found, wanted = (
        family.evaluate_natural(y, np.column_stack((theta, *zero)), _plan(family, y))
        for family, zero in (
            (two(tied=True, parametrisation=form), (logit(chance), [0, 0])),
            (two(parametrisation=form), (chance,)),
        )
    )
    for got, want in (
        (found.reported_log_likelihood, wanted.reported_log_likelihood),
        (found.score[:, : len(own)], wanted.score[:, : len(own)]),
    ):
        np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize("name", ["tied Poisson", "tied NB", "tied Tweedie"])
def test_a_certain_extra_zero_asks_nothing_of_the_base_law(name):
    """A zero observation whose tied extra-zero probability reaches 1 (pushing ``E[Y] / (1 - p)`` past the base law's range) would fail evaluation and stall both binned and dense fits instead of returning zero value and derivatives."""
    kind, _, _, own, above = LAWS[name]
    family, y = kind(), np.array([0.0, above])
    links = [spec.default_link for spec in family.parameters]
    theta, plan = np.tile([*own, -20.0, 16.0], (2, 1)), _plan(family, y)
    theta[0, 0] = np.exp(-40.0)
    eta = np.column_stack([link.link(theta[:, j]) for j, link in enumerate(links)])
    k = eta.shape[1]
    stack = np.empty((k * (k + 1) // 2 + k, 2))
    stack[:k] = eta.T
    served, _ = family.predictor_rows(y, plan, links, False).evaluate(0, 0, 2, stack, 2)
    natural = family.evaluate_natural(y, theta, plan)
    assert served and np.all(natural.valid if natural.valid is not None else True)
    for found in (stack[:, 0], natural.reported_log_likelihood[0], natural.score[0]):
        np.testing.assert_allclose(found, 0.0, atol=1e-12)


# -- fits ------------------------------------------------------------------------------------------


def _log_likelihood(at, frame, y, form, size):
    """Evaluate the tied log-likelihood from its definition at ``(1, x, z, [log size], level, slope)``."""
    eta = at[0] + at[1] * frame["x"] + at[2] * frame["z"] + frame["cover"]
    chance = expit(at[-2] - at[-1] * eta)
    mean = np.exp(eta) / (1 - chance) if form == "mean" else np.exp(eta)
    law = (
        stats.nbinom(np.exp(at[3]), 1 / (1 + mean / np.exp(at[3]))) if size else stats.poisson(mean)
    )
    own = law.logpmf(y)
    zero = np.log(chance + (1 - chance) * np.exp(own))
    return np.sum(np.where(y == 0, zero, np.log1p(-chance) + own))


@FORMS
@pytest.mark.parametrize("law", ["poisson", "nb"])
def test_a_fit_is_the_likelihoods_own_maximum(law, form):
    """Unpenalised fits would stop away from the maximum of the tied log-likelihood or report standard errors that disagree with the inverse observed Hessian."""
    frame, y = _book(COUNT[law], form)
    kind = sg.ZIP if law == "poisson" else sg.ZINB
    model = _model(kind(tied=True, parametrisation=form), "x", "z").fit(frame, y)
    assert model.result_.converged and not model.result_.warnings
    at, covariance = np.array(list(model.coef_.values())), np.asarray(model.covariance_)
    value = lambda move: _log_likelihood(at + move, frame, y, form, law == "nb")  # noqa: E731
    np.testing.assert_allclose(value(0.0), model.result_.log_likelihood, rtol=1e-12)
    # Fourth-order differences, one step for the score and both steps for the Hessian.
    steps, k = {-2: 1 / 12, -1: -2 / 3, 1: 2 / 3, 2: -1 / 12}, len(at)
    move = 2e-3 * np.eye(k)
    score = [sum(c * value(i * m) for i, c in steps.items()) / 2e-3 for m in move]
    assert np.sqrt(score @ covariance @ score) < 1e-3  # standard errors from the maximum
    hessian = np.empty((k, k))
    for a in range(k):
        for b in range(a + 1):
            both = sum(
                c * d * value(i * move[a] + j * move[b])
                for i, c in steps.items()
                for j, d in steps.items()
            )
            hessian[a, b] = hessian[b, a] = both / 2e-3**2
    errors = np.sqrt(np.diag(covariance))
    np.testing.assert_allclose(errors, np.sqrt(np.diag(np.linalg.inv(-hessian))), rtol=1e-4)


@FORMS
def test_a_steep_slope_is_fitted_and_not_passed(form):
    """On a narrow-cover book with a steep finite slope (true slope 16), the search would stay trapped at the slope limit of 32 instead of turning back to recover the slope and log-likelihood."""
    draws = np.random.default_rng(1).random((3, 2000))
    cover = np.log(0.8 + 0.2 * draws[0])
    mean, chance = np.exp(0.25 + cover), expit(2.5 - 16.0 * (0.25 + cover))
    own = mean / (1 - chance) if form == "mean" else mean
    y = np.where(draws[1] < chance, 0.0, stats.poisson(own).ppf(draws[2]))
    family = sg.ZIP(tied=True, parametrisation=form)
    model = _model(family).fit(pd.DataFrame({"cover": cover}), y)
    assert model.result_.converged and not model.result_.warnings
    true = np.where(y == 0, np.log(chance + (1 - chance) * np.exp(-own)), 0.0)
    true += np.where(y > 0, np.log1p(-chance) + stats.poisson(own).logpmf(y), 0.0)
    assert 0.0 < model.result_.log_likelihood - true.sum() < 8.0
    error = np.sqrt(model.covariance_[-1, -1])
    assert model.coef_["zero_slope:(intercept)"] == pytest.approx(16.0, abs=4.0 * error)


@FORMS
def test_one_predictor_is_all_a_user_writes(form):
    """Omitting ``zero_level`` and ``zero_slope`` would change predictions, print them in ``to_python()``, fail to default omitted parameters to constants, or compute ``predict_zero`` without the offset-included mean."""
    frame, y = _book(COUNT["nb"], form)
    family = sg.ZINB(tied=True, parametrisation=form)
    mean = lambda: family.mean(s("x"), cat("group"), offset="cover")  # noqa: E731
    parts = [bind_predictor(family, spec.name) for spec in family.parameters[1:]]
    model = SuperLSS(family, mean(), family.theta(), discrete=True).fit_reml(frame, y)
    declared = SuperLSS(family, mean(), *parts, discrete=True).fit_reml(frame, y)
    assert model.result_.converged and not model.result_.warnings
    np.testing.assert_array_equal(model.predict(frame), declared.predict(frame))
    assert "zero_" not in model.to_python()
    theta = model.predict_parameters(frame)
    extra = expit(theta["zero_level"] - theta["zero_slope"] * np.log(theta["mean"]))
    np.testing.assert_allclose(model.predict_zero(frame)["extra"], extra, rtol=1e-12)
    kept = 1 - extra if form == "base" else 1.0
    np.testing.assert_allclose(model.predict(frame), theta["mean"] * kept, rtol=1e-12)
    # Only the base parametrisation needs a rating-table note pointing to predict_zero.
    assert ["predict_zero" in note for note in family.rating_notes] == [True] * (form == "base")
    estimate = np.array([model.coef_[f"zero_{name}:(intercept)"] for name in ("level", "slope")])
    errors = np.sqrt(np.diag(model.covariance_))[-2:]
    assert np.all(np.abs(estimate - [LEVEL, SLOPE]) < 3 * errors)
    left_out = SuperLSS(family, mean()).predictors[1:]
    assert [p.name for p in left_out if p.intercept and not p.features] == [
        "theta",
        "zero_level",
        "zero_slope",
    ]


# -- books whose level and slope have no finite estimate -------------------------------------------


def _beside_poisson(form, y, frame, **options):
    """Fit ``ZIP(tied=True, parametrisation=form)`` alongside plain ``PoissonLS()`` with the same terms."""
    tied, own = (
        _model(family, "x", "z", **options).fit(frame, y)
        for family in (sg.ZIP(tied=True, parametrisation=form), sg.PoissonLS())
    )
    assert tied.result_.converged
    return tied, own


@FORMS
@pytest.mark.parametrize("discrete", [False, True])
def test_a_book_without_extra_zeros_gets_the_base_law(form, discrete):
    """On data with fewer zeros than Poisson and positive responses at both ends of the mean, the fit would fail to drop to zero extra zeros, omit the notice, drift from plain Poisson predictions, intervals and effective degrees of freedom, or reintroduce extra zeros on shorter exposures."""
    frame, y = _book(lambda mean: stats.binom(6, mean / 6), extra=False)
    low, high = np.quantile(frame["first"], [0.05, 0.95])
    y = np.where((frame["first"] < low) | (frame["first"] > high), np.maximum(y, 1.0), y)
    tied, own = _beside_poisson(form, y, frame, discrete=discrete)
    (notice,) = tied.result_.warnings
    assert "no extra zeros in any row" in notice
    assert tied.predict_zero(frame)["extra"].max() < 1e-4
    np.testing.assert_allclose(tied.predict(frame), own.predict(frame), rtol=1e-4)
    df, plain_df = (model.result_.total_effective_df for model in (tied, own))
    assert df == pytest.approx(plain_df, abs=1e-6)
    some = frame.iloc[:5]
    np.testing.assert_allclose(tied.mean_interval(some), own.mean_interval(some), rtol=0.02)
    # Vanished extra zeros must stay absent when predicting on shorter exposures than training.
    short = some.assign(cover=np.log(1 / 365))
    np.testing.assert_allclose(tied.predict_zero(short)["extra"], 0.0, atol=1e-12)


@FORMS
def test_a_slope_without_an_end_stops(form):
    """When the lowest-mean rows happen to be all zero with no extra zeros elsewhere, the slope would diverge instead of stopping at 32, disclosing both the vanished rows and the slope limit, and matching plain Poisson on the remaining rows."""
    frame, y = _book(lambda mean: stats.binom(6, mean / 6), extra=False)
    lowest = frame["first"] <= np.quantile(frame["first"], 0.01)
    y = np.where(lowest, 0.0, y)
    tied, own = _beside_poisson(form, y, frame)
    notice, stopped = tied.result_.warnings
    assert "of the 3000 rows" in notice and "the other rows keep" in notice
    assert "zero_slope stopped at its limit, 32" in stopped
    assert abs(tied.coef_["zero_slope:(intercept)"]) == 32.0
    rest = frame[tied.predict_zero(frame)["extra"] < 1e-6]
    assert len(rest) > 0.9 * len(frame)
    np.testing.assert_allclose(tied.predict(rest), own.predict(rest), rtol=0.02)
    some = rest.iloc[:5]
    np.testing.assert_allclose(tied.mean_interval(some), own.mean_interval(some), rtol=0.05)


@pytest.mark.pins_behaviour
def test_a_tied_chance_is_fitted_with_the_other_coefficients():
    """Pins that a tied zero-level and slope stay integrated rather than held beside smoothing.

    Holding the tied zero pair tripled inner fits (from 10 to 31) and stopped this
    search unconverged.
    """
    rng = np.random.default_rng(6)
    n = 250
    frame = pd.DataFrame({"x": rng.random(n), "z": rng.random(n)})
    mean = np.exp(-0.8 + np.sin(5.0 * frame["x"]) + 0.4 * (frame["z"] - 0.5))
    y = np.where(rng.random(n) < 0.12, 0.0, rng.poisson(mean / 0.88))
    model = SuperLSS(sg.ZIP(tied=True), mean=[s("x", k=7), s("z", k=5)]).fit_reml(frame, y)
    assert model.result_.converged
    assert len(model._require_fitted().smoothing.coefficient_fits) <= 20


def test_draws_hold_a_chance_the_data_do_not_determine():
    """On a plain Poisson dataset with a poorly determined finite slope (here slope 19, SE 19), base-form predictive draws would swing wildly on rows near zero extra-zero probability instead of holding them fixed and matching plain Poisson intervals."""
    frame, y = _book(stats.poisson, extra=False)
    tied, own = _beside_poisson("base", y, frame)
    assert not tied.result_.warnings
    rest = frame[tied.predict_zero(frame)["extra"] < 1e-6].iloc[:20]
    np.testing.assert_allclose(tied.mean_interval(rest), own.mean_interval(rest), rtol=0.03)


@FORMS
def test_a_level_without_claims_leaves_the_rest_alone(form):
    """A categorical level whose responses are all zero would fail to predict near zero, distort predictions and tied parameters on the remaining rows, or drop posterior uncertainty for scalar tied parameters on that level."""
    frame, y = _book(COUNT["poisson"], form)
    frame["group"] = np.where(np.arange(len(frame)) % 10 == 0, "none", frame["group"])
    empty = (frame["group"] == "none").to_numpy()
    family = sg.ZIP(tied=True, parametrisation=form)
    whole = _model(family, "x", cat("group")).fit(frame, np.where(empty, 0.0, y))
    rest = _model(family, "x", cat("group")).fit(frame[~empty], y[~empty])
    assert whole.result_.converged and rest.result_.converged
    assert whole.predict(frame[empty]).max() < 1e-6
    np.testing.assert_allclose(whole.predict(frame[~empty]), rest.predict(frame[~empty]), rtol=1e-4)
    for name in ("zero_level:(intercept)", "zero_slope:(intercept)"):
        assert whole.coef_[name] == pytest.approx(rest.coef_[name], abs=1e-3)
    # Scalar zero_slope shares one posterior draw across all rows, including a claim-free level.
    one_of_each = pd.concat([frame[empty][:1], frame[~empty][:1]])
    bounds = whole.posterior_bounds(one_of_each, ("parameter", "zero_slope"), n_draws=200, seed=1)
    assert bounds["sd"].iloc[0] == pytest.approx(bounds["sd"].iloc[1]) and bounds["sd"].iloc[0] > 0


def test_a_level_without_claims_has_quantiles():
    """Under a Tweedie base, requesting quantiles alongside a row certain to be an extra zero would fail inside the base quantile search instead of returning 0 for that row."""
    family, own = sg.ZIT(tied=True), sg.TweedieLSS()
    theta = np.array([[1e-19, 1.0, 1.5, -0.4, 1.9], [2.0, 1.0, 1.5, -20.0, 0.0]])
    found = family.quantile(0.95, theta)
    np.testing.assert_allclose(found, [0.0, own.quantile(0.95, theta[1:, :3])[0]], rtol=1e-6)
