"""NEON: TiedZeroInflated: its likelihood against So (2024) and ZeroInflated, its fits against the
maximum of a likelihood written from the definition, and books whose level and slope have no
finite estimate. Its derivatives and functions are in test_zero_laws.py."""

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
    """NEON: made book: x on 201 points, z 0 or 1, cover 0.2 to 1 in the mean, extra zeros by
    LEVEL and SLOPE when asked; uniform draws, so the same on every platform."""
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
    """NEON: level 0, base form, Poisson: the loss of So (2024), arXiv 2307.07771, equation (17),
    plus the ln y! that it leaves out."""
    y, mu, gamma = np.array([0.0, 0.0, 1.0, 4.0]), np.array([0.07, 2.5, 0.07, 2.5]), 0.6
    odds = mu**gamma
    zero = np.log1p(odds) - np.log1p(odds * np.exp(-mu))
    above = np.log1p(odds) - gamma * np.log(mu) + mu - y * np.log(mu)
    family = sg.TiedZeroInflated(sg.PoissonLS(), "base")
    theta = np.column_stack([mu, np.zeros(4), np.full(4, gamma)])
    found = family.evaluate_natural(y, theta, _plan(family, y)).reported_log_likelihood
    np.testing.assert_allclose(-found, np.where(y == 0, zero, above + gammaln(y + 1)), rtol=1e-13)


@FORMS
@pytest.mark.parametrize("name", ["inflated Poisson", "inflated NB", "inflated Tweedie"])
def test_slope_zero_is_one_chance_for_the_book(name, form):
    """NEON: slope 0: value and base-law scores are those of ZeroInflated with a constant chance."""
    two, base, _, own, above = LAWS[name]
    y, theta, chance = np.array([above, 0.0]), np.tile(own, (2, 1)), np.full(2, 0.2)
    found, wanted = (
        kind(base, form).evaluate_natural(
            y, np.column_stack((theta, *zero)), _plan(kind(base, form), y)
        )
        for kind, zero in ((sg.TiedZeroInflated, (logit(chance), [0, 0])), (two, (chance,)))
    )
    for got, want in (
        (found.reported_log_likelihood, wanted.reported_log_likelihood),
        (found.score[:, : len(own)], wanted.score[:, : len(own)]),
    ):
        np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize("name", ["tied Poisson", "tied NB", "tied Tweedie"])
def test_a_certain_extra_zero_asks_nothing_of_the_base_law(name):
    """NEON: a zero row that is an extra zero for certain (a level without claims under a steep
    slope): its base mean E[Y] / (1 - p) is exp(600), beyond any base law's range. The binned
    fit's rows and the dense fit's natural route both serve it, value and derivatives 0; refused,
    that one row stops the whole fit."""
    kind, base, _, own, above = LAWS[name]
    family, y = kind(base, "mean"), np.array([0.0, above])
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
    """NEON: the tied law's log-likelihood from its definition; at = (1, x, z, [log size], level, slope)."""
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
    """NEON: unpenalised fit: score of the likelihood written from its definition is 0 at the
    estimates, and the covariance is the inverse of its Hessian (both by differences)."""
    frame, y = _book(COUNT[law], form)
    base = sg.PoissonLS() if law == "poisson" else sg.NegativeBinomialLS()
    model = _model(sg.TiedZeroInflated(base, form), "x", "z").fit(frame, y)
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
def test_one_predictor_is_all_a_user_writes(form):
    """NEON: level and slope need no declaration (declared, the model is the same); a row's chance
    of an extra zero follows from its own mean, offset included."""
    frame, y = _book(COUNT["nb"], form)
    family = sg.TiedZeroInflated(sg.NegativeBinomialLS(), form)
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
    # NEON: only the base form's rating tables need the chance beside them, and say where it is.
    assert ["predict_zero" in note for note in family.rating_notes] == [True] * (form == "base")
    estimate = np.array([model.coef_[f"zero_{name}:(intercept)"] for name in ("level", "slope")])
    errors = np.sqrt(np.diag(model.covariance_))[-2:]
    assert np.all(np.abs(estimate - [LEVEL, SLOPE]) < 3 * errors)
    with pytest.raises(ValueError, match="theta") as said:
        SuperLSS(family, mean()).fit(frame, y)
    assert "zero_" not in str(said.value)


# -- books whose level and slope have no finite estimate -------------------------------------------


def _beside_poisson(form, y, frame, **options):
    """NEON: the tied Poisson fit and the plain one of the same terms."""
    base = sg.PoissonLS()
    tied, own = (
        _model(family, "x", "z", **options).fit(frame, y)
        for family in (sg.TiedZeroInflated(base, form), base)
    )
    assert tied.result_.converged
    return tied, own


@FORMS
@pytest.mark.parametrize("discrete", [False, True])
def test_a_book_without_extra_zeros_gets_the_base_law(form, discrete):
    """NEON: fewer zeros than Poisson's, claims at both ends of the mean: chance runs to 0, one
    notice; predictions, intervals and effective degrees of freedom of the plain Poisson fit."""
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


@FORMS
def test_a_slope_without_an_end_stops(form):
    """NEON: no claim among the lowest means, no extra zeros elsewhere: the likelihood rises with
    the slope without end (a step in the mean). The fit stops, says so once, and the rows past the
    step keep the plain fit's predictions and intervals."""
    frame, y = _book(lambda mean: stats.binom(6, mean / 6), extra=False)
    lowest = frame["first"] <= np.quantile(frame["first"], 0.01)
    y = np.where(lowest, 0.0, y)
    tied, own = _beside_poisson(form, y, frame)
    (notice,) = tied.result_.warnings
    assert "of the 3000 rows" in notice and "the other rows keep" in notice
    assert abs(tied.coef_["zero_slope:(intercept)"]) >= 32
    rest = frame[tied.predict_zero(frame)["extra"] < 1e-6]
    assert len(rest) > 0.9 * len(frame)
    np.testing.assert_allclose(tied.predict(rest), own.predict(rest), rtol=0.02)
    some = rest.iloc[:5]
    np.testing.assert_allclose(tied.mean_interval(some), own.mean_interval(some), rtol=0.05)


def test_draws_hold_a_chance_the_data_do_not_determine():
    """NEON: a Poisson book with a finite estimate that says nothing (slope 19, error 19): rows
    whose chance is near 0 keep it in every draw, so their intervals are the plain fit's."""
    frame, y = _book(stats.poisson, extra=False)
    tied, own = _beside_poisson("base", y, frame)
    assert not tied.result_.warnings
    rest = frame[tied.predict_zero(frame)["extra"] < 1e-6].iloc[:20]
    np.testing.assert_allclose(tied.mean_interval(rest), own.mean_interval(rest), rtol=0.03)


@FORMS
def test_a_level_without_claims_leaves_the_rest_alone(form):
    """NEON: a level whose every response is 0: predicted near 0; the other rows are fitted as on
    the book without it."""
    frame, y = _book(COUNT["poisson"], form)
    frame["group"] = np.where(np.arange(len(frame)) % 10 == 0, "none", frame["group"])
    empty = (frame["group"] == "none").to_numpy()
    family = sg.TiedZeroInflated(sg.PoissonLS(), form)
    whole = _model(family, "x", cat("group")).fit(frame, np.where(empty, 0.0, y))
    rest = _model(family, "x", cat("group")).fit(frame[~empty], y[~empty])
    assert whole.result_.converged and rest.result_.converged
    assert whole.predict(frame[empty]).max() < 1e-6
    np.testing.assert_allclose(whole.predict(frame[~empty]), rest.predict(frame[~empty]), rtol=1e-4)
    for name in ("zero_level:(intercept)", "zero_slope:(intercept)"):
        assert whole.coef_[name] == pytest.approx(rest.coef_[name], abs=1e-3)
