"""Regression tests for zero-inflated and hurdle families: high-precision derivatives,
distribution functions, convergence edge cases, and agreement with two-part fits and external packages."""

from __future__ import annotations

import pickle
import re
from functools import cache, partial
from itertools import combinations_with_replacement, product
from math import prod

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats
from scipy.special import expit, logit, ndtr

import superglm as sg
from superglm import SuperLSS, cat, s
from superglm.distributional.checks.scores import crps_closed_form
from superglm.distributional.family import COMPLETE_OBSERVATION
from superglm.distributional.weights import (
    UnsupportedLikelihoodContractError,
    WeightContract,
    resolve_likelihood_weights,
)
from tests._prediction_reference import said_by

mp = pytest.importorskip("mpmath")

# -- textbook laws, in natural parameters ----------------------------------------------------------


def _poisson(y, mean):
    return y * mp.log(mean) - mean - mp.loggamma(y + 1)


def _negative_binomial(y, mean, size):
    chance = size / (size + mean)
    ways = mp.fprod((size + j) / (j + 1) for j in range(int(y)))
    return mp.log(ways) + size * mp.log(chance) + y * mp.log(1 - chance)


@cache
def _tweedie_sum(y, phi, p, _precision):
    """Evaluate the mean-independent Tweedie compound-Poisson series once per ``(y, phi, p)``."""
    shape = (2 - p) / (p - 1)
    each = (y / (phi * (p - 1))) ** shape / (phi * (2 - p))
    return mp.fsum(each**j / (mp.factorial(j) * mp.gamma(j * shape)) for j in range(1, 25))


def _tweedie(y, mean, phi, p):
    rate, scale = mean ** (2 - p) / (phi * (2 - p)), phi * (p - 1) * mean ** (p - 1)
    if y == 0:
        return -rate
    return mp.log(_tweedie_sum(y, phi, p, mp.mp.prec) / y) - rate - y / scale


def _gamma(y, mean, cv):
    shape = cv**-2
    return shape * mp.log(shape * y / mean) - shape * y / mean - mp.log(y) - mp.loggamma(shape)


def _log_normal(y, mean, sigma):
    residual = mp.log(y / mean) / sigma + sigma / 2
    return -(residual**2) / 2 - mp.log(sigma * y * mp.sqrt(2 * mp.pi))


def _log_logistic(y, median, shape):
    odds = (y / median) ** shape
    return mp.log(shape * odds / y) - 2 * mp.log(1 + odds)


# name: (wrapper, base law, its density, its parameters, a response above zero)
LAWS = {
    "inflated Poisson": (sg.ZIP, sg.PoissonLS(), _poisson, (1.4,), 3.0),
    "inflated NB": (sg.ZINB, sg.NegativeBinomialLS(), _negative_binomial, (1.4, 0.8), 2.0),
    "inflated Tweedie": (sg.ZIT, sg.TweedieLSS(), _tweedie, (1.2, 1.5, 1.6), 0.7),
    "hurdle Poisson": (sg.Hurdle, sg.PoissonLS(), _poisson, (0.9,), 1.0),
    "hurdle NB": (sg.Hurdle, sg.NegativeBinomialLS(), _negative_binomial, (1.4, 0.8), 4.0),
    "hurdle Gamma": (sg.Hurdle, sg.GammaLS(), _gamma, (2.0, 0.7), 1.1),
    "hurdle log-normal": (sg.Hurdle, sg.LogNormalLS(), _log_normal, (2.0, 0.9), 1.1),
    "hurdle log-logistic": (sg.Hurdle, sg.LogLogisticLSS(), _log_logistic, (2.0, 1.8), 1.1),
    "tied Poisson": (partial(sg.ZIP, tied=True), sg.PoissonLS(), _poisson, (1.4,), 3.0),
    "tied NB": (
        partial(sg.ZINB, tied=True),
        sg.NegativeBinomialLS(),
        _negative_binomial,
        (1.4, 0.8),
        2.0,
    ),
    "tied Tweedie": (partial(sg.ZIT, tied=True), sg.TweedieLSS(), _tweedie, (1.2, 1.5, 1.6), 0.7),
}
FORMS = [
    (name, form)
    for name, (_, base, *_) in LAWS.items()
    for form in ("mean", "base")
    if form == "base" or base.parameters[0].name == "mean"
]
SHARE = 0.35
LEVEL, SLOPE = -0.3, 0.8  # Extra-zero log-odds = LEVEL - SLOPE * log(mean).


def _zero_part_of(name):
    """Return the test evaluation point for the zero-part natural parameters."""
    return (LEVEL, SLOPE) if name.startswith("tied") else (SHARE,)


def _family(name, form):
    kind, base, *_ = LAWS[name]
    return kind(base, form) if kind is sg.Hurdle else kind(parametrisation=form)


def _inverse(link, x):
    """A default link's inverse in mpmath."""
    if isinstance(link, sg.IdentityLink):
        return x
    if isinstance(link, sg.LogLink):
        return mp.exp(x)
    if isinstance(link, sg.ZeroCloglogLink):
        return mp.exp(-mp.exp(x))
    if hasattr(link, "floor"):
        return link.floor + mp.exp(x)
    lower, upper = getattr(link, "lower", 0), getattr(link, "upper", 1)
    return lower + (mp.mpf(upper) - lower) / (1 + mp.exp(-x))


def _log_density(name, form, y, *theta):
    """The law from its definition: ``theta`` holds the family's own parameters."""
    kind, base, density, *_ = LAWS[name]
    if name.startswith("tied"):
        *theta, level, slope = theta
        theta = (*theta, 1 / (1 + mp.exp(slope * mp.log(theta[0]) - level)))
    (first, *rest), zero = theta[:-1], theta[-1]
    cut = kind is sg.Hurdle and getattr(base, "count_response", False)
    if form == "mean":
        first = first / (1 - zero)
        if cut:
            above = first
            first = mp.findroot(
                lambda m: m / (1 - mp.exp(density(0, m, *rest))) - above, float(above) - 0.3
            )
    if y > 0:
        own = density(y, first, *rest) + mp.log(1 - zero)
        return own - mp.log(1 - mp.exp(density(0, first, *rest))) if cut else own
    if kind is sg.Hurdle:
        return mp.log(zero)
    return mp.log(zero + (1 - zero) * mp.exp(density(0, first, *rest)))


def _plan(family, y, semantics="case", weights=None):
    contract = WeightContract(semantics)
    weights = resolve_likelihood_weights(weights, n_observations=len(y), contract=contract)
    return family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)


def _jets(function, at, order):
    """Return the value and packed partial derivatives up to ``order`` via central differences.

    Evaluates ``function`` on a shared lattice in 100-digit mpmath arithmetic with step ``1e-12``
    (truncation error near ``1e-24``), caching each lattice point once across all partials.
    """
    with mp.workdps(100):
        step, at = mp.mpf(10) ** -12, [mp.mpf(float(t)) for t in at]
        value = cache(lambda moves: function(*(t + m * step / 2 for t, m in zip(at, moves))))

        def partial(axes):
            total = mp.mpf(0)
            for signs in product((1, -1), repeat=len(axes)):
                moves = [0] * len(at)
                for axis, sign in zip(axes, signs):
                    moves[axis] += sign
                total += prod(signs) * value(tuple(moves))
            return float(total / step ** len(axes))

        return [np.array([partial(axes) for axes in _tuples(len(at), d)]) for d in range(order + 1)]


@pytest.mark.parametrize(
    "name, form, zero_link",
    [(*each, "logit") for each in FORMS]
    + [(*each, "cloglog") for each in FORMS if LAWS[each[0]][0] is sg.Hurdle],
)
def test_derivatives_match_the_definition(name, form, zero_link):
    family, theta = _family(name, form), (*LAWS[name][3], *_zero_part_of(name))
    links = [spec.default_link for spec in family.parameters]
    links[-1] = sg.ZeroCloglogLink() if zero_link == "cloglog" else links[-1]
    k, y = len(theta), np.array([LAWS[name][4], 0.0])
    eta = np.tile([float(link.link(np.array([t]))[0]) for link, t in zip(links, theta)], (2, 1))
    plan, axes = _plan(family, y), np.eye(k)
    pairs = list(combinations_with_replacement(range(k), 2))

    rows = family.predictor_rows(y, plan, links, False)
    stack = np.empty((len(pairs) + k, 2))
    stack[:k] = eta.T
    assert rows.evaluate(0, 0, 2, stack, 2)[0]
    natural = family.evaluate_natural(y, family_theta(links, eta), plan)
    third = [
        family.predictor_curvature_directional_derivative(
            y, eta, np.tile(axis, (2, 1)), links, plan
        )
        for axis in axes
    ]
    fourth = family.predictor_curvature_second_directional_derivative(
        y,
        eta,
        np.stack([np.tile(axes[a], (2, 1)) for a, _ in pairs]),
        np.stack([np.tile(axes[b], (2, 1)) for _, b in pairs]),
        links,
        plan,
    )
    for row, response in enumerate(y):

        def density(*point):
            theta = [_inverse(link, x) for link, x in zip(links, point)]
            return _log_density(name, form, mp.mpf(response), *theta)

        value, *wanted = _jets(density, eta[row], 4)
        found = [
            stack[len(pairs) :, row],
            -stack[: len(pairs), row],
            [-third[c][row, pairs.index((a, b))] for a, b, c in _tuples(k, 3)],
            [
                -fourth[pairs.index((c, d)), row, pairs.index((a, b))]
                for a, b, c, d in _tuples(k, 4)
            ],
        ]
        np.testing.assert_allclose(natural.reported_log_likelihood[row], value[0], rtol=1e-12)
        for got, want in zip(found, wanted, strict=True):
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-10 * max(1.0, np.abs(want).max()))


def test_a_share_near_nothing_keeps_its_digits():
    """Zero-row derivatives in a near-zero ``extra_zero`` share stay accurate so smoothing selection can drive it to zero without cancellation."""
    family, y = sg.ZIP(parametrisation="base"), np.array([0.0, 1.0])
    plan, links = _plan(family, y), [spec.default_link for spec in family.parameters]
    stack = np.tile([[np.log(0.2)], [-35.0], [0.0], [0.0], [0.0]], 2)
    assert family.predictor_rows(y, plan, links, False).evaluate(0, 0, 2, stack, 2)[0]
    wanted = np.exp(-35.0) * np.expm1(0.2)
    np.testing.assert_allclose([-stack[2, 0], stack[4, 0]], wanted, rtol=1e-12)


def _tuples(k, order):
    return combinations_with_replacement(range(k), order)


def family_theta(links, eta):
    return np.column_stack([link.inverse(eta[:, j]) for j, link in enumerate(links)])


# -- the laws' functions ---------------------------------------------------------------------------


def _frozen(base, theta):
    if isinstance(base, sg.PoissonLS):
        return stats.poisson(theta[0])
    if isinstance(base, sg.NegativeBinomialLS):
        return stats.nbinom(theta[1], theta[1] / (theta[1] + theta[0]))
    if isinstance(base, sg.GammaLS):
        return stats.gamma(theta[1] ** -2, scale=theta[0] * theta[1] ** 2)
    return stats.lognorm(theta[1], scale=theta[0] * np.exp(-(theta[1] ** 2) / 2))


@pytest.mark.parametrize("name", [n for n in LAWS if n[-7:] not in ("Tweedie", "ogistic")])
def test_functions_match_the_whole_law(name):
    kind, base, _, own, _ = LAWS[name]
    law, level = _frozen(base, own), np.array([0.2, 0.5, 0.9, 0.999])
    if base.count_response if hasattr(base, "count_response") else False:
        y = np.arange(400.0)
        chance = law.pmf(y)
        if kind is sg.Hurdle:
            chance[0] = 0.0
        chance = (1 - SHARE) * chance / chance.sum()
        chance[0] += SHARE
        below = np.cumsum(chance)
        mean = y @ chance
        variance, points = y**2 @ chance - mean**2, np.array([0.0, 1.0, 3.0, 6.0])
        wanted, quantile = below[points.astype(int)], y[np.searchsorted(below, level)]
        score = [np.sum((below - (y >= at)) ** 2) for at in points]
    else:
        mean, points = (1 - SHARE) * law.mean(), np.array([0.0, 0.3, 1.0, 6.0])
        variance = (1 - SHARE) * (law.var() + law.mean() ** 2) - mean**2
        wanted = SHARE + (1 - SHARE) * law.cdf(points)
        quantile = np.where(level <= SHARE, 0.0, law.ppf((level - SHARE) / (1 - SHARE)))
        quantile = np.nan_to_num(quantile)
        below = lambda x: SHARE + (1 - SHARE) * law.cdf(x)  # noqa: E731
        score = [
            integrate.quad(lambda x: below(x) ** 2, 0.0, at, epsabs=1e-13)[0]
            + integrate.quad(lambda x: (1 - below(x)) ** 2, at, np.inf, epsabs=1e-13)[0]
            for at in points
        ]
    for form, first in (("mean", mean), ("base", own[0])):
        # Choose zero_level so the tied extra-zero probability equals SHARE at this mean.
        tied = name.startswith("tied")
        zero = (logit(SHARE) + SLOPE * np.log(first), SLOPE) if tied else (SHARE,)
        family, theta = _family(name, form), np.tile([first, *own[1:], *zero], (4, 1))
        close = lambda got, want: np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)  # noqa: E731
        close(family.default_prediction(theta), mean)
        close(family.variance(theta), variance)
        close(family.zero_chances(theta)["zero"], wanted[0])
        close(family.cdf(points, theta), wanted)
        close(family.survival(points, theta), 1 - wanted)
        close(family.quantile(level, theta), quantile)
        close(family.cdf_left_limit(np.zeros(4), theta), 0.0)
        close(crps_closed_form(family, points, theta), score)


# -- fits ------------------------------------------------------------------------------------------


def _book(law, n=3000, extra=True, seed=20261225):
    """Generate a platform-independent synthetic dataset with a factor, a 201-point covariate (lossless under binning) and optional extra zeros."""
    draws = np.random.default_rng(seed).random((4, n))
    x, group = np.round(2 * draws[0] - 1, 2), (3 * draws[1]).astype(int)
    mean = np.exp(0.5 + np.array([0.0, 0.5, -0.4])[group] + 0.5 * np.sin(2 * x))
    y = law(mean).ppf(draws[2])
    share = expit(-0.4 + np.array([0.0, 0.6, 0.2])[group] - 0.7 * x)
    frame = pd.DataFrame({"x": x, "group": np.array(["a", "b", "c"])[group]})
    return frame, np.where(extra & (draws[3] < share), 0.0, y)


def _model(family, mean, zero, **options):
    parts = [family.mean(*mean())] if family.base.parameters[0].name == "mean" else []
    for spec in family.parameters[len(parts) : -1]:
        parts.append(getattr(family, {"cv": "scale", "sigma": "scale"}.get(spec.name, spec.name))())
    helper = family.zero if isinstance(family, sg.Hurdle) else family.extra_zero
    return SuperLSS(family, *parts, helper(*zero()), **options)


COUNT = {"poisson": stats.poisson, "nb": lambda mean: stats.nbinom(2.0, 2.0 / (2.0 + mean))}
POINTS = pd.DataFrame({"x": [0.0, 0.9, -0.5], "group": ["a", "b", "c"]})


@pytest.mark.parametrize(
    "family, law",
    [
        (sg.ZIP(), COUNT["poisson"]),
        (sg.ZINB(), COUNT["nb"]),
        (sg.Hurdle(sg.PoissonLS()), COUNT["poisson"]),
        (sg.Hurdle(sg.NegativeBinomialLS()), COUNT["nb"]),
        (sg.Hurdle(sg.GammaLS()), lambda mean: stats.gamma(2.0, scale=mean / 2.0)),
    ],
    ids=lambda value: repr(value) if hasattr(value, "base") else "",
)
def test_both_means_are_one_model_of_a_factor(family, law):
    """With the same single factor in both parts, ``mean`` and ``base`` parametrisations fit the same model and return identical predictions."""
    frame, y = _book(law)
    group = lambda: [cat("group")]  # noqa: E731
    fits = [
        _model(type(family)(family.base, form), group, group).fit(frame, y)
        for form in ("mean", "base")
    ]
    assert all(fit.result_.converged and not fit.result_.warnings for fit in fits)
    likelihoods = [fit.result_.log_likelihood for fit in fits]
    np.testing.assert_allclose(*likelihoods, rtol=1e-9)
    np.testing.assert_allclose(*(fit.predict(frame) for fit in fits), rtol=1e-5)
    # E[Y] is each level's own average for a law whose mean is fitted exactly.
    level = frame["group"].map(pd.Series(y).groupby(frame["group"]).mean())
    if isinstance(family.base, sg.PoissonLS | sg.GammaLS):
        np.testing.assert_allclose(fits[0].predict(frame), level, rtol=1e-5)


@pytest.mark.parametrize("discrete", [False, True])
def test_a_hurdle_is_two_separate_models(discrete):
    frame, y = _book(lambda mean: stats.gamma(2.0, scale=mean / 2.0))
    terms = lambda: [cat("group"), s("x", boundary=(-1.0, 1.0))]  # noqa: E731
    whole = _model(sg.Hurdle(sg.GammaLS(), "base"), terms, terms, discrete=discrete)
    whole.fit_reml(frame, y)
    above, base = y > 0, sg.GammaLS()
    amounts = SuperLSS(base, base.mean(*terms()), base.scale(), discrete=discrete)
    amounts.fit_reml(frame[above], y[above])
    zero = sg.SuperGLM("binomial", terms=terms(), discrete=discrete)
    zero.fit_reml(frame, (~above).astype(float))
    eta, errors = whole.predict_link(frame, se_fit=True)
    own_eta, own_errors = amounts.predict_link(frame, se_fit=True)
    np.testing.assert_allclose(eta[own_eta.columns], own_eta, atol=1e-4)
    np.testing.assert_allclose(errors[own_eta.columns], own_errors, rtol=1e-3)
    np.testing.assert_allclose(expit(eta["zero"]), zero.predict(frame), rtol=1e-3)
    np.testing.assert_allclose(
        whole.predict(frame), amounts.predict(frame) * (1 - zero.predict(frame)), rtol=1e-3
    )


@pytest.mark.parametrize(
    "family, law, discrete",
    [
        (sg.ZIP(), COUNT["poisson"], True),
        (sg.Hurdle(sg.GammaLS()), lambda mean: stats.gamma(2.0, scale=mean / 2.0), False),
    ],
    ids=["inflated", "hurdle"],
)
def test_both_parts_take_every_kind_of_term(family, law, discrete):
    """Both parts accept monotone-constrained curves with missing-value levels, random effects and factor-smooth interactions without breaking convergence."""
    frame, y = _book(law)
    frame["dealer"] = [f"d{i % 40}" for i in range(len(frame))]
    frame["age"] = frame["x"].where(np.arange(len(frame)) % 10 > 0)

    def mean():
        rising = sg.Constraint.fit.increasing
        return [s("age", k=7, missing="level", constraint=rising), cat("group"), sg.re("dealer")]

    def zero():
        x, group = s("x", k=6), cat("group")
        return [x, group, sg.interaction(x, group)]

    model = _model(family, mean, zero, discrete=discrete).fit_reml(frame, y)
    assert model.result_.converged
    assert model.predict(frame).mean() == pytest.approx(y.mean(), rel=0.02)
    grid = frame.iloc[[1] * 30].assign(age=np.linspace(-1.0, 1.0, 30))
    assert np.all(np.diff(model.predict(grid)) >= -1e-10)


@pytest.mark.parametrize("form", ["mean", "base"])
def test_a_book_without_extra_zeros_gets_the_base_law(form):
    """When counts have fewer zeros than Poisson predicts, ``ZIP()`` converges to the plain Poisson fit with one notice."""
    frame, y = _book(lambda mean: stats.binom(6, mean / 6), extra=False)
    terms = lambda: [cat("group"), s("x")]  # noqa: E731
    base = sg.PoissonLS()
    own = SuperLSS(base, base.mean(*terms())).fit_reml(frame, y)
    whole = _model(sg.ZIP(parametrisation=form), terms, terms).fit_reml(frame, y)
    assert whole.result_.converged
    (notice,) = whole.result_.warnings
    assert "extra zeros" in notice
    np.testing.assert_allclose(whole.predict(frame), own.predict(frame), rtol=1e-3)
    assert whole.predict_zero(frame)["extra"].max() < 1e-3
    np.testing.assert_allclose(whole.mean_interval(POINTS), own.mean_interval(POINTS), rtol=0.02)


@pytest.mark.parametrize(
    "family, law",
    [
        (sg.ZIP(), COUNT["poisson"]),
        (sg.Hurdle(sg.PoissonLS()), COUNT["poisson"]),
        (sg.Hurdle(sg.PoissonLS(), "mean"), COUNT["poisson"]),
        (sg.Hurdle(sg.GammaLS()), lambda mean: stats.gamma(2.0, scale=mean / 2.0)),
    ],
    ids=["inflated", "counts", "counts by E[Y]", "amounts"],
)
def test_a_level_of_zeros_alone_is_predicted_near_zero(family, law):
    """An all-zero factor level predicts near zero and triggers only the separation warning rather than a dropped-direction warning."""
    frame, y = _book(law)
    level = (frame["group"] == "c").to_numpy()
    terms = lambda: [cat("group"), s("x")]  # noqa: E731
    model = _model(family, terms, terms).fit_reml(frame, np.where(level, 0.0, y))
    assert model.result_.converged
    assert model.predict(frame)[level].max() < 1e-3 * y.mean()
    # Separation warning names the all-zero level; no dropped-direction warning should fire alongside it.
    assert not any("dropped" in text for text in model.result_.warnings)


@pytest.mark.parametrize("base", [sg.PoissonLS(), sg.NegativeBinomialLS()], ids=["poisson", "nb"])
def test_a_level_whose_counts_above_zero_are_all_one_leaves_the_step(base):
    """Pin that a base-form count hurdle beside a low-weight level whose positive counts are all 1
    converges, warns naming the level, withholds its ``mean`` standard error (``NaN``), emits no
    dropped-direction warning and keeps a finite prediction interval; without ``vanishes_at_walls``
    covering ``mean`` or the zero-curvature check in ``_disclosures``, the fit either reports a
    huge finite standard error (1e5 or more) or emits misleading collinear-column advice.

    The level's rows carry case weight ``1e-4`` so its effect is zeroed out of the step while its
    fitted ``mean`` still exceeds ``_UNSEEN``, exercising the curvature branch of ``_disclosures``.
    """
    frame, y = _book(COUNT["poisson"])
    level = (frame["group"] == "c").to_numpy()
    y = np.where(level, np.minimum(y, 1.0), y)
    terms = lambda: [cat("group"), s("x")]  # noqa: E731
    with pytest.warns(sg.SeparationWarning, match="'mean:group' 'c'"):
        model = _model(sg.Hurdle(base), terms, terms, weight_semantics="case")
        model.fit_reml(frame, y, sample_weight=np.where(level, 1e-4, 1.0))
    assert model.result_.converged
    effect = model.term_inference("mean", "group")
    assert np.isnan(effect.se[list(effect.levels).index("c")])
    assert not any("dropped" in text for text in model.result_.warnings)
    at = frame[level].iloc[:1]
    low, high = model.mean_interval(at)[["mean_lower", "mean_upper"]].to_numpy()[0]
    assert low < model.predict(at)[0] < high < 1.01


def test_a_crossed_cell_whose_counts_above_zero_are_all_one_is_named():
    """Pin that a crossed cell whose positive counts are all 1 is named in ``SeparationWarning``
    and produces no dropped-direction warning; without scanning interactions alongside main
    effects, the cell would have no finite estimate and go unmentioned.
    """
    frame, y = _book(COUNT["poisson"])
    frame["side"] = np.where(frame["x"] > -0.3, "right", "left")
    y = np.where((frame["group"] == "c") & (frame["side"] == "left"), np.minimum(y, 1.0), y)
    group, side = cat("group"), cat("side")
    mean = lambda: [group, side, sg.interaction(group, side), s("x")]  # noqa: E731
    with pytest.warns(sg.SeparationWarning, match="'mean:group:side' .*'c' x 'left'"):
        model = _model(sg.Hurdle(sg.PoissonLS()), mean, lambda: []).fit_reml(frame, y)
    assert not any("dropped" in text for text in model.result_.warnings)


@pytest.mark.parametrize(
    "ones, column", [(True, "x"), pytest.param(False, "far", marks=pytest.mark.pins_behaviour)]
)
def test_a_reference_level_of_ones_gets_no_advice_on_collinear_columns(ones, column):
    """Pin that a reference level whose positive counts are all 1 emits ``SeparationWarning``
    without a dropped-direction warning, and emits no ``SeparationWarning`` when
    ``intercept=False`` fixes its mean; without the ``_UNSEEN`` exclusion in ``_disclosures``, a
    reference level of ones triggers misleading dropped-direction advice.

    The ``pins_behaviour`` control pins that a genuinely near-collinear column alongside healthy
    levels still triggers the dropped-direction warning.
    """
    frame, y = _book(COUNT["poisson"])
    y = np.where(ones & (frame["group"] == "c"), np.minimum(y, 1.0), y)
    frame["far"] = 1e9 + frame["x"]
    law, terms = sg.Hurdle(sg.PoissonLS()), [cat("group", base="c"), column]
    model, told = said_by(lambda: SuperLSS(law, mean=terms).fit_reml(frame, y))
    assert any("'mean:group' 'c'" in str(each) for each in told) == ones
    assert any("dropped" in text for text in model.result_.warnings) != ones
    fixed = SuperLSS(law, law.mean(*terms, intercept=False))
    _, told = said_by(lambda: fixed.fit_reml(frame, y))
    assert not any(isinstance(each, sg.SeparationWarning) for each in told)


@pytest.mark.parametrize("kind", ["factor", "number"])
def test_a_blank_read_as_the_average_can_give_a_level_of_ones_an_estimate(kind):
    """Pin that under ``missing="average"`` a ``Categorical`` level or two-value ``Numeric``
    value whose own positive counts are all 1 is not named as separated when a blank row has a
    count above 1 (and is still refused when blank counts are at most 1); without checking
    averaged blank rows, a fit with a finite estimate would warn or be refused under
    ``separation="error"``.
    """
    frame = pd.DataFrame({"g": ["a"] * 4 + ["b"] * 2 + [None] * 2})
    if kind == "number":
        frame["g"] = frame["g"].map({"a": 0.0, "b": 1.0})
    y = np.array([0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 0.0, 3.0])
    spec = sg.Categorical if kind == "factor" else sg.Numeric
    terms = [sg.term("g", spec(missing="average"))]
    fitted = lambda y: SuperLSS(  # noqa: E731
        sg.Hurdle(sg.PoissonLS()), mean=terms, separation="error"
    ).fit(frame, y)
    model, told = said_by(lambda: fitted(y))
    assert model.result_.converged and not told
    assert model.predict_parameters(frame)["mean"][4] > 0.1
    with pytest.raises(sg.SeparationError, match="'mean:g'"):
        fitted(np.minimum(y, [9, 9, 9, 9, 9, 9, 9, 1]))


@pytest.mark.parametrize("term", ["group", "flag", "rank"])
def test_separation_says_what_a_level_of_ones_does(term):
    """Pin that ``separation`` refuses (``"error"``), warns at the caller's line (``"warn"``) or
    silences (``"ignore"``) categorical levels, two-value numeric columns and
    ``OrderedCategorical`` specials whose positive counts are all 1; without routing through
    ``apply_separation_policy`` and ``_scan_design_cells``, these policies or term types would be
    missed or warnings would point inside ``superglm``.
    """
    frame, y = _book(COUNT["poisson"])
    level = frame["group"] == "c"
    frame["flag"] = level.astype(float)
    order = ["low", "fair", "good", "high"]
    frame["rank"] = pd.cut(frame["x"], 4, labels=order).astype(str).where(~level, "none")
    ranks = sg.OrderedCategorical(order=order, specials=["none"])
    on = {"group": cat("group"), "flag": "flag", "rank": sg.term("rank", ranks)}[term]

    def fitted(policy):
        model = SuperLSS(sg.Hurdle(sg.PoissonLS()), mean=[on], separation=policy)
        return model.fit_reml(frame, np.where(level, np.minimum(y, 1.0), y))

    with pytest.raises(sg.SeparationError, match=f"'mean:{term}'"):
        fitted("error")
    with pytest.warns(sg.SeparationWarning, match=f"'mean:{term}'") as told:
        assert fitted("warn").result_.converged
    assert told[0].filename == __file__
    assert not said_by(lambda: fitted("ignore"))[1]


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize(
    "family, said",
    [
        (sg.ZIP(), "no extra zeros in 1988 of the 3000 rows"),
        (sg.ZIP(parametrisation="base"), "no extra zeros in 1988 of the 3000 rows"),
        (sg.Hurdle(sg.GammaLS()), "no response is zero in 1988 of the 3000 rows"),
    ],
    ids=["inflated", "base", "hurdle"],
)
def test_a_chance_of_zero_that_ran_to_nothing(family, said, discrete):
    """When only one level has zeros or extra zeros, the notice counts the remaining rows and predictive draws hold those probabilities at their fitted boundary."""
    counts = lambda mean: stats.binom(6, mean / 6)  # noqa: E731  # fewer zeros than a Poisson law's
    law = counts if family.count_response else lambda mean: stats.gamma(2.0, scale=mean / 2.0)
    frame, y = _book(law, extra=False)
    some = (frame["group"] == "b").to_numpy() & (np.arange(len(frame)) % 3 == 0)
    group = lambda: [cat("group")]  # noqa: E731
    model = _model(family, group, group, discrete=discrete).fit_reml(frame, np.where(some, 0.0, y))
    assert model.result_.converged
    (notice,) = model.result_.warnings
    assert said in notice
    mean, drawn = model.predict(POINTS), model.posterior_predictive(POINTS, n_draws=4000)
    np.testing.assert_allclose(np.mean(drawn, axis=0), mean, rtol=0.05)
    interval = model.mean_interval(POINTS)
    np.testing.assert_allclose(interval, np.tile(mean[:, None], 3), rtol=0.1)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(("link", "slope"), [("logit", 6.0), ("probit", 2.0)])
@pytest.mark.parametrize(
    "family",
    [sg.Hurdle(sg.GammaLS(), parametrisation="base"), sg.ZIP(parametrisation="base")],
    ids=["hurdle", "inflated"],
)
def test_the_far_end_of_a_slope_is_not_a_level_without_zeros(family, link, slope):
    """Pins that a well-estimated slope whose zero probability falls below 1e-15 emits no boundary warning.

    Mutation check: evaluating the link's tail rate at the clipped probability instead of the linear predictor warns spuriously.
    """
    rng = np.random.default_rng(101)
    frame = pd.DataFrame({"x": rng.uniform(-10.0, 4.0, 2000)})
    chance = {"logit": expit, "probit": ndtr}[link](1.0 + slope * frame["x"].to_numpy())
    y = rng.poisson(4.0, 2000) if family.count_response else rng.gamma(4.0, 2.5, 2000)
    name = "extra_zero" if family.count_response else "zero"
    own = getattr(family, name)("x", link=link)
    model = SuperLSS(family, family.mean(), own).fit(
        frame, np.where(rng.random(2000) < chance, 0, y)
    )
    assert model.predict_parameters(frame)[name].min() < 1e-15
    assert model.coef_[f"{name}:x"] == pytest.approx(slope, rel=0.25)
    assert not model.result_.warnings


def test_every_row_of_a_level_without_zeros_is_counted_beside_a_slope():
    """Checks that a zero-free ward beside an age slope under cloglog counts all 240 rows, including rows rounded to 0.

    Mutation check: taking the maximum of pressed and clipped rows instead of ``pressed + lost`` counts only 211.
    """
    rng = np.random.default_rng(407)
    age, ward = rng.uniform(-1.0, 1.0, 1200), np.arange(1200) < 240
    frame = pd.DataFrame({"age": age, "ward": np.where(ward, "day", "general")})
    zero = ~ward & (rng.random(1200) < np.exp(-np.exp(0.1 + 2.5 * age)))
    law = sg.Hurdle(sg.GammaLS(), parametrisation="base")
    model = SuperLSS(law, law.mean(), law.zero("age", cat("ward"), link="cloglog"))
    model.fit(frame, np.where(zero, 0.0, rng.gamma(6.0, 1.0, 1200)))
    assert any("in 240 of the 1200 rows" in note for note in model.result_.warnings)


def test_a_level_without_a_claim_lets_the_smoothing_end():
    """A smooth term alongside a separated all-zero level still converges under REML rather than rejecting its exact face due to drift across refits."""
    frame, y = _book(lambda mean: stats.poisson(np.full_like(mean, 0.3)), extra=False)
    base = sg.PoissonLS()
    model = SuperLSS(base, base.mean(s("x"), cat("group")))
    model.fit_reml(frame, np.where(frame["group"] == "c", 0.0, y))
    assert model.result_.converged


def test_counts_of_a_poisson_law_have_no_size():
    """When counts show no overdispersion beyond Poisson, a wrapped ``NegativeBinomialLS`` converges to the Poisson predictions and reports the Poisson-limit notice."""
    frame, y = _book(COUNT["poisson"], extra=False, seed=20261226)
    terms = lambda: [s("x"), cat("group")]  # noqa: E731
    fits = [
        _model(sg.Hurdle(base), terms, terms).fit_reml(frame, y)
        for base in (sg.NegativeBinomialLS(), sg.PoissonLS())
    ]
    assert all(fit.result_.converged for fit in fits)
    np.testing.assert_allclose(*(fit.predict(frame) for fit in fits), rtol=1e-3)
    family = fits[0].family
    assert family.limit_row_count(np.array([[1.0, 2.0**41, 0.5], [1.0, 9.0, 0.5]]), None) == (1, 1)
    assert "PoissonLS" not in family.limit_row_disclosure(1, 2, True)
    notice = family.limit_row_disclosure(2, 2, True)
    assert "Hurdle(PoissonLS())" in notice and set(fits[0].result_.warnings) <= {
        family.limit_row_disclosure(len(y), len(y), True)
    }


def _few_extra_zeros(seed):
    """Fit ``ZIP`` to 1,000 simulated Poisson counts with a smooth and 40 random-effect groups."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"x": rng.random(1000)})
    frame["u"] = [f"u{k:02d}" for k in rng.integers(0, 40, 1000)]
    group = rng.normal(0.0, 0.3, 40)[frame["u"].str[1:].astype(int)]
    y = rng.poisson(np.exp(np.sin(3.0 * frame["x"]) + group)).astype(float)
    return frame, SuperLSS(sg.ZIP(), mean=[s("x", k=8), sg.re("u")]).fit_reml(frame, y)


def test_a_small_share_of_extra_zeros_is_an_estimate():
    """A small estimated extra-zero share (0.0054) with a finite error must not warn of no extra zeros or freeze its interval."""
    frame, model = _few_extra_zeros(7)
    assert model.result_.converged and not model.result_.warnings
    share = model.predict_parameters(frame[:1])["extra_zero"].iloc[0]
    assert share == pytest.approx(0.0054, abs=5e-4)
    row = model.posterior_bounds(frame[:1], ("parameter", "extra_zero")).iloc[0]
    assert row["lower"] < 0.5 * share and row["upper"] > 2.0 * share


def test_an_interval_that_draws_keep_at_the_fit_says_so():
    """When draws hold a loosely determined extra-zero share at the fit (zero-width interval), ``posterior_bounds()`` must warn."""
    frame, model = _few_extra_zeros(1)
    with pytest.warns(
        UserWarning, match="1 row kept at the fitted extra_zero in every draw"
    ) as told:
        row = model.posterior_bounds(frame[:1], ("parameter", "extra_zero")).iloc[0]
    # Constant extra-zero share has no predictor terms; advise comparing with a simpler family.
    assert "terms" not in str(told[0].message) and "simpler family" in str(told[0].message)
    assert row["lower"] == row["upper"] == pytest.approx(row["estimate"])


# -- where the data leave a part open --------------------------------------------------------------

GAMMA = lambda mean: stats.gamma(2.0, scale=mean / 2.0)  # noqa: E731


def _zero_part(fitted, frame):
    """Return the zero predictor's fitted linear predictor and standard error arrays."""
    return [table["zero"].to_numpy() for table in said_by(lambda: _links(fitted, frame))[0]]


def _links(fitted, frame):
    return fitted.predict_link(frame, se_fit=True)


def _thin(law, extra):
    """Build a grouped dataset with sparse levels for ``FactorSmooth`` checks.

    Group ``ten`` has 10 positive rows in 90, ``zeros`` has none in 60, and ``full`` has no
    zeros in 40.
    """
    frame, y = _book(law, 1500, extra=extra)
    frame.loc[:189, "group"] = np.repeat(["ten", "zeros", "full"], [90, 60, 40])
    y[:150][np.arange(150) % 9 != 0], y[90:150] = 0.0, 0.0
    y[:90:9], y[150:190] = np.maximum(y[:90:9], 1.0), np.maximum(y[150:190], 1.0)
    return frame, y


def _curves():
    return [s("x"), sg.interaction(sg.FactorSmooth("x", group="group", basis="sz"))]


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("form", ["mean", "base"])
def test_a_small_groups_chance_of_a_zero_is_the_binary_models(form, discrete):
    """Groups without zeros or positive rows must drop their own ``sz`` curve in a hurdle's zero
    predictor and match ``SuperGLM("binomial")`` in base form.

    Without this, sparse groups keep unstable curves or yield non-finite predictive draws and
    mean intervals.
    """
    frame, y = _thin(GAMMA, True)
    model = _model(sg.Hurdle(sg.GammaLS(), form), _curves, _curves, discrete=discrete)
    binary = sg.SuperGLM("binomial", terms=_curves())
    (_, _), said = said_by(
        lambda: (
            model.fit_reml(frame, y),
            binary.fit_reml(frame, (y == 0.0).astype(float), reml_tol=1e-9),
        )
    )
    assert model.result_.converged
    (text,) = (str(text) for text in said if "'zero:x:group:sz': 2 of 6" in str(text))
    assert "'full'" in text  # Without a zero, as ``zeros`` is without a response above zero.
    if form == "base":  # Its zero part shares nothing with the mean.
        (want, errors), _ = said_by(lambda: binary.predict_link(frame, se_fit=True))
        eta, own = _zero_part(model, frame)
        np.testing.assert_allclose(eta, want, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(own, errors, rtol=1e-3)
    few = frame.iloc[[0, 95, 160]]
    drawn, _ = said_by(lambda: model.posterior_predictive(few, 200))
    interval, _ = said_by(lambda: model.mean_interval(few))
    assert np.isfinite(drawn).all() and np.isfinite(interval["mean"]).all()


@pytest.mark.parametrize("form", ["mean", "base"])
def test_a_small_group_of_an_inflated_law_has_no_curve_of_its_extra_zeros(form):
    """In ``ZIP``, a group with only ten positive responses must also drop its own
    ``extra_zero`` curve because only some of its zeros are structural.

    Otherwise sparse groups fit spurious ``extra_zero`` curves instead of shrinking to a level.
    """
    frame, y = _thin(COUNT["poisson"], True)
    model = _model(sg.ZIP(parametrisation=form), _curves, _curves)
    _, said = said_by(lambda: model.fit_reml(frame, y))
    assert model.result_.converged
    assert sum("'extra_zero:x:group:sz': 3 of 6" in str(text) for text in said) == 1


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize(
    "family, law",
    [
        (sg.Hurdle(sg.GammaLS()), GAMMA),
        (sg.Hurdle(sg.PoissonLS()), COUNT["poisson"]),
        (sg.ZIP(), COUNT["poisson"]),
    ],
    ids=["amounts", "counts", "inflated"],
)
def test_a_number_and_a_level_without_a_claim_in_both_parts(family, law, discrete):
    """Rows hitting both an all-zero factor level and an all-zero numeric value must converge,
    warn once per call, and leave unaffected rows' predictions and intervals unchanged.

    Without this, stacked boundary effects can fail validation, distort other rows, or emit
    repeated warnings.
    """
    frame, y = _book(law, 2000)
    frame["code"] = np.where(np.arange(2000) % 25 == 0, 1.0 + (np.arange(2000) % 50 == 0), 0.0)
    gone = (frame["group"] == "c").to_numpy() | (frame["code"] > 0).to_numpy()
    y[gone] = 0.0
    terms = lambda *code: lambda: [s("x"), cat("group"), *code]  # noqa: E731
    model, others = (
        _model(family, terms(*code), terms(*code), discrete=discrete) for code in (["code"], [])
    )
    _, said = said_by(lambda: model.fit_reml(frame, y))
    others.fit_reml(frame[~gone], y[~gone])
    assert model.result_.converged and others.result_.converged
    (text,) = map(str, said)
    parts = [
        f"'{p.name}:{term}'"
        for p in family.parameters
        if p.role in ("mean", "zero")
        for term in ("group", "code")
    ]
    assert all(text.count(part) >= 1 for part in parts)
    rest = frame[~gone]
    for ask in ("predict", "predict_zero"):
        found, told = said_by(lambda ask=ask: getattr(model, ask)(frame))
        assert len(told) == 1 and "code" in str(told[0])
        np.testing.assert_allclose(found[~gone], getattr(others, ask)(rest), rtol=1e-3)
        assert (
            (found[gone].max() < 1e-3) if ask == "predict" else (found["zero"][gone].min() > 0.999)
        )
    interval, (told,) = said_by(lambda: model.mean_interval(frame))
    assert "cannot tell apart" not in str(told) and interval.loc[gone, "mean_lower"].isna().all()
    np.testing.assert_allclose(interval[~gone], others.mean_interval(rest), rtol=0.05)
    drawn, told = said_by(lambda: model.posterior_predictive(frame, 50))
    assert len(told) == 1 and np.all(drawn[:, gone] == 0.0)


def test_a_number_without_a_claim_in_the_zero_part_alone():
    """An all-zero numeric value appearing only in the zero predictor must produce ``NaN``
    interval bounds with a warning on those rows rather than a falsely tight interval."""
    frame, y = _book(GAMMA, 1500)
    frame["code"] = np.where(np.arange(1500) % 25, 0.0, 1.0)
    gone = frame["code"].to_numpy() > 0
    model = _model(sg.Hurdle(sg.GammaLS(), "base"), lambda: [], lambda: ["code"])
    said_by(lambda: model.fit(frame, np.where(gone, 0.0, y)))
    interval, (told,) = said_by(lambda: model.mean_interval(frame))
    assert "responses are all 0" in str(told)
    np.testing.assert_array_equal(interval["mean_upper"].isna(), gone)


@pytest.mark.parametrize("unit", [1.0, 10_000.0])
def test_a_columns_unit_changes_no_chance(unit):
    """Rescaling a covariate column must leave zero-part predictions and standard errors
    unchanged.

    Otherwise a small-unit rate column loses its effect when its raw curvature falls below the
    wall-dropping threshold.
    """
    y = np.r_[np.zeros(20), [1.0, 2.0] * 40, np.zeros(80), [1.0, 2.0] * 10]
    frame = pd.DataFrame({"rate": np.repeat([2e-5, 1.2e-4], 100) * unit})
    model = _model(sg.Hurdle(sg.PoissonLS()), lambda: [], lambda: ["rate"]).fit(frame, y)
    np.testing.assert_allclose(model.predict_zero(frame)["zero"], np.repeat([0.2, 0.8], 100))
    np.testing.assert_allclose(_zero_part(model, frame)[1], 0.25, rtol=1e-6)


def test_a_chance_inside_its_range_is_drawn_however_loose():
    """An interior zero-part probability must stay drawn even when its link standard error
    exceeds 2, so mean intervals and parameter bounds keep its uncertainty rather than collapsing."""
    y = np.r_[np.zeros(90), np.ones(9), 2.0]
    frame = pd.DataFrame({"id": range(100)})
    model = _model(sg.ZIP(parametrisation="base"), lambda: [], lambda: []).fit(frame, y)
    drawn = model.posterior_draws(n_draws=4000).coefficients
    means = np.exp(drawn[:, 0]) * expit(-drawn[:, 1])
    interval = model.mean_interval(frame[:1])[["mean_lower", "mean_upper"]]
    np.testing.assert_allclose(interval.iloc[0], np.quantile(means, [0.025, 0.975]), rtol=1e-9)
    share = model.posterior_bounds(frame[:1], ("parameter", "extra_zero"))
    assert share["sd"].item() > 0.3


@pytest.mark.parametrize("curves", (0, 1))
def test_a_region_whose_counts_above_zero_are_all_ones_has_an_interval(curves):
    """Pin that a base-form count hurdle beside a level whose positive counts are all 1 names
    the level at fit time and returns finite mean intervals and predictive draws after both
    ``fit`` and ``fit_reml``; without holding or fixing the undetermined level's effect while
    drawing the zero probability, intervals would distort or predictive draws would fail.

    After ``fit``, the base ``mean`` is held fixed at its boundary with a draw warning; after
    ``fit_reml``, the level's effect has zero variance in draws, so no draw warning is emitted.
    """
    y = np.r_[np.zeros(180), np.ones(15), np.full(5, 2.0), np.zeros(90), np.ones(10)]
    frame = pd.DataFrame({"region": np.repeat(["main", "small"], [200, 100])})
    frame["x"] = np.arange(300) % 7 / 7.0
    model = _model(
        sg.Hurdle(sg.PoissonLS()), lambda: [cat("region"), *[s("x")] * curves], lambda: []
    )
    _, told = said_by(lambda: (model.fit_reml if curves else model.fit)(frame, y))
    assert "'mean:region' 'small'" in str(told[0])
    small = frame[-1:]
    eta, error = (table["zero"].item() for table in _links(model, small))
    # After fit_reml, zeroed data curvature gives the level's effect zero draw variance, so
    # open_at_an_end neither holds the row nor emits the draw warning.
    kept = ["1 row kept at the fitted mean"] * (1 - curves)
    interval, told = said_by(lambda: model.mean_interval(small))
    assert all(words in str(said) for words, said in zip(kept, told, strict=True))
    assert interval["mean"].item() == pytest.approx(0.1, rel=1e-5)
    ends = expit([-eta - 1.96 * error, -eta + 1.96 * error])
    np.testing.assert_allclose(interval[["mean_lower", "mean_upper"]].iloc[0], ends, rtol=0.03)
    drawn, told = said_by(lambda: model.posterior_predictive(small, 2000))
    assert all(words in str(said) for words, said in zip(kept, told, strict=True))
    assert set(np.unique(drawn)) == {0.0, 1.0} and drawn.mean() == pytest.approx(0.1, abs=0.03)


def test_the_search_for_smoothing_parameters_starts_at_one():
    """Automatic REML smoothing on zero-inflated and hurdle models must start at lambda 1.0
    rather than 0.1, avoiding early zero-part separation that can stall the first fit."""
    frame, y = _book(COUNT["poisson"], 1500)
    curve = lambda: [s("x")]  # noqa: E731
    model = _model(sg.ZIP(), curve, curve).fit_reml(frame, y)
    first = model._require_fitted().smoothing.history[0]
    assert set(first.lambdas_before.values()) == {1.0}


def test_a_pairing_the_book_never_told_apart_has_no_interval():
    """Predicting an unseen combination of collinear zero-part factors must return ``NaN``
    interval bounds with a warning on that row while keeping intervals on seen pairings."""
    frame = pd.DataFrame({"region": ["north", "south"] * 300, "channel": ["agent", "web"] * 300})
    y = np.where(frame["region"] == "north", np.arange(600) % 6 // 2, np.arange(600) % 6 // 4)
    pair = lambda: [cat("region"), cat("channel")]  # noqa: E731
    model = _model(sg.Hurdle(sg.PoissonLS()), lambda: [], pair).fit(frame, y.astype(float))
    new = pd.DataFrame({"region": ["north", "north"], "channel": ["agent", "web"]})
    interval, (told,) = said_by(lambda: model.mean_interval(new))
    assert "'region', 'channel'" in str(told)
    assert interval["mean_upper"].isna().tolist() == [False, True]


def test_the_blank_rows_of_a_hurdles_zero_part_follow_the_binary_models_rule():
    """A hurdle's ``zero`` predictor with ``missing='level'`` must fit an explicit missing-value
    level whenever at least one blank row is informative, matching a binary model."""
    frame, y = _book(GAMMA, 1500)
    frame.loc[:59, "group"], y[:60] = None, np.where(np.arange(60) % 12, 0.0, 1.0)
    own = lambda: [cat("group", missing="level")]  # noqa: E731
    model = _model(sg.Hurdle(sg.GammaLS(), "base"), lambda: [], own).fit(frame, y)
    np.testing.assert_allclose(model.predict_zero(frame[:1])["zero"], 55 / 60, rtol=1e-6)


def test_an_inflated_laws_rating_table_gives_no_formula_of_its_base():
    """A zero-inflated negative-binomial rating table must omit the plain NB2 variance formula
    from its ``theta`` note, which would understate variance by ignoring extra zeros."""
    frame, y = _book(COUNT["nb"])
    models = [
        _model(sg.ZINB(), lambda: ["x"], lambda: []).fit(frame, y),
        SuperLSS(NB := sg.NegativeBinomialLS(), NB.mean("x"), NB.theta()).fit(frame, y),
    ]
    notes = [
        next(t.note for t in m.rating_table_payload(frame).parameters if t.parameter == "theta")
        for m in models
    ]
    assert ["Variance" in note for note in notes] == [False, True]


def test_the_chance_of_a_zero_and_its_parts():
    frame, y = _book(COUNT["poisson"])
    model = _model(sg.ZIP(), lambda: ["x"], lambda: []).fit(frame, y)
    chances = model.predict_zero(frame[::-1])
    assert list(chances) == ["zero", "extra", "own"] and chances.index.equals(frame.index[::-1])
    np.testing.assert_allclose(chances["zero"], chances["extra"] + chances["own"], rtol=1e-12)
    np.testing.assert_allclose(chances["zero"], model.predict_cdf(frame[::-1], 0.0), rtol=1e-12)
    extra = model.predict_parameters(frame[::-1])["extra_zero"]
    np.testing.assert_allclose(chances["extra"], extra, rtol=1e-12)
    gamma = sg.GammaLS()
    amounts = SuperLSS(gamma, gamma.mean("x"), gamma.scale()).fit(frame[y > 0], y[y > 0])
    with pytest.raises(NotImplementedError, match="GammaLS"):
        amounts.predict_zero(frame)


def test_a_mean_too_small_for_the_counts_above_zero_has_no_law():
    """Predicting a row whose count-hurdle ``E[Y]`` falls below ``P(Y > 0)`` returns ``NaN`` with a warning explaining the bound."""
    frame, y = _book(COUNT["poisson"])
    model = _model(sg.Hurdle(sg.PoissonLS(), "mean"), lambda: ["x"], lambda: []).fit(frame, y)
    new = pd.DataFrame({"x": [0.0, -60.0]})
    interval = lambda rows: model.mean_interval(rows)["mean_upper"].to_numpy()  # noqa: E731
    for ask in (lambda rows: model.predict_cdf(rows, 1.0), model.predict, interval):
        with pytest.warns(UserWarning, match="count above zero"):
            found = ask(new)
        assert np.isfinite(found[0]) and np.isnan(found[1])


@pytest.mark.parametrize("form", ["base", "mean"])
def test_a_hurdle_over_a_law_that_does_not_exist_has_no_mean(form):
    """A hurdle over a generalised gamma row whose shape and scale form no valid law would return finite predictions or intervals instead of warning with NaN on ``predict``, ``mean_interval`` and ``predict_quantile`` (both fitted and reloaded)."""
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"x": rng.uniform(size=400)})
    y = np.where(np.arange(400) % 3 == 0, 0.0, rng.gamma(4.0, 0.25, 400))
    law = sg.Hurdle(sg.GeneralizedGammaLSS(), form)
    fit = SuperLSS(law, law.mean("x"), law.scale(), law.shape(), law.zero()).fit(frame, y)
    offsets = {"shape": np.where(np.arange(5) == 1, -4.0, 0.0)}
    for model in (fit, pickle.loads(pickle.dumps(fit))):
        for found in (
            lambda: model.predict(frame[:5], offsets=offsets),
            lambda: model.mean_interval(frame[:5], offsets=offsets)["mean"],
            lambda: model.predict_quantile(frame[:5], 0.8, offsets=offsets),
        ):
            with pytest.warns(UserWarning, match=r"\(row positions 1\)"):
                np.testing.assert_array_equal(np.isnan(found()), np.arange(5) == 1)


def test_the_draws_of_a_mean_too_small_for_its_counts_are_blank_too():
    """Return ``NaN`` with one warning from ``posterior_bounds()`` for hurdle rows whose offset makes the mean impossible.

    If this fails, rows with mean below ``P(Y > 0)`` print numeric bounds instead of ``NaN``, while
    valid rows and the zero-part parameter alone must keep their estimates and bounds.
    """
    y = np.repeat([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [420, 40, 50, 45, 25, 15, 5])
    law = sg.Hurdle(sg.PoissonLS(), "mean")
    model = SuperLSS(law, law.mean(offset="log_cover"), law.zero())
    model.fit(pd.DataFrame({"log_cover": np.zeros(600)}), y)
    new = pd.DataFrame({"log_cover": np.log([1.0, 0.25])})
    for quantity, annual in (("mean", 0.8), (lambda theta: 2 * theta[:, 0], 1.6)):
        with pytest.warns(UserWarning, match="count above zero") as said:
            found, draws = model.posterior_bounds(new, quantity, return_draws=True)
        assert len(said) == 1 and np.isnan(draws[:, 1]).all() and found.iloc[1].isna().all()
        assert found.estimate[0] == pytest.approx(annual, rel=1e-6)
        assert found.lower[0] < annual < found.upper[0]
    zero = model.posterior_bounds(new, ("parameter", "zero"))
    np.testing.assert_allclose(zero.estimate, 0.7, rtol=1e-6)


@pytest.mark.parametrize("discrete", [False, True])
def test_a_fit_says_that_a_short_cover_has_no_count_law(discrete):
    """An overall-mean count hurdle whose zero rows violate ``E[Y] > P(Y > 0)`` under mismatched
    offsets must end unconverged with a ``ConvergenceWarning`` naming the remedy."""
    y = np.r_[np.tile([0.0, 0.0, 1.0, 2.0, 3.0, 4.0], 100), np.zeros(3)]
    frame = pd.DataFrame({"log_cover": np.r_[np.zeros(600), np.full(3, np.log(0.25))]})
    law = sg.Hurdle(sg.PoissonLS(), "mean")
    model = SuperLSS(law, law.mean(offset="log_cover"), law.zero(), discrete=discrete)
    with pytest.warns(sg.ConvergenceWarning, match="same terms and offsets"):
        model.fit(frame, y)
    assert not model.result_.converged


def test_a_count_hurdle_has_the_count_laws_own_mean_unless_asked():
    """Count hurdles default to the base parametrisation; requesting ``parametrisation='mean'`` with incompatible offsets or failing early explains the bound and remedy."""
    frame, y = _book(COUNT["poisson"], 500)
    frame["log_cover"] = np.linspace(-3.0, 0.0, len(frame))
    frame["far"] = 3.0 * frame["log_cover"]
    own, overall = (sg.Hurdle(sg.PoissonLS(), form) for form in (None, "mean"))
    parts = lambda law, **zero: (law.mean("x", offset="log_cover"), law.zero(**zero))  # noqa: E731
    assert SuperLSS(own, *parts(own)).fit(frame, y).result_.converged
    with pytest.raises(ValueError, match="same terms and offsets"):
        SuperLSS(overall, overall.mean("x", offset="far"), overall.zero()).fit(frame, y)
    model = SuperLSS(overall, *parts(overall, link="cloglog", offset="log_cover"))
    with pytest.warns(sg.ConvergenceWarning):
        model.fit(frame, y, max_inner_iter=1)
    assert "same terms and offsets" in " ".join(model.result_.warnings)


def test_what_a_law_with_a_zero_part_refuses():
    with pytest.raises(TypeError, match=r"use ZIT\(\)"):
        sg.Hurdle(sg.TweedieLSS())
    with pytest.raises(TypeError, match="GaussianLS"):
        sg.Hurdle(sg.GaussianLS())
    with pytest.raises(ValueError, match="no mean"):
        sg.Hurdle(sg.LogLogisticLSS(), "mean")
    frame, y = _book(COUNT["poisson"], 200)
    model = _model(sg.Hurdle(sg.PoissonLS()), lambda: [], lambda: [])
    with pytest.raises(UnsupportedLikelihoodContractError, match="offset"):
        model.fit(frame, y, sample_weight=np.full(200, 0.5))
    with pytest.raises(ValueError, match="whole count"):
        model.fit(frame, y / 2)


@pytest.mark.parametrize(
    "written",
    [
        "ZIP()",
        "ZINB(tied=True)",
        "ZIP(tied=True, parametrisation='base')",
        "ZIT(power_lower=1.1, power_upper=1.9, tied=True)",
    ],
)
def test_a_family_is_named_as_it_is_written(written):
    """Zero-inflated families would print internal class names in repr or errors, or change after pickling."""
    family = eval(written, dict(vars(sg)))
    assert repr(family) == written and pickle.loads(pickle.dumps(family)) == family
    short = written.partition("(")[0] + "(tied=True)" * ("tied" in written)
    with pytest.raises(ValueError, match=re.escape(f"'zero' for {short}; valid predictors: mean")):
        sg.bind_predictor(family, "zero")


def test_the_summary_and_the_code_name_the_family_as_written():
    """Summaries, telemetry or ``to_python()`` output for a tied fit would show an internal name instead of ``ZIP(tied=True)``."""
    frame, y = _book(COUNT["poisson"], 300)
    family = sg.ZIP(tied=True)
    model = SuperLSS(family, family.mean("x")).fit(frame, y)
    assert "ZIP(tied=True)" in repr(model.summary())
    assert model.training_telemetry().family == "ZIP(tied=True)"
    assert "    sg.ZIP(tied=True),\n    mean=" in model.to_python()


def test_what_the_zero_inflated_names_refuse():
    """Passing a base family positionally or an unsupported keyword to ``ZIP``/``ZINB`` would fail unclearly, or calling ``extra_zero`` on a tied family would omit its valid predictors."""
    with pytest.raises(TypeError, match=r"ZIP\(\) takes 0 positional arguments"):
        sg.ZIP(sg.PoissonLS())
    with pytest.raises(TypeError, match="unexpected keyword argument 'power_lower'"):
        sg.ZINB(power_lower=1.1)
    with pytest.raises(ValueError, match="'extra_zero' for ZIP.*mean, zero_level, zero_slope"):
        sg.ZIP(tied=True).extra_zero("x")


# -- other software --------------------------------------------------------------------------------

# Printed by ``oracles/zero_laws_reference.py``: the log-likelihood, then each part's predictor at
# ``POINTS`` and its errors.
STATSMODELS = {
    "poisson": (
        -3892.715668,
        {
            "mean": (
                (0.5344834732, 1.559902492, -0.1192029428),
                (0.03931190538, 0.03642013169, 0.06350563586),
            ),
            "extra_zero": (
                (-0.3072477686, -0.5334504364, 0.2941511706),
                (0.0879041863, 0.0988464797, 0.1193441539),
            ),
        },
    ),
    "nb": (
        -3925.376624,
        {
            "mean": (
                (0.5519121721, 1.604662576, -0.1227487995),
                (0.06153949905, 0.06457386497, 0.0914677941),
            ),
            "theta": ((0.7379833362,) * 3, (0.1404534462,) * 3),
            "extra_zero": (
                (-0.2895082573, -0.4311411224, 0.2820372232),
                (0.1208593731, 0.1197543118, 0.149365372),
            ),
        },
    ),
}
ZIPLSS = (
    -1899.815692,
    {
        "mean": (
            (0.3783584978, 1.4228949679, -0.1614193651),
            (0.08797822813, 0.07332965433, 0.11747199953),
        ),
        "zero": (
            (-0.4623033718, -0.1116197984, -1.2292626059),
            (0.08386078147, 0.10643066396, 0.09971271699),
        ),
    },
)


def _close_to(fit, stored, share):
    """Assert log-likelihood, linear predictors (within ``share`` SE) and SEs (within ``share``) match stored external values."""
    likelihood, parts = stored
    eta, errors = fit.predict_link(POINTS, se_fit=True)
    assert fit.result_.log_likelihood == pytest.approx(likelihood, abs=10 * share)
    for name, (value, error) in parts.items():
        np.testing.assert_array_less(np.abs(eta[name] - value) / error, share)
        np.testing.assert_allclose(errors[name], error, rtol=share)


@pytest.mark.parametrize("name", STATSMODELS)
def test_inflated_counts_are_statsmodels(name):
    frame, y = _book(COUNT[name])
    kind = {"poisson": sg.ZIP, "nb": sg.ZINB}[name]
    terms = lambda: [cat("group"), "x"]  # noqa: E731
    fit = _model(kind(parametrisation="base"), terms, terms).fit(frame, y)
    _close_to(fit, STATSMODELS[name], 1e-4)


def test_a_curved_hurdle_is_mgcvs():
    """A smooth ``Hurdle(PoissonLS(), 'base')`` with ``cloglog`` link matches mgcv's ``ziplss()`` REML predictors and standard errors."""
    frame, y = _book(COUNT["poisson"], n=1500)
    knots = np.linspace(-1.0, 1.0, 7)[1:-1]
    terms = lambda: [cat("group"), s("x", kind="cr", knots=knots, boundary=(-1.0, 1.0))]  # noqa: E731
    family = sg.Hurdle(sg.PoissonLS(), "base")
    model = SuperLSS(family, family.mean(*terms()), family.zero(*terms(), link="cloglog"))
    _close_to(model.fit_reml(frame, y), ZIPLSS, 2e-3)


@pytest.mark.parametrize("size", [None, 2.0, 0.25, 1.07], ids=["poisson", "nb", "long", "ratio"])
def test_a_count_hurdle_keeps_its_upper_tail_at_any_mean(size):
    """Pin count-hurdle ``cdf``, ``quantile`` and ``draw`` against 60-digit sums at tiny base means.

    Covers base means from 1e-300 to 10 (``ratio`` sets NB size to 1.07 times the mean);
    without survival-based tail evaluation, tiny means miscompute ``cdf`` and make quantiles
    raise ``ValueError``.
    """
    family, zero = sg.Hurdle(sg.PoissonLS() if size is None else sg.NegativeBinomialLS()), 0.3125
    p = np.array([0.35, 0.9, 0.999, 1.0 - 1e-9])
    for mean in (1e-300, 1e-17, 2.5e-14, 1e-9, 1e-6, 1e-2, 10.0):
        own = size if size != 1.07 else 1.07 * mean
        with mp.workdps(60):
            m, n, terms = mp.mpf(mean), None if own is None else mp.mpf(own), [mp.mpf(1)]
            for k in range(1, 3000):  # P(N = k + 1) / P(N = k); the sum starts at N = 1.
                more = m if n is None else m / (m + n) * (n + k)
                terms.append(terms[-1] * more / (k + 1))
            tail = np.array(terms)[::-1].cumsum()[::-1]
            tail = (1 - mp.mpf(zero)) * tail / tail[0]  # P(Y > y) at y = 0, 1, ...
            quantiles = [next(y for y, t in enumerate(tail) if t <= 1 - mp.mpf(q)) for q in p]
            tail = tail[:30].astype(float)
        theta = np.array([[mean, *([] if own is None else [own]), zero]])
        at = np.repeat(theta, 30, axis=0)
        np.testing.assert_allclose(family.cdf(np.arange(30.0), at), 1.0 - tail, atol=2e-10)
        at = np.repeat(theta, len(p), axis=0)
        np.testing.assert_array_equal(family.quantile(p, at), quantiles)
        np.testing.assert_array_equal(family.draw(p, at), quantiles)
        theta[0, -1] = 1e-20  # Preserve a tiny P(Y = 0) directly at y = 0 without 1 - survival.
        np.testing.assert_allclose(family.cdf(0.0, theta), 1e-20)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("base", [sg.PoissonLS(), sg.NegativeBinomialLS()], ids=["poisson", "nb"])
def test_a_count_hurdle_reads_its_parameters_from_a_list(base):
    """Pin that count-hurdle ``cdf``, ``quantile`` and ``draw`` accept list inputs on rare tails.

    Without converting row lists before tail indexing, list inputs fail where array inputs work.
    """
    size = [] if base == sg.PoissonLS() else [2.0]
    family, theta = sg.Hurdle(base), [[1e-8, *size, 0.4], [2.0, *size, 0.3]]
    for read, at in (
        (family.cdf, [1.0, 1.0]),
        (family.quantile, [0.9] * 2),
        (family.draw, [0.9] * 2),
    ):
        np.testing.assert_array_equal(read(at, theta), read(at, np.array(theta)))


@pytest.mark.parametrize("level", [-1.0, 0.0])
def test_a_hurdle_quantile_refuses_a_level_outside_0_to_1(level):
    """Hurdle and zero-inflated ``quantile()`` must raise ``ValueError`` for probability levels at or below 0.

    If this fails, invalid levels of 0 or below silently return 0 instead of raising.
    """
    theta = np.array([[2.0, 0.5, 0.3]])
    with pytest.raises(ValueError, match=r"probabilities must lie strictly inside \(0, 1\)"):
        sg.Hurdle(sg.LogNormalLS()).quantile(level, theta)


@pytest.mark.parametrize("zero", [1e-6, 0.2, 0.999])
@pytest.mark.parametrize("mean, size", [(1e-18, None), (1e-9, None), (1e-18, 2.0), (4e-16, 2e-17)])
def test_a_count_hurdle_keeps_its_score_where_nearly_every_base_count_is_0(mean, size, zero):
    """The CRPS against sums of the law's own terms at 50 digits. Scaled from the base's score, it
    read 0 for every count at a mean of 1e-18, and -8 at a mean of 4e-16 and a size of 2e-17."""
    family = sg.Hurdle(sg.PoissonLS() if size is None else sg.NegativeBinomialLS())
    reach, counts = 60 if size in (None, 2.0) else 3000, [0, 1, 2, 3, 40, 5000]
    with mp.workdps(50):
        ratio = mp.mpf(mean) if size is None else mp.mpf(mean) / (mp.mpf(mean) + mp.mpf(size))
        terms = [mp.mpf(1)]
        for k in range(1, reach + 1):
            terms.append(terms[-1] * ratio / k * (1 if size is None else k - 1 + mp.mpf(size)))
        cdf, scale = [mp.mpf(zero)], (1 - mp.mpf(zero)) / sum(terms[1:])
        for term in terms[1:]:
            cdf.append(cdf[-1] + scale * term)
        expected = [
            float(sum((c - (k >= y)) ** 2 for k, c in enumerate(cdf)) + max(y - len(cdf), 0))
            for y in counts
        ]
    theta = np.tile([[mean, *([] if size is None else [size]), zero]], (len(counts), 1))
    read = crps_closed_form(family, np.array(counts, dtype=float), theta)
    np.testing.assert_allclose(read, expected, rtol=1e-9, atol=1e-12)


def test_a_fitted_level_whose_positive_counts_are_all_1_keeps_its_score():
    """Three factors whose low levels hold only zeros and ones together drive the base mean to
    nothing. Their row is 0 with a chance of 0.2 and 1 otherwise, and its score read 0."""
    levels = [["low" if i == j else "high" for j in range(4)] for i in range(3)]
    X = pd.DataFrame({name: np.repeat(row, 50) for name, row in zip("abc", levels, strict=True)})
    y = np.r_[np.tile([0.0, 1, 1, 1, 1], 30), np.tile([0.0, 177, 176, 177, 178], 10)]
    family = sg.Hurdle(sg.PoissonLS())
    model = SuperLSS(family, family.mean(cat("a"), cat("b"), cat("c")), family.zero()).fit(X, y)
    rows = pd.DataFrame({"a": ["low"] * 3, "b": ["low"] * 3, "c": ["low"] * 3})
    by_hand = [0.8**2, 0.2**2, 0.2**2 + 1.0]
    np.testing.assert_allclose(model.scores(rows, np.arange(3.0))["crps"], by_hand, atol=1e-6)
