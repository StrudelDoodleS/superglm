"""Contract tests for the LSS posterior-simulation primitive."""

from __future__ import annotations

import dataclasses
import pickle
import threading
import warnings
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import linalg, special, stats

from superglm import (
    ZINB,
    ZIP,
    ZIT,
    Categorical,
    Constraint,
    GeneralizedParetoLSS,
    Hurdle,
    LogNormalLS,
    LomaxLSS,
    NegativeBinomialLS,
    Numeric,
    OrderedCategorical,
    PoissonLS,
    Spline,
    SuperLSS,
    TweedieLSS,
    TwoPieceNormalLSS,
    cat,
    interaction,
    re,
    term,
)
from superglm import _blas_threads as blas_threads
from superglm._frame import as_eager_frame
from superglm._parallel import parallel_config
from superglm.diagnostics.convergence import ConvergenceWarning
from superglm.distributional import Predictor
from superglm.distributional import posterior as posterior_module
from superglm.distributional import prediction_design as design_module
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.gaussian import GaussianLS, LowerBoundedLogLink
from superglm.distributional.family import COMPLETE_OBSERVATION
from superglm.distributional.model import DenseDistributionalModel
from superglm.distributional.posterior import (
    PosteriorDraws,
    posterior_bounds,
    posterior_covariance,
    posterior_draws,
    posterior_parameters,
    posterior_predictive,
    resolve_quantity,
    simultaneous_critical_value,
)
from superglm.distributional.prediction_design import build_joint_prediction_design
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
from superglm.model.estimability_ops import NonEstimablePredictionWarning
from tests._prediction_reference import said_by
from tests.bound_predictor_fixtures import model_from_templates


def _simulated(n: int = 1500, seed: int = 20260903) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n)
    g = rng.choice(["a", "b", "c"], n)
    location = 0.6 * np.sin(2.4 * x) + np.where(g == "a", 0.3, np.where(g == "b", -0.2, 0.0))
    scale = np.exp(-1.0 + 0.5 * np.cos(1.8 * x))
    return pd.DataFrame({"x": x, "g": g}), location + scale * rng.standard_normal(n)


def _predictors() -> list[Predictor]:
    return [
        Predictor("location", {"x": Spline("cr", k=8), "g": Categorical()}),
        Predictor("scale", {"x": Spline("cr", k=6)}),
    ]


@pytest.mark.parametrize("shift", [1000.0, -1000.0])
def test_task7_posterior_rejects_unsupported_pushforward(fit_case, shift):
    """Check draw-only overflow refusal, fit-overflow NaN and floor-rounded ``scale`` draws.

    A draw that alone overflows ``scale`` is refused, a row whose fitted ``scale``
    already overflows reads NaN in its draws while leaving the other row finite,
    and a ``scale`` rounded onto its open scale floor (``shift=-1000``) draws
    cleanly either way. Mutation: each case refused both rows ("Posterior draws
    put scale outside its supported range").
    """
    fitted, X, _ = fit_case
    fit = np.asarray(fitted.coefficients)
    moved = fit.copy()
    moved[fitted.layout.predictors[1].intercept_index] += shift

    def read(coefficients, **offsets):
        draws = PosteriorDraws(
            coefficients=coefficients[None, :],
            covariance_kind="fixed",
            seed=0,
            coefficient_names=tuple(fitted.layout.coefficient_names),
        )
        ((_, theta),) = posterior_parameters(fitted, X.head(2), draws, offsets=offsets)
        return theta[0]

    overflows = shift > 0
    with pytest.raises(ValueError, match="scale.*supported") if overflows else nullcontext():
        assert np.all(np.isfinite(read(moved)))
    np.testing.assert_array_equal(
        np.isnan(read(fit, scale=np.array([0.0, shift]))), [[False, False], [False, overflows]]
    )


@pytest.mark.parametrize("chunk_rows", [1, 2])
def test_task7_predictive_rejects_unrepresentable_sum(fit_case, chunk_rows):
    fitted, X, _ = fit_case
    kwargs = dict(
        n_draws=2,
        parameter_uncertainty=False,
        offsets={"location": np.full(2, 1e308)},
        chunk_rows=chunk_rows,
    )
    assert np.all(np.isfinite(posterior_predictive(fitted, X.head(2), **kwargs)))
    with pytest.raises(ValueError, match="reduction.*non-finite"):
        posterior_predictive(fitted, X.head(2), reduce="sum", **kwargs)


@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_task7_predictive_rejects_nonfinite_callable(fit_case, ndim, value):
    fitted, X, _ = fit_case

    def reduce(block):
        return np.full((len(block),) if ndim == 1 else (len(block), 1), value)

    with pytest.raises(ValueError, match="reduction.*non-finite"):
        posterior_predictive(
            fitted, X.head(2), n_draws=2, parameter_uncertainty=False, reduce=reduce
        )


def test_task7_predictive_finite_additive_control(fit_case):
    fitted, X, _ = fit_case
    actual = posterior_predictive(
        fitted,
        X.head(5),
        n_draws=3,
        parameter_uncertainty=False,
        reduce=lambda block: np.full(len(block), block.shape[1]),
        chunk_rows=2,
    )
    np.testing.assert_array_equal(actual, [5, 5, 5])


@pytest.mark.parametrize("shape", [(1, 1), (3, 1, 1), (), (2,)])
def test_task10_predictive_rejects_malformed_reducer(fit_case, shape):
    fitted, X, _ = fit_case
    with pytest.raises(ValueError, match="one row per posterior draw"):
        posterior_predictive(
            fitted,
            X.head(5),
            n_draws=3,
            parameter_uncertainty=False,
            chunk_rows=2,
            reduce=lambda block: np.ones(shape),
        )


def test_task10_predictive_concatenates_valid_reducer_chunks(fit_case):
    fitted, X, _ = fit_case
    actual = posterior_predictive(
        fitted,
        X.head(5),
        n_draws=3,
        parameter_uncertainty=False,
        chunk_rows=2,
        reduce=lambda block: np.full((len(block), 1), block.shape[1]),
    )
    np.testing.assert_array_equal(actual, [[2, 2, 1]] * 3)


@pytest.mark.parametrize("error", [-1.0, np.nan, np.inf, -np.inf])
def test_task10_simultaneous_rejects_invalid_standard_errors(error):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        simultaneous_critical_value(
            np.eye(2), slice(None), np.zeros((4, 2)), np.zeros(2), np.array([1.0, error])
        )


@pytest.mark.parametrize("error", [0.0, 1.0])
def test_task10_simultaneous_zero_and_positive_errors_preserve_normal_floor(error):
    actual = simultaneous_critical_value(
        np.eye(2), slice(None), np.zeros((4, 2)), np.zeros(2), np.full(2, error)
    )
    assert actual == pytest.approx(stats.norm.isf(0.025))


@pytest.fixture(scope="module")
def fit_case() -> tuple[DenseDistributionalModel, pd.DataFrame, np.ndarray]:
    X, y = _simulated()
    model = model_from_templates(family=GaussianLS(), predictors=_predictors()).fit_reml(
        X, y, outer="efs+newton"
    )
    return model._require_fitted(), X, y


@pytest.fixture(scope="module")
def weighted_gamma_case() -> tuple[DenseDistributionalModel, pd.DataFrame, np.ndarray]:
    """A gamma fit whose rows carry a prior weight, as an exposure would.

    The prior weight is part of the row's own law -- shape ``w / cv^2`` and
    scale ``mean cv^2 / w`` -- so the responses are drawn from that law rather
    than from the unit-weight one.
    """
    rng = np.random.default_rng(20260904)
    n = 600
    x = rng.uniform(-1.0, 1.0, n)
    weights = rng.uniform(0.2, 1.0, n)
    mean = np.exp(0.8 + 0.5 * np.sin(2.0 * x))
    cv2 = 0.36
    X = pd.DataFrame({"x": x})
    y = rng.gamma(weights / cv2, mean * cv2 / weights)
    model = model_from_templates(
        family=GammaLS(),
        predictors=[Predictor("mean", {"x": Spline("cr", k=6)}), Predictor("scale", {})],
    ).fit_reml(X, y, sample_weight=weights)
    return model._require_fitted(), X, weights


def _with_smoothing_hessian(fitted, hessian: np.ndarray) -> DenseDistributionalModel:
    """Republish the fit carrying a smoothing Hessian the endgame did not keep."""
    smoothing = dataclasses.replace(
        fitted.smoothing,
        smoothing_hessian=hessian,
        smoothing_hessian_certificate=np.zeros_like(hessian),
    )
    state = dataclasses.replace(fitted.fit_state, smoothing=smoothing)
    return DenseDistributionalModel(family=fitted.family, _fit_state=state)


class _NoDistributionFunctionFamily:
    """A family exposing neither ``cdf`` nor ``quantile``."""

    def __init__(self, parameters) -> None:
        self.parameters = parameters


class _UnitLawOnlyFamily:
    """A family with the unit-weight distribution functions and no weighted pair."""

    def __init__(self, family) -> None:
        self._family = family

    @property
    def parameters(self):
        return self._family.parameters

    def cdf(self, y, theta):
        return self._family.cdf(y, theta)

    def quantile(self, p, theta):
        return self._family.quantile(p, theta)


class _FiniteEstimateInfiniteDrawFamily(_UnitLawOnlyFamily):
    """A named functional that is finite at the plug-in but not on every draw."""

    def __init__(self, family, estimate_rows: int) -> None:
        super().__init__(family)
        self._estimate_rows = estimate_rows

    def expected_shortfall(self, p, theta):
        values = np.asarray(theta, dtype=float)[:, 0].copy()
        if len(values) > self._estimate_rows:
            values[0] = np.inf
        return values

    def quantile(self, p, theta):
        # The unfixed generic quadrature reaches this method and therefore
        # observes the same non-finite draw that the family-owned method does.
        return self.expected_shortfall(p, theta)


def test_draws_come_from_the_fitted_bayesian_posterior(fit_case) -> None:
    fitted, _, _ = fit_case
    width = fitted.layout.n_coefficients
    drawn = posterior_draws(fitted, 500, seed=1)

    assert isinstance(drawn, PosteriorDraws)
    assert drawn.coefficients.shape == (500, width)
    assert drawn.n_draws == 500
    assert drawn.seed == 1
    assert drawn.covariance_kind == "fixed"
    assert drawn.coefficient_names == fitted.layout.coefficient_names
    assert not drawn.coefficients.flags.writeable

    covariance = np.asarray(fitted.inference.covariance)
    standard_error = np.sqrt(np.diag(covariance) / 500.0)
    centred = drawn.coefficients.mean(axis=0) - np.asarray(fitted.coefficients)
    assert np.all(np.abs(centred) < 4.0 * standard_error)
    sample = np.cov(drawn.coefficients, rowvar=False)
    assert np.linalg.norm(sample - covariance) / np.linalg.norm(covariance) < 0.25

    assert np.array_equal(posterior_draws(fitted, 500, seed=1).coefficients, drawn.coefficients)
    assert not np.array_equal(posterior_draws(fitted, 500, seed=2).coefficients, drawn.coefficients)


def test_corrected_covariance_discloses_a_compact_fit_without_a_smoothing_hessian(
    fit_case,
) -> None:
    fitted, _, _ = fit_case
    assert fitted.smoothing.smoothing_hessian is None
    compact_state = dataclasses.replace(fitted.fit_state, retained_rows=None)
    compact = DenseDistributionalModel(family=fitted.family, _fit_state=compact_state)

    with pytest.warns(ConvergenceWarning, match="unavailable.*retained training rows"):
        covariance = posterior_covariance(compact, kind="corrected")
    np.testing.assert_array_equal(covariance, posterior_covariance(fitted, kind="fixed"))
    with pytest.raises(ValueError, match="'fixed' or 'corrected'"):
        posterior_covariance(fitted, kind="bogus")


def test_corrected_covariance_adds_the_smoothing_parameter_term(scale_at_the_fitted_means) -> None:
    X, y = _simulated()
    model = model_from_templates(family=GaussianLS(), predictors=_predictors())
    fitted = model.fit_reml(X, y, outer="efs+newton")._require_fitted()
    names = tuple(fitted.smoothing.terminal_gradient)
    assert names == tuple(fitted.smoothing.lambdas)

    republished = _with_smoothing_hessian(fitted, np.eye(len(names)))
    fixed = posterior_covariance(fitted)
    corrected = posterior_covariance(republished, kind="corrected")
    assert np.allclose(corrected, corrected.T, atol=0.0)
    assert np.all(np.linalg.eigvalsh(corrected - fixed) > -1.0e-12)
    assert np.all(np.diag(corrected) >= np.diag(fixed))

    # V_rho is the identity here, so the correction is exactly J J' with
    # J = d beta / d rho.  Check J against a central difference of the
    # fixed-lambda refit in log lambda, which never touches the implicit
    # function theorem the implementation uses.
    lambdas = dict(fitted.lambdas)
    delta = 1.0e-4
    columns = []
    for name in names:
        moved = []
        for step in (delta, -delta):
            trial = dict(lambdas)
            trial[name] = lambdas[name] * float(np.exp(step))
            refit = model_from_templates(family=GaussianLS(), predictors=_predictors()).fit(
                X, y, lambdas=trial
            )
            moved.append(np.asarray(refit._require_fitted().coefficients))
        columns.append((moved[0] - moved[1]) / (2.0 * delta))
    jacobian = np.column_stack(columns)
    np.testing.assert_allclose(corrected - fixed, jacobian @ jacobian.T, rtol=1e-4, atol=1e-8)

    assert posterior_draws(republished, 8, covariance="corrected").covariance_kind == "corrected"


def test_chunking_never_changes_the_pushforward(fit_case) -> None:
    fitted, X, _ = fit_case
    head = X.iloc[:40]
    drawn = posterior_draws(fitted, 32, seed=3)

    whole = np.concatenate(
        [block for _, block in posterior_parameters(fitted, head, drawn)], axis=1
    )
    chunked = np.concatenate(
        [block for _, block in posterior_parameters(fitted, head, drawn, chunk_rows=7)], axis=1
    )
    assert whole.shape == (32, 40, 2)
    design = build_joint_prediction_design(
        as_eager_frame(head), fitted.compiled_predictors, fitted.layout
    )
    product_scale = max(
        np.linalg.norm(design.local[state.name], ord=np.inf)
        * np.max(np.abs(drawn.coefficients[:, state.coefficient_slice]))
        for state in fitted.layout.predictors
    )
    eps = np.finfo(float).eps
    q_eps = fitted.layout.n_coefficients * eps
    dot_bound = 2.0 * q_eps / (1.0 - q_eps) * product_scale
    # Two dot products, propagated through this fixture's identity/log links.
    value_scale = max(1.0, float(np.max(np.abs(whole))))
    parameter_bound = value_scale * (np.expm1(dot_bound) + 4.0 * eps)
    np.testing.assert_allclose(whole, chunked, rtol=0.0, atol=parameter_bound)

    rows = [row_slice for row_slice, _ in posterior_parameters(fitted, head, drawn, chunk_rows=7)]
    assert rows[0] == slice(0, 7)
    assert rows[-1] == slice(35, 40)

    # A draw matrix of repeated ``beta_hat`` must push forward to exactly the
    # plug-in parameters: the pushforward and ``predict_parameters`` are the
    # same map through the same designs, offsets and links.
    plug_in = PosteriorDraws(
        coefficients=np.tile(np.asarray(fitted.coefficients), (4, 1)),
        covariance_kind="fixed",
        seed=0,
        coefficient_names=tuple(fitted.layout.coefficient_names),
    )
    offsets = {"scale": np.linspace(-0.2, 0.2, len(head))}
    pushed = np.concatenate(
        [block for _, block in posterior_parameters(fitted, head, plug_in, offsets=offsets)],
        axis=1,
    )
    expected = fitted.predict_parameters(head, offsets=offsets)
    np.testing.assert_allclose(pushed[0], expected, rtol=0.0, atol=1e-12)
    assert np.array_equal(pushed[0], pushed[3])

    quantity = ("parameter", "scale")
    unchunked = posterior_bounds(fitted, head, quantity, draws=drawn)
    small = posterior_bounds(fitted, head, quantity, draws=drawn, chunk_rows=7)
    # Quantiles/means are sup-norm Lipschitz; sample SD adds sqrt(n/(n-1)).
    summary_scale = max(1.0, float(np.max(np.abs(unchunked.to_numpy()))))
    n_eps = drawn.n_draws * eps
    summary_bound = (
        np.sqrt(drawn.n_draws / (drawn.n_draws - 1.0)) * parameter_bound
        + 8.0 * n_eps / (1.0 - n_eps) * summary_scale
    )
    np.testing.assert_allclose(unchunked.to_numpy(), small.to_numpy(), rtol=0.0, atol=summary_bound)


def _wall_case(parameter: str):
    """``(family, its predictors, y)`` whose data press ``parameter`` against a wall: a tail
    lighter than exponential, a power of 4/3 above its upper wall, a skew beyond its bound."""
    u = (np.arange(300) + 0.5) / 300
    if parameter == "shape":
        family = GeneralizedParetoLSS()
        return family, [family.scale(), family.shape()], 1000.0 * stats.genpareto.ppf(u, -0.1)
    if parameter == "power":
        family = TweedieLSS(power_lower=1.05, power_upper=1.2)
        rng = np.random.default_rng(20261210)
        y = np.array([rng.gamma(2.0, 100.0, k).sum() for k in rng.poisson(1.0, 300)])
        return family, [family.mu(), family.phi(), family.p()], y
    family = TwoPieceNormalLSS(skew_bound=0.5)
    return family, [family.location(), family.scale(), family.skew()], stats.expon.ppf(u)


def _fitted_alone(family, predictors, y) -> DenseDistributionalModel:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X = pd.DataFrame(index=np.arange(len(y)))
        return SuperLSS(family, *predictors).fit(X, y)._require_fitted()


def _parameter_draws(family, predictors, y, parameter, n_draws) -> tuple[float, np.ndarray]:
    """The fitted ``parameter`` of a model without covariates, and its posterior draws."""
    fitted, row = _fitted_alone(family, predictors, y), pd.DataFrame(index=[0])
    index = [spec.name for spec in family.parameters].index(parameter)
    draws = posterior_draws(fitted, n_draws, seed=3)
    _, theta = next(iter(posterior_parameters(fitted, row, draws)))
    return float(fitted.predict_parameters(row)[0, index]), theta[:, 0, index]


@pytest.mark.parametrize("parameter", ["shape", "power", "skew"])
def test_draws_of_a_parameter_at_its_wall_stay_there(parameter) -> None:
    """At a wall the bounded link is flat, so a draw taken through it landed on one wall or the
    other (or, for a Tweedie power, on the wall itself, which is outside its support)."""
    family, predictors, y = _wall_case(parameter)
    support = next(spec.support for spec in family.parameters if spec.name == parameter)
    estimate, drawn = _parameter_draws(family, predictors, y, parameter, 200)
    margin = 0.01 * (support.upper - support.lower)
    assert min(estimate - support.lower, support.upper - estimate) < margin
    assert np.all(np.abs(drawn - estimate) < margin)


@pytest.mark.parametrize("shape", [0.02, 0.9])
def test_draws_of_a_tail_shape_near_a_wall_spread_as_the_shapes_own_law(shape) -> None:
    """The shape's estimate has standard error ``(1 + shape) / sqrt(n)`` on its own scale (Smith
    1985), clipped at 0 and reflected at 1. Through the link the top twentieth of the draws about
    0.02 passed 0.9. Draws clipped at 1 have a mean of ``scale / (1 - shape)`` past 1e15."""
    n = 300
    family = GeneralizedParetoLSS()
    y = 1000.0 * stats.genpareto.ppf((np.arange(n) + 0.5) / n, shape)
    estimate, drawn = _parameter_draws(family, [family.scale(), family.shape()], y, "shape", 2000)
    assert abs(estimate - shape) < 0.01
    p, quantiles = [0.05, 0.5, 0.95], stats.norm.ppf((np.arange(10_000) + 0.5) / 10_000)
    law = np.maximum(estimate + quantiles * (1.0 + estimate) / np.sqrt(n), 0.0)
    law = np.quantile(1.0 - np.abs(1.0 - law), p)
    np.testing.assert_allclose(np.quantile(drawn, p), law, rtol=0.0, atol=0.015)
    assert np.mean(1.0 / (1.0 - drawn)) < 100.0 / (1.0 - estimate)


_counts = partial(np.repeat, np.arange(4.0))


@pytest.mark.parametrize(
    ("family", "y", "terms", "link", "held"),
    [
        (NegativeBinomialLS(), _counts([280, 102, 17, 1]), (), None, True),
        (NegativeBinomialLS(), _counts([280, 95, 21, 4]), (), None, True),
        (NegativeBinomialLS(), _counts([283, 92, 21, 4]), (), None, False),
        (NegativeBinomialLS(), _counts([280, 95, 21, 4]), (cat("sex"),), None, False),
        (NegativeBinomialLS(), _counts([280, 95, 21, 4]), (), LowerBoundedLogLink(3.0), False),
        (LomaxLSS(), np.arange(0.975, 0.0, -0.05) ** (-1 / 3) - 1, (), None, False),
    ],
    ids=["no overdispersion", "error 1.12", "error 0.93", "with a term", "a floor", "a shape"],
)
def test_a_count_models_one_size_is_held_where_its_error_is_above_one(
    monkeypatch, family, y, terms, link, held
) -> None:
    """Hold a scalar negative-binomial size fixed only when its log SE is missing or above 1.

    If this fails, small or near-Poisson count portfolios refuse or produce wildly inflated
    spreads from near-zero ``theta`` draws, or else well-identified sizes, covariate sizes,
    floored links, and other families' parameters lose their parameter uncertainty.
    """
    X = pd.DataFrame({"sex": np.resize(["f", "m"], len(y))})
    first, second = (getattr(family, parameter.name) for parameter in family.parameters)
    model = SuperLSS(family, first(), second(*terms, link=link)).fit(X, y)
    fitted = model._require_fitted()
    draws = posterior_draws(fitted, 200)
    (_, drawn), said = said_by(lambda: next(iter(posterior_parameters(fitted, X.head(1), draws))))
    assert (np.ptp(drawn[..., 1]) == 0.0) == held
    assert ["do not determine theta" in str(one) for one in said] == [True] * held
    book, _ = said_by(lambda: model.portfolio(X, n_draws=2000))
    assert book.held_rows == ({"theta": len(y)} if held else {})
    if held:
        assert book.total_sd == pytest.approx(np.sqrt(2.0 * y.sum()), rel=0.1)
        # A fit with zero variance on the size intercept (no curvature) also counts as held.
        monkeypatch.setitem(vars(fitted.inference), "covariance", np.diag([0.01, 0.0]))
        book, _ = said_by(lambda: model.portfolio(X, n_draws=20))
        assert book.held_rows == {"theta": len(y)}


@pytest.mark.parametrize("spread", [False, True], ids=["none", "in one group"])
def test_draws_of_a_size_by_group_are_poisson_where_the_counts_are(spread) -> None:
    """A user simulating totals with ``portfolio()`` on a grouped negative binomial size at the Poisson limit would see draws fail or inflate the total standard deviation (173 instead of 52) if draws used the log-scale standard error of 7 to 12,000 directly and pushed half of the drawn sizes near 0.

    Drawing on the inverse-size scale (stopped at 0, the Poisson limit) preserves the mean's
    uncertainty, retains an overdispersed group's size uncertainty, and keeps Poisson groups near
    zero inverse size.
    """
    rng = np.random.default_rng(1 if spread else 7)
    mean, size = np.linspace(2.5, 3.5, 12)[:, None], np.full((12, 1), 30.0)
    size[0] = 1.5 if spread else 30.0
    y = rng.negative_binomial(size, size / (mean + size), size=(12, 35))
    y = np.where(size < 20.0, y, rng.poisson(mean, size=(12, 35))).ravel().astype(float)
    X = pd.DataFrame({"g": np.repeat(np.arange(12).astype(str), 35)})
    model, _ = said_by(
        lambda: SuperLSS(NegativeBinomialLS(), mean=[cat("g")], theta=[re("g")]).fit_reml(X, y)
    )
    book, _ = said_by(lambda: model.portfolio(X, n_draws=2000))
    # Count sampling and saturated group-mean estimation each contribute the Poisson
    # variance (sum y) plus the first group's overdispersion (35 * mean ** 2 / size).
    own = model.predict_parameters(X.head(1)).iloc[0]
    extra = 35.0 * own["mean"] ** 2 / own["theta"]
    assert book.total_sd == pytest.approx(np.sqrt(2.0 * (y.sum() + extra)), rel=0.06)
    assert not book.held_rows
    bounds, _ = said_by(lambda: model.posterior_bounds(X[::35], lambda theta: 1.0 / theta[:, 1]))
    assert (bounds["sd"].iloc[0] > 0.1) == spread and bounds["sd"].iloc[1:].max() < 0.01


def test_a_simulated_total_over_many_thin_levels_averages_the_claims() -> None:
    """A user simulating portfolio totals over many thin random-effect levels would see Poisson totals inflated above the observed sum if log-link normal draws were left uncentred.

    On 300 groups of 2 rows, uncentred normal draws averaged 1.17 times the observed sum, whereas
    the exact posterior mean under a free intercept matches the observed sum.
    """
    rng = np.random.default_rng(0)
    customer = np.repeat(np.arange(300), 2)
    y = rng.poisson(0.3 * np.exp(rng.normal(0.0, 0.6, 300)[customer])).astype(float)
    X, family = pd.DataFrame({"customer": customer.astype(str)}), PoissonLS()
    model, _ = said_by(lambda: SuperLSS(family, family.mean(re("customer"))).fit_reml(X, y))
    (_, theta), _ = said_by(
        lambda: next(
            iter(posterior_parameters(model._require_fitted(), X, model.posterior_draws(2000)))
        )
    )
    assert theta[..., 0].sum(axis=1).mean() > 1.1 * y.sum()  # The draws themselves stay as drawn.
    book, _ = said_by(lambda: model.portfolio(X, n_draws=2000))
    assert book.total_mean == pytest.approx(y.sum(), rel=0.02)
    total, _ = said_by(lambda: model.posterior_predictive(X, 2000, reduce="sum"))
    assert total.mean() == pytest.approx(y.sum(), rel=0.02)
    assert book.total_sd > np.sqrt(y.sum())  # The coefficients' own spread stays in.


@pytest.mark.parametrize("law", ["gamma", "counts", "hurdle"])
def test_a_simulated_total_keeps_a_random_effects_share_of_its_uncertainty(law) -> None:
    """A user simulating totals with a random effect would get biased totals or reload mismatches if draws dropped the conditional random-effect share or depended on retained training rows.

    On 40 groups of 4 rows, group draws average ``exp(share * w)`` times the fitted mean, with
    ``share = 1`` for Gamma and ``Hurdle(GammaLS())`` and ``mean / (mean + theta)`` for negative
    binomial, rather than the uncentred ``exp(v / 2)``.
    """
    rng = np.random.default_rng(4)
    group, level = np.repeat(np.arange(40), 4), np.exp(rng.normal(0.0, 0.5, 40))
    X = pd.DataFrame({"group": group.astype(str)})
    if law != "counts":
        family, y = GammaLS(), rng.gamma(1.2, 1000.0 * level[group] / 1.2)
        if law == "hurdle":
            family, y = Hurdle(family), y * (rng.random(160) < 0.7)
    else:
        family = NegativeBinomialLS()
        y = rng.poisson(30.0 * level[group] * rng.gamma(1.5, 1.0 / 1.5, 160)).astype(float)
    model = SuperLSS(family, mean=[re("group")])
    model.fit_reml(X, y, retain_rows=False)
    theta = model.predict_parameters(X).to_numpy()
    mean = theta[:, 0]
    # The curvature of each row's negative log likelihood in its log mean, in closed form.
    ratio = mean / (mean + theta[:, 1])
    curvature = theta[:, 1] ** -2.0 * y / mean
    if law == "counts":
        curvature = (y + theta[:, 1]) * ratio * (1.0 - ratio)
    elif law == "hurdle":
        curvature = curvature * (1.0 - theta[:, 2])
    smoothing = model.smoothing_parameters_["mean:group#wiggle"]
    w = 1.0 / (np.bincount(group, curvature) + smoothing)[group]
    expected = np.sum(mean * np.exp((ratio if law == "counts" else 1.0) * w))
    assert expected > 1.03 * mean.sum()
    book = model.portfolio(X, n_draws=4000)
    assert book.total_mean == pytest.approx(expected, rel=0.01)
    restored = pickle.loads(pickle.dumps(model)).portfolio(X, n_draws=4000)
    assert restored.total_mean == book.total_mean


@pytest.mark.parametrize("random", [False, True])
def test_a_simulated_total_of_zero_inflated_counts_averages_predict(random) -> None:
    """A user simulating totals of zero-inflated Poisson counts over small groups would see totals inflated above ``predict()`` by half the link-scale variance instead of averaging near ``predict()``."""
    rng = np.random.default_rng(6)
    group = np.repeat(np.arange(40), 8)
    y = rng.poisson(1.5 * np.exp(rng.normal(0.0, 0.4, 40))[group]) * (rng.random(320) < 0.7)
    X = pd.DataFrame({"group": group.astype(str)})
    effect = re("group") if random else cat("group")
    model, _ = said_by(lambda: SuperLSS(ZIP(), mean=[effect]).fit_reml(X, y.astype(float)))
    book, _ = said_by(lambda: model.portfolio(X, n_draws=4000))
    assert book.total_mean == pytest.approx(model.predict(X).sum(), rel=0.01)


def _share_by_differences(family, theta: list[float]) -> float:
    """Estimate ``(1 - rho) / 2`` by finite differences of expected negative log-likelihood in log mean over quantile quadrature."""
    levels = (np.arange(200_000) + 0.5) / 200_000
    y = np.array(family.quantile(levels, np.tile(theta, (len(levels), 1))))
    weights = resolve_likelihood_weights(
        np.ones(len(y)), n_observations=len(y), contract=WeightContract("case")
    )
    plan = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)

    def loss(step: float) -> float:
        moved = np.tile([theta[0] * np.exp(step), *theta[1:]], (len(y), 1))
        found = family.evaluate_natural(y, moved, plan, derivative_order=0)
        return -float(np.mean(found.optimizing_log_likelihood))

    h = 0.05
    below2, below, at, above, above2 = (loss(k * h) for k in (-2, -1, 0, 1, 2))
    second = (above - 2.0 * at + below) / h**2
    return 0.5 - 0.25 * (above2 - 2.0 * above + 2.0 * below - below2) / (h**3 * second)


@pytest.mark.parametrize(
    "family, theta",
    [
        (Hurdle(GammaLS()), [100.0, 0.8, 0.4]),
        (ZIP(), [1.0, 0.3]),
        (ZINB(), [1.5, 2.0, 0.3]),
        (ZIT(), [1.5, 1.0, 1.4, 0.25]),
    ],
)
def test_the_share_a_simulated_total_keeps_is_the_laws_own(family, theta) -> None:
    """A user simulating totals beside a random effect for a Gamma hurdle or zero-inflated family would get biased totals because the family's variance share would disagree with its likelihood."""
    found = posterior_module._spread_kept(family, np.array([theta]))
    np.testing.assert_allclose(found, _share_by_differences(family, theta), atol=0.01)


def test_refused_draws_name_the_level_they_are_at() -> None:
    """Refused non-mean posterior draws must name the offending parameter and categorical level, while a single-observation level on ``scale_floor`` is held rather than refused.

    If this fails, a single-observation level aborts ``portfolio()`` or ``posterior_bounds()``,
    an overflowing scale draw fails without naming the offending level, or a numeric mean refusal
    blames a categorical level.
    """
    X = pd.DataFrame({"region": [*"A" * 300, *"B" * 200, "Z"]})
    y = np.exp(np.random.default_rng(1).normal(7.0, 0.8, len(X)))
    family = LogNormalLS()
    model = SuperLSS(family, family.mean(cat("region")), family.scale(cat("region"))).fit(X, y)
    quantile = ("quantile", 0.99)
    with pytest.warns(NonEstimablePredictionWarning, match="1 row"):
        model.portfolio(X)
        assert np.isnan(model.posterior_bounds(X, quantile)["sd"]).sum() == 1
    drawn = model.posterior_draws(2)
    coefficients = drawn.coefficients.copy()
    coefficients[:, drawn.coefficient_names.index("scale:region[0]")] = 1e4
    with pytest.raises(ValueError, match="put scale outside .* on a row at 'region' 'B'"):
        model.posterior_bounds(
            X, quantile, draws=dataclasses.replace(drawn, coefficients=coefficients)
        )
    # Mean refusals come from non-categorical causes (an all-zero 0/1 numeric skipped
    # under "ignore"); no level is named.
    X["new"], claims = (X.index >= 450) * 1.0, (np.arange(501) % 3 == 0) & (X.index < 450)
    family = NegativeBinomialLS()
    mean = family.mean(cat("region"), term("new", Numeric()))
    model = SuperLSS(family, mean, family.theta(), separation="ignore")
    said_by(lambda: model.fit(X, claims * 1.0))
    with pytest.raises(ValueError, match="put mean outside its supported range$"):
        said_by(lambda: model.portfolio(X))
    model, _ = said_by(lambda: SuperLSS(family, mean, family.theta()).fit(X, claims * 1.0))
    book, _ = said_by(
        lambda: model.portfolio(X)
    )  # Under default warn mode, separated numeric rows are held.
    assert book.held_rows["mean"] == 51


def _size_terms(kind: str) -> list:
    """Return ``theta`` terms for each test case where only zone D has all-zero responses."""
    zone, flag = cat("zone", base="A"), term("flag", Numeric())
    specials = OrderedCategorical(order=list("ABC"), specials=["D"], basis=Spline(kind="cr", k=3))
    return {
        "zone": [zone],
        "slope": [zone, flag, interaction(flag, zone)],
        "special": [term("zone", specials)],
        "fixed": [cat("zone", base="D"), "x"],
        "capped": [cat("zone", base="A", constraint=Constraint.fit.cap(0.8, 1.25))],
    }[kind]


@pytest.mark.parametrize(
    "family, kind, in_mean, uncertain",
    [
        (NegativeBinomialLS(), "zone", False, True),
        (NegativeBinomialLS(), "zone", False, False),
        (NegativeBinomialLS(), "zone", True, True),
        (ZINB(), "zone", False, True),
        (ZINB(), "zone", False, False),
        (NegativeBinomialLS(), "slope", False, True),
        (NegativeBinomialLS(), "slope", False, False),
        (NegativeBinomialLS(), "special", False, True),
        (NegativeBinomialLS(), "special", False, False),
        (NegativeBinomialLS(), "fixed", False, True),
        (NegativeBinomialLS(), "capped", False, True),
    ],
)
def test_a_total_over_rows_whose_size_runs_to_zero_is_the_predicted_one(
    family, kind, in_mean, uncertain
) -> None:
    """A user simulating totals over rows whose ``theta`` has no estimate (all-zero training responses, whether from a level, a per-level numeric slope or an ordered special level) would get a collapsed or refused total instead of Poisson counts averaging ``predict()``, or lose fitted negative binomial spread when another term or a fit-time cap keeps ``theta`` finite."""
    rng = np.random.default_rng(1010)
    X = pd.DataFrame({"zone": np.repeat(list("ABCD"), [400, 400, 400, 60])})
    X["flag"], X["x"] = np.arange(1260) % 2.0, rng.uniform(-0.5, 0.5, 1260)
    none = (X.zone == "D") & ((X.flag == 1.0) | (kind != "slope"))
    y = rng.negative_binomial(1.0, 1.0 / 2.0, 1260) * (~none).to_numpy(float)
    theta = family.theta(*_size_terms(kind), intercept=kind != "fixed")
    model = SuperLSS(family, family.mean(*[cat("zone")] * in_mean), theta, discrete=kind == "slope")
    lambdas = 2.0 if kind == "special" else None
    model, _ = said_by(lambda: model.fit(X, y, lambdas=lambdas, retain_rows=False))
    model, rows = (
        pickle.loads(pickle.dumps(model)),
        X[none].sample(100, replace=True, random_state=1),
    )
    book, said = said_by(
        lambda: model.portfolio(
            rows, n_draws=2000, quantiles=(0.5,), parameter_uncertainty=uncertain
        )
    )
    mean, size, *zero = said_by(lambda: model.predict_parameters(rows).to_numpy().T)[0]
    zero, finite = (zero[0] if zero else 0.0), kind in ("fixed", "capped")
    extra = (zero + (1.0 / size if finite else 0.0)) / (1.0 - zero)
    # The mean of 2,000 totals has a standard error of about 0.3, their spread one of 2%.
    assert (mean.sum() < 1e-3) == in_mean
    assert book.total_mean == pytest.approx(mean.sum(), abs=1.5)
    assert book.total_quantiles[0.5] == pytest.approx(mean.sum(), abs=1.5)
    assert book.total_sd == pytest.approx(np.sqrt(np.sum(mean + mean**2 * extra)), rel=0.1, abs=0.1)
    assert ("100 rows whose theta has no estimate" in " ".join(map(str, said))) == (not finite)
    held = {"mean": in_mean and uncertain, "theta": kind != "fixed" and uncertain}
    assert {name: name in book.held_rows for name in held} == held
    assert book.held_rows.get("theta", 100) == 100


@pytest.mark.pins_behaviour
def test_a_draw_at_the_fit_is_the_prediction_of_a_parameter_between_walls() -> None:
    """Pins that a draw equal to the fit reads the rows' predicted parameters, their offsets and
    ``shift`` included, where the draws are taken about the fit: the shape's predictor is moved
    by 2, across which its link is far from its tangent."""
    family = GeneralizedParetoLSS()
    y = 1000.0 * stats.genpareto.ppf((np.arange(300) + 0.5) / 300, 0.3)
    fitted = _fitted_alone(family, [family.scale(), family.shape()], y)
    draw = PosteriorDraws(
        coefficients=np.asarray(fitted.coefficients)[None, :],
        covariance_kind="fixed",
        seed=0,
        coefficient_names=tuple(fitted.layout.coefficient_names),
    )
    rows, offset = pd.DataFrame(index=range(3)), np.array([-2.0, 0.0, 2.0])
    shift = np.column_stack([np.zeros(3), [0.0, 2.0, -2.0]])
    blocks = posterior_parameters(fitted, rows, draw, offsets={"shape": offset}, shift=shift)
    _, theta = next(iter(blocks))
    expected = fitted.predict_parameters(rows, offsets={"shape": offset + shift[:, 1]})
    np.testing.assert_allclose(theta[0], expected, rtol=1e-12)


@pytest.mark.pins_behaviour
def test_draws_of_an_unwalled_parameter_go_through_its_inverse_link(fit_case) -> None:
    """Pins the push-forward of a family no parameter of which lies between two walls: each
    draw's predictor through the fitted inverse link."""
    fitted, X, _ = fit_case
    head = X.iloc[:40]
    drawn = posterior_draws(fitted, 32, seed=3)
    _, theta = next(iter(posterior_parameters(fitted, head, drawn)))
    design = build_joint_prediction_design(
        as_eager_frame(head), fitted.compiled_predictors, fitted.layout
    )
    for index, state in enumerate(fitted.layout.predictors):
        eta = drawn.coefficients[:, state.coefficient_slice] @ design.local[state.name].T
        np.testing.assert_allclose(theta[:, :, index], state.link.inverse(eta), rtol=1e-12)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("quantity", [("parameter", None), ("quantile", 0.9)])
@pytest.mark.parametrize("parameter", ["shape", "power", "skew"])
def test_bounds_read_the_draws_of_a_parameter_at_its_wall_that_stay_there(
    parameter, quantity
) -> None:
    """Pins that a parameter between two walls is drawn for its bounds as ``posterior_parameters``
    draws it, at rows whose offsets differ. Mutation check: drawn about another row's fitted
    predictor."""
    family, predictors, y = _wall_case(parameter)
    fitted, rows = _fitted_alone(family, predictors, y), pd.DataFrame(index=range(3))
    quantity = (quantity[0], quantity[1] or parameter)
    drawn, offsets = posterior_draws(fitted, 50, seed=3), {parameter: np.array([-1.0, 0.0, 1.0])}
    _, theta = next(iter(posterior_parameters(fitted, rows, drawn, offsets=offsets)))
    want = resolve_quantity(fitted.family, quantity)(theta.reshape(150, -1)).reshape(50, 3)
    _, read = posterior_bounds(
        fitted, rows, quantity, draws=drawn, offsets=offsets, return_draws=True
    )
    np.testing.assert_allclose(read, want, rtol=1e-12)


def _blocks_of_rows(monkeypatch, design_rows: int, cells: int) -> None:
    """Form designs ``design_rows`` rows at a time and summaries ``cells`` draws at a time."""
    monkeypatch.setattr(design_module, "DESIGN_BLOCK_ROWS", design_rows)
    monkeypatch.setattr(posterior_module, "DESIGN_BLOCK_ROWS", design_rows, raising=False)
    monkeypatch.setattr(posterior_module, "_PIECE_CELLS", cells, raising=False)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("chunk_rows", [None, 23])
@pytest.mark.parametrize(
    "quantity",
    [
        "mean",
        ("parameter", "scale"),
        ("quantile", 0.9),
        ("cdf", 2.0),
        ("expected_shortfall", 0.9),
        lambda theta: theta[:, 0] * theta[:, 1],
    ],
)
def test_posterior_bounds_summarise_each_rows_own_draws(
    weighted_gamma_case, monkeypatch, quantity, chunk_rows
) -> None:
    """Pins what the bounds are: each row's mean, sd and quantiles of the quantity at its draws.

    The plain definition reads every draw of one row at a time, with the row's offset and prior
    weight. The frame is several blocks of rows and several pieces of each, and the numbers are
    the same bits on one worker or four. Mutation checks: an offset or a weight read from the
    head of the frame on every piece, or ``ddof=0``, fails.
    """
    from superglm._parallel import parallel_config

    fitted, X, weights = weighted_gamma_case
    head, w = X.iloc[:60], weights[:60]
    drawn = posterior_draws(fitted, 50, seed=4)
    offsets = {"mean": np.linspace(-0.4, 0.4, len(head))}
    theta = np.concatenate(
        [block for _, block in posterior_parameters(fitted, head, drawn, offsets=offsets)], axis=1
    )
    want = np.array(
        [
            resolve_quantity(fitted.family, quantity, weights=np.full(50, w[row]))(theta[:, row])
            for row in range(len(head))
        ]
    )
    _blocks_of_rows(monkeypatch, 16, 5 * 50 + 1)
    bounds = []
    for workers in (1, 4):
        with parallel_config(n_jobs=workers):
            bounds.append(
                posterior_bounds(
                    fitted,
                    head,
                    quantity,
                    level=0.8,
                    draws=drawn,
                    offsets=offsets,
                    weights=w,
                    chunk_rows=chunk_rows,
                    return_draws=True,
                )
            )
    for frame, draws in bounds:
        np.testing.assert_allclose(draws, want.T, rtol=1e-12)
        np.testing.assert_allclose(frame["mean"], want.mean(axis=1), rtol=1e-12)
        np.testing.assert_allclose(frame["sd"], want.std(axis=1, ddof=1), rtol=1e-10)
        np.testing.assert_allclose(
            frame[["lower", "upper"]].to_numpy().T,
            np.quantile(want, [0.1, 0.9], axis=1),
            rtol=1e-12,
        )
        assert np.array_equal(frame.to_numpy(), bounds[0][0].to_numpy())


@pytest.mark.parametrize("quantity", ["mean", ("parameter", "location")])
def test_bounds_of_one_parameter_push_the_draws_through_that_one_alone(
    fit_case, monkeypatch, quantity
) -> None:
    """Work count: a quantity that is the location takes no draw of the scale; a quantile of the
    response takes both."""
    fitted, X, _ = fit_case
    head, n_draws = X.iloc[:40], 64
    cells = np.zeros(2, dtype=int)
    inverse = DenseDistributionalModel.inverse_on_domain

    def counted(self, column, index):
        cells[index] += column.size
        return inverse(self, column, index)

    monkeypatch.setattr(DenseDistributionalModel, "inverse_on_domain", counted)
    posterior_bounds(fitted, head, quantity, n_draws=n_draws)
    # The fit's own parameters take one cell a row of each.
    assert cells.tolist() == [(n_draws + 1) * len(head), len(head)]
    cells[:] = 0
    posterior_bounds(fitted, head, ("quantile", 0.5), n_draws=n_draws)
    assert cells.tolist() == [(n_draws + 1) * len(head)] * 2


@pytest.mark.pins_behaviour
def test_bounds_of_an_overridden_mean_read_what_it_reads(fit_case) -> None:
    """Pins the mean of a subclass that says its own: it inherits its base's ``mean_parameter``,
    which is not its mean. Mutation check: with the name read off the family as it stands the
    bounds are the location's."""

    class _ShiftedMean(GaussianLS):
        def default_prediction(self, theta):
            return np.asarray(theta)[:, 0] + np.asarray(theta)[:, 1]

    fitted, X, _ = fit_case
    family = fitted.family
    shifted = DenseDistributionalModel(
        family=_ShiftedMean(
            **{f.name: getattr(family, f.name) for f in dataclasses.fields(family)}
        ),
        _fit_state=fitted.fit_state,
    )
    drawn = posterior_draws(fitted, 16, seed=2)
    pushed = posterior_bounds(shifted, X.iloc[:9], "mean", draws=drawn)
    summed = posterior_bounds(shifted, X.iloc[:9], lambda t: t[:, 0] + t[:, 1], draws=drawn)
    np.testing.assert_allclose(pushed.to_numpy(), summed.to_numpy(), rtol=1e-12)


def test_bounds_of_one_parameter_do_not_read_the_draws_of_another(fit_case) -> None:
    """A draw that puts the scale outside its support refuses the scale's bounds, not the
    location's."""
    fitted, X, _ = fit_case
    head = X.iloc[:12]
    drawn = posterior_draws(fitted, 8, seed=3)
    coefficients = np.array(drawn.coefficients)
    coefficients[3, fitted.layout.predictors[1].coefficient_slice.start] = 1000.0
    astray = dataclasses.replace(drawn, coefficients=coefficients)
    with pytest.raises(ValueError, match="scale.*supported"):
        posterior_bounds(fitted, head, ("parameter", "scale"), draws=astray)
    pd.testing.assert_frame_equal(
        posterior_bounds(fitted, head, ("parameter", "location"), draws=astray),
        posterior_bounds(fitted, head, ("parameter", "location"), draws=drawn),
    )


def test_bounds_of_one_parameter_keep_a_row_without_a_value_of_another() -> None:
    """Two draws take the mean's predictor at ``x = 1`` below zero, under ``PowerLink(-1)``: the
    mean's summary there is NaN, and the scale's is not."""
    from superglm.links import PowerLink

    x = np.linspace(0.0, 1.0, 40)
    y = np.where(x < 0.5, 1.0, 4.0) * np.tile([0.4, 1.6], 20)
    fitted = (
        model_from_templates(
            family=GammaLS(),
            predictors=[
                Predictor("mean", {"x": Numeric()}, link=PowerLink(-1.0)),
                Predictor("scale", {}),
            ],
        )
        .fit(pd.DataFrame({"x": x}), y)
        ._require_fitted()
    )
    names = tuple(fitted.layout.coefficient_names)
    beta = np.asarray(fitted.coefficients)
    coefficients = np.tile(beta, (8, 1))
    coefficients[:2, names.index("mean:x")] = -0.01 - beta[names.index("mean:(intercept)")]
    drawn = PosteriorDraws(coefficients, "fixed", 0, names)
    head = pd.DataFrame({"x": [0.0, 1.0]})
    with pytest.warns(UserWarning, match="posterior summaries are NaN"):
        mean = posterior_bounds(fitted, head, "mean", draws=drawn)
    assert np.isfinite(mean.iloc[0]).all() and mean.iloc[1].drop("estimate").isna().all()
    scale = posterior_bounds(fitted, head, ("parameter", "scale"), draws=drawn)
    assert np.isfinite(scale.to_numpy()).all()


def test_parameter_bounds_bracket_the_plug_in_estimate(fit_case) -> None:
    fitted, X, _ = fit_case
    head = X.iloc[:200]
    bounds = posterior_bounds(fitted, head, ("parameter", "scale"), level=0.9, n_draws=400, seed=5)

    assert list(bounds.columns) == ["estimate", "mean", "sd", "lower", "upper"]
    assert bounds.index.equals(head.index)
    theta = fitted.predict_parameters(head)
    np.testing.assert_allclose(bounds["estimate"].to_numpy(), theta[:, 1])
    inside = (bounds["lower"] <= bounds["estimate"]) & (bounds["estimate"] <= bounds["upper"])
    assert float(inside.mean()) >= 0.95
    assert np.all(bounds["sd"].to_numpy() > 0.0)

    shifted, quantity_draws = posterior_bounds(
        fitted,
        head,
        ("parameter", "location"),
        n_draws=64,
        seed=5,
        offsets={"location": np.full(len(head), 0.25)},
        return_draws=True,
    )
    base = posterior_bounds(fitted, head, ("parameter", "location"), n_draws=64, seed=5)
    np.testing.assert_allclose(shifted["estimate"] - base["estimate"], 0.25)
    # The offset moves the drawn predictor too, not only the plug-in estimate.
    np.testing.assert_allclose(shifted["mean"] - base["mean"], 0.25)
    assert quantity_draws.shape == (64, len(head))
    np.testing.assert_allclose(quantity_draws.mean(axis=0), shifted["mean"].to_numpy())
    np.testing.assert_allclose(quantity_draws.std(axis=0, ddof=1), shifted["sd"].to_numpy())


def test_named_quantities_follow_the_family(fit_case) -> None:
    fitted, X, _ = fit_case
    head = X.iloc[:120]
    drawn = posterior_draws(fitted, 200, seed=6)

    median = posterior_bounds(fitted, head, ("quantile", 0.5), draws=drawn)
    extreme = posterior_bounds(fitted, head, ("quantile", 0.99), draws=drawn)
    width = lambda frame: float((frame["upper"] - frame["lower"]).mean())  # noqa: E731
    assert width(extreme) > width(median)

    location = posterior_bounds(fitted, head, ("parameter", "location"), draws=drawn)
    np.testing.assert_allclose(
        posterior_bounds(fitted, head, lambda theta: theta[:, 0], draws=drawn).to_numpy(),
        location.to_numpy(),
    )
    np.testing.assert_allclose(
        posterior_bounds(fitted, head, "mean", draws=drawn).to_numpy(), location.to_numpy()
    )

    probability = np.nextafter(1.0, 0.0)
    shortfall = posterior_bounds(fitted, head, ("expected_shortfall", probability), draws=drawn)
    tail = posterior_bounds(fitted, head, ("quantile", probability), draws=drawn)
    assert np.all(shortfall["estimate"].to_numpy() >= tail["estimate"].to_numpy())
    theta = fitted.predict_parameters(head)
    z = special.ndtri(probability)
    want = theta[:, 0] + theta[:, 1] * np.exp(-0.5 * z * z) / (
        np.sqrt(2.0 * np.pi) * (1.0 - probability)
    )
    np.testing.assert_allclose(
        shortfall["estimate"].to_numpy(),
        want,
        rtol=16.0 * np.finfo(np.float64).eps,
    )

    cdf = posterior_bounds(fitted, head, ("cdf", 0.4), draws=drawn)
    exceedance = posterior_bounds(fitted, head, ("exceedance", 0.4), draws=drawn)
    np.testing.assert_allclose(cdf["estimate"].to_numpy() + exceedance["estimate"].to_numpy(), 1.0)

    with pytest.raises(ValueError, match="quantity"):
        resolve_quantity(fitted.family, ("nonsense", 1.0))
    with pytest.raises(ValueError, match="unknown parameter"):
        resolve_quantity(fitted.family, ("parameter", "shape"))
    with pytest.raises(NotImplementedError, match="quantile"):
        resolve_quantity(_NoDistributionFunctionFamily(fitted.family.parameters), ("quantile", 0.5))
    with pytest.raises(NotImplementedError, match="expected shortfall"):
        resolve_quantity(_UnitLawOnlyFamily(fitted.family), ("expected_shortfall", 0.5))


@pytest.mark.pins_behaviour
def test_named_posterior_bounds_refuse_non_finite_functional_draws(fit_case) -> None:
    """A control: a named quantity that is not finite at a draw refuses the bounds, as before.

    Its stub of the fitted model
    gains ``_predicted_parameters`` and ``inverse_on_domain``, which the reader now reads in place of ``predict_parameters``.
    """
    fitted, X, _ = fit_case
    head = X.iloc[:5]
    family = _FiniteEstimateInfiniteDrawFamily(fitted.family, len(head))
    stub = SimpleNamespace(
        family=family,
        predict_parameters=fitted.predict_parameters,
        _predicted_parameters=fitted._predicted_parameters,
        inverse_on_domain=fitted.inverse_on_domain,
        layout=fitted.layout,
        compiled_predictors=fitted.compiled_predictors,
        fit_state=fitted.fit_state,
    )

    with pytest.raises(ValueError, match="non-finite.*posterior.*quantity"):
        posterior_bounds(
            stub,
            head,
            ("expected_shortfall", 0.9),
            draws=posterior_draws(fitted, 4, seed=13),
        )


class _MeetingGaussian(GaussianLS):
    """A Gaussian whose quantile calls wait for each other, two at a time."""

    meeting = threading.Barrier(2)

    def quantile(self, p, theta):
        self.meeting.wait(timeout=30.0)
        return super().quantile(p, theta)


def test_predictive_quantiles_run_on_the_worker_pool_and_keep_a_seeds_draws(
    fit_case, monkeypatch
) -> None:
    """Two blocks of one chunk are read at once, which one thread cannot do, and the draws are
    the quantiles of one draw-major matrix of uniforms whatever the blocks and the workers."""
    fitted, X, _ = fit_case
    frame = X.iloc[:40]
    monkeypatch.setattr(posterior_module, "_QUANTILE_CELLS", 16 * 10)
    plain = posterior_predictive(fitted, frame, 16, seed=5)
    uniforms = np.random.default_rng(np.random.SeedSequence(5).spawn(2)[1]).uniform(
        posterior_module._PROBABILITY_MARGIN,
        1.0 - posterior_module._PROBABILITY_MARGIN,
        size=(16, 40),
    )
    draws = posterior_draws(fitted, 16, seed=5)
    ((_, theta),) = posterior_parameters(fitted, frame, draws)
    expected = fitted.family.quantile(uniforms.reshape(-1), theta.reshape(-1, 2))
    assert np.array_equal(plain, expected.reshape(16, 40))

    meeting = DenseDistributionalModel(_MeetingGaussian(), fitted.fit_state)
    with parallel_config(n_jobs=2):
        assert np.array_equal(posterior_predictive(meeting, frame, 16, seed=5), plain)


def test_a_posterior_is_drawn_on_one_blas_thread(fit_case, monkeypatch) -> None:
    """The draws' eigensolver runs inside the one-thread scope: at 90 coefficients and 16 BLAS
    threads it took 70 ms a call, and 2 on one."""
    fitted, _, _ = fit_case
    held, solver = [], np.linalg.eigh

    def watched(matrix):
        held.append(blas_threads._pooled_sections)
        return solver(matrix)

    monkeypatch.setattr(np.linalg, "eigh", watched)
    posterior_draws(fitted, 4)
    assert held == [1]


def test_predictive_draws_simulate_the_response(fit_case) -> None:
    fitted, X, _ = fit_case
    head = X.iloc[:150]
    plug_in = posterior_predictive(fitted, head, 50, parameter_uncertainty=False, seed=7)
    assert plug_in.shape == (50, 150)

    theta = fitted.predict_parameters(head)
    tolerance = 3.0 * theta[:, 1] / np.sqrt(50.0)
    assert np.mean(np.abs(plug_in.mean(axis=0) - theta[:, 0]) <= tolerance) >= 0.95

    total = posterior_predictive(
        fitted,
        head,
        50,
        parameter_uncertainty=False,
        reduce=lambda block: block.sum(axis=1),
        seed=7,
    )
    assert total.shape == (50,)
    np.testing.assert_allclose(total, plug_in.sum(axis=1))
    np.testing.assert_allclose(
        posterior_predictive(fitted, head, 50, parameter_uncertainty=False, reduce="sum", seed=7),
        total,
    )

    joint = posterior_predictive(fitted, head, 40, seed=7)
    assert joint.shape == (40, 150)
    assert float(joint.std()) > 0.0


def test_a_family_without_a_quantile_refuses_to_simulate(fit_case) -> None:
    fitted, X, _ = fit_case
    stub = SimpleNamespace(family=_NoDistributionFunctionFamily(fitted.family.parameters))
    with pytest.raises(NotImplementedError, match="quantile"):
        posterior_predictive(stub, X.iloc[:5], 4)


def test_prior_weights_put_every_named_quantity_on_the_row_law(weighted_gamma_case) -> None:
    fitted, X, weights = weighted_gamma_case
    head, w = X.iloc[:120], weights[:120]
    drawn = posterior_draws(fitted, 200, seed=6)
    family = fitted.family
    theta = np.asarray(fitted.predict_parameters(head))
    levels = np.full(len(head), 0.9)

    weighted = posterior_bounds(fitted, head, ("quantile", 0.9), draws=drawn, weights=w)
    unit = posterior_bounds(fitted, head, ("quantile", 0.9), draws=drawn)
    np.testing.assert_allclose(
        weighted["estimate"].to_numpy(), family.quantile_prior_weighted(levels, theta, w)
    )
    # An exposure below one spreads the gamma out at an unchanged mean, so the
    # row's own upper quantile sits above the unit-weight one everywhere.
    assert np.all(weighted["estimate"].to_numpy() > unit["estimate"].to_numpy())
    assert np.all(weighted["lower"].to_numpy() <= weighted["estimate"].to_numpy())
    assert np.all(weighted["estimate"].to_numpy() <= weighted["upper"].to_numpy())

    threshold = np.full(len(head), 2.0)
    cdf = posterior_bounds(fitted, head, ("cdf", 2.0), draws=drawn, weights=w)
    exceedance = posterior_bounds(fitted, head, ("exceedance", 2.0), draws=drawn, weights=w)
    np.testing.assert_allclose(
        cdf["estimate"].to_numpy(), family.cdf_prior_weighted(threshold, theta, w)
    )
    np.testing.assert_allclose(cdf["estimate"] + exceedance["estimate"], 1.0)

    shortfall = posterior_bounds(fitted, head, ("expected_shortfall", 0.9), draws=drawn, weights=w)
    assert np.all(shortfall["estimate"].to_numpy() >= weighted["estimate"].to_numpy())

    # The prior weight scales the gamma's shape and its scale together, so the
    # row law keeps the unit-weight mean and ``"mean"`` must not move at all.
    assert np.array_equal(
        posterior_bounds(fitted, head, "mean", draws=drawn, weights=w).to_numpy(),
        posterior_bounds(fitted, head, "mean", draws=drawn).to_numpy(),
    )


def test_unit_prior_weights_leave_the_primitive_bit_identical(weighted_gamma_case) -> None:
    fitted, X, _ = weighted_gamma_case
    head = X.iloc[:60]
    ones = np.ones(len(head))
    drawn = posterior_draws(fitted, 64, seed=8)

    for quantity in (("quantile", 0.9), ("cdf", 2.0), ("expected_shortfall", 0.9), "mean"):
        assert np.array_equal(
            posterior_bounds(fitted, head, quantity, draws=drawn, weights=ones).to_numpy(),
            posterior_bounds(fitted, head, quantity, draws=drawn).to_numpy(),
        ), quantity
    assert np.array_equal(
        posterior_predictive(fitted, head, 20, seed=8, weights=ones),
        posterior_predictive(fitted, head, 20, seed=8),
    )
    assert not np.array_equal(
        posterior_predictive(fitted, head, 20, seed=8, weights=np.full(len(head), 0.5)),
        posterior_predictive(fitted, head, 20, seed=8),
    )


def test_prior_weights_are_chunked_in_step_with_their_rows(weighted_gamma_case) -> None:
    fitted, X, weights = weighted_gamma_case
    head, w = X.iloc[:40], weights[:40]
    reversed_weights = w[::-1].copy()
    drawn = posterior_draws(fitted, 32, seed=3)

    whole = posterior_bounds(fitted, head, ("quantile", 0.75), draws=drawn, weights=w)
    chunked = posterior_bounds(
        fitted, head, ("quantile", 0.75), draws=drawn, weights=w, chunk_rows=7
    )
    design = build_joint_prediction_design(
        as_eager_frame(head), fitted.compiled_predictors, fitted.layout
    )
    assert np.array_equal(design.local["scale"], np.ones((len(head), 1)))
    mean_state = next(state for state in fitted.layout.predictors if state.name == "mean")
    product_scale = np.linalg.norm(design.local["mean"], ord=np.inf) * np.max(
        np.abs(drawn.coefficients[:, mean_state.coefficient_slice])
    )
    eps = np.finfo(float).eps
    q_eps = design.local["mean"].shape[1] * eps
    dot_bound = 2.0 * q_eps / (1.0 - q_eps) * product_scale
    # This fixture's intercept-only scale leaves each draw's Gamma shape fixed.
    # Its quantile is linear in the mean, so log-link perturbations propagate
    # relatively without a bound on scipy's inverse incomplete gamma function.
    # Positive quantiles preserve that relative bound under interpolation.
    # The two paths allow four eps for exp (as in the pushforward test), six
    # for their two multiplies and division, and six for interpolation.
    quantity_rtol = np.expm1(dot_bound + 16.0 * eps / (1.0 - 16.0 * eps))
    for column in ("estimate", "lower", "upper"):
        np.testing.assert_allclose(
            chunked[column].to_numpy(), whole[column].to_numpy(), rtol=quantity_rtol, atol=0.0
        )
    # A weight vector read from the head of the frame on every chunk, or read
    # in the wrong row order, agrees on nothing but an accident.
    shuffled = posterior_bounds(
        fitted, head, ("quantile", 0.75), draws=drawn, weights=reversed_weights
    )
    assert not np.allclose(
        shuffled["estimate"].to_numpy(),
        whole["estimate"].to_numpy(),
        rtol=quantity_rtol,
        atol=0.0,
    )

    # The predictive uniforms are drawn per chunk, so a weighted and an
    # unweighted run of the same seed and chunking share their uniforms: the
    # two simulated responses must invert to the same probability row by row,
    # which a misaligned weight vector cannot do.
    family = fitted.family
    theta = np.asarray(fitted.predict_parameters(head))
    for chunk_rows in (None, 7):
        kwargs = {"parameter_uncertainty": False, "seed": 9, "chunk_rows": chunk_rows}
        plain = posterior_predictive(fitted, head, 20, **kwargs)
        row_law = posterior_predictive(fitted, head, 20, weights=w, **kwargs)
        stacked = np.tile(theta, (20, 1))
        np.testing.assert_allclose(
            family.cdf_prior_weighted(row_law.reshape(-1), stacked, np.tile(w, 20)),
            family.cdf(plain.reshape(-1), stacked),
            rtol=1.0e-8,
            atol=1.0e-10,
        )
        misaligned = posterior_predictive(fitted, head, 20, weights=reversed_weights, **kwargs)
        assert not np.allclose(misaligned, row_law)


def test_a_family_without_the_prior_weighted_law_refuses(fit_case) -> None:
    fitted, X, _ = fit_case
    head = X.iloc[:12]
    weights = np.full(len(head), 0.5)
    family = _UnitLawOnlyFamily(fitted.family)
    stub = SimpleNamespace(family=family)

    # Never the unit law: a family that cannot state the weighted row law
    # refuses instead of quietly inverting the unweighted one.
    with pytest.raises(NotImplementedError, match="_UnitLawOnlyFamily"):
        resolve_quantity(family, ("quantile", 0.5), weights=weights)
    with pytest.raises(NotImplementedError, match="_UnitLawOnlyFamily"):
        posterior_predictive(stub, head, 4, weights=weights)
    with pytest.raises(NotImplementedError, match="_UnitLawOnlyFamily"):
        posterior_bounds(
            stub, head, ("cdf", 0.0), draws=posterior_draws(fitted, 4), weights=weights
        )
    with pytest.raises(ValueError, match="one positive prior weight"):
        posterior_predictive(fitted, head, 4, weights=np.ones(len(head) + 1))
    with pytest.raises(ValueError, match="one positive prior weight"):
        posterior_bounds(fitted, head, "mean", n_draws=4, weights=np.zeros(len(head)))


def test_simultaneous_critical_value_exceeds_the_pointwise_one() -> None:
    rng = np.random.default_rng(11)
    width = 4
    beta_hat = np.zeros(width)
    coefficients = rng.standard_normal((20_000, width))
    grid = np.eye(width)
    standard_error = np.ones(width)

    critical = simultaneous_critical_value(
        grid, slice(0, width), coefficients, beta_hat, standard_error, alpha=0.05
    )
    assert critical >= stats.norm.ppf(0.975)
    assert critical == pytest.approx(2.4909, abs=0.1)

    packed = PosteriorDraws(
        coefficients=coefficients,
        covariance_kind="fixed",
        seed=11,
        coefficient_names=tuple(f"b[{index}]" for index in range(width)),
    )
    assert (
        simultaneous_critical_value(grid, slice(0, width), packed, beta_hat, standard_error)
        == critical
    )


def test_a_simultaneous_band_reads_every_block_of_its_grid(monkeypatch) -> None:
    """Kills a block of points left out: the largest deviation is in the last, a ragged one."""
    rng = np.random.default_rng(12)
    coefficients = rng.standard_normal((200, 3))
    grid = rng.uniform(-1.0, 1.0, size=(23, 3)) * np.linspace(0.1, 4.0, 23)[:, None]
    arguments = (grid, slice(0, 3), coefficients, np.zeros(3), np.ones(23))
    largest = np.max(np.abs(coefficients @ grid.T), axis=1)
    monkeypatch.setattr(posterior_module, "_GRID_POINTS", 5)
    assert simultaneous_critical_value(*arguments) == pytest.approx(
        np.quantile(largest, 0.95), rel=1e-12
    )


def test_simultaneous_critical_value_floors_a_two_draw_undershoot() -> None:
    coefficients = np.array([[-0.25], [0.25]])
    critical = simultaneous_critical_value(
        np.ones((1, 1)),
        slice(0, 1),
        coefficients,
        np.zeros(1),
        np.ones(1),
        alpha=0.05,
    )

    assert critical == stats.norm.isf(0.025)


def test_simultaneous_critical_value_retains_a_larger_simulated_multiplier() -> None:
    coefficients = np.array([[-3.0], [3.0]])
    critical = simultaneous_critical_value(
        np.ones((1, 1)),
        slice(0, 1),
        coefficients,
        np.zeros(1),
        np.ones(1),
        alpha=0.05,
    )

    assert critical == 3.0


def _covariance_shim(covariance: np.ndarray) -> SimpleNamespace:
    width = len(covariance)
    return SimpleNamespace(
        inference=SimpleNamespace(covariance=covariance, reconciliation_tolerance=1.0e-6),
        result=SimpleNamespace(coefficients=np.zeros(width)),
        prediction_coefficients=np.zeros(width),
        layout=SimpleNamespace(
            coefficient_names=tuple(f"b[{index}]" for index in range(width)),
            n_coefficients=width,
        ),
        smoothing=None,
        fit_state=SimpleNamespace(
            result=SimpleNamespace(fit_id="covariance-shim"), revision=1, hand_edit=None
        ),
    )


def test_generated_draws_reject_other_basis_and_successful_refit() -> None:
    X, y = _simulated(n=120)

    def fit(frame):
        return model_from_templates(
            family=GaussianLS(),
            predictors=[Predictor("location", {"x": Spline("cr", k=5)}), Predictor("scale", {})],
        ).fit(frame, y, lambdas={"location:x#wiggle": 1.0})

    model = fit(X)
    fitted = model._require_fitted()
    draws = posterior_draws(fitted, 8)
    other = fit(X.assign(x=3.0 * X.x + 2.0))._require_fitted()
    assert fitted.layout.coefficient_names == other.layout.coefficient_names
    assert fitted.fit_state.revision == other.fit_state.revision
    with pytest.raises(ValueError, match="fit.*revision|different fit"):
        list(posterior_parameters(other, X, draws))
    retained = dataclasses.replace(draws, coefficients=draws.coefficients[:2])
    assert list(posterior_parameters(fitted, X, retained))
    revised = DenseDistributionalModel(
        family=fitted.family,
        _fit_state=dataclasses.replace(fitted.fit_state, revision=fitted.fit_state.revision + 1),
    )
    with pytest.raises(ValueError, match="different fit or revision"):
        list(posterior_parameters(revised, X, retained))
    with pytest.raises(ValueError):
        model.fit(X, np.full(len(y), np.nan))
    assert list(posterior_parameters(model._require_fitted(), X, draws))
    model.fit(X, y + 0.1, lambdas={"location:x#wiggle": 1.0})
    with pytest.raises(ValueError, match="fit.*revision|different fit"):
        list(posterior_parameters(model._require_fitted(), X, draws))


def test_one_manual_draw_pushes_forward_but_cannot_estimate_bounds(fit_case) -> None:
    fitted, X, _ = fit_case
    draws = PosteriorDraws(
        fitted.result.coefficients[None, :], "fixed", 42, fitted.layout.coefficient_names
    )
    assert list(posterior_parameters(fitted, X.iloc[:2], draws))
    with pytest.raises(ValueError, match="at least 2"):
        posterior_bounds(fitted, X.iloc[:2], "mean", draws=draws)


@pytest.mark.parametrize("reduce", [None, "sum", "callable"])
def test_predictive_refuses_real_lognormal_overflow_before_reduction(reduce) -> None:
    from superglm.distributional.families.log_normal import LogNormalLS

    X = pd.DataFrame({"x": np.linspace(-1, 1, 60)})
    y = np.exp(np.random.default_rng(71).normal(size=len(X)))
    fitted = (
        model_from_templates(
            family=LogNormalLS(parametrisation="location"),
            predictors=[Predictor("location", {}), Predictor("scale", {})],
        )
        .fit(X, y)
        ._require_fitted()
    )
    finite = posterior_predictive(fitted, X, 8, parameter_uncertainty=False)
    assert np.all(np.isfinite(finite)) and np.all(finite > 0)
    seen = []

    def reducer(block):
        seen.append(block)
        return block.sum(axis=1)

    with np.errstate(over="ignore"), pytest.raises(ValueError, match="non-finite predictive"):
        posterior_predictive(
            fitted,
            X,
            8,
            parameter_uncertainty=False,
            offsets={"location": np.full(len(X), 1000.0)},
            reduce=reducer if reduce == "callable" else reduce,
        )
    assert not seen


def test_a_negative_eigenvalue_is_an_error_and_a_null_direction_is_a_clip() -> None:
    with pytest.raises(ValueError, match="negative"):
        posterior_draws(_covariance_shim(np.diag([1.0, -0.5])), 8)

    rank_deficient = posterior_draws(_covariance_shim(np.diag([1.0, 0.0])), 64, seed=13)
    assert np.all(rank_deficient.coefficients[:, 1] == 0.0)
    assert float(rank_deficient.coefficients[:, 0].std()) > 0.0

    # A rounding-scale negative eigenvalue with positive marginal variances
    # can be clipped if the PSD root reconstructs the covariance. Negative
    # marginal variance has no unit-invariant reconciliation floor.
    epsilon = np.finfo(float).eps
    rounded_covariance = np.array([[1.0, 1.0 + epsilon], [1.0 + epsilon, 1.0]])
    round_off = posterior_draws(_covariance_shim(rounded_covariance), 64, seed=13)
    assert np.max(np.abs(round_off.coefficients[:, 0] - round_off.coefficients[:, 1])) <= (
        4 * epsilon * np.max(np.abs(round_off.coefficients))
    )
    assert float(round_off.coefficients[:, 0].std()) > 0.0


_U = 2.0**-53


def _tied_covariance(spectrum: tuple[float, ...]) -> np.ndarray:
    """``R diag(spectrum) R'`` with a repeated eigenvalue at positions 1 and 2.

    Every variance lies in ``[0.5, 2)``, so the factor's power-of-two scaling is the identity
    and the tie reaches the eigensolver.
    """
    rotation, _ = np.linalg.qr(np.random.default_rng(91).standard_normal((len(spectrum),) * 2))
    covariance = (rotation * np.asarray(spectrum)) @ rotation.T
    covariance = 0.5 * (covariance + covariance.T)
    assert np.all((np.diag(covariance) >= 0.5) & (np.diag(covariance) < 2.0))
    return covariance


def _another_eigensolver(monkeypatch) -> None:
    """Make ``np.linalg.eigh`` answer as another LAPACK may: every other vector's sign flipped
    and the tied pair at positions 1 and 2 rotated inside its eigenspace."""
    real = np.linalg.eigh
    turn = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])

    def other(matrix, *args, **kwargs):
        values, vectors = real(matrix, *args, **kwargs)
        values, vectors = values.copy(), vectors.copy()
        vectors[:, ::2] = -vectors[:, ::2]
        vectors[:, 1:3] = vectors[:, 1:3] @ turn
        return values, vectors

    monkeypatch.setattr(np.linalg, "eigh", other)


@pytest.mark.parametrize(
    "spectrum", [(0.6, 1.0, 1.0, 1.4), (0.0, 1.0, 1.0, 1.4)], ids=["definite", "semidefinite"]
)
def test_one_seed_draws_the_same_coefficients_whatever_basis_the_eigensolver_picks(
    monkeypatch, spectrum
) -> None:
    """Another valid eigenbasis (flipped signs, another basis of a repeated eigenvalue) draws
    the same coefficients to rounding.

    The parent's factor ``Q diag(sqrt(lambda))`` carried the basis into every draw, so macOS
    (Accelerate) and Linux (OpenBLAS) drew different coefficients from one seed, and the
    editor's simulated check levels moved by Monte Carlo noise between them.
    """
    covariance = _tied_covariance(spectrum)
    drawn = posterior_draws(_covariance_shim(covariance), 64, seed=13).coefficients
    _another_eigensolver(monkeypatch)
    other = posterior_draws(_covariance_shim(covariance), 64, seed=13).coefficients
    bound = 64 * len(spectrum) * _U * np.max(np.abs(drawn))
    np.testing.assert_allclose(other, drawn, rtol=0, atol=bound)


def _null_eigenvalue_rounded_to(monkeypatch, sign: float) -> None:
    """Make ``np.linalg.eigh`` round the least eigenvalue to ``sign u ||G||_2``, as LAPACK builds
    may round a null eigenvalue to either side of zero."""
    solver = np.linalg.eigh

    def rounded(matrix, *args, **kwargs):
        values, vectors = solver(matrix, *args, **kwargs)
        values = values.copy()
        values[0] = sign * _U * np.max(np.abs(values))
        return values, vectors

    monkeypatch.setattr(np.linalg, "eigh", rounded)


def test_a_null_eigenvalue_rounded_either_side_of_zero_moves_the_draws_by_about_root_u(
    monkeypatch,
) -> None:
    """One build rounds a semidefinite covariance's null eigenvalue to ``+u ||G||`` and another,
    with another eigenbasis, to ``-u ||G||``, which is clipped. The two roots differ by
    ``sqrt(u ||G||) q q'``, ``q`` the null eigenvector, so the draws agree to about
    ``sqrt(u ||G||)``, beyond rounding but far below the draws' own spread. Mutation check:
    the parent's ``Q diag(sqrt(lambda))`` carries the basis and moves the draws by order one."""
    covariance = _tied_covariance((0.0, 1.0, 1.0, 1.4))
    with monkeypatch.context() as patch:
        _null_eigenvalue_rounded_to(patch, 1.0)
        drawn = posterior_draws(_covariance_shim(covariance), 64, seed=13).coefficients
    with monkeypatch.context() as patch:
        _another_eigensolver(patch)
        _null_eigenvalue_rounded_to(patch, -1.0)
        other = posterior_draws(_covariance_shim(covariance), 64, seed=13).coefficients
    moved, scale = np.max(np.abs(other - drawn)), np.max(np.abs(drawn))
    assert 64 * len(covariance) * _U * scale < moved <= 4.0 * np.sqrt(_U * 1.4) * scale


@pytest.mark.pins_behaviour
def test_a_small_positive_mode_keeps_the_prediction_variance_it_carries() -> None:
    """Pins that the draw factor keeps every positive mode, as the parent's factor did. On a
    nearly constant input the location's two coefficients are tied, and the covariance's
    smallest scaled mode, a few ``u ||G||``, is all the variance of the location at the data.
    A Gaussian location and scale are orthogonal at the fit, so that variance is
    ``sigma_hat^2 / n`` at the input's mean, with ``sigma_hat^2`` the mean squared residual.
    Mutation check: zeroing modes within ``2 n u ||G||`` of zero leaves a spread of 4e-9."""
    X = pd.DataFrame({"x": 1.0 + 9e-8 * np.linspace(-1.0, 1.0, 100)})
    y = np.random.default_rng(123).normal(size=100)
    fitted = (
        model_from_templates(
            family=GaussianLS(),
            predictors=[Predictor("location", {"x": Numeric()}), Predictor("scale", {})],
        )
        .fit(X, y)
        ._require_fitted()
    )
    location = np.asarray(fitted.predict_parameters(X))[:, 0]
    expected = np.sqrt(np.mean((y - location) ** 2) / len(y))
    centre = pd.DataFrame({"x": [1.0]})
    row = build_joint_prediction_design(
        as_eager_frame(centre), fitted.compiled_predictors, fitted.layout
    ).local["location"][0]
    state = next(state for state in fitted.layout.predictors if state.name == "location")
    drawn = posterior_draws(fitted, 20_000, seed=42).coefficients[:, state.coefficient_slice]
    # The mode is about 3.6 u ||G||, and the float64 covariance's entries and eigensolver each
    # err by about u ||G||, so the covariance holds it only to tens of percent (0.070 here, the
    # parent's factor's value too). The check is that the variance is kept, not lost.
    assert 0.5 * expected < np.std(drawn @ row) < 2.0 * expected


def test_the_draw_factor_is_the_covariances_unique_symmetric_square_root() -> None:
    """With no power-of-two scaling the factor is the principal square root of ``V``: symmetric,
    squaring to ``V``, and equal to an independent (Schur-method) square root. The parent's
    ``Q diag(sqrt(lambda))`` is neither symmetric nor that root."""
    covariance = _tied_covariance((0.6, 1.0, 1.0, 1.4))
    factor = posterior_module._posterior_covariance_factor(covariance)
    n, scale = len(covariance), np.max(np.abs(factor))
    np.testing.assert_allclose(factor, factor.T, rtol=0, atol=16 * n * _U * scale)
    # Normwise: the eigensolver's error in the root is normwise, so a small entry of
    # |S| |S'| bounds none of it.
    gram = np.abs(factor) @ np.abs(factor).T
    residual = np.linalg.norm(factor @ factor.T - covariance)
    assert residual <= 32 * n * _U * max(np.linalg.norm(covariance), np.linalg.norm(gram))
    root = linalg.sqrtm(covariance)
    np.testing.assert_allclose(factor, np.real(root), rtol=0, atol=64 * n * _U * scale)


def _corrected_shim(*, lambdas, gradient, hessian, penalties=()) -> SimpleNamespace:
    shim = _covariance_shim(np.eye(2))
    terminal = shim.result
    terminal.solve_terminal = lambda rhs: np.asarray(rhs, dtype=float)
    terminal.converged = True
    terminal.family_likelihood_plan_identifier = "authenticated-shim-plan"
    terminal.coefficient_face = None
    terminal.config = SimpleNamespace(coefficient_curvature="observed")
    terminal.terminal_curvature = SimpleNamespace(
        requested_source="observed",
        actual_source="observed",
        fallback_count=0,
    )
    shim.layout.penalties = tuple(penalties)
    shim.layout.informed = None
    shim.smoothing = SimpleNamespace(
        lambdas=lambdas,
        terminal_gradient=gradient,
        smoothing_hessian=hessian,
        smoothing_hessian_certificate=(
            None if hessian is None else np.zeros_like(hessian, dtype=float)
        ),
        smoothing_response=None,
        convergence_reason="stationary",
        converged=True,
        terminal_fit=terminal,
        config=SimpleNamespace(hessian_certificate_fraction=0.1),
    )
    shim.fit_state = SimpleNamespace(
        smoothing=shim.smoothing,
        solver_result=terminal,
        family_likelihood_plan_identifier="authenticated-shim-plan",
        lambdas=lambdas,
        exact_face_components=(),
        hand_edit=None,
    )
    return shim


def test_the_smoothing_hessian_row_order_is_asserted_not_assumed() -> None:
    """A Hessian whose rows cannot be matched to its smoothing parameters is not applied.

    The conditional covariance comes back with the cause disclosed; the parent raised it.
    """
    lambdas = {"location:x#wiggle": 1.0, "scale:x#wiggle": 2.0}
    names = tuple(lambdas)
    shims = {
        "no row order": _corrected_shim(lambdas=lambdas, gradient=None, hessian=np.eye(2)),
        "lambda order": _corrected_shim(
            lambdas=lambdas,
            gradient={names[1]: 0.0, names[0]: 0.0},
            hessian=np.eye(2),
        ),
        "square": _corrected_shim(lambdas=lambdas, gradient={names[0]: 0.0}, hessian=np.eye(2)),
        "no layout penalty": _corrected_shim(
            lambdas=lambdas, gradient={names[0]: 0.0}, hessian=np.eye(1)
        ),
    }
    for cause, shim in shims.items():
        with pytest.warns(ConvergenceWarning, match=f"unavailable for this fit: .*{cause}"):
            covariance = posterior_covariance(shim, kind="corrected")
        np.testing.assert_array_equal(covariance, np.eye(2))


def test_posterior_draws_defend_their_own_shape() -> None:
    names = ("a", "b")
    with pytest.raises(ValueError, match="draws, coefficients"):
        PosteriorDraws(np.zeros(2), "fixed", 0, names)
    with pytest.raises(ValueError, match="finite"):
        PosteriorDraws(np.full((2, 2), np.nan), "fixed", 0, names)
    with pytest.raises(ValueError, match="coefficient_names"):
        PosteriorDraws(np.zeros((2, 3)), "fixed", 0, names)
    with pytest.raises(ValueError, match="covariance_kind"):
        PosteriorDraws(np.zeros((2, 2)), "approximate", 0, names)
    for provenance in ("id", ("", 1), ("id", True), ("id", 0), ("id", 1, 2)):
        with pytest.raises(ValueError, match="provenance"):
            PosteriorDraws(np.zeros((2, 2)), "fixed", 0, names, provenance)

    mismatched = _covariance_shim(np.eye(3))
    mismatched.prediction_coefficients = np.zeros(2)
    with pytest.raises(ValueError, match="does not match the fitted coefficients"):
        posterior_draws(mismatched, 4)


def test_quantity_and_reduce_contracts_are_enforced(fit_case) -> None:
    fitted, X, _ = fit_case
    head = X.iloc[:24]
    family = fitted.family

    with pytest.raises(ValueError, match="finite scalar"):
        resolve_quantity(family, ("quantile", "half"))
    with pytest.raises(ValueError, match="finite scalar"):
        resolve_quantity(family, ("quantile", np.inf))
    with pytest.raises(ValueError, match="strictly inside"):
        resolve_quantity(family, ("quantile", 1.5))
    with pytest.raises(ValueError, match="unsupported posterior quantity"):
        resolve_quantity(family, 42)
    with pytest.raises(ValueError, match="unsupported posterior quantity"):
        resolve_quantity(family, ("parameter",))
    with pytest.raises(NotImplementedError, match="default prediction"):
        resolve_quantity(_NoDistributionFunctionFamily(family.parameters), "mean")

    with pytest.raises(ValueError, match="one value per row"):
        posterior_bounds(fitted, head, lambda theta: theta, n_draws=4)

    calls: list[int] = []

    def flaky(theta: np.ndarray) -> np.ndarray:
        calls.append(len(theta))
        values = np.asarray(theta, dtype=float)[:, 0]
        return values if len(calls) == 1 else values[:-1]

    with pytest.raises(ValueError, match="one value per row"):
        posterior_bounds(fitted, head, flaky, n_draws=4)

    with pytest.raises(ValueError, match="n_draws"):
        posterior_predictive(fitted, head, 0)
    with pytest.raises(ValueError, match="one row per posterior draw"):
        posterior_predictive(
            fitted, head, 4, parameter_uncertainty=False, reduce=lambda block: block.sum(axis=0)
        )

    empty = X.iloc[:0]
    assert posterior_predictive(fitted, empty, 4, parameter_uncertainty=False).shape == (4, 0)
    with pytest.raises(ValueError, match="at least one row"):
        posterior_predictive(fitted, empty, 4, parameter_uncertainty=False, reduce="sum")


def test_bounds_carry_the_row_index_of_every_supported_frame(fit_case) -> None:
    import polars as pl

    fitted, X, _ = fit_case
    head = X.iloc[3:9]
    assert posterior_bounds(fitted, as_eager_frame(head), "mean", n_draws=4).index.equals(
        head.index
    )
    frame = pl.DataFrame({"x": head["x"].to_numpy(), "g": head["g"].to_list()})
    assert posterior_bounds(fitted, frame, "mean", n_draws=4).index.equals(pd.RangeIndex(len(head)))


def test_simultaneous_critical_value_validates_its_inputs() -> None:
    coefficients = np.zeros((8, 3))
    grid = np.eye(3)
    beta_hat = np.zeros(3)
    errors = np.ones(3)

    with pytest.raises(ValueError, match="draws, coefficients"):
        simultaneous_critical_value(grid, slice(0, 3), np.zeros(3), beta_hat, errors)
    with pytest.raises(ValueError, match="grid points, coefficients"):
        simultaneous_critical_value(np.zeros(3), slice(0, 3), coefficients, beta_hat, errors)
    with pytest.raises(ValueError, match="one standard error per grid point"):
        simultaneous_critical_value(grid, slice(0, 3), coefficients, beta_hat, np.ones(2))
    with pytest.raises(ValueError, match="alpha"):
        simultaneous_critical_value(grid, slice(0, 3), coefficients, beta_hat, errors, alpha=0.0)
    with pytest.raises(ValueError, match="grid_design columns"):
        simultaneous_critical_value(grid, slice(0, 2), coefficients, beta_hat, errors)


def test_the_primitive_validates_its_arguments(fit_case) -> None:
    fitted, X, _ = fit_case
    head = X.iloc[:5]

    with pytest.raises(ValueError, match="n_draws"):
        posterior_draws(fitted, 1)
    with pytest.raises(ValueError, match="level"):
        posterior_bounds(fitted, head, "mean", level=1.5)
    with pytest.raises(ValueError, match="chunk_rows"):
        list(posterior_parameters(fitted, head, posterior_draws(fitted, 4), chunk_rows=0))
    with pytest.raises(TypeError, match="PosteriorDraws"):
        list(posterior_parameters(fitted, head, np.zeros((4, fitted.layout.n_coefficients))))

    mismatched = PosteriorDraws(
        coefficients=np.zeros((4, fitted.layout.n_coefficients)),
        covariance_kind="fixed",
        seed=0,
        coefficient_names=tuple(f"b[{index}]" for index in range(fitted.layout.n_coefficients)),
    )
    with pytest.raises(ValueError, match="coefficient names"):
        list(posterior_parameters(fitted, head, mismatched))
    with pytest.raises(ValueError, match="reduce"):
        posterior_predictive(fitted, head, 4, reduce="mean")
