"""Public automatic-smoothing and Poisson-boundary behavior for NB2 LSS."""

from __future__ import annotations

import math
import re
import sys
import warnings
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy.stats import nbinom, poisson

import superglm as sg
import superglm.distributional.families.negative_binomial as negative_binomial_family
from superglm import SuperLSS, cat, s
from superglm.diagnostics.convergence import ConvergenceWarning
from superglm.distributional import NegativeBinomialLS, PoissonLS, Predictor
from superglm.distributional.posterior import posterior_covariance
from superglm.distributional.smoothing import counter_curvature, derivatives
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
from superglm.features import Spline
from superglm.types import LambdaPolicy
from tests.bound_predictor_fixtures import model_from_templates, with_offset_declarations

_INITIAL_LAMBDAS = {
    "mean:x_mean#wiggle": 0.8,
    "theta:x_theta#wiggle": 1.1,
}


def _overdispersed_fixture(n_rows: int = 480) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(2026083103)
    axis = np.linspace(-1.0, 1.0, n_rows)
    x_mean = rng.permutation(axis)
    x_theta = rng.permutation(axis)
    mean = np.exp(0.55 + 0.50 * np.sin(np.pi * x_mean) + 0.12 * x_mean)
    theta = np.exp(0.05 + 0.40 * np.cos(np.pi * x_theta) - 0.12 * x_theta)
    response = nbinom.rvs(
        n=theta,
        p=theta / (mean + theta),
        random_state=rng,
    ).astype(np.float64)
    return pd.DataFrame({"x_mean": x_mean, "x_theta": x_theta}), response


def _poisson_like_fixture(n_rows: int = 256) -> tuple[pd.DataFrame, np.ndarray]:
    probabilities = (np.arange(n_rows, dtype=np.float64) + 0.5) / n_rows
    response = poisson.ppf(probabilities, mu=2.0).astype(np.float64)
    rng = np.random.default_rng(2026083106)
    axis = np.linspace(-1.0, 1.0, n_rows)
    frame = pd.DataFrame(
        {
            "x_mean": rng.permutation(axis),
            "x_theta": rng.permutation(axis),
        }
    )
    return frame, response[rng.permutation(n_rows)]


def _model() -> SuperLSS:
    return model_from_templates(
        family=NegativeBinomialLS(),
        predictors=tuple(
            Predictor(
                name,
                {
                    f"x_{name}": Spline(
                        kind="cr",
                        n_knots=5,
                        knot_strategy="quantile_rows",
                        lambda_policy=LambdaPolicy.estimate(),
                    )
                },
            )
            for name in ("mean", "theta")
        ),
    )


def _fit_reml(
    model: SuperLSS,
    frame: pd.DataFrame,
    response: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> SuperLSS:
    return model.fit_reml(
        frame,
        response,
        sample_weight=sample_weight,
        lambdas=_INITIAL_LAMBDAS,
        max_reml_iter=100,
        reml_tol=1.0e-6,
        max_log_step=1.0,
        max_inner_iter=100,
        inner_tol=1.0e-8,
        practical_reml=False,
    )


def test_public_fit_reml_accepts_updates_and_publishes_observed_inference() -> None:
    frame, response = _overdispersed_fixture()
    model = _model()

    assert _fit_reml(model, frame, response) is model

    result = model.result_
    fitted = model._require_fitted()
    smoothing = fitted.smoothing
    assert smoothing is not None
    assert any(iteration.accepted for iteration in smoothing.history)
    assert result.smoothing_converged is True
    assert smoothing.matched_certified is True
    assert result.n_smoothing_iter > 0
    assert np.all(np.isfinite(model.covariance_))
    assert np.isfinite(result.total_effective_df)
    assert all(np.isfinite(value) for value in result.predictor_edf.values())

    terminal = fitted.result
    assert terminal.terminal_curvature.requested_source == "observed"
    assert terminal.terminal_curvature.actual_source == "observed"
    assert terminal.terminal_curvature.fallback_count == 0
    assert np.all(np.isfinite(terminal.terminal_data_curvature))
    assert np.all(np.isfinite(terminal.terminal_penalized_curvature))
    reconstructed = terminal.terminal_data_curvature + terminal.penalty
    residual_norm = float(
        np.linalg.norm(terminal.terminal_penalized_curvature - reconstructed, ord=np.inf)
    )
    dimension = terminal.terminal_penalized_curvature.shape[0]
    scale = max(
        float(np.linalg.norm(terminal.terminal_penalized_curvature, ord=np.inf)),
        float(np.linalg.norm(terminal.terminal_data_curvature, ord=np.inf))
        + float(np.linalg.norm(terminal.penalty, ord=np.inf)),
        np.finfo(np.float64).tiny,
    )
    bound = 8.0 * dimension * np.finfo(np.float64).eps * scale
    assert residual_norm <= bound
    assert result.rank == terminal.terminal_rank.rank == len(result.coefficients)


@pytest.mark.parametrize("dropped_rows", [0, 3])
def test_poisson_like_fit_finishes_and_discloses_the_boundary(dropped_rows: int) -> None:
    """Poisson-like theta non-identification is disclosed, not refused (it used to raise).

    The fit returns, and one of the family's two Poisson disclosures is warned and kept
    in result_.warnings. Theta runs off to infinity, so rounding decides whether the fit
    stops on a curvature fallback or with every row at the Poisson limit.
    Zero-weight rows are dropped before fitting; the diagnosis still reads the
    retained rows at their input positions.
    """
    frame, response = _poisson_like_fixture()
    assert float(np.var(response)) <= float(np.mean(response))
    weights = None
    if dropped_rows:
        frame = pd.concat([frame.iloc[:dropped_rows], frame], ignore_index=True)
        response = np.r_[np.full(dropped_rows, 40.0), response]
        weights = np.r_[np.zeros(dropped_rows), np.ones(len(response) - dropped_rows)]

    disclosures = "Poisson-like at the diagnostic boundary|rows have a size at the Poisson limit"
    with pytest.warns(ConvergenceWarning, match=disclosures):
        model = _fit_reml(_model(), frame, response, weights)

    telemetry = model._require_fitted().fit_state.solver_result.terminal_curvature
    assert telemetry.requested_source == "observed"
    assert any(re.search(disclosures, message) for message in model.result_.warnings)
    assert np.all(np.isfinite(model.covariance_))


def _family_diagnosis(family, response, *, sample_weight, contract):
    """The family's own diagnosis, which a fit reaches through ``_curvature_disclosures``."""
    weights = resolve_likelihood_weights(
        sample_weight, n_observations=len(response), contract=contract
    )
    return family.diagnose_repeated_curvature_failure(response, weights)


def test_finite_overdispersion_does_not_classify_a_curvature_failure_as_poisson_like() -> None:
    response = np.array([0.0, 0.0, 1.0, 2.0, 4.0, 8.0])
    assert float(np.var(response)) > float(np.mean(response))

    result = _family_diagnosis(
        NegativeBinomialLS(),
        response,
        sample_weight=None,
        contract=WeightContract("prior"),
    )

    assert result is None


def test_nb2_diagnosis_drops_zero_weight_rows_before_response_validation() -> None:
    response = np.array([0.5, 1.0, 1.0, 1.0])
    sample_weight = np.array([0.0, 1.0, 1.0, 1.0])

    result = _family_diagnosis(
        NegativeBinomialLS(),
        response,
        sample_weight=sample_weight,
        contract=WeightContract("prior"),
    )

    assert type(result) is negative_binomial_family.NegativeBinomialPoissonBoundaryError


def test_nb2_diagnosis_keeps_the_exact_family_guard() -> None:
    class DerivedNegativeBinomialLS(NegativeBinomialLS):
        pass

    result = _family_diagnosis(
        DerivedNegativeBinomialLS(),
        np.array([0.5, 1.0, 1.0, 1.0]),
        sample_weight=np.array([0.0, 1.0, 1.0, 1.0]),
        contract=WeightContract("prior"),
    )

    assert result is None


def test_prior_moment_direction_does_not_override_positive_poisson_face_direction() -> None:
    response = np.array([5.5, 2.0])
    sample_weight = np.array([2.0, 1.0])
    initial_mean = 13.0 / 3.0
    moment_direction = math.fsum(
        float(weight * (value - initial_mean) ** 2 - initial_mean)
        for value, weight in zip(response, sample_weight, strict=True)
    )
    boundary_direction = math.fsum(
        float(weight * (value - initial_mean) ** 2 - value)
        for value, weight in zip(response, sample_weight, strict=True)
    )

    np.testing.assert_array_equal(sample_weight * response, [11.0, 2.0])
    assert moment_direction == pytest.approx(-0.5)
    assert boundary_direction == pytest.approx(2.0 / 3.0)
    result = _family_diagnosis(
        NegativeBinomialLS(),
        response,
        sample_weight=sample_weight,
        contract=WeightContract("prior"),
    )

    assert result is None


def test_cancellation_limited_frequency_moment_direction_fails_closed() -> None:
    large_weight = 2**52
    response = np.array([0.0, 2.0])
    sample_weight = np.array([large_weight, large_weight - 1], dtype=np.float64)
    exact_mean = Fraction(2 * (large_weight - 1), 2 * large_weight - 1)
    exact_direction = large_weight * ((Fraction(0) - exact_mean) ** 2 - exact_mean) + (
        large_weight - 1
    ) * ((Fraction(2) - exact_mean) ** 2 - exact_mean)
    exact_numerator = (2 * large_weight - 1) * exact_mean**2

    assert exact_direction > 0
    assert exact_numerator / exact_direction == 2 * large_weight - 2
    result = _family_diagnosis(
        NegativeBinomialLS(),
        response,
        sample_weight=sample_weight,
        contract=WeightContract("frequency"),
    )
    assert result is None

    result = _family_diagnosis(
        NegativeBinomialLS(),
        response,
        sample_weight=np.ones(2),
        contract=WeightContract("frequency"),
    )
    assert result is None


def _claims_book_fixture(seed: int = 7, n_rows: int = 1500):
    """A small synthetic motor book shaped like freMTPL2: exposure offsets and sparse tails.

    Vehicle age has a geometric tail, exposure is short for new vehicles, and
    claims are rare, so on this seed master's terminal observed curvature stayed
    indefinite after its retry and the fit raised
    RepeatedCurvatureIndefinitenessError.
    """
    rng = np.random.default_rng(seed)
    vehicle_age = np.minimum(rng.geometric(0.12, n_rows) - 1, 99).astype(np.float64)
    driver_age = rng.uniform(18.0, 90.0, n_rows)
    bonus = np.minimum(50 + rng.geometric(0.15, n_rows) - 1, 230).astype(np.float64)
    exposure = np.clip(rng.beta(0.9, 0.7, n_rows), 0.0027, 1.0)
    exposure = np.where(vehicle_age == 0, exposure * 0.4, exposure).clip(0.0027, 1.0)
    brand = rng.choice([f"B{k}" for k in range(11)], n_rows, p=np.r_[np.full(10, 0.0995), 0.005])
    gas = rng.choice(["Diesel", "Regular"], n_rows)
    area = rng.choice(list("ABCDEF"), n_rows)
    eta = (
        -2.3
        + 0.2 * np.sin(driver_age / 15.0)
        - 0.02 * vehicle_age
        + 0.006 * (bonus - 50.0)
        + np.where(gas == "Diesel", 0.1, 0.0)
    )
    mean = exposure * np.exp(eta)
    size = exposure * np.exp(0.3)
    counts = rng.negative_binomial(size, size / (size + mean)).astype(np.float64)
    frame = pd.DataFrame(
        {
            "DrivAge": driver_age,
            "VehAge": vehicle_age,
            "BonusMalus": bonus,
            "VehBrand": brand,
            "VehGas": gas,
            "Area": area,
        }
    )
    return frame, counts, np.log(exposure)


def _claims_book_model() -> SuperLSS:
    family = NegativeBinomialLS()
    return SuperLSS(
        family,
        family.mean(
            s("DrivAge", kind="cr", k=10),
            s("VehAge", kind="cr", k=10),
            s("BonusMalus", kind="cr", k=10),
            cat("VehBrand"),
            cat("VehGas"),
            cat("Area"),
        ),
        family.theta(s("DrivAge", kind="cr", k=5), cat("VehGas"), cat("Area")),
    )


def test_claims_book_shaped_fit_finishes_instead_of_refusing() -> None:
    """Kills the refusal on ordinary-looking data: the fit returns, predicts and discloses."""
    frame, counts, log_exposure = _claims_book_fixture()
    model = _claims_book_model()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with_offset_declarations(model, {"mean": log_exposure, "theta": log_exposure}).fit_reml(
            frame, counts
        )

    assert np.all(np.isfinite(model.covariance_))
    offsets = {"mean": log_exposure, "theta": log_exposure}
    assert np.all(np.isfinite(np.asarray(model.predict(frame, offsets=offsets))))
    if not model.result_.converged:
        assert any(issubclass(item.category, ConvergenceWarning) for item in caught)
    # Every NB2 final-curvature fallback used to refuse, so each one is disclosed.
    if model._require_fitted().fit_state.solver_result.terminal_curvature.fallback_count > 0:
        assert model.result_.warnings
    for message in model.result_.warnings:
        assert any(str(item.message) == message for item in caught)


def test_offset_start_is_projected_with_the_starting_penalty(monkeypatch) -> None:
    """Kills an unpenalized starting projection of an offset-shifted target.

    Penalized least squares cannot pay more penalty than the intercept-only
    start's residual sum of squares, which is feasible at zero penalty. The
    unpenalized projection let the vehicle-age spline absorb -log(exposure)
    with a starting penalty 7.6 times that bound on this seed (and 2.3e10
    against a log likelihood of 3.8e3 on the 20,000-row freMTPL2 sample).
    """
    import superglm.distributional.solver.solver as solver_module

    starts = []
    original = solver_module._initial_coefficients

    def record(context):
        coefficients = original(context)
        starts.append((context, coefficients))
        return coefficients

    monkeypatch.setattr(solver_module, "_initial_coefficients", record)
    frame, counts, log_exposure = _claims_book_fixture(seed=3, n_rows=4000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with_offset_declarations(
            _claims_book_model(), {"mean": log_exposure, "theta": log_exposure}
        ).fit_reml(frame, counts, max_reml_iter=1)

    context, coefficients = starts[0]
    initial = context.family.initialize(context.response, context.likelihood_plan).theta
    weights = context.likelihood_plan.weights.values
    state = context.layout.predictors[0]
    target = np.log(initial[:, 0]) - state.offset
    centred = target - np.sum(weights * target) / np.sum(weights)
    block = state.coefficient_slice
    start = coefficients[block]
    penalty = float(start @ context.penalty[block, block] @ start)
    residual = float(np.sum(weights * centred**2))
    assert penalty <= residual * (1.0 + 1.0e-8), (penalty, residual)


def _poisson_group_fixture() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """One group Poisson (its size heads to the Poisson limit), the other NB2 with size 2."""
    rng = np.random.default_rng(2)
    n_rows = 2000
    x, z = rng.uniform(0.0, 1.0, n_rows), rng.uniform(0.0, 1.0, n_rows)
    group = rng.integers(0, 2, n_rows)
    exposure = rng.uniform(0.2, 1.0, n_rows)
    mean = exposure * np.exp(-1.5 + np.sin(2.0 * np.pi * x))
    response = np.where(
        group == 0,
        rng.poisson(mean),
        rng.negative_binomial(2.0, 2.0 / (2.0 + mean)),
    ).astype(np.float64)
    frame = pd.DataFrame({"x": x, "z": z, "g": pd.Categorical(group.astype(str))})
    return frame, response, np.log(exposure)


def _counts_without_extra_spread(seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Return 500 simulated Poisson counts with a smooth in ``x``, noise in ``z``, and eight groups."""
    rng = np.random.default_rng(seed)
    n = 500
    frame = pd.DataFrame(
        {"x": rng.uniform(size=n), "z": rng.uniform(size=n), "g": rng.choice(list("abcdefgh"), n)}
    )
    rng.integers(0, 100, n)
    level = frame["g"].map(dict(zip("abcdefgh", rng.normal(0.0, 0.3, 8), strict=True)))
    return frame, rng.poisson(np.exp(-0.5 + np.sin(4.0 * frame["x"]) + level)).astype(np.float64)


def _fitted_quietly(family, frame, response, terms, **parts) -> SuperLSS:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SuperLSS(family, mean=terms, **parts).fit_reml(frame, response)


@pytest.mark.parametrize("seed", [1, 10])
def test_poisson_counts_give_the_poisson_fit(seed: int) -> None:
    """Counts with no extra spread would fail to converge or misestimate means instead of matching ``PoissonLS``.

    With the size coefficient inside the Laplace determinant, the criterion fell
    without bound towards the Poisson limit and both fits stopped with means up
    to 13% off.
    """
    frame, y = _counts_without_extra_spread(seed)
    terms = [s("x"), s("z"), cat("g")]
    size, poisson_fit = (
        _fitted_quietly(family, frame, y, terms) for family in (NegativeBinomialLS(), PoissonLS())
    )
    assert size.result_.converged, size.smoothing_convergence_reason_
    ratio = np.asarray(size.predict(frame)) / np.asarray(poisson_fit.predict(frame))
    assert np.mean(np.abs(ratio - 1.0)) < 0.01


def test_the_search_reaches_the_poisson_limit_in_a_few_rounds() -> None:
    """A Poisson-limit search with 60 random-effect groups must match ``PoissonLS`` means within 12 rounds.

    Near the limit the criterion decays like 1/size so unaccelerated Newton steps
    in log size stay constant in length, which took 23 rounds and three times the
    time.
    """
    from superglm import re

    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"x": rng.uniform(size=1000), "u": rng.integers(0, 60, 1000).astype(str)})
    level = rng.normal(0.0, 0.3, 60)[frame["u"].astype(int)]
    y = rng.poisson(np.exp(np.sin(3.0 * frame["x"]) + level)).astype(np.float64)
    terms = [s("x", k=8), re("u")]
    size, poisson_fit = (
        _fitted_quietly(family, frame, y, terms) for family in (NegativeBinomialLS(), PoissonLS())
    )
    assert size.result_.converged and size.result_.n_smoothing_iter <= 12
    np.testing.assert_allclose(size.predict(frame), poisson_fit.predict(frame), rtol=1e-4)


@pytest.mark.parametrize(("seed", "said"), [(7, True), (1, False)])
def test_a_size_that_no_longer_matters_is_said_to_be_the_poisson_limit(seed, said) -> None:
    """A size at the Poisson limit must warn, blank its standard error and leave interior sizes quiet.

    Because the search stops before float64 saturation drops the size column, the
    disclosure relies on the terminal ``nan`` slope; seed 1's finite size (34)
    keeps its error and emits no limit warning.
    """
    frame, y = _counts_without_extra_spread(seed)
    model = _fitted_quietly(NegativeBinomialLS(), frame, y, [s("x"), s("z"), cat("g")])
    assert model.result_.converged
    messages = [m for m in model.result_.warnings if "500 of 500 rows have a size at the" in m]
    assert len(messages) == said == any("no more spread" in m for m in messages)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Silence the blank-error warning for the limit size.
        _, error = model.predict_link(frame[:1], se_fit=True)
        bound = model.posterior_bounds(frame[:1], ("quantile", 0.9)).iloc[0, -1]
    assert np.isfinite(error["mean"].iloc[0])
    assert np.isnan(error["theta"].iloc[0]) == said
    # At the Poisson limit, predictive draws follow the Poisson count law and keep a finite quantile interval.
    assert np.isfinite(bound)


def test_the_corrected_errors_of_a_size_at_its_limit_are_the_poisson_fits() -> None:
    """Corrected mean standard errors at the Poisson limit must match ``PoissonLS`` rather than fail on the dropped size."""
    frame, y = _counts_without_extra_spread(7)
    size, poisson_fit = (
        _fitted_quietly(family, frame, y, [s("x"), s("z"), cat("g")])
        for family in (NegativeBinomialLS(), PoissonLS())
    )
    np.testing.assert_array_equal(size._require_fitted().layout.informed[1], [[0.0]])
    own, other = (
        posterior_covariance(model._require_fitted(), kind="corrected").diagonal()
        for model in (size, poisson_fit)
    )
    np.testing.assert_allclose(own[: len(other)], other, rtol=1e-3)


def _thin_groups(seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Return 400 negative binomial counts (size 1.3) with a smooth in ``x``, 200 thin groups, and noise factor ``c``."""
    rng = np.random.default_rng(seed)
    n = 400
    frame = pd.DataFrame(
        {
            "x": rng.uniform(size=n),
            "b": rng.integers(0, n // 2, n).astype(str),
            "c": rng.choice(["c1", "c2"], n),
        }
    )
    frame["flag"] = (frame["c"] == "c2").astype(np.float64)
    group = rng.normal(0.0, 0.6, n // 2)[frame["b"].astype(int)]
    mean = np.exp(1.0 + np.sin(5.0 * frame["x"]) + group)
    return frame, rng.negative_binomial(1.3, 1.3 / (1.3 + mean)).astype(np.float64)


@pytest.mark.pins_behaviour
def test_a_search_ends_where_it_read_its_slopes() -> None:
    """Pins that corrected posterior draws succeed on a converged search because stored slopes match the published fit.

    Taking a final held-size step after reading the terminal gradient caused the
    replay check in corrected covariance to disagree and fall back to fixed errors.
    """
    frame, y = _thin_groups(1)
    model = _fitted_quietly(NegativeBinomialLS(), frame, y, [s("x"), sg.re("b")])
    assert model.result_.converged
    assert model.posterior_draws(2, covariance="corrected").covariance_kind == "corrected"


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    ("size", "same"),
    [
        (lambda: [sg.term("flag", sg.Numeric())], lambda: [cat("c")]),
        (lambda: [sg.re("c", lambda_policy=LambdaPolicy.off())], lambda: [cat("c")]),
        (lambda: [sg.re("c", lambda_policy=LambdaPolicy.fixed(1e9))], list),
    ],
    ids=["a number", "indicators without a penalty", "indicators shrunk to nothing"],
)
def test_one_size_model_written_two_ways_is_one_fit(size, same) -> None:
    """Pins that equivalent size encodings (factor, 0/1 numeric, unpenalised or shrunk random effect) give one fit.

    Holding only predictors with no penalty records left means up to 38% apart
    across equivalent codings and jumped when a penalised term shrank to zero.
    """
    frame, y = _thin_groups(4)
    one, other = (
        _fitted_quietly(NegativeBinomialLS(), frame, y, [s("x", k=7), sg.re("b")], theta=theta())
        for theta in (size, same)
    )
    assert one.result_.converged and other.result_.converged
    np.testing.assert_allclose(
        one.predict_parameters(frame), other.predict_parameters(frame), rtol=1e-5
    )


@pytest.mark.pins_behaviour
def test_a_size_that_goes_to_zero_is_not_called_the_poisson_limit() -> None:
    """Pins that a size tending to zero on an all-zero group blanks its error without emitting a Poisson-limit warning."""
    rng = np.random.default_rng(0)
    n = 1000
    new = np.arange(n) < 5
    frame = pd.DataFrame({"x": rng.uniform(size=n), "g": np.where(new, "new", "old")})
    mean = 0.6 * np.exp(np.sin(5.0 * frame["x"]))
    y = np.where(new, 0.0, rng.negative_binomial(1.3, 1.3 / (1.3 + mean)))
    model = _fitted_quietly(NegativeBinomialLS(), frame, y, [s("x", k=8)], theta=[cat("g")])
    assert model.result_.converged and model.predict_parameters(frame)["theta"].iloc[0] < 1e-3
    assert not any("Poisson" in message for message in model.result_.warnings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Silence the blank-error warning for the zero-count group.
        _, error = model.predict_link(frame.iloc[[0, -1]], se_fit=True)
    assert np.isnan(error["theta"].iloc[0]) and 0.0 < error["theta"].iloc[1] < 1.0


def test_only_the_groups_at_the_limit_have_no_size_error() -> None:
    """When one of four groups is Poisson, only its rows are counted and blanked while simulated totals still answer."""
    rng = np.random.default_rng(6)
    n = 800
    frame = pd.DataFrame({"x": rng.uniform(size=n), "g": rng.choice(list("abcd"), n)})
    mean = np.exp(1.0 + np.sin(5.0 * frame["x"]))
    poisson_rows = (frame["g"] == "c").to_numpy()
    y = np.where(poisson_rows, rng.poisson(mean), rng.negative_binomial(2.0, 2.0 / (2.0 + mean)))
    model = _fitted_quietly(
        NegativeBinomialLS(), frame, y.astype(np.float64), [s("x", k=8)], theta=[cat("g")]
    )
    (message,) = model.result_.warnings
    assert f"{poisson_rows.sum()} of {n} rows have a size at the Poisson limit" in message
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, error = model.predict_link(frame, se_fit=True)
        total = model.portfolio(frame, seed=1).total_mean
    np.testing.assert_array_equal(np.isnan(error["theta"]), poisson_rows)
    assert total == pytest.approx(y.sum(), rel=0.05)


def test_a_size_beside_many_thin_groups_is_the_reml_estimate() -> None:
    """On 200 thin groups of two rows (true size 1.2), the REML size must match mgcv's 1.17547 with a finite error.

    Reference: mgcv 1.9-5 ``gam(y ~ s(g, bs = "re"), family = nb(), method = "REML")``,
    run as a black box. Integrating the size inside the determinant drove it to 2e12
    and left group means 32% off on average.
    """
    rng = np.random.default_rng([1, 2, 5, 3])
    group = np.repeat(np.arange(200), 2)
    mean = 0.5 * np.exp(rng.normal(0.0, 0.3, 200)[group])
    y = rng.poisson(mean * rng.gamma(1.2, 1.0 / 1.2, 400)).astype(np.float64)
    frame = pd.DataFrame({"g": [f"b{k:03d}" for k in group]})
    model = _fitted_quietly(NegativeBinomialLS(), frame, y, [sg.re("g")])
    assert model.result_.converged, model.smoothing_convergence_reason_
    link, error = model.predict_link(frame[:1], se_fit=True)
    assert np.exp(link["theta"].iloc[0]) == pytest.approx(1.17547, rel=2e-4)
    assert 0.2 < error["theta"].iloc[0] < 1.0  # Published covariance retains the size row.


def _one_spread_group_of_twelve() -> tuple[pd.DataFrame, np.ndarray]:
    """Return 600 counts across twelve groups with a smooth in ``x``: group ``a`` has size 2 and the other eleven are Poisson."""
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"x": rng.random(600), "g": rng.choice(list("abcdefghijkl"), 600)})
    mean = np.exp(1.0 + np.sin(5.0 * frame["x"]))
    spread = rng.negative_binomial(2.0, 2.0 / (2.0 + mean))
    return frame, np.where(frame["g"] == "a", spread, rng.poisson(mean)).astype(np.float64)


@pytest.mark.parametrize(
    "book", [lambda: _counts_without_extra_spread(5), _one_spread_group_of_twelve]
)
def test_groups_of_the_size_without_extra_spread_go_to_the_poisson_limit(book) -> None:
    """A user fitting a negative binomial size random effect where some or all groups are Poisson would see the smoothing search run towards the edge where the penalised mode ceases to exist (270 coefficient fits without converging and -4.1 size EDF on the all-Poisson sample) or pull Poisson-group means away from ``PoissonLS``.

    Checks convergence, non-negative ``theta:g`` EDF and mean agreement with ``PoissonLS`` on the
    Poisson groups.
    """
    frame, y = book()
    size, poisson_fit = (
        _fitted_quietly(family, frame, y, [s("x"), cat("g")], **parts)
        for family, parts in ((NegativeBinomialLS(), {"theta": [sg.re("g")]}), (PoissonLS(), {}))
    )
    assert size.result_.converged, size.smoothing_convergence_reason_
    assert size.result_.term_edf["theta:g"] >= 0.0
    rows = frame["g"] != "a"
    ratio = np.asarray(size.predict(frame[rows])) / np.asarray(poisson_fit.predict(frame[rows]))
    assert np.mean(np.abs(ratio - 1.0)) < 0.02


def _twelve_groups(spread_out: bool) -> tuple[pd.DataFrame, np.ndarray]:
    """Return 288 counts in twelve groups of 24: negative binomial with group sizes from 0.6 to 8.0 when ``spread_out``, or Poisson otherwise."""
    rng = np.random.default_rng(105)
    group = np.repeat(np.arange(12), 24)
    rng.integers(0, 6, 288)
    frame = pd.DataFrame({"x": rng.random(288), "g": group.astype(str)})
    mean = np.exp(0.6 + 0.8 * np.sin(6.0 * frame["x"]))
    spread = np.geomspace(0.6, 8.0, 12)[group]
    drawn = rng.negative_binomial(spread, spread / (mean + spread))
    return frame, (drawn if spread_out else rng.poisson(mean)).astype(np.float64)


def test_a_size_s_groups_at_the_poisson_limit_have_no_p_value() -> None:
    """A user testing a size random effect whose data curve against its smoothing penalty would see p-values that are far too small (rejecting 13 to 28 % of null samples at the 5 % level) because the test has no reference distribution there.

    Leaves the p-value blank with an explanatory note in both ``term_test()`` and ``summary()``
    at the Poisson limit, while keeping the test when every group has overdispersion.
    """
    tests = {}
    for spread_out in (False, True):
        frame, y = _twelve_groups(spread_out)
        fitted = _fitted_quietly(NegativeBinomialLS(), frame, y, [s("x", k=7)], theta=[sg.re("g")])
        tests[spread_out] = fitted.term_test("theta", "g")
        row = fitted.summary().query("parameter == 'theta' and term == 'g'").iloc[0]
        np.testing.assert_equal(row["p_value"], tests[spread_out].p_value)
    limit, spread = tests.values()
    assert limit.edf > 0.0 and np.isnan(limit.p_value) and "near its limit" in limit.note
    assert spread.p_value < 0.05 and not spread.note


def _twelve_even_groups() -> tuple[pd.DataFrame, np.ndarray]:
    """Return 420 counts in twelve groups of 35: the first group has size 1.5 and the other eleven are Poisson."""
    rng = np.random.default_rng(1)
    mean, size = (
        np.linspace(2.5, 3.5, 12)[:, None],
        np.where(np.arange(12) == 0, 1.5, 30.0)[:, None],
    )
    spread = rng.negative_binomial(size, size / (mean + size), size=(12, 35))
    y = np.where(size < 20.0, spread, rng.poisson(mean, size=(12, 35)))
    return pd.DataFrame({"g": np.repeat(np.arange(12).astype(str), 35)}), y.ravel().astype(float)


def test_a_group_with_spread_of_its_own_is_not_called_poisson() -> None:
    """A user with one overdispersed group (fitted size around 2.9) beside eleven Poisson groups (sizes around 8,000) would see a warning reporting "420 of 420" rows at the Poisson limit and advising the Poisson family if limit rows were not judged by each row's fitted law.

    Checks that the warning counts only the 385 of 420 Poisson-limit rows and omits the
    Poisson-family recommendation while one group retains finite overdispersion.
    """
    frame, y = _twelve_even_groups()
    fitted = _fitted_quietly(NegativeBinomialLS(), frame, y, [cat("g")], theta=[sg.re("g")])
    sizes = fitted.predict_parameters(frame)["theta"]
    assert sizes[:35].max() < 5.0 and sizes[35:].min() > 1000.0
    (said,) = [text for text in fitted.result_.warnings if "Poisson limit" in text]
    assert " 385 of 420 rows" in said and "Poisson family" not in said


def _spread_in_every_group() -> tuple[pd.DataFrame, np.ndarray]:
    """Return 1,200 negative binomial counts across four groups with distinct sizes (0.7, 1.5, 3 and 6) and a smooth in ``x``."""
    rng = np.random.default_rng(2)
    frame = pd.DataFrame({"x": rng.random(1200), "g": rng.choice(list("abcd"), 1200)})
    mean, own = np.exp(1.0 + np.sin(5.0 * frame["x"])), frame["g"].map(dict(a=0.7, b=1.5, c=3, d=6))
    return frame, rng.negative_binomial(own, own / (own + mean)).astype(np.float64)


def test_a_fit_whose_data_curve_with_every_penalty_forms_no_directions(monkeypatch) -> None:
    """A user fitting an ordinary size random effect whose data curve with every smoothing penalty would pay roughly a third more runtime on a 450-level effect if every coefficient fit ran two eigendecompositions and an inverse.

    Checks that each coefficient fit is tested at most once during the search and that a single
    Cholesky factor rules out counter-curvature without any eigendecomposition.
    """
    ask, eigh, asked, formed = counter_curvature.counter_curvature, np.linalg.eigh, [], []

    def counted(matrix, *args, **kwargs):
        if sys._getframe(1).f_code.co_filename == counter_curvature.__file__:
            formed.append(matrix.shape)
        return eigh(matrix, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "eigh", counted)
    monkeypatch.setattr(
        counter_curvature,
        "counter_curvature",
        lambda layout, fit, inverse=None: asked.append(fit) or ask(layout, fit, inverse),
    )
    frame, y = _spread_in_every_group()
    model = _fitted_quietly(NegativeBinomialLS(), frame, y, [s("x", k=8)], theta=[sg.re("g")])
    assert model.result_.converged
    assert not formed
    assert len(asked) == len({id(fit) for fit in asked}) >= 3


@pytest.mark.pins_behaviour
def test_a_size_random_effect_with_spread_in_every_group_is_as_it_was() -> None:
    """Pins the fitted group sizes and ``theta:g`` effective degrees of freedom when every group is overdispersed and the data curve with the smoothing penalty."""
    frame, y = _spread_in_every_group()
    model = _fitted_quietly(NegativeBinomialLS(), frame, y, [s("x", k=8)], theta=[sg.re("g")])
    assert model.result_.converged
    new = pd.DataFrame({"x": 0.5, "g": list("abcd")})
    np.testing.assert_allclose(
        model.predict_parameters(new)["theta"], [0.683591, 1.325762, 2.917944, 7.671035], rtol=1e-5
    )
    assert model.result_.term_edf["theta:g"] == pytest.approx(2.900036, rel=1e-5)


def test_a_search_stops_where_the_exact_hessian_leaves_nothing_to_move(monkeypatch) -> None:
    """A smoothing search whose gradient pass estimates a non-zero held-size step near the Poisson limit would take vanishing steps until the iteration limit and report non-convergence if the Newton endgame ignored that the exact LAML Hessian leaves nothing to move.

    Forces the gradient pass to request a held-size move on every iteration and checks that the
    endgame still terminates as stationary once the exact Hessian confirms convergence.
    """
    one = derivatives._gradient_pass

    def asking(*args, **kwargs):
        made = one(*args, **kwargs)
        held, count = made.result.held, len(made.result.names)
        slope = held.gradient[:, None] / max(held.gradient @ held.gradient, 1e-30)
        held = replace(
            held,
            length=max(held.length, 0.005),
            response=held.response + slope @ np.ones((1, count)),
            reduction=held.reduction + 1e3 * np.eye(count),
        )
        return replace(made, result=replace(made.result, held=held))

    monkeypatch.setattr(derivatives, "_gradient_pass", asking)
    frame, y = _overdispersed_fixture()
    model = _fitted_quietly(NegativeBinomialLS(), frame, y, [s("x_mean", k=8)])
    assert model.smoothing_convergence_reason_ == "stationary"


def test_size_reaching_its_poisson_limit_during_selection_still_converges() -> None:
    """A rank drop from a size reaching its Poisson limit is not an objective increase.

    The Poisson group's size direction loses its curvature as it heads to the
    limit, and the terminal rank drops between smoothing iterations. Compared
    as computed, the pseudo-determinant over the smaller subspace read as a
    worse criterion and every later proposal was rejected (objective_rejected);
    compared over the common subspace, selection converges.
    """
    frame, response, log_exposure = _poisson_group_fixture()
    family = NegativeBinomialLS()
    model = SuperLSS(
        family,
        family.mean(s("x", kind="cr", k=8)),
        family.theta(s("z", kind="cr", k=5), cat("g")),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with_offset_declarations(model, {"mean": log_exposure}).fit_reml(frame, response)

    smoothing = model._require_fitted().fit_state.smoothing
    ranks = {fit.terminal_rank.rank for fit in smoothing.coefficient_fits}
    if len(ranks) == 1:
        # The drop sits at a rank cutoff that another BLAS build can round past;
        # the forced unit test in test_distributional_efs.py covers the comparison.
        pytest.skip("this build's trajectory never dropped rank")
    assert smoothing.converged, smoothing.convergence_reason


def test_size_reaching_its_poisson_limit_under_the_endgame_is_disclosed() -> None:
    """The Newton endgame on the Poisson-limit book: finite, and disclosed if open.

    Here the endgame can end ``gradient_unresolved``: the size direction of the
    Poisson group is flat to its certificate. The fit must still predict and
    publish a finite covariance, and an open stop must warn.
    """
    frame, response, log_exposure = _poisson_group_fixture()
    family = NegativeBinomialLS()
    model = SuperLSS(
        family,
        family.mean(s("x", kind="cr", k=8)),
        family.theta(s("z", kind="cr", k=5), cat("g")),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with_offset_declarations(model, {"mean": log_exposure}).fit_reml(
            frame, response, outer="efs+newton"
        )

    fitted = model._require_fitted()
    smoothing = fitted.fit_state.smoothing
    assert smoothing.config.outer == "efs+newton"
    disclosed = any(issubclass(item.category, ConvergenceWarning) for item in caught)
    assert smoothing.converged or disclosed, smoothing.convergence_reason
    prediction = np.asarray(model.predict(frame, offsets={"mean": log_exposure}))
    assert np.all(np.isfinite(prediction))
    assert np.all(np.isfinite(fitted.covariance))


def test_fisher_fallback_on_overdispersed_data_is_disclosed(monkeypatch) -> None:
    """An NB2 fit that ends on Fisher information says so, as master's refusal did.

    The observed size curvature is sign-flipped at every state, so the final
    observed curvature stays indefinite after the retry and the policy accepts
    the expected information. The data are overdispersed, so the Poisson-boundary
    diagnosis does not fire; the parent then disclosed nothing at all.
    """
    from dataclasses import replace

    evaluate = NegativeBinomialLS.evaluate_natural

    def indefinite(self, y, theta, plan, *, derivative_order=2):
        result = evaluate(self, y, theta, plan, derivative_order=derivative_order)
        if result.hessian_packed is None:
            return result
        hessian = np.array(result.hessian_packed, copy=True)
        hessian[:, 2] = -hessian[:, 2]
        return replace(result, hessian_packed=hessian)

    monkeypatch.setattr(NegativeBinomialLS, "evaluate_natural", indefinite)
    frame, response = _overdispersed_fixture()
    assert float(np.var(response)) > float(np.mean(response))
    model = _model()
    with pytest.warns(ConvergenceWarning, match="expected \\(Fisher\\) information"):
        model.fit(frame, response, lambdas=_INITIAL_LAMBDAS, max_inner_iter=20)

    telemetry = model._require_fitted().fit_state.solver_result.terminal_curvature
    assert telemetry.actual_source == "fisher"
    assert telemetry.fallback_count >= 1
    assert any("expected (Fisher) information" in message for message in model.result_.warnings)
    assert not any("Poisson-like" in message for message in model.result_.warnings)


_EPS = float(np.finfo(np.float64).eps)
# (prior weight, count, mean, size relative to the row's Poisson-limit boundary, at the limit).
# A count-dominated row is at the limit when count - 1 < 2**-52 * w * theta, a
# mean-dominated one when w * mean < 2**-52 * w * theta; the sizes straddle each
# boundary so the expected count is exact by construction, and the weights are
# not 1 so that the count, the weight semantics and the weights all matter. The
# rows that each wrong reading moves are unequal in number, so no pair of
# mistakes cancels in the total.
_LIMIT_ROWS = (
    (0.5, 500, 1.0, 1.5, True),
    (0.5, 500, 1.0, 0.7, False),
    (0.5, 500, 1.0, 0.6, False),
    (2.0, 500, 1.0, 1.5, True),
    (2.0, 500, 1.0, 0.7, False),
    (2.0, 500, 1.0, 0.6, False),
    (2.0, 0, 10.0, 2.0, True),
    (2.0, 0, 10.0, 0.5, False),
    (1.0, 0, 0.1, 1.0, False),
)


def _forced_limit_rows():
    """Terminal parameters and a prior-weighted plan whose Poisson-limit rows are known."""
    from superglm.distributional.family import COMPLETE_OBSERVATION

    weights = np.array([row[0] for row in _LIMIT_ROWS])
    counts = np.array([row[1] for row in _LIMIT_ROWS], dtype=np.float64)
    mean = np.array([row[2] for row in _LIMIT_ROWS])
    reach = np.maximum(weights * mean, np.maximum(counts - 1.0, 0.0))
    boundary = reach / (_EPS * weights)
    theta = np.column_stack([mean, boundary * np.array([row[3] for row in _LIMIT_ROWS])])
    # Prior weights: the response is the weighted count divided by the weight.
    response = counts / weights
    resolved = resolve_likelihood_weights(
        weights, n_observations=len(weights), contract=WeightContract(semantics="prior")
    )
    plan = NegativeBinomialLS().bind_likelihood(response, resolved, COMPLETE_OBSERVATION)
    return theta, response, plan, sum(row[4] for row in _LIMIT_ROWS)


def test_limit_row_hooks_keep_the_exact_family_guard() -> None:
    """A derived family may change the likelihood: it reports no rows and no text.

    As ``diagnose_repeated_curvature_failure`` does, so the NB2 kernel's mask
    and remedy are never applied to a likelihood they were not written for.
    """

    class DerivedNegativeBinomialLS(NegativeBinomialLS):
        pass

    theta, _, plan, expected = _forced_limit_rows()
    assert expected > 0
    assert NegativeBinomialLS().limit_row_count(theta, plan) == (1, expected)
    derived = DerivedNegativeBinomialLS()
    assert derived.limit_row_count(theta, plan) == (1, 0)
    assert derived.limit_row_disclosure(3, 9, True, False) == ""
    assert NegativeBinomialLS().limit_row_disclosure(3, 9, True, False) != ""


def test_forced_poisson_limit_rows_are_counted_under_prior_weights() -> None:
    """The count is exact for terminal parameters placed across the limit.

    Nothing here depends on where a solver stops. The expected count is
    fixed by construction, and the weights are not 1, so reading the response
    in place of the weighted count, a different weight semantics or unit weights
    each moves a row across its boundary.
    """
    theta, _, plan, expected = _forced_limit_rows()
    family = NegativeBinomialLS()
    assert family.limit_row_count(theta, plan) == (1, expected)
    assert (
        negative_binomial_family.poisson_limit_row_count(
            theta[:, 0], theta[:, 1], plan.weights.values, "prior", plan.exact_count
        )
        == expected
    )
    below = theta.copy()
    below[:, 1] = 1.0
    assert family.limit_row_count(below, plan) == (1, 0)


def test_limit_row_message_names_the_remedy_the_size_can_take() -> None:
    """A constant size is offered only when one is identified, with what it must drop."""
    say = NegativeBinomialLS().limit_row_disclosure
    both = say(9, 9, True, True)
    terms = say(9, 9, True, False)
    none = say(9, 9, False, True)
    # When only some rows sit at the Poisson limit, the warning must not recommend the Poisson family.
    assert not any("Poisson family" in say(3, 9, offered, False) for offered in (True, False))
    assert "9 of 9 rows have a size at the Poisson limit" in both
    assert "singular in a size direction" in both and "not identified" in both
    assert "(family.theta() with no terms and no size offset) or the Poisson family" in both
    assert "(family.theta() with no terms) or the Poisson family" in terms
    assert "Fit a constant size" not in none and "use the Poisson family instead" in none


def _gate_fit(
    size_terms: tuple, size_offset: np.ndarray | None = None, *, size_intercept: bool = True
):
    """A real 240-row fit whose layout and coefficient order the gate reads."""
    frame, response = _overdispersed_fixture(240)
    frame["g"] = pd.Categorical(np.where(np.arange(240) % 2 == 0, "a", "b"))
    family = NegativeBinomialLS()
    model = SuperLSS(
        family,
        family.mean(s("x_mean", kind="cr", k=5)),
        family.theta(*size_terms, intercept=size_intercept),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with_offset_declarations(
            model, None if size_offset is None else {"theta": size_offset}
        ).fit_reml(frame, response)
    return frame, model._require_fitted().fit_state


def _forced_plan(n: int):
    from superglm.distributional.family import COMPLETE_OBSERVATION

    resolved = resolve_likelihood_weights(
        np.ones(n), n_observations=n, contract=WeightContract(semantics="prior")
    )
    return NegativeBinomialLS().bind_likelihood(np.zeros(n), resolved, COMPLETE_OBSERVATION)


def _size_state(fit_state):
    return next(p for p in fit_state.layout.predictors if p.parameter_index == 1)


def _forced_entries(
    fit_state,
    at_limit: np.ndarray,
    *,
    null: tuple[int, ...] = (),
    intercept_curvature: float = 1.0,
    rank=None,
    face=None,
    reduced=None,
) -> list[str]:
    """The disclosure the fit's gate makes for forced limit rows and a forced terminal rank.

    The mean is 1 and the count 0 everywhere, so a row is at the limit when its
    size exceeds ``2**52``. ``null`` lists the coefficient indices the forced
    terminal curvature is singular in, ``rank`` is a forced terminal rank in
    full coordinates, and ``intercept_curvature`` is the size intercept's
    terminal data curvature. With ``face`` and ``reduced`` the fit ends on that
    face (a decomposition in its reduced coordinates), and its terminal rank is
    the lifted one. A forced rank in full coordinates replaces the real fit's
    face, which the gate would read instead of it; with nothing forced the
    fit's own terminal rank and face are used.
    """
    from types import SimpleNamespace

    from superglm.distributional.fit_state import _curvature_disclosures
    from superglm.solvers.rank import decompose_gram

    solved = fit_state.solver_result
    n = len(at_limit)
    theta = np.column_stack([np.ones(n), np.where(at_limit, 1e17, 2.0)])
    width = fit_state.layout.n_coefficients
    diagonal = np.ones(width)
    diagonal[list(null)] = 0.0
    data = np.eye(width)
    size = _size_state(fit_state)
    if size.intercept_index is not None:
        data[size.intercept_index, size.intercept_index] = intercept_curvature
    if null:
        rank = decompose_gram(np.diag(diagonal))
    if face is not None:
        rank = face.lift_rank_decomposition(reduced)
    forced = rank is not None
    result = SimpleNamespace(
        converged=solved.converged,
        terminal_curvature=solved.terminal_curvature,
        coefficient_face=face if forced else solved.coefficient_face,
        terminal_reduced_rank=reduced if forced else solved.terminal_reduced_rank,
        theta=theta,
        terminal_rank=rank if forced else solved.terminal_rank,
        terminal_data_curvature=data,
    )
    messages = _curvature_disclosures(
        NegativeBinomialLS(), result, np.zeros(n), _forced_plan(n), fit_state.layout
    )
    return [m for m in messages if "rows have a size at the" in m]


def test_limit_rows_with_a_nonsingular_terminal_curvature_are_not_disclosed() -> None:
    """Rows without information do not make the size unidentified while others identify it.

    The review's case in forced form: half the rows are at the limit (their mean
    is negligible next to the size) and the fit's own terminal curvature is
    nonsingular, because a constant size is identified by the other rows.
    """
    _, fit_state = _gate_fit(())
    at_limit = np.arange(240) < 120
    theta = np.column_stack([np.ones(240), np.where(at_limit, 1e17, 2.0)])
    assert NegativeBinomialLS().limit_row_count(theta, _forced_plan(240)) == (1, 120)
    assert _forced_entries(fit_state, at_limit) == []


def test_negligible_mean_rows_leave_a_real_constant_size_fit_silent() -> None:
    """A real fit: ten rows with a negligible mean trip the kernel's mask, nothing is disclosed.

    The size is constant and the other rows are overdispersed, so the fit's
    terminal curvature is nonsingular; the mask fires regardless of where the
    solver stops, because exp(-60) is below ``2**-52`` times any size above 1e-10.
    """
    rng = np.random.default_rng(42)
    n = 400
    offset = np.zeros(n)
    offset[:10] = -60.0
    response = rng.negative_binomial(1.0, 1.0 / (1.0 + np.exp(offset))).astype(np.float64)
    family = NegativeBinomialLS()
    model = SuperLSS(family, family.mean(), family.theta())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with_offset_declarations(model, {"mean": offset}).fit_reml(
            pd.DataFrame({"x": np.arange(n, dtype=np.float64)}), response
        )
    solved = model._require_fitted().fit_state.solver_result
    _, count = family.limit_row_count(solved.theta, _forced_plan(n))
    assert count >= 1
    assert not any("rows have a size at the" in m for m in model.result_.warnings)


def test_a_size_random_effect_removed_through_a_face_is_not_unidentified() -> None:
    """Coefficients REML fixes at an exact face are determined, so limit rows disclose nothing.

    Three identical overdispersed groups give a size random effect with nothing
    to estimate; started at a very large smoothing strength REML removes it
    through an exact coefficient face and the size is constant. Eight
    zero-count rows per group at a negligible mean trip the kernel's mask. The
    lifted terminal decomposition lists the fixed coefficients in its null
    space, but the reduced decomposition the fit retained is full rank, so
    the size is identified and the fit says nothing.
    """
    from superglm import re

    rng = np.random.default_rng(5)
    groups, rows = 3, 80
    block = rng.negative_binomial(1.0, 1.0 / 3.0, rows).astype(np.float64)
    response = np.tile(block, groups)
    offset = np.zeros(groups * rows)
    for k in range(groups):
        limit = k * rows + np.arange(8)
        response[limit], offset[limit] = 0.0, -60.0
    frame = pd.DataFrame({"g": pd.Categorical(np.repeat(np.arange(groups).astype(str), rows))})
    family = NegativeBinomialLS()
    model = SuperLSS(family, family.mean(), family.theta(re("g")))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with_offset_declarations(model, {"mean": offset}).fit_reml(
            frame, response, lambdas={"theta:g#wiggle": 1e10}
        )
    solved = model._require_fitted().fit_state.solver_result
    # Preconditions: rows at the limit, a face, a full-rank reduced decomposition, and a
    # lifted decomposition that lists the fixed coefficients as not estimable.
    assert NegativeBinomialLS().limit_row_count(solved.theta, _forced_plan(len(response)))[1] > 0
    assert solved.coefficient_face is not None
    assert solved.terminal_reduced_rank.rank == solved.terminal_reduced_rank.width
    assert not solved.terminal_rank.coefficient_estimable().all()
    assert not any("rows have a size at the" in m for m in model.result_.warnings)


def test_every_row_at_the_limit_offers_only_the_poisson_family() -> None:
    """No row carries size curvature: the constant-size remedy would be false."""
    _, fit_state = _gate_fit(())
    (entry,) = _forced_entries(
        fit_state,
        np.ones(240, dtype=bool),
        null=(_size_state(fit_state).intercept_index,),
        intercept_curvature=0.0,
    )
    assert "240 of 240 rows have a size at the Poisson limit" in entry
    assert "use the Poisson family instead" in entry
    assert "Fit a constant size" not in entry


@pytest.mark.parametrize(("curvature", "constant_offered"), [(1.0, True), (0.0, False)])
def test_the_intercept_curvature_decides_the_constant_size_remedy(
    curvature: float, constant_offered: bool
) -> None:
    """A size with terms is offered a constant size exactly when its intercept has data curvature.

    The group indicator is forced not estimable, so the gate fires, and the
    size intercept's terminal data curvature is the only thing that differs
    between the cases: positive curvature identifies a constant size, zero
    curvature (every row at the limit) leaves only the Poisson family. The size
    has terms, so ``has_terms`` does not decide the remedy.
    """
    _, fit_state = _gate_fit((cat("g"),))
    indicator = _size_state(fit_state).coefficient_slice.start + 1
    (entry,) = _forced_entries(
        fit_state, np.ones(240, dtype=bool), null=(indicator,), intercept_curvature=curvature
    )
    assert "240 of 240 rows have a size at the Poisson limit" in entry
    assert ("Fit a constant size (family.theta() with no terms)" in entry) is constant_offered
    assert ("use the Poisson family instead" in entry) is not constant_offered


@pytest.mark.parametrize(("n_off_limit", "constant_offered"), [(0, False), (120, True)])
def test_without_a_size_intercept_a_row_off_the_limit_decides_the_constant_remedy(
    n_off_limit: int, constant_offered: bool
) -> None:
    """With no size intercept there is no curvature to read, so the rows off the limit decide.

    A constant size is offered, unchecked, when some row is off the limit, and
    not when all 240 are at it. The all-at-limit state is forced: a real
    factor-only size pins its base level at ``exp(offset)``, never at the limit.
    """
    _, fit_state = _gate_fit((cat("g"),), size_intercept=False)
    assert _size_state(fit_state).intercept_index is None
    at_limit = np.arange(240) >= n_off_limit
    (entry,) = _forced_entries(
        fit_state, at_limit, null=(_size_state(fit_state).coefficient_slice.start,)
    )
    assert f"{int(at_limit.sum())} of 240 rows have a size at the Poisson limit" in entry
    assert ("Fit a constant size (family.theta() with no terms)" in entry) is constant_offered
    assert ("use the Poisson family instead" in entry) is not constant_offered


def test_a_size_without_terms_is_never_told_to_fit_a_constant_size() -> None:
    """Even if its intercept has curvature, a size that is already constant has only the Poisson remedy.

    The size intercept is forced not estimable while its terminal data curvature
    is positive (it would have to be collinear with another block), and a size
    with no terms has no terms to drop.
    """
    _, fit_state = _gate_fit(())
    (entry,) = _forced_entries(
        fit_state,
        np.ones(240, dtype=bool),
        null=(_size_state(fit_state).intercept_index,),
        intercept_curvature=1.0,
    )
    assert "use the Poisson family instead" in entry
    assert "Fit a constant size" not in entry


@pytest.mark.parametrize(
    ("size_offset", "dropped"),
    [("none", "no terms"), ("constant", "no terms"), ("varying", "no terms and no size offset")],
)
def test_a_size_coefficient_the_terminal_rank_cannot_estimate_is_disclosed(
    size_offset: str, dropped: str
) -> None:
    """A size indicator the terminal curvature is singular in is reported with its remedy.

    The size has a group indicator and the forced terminal rank leaves it not
    estimable, while the size intercept still has curvature: the remedy names
    the constant size and what it drops. A constant size offset, even a nonzero
    one, is not named: only an offset that differs across the rows is.
    """
    offset = {
        "none": None,
        "constant": np.full(240, 1.5),
        "varying": np.where(np.arange(240) < 120, 0.0, 0.5),
    }[size_offset]
    frame, fit_state = _gate_fit((cat("g"),), offset)
    at_limit = (frame["g"] == "a").to_numpy()
    indicator = _size_state(fit_state).coefficient_slice.start + 1
    (entry,) = _forced_entries(fit_state, at_limit, null=(indicator,))
    assert f"{int(at_limit.sum())} of 240 rows have a size at the Poisson limit" in entry
    assert "singular in a size direction" in entry
    assert f"Fit a constant size (family.theta() with {dropped}) instead." in entry


def test_a_singular_direction_outside_the_size_block_is_not_disclosed() -> None:
    """The gate reads only the size block: a null direction in the mean block says nothing about it."""
    frame, fit_state = _gate_fit((cat("g"),))
    at_limit = (frame["g"] == "a").to_numpy()
    mean_coefficient = fit_state.layout.predictors[0].coefficient_slice.start + 1
    assert _forced_entries(fit_state, at_limit, null=(mean_coefficient,)) == []


def test_a_size_coefficient_collinear_with_another_is_disclosed() -> None:
    """The null-basis branch of the estimability decision, not only a zero column.

    The reference level's rows carry no size curvature, so the size intercept
    and the group indicator have equal curvature: both diagonals are positive
    and the singular direction is intercept minus indicator. The exactly
    singular 2x2 block has a zero eigenvalue far below the rank cutoff, so the
    decision does not depend on the eigensolver.
    """
    from superglm.solvers.rank import decompose_gram

    frame, fit_state = _gate_fit((cat("g"),))
    size = _size_state(fit_state)
    both = [size.intercept_index, size.coefficient_slice.start + 1]
    gram = np.eye(fit_state.layout.n_coefficients)
    gram[np.ix_(both, both)] = 1.0
    rank = decompose_gram(gram)
    assert np.all(rank.column_scale[both] > 0.0)
    assert not rank.coefficient_estimable()[both].any()
    at_limit = (frame["g"] == "a").to_numpy()
    (entry,) = _forced_entries(fit_state, at_limit, rank=rank)
    assert f"{int(at_limit.sum())} of 240 rows have a size at the Poisson limit" in entry
    assert "Fit a constant size (family.theta() with no terms) instead." in entry


def test_tiny_nonzero_curvature_is_judged_by_the_fits_rank_decision() -> None:
    """The gate adds no threshold: a direction the rank policy treats as estimable is not disclosed.

    The group indicator's curvature is 1e-31 against 1 elsewhere. The shared
    rank policy equilibrates each column by its own diagonal, so the fit counts
    the direction as estimated (the same decision that sets its rank,
    degrees of freedom and standard errors), and the disclosure follows it.
    """
    from superglm.solvers.rank import decompose_gram

    frame, fit_state = _gate_fit((cat("g"),))
    indicator = _size_state(fit_state).coefficient_slice.start + 1
    gram = np.eye(fit_state.layout.n_coefficients)
    gram[indicator, indicator] = 1e-31
    rank = decompose_gram(gram)
    assert rank.coefficient_estimable().all()
    at_limit = (frame["g"] == "a").to_numpy()
    assert _forced_entries(fit_state, at_limit, rank=rank) == []


def _face_over_the_size_smooth():
    """A real layout whose size smooth's wiggle is an exact face, and a size indicator."""
    from superglm.distributional.smoothing.penalty_face import build_penalty_face

    frame, fit_state = _gate_fit((s("x_theta", kind="cr", k=5), cat("g")))
    face = build_penalty_face(fit_state.layout, ("theta:x_theta#wiggle",))
    indicator = _size_state(fit_state).coefficient_slice.stop - 1
    assert fit_state.layout.coefficient_names[indicator].startswith("theta:g")
    return frame, fit_state, face, indicator


def test_a_size_coefficient_unestimable_within_a_face_is_disclosed() -> None:
    """On a face the gate reads the reduced decomposition, and a real null direction there counts.

    The reduced coordinate carrying the group indicator is left singular, so the
    indicator is not estimable inside the face and the size is reported. A
    branch that raises (the hook's guard would swallow it), or that reports
    nothing on a face, fails here.
    """
    from superglm.solvers.rank import decompose_gram

    frame, fit_state, face, indicator = _face_over_the_size_smooth()
    k = int(np.argmax(np.abs(face.null_basis[indicator])))
    assert abs(face.null_basis[indicator, k]) > 0.5
    singular = decompose_gram(np.diag((np.arange(face.reduced_width) != k).astype(float)))
    at_limit = (frame["g"] == "a").to_numpy()
    (entry,) = _forced_entries(fit_state, at_limit, face=face, reduced=singular)
    assert f"{int(at_limit.sum())} of 240 rows have a size at the Poisson limit" in entry
    assert "Fit a constant size (family.theta() with no terms) instead." in entry


def test_a_singular_direction_outside_the_size_block_on_a_face_is_not_disclosed() -> None:
    """On a face too, a null direction carried by a mean coefficient says nothing about the size."""
    from superglm.solvers.rank import decompose_gram

    frame, fit_state, face, _ = _face_over_the_size_smooth()
    mean_coefficient = fit_state.layout.predictors[0].coefficient_slice.start + 1
    k = int(np.argmax(np.abs(face.null_basis[mean_coefficient])))
    assert abs(face.null_basis[mean_coefficient, k]) > 0.5
    size = _size_state(fit_state).coefficient_slice
    assert np.max(np.abs(face.null_basis[size, k])) < 1e-12
    singular = decompose_gram(np.diag((np.arange(face.reduced_width) != k).astype(float)))
    assert not singular.is_estimable(face.null_basis[mean_coefficient])
    at_limit = (frame["g"] == "a").to_numpy()
    assert _forced_entries(fit_state, at_limit, face=face, reduced=singular) == []


def test_coefficients_a_face_removes_are_not_unidentified() -> None:
    """The same face with a full-rank reduced decomposition: nothing is disclosed.

    The lifted decomposition lists the coefficients the face fixes as not
    estimable (asserted, so the lifted rank would disclose here), but they are
    determined, and the reduced decomposition is full rank.
    """
    from superglm.solvers.rank import decompose_gram

    frame, fit_state, face, _ = _face_over_the_size_smooth()
    full = decompose_gram(np.eye(face.reduced_width))
    size = _size_state(fit_state).coefficient_slice
    assert not face.lift_rank_decomposition(full).coefficient_estimable()[size].all()
    at_limit = (frame["g"] == "a").to_numpy()
    assert _forced_entries(fit_state, at_limit, face=face, reduced=full) == []


@pytest.mark.parametrize(
    ("offset_varies", "remedy"),
    [(False, "with no terms)"), (True, "with no terms and no size offset)")],
)
def test_public_fit_hands_its_layout_to_the_limit_gate(
    monkeypatch, offset_varies: bool, remedy: str
) -> None:
    """The fit passes its layout to the gate, which reads the size's slice and offset from it.

    The count and the estimability decision are forced, so nothing depends on
    the solver's trajectory; only the wiring of the public fit is left. Without
    the layout the gate is skipped and no entry is made; a layout that is
    present but ignores the offset gives the wrong remedy.
    """
    import superglm.distributional.fit_state as fit_state_module

    monkeypatch.setattr(negative_binomial_family, "poisson_limit_row_count", lambda *a, **k: 3)
    monkeypatch.setattr(fit_state_module, "_block_coefficients_estimable", lambda *a: False)
    offset = np.where(np.arange(240) < 120, 0.0, 0.5) if offset_varies else None
    _, fit_state = _gate_fit((cat("g"),), offset)
    (entry,) = [m for m in fit_state.result.warnings if "rows have a size at the" in m]
    assert "3 of 240 rows have a size at the Poisson limit" in entry
    assert remedy in entry


def test_no_limit_rows_are_not_disclosed_whatever_the_rank() -> None:
    """The count is a precondition: a singular size block without limit rows is not this finding."""
    frame, fit_state = _gate_fit((cat("g"),))
    indicator = _size_state(fit_state).coefficient_slice.start + 1
    assert _forced_entries(fit_state, np.zeros(240, dtype=bool), null=(indicator,)) == []


def test_failed_limit_count_does_not_fail_a_finished_fit(monkeypatch) -> None:
    """A diagnostic count that raises leaves the finished fit and its other warnings."""

    def broken(*args, **kwargs):
        raise RuntimeError("count unavailable")

    monkeypatch.setattr(negative_binomial_family, "poisson_limit_row_count", broken)
    frame, response = _overdispersed_fixture(240)
    model = _fit_reml(_model(), frame, response)
    assert model.result_ is not None
    assert not any("rows have a size at the" in m for m in model.result_.warnings)


def test_size_at_the_poisson_limit_is_disclosed_with_its_row_count() -> None:
    """A fit reports the rows at the Poisson limit exactly when there are any.

    One group is Poisson, so its size tends to the limit and the size
    coefficients are not identified there; the disclosed count matches that
    group's rows. This is integration coverage of the public fit; the gate is
    forced in the tests above.
    """
    frame, response, log_exposure = _poisson_group_fixture()
    family = NegativeBinomialLS()
    model = SuperLSS(
        family,
        family.mean(s("x", kind="cr", k=8)),
        family.theta(s("z", kind="cr", k=5), cat("g")),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with_offset_declarations(model, {"mean": log_exposure}).fit_reml(frame, response)

    expected = int((frame["g"] == "0").sum())
    for messages in ([str(w.message) for w in caught], list(model.result_.warnings)):
        (entry,) = [m for m in messages if "rows have a size at the" in m]
        assert f"{expected} of {len(response)} rows have a size at the Poisson limit" in entry
        assert "constant size" in entry and "Poisson family" not in entry

    frame, response = _overdispersed_fixture()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        overdispersed = _fit_reml(_model(), frame, response)
    assert not any("rows have a size at the" in m for m in overdispersed.result_.warnings)


def test_nb_poisson_limit_dropped_theta_does_not_add_centring_disclosure() -> None:
    """A Poisson-limit NB fit excludes its boundary-disclosed size block from centring advice.

    Forces the limit rows and singular rank directly (as the gate tests above do)
    so the check never depends on BLAS trajectory: a dropped nonzero size
    coefficient emits only the Poisson-limit boundary disclosure, while an
    additional dropped nonzero mean coefficient still triggers dropped-direction
    disclosure naming only the mean term.
    """
    from types import SimpleNamespace

    from superglm.distributional.fit_state import _curvature_disclosures
    from superglm.solvers.rank import decompose_gram

    frame, fit_state = _gate_fit((cat("g"),))
    solved = fit_state.solver_result
    at_limit = (frame["g"] == "a").to_numpy()
    n = len(at_limit)
    theta = np.column_stack([np.ones(n), np.where(at_limit, 1e17, 2.0)])
    width = fit_state.layout.n_coefficients
    size_col = _size_state(fit_state).coefficient_slice.start + 1
    mean_col = fit_state.layout.predictors[0].coefficient_slice.start + 1

    def disclose(null_cols: tuple[int, ...]) -> tuple[str, ...]:
        diag = np.ones(width)
        diag[list(null_cols)] = 0.0
        coefs = np.array(solved.coefficients, dtype=np.float64, copy=True)
        coefs[list(null_cols)] = 1.5
        result = SimpleNamespace(
            converged=solved.converged,
            coefficients=coefs,
            terminal_curvature=solved.terminal_curvature,
            coefficient_face=None,
            terminal_reduced_rank=None,
            theta=theta,
            terminal_rank=decompose_gram(np.diag(diag)),
            terminal_data_curvature=np.eye(width),
        )
        return _curvature_disclosures(
            NegativeBinomialLS(), result, np.zeros(n), _forced_plan(n), fit_state.layout
        )

    size_only = disclose((size_col,))
    assert any("rows have a size at the Poisson limit" in m for m in size_only)
    assert not any("dropped nonzero" in m or "Centre" in m for m in size_only)

    both = disclose((mean_col, size_col))
    assert any("rows have a size at the Poisson limit" in m for m in both)
    (dropped_msg,) = [m for m in both if "dropped nonzero" in m]
    assert fit_state.layout.coefficient_names[mean_col] in dropped_msg
    assert fit_state.layout.coefficient_names[size_col] not in dropped_msg


def _rotated_size_smooth_face(layout, face, mean_col: int, indicator: int):
    """Explicit coordinate-aligned face basis rotated only on ``(mean_col, indicator)``."""
    from dataclasses import replace as dc_replace

    penalized_rows = [
        i for i, name in enumerate(layout.coefficient_names) if name.startswith("theta:x_theta")
    ]
    unpenalized_rows = [i for i in range(layout.n_coefficients) if i not in set(penalized_rows)]
    pen_u, pen_s, _ = np.linalg.svd(face.null_basis[penalized_rows, :], full_matrices=False)
    pen_null_dim = int(np.count_nonzero(pen_s > 1e-12))
    aligned_cols = []
    for row in unpenalized_rows:
        col = np.zeros(layout.n_coefficients, dtype=np.float64)
        col[row] = 1.0
        aligned_cols.append(col)
    for k in range(pen_null_dim):
        col = np.zeros(layout.n_coefficients, dtype=np.float64)
        col[penalized_rows] = pen_u[:, k]
        aligned_cols.append(col)
    rotated_basis = np.column_stack(aligned_cols)
    assert rotated_basis.shape == face.null_basis.shape
    k_mean = unpenalized_rows.index(mean_col)
    k_ind = unpenalized_rows.index(indicator)
    rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
    rotated_basis[:, [k_mean, k_ind]] = rotated_basis[:, [k_mean, k_ind]] @ rotation
    rotated_face = dc_replace(face, null_basis=rotated_basis)
    rotated_face.validate_layout(layout)
    return rotated_face, rotated_basis


def test_rotated_penalty_face_excludes_boundary_disclosed_parameter_cleanly() -> None:
    """Rotating a penalty face's basis must not leak a singular size direction onto an estimable mean term.

    Rotates the two free coordinates carrying ``mean:x_mean[0]`` and ``theta:g`` by an
    orthogonal ``Q``, with only ``theta:g`` singular in full curvature. ``mean:x_mean[0]``
    remains estimable with variance 1, so with Poisson-limit rows on ``theta`` no centring
    warning may fire; without limit rows, only ``theta:g`` is disclosed with pseudo-inverse wording.
    """
    from dataclasses import replace as dc_replace

    from superglm.distributional.fit_state import _curvature_disclosures
    from superglm.solvers.rank import decompose_gram

    frame, fit_state, face, indicator = _face_over_the_size_smooth()
    mean_col = fit_state.layout.predictors[0].coefficient_slice.start + 1
    rotated_face, rotated_basis = _rotated_size_smooth_face(
        fit_state.layout, face, mean_col, indicator
    )

    full_curvature = np.eye(fit_state.layout.n_coefficients)
    full_curvature[indicator, indicator] = 0.0
    reduced_rank = decompose_gram(rotated_basis.T @ full_curvature @ rotated_basis)
    lifted_rank = rotated_face.lift_rank_decomposition(reduced_rank)
    coefficients = np.zeros(fit_state.layout.n_coefficients)
    coefficients[mean_col] = 1.0
    coefficients[indicator] = 2.0

    family = NegativeBinomialLS()
    plan = family.bind_likelihood(
        fit_state.retained_rows.response,
        fit_state.retained_rows.likelihood_weights,
        fit_state.retained_rows.observation,
    )
    at_limit = (frame["g"] == "a").to_numpy()

    # 1. With Poisson-limit rows on theta: theta is disclosed by the limit-row gate;
    # mean:x_mean[0] is estimable and must not receive a spurious centring warning.
    theta_limit = np.array(fit_state.solver_result.theta, copy=True)
    theta_limit[at_limit, 1] = 1e20
    sr_limit = dc_replace(
        fit_state.solver_result,
        coefficients=coefficients,
        theta=theta_limit,
        coefficient_face=rotated_face,
        terminal_rank=lifted_rank,
        terminal_reduced_rank=reduced_rank,
    )
    msgs_limit = _curvature_disclosures(
        family, sr_limit, fit_state.retained_rows.response, plan, fit_state.layout
    )
    assert any("rows have a size at the Poisson limit" in m for m in msgs_limit)
    assert not any("dropped nonzero" in m or "Centre" in m for m in msgs_limit)

    # 2. Without limit rows: only theta:g is singular and disclosed (not mean:x_mean[0]);
    # its lifted covariance is nonzero (0.8**2 / 0.6**2), so the wording must not claim SE 0.
    theta_interior = np.array(fit_state.solver_result.theta, copy=True)
    theta_interior[:, 1] = 2.0
    sr_interior = dc_replace(sr_limit, theta=theta_interior)
    msgs_interior = _curvature_disclosures(
        family, sr_interior, fit_state.retained_rows.response, plan, fit_state.layout
    )
    dropped = [m for m in msgs_interior if "without a kept reduced refit" in m]
    assert len(dropped) == 1
    assert f"{fit_state.layout.coefficient_names[indicator]!r}" in dropped[0]
    assert f"{fit_state.layout.coefficient_names[mean_col]!r}" not in dropped[0]
    assert "pseudo-inverse" in dropped[0]
    assert "standard error of zero" not in dropped[0]


def test_rotated_penalty_face_discloses_independent_positive_se_drop_beside_zero_se_alias() -> None:
    """A zero-SE dropped alias on a face must not suppress an independent rotated positive-SE drop.

    Extends the rotated ``(mean:x_mean[0], theta:g)`` face with an independent zero-curvature
    alias on ``mean:x_mean[1]`` (published variance 0) beside the rotated ``theta:g`` null
    direction (published variance ``0.8**2 / 0.6**2``). With interior sizes both dropped
    coordinates are disclosed with pseudo-inverse wording; with Poisson-limit rows on ``theta``,
    ``theta:g`` is excluded by the boundary gate and only ``mean:x_mean[1]`` is disclosed with SE 0.
    """
    from dataclasses import replace as dc_replace

    from superglm.distributional.fit_state import _curvature_disclosures
    from superglm.solvers.rank import decompose_gram

    frame, fit_state, face, indicator = _face_over_the_size_smooth()
    layout = fit_state.layout
    mean_col = layout.predictors[0].coefficient_slice.start + 1
    mean_col2 = mean_col + 1
    rotated_face, rotated_basis = _rotated_size_smooth_face(layout, face, mean_col, indicator)

    full_curvature = np.eye(fit_state.layout.n_coefficients)
    full_curvature[indicator, indicator] = 0.0
    full_curvature[mean_col2, mean_col2] = 0.0
    reduced_rank = decompose_gram(rotated_basis.T @ full_curvature @ rotated_basis)
    lifted_rank = rotated_face.lift_rank_decomposition(reduced_rank)
    coefficients = np.zeros(fit_state.layout.n_coefficients)
    coefficients[mean_col] = 1.0
    coefficients[mean_col2] = 3.0
    coefficients[indicator] = 2.0

    family = NegativeBinomialLS()
    plan = family.bind_likelihood(
        fit_state.retained_rows.response,
        fit_state.retained_rows.likelihood_weights,
        fit_state.retained_rows.observation,
    )
    theta_interior = np.array(fit_state.solver_result.theta, copy=True)
    theta_interior[:, 1] = 2.0
    sr_interior = dc_replace(
        fit_state.solver_result,
        coefficients=coefficients,
        theta=theta_interior,
        coefficient_face=rotated_face,
        terminal_rank=lifted_rank,
        terminal_reduced_rank=reduced_rank,
    )
    cov_diag = np.diag(np.asarray(sr_interior.terminal_pseudo_inverse()))
    assert cov_diag[mean_col] == pytest.approx(1.0)
    assert cov_diag[mean_col2] == 0.0
    assert cov_diag[indicator] == pytest.approx(0.8**2 / 0.6**2)

    # 1. Interior sizes: both mean:x_mean[1] (var 0) and theta:g (var > 0) must be disclosed.
    msgs_interior = _curvature_disclosures(
        family, sr_interior, fit_state.retained_rows.response, plan, fit_state.layout
    )
    dropped_int = [m for m in msgs_interior if "without a kept reduced refit" in m]
    assert len(dropped_int) == 1
    assert f"{fit_state.layout.coefficient_names[mean_col2]!r}" in dropped_int[0]
    assert f"{fit_state.layout.coefficient_names[indicator]!r}" in dropped_int[0]
    assert f"{fit_state.layout.coefficient_names[mean_col]!r}" not in dropped_int[0]
    assert "pseudo-inverse" in dropped_int[0]
    assert "standard error of zero" not in dropped_int[0]

    # 2. Poisson-limit rows on theta: theta:g is boundary-disclosed, leaving only mean:x_mean[1] (SE 0).
    at_limit = (frame["g"] == "a").to_numpy()
    theta_limit = np.array(fit_state.solver_result.theta, copy=True)
    theta_limit[at_limit, 1] = 1e20
    sr_limit = dc_replace(sr_interior, theta=theta_limit)
    msgs_limit = _curvature_disclosures(
        family, sr_limit, fit_state.retained_rows.response, plan, fit_state.layout
    )
    assert any("rows have a size at the Poisson limit" in m for m in msgs_limit)
    dropped_lim = [m for m in msgs_limit if "without a kept reduced refit" in m]
    assert len(dropped_lim) == 1
    assert f"{fit_state.layout.coefficient_names[mean_col2]!r}" in dropped_lim[0]
    assert f"{fit_state.layout.coefficient_names[indicator]!r}" not in dropped_lim[0]
    assert f"{fit_state.layout.coefficient_names[mean_col]!r}" not in dropped_lim[0]
    assert "standard error of zero" in dropped_lim[0]
