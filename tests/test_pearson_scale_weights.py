"""Frequency-weight invariants for Pearson dispersion estimates."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from superglm import Categorical, Constraint, Numeric, RandomEffect, SuperGLM, Tweedie
from superglm.distributions import Gamma, Gaussian, NegativeBinomial
from superglm.features.spline import PSpline
from superglm.links import IdentityLink, LogLink
from superglm.penalties.ridge import Ridge
from superglm.solvers.irls_direct import fit_irls_direct
from superglm.solvers.pirls import fit_pirls
from superglm.types import GroupSlice


def _frequency_problem(
    distribution,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, object]:
    x = np.array([-1.4, -1.0, -0.55, -0.1, 0.35, 0.8, 1.25, 1.65])
    residual_pattern = np.array([0.18, -0.24, 0.08, -0.15, 0.22, -0.12, 0.17, -0.09])
    weights = np.array([1, 3, 2, 1, 4, 2, 3, 1], dtype=np.float64)
    if isinstance(distribution, Gaussian):
        y = 0.7 + 0.55 * x + residual_pattern
        link = IdentityLink()
    else:
        y = np.exp(0.4 + 0.3 * x) * np.exp(residual_pattern)
        link = LogLink()
    return x[:, None], y, weights, link


def _replicate_rows(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.repeat(np.arange(len(y)), weights.astype(int))
    return X[indices], y[indices], np.ones(indices.size, dtype=np.float64)


@pytest.mark.parametrize("distribution", [Gaussian(), Gamma()])
def test_direct_pearson_phi_frequency_weights_match_row_replication(distribution) -> None:
    X, y, weights, link = _frequency_problem(distribution)
    X_repeated, y_repeated, repeated_weights = _replicate_rows(X, y, weights)
    groups = [GroupSlice("x", 0, 1)]

    weighted, _ = fit_irls_direct(
        X,
        y,
        weights,
        distribution,
        link,
        groups,
        lambda2=0.4,
        _use_observed_newton=False,
        weight_semantics="frequency",
    )
    repeated, _ = fit_irls_direct(
        X_repeated,
        y_repeated,
        repeated_weights,
        distribution,
        link,
        groups,
        lambda2=0.4,
        _use_observed_newton=False,
        weight_semantics="frequency",
    )

    np.testing.assert_allclose(weighted.beta, repeated.beta, rtol=2e-10, atol=2e-10)
    assert weighted.intercept == pytest.approx(repeated.intercept, rel=2e-10, abs=2e-10)
    assert weighted.effective_df == pytest.approx(repeated.effective_df, rel=2e-10)
    assert weighted.phi == pytest.approx(repeated.phi, rel=2e-10)


@pytest.mark.parametrize("distribution", [Gaussian(), Gamma()])
def test_composite_pirls_pearson_phi_frequency_weights_match_row_replication(
    distribution,
) -> None:
    X, y, weights, link = _frequency_problem(distribution)
    X_repeated, y_repeated, repeated_weights = _replicate_rows(X, y, weights)
    groups = [GroupSlice("x", 0, 1)]

    weighted = fit_pirls(
        X,
        y,
        weights,
        distribution,
        link,
        groups,
        Ridge(lambda1=0.4),
        weight_semantics="frequency",
    )
    repeated = fit_pirls(
        X_repeated,
        y_repeated,
        repeated_weights,
        distribution,
        link,
        groups,
        Ridge(lambda1=0.4),
        weight_semantics="frequency",
    )

    np.testing.assert_allclose(weighted.beta, repeated.beta, rtol=2e-9, atol=2e-9)
    assert weighted.intercept == pytest.approx(repeated.intercept, rel=2e-9, abs=2e-9)
    assert weighted.effective_df == pytest.approx(repeated.effective_df, rel=2e-9)
    assert weighted.phi == pytest.approx(repeated.phi, rel=2e-9)


def test_shape_constrained_pearson_phi_frequency_weights_match_row_replication() -> None:
    x = np.linspace(0.0, 1.0, 28)
    y = 0.6 + 1.4 * x + 0.06 * np.sin(6.0 * x)
    weights = np.resize(np.array([1, 3, 2, 4], dtype=np.float64), x.size)
    frame = pd.DataFrame({"x": x})
    repeated_indices = np.repeat(np.arange(x.size), weights.astype(int))
    repeated_frame = frame.iloc[repeated_indices].reset_index(drop=True)

    def model() -> SuperGLM:
        return SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            spline_penalty=0.8,
            discrete=True,
            features={
                "x": PSpline(
                    n_knots=6,
                    knot_strategy="uniform",
                    constraint=Constraint.fit.increasing,
                )
            },
            weight_semantics="frequency",
        )

    weighted = model().fit(frame, y, sample_weight=weights)
    repeated = model().fit(repeated_frame, y[repeated_indices])

    np.testing.assert_allclose(
        weighted.predict(frame),
        repeated.predict(frame),
        rtol=5e-6,
        atol=2e-6,
    )
    assert weighted.result.effective_df == pytest.approx(
        repeated.result.effective_df,
        rel=5e-6,
    )
    assert weighted.result.phi == pytest.approx(repeated.result.phi, rel=2e-6)


def test_postfit_shape_repair_uses_frequency_weight_likelihood_size() -> None:
    x = np.linspace(0.0, 1.0, 28)
    y = 1.5 - 1.1 * x + 0.08 * np.sin(7.0 * x)
    weights = np.resize(np.array([1, 3, 2, 4], dtype=np.float64), x.size)
    frame = pd.DataFrame({"x": x})
    weighted = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.8,
        features={
            "x": PSpline(
                n_knots=6,
                knot_strategy="uniform",
                constraint=Constraint.postfit.increasing,
            )
        },
        weight_semantics="frequency",
    ).fit(frame, y, sample_weight=weights)
    weighted.apply_shape_postfit(frame, sample_weight=weights, n_grid=80)

    variance = weighted._distribution.variance(weighted._fit_mu)
    pearson = float(np.sum(weights * (y - weighted._fit_mu) ** 2 / variance))
    expected = pearson / max(float(np.sum(weights)) - weighted.result.effective_df, 1.0)
    assert weighted.result.phi == pytest.approx(expected, rel=2e-13, abs=2e-13)


@pytest.mark.parametrize(
    ("spline_penalty", "level"), [(0.8, 1.5), (0.5, 1.8), (1.3, 1.58)], ids=["base", "a", "b"]
)
def test_postfit_shape_repair_frequency_weights_match_row_replication(
    spline_penalty: float, level: float
) -> None:
    """A repair that flattens the curve publishes the weighted mean, as the replicated rows do.

    The repaired fit carries its centred state, so the published pair has to move
    with the repaired ``beta`` and the profiled intercept, or it predicts the
    unweighted fitted mean (#433, master's Windows CI on the base case; the
    pair is carried by ``fit_state.publish_revised_coefficients`` since #447).
    Cases a and b kept the pre-repair pair on Linux x86-64 OpenBLAS: they
    failed by 0.0154 and 0.0157 before #433's fix.
    """
    x = np.linspace(0.0, 1.0, 28)
    y = level - 1.1 * x + 0.08 * np.sin(7.0 * x)
    weights = np.resize(np.array([1, 3, 2, 4], dtype=np.float64), x.size)
    frame = pd.DataFrame({"x": x})
    repeated_indices = np.repeat(np.arange(x.size), weights.astype(int))
    repeated_frame = frame.iloc[repeated_indices].reset_index(drop=True)

    def model() -> SuperGLM:
        return SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            spline_penalty=spline_penalty,
            features={
                "x": PSpline(
                    n_knots=6,
                    knot_strategy="uniform",
                    constraint=Constraint.postfit.increasing,
                )
            },
            weight_semantics="frequency",
        )

    weighted = model().fit(frame, y, sample_weight=weights)
    repeated = model().fit(repeated_frame, y[repeated_indices])
    np.testing.assert_allclose(
        weighted.predict(frame),
        repeated.predict(frame),
        rtol=2e-12,
        atol=2e-12,
    )

    weighted.apply_shape_postfit(frame, sample_weight=weights, n_grid=80)
    repeated.apply_shape_postfit(repeated_frame, n_grid=80)

    np.testing.assert_allclose(
        weighted.predict(frame),
        repeated.predict(frame),
        rtol=2e-12,
        atol=2e-12,
    )
    assert weighted.result.phi == pytest.approx(repeated.result.phi, rel=2e-12, abs=2e-12)


@pytest.mark.parametrize("n", [24, 3])
def test_uneven_case_weights_leave_the_gaussian_dispersion_unbiased(n: int) -> None:
    """Gaussian fits with strongly unequal case weights would underestimate ``result.phi`` on average, including when only one residual degree of freedom remains.

    Averaging ``phi`` over orthogonal error vectors ``sqrt(n) e_i`` evaluates the
    exact expectation under unit variance, which must equal 1.
    """
    x = np.arange(3.0) if n == 3 else np.repeat([0.0, 1.0], n // 2)
    weights = np.where(np.arange(n) % 12 == 0, 100.0, 1.0)
    model = SuperGLM("gaussian", features={"x": Numeric()}, weight_semantics="case")
    phi = [
        model.fit(pd.DataFrame({"x": x}), 10.0 + 5.0 * x + error, sample_weight=weights).result.phi
        for error in np.sqrt(n) * np.eye(n)
    ]
    assert np.mean(phi) == pytest.approx(1.0, rel=1e-10)


@pytest.mark.parametrize("route", ["direct", "proximal", "structured", "face", "repair"])
def test_every_route_divides_uneven_case_weights_by_the_same_count(route: str) -> None:
    """Gamma fits with unequal case weights would publish a wrong ``result.phi`` on one of the direct, proximal, structured, constrained-face or post-fit-repair routes.

    Compares ``result.phi`` against Pearson's statistic divided by ``sum(w * (1 - h))``,
    using dense QR leverages for unpenalised fits and ``metrics().leverage`` otherwise.
    """
    rng = np.random.default_rng(4)
    n = 240
    level = np.arange(n) % 12
    frame = pd.DataFrame({"x": rng.uniform(-1.0, 1.0, n), "g": [f"L{k}" for k in level]})
    weights = rng.choice([0.0, 0.2, 1.0, 9.0], n)
    y = rng.gamma(2.0, np.exp(0.3 * frame["x"] + 0.02 * level))
    curve = {"face": Constraint.fit.decreasing, "repair": Constraint.postfit.decreasing}
    terms = {
        "x": PSpline(n_knots=5, constraint=curve[route]) if route in curve else Numeric(),
        "g": RandomEffect() if route == "structured" else Categorical(),
    }
    solve = {"direct_solve": "structured"} if route == "structured" else {}
    model = SuperGLM(
        family="gamma",
        features=terms,
        selection_penalty=1e-9 if route == "proximal" else 0.0,
        weight_semantics="case",
        **solve,
    )
    fit = model.fit if route in ("direct", "proximal") else model.fit_reml
    fit(frame, y, sample_weight=weights)
    if route == "structured":
        assert model.result.direct_backend == "structured"
    elif route == "face":
        assert model.result.rank_info.face is not None
    elif route == "repair":
        before = model.predict(frame)
        model.apply_shape_postfit(frame, sample_weight=weights)
        assert np.max(np.abs(model.predict(frame) - before)) > 1e-3
    mu = model.predict(frame)
    if route in ("direct", "proximal"):
        design = np.sqrt(weights)[:, None] * np.column_stack(
            [frame["x"], np.equal.outer(level, np.arange(12))]
        )
        leverage = np.sum(np.linalg.qr(design)[0] ** 2, axis=1)
    else:
        leverage = model.metrics(frame, y, sample_weight=weights).leverage
    pearson = np.sum(weights * (y / mu - 1.0) ** 2)
    assert model.result.phi == pytest.approx(pearson / np.sum(weights * (1.0 - leverage)), rel=1e-6)


@pytest.mark.parametrize("family", ["poisson", "binomial", NegativeBinomial(theta=2.0)])
def test_quasi_errors_of_a_known_scale_read_the_same_count(family) -> None:
    """Quasi-likelihood standard errors in ``metrics().coefficient_se`` for Poisson, binomial and negative binomial fits with unequal case weights would read too small on training or held-out rows."""
    rng = np.random.default_rng(167)
    x = np.repeat([0.0, 1.0], 80)
    frame, y = pd.DataFrame({"x": x}), rng.binomial(1, 0.4 + 0.2 * x).astype(float)
    weights = np.tile([20.0] + [1.0] * 19, 8)
    model = SuperGLM(family, features={"x": Numeric()}, weight_semantics="case")
    model.fit(frame, y, sample_weight=weights)
    mu = model.predict(frame)
    variance = model._distribution.variance(mu)
    working = weights * (variance if family == "binomial" else mu) ** 2 / variance
    design = np.column_stack([np.ones(160), x])
    inverse = np.linalg.inv(design.T @ (working[:, None] * design))
    leverage = working * np.sum(design @ inverse * design, axis=1)
    phi = np.sum(weights * (y - mu) ** 2 / variance) / np.sum(weights * (1.0 - leverage))
    for rows in (slice(None), slice(40, 120)):
        read = model.metrics(frame.iloc[rows], y[rows], sample_weight=weights[rows])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            errors = read.coefficient_se
        assert errors["x"][0] == pytest.approx(np.sqrt(phi * inverse[1, 1]), rel=1e-6)


def _uneven_gamma_levels(levels: int, rows: int, top: float, shape: float, seed: int):
    """Fit a Gamma model to an inactive factor with one heavily weighted case per level and return ``(model, frame, y, weights, divisor)``."""
    level = np.repeat(np.arange(levels), rows)
    weights = np.tile([top] + [1.0] * (rows - 1), levels)
    y = np.random.default_rng(seed).gamma(shape, 1.0 / shape, level.size)
    frame = pd.DataFrame({"g": level.astype(str)})
    model = SuperGLM("gamma", features={"g": Categorical()}, weight_semantics="case")
    model.fit(frame, y, sample_weight=weights)
    total = np.sum(weights[:rows])
    return model, frame, y, weights, levels * (total - np.sum(weights[:rows] ** 2) / total)


def test_drop1_divides_both_dispersions_by_the_same_count() -> None:
    """``drop1()`` on a Gamma model with unequal case weights would divide its reduced-fit dispersion by the classical count and report a spuriously small p-value (0.010 instead of 0.082)."""
    model, frame, y, weights, divisor = _uneven_gamma_levels(20, 10, 10.0, 0.5, 113)
    null = np.average(y, weights=weights)
    drop = 2.0 * np.sum(weights * np.log(null / model.predict(frame)))
    scale = (np.sum(weights * (y / null - 1.0) ** 2) - drop) / divisor
    assert scale > model.result.phi
    found = model.drop1(frame, y, sample_weight=weights).p_value.iloc[0]
    assert found == pytest.approx(chi2.sf(drop / scale, 19), rel=1e-5)


def test_the_summary_compares_both_scales_on_one_count() -> None:
    """A well-specified Gamma model with unequal case weights would falsely warn in ``summary()`` and ``metrics().summary()`` that responses vary more than the likelihood allows."""
    model, frame, y, weights, divisor = _uneven_gamma_levels(40, 20, 40.0, 25.0, 0)
    pearson = np.sum(weights * (y / model.predict(frame) - 1.0) ** 2)
    assert model.result.phi == pytest.approx(pearson / divisor, rel=1e-6)
    for table in (model.summary(), model.metrics(frame, y, sample_weight=weights).summary()):
        assert "responses vary" not in str(table)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("retain", [True, False])
def test_rows_the_fit_never_saw_keep_the_classical_count(retain: bool) -> None:
    """Pins that ``screen_interactions()`` on unseen rows keeps the classical case-weight denominator, whether or not training state was retained."""
    x = np.tile([0.0, 0.0, 1.0, 1.0], 40)
    frame = pd.DataFrame({"x": x, "z": np.tile([0.0, 1.0], 80)})
    noise = np.random.default_rng(3).choice([-1.0, 1.0], 160)
    weights = np.tile([20.0] + [1.0] * 9, 16)
    model = SuperGLM(
        "gaussian",
        features={"x": Numeric(), "z": Numeric()},
        weight_semantics="case",
        retain_fit_state=retain,
    )
    model.fit(frame, 4.0 + x + noise, sample_weight=weights)
    held, y, w = frame.iloc[:64], 4.0 + x[:64] - noise[:64], weights[:64]
    found = model.screen_interactions(held, y, sample_weight=w).attrs["phi"]
    pearson = np.sum(w * (y - model.predict(held)) ** 2)
    assert found == pytest.approx(pearson / (np.sum(w) * (64 - 3) / 64), rel=1e-9)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("power", [2.0, 1.5], ids=["gamma", "tweedie"])
def test_the_dispersion_of_a_thin_factor_is_the_one_statsmodels_prints(power: float) -> None:
    """Pins that Gamma and Tweedie fits with prior weights and three rows per level publish the same classical Pearson dispersion as statsmodels."""
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(9)
    level = np.repeat(np.arange(15), 3)
    weights, y = rng.uniform(0.3, 1.7, level.size), rng.gamma(0.7, 3.0, level.size)
    family = "gamma" if power == 2.0 else Tweedie(p=power)
    log = sm.families.links.Log()
    outside = sm.families.Gamma(log) if power == 2.0 else sm.families.Tweedie(log, var_power=power)
    fit = SuperGLM(family, features={"g": Categorical()}, link="log", selection_penalty=0.0)
    fit.fit(pd.DataFrame({"g": [f"L{k}" for k in level]}), y, sample_weight=weights, tol=1e-12)
    design = np.equal.outer(level, np.arange(15)).astype(float)
    reference = sm.GLM(y, design, family=outside, var_weights=weights).fit(tol=1e-12, scale="X2")
    assert fit.result.phi == pytest.approx(reference.scale, rel=1e-8)
