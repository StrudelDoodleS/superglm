"""Second directional differences of packed row curvature and exact negative-LAML
derivatives in log lambda.

The Gaussian location-scale family with the identity location link and the
plain log scale link (``scale_floor=0.0``, so ``sigma = exp(s)`` exactly) has
closed-form packed curvature.  ``_curvature_packed`` packs the negated row
Hessian in the linear predictors in ``packed_pairs`` order, ``(0, 0), (0, 1),
(1, 1)`` for two parameters; with ``s = log sigma``:

    c_00 = exp(-2 s)
    c_01 = 2 (y - mu) exp(-2 s)
    c_11 = 2 (y - mu)^2 exp(-2 s)

so the second directional derivatives along the parameter axes are

    d2c/dmu2   = (0,            0,                   4 exp(-2 s))
    d2c/dmu ds = (0,            4 exp(-2 s),         8 (y - mu) exp(-2 s))
    d2c/ds2    = (4 exp(-2 s),  8 (y - mu) exp(-2 s), 8 (y - mu)^2 exp(-2 s))

The interior fixtures use n = 1,500 and two cubic regression splines per
predictor for Gaussian (location, scale) and Gamma (mean, scale) fits at the
strict EFS stop. ``SuperLSS.fit_reml`` steps both families with Fisher
curvature; the dense solver publishes the observed Hessian as the terminal
curvature under either step policy, so the fixtures run under both to show the
derivative of ``joint_laplace_objective`` does not depend on the inner geometry
that found the mode.
"""

from __future__ import annotations

import functools
import math
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar

from superglm.distributional import GammaLS, Predictor
from superglm.distributional.families.gaussian import GaussianLS
from superglm.distributional.families.negative_binomial import NegativeBinomialLS
from superglm.distributional.family import COMPLETE_OBSERVATION
from superglm.distributional.model import fit_dense_distributional
from superglm.distributional.posterior import posterior_covariance
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverConfig
from superglm.distributional.smoothing.counter_curvature import CounterCurvature
from superglm.distributional.smoothing.derivatives import (
    LamlDerivativeError,
    _cross_all,
    _first_derivatives,
    _second_derivatives,
    laml_derivatives,
    laml_pass_inputs,
)
from superglm.distributional.smoothing.endpoint_direction import (
    DEFAULT_STEP,
    _curvature_packed,
    finite_difference_curvature_direction,
    finite_difference_curvature_second_direction,
)
from superglm.distributional.smoothing.objective import joint_laplace_objective
from superglm.distributional.solver.packing import packed_pairs
from superglm.distributional.solver.solver import (
    _DenseObservedReuseSession,
    fit_dense_fixed_lambda,
)
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
from superglm.features import RandomEffect, Spline
from superglm.solvers._structured.arrow import ArrowInverse, ArrowSum, decompose_arrow
from tests._laml_legacy import legacy_laml_derivatives
from tests._laml_oracle import oracle_gradient, probe_fit
from tests.conftest import scales_at_the_fitted_means


def _gaussian_rows(n: int = 500, seed: int = 11):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.0, 1.5, n)
    s = rng.uniform(-1.0, 0.7, n)
    y = mu + np.exp(s) * rng.normal(size=n)
    eta = np.column_stack([mu, s])
    return y, eta


def _gaussian_plan(y):
    family = GaussianLS(scale_floor=0.0)
    weights = resolve_likelihood_weights(
        None, n_observations=len(y), contract=WeightContract("prior")
    )
    plan = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
    links = tuple(parameter.default_link for parameter in family.parameters)
    return family, plan, links


def _closed_form_second(y, eta, q: int, r: int):
    mu, s = eta[:, 0], eta[:, 1]
    e = np.exp(-2.0 * s)
    d = y - mu
    if (q, r) == (0, 0):
        return np.column_stack([0 * e, 0 * e, 4 * e])
    if (q, r) in {(0, 1), (1, 0)}:
        return np.column_stack([0 * e, 4 * e, 8 * d * e])
    return np.column_stack([4 * e, 8 * d * e, 8 * d * d * e])


@pytest.mark.parametrize("pair", [(0, 0), (0, 1), (1, 1)])
def test_second_difference_matches_the_closed_form_gaussian_curvature(pair) -> None:
    y, eta = _gaussian_rows()
    family, plan, links = _gaussian_plan(y)
    unit = np.zeros((len(y), 2))
    a = unit.copy()
    a[:, pair[0]] = 1.0
    b = unit.copy()
    b[:, pair[1]] = 1.0
    got = finite_difference_curvature_second_direction(family, y, eta, a, b, links, plan)
    want = _closed_form_second(y, eta, *pair)
    scale = np.maximum(np.abs(want), 1.0)
    assert np.max(np.abs(got.values - want) / scale) < 1e-7
    assert np.all(np.abs(got.values - want) <= got.certificate + 64 * np.finfo(float).eps * scale)


def test_second_difference_is_bilinear_and_symmetric() -> None:
    y, eta = _gaussian_rows()
    family, plan, links = _gaussian_plan(y)
    rng = np.random.default_rng(3)
    a = rng.normal(size=(len(y), 2))
    b = rng.normal(size=(len(y), 2))
    ab = finite_difference_curvature_second_direction(family, y, eta, a, b, links, plan)
    ba = finite_difference_curvature_second_direction(family, y, eta, b, a, links, plan)
    a2b = finite_difference_curvature_second_direction(family, y, eta, 2.0 * a, b, links, plan)
    tol = ab.certificate + ba.certificate + 1e-9 * np.maximum(np.abs(ab.values), 1.0)
    assert np.all(np.abs(ab.values - ba.values) <= tol)
    assert np.all(np.abs(a2b.values - 2.0 * ab.values) <= 2.0 * tol + a2b.certificate)


def test_second_difference_reduces_to_first_difference_of_first_difference() -> None:
    """The outer central difference carries its own ``h^2/6 * c(4)/c(2)`` truncation.

    Along the scale axis every ``s``-derivative of the closed-form channels
    multiplies by ``-2``, so that relative term is ``4 h^2 / 6``: ``6.7e-5`` at
    ``h = 10 * DEFAULT_STEP`` (measured 6.67e-5, above the bound) and
    ``6.7e-7`` at ``h = DEFAULT_STEP``.  The bound is on the agreement of the
    two constructions, so the outer step is the one that keeps the outer
    truncation below it.
    """
    y, eta = _gaussian_rows(n=200)
    family, plan, links = _gaussian_plan(y)
    a = np.zeros((len(y), 2))
    a[:, 1] = 1.0
    h = DEFAULT_STEP
    plus = finite_difference_curvature_direction(family, y, eta + h * a, a, links, plan).values
    minus = finite_difference_curvature_direction(family, y, eta - h * a, a, links, plan).values
    outer = (plus - minus) / (2.0 * h)
    got = finite_difference_curvature_second_direction(family, y, eta, a, a, links, plan)
    assert np.max(np.abs(got.values - outer) / np.maximum(np.abs(outer), 1.0)) < 1e-5


def test_second_difference_fails_closed_on_bad_inputs() -> None:
    y, eta = _gaussian_rows(n=50)
    family, plan, links = _gaussian_plan(y)
    a = np.zeros((len(y), 2))
    a[:, 0] = 1.0
    with pytest.raises(ValueError, match="step"):
        finite_difference_curvature_second_direction(family, y, eta, a, a, links, plan, step=0.0)
    bad = a.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        finite_difference_curvature_second_direction(family, y, eta, bad, a, links, plan)
    with pytest.raises(ValueError, match="shape"):
        finite_difference_curvature_second_direction(family, y, eta, a[:, :1], a, links, plan)


# --- Exact gradient and Hessian of the negative LAML -------------------------

N_INTERIOR = 1500


def _interior_data(kind: str, seed: int = 17):
    """Build an interior fixture with n = 1,500 and two smooths per predictor."""
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0.0, 1.0, N_INTERIOR)
    x2 = rng.uniform(0.0, 1.0, N_INTERIOR)
    frame = pd.DataFrame({"x1": x1, "x2": x2})
    g1 = np.sin(2.0 * np.pi * x1)
    g2 = 4.0 * (x2 - 0.5) ** 2 - 0.33
    h1 = np.sin(np.pi * x1)
    h2 = np.cos(2.0 * np.pi * x2)
    if kind == "gaussian":
        mu = 2.0 * g1 + 1.5 * g2
        sigma = np.exp(-0.4 + 0.8 * h1 + 0.5 * h2)
        y = mu + sigma * rng.normal(0.0, 1.0, N_INTERIOR)
        family = GaussianLS(scale_floor=0.01)
        names = ("location", "scale")
    elif kind == "gamma":
        mean = np.exp(1.0 + 0.9 * g1 + 0.6 * g2)
        cv = np.exp(-0.8 + 0.5 * h1 + 0.4 * h2)
        shape = 1.0 / cv**2
        y = np.maximum(mean * rng.gamma(shape, 1.0, N_INTERIOR) / shape, 1.0e-10)
        family = GammaLS()
        names = ("mean", "scale")
    else:
        raise ValueError(kind)
    predictors = (
        Predictor(names[0], {"x1": Spline(kind="cr", k=10), "x2": Spline(kind="cr", k=8)}),
        Predictor(names[1], {"x1": Spline(kind="cr", k=8), "x2": Spline(kind="cr", k=6)}),
    )
    return frame, y, family, predictors


@functools.cache
@scales_at_the_fitted_means()
def _interior_case(kind: str, curvature: str):
    """Return ``(family, layout, y, plan, lambdas, fit, solver_config, session)`` at the EFS stop.

    Leaves every coefficient free, including the scale, to test smoothing-only derivatives.
    """
    frame, y, family, predictors = _interior_data(kind)
    model = fit_dense_distributional(
        frame,
        y,
        family=family,
        predictors=predictors,
        weight_contract=WeightContract("prior"),
        config=DenseSolverConfig(
            max_iterations=500, tolerance=1.0e-11, coefficient_curvature=curvature
        ),
        efs_config=DistributionalEFSConfig(
            max_iterations=250, practical_convergence=False, outer="efs"
        ),
        # The stop the oracle was calibrated at: the default start of 0.1 over
        # the covariate, 0.1 / hbar**3 in the knot intervals the penalties use.
        lambdas={
            f"{predictor.name}:{feature}#wiggle": 0.1
            * float((np.ptp(frame[feature]) / (spec.n_knots + 1)) ** -3)
            for predictor in predictors
            for feature, spec in predictor.features.items()
        },
        retain_rows=True,
    )
    smoothing = model.smoothing
    assert smoothing is not None
    fit = smoothing.terminal_fit
    assert fit.coefficient_face is None and not smoothing.unresolved_upper_bound
    # ``curvature`` is the solver's STEP policy; the dense solver publishes the
    # observed Hessian as the terminal curvature under both, and that is the H
    # inside the objective.
    assert fit.terminal_curvature.actual_source == "observed"
    rows = model.fit_state.retained_rows
    assert rows is not None
    response = np.asarray(rows.response, dtype=np.float64)
    plan = family.bind_likelihood(response, rows.likelihood_weights, COMPLETE_OBSERVATION)
    assert plan.plan_identifier == fit.family_likelihood_plan_identifier
    return (
        family,
        model.layout,
        response,
        plan,
        dict(smoothing.lambdas),
        fit,
        fit.config,
        _DenseObservedReuseSession(),
    )


def _gradient_at(family, layout, y, plan, lambdas, base_fit, config, session):
    fit = probe_fit(family, layout, y, plan, lambdas, base_fit, config)
    return laml_derivatives(
        family,
        layout,
        y,
        plan,
        lambdas=lambdas,
        fit=fit,
        dense_matrices=session.dense_matrices(layout),
        want_hessian=False,
    ).gradient


@pytest.mark.parametrize("curvature", ["observed", "fisher"])
@pytest.mark.parametrize("kind", ["gaussian", "gamma"])
def test_laml_gradient_matches_richardson_difference(kind, curvature) -> None:
    family, layout, y, plan, lambdas, fit, config, session = _interior_case(kind, curvature)
    derivatives = laml_derivatives(
        family,
        layout,
        y,
        plan,
        lambdas=lambdas,
        fit=fit,
        dense_matrices=session.dense_matrices(layout),
        want_hessian=False,
    )
    for index, name in enumerate(derivatives.names):
        oracle = oracle_gradient(family, layout, y, plan, lambdas, fit, config, name)
        tolerance = 3.0 * oracle.resolution + derivatives.gradient_certificate[index]
        assert abs(derivatives.gradient[index] - oracle.value) <= tolerance, (
            name,
            derivatives.gradient[index],
            oracle,
        )
        # The omitted term separates the exact gradient from the FS terms; at
        # this strict EFS stop it remains materially nonzero.
        assert abs(derivatives.fs_gradient[index] - derivatives.gradient[index]) > 1e-4


def test_the_gradient_at_a_stale_fit_keeps_the_penalised_score() -> None:
    """A fit that meets the inner tolerance short of the mode still gets an accurate gradient.

    From the Gamma interior stop every log lambda moves by ``5e-4`` while the coefficients
    stay at the old mode: the solver's warm start, accepted with no step, as the finish's
    trial fits are once its steps are small. ``dV/drho_k`` carries the penalised score along
    the mode's response, ``(S beta - grad l)' beta_k``; kept, it cancels the quadratic
    form's first-order change with beta, which leaves the log-determinant's first-order
    change (0.4% of the step's on this fixture) and a second-order remainder. Dropped, the
    gradient's slope along the step is 1.37 times the exact Hessian's and its error a third
    of the change the step makes, so Newton steps on the true curvature overshoot. Both
    bounds are a twentieth.
    """
    family, layout, y, plan, lambdas, fit, config, session = _interior_case("gamma", "observed")
    dense = session.dense_matrices(layout)

    def derivatives_at(at_lambdas, at_fit, want_hessian=False):
        return laml_derivatives(
            family,
            layout,
            y,
            plan,
            lambdas=at_lambdas,
            fit=at_fit,
            dense_matrices=dense,
            want_hessian=want_hessian,
        )

    base = derivatives_at(lambdas, fit, want_hessian=True)
    step = np.full(len(base.names), 5.0e-4)
    moved = dict(lambdas)
    for k, name in enumerate(base.names):
        moved[name] = lambdas[name] * math.exp(step[k])
    stale = fit_dense_fixed_lambda(
        family,
        layout,
        y,
        plan,
        layout.penalty_matrix(moved),
        initial=fit.coefficients,
        config=replace(config, tolerance=1.0),
    )
    assert stale.converged and stale.iterations == 0
    np.testing.assert_array_equal(stale.coefficients, fit.coefficients)
    at_stale = derivatives_at(moved, stale).gradient
    at_mode = derivatives_at(moved, probe_fit(family, layout, y, plan, moved, fit, config)).gradient
    change = at_mode - base.gradient
    assert np.max(np.abs(at_stale - at_mode)) <= 0.05 * np.max(np.abs(change))
    assert base.hessian is not None
    slope = float(step @ (at_stale - base.gradient)) / float(step @ base.hessian @ step)
    assert abs(slope - 1.0) <= 0.05, slope


@pytest.mark.parametrize("curvature", ["observed", "fisher"])
def test_laml_hessian_matches_difference_of_gradient(curvature) -> None:
    family, layout, y, plan, lambdas, fit, config, session = _interior_case("gaussian", curvature)
    derivatives = laml_derivatives(
        family,
        layout,
        y,
        plan,
        lambdas=lambdas,
        fit=fit,
        dense_matrices=session.dense_matrices(layout),
    )
    assert np.allclose(derivatives.hessian, derivatives.hessian.T, atol=1e-12, rtol=0.0)
    h = 1e-2
    for k, name in enumerate(derivatives.names):
        up = dict(lambdas)
        up[name] = lambdas[name] * math.exp(h)
        down = dict(lambdas)
        down[name] = lambdas[name] * math.exp(-h)
        g_up = _gradient_at(family, layout, y, plan, up, fit, config, session)
        g_down = _gradient_at(family, layout, y, plan, down, fit, config, session)
        column = (g_up - g_down) / (2.0 * h)
        tolerance = (
            3e-3 * np.maximum(np.abs(column), np.max(np.abs(derivatives.hessian)))
            + derivatives.hessian_certificate[:, k]
        )
        assert np.all(np.abs(derivatives.hessian[:, k] - column) <= tolerance), name


def _arrow(matrix, levels: slice):
    total, whole = ArrowSum(len(matrix), (levels,)), slice(0, len(matrix))
    total.add(whole, whole, matrix)
    return total.arrow()


@pytest.mark.parametrize("levels", [0, 400], ids=["dense", "arrow"])
def test_a_size_without_a_penalty_is_not_in_the_determinant(levels: int) -> None:
    """A held size must leave ``log|H|`` and its LAML derivatives must match finite differences.

    Checks ``log|H_bb|`` directly without the size row and column, covering both a
    dense inverse and a 400-level ``ArrowInverse``.
    """
    rng = np.random.default_rng(3)
    n = 1_200
    frame = pd.DataFrame({"x": rng.uniform(size=n), "g": rng.integers(0, max(levels, 1), n)})
    effect = 0.3 * rng.normal(size=max(levels, 1))[frame["g"]]
    mean = np.exp(1.0 + np.sin(6.0 * frame["x"]) + effect * (levels > 0))
    y = rng.poisson(mean * rng.gamma(3.0, 1.0 / 3.0, n)).astype(np.float64)
    family = NegativeBinomialLS()
    model = fit_dense_distributional(
        frame.astype({"g": str}),
        y,
        family=family,
        predictors=(
            Predictor(
                "mean",
                {"x": Spline(kind="cr", k=8), **({"g": RandomEffect()} if levels else {})},
            ),
            Predictor("theta", {}),
        ),
        weight_contract=WeightContract("prior"),
        config=DenseSolverConfig(max_iterations=500, tolerance=1.0e-11),
        efs_config=DistributionalEFSConfig(max_iterations=4, outer="efs"),
    )
    layout = replace(model.layout, held_slopes=None)
    lambdas = dict(model.smoothing.lambdas)
    rows = model.fit_state.retained_rows
    plan = family.bind_likelihood(rows.response, rows.likelihood_weights, COMPLETE_OBSERVATION)
    case = (family, layout, rows.response, plan)
    size = layout.predictors[1].coefficient_slice.start
    assert layout.held == (size,)
    terminal = model.smoothing.terminal_fit
    unit = (np.arange(layout.n_coefficients) == size).astype(np.float64)

    def moved(source, by):  # Fit with the held size coefficient shifted by ``by``.
        return fit_dense_fixed_lambda(
            *case,
            layout.penalty_matrix(lambdas),
            initial=source.coefficients + by * unit,
            config=terminal.config,
        )

    fit = read = probe_fit(*case, lambdas, moved(terminal, 0.5), terminal.config)
    if levels:
        names = ("penalty", "terminal_data_curvature", "terminal_penalized_curvature")
        arrows = {name: _arrow(getattr(fit, name), layout.term_slices["mean:g"]) for name in names}
        read = replace(fit, **arrows, terminal_rank=decompose_arrow(arrows[names[-1]]))
        assert isinstance(read.terminal_pseudo_inverse(), ArrowInverse)
    curvature = fit.terminal_penalized_curvature
    kept = np.delete(np.arange(layout.n_coefficients), size)
    eigenvalues = np.linalg.eigvalsh(layout.penalty_matrix(lambdas))
    log_pdet = np.sum(np.log(eigenvalues[eigenvalues > 1.0e-9 * eigenvalues[-1]]))
    expected = 0.5 * (np.linalg.slogdet(curvature[np.ix_(kept, kept)])[1] - log_pdet)
    objective = joint_laplace_objective(read, layout=layout, lambdas=lambdas)
    assert objective + fit.penalized_optimizing_log_likelihood == pytest.approx(expected, rel=1e-9)

    session = _DenseObservedReuseSession()
    derivatives = laml_derivatives(
        *case, lambdas=lambdas, fit=read, dense_matrices=session.dense_matrices(layout)
    )
    for k, name in enumerate(derivatives.names):
        oracle = oracle_gradient(*case, lambdas, fit, fit.config, name)
        tolerance = 3.0 * oracle.resolution + derivatives.gradient_certificate[k]
        assert abs(derivatives.gradient[k] - oracle.value) <= tolerance, name
        up, down = (
            _gradient_at(
                *case, {**lambdas, name: lambdas[name] * math.exp(h)}, fit, fit.config, session
            )
            for h in (1e-2, -1e-2)
        )
        joint = derivatives.hessian + derivatives.held.reduction  # Unprofiled at fixed size.
        error = np.abs(joint[:, k] - (up - down) / 2e-2)
        assert np.max(error) <= 3e-3 * np.max(np.abs(joint)), name

    up, down = (
        joint_laplace_objective(moved(fit, h), layout=layout, lambdas=lambdas)
        for h in (1e-3, -1e-3)
    )
    assert derivatives.held.gradient[0] == pytest.approx((up - down) / 2e-3, rel=1e-4)


def test_the_derivatives_follow_the_criterion_where_the_data_curve_against_a_penalty(
    monkeypatch,
) -> None:
    """A smoothing search on a negative binomial size approaching the Poisson limit would take wrong steps or fail to converge if the LAML gradient or Hessian disagreed with the search's Laplace criterion.

    With 600 Poisson counts and a grouped size whose data remove roughly a third of the smoothing
    penalty's curvature along one direction, the gradient and Hessian match finite differences of
    the criterion in chunks of 97 rows.
    """
    from superglm.distributional.smoothing import derivatives as derivatives_module

    monkeypatch.setattr(derivatives_module, "_ROW_CHUNK", 97)
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"x": rng.uniform(size=600), "g": rng.choice(list("abcd"), 600)})
    y = rng.poisson(np.exp(1.0 + np.sin(5.0 * frame["x"]))).astype(np.float64)
    family = NegativeBinomialLS()
    model = fit_dense_distributional(
        frame,
        y,
        family=family,
        predictors=(
            Predictor("mean", {"x": Spline(kind="cr", k=8)}),
            Predictor("theta", {"g": RandomEffect()}),
        ),
        weight_contract=WeightContract("prior"),
        config=DenseSolverConfig(max_iterations=500, tolerance=1.0e-11),
        efs_config=DistributionalEFSConfig(max_iterations=2, outer="efs"),
    )
    layout, rows = replace(model.layout, held_slopes=None), model.fit_state.retained_rows
    plan = family.bind_likelihood(rows.response, rows.likelihood_weights, COMPLETE_OBSERVATION)
    case, config = (family, layout, rows.response, plan), model.smoothing.terminal_fit.config
    lambdas = {"mean:x#wiggle": 1.0, "theta:g#wiggle": 0.2}
    start = np.array(model.smoothing.terminal_fit.coefficients)
    start[layout.predictors[1].coefficient_slice] = [6.0, 0.0, 0.0, 0.0, 0.0]
    fit = fit_dense_fixed_lambda(
        *case, layout.penalty_matrix(lambdas), initial=start, config=config
    )
    session = _DenseObservedReuseSession()
    derivatives = laml_derivatives(
        *case, lambdas=lambdas, fit=fit, dense_matrices=session.dense_matrices(layout)
    )
    assert 0.25 < derivatives.counter < 0.5
    joint = derivatives.hessian + derivatives.held.reduction  # Unprofiled at fixed size.
    for k, name in enumerate(derivatives.names):
        oracle = oracle_gradient(*case, lambdas, fit, fit.config, name)
        assert derivatives.gradient[k] == pytest.approx(oracle.value, rel=1e-4), name
        up, down = (
            _gradient_at(
                *case, {**lambdas, name: lambdas[name] * math.exp(h)}, fit, fit.config, session
            )
            for h in (1e-2, -1e-2)
        )
        error = np.abs(joint[:, k] - (up - down) / 2e-2)
        assert np.max(error) <= 3e-3 * np.max(np.abs(joint)), name


def test_the_criterions_hessian_does_not_jump_as_two_directions_reach_the_join() -> None:
    """A smoothing search would see a discontinuous jump in the LAML Hessian when one direction curving with its smoothing penalty and one curving against it couple near the ``s = 1`` join.

    Checks that the Hessian correction stays continuous when the two directions move within 1e-5 of
    each other rather than dropping their coupled contribution.
    """
    still = SimpleNamespace(
        lambda_value=0.0, coefficient_slice=slice(0, 2), apply=lambda columns: 0.0 * columns
    )
    move = np.array([[0.4, 0.3], [0.3, -0.5]])
    near, far = (
        CounterCurvature(np.array([1.0 - gap, 1.0 + gap]), np.eye(2), np.arange(2)).hessian_gain(
            np.eye(2), [move[:, 1:]], [still]
        )[0, 0]
        for gap in (4e-6, 6e-6)
    )
    assert near == pytest.approx(far, rel=1e-4)


def test_the_corrected_covariance_has_the_size_follow_the_smoothing() -> None:
    """Corrected covariance must reflect how a held size follows log lambda under the LAML criterion.

    Compares ``V + J K^-1 J'`` against central differences of fits that re-minimise
    the criterion in the size at each perturbed lambda; reading ``J`` from the
    penalised likelihood alone overstated the size standard error by 40%.
    """
    rng = np.random.default_rng(4)
    n, levels = 300, 150
    group = rng.integers(0, levels, n)
    mean = np.exp(1.0 + 0.6 * rng.normal(size=levels)[group])
    y = rng.negative_binomial(1.3, 1.3 / (1.3 + mean)).astype(np.float64)
    family = NegativeBinomialLS()
    model = fit_dense_distributional(
        pd.DataFrame({"g": group.astype(str)}),
        y,
        family=family,
        predictors=(Predictor("mean", {"g": RandomEffect()}), Predictor("theta", {})),
        weight_contract=WeightContract("prior"),
        config=DenseSolverConfig(max_iterations=500, tolerance=1.0e-11),
        efs_config=DistributionalEFSConfig(outer="efs+newton"),
    )
    assert model.smoothing.converged
    layout, end = replace(model.layout, held_slopes=None), model.smoothing.terminal_fit
    ((name, smoothing),) = model.smoothing.lambdas.items()
    rows = model.fit_state.retained_rows
    plan = family.bind_likelihood(rows.response, rows.likelihood_weights, COMPLETE_OBSERVATION)

    def minimised(step: float):
        lambdas = {name: smoothing * math.exp(step)}

        def fit(size: float):
            initial = np.append(end.coefficients[:-1], size)
            penalty = layout.penalty_matrix(lambdas)
            return fit_dense_fixed_lambda(
                family, layout, rows.response, plan, penalty, initial=initial, config=end.config
            )

        best = minimize_scalar(
            lambda size: joint_laplace_objective(fit(size), layout=layout, lambdas=lambdas),
            bounds=end.coefficients[-1] + np.array([-0.1, 0.1]),
            method="bounded",
            options={"xatol": 1e-8},
        )
        return fit(best.x).coefficients, best.fun

    h = 0.02
    (up, above), (_, least), (down, below) = (minimised(step) for step in (h, 0.0, -h))
    follows = (up - down) / (2.0 * h)
    curvature = (above + below - 2.0 * least) / h**2
    expected = posterior_covariance(model)[-1, -1] + follows[-1] ** 2 / curvature
    corrected = posterior_covariance(model, kind="corrected")[-1, -1]
    assert corrected == pytest.approx(expected, rel=2e-3)


def test_gamma_analytic_and_finite_difference_third_derivatives_agree() -> None:
    family, layout, y, plan, lambdas, fit, config, session = _interior_case("gamma", "observed")
    analytic = laml_derivatives(
        family,
        layout,
        y,
        plan,
        lambdas=lambdas,
        fit=fit,
        dense_matrices=session.dense_matrices(layout),
        want_hessian=False,
    )

    class _NoDirection(type(family)):
        predictor_curvature_directional_derivative = None  # type: ignore[assignment]

    numeric = laml_derivatives(
        _NoDirection(),
        layout,
        y,
        plan,
        lambdas=lambdas,
        fit=fit,
        dense_matrices=session.dense_matrices(layout),
        want_hessian=False,
    )
    assert analytic.third_derivative_authority != numeric.third_derivative_authority
    assert np.all(
        np.abs(analytic.gradient - numeric.gradient)
        <= numeric.gradient_certificate + analytic.gradient_certificate + 1e-10
    )


def test_derivatives_refuse_a_non_converged_fit() -> None:
    family, layout, y, plan, lambdas, fit, config, session = _interior_case("gaussian", "fisher")
    with pytest.raises(LamlDerivativeError, match="converged"):
        laml_derivatives(
            family,
            layout,
            y,
            plan,
            lambdas=lambdas,
            fit=replace(fit, converged=False, convergence_reason="max_iterations"),
            dense_matrices=session.dense_matrices(layout),
        )


def test_derivatives_refuse_a_compact_historical_fit() -> None:
    family, layout, y, plan, lambdas, fit, _config, session = _interior_case("gaussian", "fisher")
    with pytest.raises(LamlDerivativeError, match="retained predictor rows"):
        laml_derivatives(
            family,
            layout,
            y,
            plan,
            lambdas=lambdas,
            fit=replace(fit, eta=None, theta=None),
            dense_matrices=session.dense_matrices(layout),
        )


def test_config_derivative_step_default_is_the_finite_difference_step() -> None:
    """``results`` cannot import ``smoothing.endpoint_direction`` (import cycle); pin the value."""
    assert DistributionalEFSConfig().derivative_step == DEFAULT_STEP


# --- Derivative-pass cost: the pre-perf assembly is the oracle ---------------


class _GammaNoDirection(GammaLS):
    """GammaLS on the finite-difference path (the retained Tweedie cell's authority)."""

    predictor_curvature_directional_derivative = None  # type: ignore[assignment]
    predictor_curvature_second_directional_derivative = None  # type: ignore[assignment]


@pytest.mark.parametrize("kind", ["gaussian", "gamma"])
def test_analytic_fourth_derivatives_replace_the_second_difference(kind) -> None:
    """The Hessian's fourth-derivative term from the family's second curvature direction.

    One stacked call of ``predictor_curvature_second_directional_derivative``
    replaces the ``1 + 4K + 4K(K-1)/2`` packed-curvature evaluations of the
    second difference, so a Hessian pass after its gradient pass evaluates
    none; the Hessian agrees with the differenced one within the two
    certificates.
    """
    from superglm.distributional.smoothing.derivatives import LamlDerivativeWorkspace

    family, layout, y, plan, lambdas, fit, config, session = _interior_case(kind, "observed")
    dense = session.dense_matrices(layout)
    workspace = LamlDerivativeWorkspace()
    common = dict(lambdas=lambdas, fit=fit, dense_matrices=dense)
    laml_derivatives(family, layout, y, plan, want_hessian=False, reuse=workspace, **common)
    analytic = laml_derivatives(family, layout, y, plan, reuse=workspace, **common)
    assert analytic.evaluations == 0

    class _Differenced(type(family)):
        predictor_curvature_second_directional_derivative = None  # type: ignore[assignment]

    differenced_family = (
        _Differenced(scale_floor=family.scale_floor) if kind == "gaussian" else _Differenced()
    )
    numeric = laml_derivatives(differenced_family, layout, y, plan, **common)
    k = fit.eta.shape[1]
    assert numeric.evaluations == 1 + 4 * k + 4 * k * (k - 1) // 2
    scale = np.max(np.abs(numeric.hessian))
    assert np.all(
        np.abs(analytic.hessian - numeric.hessian)
        <= numeric.hessian_certificate + analytic.hessian_certificate + 1e-10 * scale
    )
    assert np.max(analytic.hessian_certificate) < np.max(numeric.hessian_certificate)


def _legacy_case(kind: str, authority: str):
    family, layout, y, plan, lambdas, fit, config, session = _interior_case(kind, "observed")
    if authority == "finite-difference":
        family = _GammaNoDirection()
    return family, layout, y, plan, lambdas, fit, session.dense_matrices(layout)


@pytest.mark.parametrize(
    ("kind", "authority"),
    [("gaussian", "analytic"), ("gamma", "analytic"), ("gamma", "finite-difference")],
)
def test_derivatives_match_the_legacy_assembly(kind, authority) -> None:
    """The frozen pre-optimization assembly is the oracle for every value.

    Gradient and Hessian within the legacy certificate plus 1e-10 of the matrix scale, on
    the analytic-first fixtures and on the finite-difference-first path the Tweedie cell runs.
    """
    family, layout, y, plan, lambdas, fit, dense = _legacy_case(kind, authority)
    new = laml_derivatives(family, layout, y, plan, lambdas=lambdas, fit=fit, dense_matrices=dense)
    old = legacy_laml_derivatives(
        family, layout, y, plan, lambdas=lambdas, fit=fit, dense_matrices=dense
    )
    assert new.names == old.names
    gradient_scale = np.max(np.abs(old.gradient))
    assert np.all(
        np.abs(new.gradient - old.gradient) <= old.gradient_certificate + 1e-10 * gradient_scale
    )
    assert np.all(np.abs(new.fs_gradient - old.fs_gradient) <= 1e-12 * gradient_scale)
    hessian_scale = np.max(np.abs(old.hessian))
    assert np.all(
        np.abs(new.hessian - old.hessian) <= old.hessian_certificate + 1e-10 * hessian_scale
    )


# --- Derivative-pass cost: row-chunked assembly of every X' V_k X ------------


def _random_blocks(seed: int = 5, n: int = 5000, widths=(40, 31, 22), m: int = 7):
    rng = np.random.default_rng(seed)
    matrices = tuple(rng.normal(size=(n, w)) for w in widths)
    starts = np.cumsum((0, *widths))
    slices = tuple(slice(int(a), int(b)) for a, b in zip(starts[:-1], starts[1:], strict=True))
    channels = len(widths) * (len(widths) + 1) // 2
    packed = rng.normal(size=(n, m, channels))
    return matrices, slices, packed, int(starts[-1])


def _reference_cross(matrices, slices, packed_k, width, *, absolute):
    """``X' diag-blocks(packed_k) X`` in the global layout, one channel at a time (pure numpy)."""
    result = np.zeros((width, width))
    for channel, (left, right) in enumerate(packed_pairs(len(matrices))):
        a = np.abs(matrices[left]) if absolute else matrices[left]
        b = np.abs(matrices[right]) if absolute else matrices[right]
        block = a.T @ (packed_k[:, channel, None] * b)
        result[slices[left], slices[right]] += block
        if left != right:
            result[slices[right], slices[left]] += block.T
    return 0.5 * (result + result.T)


def test_cross_all_matches_the_per_component_assembly() -> None:
    """K = 3 blocks of widths (40, 31, 22), n = 5,000, m = 7 packed weight arrays: the
    row-chunked all-at-once assembly equals the per-component one to 1e-12 relative.
    (The absolute-valued form the plan also named went with the entrywise certificate.)"""
    matrices, slices, packed, width = _random_blocks()
    got = _cross_all(matrices, slices, packed, width, chunk=1024)
    assert got.shape == (packed.shape[1], width, width)
    for k in range(packed.shape[1]):
        want = _reference_cross(matrices, slices, packed[:, k, :], width, absolute=False)
        assert np.max(np.abs(got[k] - want)) <= 1e-12 * np.max(np.abs(want))
        assert np.array_equal(got[k], got[k].T)


# --- Derivative-pass cost: single-direction polarisation, upper-triangle Hessian --


def test_single_direction_polarisation_matches_the_two_direction_mixed_difference() -> None:
    """``D4[e_q, e_r] = (D4[e_q+e_r, e_q+e_r] - D4[e_q, e_q] - D4[e_r, e_r]) / 2``.

    On the Gaussian closed-form fixture the single-direction mixed second difference
    agrees with the two-direction polarisation of
    ``finite_difference_curvature_second_direction`` within the sum of the two
    certificates, and with the closed form within its own; the Hessian stencil costs
    ``1 + 4K + 4K(K-1)/2`` evaluations (13 at K = 2) instead of ``1 + 4K + 8K(K-1)/2``.
    """
    y, eta = _gaussian_rows()
    family, plan, links = _gaussian_plan(y)

    def rows(values):
        return _curvature_packed(family, y, values, links, plan)

    first, _certificates, stencils, evaluations = _first_derivatives(
        rows, eta, DEFAULT_STEP, analytic_first=None
    )
    second, second_certificate, more = _second_derivatives(rows, eta, DEFAULT_STEP, stencils)
    assert evaluations + more == 1 + 4 * 2 + 4 * 1
    a = np.zeros((len(y), 2))
    a[:, 0] = 1.0
    b = np.zeros((len(y), 2))
    b[:, 1] = 1.0
    two = finite_difference_curvature_second_direction(family, y, eta, a, b, links, plan)
    floor = 64 * np.finfo(float).eps * np.maximum(np.abs(two.values), 1.0)
    assert np.all(
        np.abs(second[(0, 1)] - two.values) <= second_certificate[(0, 1)] + two.certificate + floor
    )
    want = _closed_form_second(y, eta, 0, 1)
    scale = np.maximum(np.abs(want), 1.0)
    assert np.max(np.abs(second[(0, 1)] - want) / scale) < 1e-7
    assert np.all(
        np.abs(second[(0, 1)] - want)
        <= second_certificate[(0, 1)] + 64 * np.finfo(float).eps * scale
    )


def test_hessian_is_formed_on_the_upper_triangle_and_mirrored() -> None:
    """The Hessian and its certificate are mirrored from ``k <= ell`` (exactly symmetric,
    not symmetrised) at ``1 + 4K + 4K(K-1)/2`` evaluations, against the legacy full square
    at ``1 + 4K + 8K(K-1)/2`` within the two certificates on the finite-difference path."""
    family, layout, y, plan, lambdas, fit, dense = _legacy_case("gamma", "finite-difference")
    new = laml_derivatives(family, layout, y, plan, lambdas=lambdas, fit=fit, dense_matrices=dense)
    assert np.array_equal(new.hessian, new.hessian.T)
    assert np.array_equal(new.hessian_certificate, new.hessian_certificate.T)
    k = fit.eta.shape[1]
    assert new.evaluations == 1 + 4 * k + 4 * k * (k - 1) // 2
    old = legacy_laml_derivatives(
        family, layout, y, plan, lambdas=lambdas, fit=fit, dense_matrices=dense
    )
    assert old.evaluations == 1 + 4 * k + 8 * k * (k - 1) // 2
    scale = np.max(np.abs(old.hessian))
    assert np.all(
        np.abs(new.hessian - old.hessian)
        <= new.hessian_certificate + old.hessian_certificate + 1e-10 * scale
    )


# --- Derivative-pass cost: a scalar Hessian certificate ----------------------


def test_hessian_certificate_bounds_the_error_against_the_legacy_reference() -> None:
    """On the Gamma finite-difference path the certificate at steps 1e-3 and 1e-9 covers
    the deviation from the legacy Hessian at step 1e-4 entrywise; at the default step the
    Hessian stays trusted (certificate under a tenth of the smallest diagonal) and at
    1e-9 it does not, so the endgame keeps failing over to BFGS there."""
    family, layout, y, plan, lambdas, fit, dense = _legacy_case("gamma", "finite-difference")
    reference = legacy_laml_derivatives(
        family, layout, y, plan, lambdas=lambdas, fit=fit, dense_matrices=dense, step=1e-4
    )
    fraction = DistributionalEFSConfig().hessian_certificate_fraction
    for step, trusted in ((1e-3, True), (1e-9, False)):
        new = laml_derivatives(
            family, layout, y, plan, lambdas=lambdas, fit=fit, dense_matrices=dense, step=step
        )
        assert np.all(np.abs(new.hessian - reference.hessian) <= new.hessian_certificate), step
        bar = fraction * np.min(np.diag(new.hessian))
        assert bool(np.max(new.hessian_certificate) < bar) is trusted, step


def test_hessian_certificate_costs_no_absolute_assembly(monkeypatch) -> None:
    """The certificate is a norm bound from scalars: one row-chunked assembly per Hessian
    pass, for the values, and none of the design by absolute value."""
    from superglm.distributional.smoothing import derivatives as derivatives_module

    calls: list[bool] = []
    real = derivatives_module._cross_all

    def spy(*args, **kwargs):
        calls.append(bool(kwargs.get("absolute", False)))
        return real(*args, **kwargs)

    monkeypatch.setattr(derivatives_module, "_cross_all", spy)
    family, layout, y, plan, lambdas, fit, dense = _legacy_case("gamma", "finite-difference")
    laml_derivatives(family, layout, y, plan, lambdas=lambdas, fit=fit, dense_matrices=dense)
    assert calls == [False]


# --- Shared state across one fit's passes -------------------------------------


def _same_derivatives(left, right) -> bool:
    return all(
        (a is None and b is None) or np.array_equal(a, b)
        for a, b in (
            (getattr(left, name), getattr(right, name))
            for name in (
                "gradient",
                "gradient_certificate",
                "hessian",
                "hessian_certificate",
                "penalty_hessian",
            )
        )
    )


def test_pass_inputs_serve_their_own_fit_and_lambdas_alone(monkeypatch) -> None:
    """Owner: the endgame that formed them at an accepted fit. A pass at that fit and those
    lambdas reads them and its evidence too, with the bits each gives without them; at other
    lambdas the pass forms its own. Mutation: inputs read at other lambdas change the pass."""
    from superglm.distributional.smoothing import derivatives as derivatives_module
    from superglm.distributional.smoothing.evidence import _fresh_raw_evidence

    family, layout, y, plan, lambdas, fit, _config, session = _interior_case("gamma", "observed")
    common = dict(fit=fit, dense_matrices=session.dense_matrices(layout))
    inputs = laml_pass_inputs(layout, lambdas, fit)
    assert inputs is not None and not inputs.inverse.flags.writeable
    alone = laml_derivatives(family, layout, y, plan, lambdas=lambdas, **common)
    shared = laml_derivatives(family, layout, y, plan, lambdas=lambdas, inputs=inputs, **common)
    assert _same_derivatives(shared, alone)
    efs = DistributionalEFSConfig()
    with_inputs = _fresh_raw_evidence(layout, lambdas, fit, efs, inputs=inputs)
    without = _fresh_raw_evidence(layout, lambdas, fit, efs)
    assert with_inputs.maximum == without.maximum
    assert dict(with_inputs.update.raw_log_steps) == dict(without.update.raw_log_steps)
    other = {name: 4.0 * value for name, value in lambdas.items()}
    fresh = laml_derivatives(family, layout, y, plan, lambdas=other, **common)
    ignored = laml_derivatives(family, layout, y, plan, lambdas=other, inputs=inputs, **common)
    assert _same_derivatives(ignored, fresh)
    monkeypatch.setattr(derivatives_module.LamlPassInputs, "serves", lambda *args: True)
    misread = laml_derivatives(family, layout, y, plan, lambdas=other, inputs=inputs, **common)
    assert not _same_derivatives(misread, fresh)


def test_a_hessian_pass_reads_the_shape_terms_its_gradient_pass_formed(monkeypatch) -> None:
    """Work count: a Gamma fit's gradient and Hessian passes evaluate the rows' shape terms
    once between them, the Hessian pass reading the gradient pass's state; a Hessian pass
    without it (the mutation) evaluates them again, to the same bits."""
    from superglm.distributional.kernels import gamma as gamma_kernels
    from superglm.distributional.smoothing import derivatives as derivatives_module

    family, layout, y, plan, lambdas, fit, _config, session = _interior_case("gamma", "observed")
    # The compiled rows form no state: these passes take the natural route.
    monkeypatch.setattr(type(family), "predictor_third_rows", lambda *args: None)
    terms = gamma_kernels._gamma_curvature_terms
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return terms(*args, **kwargs)

    monkeypatch.setattr(gamma_kernels, "_gamma_curvature_terms", counted)
    common = dict(lambdas=lambdas, fit=fit, dense_matrices=session.dense_matrices(layout))
    shared = laml_derivatives(family, layout, y, plan, **common)
    assert len(calls) == 1
    second = derivatives_module._analytic_second_derivatives
    monkeypatch.setattr(
        derivatives_module,
        "_analytic_second_derivatives",
        lambda *args, state=None, **kwargs: second(*args, **kwargs),
    )
    calls.clear()
    alone = laml_derivatives(family, layout, y, plan, **common)
    assert len(calls) == 2
    assert _same_derivatives(shared, alone)


# --- Derivative-pass cost: the family's state once per pass, not once per axis --

_U = 2.0**-53


@pytest.mark.parametrize("blocked", [False, True], ids=["one block", "row blocks"])
@pytest.mark.parametrize("kind", ["gaussian", "gamma"])
def test_stacked_axis_directions_reproduce_the_per_axis_pass(kind, blocked, monkeypatch) -> None:
    """A family with ``stacked_curvature_directions`` takes the K axes in one call per row block.

    The same family without the flag takes one call per axis over all rows.
    Every row and direction runs the same arithmetic either way, so the
    gradient, Hessian and both certificates agree within ``8 u`` of their
    largest entry.
    """
    from superglm.distributional.kernels import _curvature_direction as curvature_kernels

    family, layout, y, plan, lambdas, fit, _config, session = _interior_case(kind, "observed")
    n, k = fit.eta.shape
    # Three blocks, the last one shorter, or the whole case in one block.
    chunk = n // 3 + 1 if blocked else curvature_kernels.STACKED_ROW_CHUNK
    assert blocked or n <= chunk
    monkeypatch.setattr(curvature_kernels, "STACKED_ROW_CHUNK", chunk)
    shapes: list[tuple[int, ...]] = []

    class _Counted(type(family)):
        def predictor_curvature_directional_derivative(self, y, eta, direction, links, plan):
            shapes.append(np.shape(direction))
            return super().predictor_curvature_directional_derivative(
                y, eta, direction, links, plan
            )

    class _PerAxis(_Counted):
        stacked_curvature_directions = False

    def make(cls):
        return cls(scale_floor=family.scale_floor) if kind == "gaussian" else cls()

    common = dict(lambdas=lambdas, fit=fit, dense_matrices=session.dense_matrices(layout))
    stacked = laml_derivatives(make(_Counted), layout, y, plan, **common)
    assert shapes == [(k, min(chunk, n - start), k) for start in range(0, n, chunk)]
    shapes.clear()
    per_axis = laml_derivatives(make(_PerAxis), layout, y, plan, **common)
    assert shapes == [(n, k)] * k
    for name in ("gradient", "gradient_certificate", "hessian", "hessian_certificate"):
        got, want = getattr(stacked, name), getattr(per_axis, name)
        assert np.all(np.abs(got - want) <= 8 * _U * np.max(np.abs(want))), name


def _stacked_family_cases():
    from superglm.distributional.families import (
        GeneralizedGammaLSS,
        GeneralizedParetoLSS,
        LogNormalLS,
        NegativeBinomialLS,
        TweedieLSS,
        TwoPieceLogNormalLSS,
        TwoPieceNormalLSS,
    )

    return {
        "gaussian": GaussianLS,
        "gamma": GammaLS,
        "log-normal (mean)": LogNormalLS,
        "log-normal (location)": lambda: LogNormalLS(parametrisation="location"),
        "negative binomial": NegativeBinomialLS,
        "tweedie": TweedieLSS,
        "generalized gamma (mean)": GeneralizedGammaLSS,
        "generalized gamma (location)": lambda: GeneralizedGammaLSS(parametrisation="location"),
        "generalized pareto": GeneralizedParetoLSS,
        "two-piece log-normal (mean)": TwoPieceLogNormalLSS,
        "two-piece log-normal (location)": lambda: TwoPieceLogNormalLSS(parametrisation="location"),
        "two-piece normal": TwoPieceNormalLSS,
    }


def _stacked_rows(family, n: int, rng):
    """A response and a predictor state inside the family's domain."""
    kind = type(family).__name__
    if kind in ("GaussianLS", "TwoPieceNormalLSS"):
        y = rng.normal(1.0, 1.0, n)
    elif kind == "NegativeBinomialLS":
        y = rng.poisson(2.0, n).astype(float)
    elif kind == "TweedieLSS":
        y = rng.gamma(2.0, 1.0, n) * (rng.uniform(size=n) < 0.6)
    else:
        y = np.exp(rng.normal(0.5, 0.6, n))
    eta = rng.normal(0.0, 0.3, (n, len(family.parameters)))
    if kind in ("GaussianLS", "TwoPieceNormalLSS"):
        eta[:, 0] += 1.0
    if kind == "GeneralizedGammaLSS":
        eta[:, 2] = rng.uniform(-0.1, 0.8, n)
    return y, eta


#: Families whose likelihood takes truncated and censored rows.
_BOUNDED_CASES = (
    "gamma",
    "gaussian",
    "generalized gamma (location)",
    "generalized gamma (mean)",
    "generalized pareto",
    "log-normal (location)",
    "log-normal (mean)",
)


def _bounded_observation(y, rng):
    """A fifth of the rows right-censored, some truncated below or above."""
    from superglm.distributional.family import bounded_observation
    from superglm.distributional.observation import ResponseBounds

    n = len(y)
    side = np.where(rng.uniform(size=n) < 0.2, 1, 0)
    lower = np.where(rng.uniform(size=n) < 0.3, y - 0.5 * np.abs(y) - 0.1, -np.inf)
    if np.all(y > 0.0):
        lower = np.where(np.isfinite(lower), np.maximum(lower, 0.0), lower)
    upper = np.where((rng.uniform(size=n) < 0.3) & (side == 0), y + np.abs(y) + 0.1, np.inf)
    return bounded_observation(ResponseBounds.from_arrays(lower, upper, side))


@pytest.mark.parametrize(
    ("name", "bounded"),
    [(name, False) for name in sorted(_stacked_family_cases())]
    + [(name, True) for name in _BOUNDED_CASES],
)
def test_stacked_curvature_directions_match_one_direction_at_a_time(name, bounded) -> None:
    """``(m, n, K)`` directions on one state evaluation equal ``m`` single calls.

    The K parameter axes the LAML pass asks for and three random directions,
    per family, on complete rows and, where the family takes them, on
    truncated and censored rows: within ``4 u`` of each direction's largest
    entry (values and, for NB2, its certificate).
    """
    from superglm.distributional.smoothing.endpoint_direction import (
        analytic_curvature_direction,
    )

    family = _stacked_family_cases()[name]()
    assert family.stacked_curvature_directions is True
    rng = np.random.default_rng(23)
    n = 400
    y, eta = _stacked_rows(family, n, rng)
    links = tuple(spec.default_link for spec in family.parameters)
    k = len(links)
    weights = resolve_likelihood_weights(None, n_observations=n, contract=WeightContract("prior"))
    observation = _bounded_observation(y, rng) if bounded else COMPLETE_OBSERVATION
    plan = family.bind_likelihood(y, weights, observation)
    directions = np.concatenate(
        [np.repeat(np.eye(k)[:, None, :], n, axis=1), rng.normal(size=(3, n, k))]
    )
    stacked, stacked_certificate = analytic_curvature_direction(
        family, y, eta, directions, links, plan
    )
    assert stacked.shape == (len(directions), n, k * (k + 1) // 2)
    for index, direction in enumerate(directions):
        single, certificate = analytic_curvature_direction(family, y, eta, direction, links, plan)
        assert np.all(np.abs(stacked[index] - single) <= 4 * _U * np.max(np.abs(single))), index
        if certificate is not None:
            assert np.all(
                np.abs(stacked_certificate[index] - certificate) <= 4 * _U * np.max(certificate)
            ), index


@pytest.mark.parametrize("bounded", [False, True], ids=["complete", "bounded"])
def test_generalized_pareto_natural_thirds_are_row_blocked(bounded, monkeypatch) -> None:
    """The Hessian pass's stacked natural thirds over row blocks equal one block over all rows.

    Each row's thirds use only that row, so blocks of 7 rows reproduce the
    single block within ``4 u`` of each pair's largest entry, values and
    certificate, on complete and on truncated and censored rows.
    """
    from superglm.distributional.families import GeneralizedParetoLSS
    from superglm.distributional.families import generalized_pareto as family_module
    from superglm.distributional.kernels import _curvature_direction as curvature_kernels
    from superglm.distributional.smoothing.derivatives import _analytic_second_derivatives
    from superglm.distributional.smoothing.endpoint_direction import DEFAULT_STEP

    family = GeneralizedParetoLSS()
    rng = np.random.default_rng(29)
    n = 40
    y, eta = _stacked_rows(family, n, rng)
    links = tuple(spec.default_link for spec in family.parameters)
    weights = resolve_likelihood_weights(None, n_observations=n, contract=WeightContract("prior"))
    observation = _bounded_observation(y, rng) if bounded else COMPLETE_OBSERVATION
    plan = family.bind_likelihood(y, weights, observation)
    shapes: list[tuple[int, ...]] = []
    original = family_module.scale_hessian_direction

    def counted(response, scale, shape, direction, multiplier):
        shapes.append(np.shape(direction))
        return original(response, scale, shape, direction, multiplier)

    monkeypatch.setattr(family_module, "scale_hessian_direction", counted)
    results = []
    for chunk in (n, 7):
        monkeypatch.setattr(curvature_kernels, "STACKED_ROW_CHUNK", chunk)
        shapes.clear()
        results.append(_analytic_second_derivatives(family, y, eta, links, plan, step=DEFAULT_STEP))
        assert shapes == [(2, min(chunk, n - start), 2) for start in range(0, n, chunk)]
    (whole_values, whole_certificate), (blocked_values, blocked_certificate) = results
    for pair, want in whole_values.items():
        assert np.all(np.abs(blocked_values[pair] - want) <= 4 * _U * np.max(np.abs(want))), pair
        bar = 4 * _U * np.max(whole_certificate[pair])
        assert np.all(np.abs(blocked_certificate[pair] - whole_certificate[pair]) <= bar), pair


# --- Binned layouts: every caller reads the rows from the layout's bin tables --

_LAML_RESULTS = ("gradient", "gradient_certificate", "hessian", "hessian_certificate")
# The group kinds each binned fixture holds.
_BINNED_KINDS = {
    "K2": {
        "DiscretizedTensorGroupMatrix",
        "DiscretizedSplineCategoricalGroupMatrix",
        "CategoricalGroupMatrix",
        "RandomEffectGroupMatrix",
        "DenseGroupMatrix",
    },
    "compressed": {
        "SupportCompressedSSPGroupMatrix",
        "SupportCompressedSplineCategoricalGroupMatrix",
        "CategoricalGroupMatrix",
        "DenseGroupMatrix",
    },
}
_BINNED_KINDS["K3"] = _BINNED_KINDS["K2"]
# Without a dense term the leverage reads its term-pair tables.
_BINNED_KINDS["K2-lookup"] = _BINNED_KINDS["K2"] - {"DenseGroupMatrix"}
_BINNED_KINDS["K3-lookup"] = _BINNED_KINDS["K2-lookup"]
_BINNED_KINDS["compressed-lookup"] = _BINNED_KINDS["compressed"] - {"DenseGroupMatrix"}


def _compressed_case(dense: bool = True):
    """An exact-mode fit on integer covariates, which compresses each spline to its supports."""
    from superglm.features import Categorical, Numeric
    from superglm.features.interaction import SplineCategorical

    n = 1500
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "a": rng.integers(18, 60, n).astype(float),
            "b": rng.integers(0, 12, n).astype(float),
            "d": rng.normal(size=n),
            "g": rng.choice(list("abc"), n),
            "h": rng.choice(list("pqrs"), n),
        }
    )
    y = (
        np.sin(frame["a"] / 9)
        + 0.2 * (frame["g"] == "b")
        + rng.normal(size=n) * np.exp(-0.5 + 0.05 * frame["b"])
    )
    predictors = [
        Predictor(
            "location",
            {
                "a": Spline(kind="cr", n_knots=6),
                "g": Categorical(base="a"),
                "h": Categorical(base="p"),
                **({"d": Numeric()} if dense else {}),
            },
            interaction_specs={"a:h": SplineCategorical("a", "h")},
        ),
        Predictor("scale", {"b": Spline(kind="cr", n_knots=5), "h": Categorical(base="p")}),
    ]
    return GaussianLS(), frame, y, predictors, False


@functools.cache
def _binned_case(case: str):
    """A binned fit: discretised, with a tensor, a categorical, a random effect, a level and a
    dense term (``K2``, ``K3``; ``-lookup``: no dense term), or exact mode on integer covariates
    (``compressed``)."""
    from superglm.distributional.families import GeneralizedGammaLSS
    from superglm.features import Categorical, Numeric, RandomEffect
    from superglm.features.interaction import SplineCategorical, TensorInteraction

    if case.startswith("compressed"):
        family, frame, y, predictors, discrete = _compressed_case(dense=case == "compressed")
        return _binned_fit(family, frame, y, predictors, discrete)
    k_parameters = int(case[1])
    n = 900
    rng = np.random.default_rng(61 + k_parameters)
    frame = pd.DataFrame(
        {
            "x": rng.uniform(-1, 1, n),
            "z": rng.uniform(-1, 1, n),
            "d": rng.normal(size=n),
            "g": rng.choice(list("abc"), n),
            "h": rng.choice(list("pq"), n),
            "r": rng.choice([f"l{i}" for i in range(12)], n),
        }
    )
    signal = np.sin(2 * frame["x"]) + 0.5 * frame["z"] * frame["x"] + 0.3 * (frame["g"] == "b")
    if k_parameters == 2:
        family = GaussianLS()
        y = signal + np.exp(-0.5 + 0.3 * frame["z"]) * rng.normal(size=n)
    else:
        family = GeneralizedGammaLSS()
        y = np.exp(0.4 * signal + 0.3 * rng.normal(size=n))
    names = [parameter.name for parameter in family.parameters]
    predictors = [
        Predictor(
            names[0],
            {
                "x": Spline(kind="cr", n_knots=6),
                "z": Spline(kind="cr", n_knots=5),
                "g": Categorical(base="a"),
                **({} if case.endswith("lookup") else {"d": Numeric()}),
                "r": RandomEffect(),
            },
            interaction_specs={"x:z": TensorInteraction("x", "z", n_knots=(4, 4))},
        ),
        Predictor(
            names[1],
            {"x": Spline(kind="cr", n_knots=5), "h": Categorical(base="p")},
            interaction_specs={"x:h": SplineCategorical("x", "h")},
        ),
    ]
    if k_parameters == 3:
        predictors.append(Predictor(names[2], {"z": Spline(kind="cr", n_knots=4)}))
    return _binned_fit(family, frame, y, predictors, True)


def _binned_fit(family, frame, y, predictors, discrete: bool):
    model = fit_dense_distributional(
        frame,
        np.asarray(y, dtype=np.float64),
        family=family,
        predictors=predictors,
        weight_contract=WeightContract("prior"),
        efs_config=DistributionalEFSConfig(max_iterations=4, outer="efs"),
        discrete=discrete,
        n_bins=24,
    )
    rows = model.fit_state.retained_rows
    plan = family.bind_likelihood(rows.response, rows.likelihood_weights, COMPLETE_OBSERVATION)
    options = dict(lambdas=dict(model.smoothing.lambdas), fit=model.smoothing.terminal_fit)
    return family, model.layout, rows.response, plan, options


def test_the_corrected_covariance_replay_builds_no_dense_design_on_a_binned_layout(
    monkeypatch,
) -> None:
    """The bin-table route reads its own rows, so the replay does not form the n x p design for it.

    An unchunked exact-mode fit on integer covariates is the route that formed it. The
    correction equals the one the dense matrices give, bit for bit. Mutation check:
    choosing the matrices by the chunk size alone builds the design once.
    """
    from superglm.distributional import posterior as posterior_module
    from superglm.distributional.solver.binned_rows import binned_layout

    family, frame, y, predictors, discrete = _compressed_case()
    model = fit_dense_distributional(
        frame,
        np.asarray(y, dtype=np.float64),
        family=family,
        predictors=predictors,
        weight_contract=WeightContract("prior"),
        efs_config=DistributionalEFSConfig(max_iterations=4, outer="efs"),
        discrete=discrete,
        n_bins=24,
    )
    assert binned_layout(model.layout)
    assert model.smoothing.terminal_fit.resolved_chunk_size is None
    dense_design = posterior_module.dense_predictor_matrices
    replay = posterior_module.laml_derivatives
    builds: list[bool] = []
    replays: list[bool] = []

    def counted_design(layout):
        builds.append(True)
        return dense_design(layout)

    def counted_replay(*args, **kwargs):
        replays.append(True)
        return replay(*args, **kwargs)

    monkeypatch.setattr(posterior_module, "dense_predictor_matrices", counted_design)
    monkeypatch.setattr(posterior_module, "laml_derivatives", counted_replay)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        corrected = posterior_module.posterior_covariance(model, kind="corrected")
    assert replays == [True] and not builds

    monkeypatch.setattr(posterior_module, "binned_layout", lambda layout: False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from_dense = posterior_module.posterior_covariance(model, kind="corrected")
    assert replays == [True, True] and builds == [True]
    assert not np.array_equal(corrected, model.covariance)
    np.testing.assert_array_equal(corrected, from_dense)


def _binned_family(family, authority: str):
    if authority == "analytic":
        return family
    differenced = type(
        "Differenced",
        (type(family),),
        {
            "predictor_curvature_directional_derivative": None,
            "predictor_curvature_second_directional_derivative": None,
        },
    )
    return differenced()


@pytest.mark.parametrize("authority", ["analytic", "finite-difference"])
@pytest.mark.parametrize(
    "case", ["K2", "K3", "K2-lookup", "K3-lookup", "compressed", "compressed-lookup"]
)
def test_binned_layout_derivatives_equal_the_dense_row_chunks(case, authority, monkeypatch) -> None:
    """The passes form no rows, so they sum the dense row chunks' terms in another order: the
    gradient, Hessian and both certificates agree within rounding of the problem's scale. The
    fixtures hold every binned group kind, and the differenced pass nonzero certificates. The
    passes run over several row chunks, so a chunk read from the wrong rows shows."""
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing import derivatives as derivatives_module
    from superglm.distributional.solver.binned_rows import binned_layout

    monkeypatch.setattr(derivatives_module, "_ROW_CHUNK", 97)
    family, layout, y, plan, options = _binned_case(case)
    family = _binned_family(family, authority)
    assert binned_layout(layout)
    kinds = {type(g).__name__ for state in layout.predictors for g in state.design.group_matrices}
    assert kinds >= _BINNED_KINDS[case]
    matrices = bounded_predictor_matrices(layout)
    binned = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    monkeypatch.setattr(derivatives_module, "binned_rows", lambda layout: None)
    dense = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    assert binned.third_derivative_authority == dense.third_derivative_authority
    assert bool(np.max(binned.hessian_certificate) > 1e-9) is (authority == "finite-difference")
    for name in (*_LAML_RESULTS, "fs_gradient", "penalty_hessian"):
        reference = getattr(dense, name)
        tolerance = 2.0**-53 * 64 * layout.n_coefficients * np.max(np.abs(reference), initial=1.0)
        np.testing.assert_allclose(
            getattr(binned, name), reference, rtol=0.0, atol=tolerance, err_msg=name
        )


@pytest.mark.parametrize("case", ["K2", "K3", "K2-lookup", "K3-lookup", "compressed-lookup"])
def test_a_hessian_pass_sweeps_each_term_pair_once_for_every_direction(case, monkeypatch) -> None:
    """Work count: ``X' V_k X`` for every direction ``k`` reads each term pair's index columns
    once, and the pass forms no group-route Gram. The route it replaces formed one Gram per
    direction, each sweeping every pair: ``m`` times the sweeps."""
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing import derivatives as derivatives_module
    from superglm.distributional.solver import binned_rows as rows_module

    family, layout, y, plan, options = _binned_case(case)
    sweeps, grams = [], []
    job_sweep, curvature = rows_module._cross_job, derivatives_module.grouped_curvature

    def sweep(heads, bounds, members, *args):
        # Each member row is one term pair's sweep, on its group's one table of row sums.
        sweeps.extend(members[:, 0])
        return job_sweep(heads, bounds, members, *args)

    def gram(*args, **kwargs):
        grams.append(args)
        return curvature(*args, **kwargs)

    monkeypatch.setattr(rows_module, "_cross_job", sweep)
    monkeypatch.setattr(derivatives_module, "grouped_curvature", gram)
    matrices = bounded_predictor_matrices(layout)
    result = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    terms = len(rows_module.binned_rows(layout)._flat_terms())
    assert len(result.names) > 1
    assert len(sweeps) == terms * (terms + 1) // 2
    assert grams == []


@pytest.mark.parametrize("authority", ["analytic", "finite-difference"])
def test_a_hessian_pass_keeps_its_bits_at_every_worker_count(authority, monkeypatch) -> None:
    """The pass's row chunks, directions, term pairs and gather blocks are tasks on the fit's
    crew; each writes its own output or joins its sum in a fixed order, so one worker and four
    give the same bits. The chunks and blocks are small enough that every section has tasks."""
    from superglm._group_matrix import _lookup_tables as lookup_tables
    from superglm._parallel import parallel_config
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing import derivatives as derivatives_module

    monkeypatch.setattr(derivatives_module, "_ROW_CHUNK", 97)
    monkeypatch.setattr(lookup_tables, "_GATHER_ROWS", 64)
    family, layout, y, plan, options = _binned_case("K3-lookup")
    family = _binned_family(family, authority)
    matrices = bounded_predictor_matrices(layout)
    results = []
    for workers in (1, 4):
        with parallel_config(n_jobs=workers):
            results.append(
                laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
            )
    for name in _LAML_RESULTS:
        np.testing.assert_array_equal(getattr(results[1], name), getattr(results[0], name), name)


@pytest.mark.parametrize("case", ["K2", "K2-lookup"])
def test_a_hessian_pass_gathers_its_predictor_directions_once(case, monkeypatch) -> None:
    """Work count: the cross-products' row weights and the fourth-derivative row loop read one
    gather of ``X_q beta_k`` for every predictor, row and direction; no row chunk forms them
    again. The route it replaces formed them for the weights and again in every chunk."""
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing import derivatives as derivatives_module
    from superglm.distributional.smoothing.derivatives import LamlDerivativeWorkspace
    from superglm.distributional.solver import binned_rows as rows_module

    monkeypatch.setattr(derivatives_module, "_ROW_CHUNK", 97)
    family, layout, y, plan, options = _binned_case(case)
    matrices = bounded_predictor_matrices(layout)
    workspace = LamlDerivativeWorkspace()
    common = dict(dense_matrices=matrices, reuse=workspace, **options)
    laml_derivatives(family, layout, y, plan, want_hessian=False, **common)
    gathers, chunks = [], []
    direction_rows, products = (
        rows_module.BinnedRows.direction_rows,
        rows_module.RowProducts.__call__,
    )

    def gather(self, coefficients, slices):
        gathers.append(coefficients.shape)
        return direction_rows(self, coefficients, slices)

    def chunk(self, rows):
        chunks.append(rows)
        return products(self, rows)

    monkeypatch.setattr(rows_module.BinnedRows, "direction_rows", gather)
    monkeypatch.setattr(rows_module.RowProducts, "__call__", chunk)
    result = laml_derivatives(family, layout, y, plan, **common)
    assert not np.any(workspace._pass.certificate_leverage)  # analytic: no |X beta| contraction
    assert gathers == [(layout.n_coefficients, len(result.names))]
    assert chunks == []


def test_a_custom_familys_derivatives_run_on_the_calling_thread(monkeypatch) -> None:
    """A family from outside the package never promised thread-safe callbacks, so its third
    and fourth derivatives run on the calling thread while the crew gathers the leverages and
    cross-products. Every section here runs on another thread, so a callback the crew took
    shows. Mutation check: running the family as one more job of the section fails."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing import derivatives as derivatives_module

    def elsewhere(fn, items, item_bytes, **kwargs):
        with ThreadPoolExecutor(1) as pool:
            return list(pool.map(fn, items))

    threads: list[int] = []

    class Recording(GaussianLS):
        def predictor_curvature_directional_derivative(self, *args, **kwargs):
            threads.append(threading.get_ident())
            return super().predictor_curvature_directional_derivative(*args, **kwargs)

        def predictor_curvature_second_directional_derivative(self, *args, **kwargs):
            threads.append(threading.get_ident())
            return super().predictor_curvature_second_directional_derivative(*args, **kwargs)

    _, layout, y, plan, options = _binned_case("K2-lookup")
    matrices = bounded_predictor_matrices(layout)
    monkeypatch.setattr(derivatives_module, "pooled_for", elsewhere)
    laml_derivatives(Recording(), layout, y, plan, dense_matrices=matrices, **options)
    assert len(threads) >= 2
    assert set(threads) == {threading.get_ident()}


@pytest.mark.pins_behaviour
def test_a_built_in_familys_row_blocks_run_on_lanes_of_the_crew_at_one_level(monkeypatch) -> None:
    """Pins that a built-in family's uncompiled third and fourth derivatives run in row blocks on
    lanes that are items of the leverage and cross-product sections, each block at one parallelism
    level: its kernels run their row blocks on the lane's thread rather than start helpers of their
    own. The first two blocks wait for each other, so a dispatcher that runs the lanes one after
    another fails here rather than passing on its bookkeeping.
    Mutation check: on the base the family's evaluation was one item, its kernels at the
    section's four workers."""
    import threading

    from superglm._parallel import parallel_config, section_threads
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.kernels import _curvature_direction as curvature_kernels
    from superglm.distributional.smoothing import derivatives as derivatives_module

    monkeypatch.setattr(curvature_kernels, "STACKED_ROW_CHUNK", 97)
    family, layout, y, plan, options = _binned_case("K3-lookup")
    monkeypatch.setattr(type(family), "predictor_third_rows", lambda *args: None, raising=False)
    widths: list[int] = []
    first, second = (
        derivatives_module.analytic_curvature_direction,
        derivatives_module.analytic_curvature_second_direction,
    )

    together, entered, entering = threading.Barrier(2), [0], threading.Lock()

    def first_block(*args, **kwargs):
        widths.append(section_threads())
        with entering:
            entered[0] += 1
            waits = entered[0] <= 2
        if waits:
            together.wait(timeout=20)
        return first(*args, **kwargs)

    def second_block(*args, **kwargs):
        widths.append(section_threads())
        return second(*args, **kwargs)

    pooled_for, sections = derivatives_module.pooled_for, []

    def counted(fn, items, *args, **kwargs):
        sections.append([getattr(item, "func", None) for item in items])
        return pooled_for(fn, items, *args, **kwargs)

    monkeypatch.setattr(derivatives_module, "analytic_curvature_direction", first_block)
    monkeypatch.setattr(derivatives_module, "analytic_curvature_second_direction", second_block)
    monkeypatch.setattr(derivatives_module, "pooled_for", counted)
    matrices = bounded_predictor_matrices(layout)
    with parallel_config(n_jobs=4):
        laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    blocks = len(range(0, len(y), 97))
    assert blocks == 10
    assert widths == [1] * (2 * blocks)
    lanes = [section.count(derivatives_module._at_one_level) for section in sections]
    assert sorted(count for count in lanes if count) == [derivatives_module._FAMILY_LANES] * 2


@pytest.mark.pins_behaviour
def test_one_block_beside_jobs_keeps_its_kernels_row_parallelism() -> None:
    """Pins that a family whose rows fit one block evaluates it at the section's width, beside
    the leverage and cross-product jobs: its kernels keep their own row blocks, as they had
    when the evaluation was one item of the section."""
    from superglm._parallel import parallel_config, section_threads
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing import derivatives as derivatives_module

    family, layout, y, plan, options = _binned_case("K3-lookup")
    widths: list[int] = []
    first, second = (
        derivatives_module.analytic_curvature_direction,
        derivatives_module.analytic_curvature_second_direction,
    )

    def first_block(*args, **kwargs):
        widths.append(section_threads())
        return first(*args, **kwargs)

    def second_block(*args, **kwargs):
        widths.append(section_threads())
        return second(*args, **kwargs)

    matrices = bounded_predictor_matrices(layout)
    with pytest.MonkeyPatch.context() as patch, parallel_config(n_jobs=4):
        patch.setattr(type(family), "predictor_third_rows", lambda *args: None, raising=False)
        patch.setattr(derivatives_module, "analytic_curvature_direction", first_block)
        patch.setattr(derivatives_module, "analytic_curvature_second_direction", second_block)
        laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    assert widths == [4, 4]


def test_a_foreign_links_row_blocks_stay_on_the_calling_thread() -> None:
    """A built-in family's row blocks run on the crew only under the package's own links: a
    link class from outside never promised to be safe on a helper thread, so its blocks run
    on the calling thread, in order, as a foreign family's do.
    Mutation check: without the link test the lanes take these blocks on crew threads."""
    import threading
    import time

    from superglm._parallel import parallel_config
    from superglm.distributional.smoothing import derivatives as derivatives_module
    from superglm.links import IdentityLink, LogLink

    class Foreign(IdentityLink):
        pass

    def blocks_under(links) -> tuple[object, list[int], list[int]]:
        order: list[int] = []
        threads: list[int] = []

        def block(index: int) -> None:
            time.sleep(0.01)
            order.append(index)
            threads.append(threading.get_ident())

        work = derivatives_module._row_work(8, block, lambda: "joined", 1)
        with parallel_config(n_jobs=4):
            value = derivatives_module._beside(
                GaussianLS(), work, derivatives_module._Section([]), links
            )
        return value, order, threads

    value, order, threads = blocks_under((IdentityLink(), Foreign()))
    assert value == "joined"
    assert order == list(range(8))
    assert set(threads) == {threading.get_ident()}
    value, order, threads = blocks_under((IdentityLink(), LogLink()))
    assert value == "joined"
    assert sorted(order) == list(range(8))
    assert len(set(threads)) > 1


def test_a_section_without_jobs_leaves_the_row_blocks_to_the_lanes() -> None:
    """A section with no jobs never loads the kernels it names, and the pool runs items alone
    while a declared kernel is not loaded, so a jobless section declares none: the dense
    route's leverage terms have no gather jobs. The first two blocks wait for each other,
    so the blocks complete only where two lanes run at once.
    Mutation check: declare the section's kernels whether or not it has jobs."""
    import threading

    from superglm._parallel import parallel_config
    from superglm.distributional.smoothing import derivatives as derivatives_module
    from superglm.links import IdentityLink, LogLink

    together = threading.Barrier(2)
    threads: list[int] = []

    def block(index: int) -> None:
        if index < 2:
            together.wait(timeout=5)
        threads.append(threading.get_ident())

    never_loaded = SimpleNamespace(signatures=[])
    work = derivatives_module._row_work(8, block, lambda: "joined", 1)
    section = derivatives_module._Section([], 1 << 12, (never_loaded,))
    with parallel_config(n_jobs=4):
        value = derivatives_module._beside(GaussianLS(), work, section, (IdentityLink(), LogLink()))
    assert value == "joined"
    assert len(threads) == 8 and len(set(threads)) > 1


@pytest.mark.pins_behaviour
def test_a_refusal_at_the_stacking_flag_sends_the_pass_to_differences() -> None:
    """Pins that a refusal a family raises where the pass asks how it takes its axes sends the
    gradient pass to finite differences, as one raised inside its evaluation does."""
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing.endpoint_direction import FINITE_DIFFERENCE_AUTHORITY

    class Refusing(GaussianLS):
        @property
        def stacked_curvature_directions(self):
            raise ValueError("refused")

    _, layout, y, plan, options = _binned_case("K2-lookup")
    matrices = bounded_predictor_matrices(layout)
    result = laml_derivatives(
        Refusing(), layout, y, plan, dense_matrices=matrices, **{**options, "want_hessian": False}
    )
    assert result.third_derivative_authority == FINITE_DIFFERENCE_AUTHORITY


def test_the_absolute_contraction_holds_a_window_of_spans(monkeypatch) -> None:
    """The certificate contraction's row products and held sums stay within the pass's
    allowance: with the allowance at one direction's doubles a span is one row chunk and the
    crew takes the spans a window at a time, to the same bits.
    Mutation check: one section over every span holds every chunk's sum until the pass ends."""
    from superglm._parallel import parallel_config
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing import derivatives as derivatives_module

    monkeypatch.setattr(derivatives_module, "_ROW_CHUNK", 97)
    family, layout, y, plan, options = _binned_case("K3-lookup")
    family = _binned_family(family, "finite-difference")
    matrices = bounded_predictor_matrices(layout)
    with parallel_config(n_jobs=4):
        whole = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    pooled_for, spans, starts = derivatives_module.pooled_for, [], set()

    def counted(fn, items, *args, **kwargs):
        if getattr(fn, "__name__", "") == "contract":
            spans.append(len(items))
            starts.update(start for _, start in items)
        return pooled_for(fn, items, *args, **kwargs)

    monkeypatch.setattr(derivatives_module, "pooled_for", counted)
    monkeypatch.setattr(derivatives_module, "_HELD_ADDEND_BYTES", 8)
    with parallel_config(n_jobs=4):
        windowed = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    assert starts == set(range(0, len(y), 97))
    assert max(spans) <= 8 < sum(spans)
    for name in ("gradient", "hessian", "gradient_certificate", "hessian_certificate"):
        assert getattr(windowed, name).tobytes() == getattr(whole, name).tobytes()


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("authority", ["analytic", "finite-difference"])
def test_the_passes_row_blocks_keep_their_bits_at_every_worker_count(
    authority, monkeypatch
) -> None:
    """Pins that the passes' bits depend neither on the workers nor on the row blocks whose
    rows are independent: the family's blocks (97 rows) and the passes' row
    contractions (61 rows, a ragged last block) give the bits one block of every row gives,
    at one worker and four, with the absolute contractions' row chunks (97 rows, the
    partition of their sums) on the crew too. The differenced pass has nonzero
    certificates, so their contractions run."""
    from superglm._parallel import parallel_config
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.kernels import _curvature_direction as curvature_kernels
    from superglm.distributional.smoothing import derivatives as derivatives_module

    monkeypatch.setattr(derivatives_module, "_ROW_CHUNK", 97)
    family, layout, y, plan, options = _binned_case("K3-lookup")
    family = _binned_family(family, authority)
    matrices = bounded_predictor_matrices(layout)
    with parallel_config(n_jobs=1):
        whole = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    monkeypatch.setattr(curvature_kernels, "STACKED_ROW_CHUNK", 97)
    monkeypatch.setattr(derivatives_module, "_CONTRACTION_ROWS", 61, raising=False)
    assert len(y) % 61 and len(y) > 61
    for workers in (1, 4):
        with parallel_config(n_jobs=workers):
            blocked = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
        for name in (*_LAML_RESULTS, "fs_gradient", "penalty_hessian"):
            np.testing.assert_array_equal(getattr(blocked, name), getattr(whole, name), name)
    assert bool(np.max(whole.hessian_certificate) > 1e-9) is (authority == "finite-difference")


class _UncaughtError(RuntimeError):
    """An error no derivative pass catches."""


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("order", ["refusal first", "error first"])
@pytest.mark.parametrize("which", ["first", "second"])
def test_the_first_failing_row_block_in_row_order_decides_the_family_derivatives(
    which, order, monkeypatch
) -> None:
    """Pins the fallback contract of the family's row blocks on the crew: the evaluation is
    decided as the loop over the blocks in row order would decide it, whichever lane ran which
    block. A refused block (a ``ValueError`` here) sends the pass to differences (``None``);
    any other error propagates; the first of them in row order decides, at one worker or four."""
    from superglm._parallel import parallel_config
    from superglm.distributional.families import GeneralizedGammaLSS
    from superglm.distributional.kernels import _curvature_direction as curvature_kernels
    from superglm.distributional.smoothing import derivatives as derivatives_module

    family = GeneralizedGammaLSS()
    monkeypatch.setattr(type(family), "predictor_third_rows", lambda *args: None, raising=False)
    y, eta = _stacked_rows(family, 400, np.random.default_rng(7))
    links = tuple(spec.default_link for spec in family.parameters)
    weights = resolve_likelihood_weights(None, n_observations=400, contract=WeightContract("prior"))
    plan = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
    monkeypatch.setattr(curvature_kernels, "STACKED_ROW_CHUNK", 50)
    refused, raised = (2, 5) if order == "refusal first" else (5, 2)
    name = (
        "analytic_curvature_direction"
        if which == "first"
        else "analytic_curvature_second_direction"
    )
    original = getattr(derivatives_module, name)

    def failing(family, y_rows, eta_rows, *args, **kwargs):
        block = (eta_rows.ctypes.data - eta.ctypes.data) // eta.strides[0] // 50
        if block == refused:
            raise ValueError("a refused block")
        if block == raised:
            raise _UncaughtError("an error no pass catches")
        return original(family, y_rows, eta_rows, *args, **kwargs)

    monkeypatch.setattr(derivatives_module, name, failing)

    def evaluate():
        if which == "first":
            return derivatives_module._analytic_first_derivative(
                family, y, eta, links, plan, 400, 3
            )
        return derivatives_module._analytic_second_derivatives(
            family, y, eta, links, plan, step=DEFAULT_STEP
        )

    for workers in (1, 4):
        with parallel_config(n_jobs=workers):
            if order == "refusal first":
                assert evaluate() is None
            else:
                with pytest.raises(_UncaughtError):
                    evaluate()


def test_the_hessian_pass_holds_a_window_of_chunk_addends(monkeypatch) -> None:
    """The crew's row chunks wait for the in-order reduction a window at a time, so the
    addends held stay bounded however many chunks there are, and the windows change no bit.
    Mutation check: one section over every chunk holds all ten."""
    from superglm._parallel import parallel_config
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing import derivatives as derivatives_module

    monkeypatch.setattr(derivatives_module, "_ROW_CHUNK", 97)
    family, layout, y, plan, options = _binned_case("K2-lookup")
    family = _binned_family(family, "finite-difference")
    matrices = bounded_predictor_matrices(layout)
    pooled_for, sections = derivatives_module.pooled_for, []

    def counted(fn, items, *args, **kwargs):
        if fn.__name__ == "chunk_task":
            sections.append(len(items))
        return pooled_for(fn, items, *args, **kwargs)

    monkeypatch.setattr(derivatives_module, "pooled_for", counted)
    with parallel_config(n_jobs=2):
        whole = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
        assert sections == [len(range(0, len(y), 97))] == [10]
        sections.clear()
        monkeypatch.setattr(derivatives_module, "_HELD_ADDEND_BYTES", 0)
        windowed = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    assert sections == [4, 4, 2]
    for name in _LAML_RESULTS:
        np.testing.assert_array_equal(getattr(windowed, name), getattr(whole, name), name)


def test_the_rows_of_the_second_contractions_are_their_formulas(monkeypatch) -> None:
    """Each row's ``<D2_qr, G>_w``, ``<C2_qr, |G|>_w`` and ``tr(G) <C1_q, w>``, and the drift's sum,
    in blocks of 61 rows, against the formulas over every row; and the Hessian's certificate
    grows by the first derivatives' part. Mutation checks: a block or a pair's rows from
    elsewhere, and either certificate term left out."""
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing import derivatives as derivatives_module
    from superglm.distributional.smoothing.derivatives import LamlDerivativeWorkspace

    monkeypatch.setattr(derivatives_module, "_CONTRACTION_ROWS", 61)
    family, layout, y, plan, options = _binned_case("K3-lookup")
    family = _binned_family(family, "finite-difference")
    matrices = bounded_predictor_matrices(layout)
    workspace = LamlDerivativeWorkspace()
    common = dict(dense_matrices=matrices, reuse=workspace, **options)
    laml_derivatives(family, layout, y, plan, want_hessian=False, **common)
    p = workspace._pass
    second, error, _ = _second_derivatives(p.rows, p.eta, p.step, p.stencils)
    contractions = derivatives_module._second_contractions
    values, errors, norms, drift = contractions(p, second, error)
    weighted = p.leverages * p.weights
    trace = sum(p.leverages[:, channel] for channel, (q, r) in enumerate(packed_pairs(3)) if q == r)
    for at, pair in enumerate(packed_pairs(3)):
        np.testing.assert_array_equal(values[at], np.sum(weighted * second[pair], axis=1))
        expected = np.sum(np.abs(weighted) * error[pair], axis=1)
        np.testing.assert_array_equal(errors[at], expected)
    for q in range(3):
        expected = (p.first_certificate[q] @ p.weights) * trace
        np.testing.assert_allclose(norms[q], expected, rtol=1e-13)
    size = np.sqrt(sum(first * first for first in p.first))
    expected = np.sum(np.sqrt(trace)[:, None] * np.abs(weighted) * size)
    assert drift == pytest.approx(expected, rel=1e-12) and drift > 0.0

    whole = laml_derivatives(family, layout, y, plan, **common).hessian_certificate
    parts = ((values, errors, norms, 0.0), (values, errors, None, drift))
    for part in parts:
        monkeypatch.setattr(derivatives_module, "_second_contractions", lambda *_, part=part: part)
        less = laml_derivatives(family, layout, y, plan, **common).hessian_certificate
        assert np.all(less <= whole) and np.any(less < whole)


def test_a_gradient_pass_keeps_only_what_a_hessian_pass_reads_of_the_rows() -> None:
    """Of arrays as long as the rows, a closed form's gradient-only pass keeps the third
    derivatives, the leverages and the two's contraction, a contiguous run for each predictor.
    Mutation check: the weighted leverages, which a block of rows forms for itself."""
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing.derivatives import LamlDerivativeWorkspace

    family, layout, y, plan, options = _binned_case("K3-lookup")
    workspace = LamlDerivativeWorkspace()
    matrices = bounded_predictor_matrices(layout)
    common = dict(dense_matrices=matrices, reuse=workspace, **options)
    laml_derivatives(family, layout, y, plan, want_hessian=False, **common)
    held = {
        name
        for name, value in vars(workspace._pass).items()
        for array in (value if isinstance(value, list) else [value])
        if isinstance(array, np.ndarray) and len(y) in array.shape and any(array.strides)
    }
    kept = {"eta", "y", "first", "stacked_first", "leverages", "first_leverage"}
    assert {"first", "leverages", "first_leverage"} <= held <= kept
    assert all(column.flags.c_contiguous for column in workspace._pass.first_leverage.T)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("declined", ["cross_jobs", "direction_rows"])
def test_declined_cross_products_are_one_gram_for_each_direction(declined, monkeypatch) -> None:
    """Pins the group route: where the reader declines its jobs, or the rows of its directions,
    each direction's crossproduct is its own Gram, the one the jobs give within rounding."""
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing.derivatives import (
        LamlDerivativeWorkspace,
        _binned_crosses,
    )
    from superglm.distributional.solver.binned_rows import BinnedRows

    family, layout, y, plan, options = _binned_case("K2-lookup")
    workspace = LamlDerivativeWorkspace()
    matrices = bounded_predictor_matrices(layout)
    laml_derivatives(
        family, layout, y, plan, want_hessian=False, reuse=workspace, dense_matrices=matrices,
        **options,
    )  # fmt: skip
    p = workspace._pass
    inputs = (layout, p.tables, p.first, p.coefficient_directions, p.slices)
    swept, kept, _ = _binned_crosses(*inputs)
    monkeypatch.setattr(BinnedRows, declined, lambda self, *args: None)
    grams, rows, _ = _binned_crosses(*inputs)
    assert kept is not None and (rows is None) is (declined == "direction_rows")
    assert len(grams) > 1
    np.testing.assert_allclose(grams, swept, rtol=0.0, atol=1e-10 * np.max(np.abs(swept)))


@pytest.mark.pins_behaviour
def test_a_row_weight_that_overflows_is_refused_without_a_warning() -> None:
    """Pins the refusal the search falls back on: where a row weight of the crossproduct
    overflows, the pass raises its own error, and NumPy warns of nothing on the way."""
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing.derivatives import (
        LamlDerivativeWorkspace,
        _binned_crosses,
    )

    family, layout, y, plan, options = _binned_case("K2-lookup")
    workspace = LamlDerivativeWorkspace()
    matrices = bounded_predictor_matrices(layout)
    laml_derivatives(
        family, layout, y, plan, want_hessian=False, reuse=workspace, dense_matrices=matrices,
        **options,
    )  # fmt: skip
    p = workspace._pass
    first = [np.array(derivative) for derivative in p.first]
    first[0][-1] = np.finfo(np.float64).max
    directions = np.full_like(p.coefficient_directions, 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(LamlDerivativeError, match="row weight"):
            _binned_crosses(layout, p.tables, first, directions, p.slices)


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("k_parameters", [1, 2, 3])
def test_direction_forms_sum_every_row_and_pair(k_parameters, absolute) -> None:
    """``sum_{q, s} sum_r eta[q, r]' w[qs, r] eta[s, r]``, the Hessian's fourth-derivative sum,
    over rows past two blocks with a ragged last one, read from an array that starts at the
    range's first row or before it; a pair whose weights are all zero adds nothing.
    Mutation checks: a block left out, a pair's weights read from another's, a sign kept
    where the sizes are summed."""
    from superglm._group_matrix._lookup_tables import CROSS_BLOCK_ROWS, _add_direction_forms

    rng = np.random.default_rng(17 + k_parameters)
    n, sets, start = 2 * CROSS_BLOCK_ROWS + 90, 3, 40
    pairs = packed_pairs(k_parameters)
    eta = rng.normal(size=(k_parameters, n, sets))
    weights = rng.normal(size=(len(pairs), n))
    weights[-1] = 0.0 if len(pairs) > 1 else weights[-1]
    read = np.abs(eta) if absolute else eta
    expected = np.zeros((sets, sets))
    for q in range(k_parameters):
        for s in range(k_parameters):
            pair = pairs.index((min(q, s), max(q, s)))
            scaled = read[q, start:] * weights[pair, start:, None]
            expected += scaled.T @ read[s, start:]
    sizes = np.abs(weights).sum(axis=0)[:, None, None]
    scale = np.max(np.sum(sizes * np.abs(eta[0][:, :, None] * eta[0][:, None, :]), axis=0))
    for base in (0, start):
        out = np.zeros((sets, sets))
        rows = eta[:, base:].copy()
        _add_direction_forms(start, n, rows, base, weights, absolute, out)
        np.testing.assert_allclose(out, expected, rtol=0.0, atol=4 * n * 2.0**-53 * scale)


def test_a_familys_lanes_each_get_a_thread() -> None:
    """A lane runs far longer than waking a thread takes, so a pass wakes a thread for each:
    four lanes that wait for one another end. Half as many helpers as items, the rule for
    short tasks, leaves the fourth lane behind the other three."""
    import threading

    from superglm._parallel import fit_pool, parallel_config
    from superglm.distributional.smoothing.derivatives import _NO_SECTION, _beside, _RowWork

    together = threading.Barrier(4)
    work = _RowWork([lambda: together.wait(timeout=10)] * 4, 1, lambda: "joined")
    with parallel_config(n_jobs=4), fit_pool():
        assert _beside(GaussianLS(), work, _NO_SECTION) == "joined"


def test_only_the_dense_route_reads_the_callers_matrix_values() -> None:
    """A binned layout's passes read its own tables, so a non-finite value in a supplied matrix
    the pass never reads leaves their bits as they are; the dense route reads that matrix and
    refuses it. Same input for both routes."""
    from unittest import mock

    from superglm.distributional.smoothing import derivatives as derivatives_module
    from superglm.distributional.solver.assembly import dense_predictor_matrices

    family, layout, y, plan, options = _binned_case("K2-lookup")
    clean = dense_predictor_matrices(layout)
    poisoned = [np.array(clean[0], copy=True), *clean[1:]]
    poisoned[0][0, 0] = np.nan
    reference = laml_derivatives(family, layout, y, plan, dense_matrices=clean, **options)
    binned = laml_derivatives(family, layout, y, plan, dense_matrices=poisoned, **options)
    for name in _LAML_RESULTS:
        np.testing.assert_array_equal(getattr(binned, name), getattr(reference, name), name)
    with (
        mock.patch.object(derivatives_module, "binned_rows", lambda layout: None),
        pytest.raises(ValueError, match="dense matrix for predictor"),
    ):
        laml_derivatives(family, layout, y, plan, dense_matrices=poisoned, **options)


def test_direction_sets_of_one_agree_with_one_set(monkeypatch) -> None:
    """The Hessian's cross-products sweep the directions in sets that keep their predictor
    directions within a quarter of ``max_memory``. Sets of one direction give the Hessian one set gives,
    within rounding of the problem's scale: each set's products are their own GEMMs."""
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing import derivatives as derivatives_module
    from superglm.distributional.solver import binned_rows as rows_module

    family, layout, y, plan, options = _binned_case("K2-lookup")
    matrices = bounded_predictor_matrices(layout)
    whole = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    sets = []
    cross_jobs = rows_module.BinnedRows.cross_jobs

    def counted(self, first, eta, *args):
        sets.append(eta.shape[2])
        return cross_jobs(self, first, eta, *args)

    n_observations = layout.predictors[0].design.n
    per_direction = 8 * n_observations * 2
    monkeypatch.setattr(rows_module.BinnedRows, "cross_jobs", counted)
    monkeypatch.setattr(derivatives_module, "resolve_max_memory", lambda: 4 * per_direction)
    split = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    # At this memory cap the Hessian pass holds one matrix at a time and reforms later ones beside it.
    count = len(whole.names)
    assert sets == [1] * (count * (count + 1) // 2)
    for name in _LAML_RESULTS:
        reference = getattr(whole, name)
        tolerance = 2.0**-53 * 64 * layout.n_coefficients * np.max(np.abs(reference), initial=1.0)
        np.testing.assert_allclose(
            getattr(split, name), reference, rtol=0.0, atol=tolerance, err_msg=name
        )


@pytest.mark.parametrize("binned", [False, True])
@pytest.mark.parametrize("authority", ["analytic", "finite-difference"])
@pytest.mark.parametrize("case", ["K2", "K3"])
def test_a_hessian_pass_in_runs_equals_the_one_that_holds_every_matrix(
    case, authority, binned, monkeypatch
) -> None:
    """Verify that streaming LAML Hessian passes match holding every direction matrix in memory.

    If this failed, fits exceeding the memory allowance would return different Hessians or error
    certificates than unconstrained fits, or silently bypass the streaming route (mutation checks:
    pairing a run only with itself, or omitting a later matrix's penalty).
    """
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing import derivatives as derivatives_module

    family, layout, y, plan, options = _binned_case(case)
    family = _binned_family(family, authority)
    matrices = bounded_predictor_matrices(layout)
    monkeypatch.setattr(derivatives_module, "_ROW_CHUNK", 97)
    if not binned:
        monkeypatch.setattr(derivatives_module, "binned_rows", lambda layout: None)
    name, at = ("_binned_crosses", 3) if binned else ("_cross_all", 2)
    real, formed = getattr(derivatives_module, name), []

    def counted(*args):
        formed.append(args[at].shape[1])
        return real(*args)

    monkeypatch.setattr(derivatives_module, name, counted)
    whole = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    count = len(whole.names) + len(set(layout.held) - set(layout.held_scales))
    passes = 1 if binned else len(range(0, len(y), 97))
    assert sum(formed) == passes * count
    formed.clear()
    room = 3 * 8 * layout.n_coefficients**2
    monkeypatch.setattr(derivatives_module, "resolve_max_memory", lambda: 4 * room)
    monkeypatch.setattr(derivatives_module, "_PRODUCT_BYTES", 1 << 12, raising=False)
    runs = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    assert sum(formed) == passes * (count + sum(range(count - 2, 0, -2)))
    tolerance = 2.0**-53 * 64 * layout.n_coefficients * np.max(np.abs(whole.hessian), initial=1.0)
    for name in ("hessian", "hessian_certificate"):
        np.testing.assert_allclose(
            getattr(runs, name), getattr(whole, name), rtol=0.0, atol=tolerance, err_msg=name
        )


@pytest.mark.parametrize("binned", [False, True])
def test_a_wide_hessian_pass_holds_one_matrix_for_each_direction(binned, monkeypatch) -> None:
    """Verify that a wide LAML Hessian pass holds at most one direction stack and respects ``max_memory``.

    Guards against regression where wide ``SuperLSS`` fits allocated six or more ``(M, P, P)``
    stacks at once and exhausted memory under ``outer="efs+newton"`` (#1092).
    """
    import tracemalloc

    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing import derivatives as derivatives_module

    rng = np.random.default_rng(3)
    frame = pd.DataFrame({f"x{j}": rng.uniform(size=700) for j in range(12)})
    curves = {name: Spline(kind="cr", k=9, select=True) for name in frame}
    y = np.sin(4 * frame["x0"]) + 0.4 * rng.normal(size=700)
    family, layout, y, plan, options = _binned_fit(
        GaussianLS(), frame, y, [Predictor("location", curves), Predictor("scale", curves)], binned
    )
    monkeypatch.setattr(derivatives_module, "_PRODUCT_BYTES", 1 << 20, raising=False)
    peaks = []
    real = derivatives_module._hessian_pass

    def traced(*args, **kwargs):
        tracemalloc.start()
        try:
            return real(*args, **kwargs)
        finally:
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()

    monkeypatch.setattr(derivatives_module, "_hessian_pass", traced)
    # Pass dense arrays, or tracemalloc counts a leak as the pass's memory. Slicing sparse rows
    # calls np.cumsum(..., out=...), which never frees its output array on numpy 2.3.0 and 2.3.1.
    matrices = tuple(matrix[slice(0, len(y))] for matrix in bounded_predictor_matrices(layout))
    derivatives = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    stack = 8 * len(derivatives.names) * layout.n_coefficients**2
    monkeypatch.setattr(derivatives_module, "resolve_max_memory", lambda: 4 * stack // 8)
    laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    assert peaks[0] < 2 * stack and peaks[1] < stack


def test_a_row_weight_past_float64_stops_the_derivative_not_the_fit(monkeypatch) -> None:
    """Newton catches ``LamlDerivativeError`` and reports the derivative as unavailable; anything
    else ends the fit. One row past float64's range forces each of the binned route's guards."""
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.smoothing.derivatives import LamlDerivativeWorkspace
    from superglm.distributional.solver.binned_rows import BinnedRows

    family, layout, y, plan, options = _binned_case("K2-lookup")
    common = dict(dense_matrices=bounded_predictor_matrices(layout), **options)
    # The natural route's axes are arrays of their own, so one can be spoiled.
    monkeypatch.setattr(type(family), "predictor_third_rows", lambda *args: None)

    workspace = LamlDerivativeWorkspace()
    laml_derivatives(family, layout, y, plan, want_hessian=False, reuse=workspace, **common)
    first = workspace._pass.first
    first[0] = first[0].copy()
    first[0][0] = np.inf
    with pytest.raises(LamlDerivativeError, match="crossproduct"):
        laml_derivatives(family, layout, y, plan, reuse=workspace, **common)

    leverage_jobs = BinnedRows.leverage_jobs

    def overflowing(self, inverse, slices):
        jobs, blocks = leverage_jobs(self, inverse, slices)
        # Row 0 past float64 whichever job runs first: inf plus a finite gather stays inf.
        return [*jobs, lambda: blocks.__setitem__(0, np.inf)], blocks

    monkeypatch.setattr(BinnedRows, "leverage_jobs", overflowing)
    with (
        np.errstate(invalid="ignore"),
        pytest.raises(LamlDerivativeError, match="third derivative"),
    ):
        laml_derivatives(family, layout, y, plan, **common)


@pytest.mark.parametrize("case", ["K2-lookup", "K3-lookup"])
def test_row_blocks_of_the_family_derivatives_change_no_bit(case, monkeypatch) -> None:
    """A stacked family's third and fourth derivatives run in row blocks, which bound their
    scratch; its rows are independent, so the blocks leave the results as one call gives them."""
    from superglm.distributional._row_design import bounded_predictor_matrices
    from superglm.distributional.kernels import _curvature_direction as curvature_kernels

    family, layout, y, plan, options = _binned_case(case)
    assert family.stacked_curvature_directions is True
    matrices = bounded_predictor_matrices(layout)
    whole = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    monkeypatch.setattr(curvature_kernels, "STACKED_ROW_CHUNK", 97)
    blocks = laml_derivatives(family, layout, y, plan, dense_matrices=matrices, **options)
    for name in _LAML_RESULTS:
        np.testing.assert_array_equal(getattr(blocks, name), getattr(whole, name), name)


@pytest.mark.parametrize(
    "case", ["K2", "K3", "K2-lookup", "K3-lookup", "compressed", "compressed-lookup"]
)
def test_binned_layout_derivatives_never_read_the_callers_rows(case, monkeypatch) -> None:
    """The layout decides the rows: materialised matrices and bounded chunks of 97 rows (whose
    dense route rounds differently) give the same bits, and no bounded chunk is formed."""
    from superglm.distributional._row_design import (
        BoundedPredictorMatrix,
        bounded_predictor_matrices,
    )
    from superglm.distributional.solver.assembly import dense_predictor_matrices

    family, layout, y, plan, options = _binned_case(case)
    family = _binned_family(family, "finite-difference")
    materialised = laml_derivatives(
        family, layout, y, plan, dense_matrices=dense_predictor_matrices(layout), **options
    )

    def forbidden(self, rows):
        pytest.fail("a binned layout's derivative pass read the caller's bounded rows")

    monkeypatch.setattr(BoundedPredictorMatrix, "__getitem__", forbidden)
    bounded = bounded_predictor_matrices(layout, chunk_size=97)
    chunked = laml_derivatives(family, layout, y, plan, dense_matrices=bounded, **options)
    for name in _LAML_RESULTS:
        np.testing.assert_array_equal(getattr(chunked, name), getattr(materialised, name), name)
