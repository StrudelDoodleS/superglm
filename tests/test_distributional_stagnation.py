from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import superglm.distributional.results.solver as results_solver
import superglm.distributional.solver.solver as solver_module
from superglm import ZIT, GammaLS, SuperLSS, re, s
from superglm._frame import as_eager_frame
from superglm._roundoff import UNIT_ROUNDOFF as U
from superglm.diagnostics.work_ledger import work_ledger
from superglm.distributional.family import COMPLETE_OBSERVATION
from superglm.distributional.layout import build_stacked_layout
from superglm.distributional.predictor import Predictor, compile_predictors
from superglm.distributional.results.solver import DenseSolverConfig, _newton_decrement_is_certified
from superglm.distributional.smoothing.penalty_face import build_penalty_face
from superglm.distributional.solver import fit_dense_fixed_lambda
from superglm.distributional.solver.curvature import CurvaturePolicyState
from superglm.features import Numeric, RandomEffect

from ._distributional_weights import resolved_prior
from .test_distributional_endpoint_laml import _UnitGaussian


def _no_op_problem():
    family = _UnitGaussian()
    response = np.array([1.0, 1.0, np.nextafter(1.0, np.inf)])
    weights = resolved_prior(np.ones(response.size))
    frame = as_eager_frame(
        pd.DataFrame(
            {
                "x": np.ones(response.size),
                "effect": ["left", "middle", "right"],
            }
        )
    )
    layout = build_stacked_layout(
        compile_predictors(
            frame,
            weights,
            family.parameters,
            (
                Predictor(
                    "mean",
                    {"x": Numeric(), "effect": RandomEffect()},
                    intercept=False,
                ),
            ),
        )
    )
    face = build_penalty_face(layout, (layout.penalty_names[0],))
    plan = family.bind_likelihood(response, weights, COMPLETE_OBSERVATION)
    initial = face.project(np.array([1.0, 0.0, 0.0, 0.0]))
    config = DenseSolverConfig(max_iterations=2, tolerance=1.0e-20)
    penalty = layout.penalty_matrix({layout.penalty_names[0]: 0.0})
    return family, response, layout, face, plan, initial, config, penalty


def _fit_no_op(monkeypatch: pytest.MonkeyPatch, *, shifted: bool = False):
    (
        family,
        response,
        layout,
        face,
        plan,
        initial,
        config,
        penalty,
    ) = _no_op_problem()
    if shifted:
        original = solver_module._solve_coefficient_direction

        def shifted_direction(*args, **kwargs):
            direction = original(*args, **kwargs)
            return replace(direction, levenberg_shift=1.0)

        monkeypatch.setattr(solver_module, "_solve_coefficient_direction", shifted_direction)
    return fit_dense_fixed_lambda(
        family,
        layout,
        response,
        plan,
        penalty,
        initial=initial,
        config=config,
        coefficient_face=face,
    )


def test_identical_candidate_with_shifted_direction_is_not_converged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _fit_no_op(monkeypatch, shifted=True)

    assert result.converged is False
    assert result.convergence_reason == "line_search_failed"
    assert result.score_relative > result.config.tolerance


def test_accepted_tiny_step_with_shifted_direction_is_not_converged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        family,
        response,
        layout,
        face,
        plan,
        initial,
        config,
        penalty,
    ) = _no_op_problem()
    initial = face.project(np.zeros(layout.n_coefficients))
    config = replace(config, tolerance=1.0e-10)
    original = solver_module._solve_coefficient_direction

    def tiny_shifted_direction(*args, **kwargs):
        direction = original(*args, **kwargs)
        step = direction.step * 1.0e-12
        return replace(direction, step=step, levenberg_shift=1.0)

    monkeypatch.setattr(solver_module, "_solve_coefficient_direction", tiny_shifted_direction)
    result = fit_dense_fixed_lambda(
        family,
        layout,
        response,
        plan,
        penalty,
        initial=initial,
        config=config,
        coefficient_face=face,
    )

    assert result.converged is False
    assert result.convergence_reason == "max_iterations"
    assert result.iterations == config.max_iterations
    assert result.score_relative > result.config.tolerance


def test_unshifted_resolution_limited_identical_step_keeps_certificate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _fit_no_op(monkeypatch)

    assert result.converged is True
    assert result.convergence_reason == "objective_and_step"
    assert result.score_relative > result.config.tolerance


def _one_ulp_noise_problem(monkeypatch: pytest.MonkeyPatch, armijo_constant: float | None = None):
    """A correctable score whose every trial objective reads one ulp worse."""
    family, _, layout, face, _, _, config, penalty = _no_op_problem()
    response = np.array([-1.0, 0.0, 1.0])
    plan = family.bind_likelihood(response, resolved_prior(np.ones(3)), COMPLETE_OBSERVATION)
    initial = face.project(np.array([4e-9, 0, 0, 0]))
    real_evaluate = solver_module._evaluate_state
    objective = {}

    def one_ulp_worse_trial(context, coefficients, **kwargs):
        state = real_evaluate(context, coefficients, **kwargs)
        assert state is not None
        if np.array_equal(coefficients, initial):
            objective["initial"] = state.penalized_optimizing_log_likelihood
            return state
        return replace(
            state, penalized_optimizing_log_likelihood=np.nextafter(objective["initial"], -np.inf)
        )

    monkeypatch.setattr(solver_module, "_evaluate_state", one_ulp_worse_trial)

    def fit():
        return solver_module._fit_dense_fixed_lambda_score_only(
            family,
            layout,
            response,
            plan,
            penalty,
            initial=initial,
            config=replace(
                config,
                tolerance=1e-12,
                max_iterations=8,
                armijo_constant=armijo_constant or config.armijo_constant,
            ),
            coefficient_face=face,
        )

    return fit, initial


@pytest.mark.parametrize("armijo_constant", [None, 0.5, 0.75])
def test_a_correction_the_objective_cannot_see_is_judged_on_the_score(
    monkeypatch: pytest.MonkeyPatch, armijo_constant: float | None
) -> None:
    """Kills letting objective round-off refuse a Newton correction that fixes the score."""
    fit, initial = _one_ulp_noise_problem(monkeypatch, armijo_constant)
    result = fit()

    assert result.converged is True
    assert result.convergence_reason == "score"
    assert result.score_relative <= result.config.tolerance
    assert not np.array_equal(result.coefficients, initial)


@pytest.mark.parametrize(("factor", "accepted"), [(0.75, False), (0.25, True)])
def test_refinement_continues_only_while_the_score_halves(
    monkeypatch: pytest.MonkeyPatch, factor: float, accepted: bool
) -> None:
    """Kills continuing on any decrease, and refusing a correction that halved the score."""
    fit, initial = _one_ulp_noise_problem(monkeypatch)
    real_geometry = solver_module._measured_geometry
    first_score = []

    def scaled_score(context, state, source, recorder):
        geometry = real_geometry(context, state, source, recorder)
        if np.array_equal(state.coefficients, initial):
            first_score.append(geometry.score_penalized)
            return geometry
        return replace(geometry, score_penalized=factor * first_score[0])

    monkeypatch.setattr(solver_module, "_measured_geometry", scaled_score)
    result = fit()

    assert result.converged is True
    assert result.convergence_reason == "resolution_limited_stationarity"
    assert result.iterations == int(accepted)
    assert np.array_equal(result.coefficients, initial) is (not accepted)


def _noisy_score_only_fit(monkeypatch, *, chunk_size, noisy, held):
    """A 512-row unit Gaussian mean one Newton step from its optimum; ``(fit, gain, ulp, hidden)``.

    The objective is known only to ``q = 64 u sum |l_i|``, inside what summing the rows can
    carry (Higham 2002, (3.5)): a trial at most ``q`` above the best so far reads ``q`` lower.
    The step's predicted gain is ``q / 4``, above one ulp of the objective. ``held`` keeps the
    score where it started, as at the score's own evaluation error.
    """
    family, _, _, _, _, _, config, _ = _no_op_problem()
    n = 512
    response = np.cos(np.arange(n, dtype=np.float64))
    weights = resolved_prior(np.ones(n))
    frame = pd.DataFrame({"x": np.ones(n), "effect": np.array(["a", "b", "c"])[np.arange(n) % 3]})
    effects = {"x": Numeric(), "effect": RandomEffect()}
    predictor = Predictor("mean", effects, intercept=False)
    layout = build_stacked_layout(
        compile_predictors(as_eager_frame(frame), weights, family.parameters, (predictor,))
    )
    face = build_penalty_face(layout, (layout.penalty_names[0],))
    plan = family.bind_likelihood(response, weights, COMPLETE_OBSERVATION)
    mean = float(np.mean(response))
    quantum = 64 * U * float(np.sum(0.5 * (response - mean) ** 2))
    gain = quantum / 4
    initial = face.project(np.array([mean + np.sqrt(2 * gain / n), 0, 0, 0]))
    ulp = float(np.spacing(0.5 * np.sum((response - initial[0]) ** 2)))
    real_evaluate, hidden, best = solver_module._evaluate_state, [], [-np.inf]

    def known(context, coefficients, **kwargs):
        state = real_evaluate(context, coefficients, **kwargs)
        value = state.penalized_optimizing_log_likelihood
        if noisy and value <= best[0] + quantum:
            hidden.append(value)
            state = replace(state, penalized_optimizing_log_likelihood=value - quantum)
        best[0] = max(best[0], state.penalized_optimizing_log_likelihood)
        return state

    monkeypatch.setattr(solver_module, "_evaluate_state", known)
    if held:
        real_geometry, start = solver_module._measured_geometry, []

        def held_score(context, state, source, recorder):
            geometry = real_geometry(context, state, source, recorder)
            if not start:
                start.append(geometry.score_penalized)
            return replace(geometry, score_penalized=start[0])

        monkeypatch.setattr(solver_module, "_measured_geometry", held_score)
    result = solver_module._fit_dense_fixed_lambda_score_only(
        family,
        layout,
        response,
        plan,
        layout.penalty_matrix({layout.penalty_names[0]: 0.0}),
        initial=initial,
        config=replace(config, tolerance=1e-12, max_iterations=8),
        chunk_size=chunk_size,
        coefficient_face=face,
    )
    return result, initial, gain, ulp, hidden


@pytest.mark.parametrize("chunk_size", [None, 128])
@pytest.mark.parametrize(
    ("held", "reason"), [(False, "score"), (True, "resolution_limited_stationarity")]
)
def test_objective_noise_within_its_rounding_leaves_a_score_only_fit_as_read(
    monkeypatch: pytest.MonkeyPatch, chunk_size, held: bool, reason: str
) -> None:
    """Kills judging a Newton step by objective values its rounding can reverse.

    The step's predicted gain is above one ulp of the objective and below the rows' summed
    rounding, so whether Armijo's test passes depends on that rounding. The fit must read the
    same with and without it: the step judged on the score, or, with the score held, the stop
    certified as resolution-limited. A full step the score refuses goes to Armijo's test, so
    there only the run whose objective is exact may still move.
    """
    with monkeypatch.context() as scoped:
        plain, initial, gain, ulp, _ = _noisy_score_only_fit(
            scoped, chunk_size=chunk_size, noisy=False, held=held
        )
    noisy, _, _, _, hidden = _noisy_score_only_fit(
        monkeypatch, chunk_size=chunk_size, noisy=True, held=held
    )

    assert ulp < gain and hidden
    for result in (plain, noisy):
        assert (result.converged, result.convergence_reason) == (True, reason)
    if held:
        np.testing.assert_array_equal(noisy.coefficients, initial)
    else:
        assert not np.array_equal(plain.coefficients, initial)
        np.testing.assert_array_equal(noisy.coefficients, plain.coefficients)


def _one_slope_refit(x, y, *, weights, offset, link, start, tolerance, chunk_size, **config):
    """A score-only unit-Gaussian refit of one slope, random effects held at zero."""
    family = _UnitGaussian()
    prior = resolved_prior(weights)
    labels = np.array(["a", "b", "c"])[np.arange(len(x)) % 3]
    predictor = Predictor(
        "mean",
        {"x": Numeric(), "effect": RandomEffect()},
        link=link,
        intercept=False,
        offset=offset,
    )
    frame = as_eager_frame(pd.DataFrame({"x": x, "effect": labels}))
    layout = build_stacked_layout(compile_predictors(frame, prior, family.parameters, (predictor,)))
    face = build_penalty_face(layout, (layout.penalty_names[0],))
    return solver_module._fit_dense_fixed_lambda_score_only(
        family,
        layout,
        y,
        family.bind_likelihood(y, prior, COMPLETE_OBSERVATION),
        layout.penalty_matrix({layout.penalty_names[0]: 0.0}),
        initial=face.project(np.array([start, 0.0, 0.0, 0.0])),
        config=DenseSolverConfig(tolerance=tolerance, **config),
        chunk_size=chunk_size,
        coefficient_face=face,
    )


@pytest.mark.parametrize("chunk_size", [None, 128])
def test_a_full_step_the_score_refuses_is_backtracked_from(chunk_size) -> None:
    """Kills stopping at the start when the full Newton step's score test fails.

    One row of weight ``1e-11`` carries the slope, so the full step's Armijo margin is within
    the 511 other rows' rounding; from a log mean of 0 the step overshoots the optimum
    ``log 1.7`` and leaves a larger score. Only a shorter step can make progress. The score
    tolerance, not rounding, sets how near 1.7 the stop lands.
    """
    n = 512
    x, y, weights = np.zeros(n), np.full(n, 2.0), np.ones(n)
    x[-1], y[-1], weights[-1] = 1.0, 1.7, 1e-11
    result = _one_slope_refit(
        x,
        y,
        weights=weights,
        offset=None,
        link="log",
        start=0.0,
        tolerance=1e-12,
        chunk_size=chunk_size,
    )

    assert (result.converged, result.convergence_reason) == (True, "score")
    assert result.score_relative <= result.config.tolerance
    assert np.exp(result.coefficients[0]) == pytest.approx(1.7, abs=1e-4)


@pytest.mark.parametrize("chunk_size", [None, 128])
def test_a_vanishing_armijo_margin_does_not_certify_a_material_score(chunk_size) -> None:
    """Kills certifying resolution-limited stationarity on the Armijo margin alone.

    At ``c1 = 1/2`` a full Newton step's margin is zero however large its gain, so the margin
    lets the score judge the step; from a log mean of 0 toward 1.7 the full and half steps
    overshoot. With the search exhausted the score is still material: no stop may be claimed.
    """
    n = 512
    result = _one_slope_refit(
        np.ones(n),
        np.full(n, 1.7),
        weights=np.ones(n),
        offset=None,
        link="log",
        start=0.0,
        tolerance=1e-12,
        chunk_size=chunk_size,
        armijo_constant=0.5,
        max_backtracks=1,
    )

    assert (result.converged, result.convergence_reason) == (False, "line_search_failed")
    assert result.score_relative > 1.0


@pytest.mark.parametrize("chunk_size", [None, 128])
def test_evaluation_error_of_a_far_offset_does_not_overflow(chunk_size) -> None:
    """Kills forming a row's predictor rounding before scaling it by ``gamma``.

    Rows at an offset of ``1e165`` one ulp from their response have a score near ``1e149``,
    whose product with ``|eta| + 1`` overflows though ``gamma`` times it is finite. The
    active row's exact optimum is a slope of 1, one Newton step from 0.
    """
    n = 64
    x, offset, y = np.zeros(n), np.full(n, 1e165), np.full(n, np.nextafter(1e165, np.inf))
    x[-1], offset[-1], y[-1] = 1.0, 0.0, 1.0
    with np.errstate(over="raise"):
        result = _one_slope_refit(
            x,
            y,
            weights=np.ones(n),
            offset=offset,
            link=None,
            start=0.0,
            tolerance=1e-305,
            chunk_size=chunk_size,
        )

    assert (result.converged, result.convergence_reason) == (True, "score")
    assert result.coefficients[0] == pytest.approx(1.0, abs=8 * U)


@pytest.mark.parametrize("case", ["certified", "material_score", "shifted", "invalid_trials"])
def test_exhausted_distinct_trials_still_require_stationarity_certificate(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """One-ulp objective noise must not make certification depend on beta bits."""
    family, _, layout, face, _, _, config, penalty = _no_op_problem()
    response = np.array([-1.0, 0.0, 1.0])
    plan = family.bind_likelihood(response, resolved_prior(np.ones(3)), COMPLETE_OBSERVATION)
    initial = face.project(np.array([1.0 if case == "material_score" else 4e-9, 0, 0, 0]))
    config = replace(config, tolerance=1e-12, max_backtracks=2)
    original_evaluate = solver_module._evaluate_state
    initial_objective = None
    distinct_trials = 0

    def one_ulp_worse_trial(context, coefficients, **kwargs):
        nonlocal initial_objective, distinct_trials
        state = original_evaluate(context, coefficients, **kwargs)
        assert state is not None
        if np.array_equal(coefficients, initial):
            initial_objective = state.penalized_optimizing_log_likelihood
            return state
        distinct_trials += 1
        if case == "invalid_trials":
            return None
        assert initial_objective is not None
        # Controlled evaluation noise; the accepted state's exact Gaussian
        # score/curvature and the production certificate remain untouched.
        return replace(
            state,
            penalized_optimizing_log_likelihood=np.nextafter(initial_objective, -np.inf),
        )

    monkeypatch.setattr(solver_module, "_evaluate_state", one_ulp_worse_trial)
    # Refuse the score-based full-step fallback as well so the line search must exit.
    monkeypatch.setattr(solver_module, "_refined_geometry", lambda *_: None)
    if case == "shifted":
        original_direction = solver_module._solve_coefficient_direction

        def shifted_direction(*args, **kwargs):
            return replace(original_direction(*args, **kwargs), levenberg_shift=1.0)

        monkeypatch.setattr(solver_module, "_solve_coefficient_direction", shifted_direction)
    result = fit_dense_fixed_lambda(
        family,
        layout,
        response,
        plan,
        penalty,
        initial=initial,
        config=config,
        coefficient_face=face,
    )

    # Only the material-score case has gain above rounding; the other cases stop after one trial.
    assert distinct_trials == (config.max_backtracks + 1 if case == "material_score" else 1)
    assert result.score_relative > config.tolerance
    assert np.array_equal(result.coefficients, initial)
    assert result.converged is (case == "certified")
    assert result.convergence_reason == (
        "objective_and_step" if case == "certified" else "line_search_failed"
    )


def test_ill_conditioned_analytic_decrement_uses_a_conservative_enclosure() -> None:
    """A cancellation-sensitive quadratic cannot certify below its exact gap."""
    off_diagonal = 1.0 - 1.0e-6
    score_component = 1.0e-5
    curvature = np.array(
        [[1.0, off_diagonal], [off_diagonal, 1.0]],
        dtype=np.float64,
    )
    score = np.array([score_component, -score_component], dtype=np.float64)
    # The score is an eigenvector of this SPD matrix.  Using the represented
    # float entries as exact inputs, the decrement is 2 s² / (1 - rho).
    exact_decrement = (
        Fraction(2)
        * Fraction.from_float(score_component) ** 2
        / (Fraction(1) - Fraction.from_float(off_diagonal))
    )
    condition = float(np.linalg.cond(curvature))
    epsilon = float(np.finfo(np.float64).eps)
    enclosure_gap = float(
        np.nextafter(
            256.0 * curvature.shape[0] * epsilon * max(1.0, condition) * float(exact_decrement),
            np.inf,
        )
    )
    below_exact = float(exact_decrement) - enclosure_gap
    above_enclosure = float(exact_decrement) + 2.0 * enclosure_gap
    config = DenseSolverConfig(residual_tolerance=1.0e-7)

    assert float(exact_decrement) > below_exact
    assert not _newton_decrement_is_certified(
        config=config,
        score=score,
        penalized_curvature=curvature,
        penalized_objective=0.0,
        face=None,
        tolerance=below_exact,
    )
    assert _newton_decrement_is_certified(
        config=config,
        score=score,
        penalized_curvature=curvature,
        penalized_objective=0.0,
        face=None,
        tolerance=above_enclosure,
    )


def test_newton_certificate_accounts_for_a_permitted_approximate_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A residual-policy solve error cannot be hidden by a raw decrement midpoint."""
    score = np.ones(2, dtype=np.float64)
    curvature = np.eye(2, dtype=np.float64)
    delta = float(np.finfo(np.float64).eps ** 0.25)
    approximate_decrement = 2.0 * (1.0 - delta)
    exact_decrement = 2.0
    tolerance = 0.5 * (approximate_decrement + exact_decrement)
    config = DenseSolverConfig(residual_tolerance=1.0e-2)
    real_decompose = results_solver.decompose_gram

    class ApproximateDecomposition:
        def __init__(self, decomposition: object) -> None:
            self._decomposition = decomposition

        def __getattr__(self, name: str) -> object:
            return getattr(self._decomposition, name)

        def solve(self, rhs: np.ndarray) -> np.ndarray:
            return (1.0 - delta) * self._decomposition.solve(rhs)  # type: ignore[attr-defined]

        def pseudo_inverse(self) -> np.ndarray:
            return self._decomposition.pseudo_inverse()  # type: ignore[attr-defined]

    def approximate_decompose(*args: object, **kwargs: object) -> ApproximateDecomposition:
        decomposition = real_decompose(*args, **kwargs)  # type: ignore[arg-type]
        assert decomposition is not None
        return ApproximateDecomposition(decomposition)

    monkeypatch.setattr(results_solver, "decompose_gram", approximate_decompose)
    assert approximate_decrement < tolerance < exact_decrement
    residual = np.linalg.norm((1.0 - delta) * score - score)
    assert residual / np.linalg.norm(score) < config.residual_tolerance
    legacy_operation_error = (
        2.0
        * score.size
        * np.finfo(np.float64).eps
        / (1.0 - 2.0 * score.size * np.finfo(np.float64).eps)
    )
    legacy_rounding = float(
        np.nextafter(
            16.0
            * legacy_operation_error
            * max(2.0 * (1.0 - delta), approximate_decrement, tolerance),
            np.inf,
        )
    )
    # The old dot-product-only certificate would accept this mutation.
    assert approximate_decrement + legacy_rounding < tolerance
    assert not _newton_decrement_is_certified(
        config=config,
        score=score,
        penalized_curvature=curvature,
        penalized_objective=0.0,
        face=None,
        tolerance=tolerance,
    )


@pytest.mark.parametrize("scale", (1.0, 1.0e6, 1.0e12))
def test_newton_certificate_is_invariant_to_feature_units(scale: float) -> None:
    """Changing one feature's units must not change a stable decrement stop."""
    curvature = np.diag(np.array([scale**2, 1.0], dtype=np.float64))
    score = np.array([scale * 1.0e-5, 1.0e-5], dtype=np.float64)
    result = _newton_decrement_is_certified(
        config=DenseSolverConfig(residual_tolerance=1.0e-7),
        score=score,
        penalized_curvature=curvature,
        penalized_objective=0.0,
        face=None,
        tolerance=1.0e-8,
    )

    assert result is True


def test_retry_failure_replaces_the_prior_convergence_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_run = solver_module._run_iterations
    run_calls = 0

    def forced_retry_verdict(*args, **kwargs):
        nonlocal run_calls
        run_calls += 1
        run = original_run(*args, **kwargs)
        if run_calls == 1:
            return replace(run, converged=True, reason="objective_and_step")
        return replace(run, converged=False, reason="line_search_failed")

    monkeypatch.setattr(solver_module, "_run_iterations", forced_retry_verdict)
    original_resolve = solver_module.resolve_curvature
    resolve_calls = 0

    def force_one_terminal_retry(*args, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        decision = original_resolve(*args, **kwargs)
        if resolve_calls == 1:
            return replace(
                decision,
                matrix=None,
                decomposition=None,
                retry_required=True,
                state=CurvaturePolicyState(retry_attempted=True),
            )
        return decision

    monkeypatch.setattr(solver_module, "resolve_curvature", force_one_terminal_retry)
    result = _fit_no_op(monkeypatch)

    assert run_calls == 2
    assert resolve_calls == 2
    assert result.converged is False
    assert result.convergence_reason == "line_search_failed"


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    ("rows", "claims", "seed", "most"),
    [(100, 3, 2, 450), (100, 3, 0, 350)],
    ids=["rounding-and-edge", "edge"],
)
def test_a_fit_with_a_handful_of_claims_does_not_go_on_halving(rows, claims, seed, most):
    """Pin row-evaluation counts on two sparse ZIT fits so early stops prevent runaway halving.

    Without the two guards — halting backtracking when rounding hides the whole predicted gain,
    and refusing a smoothing-search trial after two consecutive steps meet the domain edge —
    the first fit exceeds 600 evaluations (from 321), the second rises to 632 (from 184), and
    harder sparse fits stall for minutes.
    """
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"x": rng.random(rows), "group": rng.integers(0, 6, rows).astype(str)})
    response = np.zeros(rows)
    response[rng.choice(rows, claims, replace=False)] = rng.gamma(2.0, 1.0, claims)
    with work_ledger() as ledger:
        SuperLSS(ZIT(), mean=[s("x", k=6), re("group")]).fit_reml(frame, response)
    assert 0 < ledger.count("_evaluate_state_unmeasured") <= most


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("fit", ["fit", "fit_reml"])
def test_steps_cut_twice_by_the_domain_do_not_stop_an_ordinary_fit(fit):
    """Pin convergence and group means (1 and 8) for an inverse-link Gamma fit crossing zero twice.

    If the trial-only domain-edge stop fired on standalone or initial fits, healthy inverse-link
    models whose Newton steps cross zero twice would stop unconverged with distorted predictions.
    """
    frame = pd.DataFrame({"x": np.arange(100) < 10}).astype(float)
    response = np.where(frame.x, 8.0, 1.0) * np.tile([0.6, 0.8, 1.0, 1.2, 1.4], 20)
    family = GammaLS()
    model = getattr(SuperLSS(family, family.mean("x", link="inverse")), fit)(frame, response)
    assert model.result_.converged
    np.testing.assert_allclose(model.predict(frame), np.where(frame.x, 8.0, 1.0), rtol=1e-6)
