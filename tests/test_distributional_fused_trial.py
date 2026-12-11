"""First-trial dispatch and numerical correctness are independent contracts."""

import math
import weakref
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from superglm._frame import as_eager_frame
from superglm.distributional import family as family_api
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.gaussian import GaussianLS
from superglm.distributional.families.negative_binomial import NegativeBinomialLS
from superglm.distributional.families.tweedie import TweedieLSS
from superglm.distributional.families.two_piece import TwoPieceNormalLSS
from superglm.distributional.family import COMPLETE_OBSERVATION
from superglm.distributional.kernels._common import (
    UnrepresentableLawError,
    _NumericalEvaluationError,
)
from superglm.distributional.layout import build_stacked_layout
from superglm.distributional.predictor import Predictor, compile_predictors
from superglm.distributional.results.solver import DenseSolverConfig
from superglm.distributional.solver import chunks
from superglm.distributional.solver import solver as solver_api
from superglm.distributional.solver._likelihood_cache import _BUILTIN_FAMILIES
from superglm.distributional.weights import UnsupportedLikelihoodContractError
from superglm.features import Numeric, Spline
from superglm.group_matrix import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
    SupportCompressedSplineCategoricalGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)

from ._exact_reference import exact_matmul, exact_weighted_gram
from ._gaussian_lss_oracles import gamma, gaussian_row_oracle
from .test_distributional_chunk_execution import _family_problem as _rows_problem
from .test_distributional_chunk_execution import _problem


@pytest.fixture(autouse=True)
def natural_rows(monkeypatch):
    """Gaussian rows down the natural route, whose passes these tests count."""
    monkeypatch.setattr(GaussianLS, "predictor_rows", lambda *args: None)


def _context(problem=None, *, source="observed"):
    family, layout, y, plan, coefficients = _problem() if problem is None else problem
    context = solver_api._validated_context(
        family,
        layout,
        y,
        plan,
        np.eye(layout.n_coefficients) * 0.2,
        coefficient_curvature=source,
        chunk_size=7,
        coefficient_face=None,
    )
    return context, coefficients


def _literal_design(layout):
    matrices = []
    for state in layout.predictors:
        pieces = [np.ones((state.design.n, 1))] if state.intercept_index is not None else []
        for group in state.design.group_matrices:
            if type(group) is DenseGroupMatrix:
                values = group.M.copy()
            elif type(group) is CategoricalGroupMatrix:
                values = np.zeros(group.shape)
                for row, code in enumerate(group.codes):
                    if code < group.n_levels:
                        values[row, code] = 1
            elif type(group) in (DiscretizedSSPGroupMatrix, SupportCompressedSSPGroupMatrix):
                values = group.B_unique[group.bin_idx] @ group.R_inv
            else:
                assert type(group) in (
                    DiscretizedSplineCategoricalGroupMatrix,
                    SupportCompressedSplineCategoricalGroupMatrix,
                )
                values = np.zeros(group.shape)
                values[group.row_idx] = group.B_unique[group.bin_idx_level] @ group.R_inv
            pieces.append(values)
        matrices.append(np.column_stack(pieces))
    return tuple(matrices)


def test_a_replaced_penalty_rebuilds_the_penalty_entries():
    context, _ = _context()
    penalty = context.penalty.copy()
    penalty[0, 0] = 0.0
    derived = replace(context, penalty=penalty)
    rows, columns = np.nonzero(penalty)
    np.testing.assert_array_equal(derived.penalty_entries[0], rows)
    np.testing.assert_array_equal(derived.penalty_entries[1], columns)
    np.testing.assert_array_equal(derived.penalty_entries[2], penalty[rows, columns])
    assert len(context.penalty_entries[0]) == len(rows) + 1


def _run(context, coefficients, *, config=None, stop_policy="ordinary"):
    initial = solver_api._evaluate_state(context, coefficients)
    assert initial is not None
    geometry = solver_api._geometry(context, initial, context.coefficient_curvature)
    if config is None:
        config = DenseSolverConfig(
            max_iterations=1,
            tolerance=1e-12,
            max_predictor_step=0.1,
            coefficient_curvature=context.coefficient_curvature,
        )
    return initial, geometry, config


def test_accepted_first_trial_does_not_repeat_the_likelihood_pass(monkeypatch):
    context, coefficients = _context()
    initial, geometry, config = _run(context, coefficients)
    orders = []
    original = type(context.family).evaluate_natural

    def evaluate(self, *args, **kwargs):
        orders.append(kwargs.get("derivative_order", 2))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(context.family), "evaluate_natural", evaluate)
    run = solver_api._run_iterations(
        context, initial, config, initial_geometry=geometry, stop_policy="ordinary"
    )
    assert len(run.history) == 1
    assert run.history[0].backtracks == 0
    assert orders == [2] * 4, "accepted first trial repeated the value/geometry row pass"


def _combined(context, coefficients, **kwargs):
    return chunks._evaluate_chunked_geometry(
        context.family,
        context.layout,
        context.response,
        context.likelihood_plan,
        coefficients,
        penalty=context.penalty,
        chunk_size=context.chunk_size,
        curvature_source=context.coefficient_curvature,
        likelihood_cache=context.likelihood_cache,
        **kwargs,
    )


def test_derivative_failure_releases_partial_trial_before_value_retry(monkeypatch):
    context, coefficients = _context()
    initial, geometry, config = _run(context, coefficients)
    original = type(context.family).evaluate_natural
    accumulator_type = chunks.GroupedGeometryAccumulator
    orders, refs = [], []

    def accumulator(*args, **kwargs):
        result = accumulator_type(*args, **kwargs)
        refs.append(weakref.ref(result._curvature))
        return result

    def evaluate(self, *args, **kwargs):
        order = kwargs.get("derivative_order", 2)
        orders.append(order)
        if len(orders) == 2:
            raise FloatingPointError("temporary derivative domain failure")
        if order == 0:
            assert all(ref() is None for ref in refs)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(chunks, "GroupedGeometryAccumulator", accumulator)
    monkeypatch.setattr(type(context.family), "evaluate_natural", evaluate)
    run = solver_api._run_iterations(
        context, initial, config, initial_geometry=geometry, stop_policy="ordinary"
    )
    assert run.history[0].backtracks == 0
    assert orders == [2, 2] + [0] * 4 + [2] * 4


@pytest.mark.pins_behaviour
def test_derivative_failure_releases_the_contraction_buffer_before_value_retry(monkeypatch):
    """Pins that a pass whose derivatives fail lets its contraction buffer go before the retry.
    The buffer is the group routes', which a layout with joint tables does not take."""
    monkeypatch.setattr(chunks, "_joint_plan", lambda *_args: None)
    context, coefficients = _context()
    initial, geometry, config = _run(context, coefficients)
    original = type(context.family).evaluate_natural
    add_block = chunks.GroupedGeometryAccumulator.add_block
    orders, buffers = [], []

    def block(self, plans, score_eta, curvature, **kwargs):
        buffers.extend((weakref.ref(score_eta.base), weakref.ref(curvature.base)))
        return add_block(self, plans, score_eta, curvature, **kwargs)

    def evaluate(self, *args, **kwargs):
        order = kwargs.get("derivative_order", 2)
        orders.append(order)
        if len(orders) == 3:
            raise FloatingPointError("temporary derivative domain failure")
        if order == 0:
            assert buffers and all(ref() is None for ref in buffers)
        return original(self, *args, **kwargs)

    # Blocks one row longer than a chunk buffer one chunk each, so the first block
    # is contracted from the buffer before the third chunk fails.
    monkeypatch.setattr(chunks, "contraction_block_rows", lambda n, row_bytes, rows: rows + 1)
    monkeypatch.setattr(chunks.GroupedGeometryAccumulator, "add_block", block)
    monkeypatch.setattr(type(context.family), "evaluate_natural", evaluate)
    solver_api._run_iterations(
        context, initial, config, initial_geometry=geometry, stop_policy="ordinary"
    )
    assert orders[:3] == [2, 2, 2]
    assert 0 in orders


@pytest.mark.parametrize("error", [UnsupportedLikelihoodContractError, ValueError])
def test_hard_source_failure_never_retries_a_value_screen(monkeypatch, error):
    context, coefficients = _context()
    initial, geometry, config = _run(context, coefficients)
    orders = []
    original = type(context.family).evaluate_natural

    def evaluate(self, *args, **kwargs):
        orders.append(kwargs.get("derivative_order", 2))
        if error is UnsupportedLikelihoodContractError:
            raise error("invalid source contract")
        return original(self, *args, **kwargs)

    def invalid_source(*args, **kwargs):
        raise error("invalid source contract")

    monkeypatch.setattr(type(context.family), "evaluate_natural", evaluate)
    if error is ValueError:
        monkeypatch.setattr(chunks, "_take_likelihood_rows", invalid_source)
    with pytest.raises(error, match="invalid source contract"):
        solver_api._run_iterations(
            context, initial, config, initial_geometry=geometry, stop_policy="ordinary"
        )
    assert 0 not in orders


def test_rejected_fused_geometry_is_released_before_later_value_screen(monkeypatch):
    context, coefficients = _context()
    initial, geometry, config = _run(context, coefficients)
    fused_original = solver_api._evaluate_fused_trial
    value_original = solver_api._evaluate_state
    refs = []

    def rejected(*args, **kwargs):
        result = fused_original(*args, **kwargs)
        assert result is not None
        candidate, trial_geometry = result
        refs.append(weakref.ref(trial_geometry))
        return replace(candidate, penalized_optimizing_log_likelihood=-1e100), trial_geometry

    def screened(*args, **kwargs):
        assert len(refs) == 1 and refs[0]() is None
        return value_original(*args, **kwargs)

    monkeypatch.setattr(solver_api, "_evaluate_fused_trial", rejected)
    monkeypatch.setattr(solver_api, "_evaluate_state", screened)
    run = solver_api._run_iterations(
        context, initial, config, initial_geometry=geometry, stop_policy="ordinary"
    )
    assert len(run.history) == 1
    assert run.history[0].backtracks == 1
    assert len(refs) == 1


@pytest.mark.parametrize("unsupported", ["score_only", "family", "link"])
def test_unsupported_trials_keep_existing_value_and_geometry_calls(monkeypatch, unsupported):
    context, coefficients = _context()
    initial, geometry, config = _run(context, coefficients)
    if unsupported == "family":

        class CustomFamily(type(context.family)):
            pass

        context = replace(context, family=CustomFamily(scale_floor=context.family.scale_floor))
    elif unsupported == "link":

        class CustomLink(type(context.links[0])):
            pass

        context = replace(context, links=(CustomLink(), *context.links[1:]))

    def forbidden(*args, **kwargs):
        raise AssertionError("unsupported trial entered fused evaluation")

    monkeypatch.setattr(solver_api, "_evaluate_fused_trial", forbidden)
    run = solver_api._run_iterations(
        context,
        initial,
        config,
        initial_geometry=geometry,
        stop_policy="score_only" if unsupported == "score_only" else "ordinary",
    )
    assert len(run.history) == 1


def test_malformed_derivative_shape_is_hard_and_not_a_value_retry(monkeypatch):
    context, coefficients = _context()
    initial, geometry, config = _run(context, coefficients)
    original = chunks.transform_natural_derivatives

    def malformed(natural, eta, links):
        return original(natural, eta[:, :1], links)

    def forbidden(*args, **kwargs):
        raise AssertionError("malformed derivative shape reached a value retry")

    monkeypatch.setattr(chunks, "transform_natural_derivatives", malformed)
    monkeypatch.setattr(solver_api, "_evaluate_state", forbidden)
    with pytest.raises(ValueError, match="eta shape"):
        solver_api._run_iterations(
            context, initial, config, initial_geometry=geometry, stop_policy="ordinary"
        )


def test_live_layout_link_replacement_refuses_fused_admission():
    context, _ = _context()
    assert solver_api._fused_first_trial_eligible(context)

    class CustomLink(type(context.links[0])):
        pass

    layout = replace(
        context.layout,
        predictors=(
            replace(context.layout.predictors[0], link=CustomLink()),
            *context.layout.predictors[1:],
        ),
    )
    assert not solver_api._fused_first_trial_eligible(replace(context, layout=layout))


@pytest.mark.parametrize(
    "family_type",
    [family for family in _BUILTIN_FAMILIES if family not in (NegativeBinomialLS, TweedieLSS)],
    ids=lambda family: family.__name__,
)
def test_a_trial_s_one_pass_gives_the_value_pass_s_likelihood_to_the_bit(monkeypatch, family_type):
    """Down the natural route; a row sits on the two-piece normal's kink. Mutation check: a trial
    that reads its rows once in the Gaussian and the Gamma alone."""
    monkeypatch.setattr(family_type, "predictor_rows", lambda *args: None)
    family, layout, y, plan, coefficients = _rows_problem(family_type)
    if family_type is TwoPieceNormalLSS:
        coefficients[layout.predictors[0].coefficient_slice] = 0.0
        y = y - y[3]
        plan = family.bind_likelihood(y, plan.weights, COMPLETE_OBSERVATION)
    context, _ = _context((family, layout, y, plan, coefficients))
    assert solver_api._fused_first_trial_eligible(context)
    trial = solver_api._evaluate_fused_trial(context, coefficients, "observed", None)
    assert trial is not None
    value = solver_api._evaluate_state(context, coefficients, derivative_order=0)
    assert trial[0].penalized_optimizing_log_likelihood == value.penalized_optimizing_log_likelihood


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("family_type", [GaussianLS, GammaLS])
def test_fused_admission_keeps_exact_builtin_scope_with_other_replay_contracts(
    monkeypatch, family_type
):
    """Pins that a family from outside the package keeps its value pass."""
    context, _ = _context(_family_problem(family_type))
    assert solver_api._fused_first_trial_eligible(context)
    contract = family_api._likelihood_reuse_contract(context.family)
    assert contract is not None

    class CustomFamily(family_type):
        pass

    class OtherReplayFamily:
        pass

    for other_type in (CustomFamily, OtherReplayFamily):
        # A separate replay declaration must not widen this first-trial scope,
        # even when its bound plan, weights and links satisfy every other guard.
        monkeypatch.setitem(family_api._LIKELIHOOD_REUSE_CONTRACTS, other_type, contract)
        assert not solver_api._fused_first_trial_eligible(replace(context, family=other_type()))


def test_nonfinite_completed_likelihood_sums_refuse_only_the_fused_trial(monkeypatch):
    context, coefficients = _context()
    original = chunks.assemble_chunked_geometry

    def nonfinite(*args, **kwargs):
        geometry = original(*args, **kwargs)
        kwargs["_likelihood_sums"][0] = -np.inf
        return geometry

    monkeypatch.setattr(chunks, "assemble_chunked_geometry", nonfinite)
    assert solver_api._evaluate_fused_trial(context, coefficients, "observed", None) is None


@pytest.mark.parametrize("error", [FloatingPointError, UnrepresentableLawError])
def test_a_numerical_failure_of_the_assembly_refuses_only_the_fused_trial(monkeypatch, error):
    context, coefficients = _context()

    def overflow(*_args, **_kwargs):
        raise error("a curvature outside the numerical range")

    monkeypatch.setattr(chunks, "assemble_chunked_geometry", overflow)
    assert solver_api._evaluate_fused_trial(context, coefficients, "observed", None) is None


def _family_problem(family_type):
    _, _, y, old_plan, _ = _problem()
    family = family_type()
    x = np.linspace(-0.9, 1.1, len(y))
    location, scale = (spec.name for spec in family.parameters)
    layout = build_stacked_layout(
        compile_predictors(
            as_eager_frame(pd.DataFrame({"x": x, "z": np.sin(2.3 * x)})),
            old_plan.weights,
            family.parameters,
            (
                Predictor(
                    location, {"x": Numeric(), "z": Spline(kind="cr", n_knots=4, discrete=True)}
                ),
                Predictor(scale, {"x": Numeric()}),
            ),
            offsets={location: 0.03 * x**2, scale: -0.1 + 0.02 * x},
            model_discrete=True,
            n_bins_config=7,
        )
    )
    plan = family.bind_likelihood(y, old_plan.weights, COMPLETE_OBSERVATION)
    coefficients = np.linspace(-0.2, 0.3, layout.n_coefficients)
    return family, layout, y, plan, coefficients


def test_gamma_unrepresentable_derivative_keeps_its_finite_value_screen():
    context, coefficients = _context(_family_problem(GammaLS))
    coefficients[:] = 0
    coefficients[0] = np.log(1e-200)
    # This is a real numeric refusal: likelihood O(1e200) is representable,
    # whereas the natural mean score O(1e400) exceeds float64 range.
    with pytest.raises(_NumericalEvaluationError, match="not representable"):
        chunks.assemble_chunked_geometry(
            context.family,
            context.layout,
            context.response,
            context.likelihood_plan,
            coefficients,
            penalty=context.penalty,
            chunk_size=7,
            curvature_source="observed",
        )
    assert solver_api._evaluate_fused_trial(context, coefficients, "observed", None) is None
    screened = solver_api._evaluate_state(context, coefficients)
    assert screened is not None
    assert np.isfinite(screened.penalized_optimizing_log_likelihood)


def test_fused_gaussian_cancellation_obeys_independent_backward_bounds():
    context, coefficients = _context()
    location, scale = context.layout.predictors
    coefficients[scale.coefficient_slice] = 0
    coefficients[0] = 2.0**20
    offset = location.offset - 2.0**20
    layout = replace(context.layout, predictors=(replace(location, offset=offset), scale))
    penalty = context.penalty.copy()
    penalty[0, 0] = 0
    context = replace(context, layout=layout, penalty=penalty)
    matrices = _literal_design(layout)
    # Correctly rounded [X, offset] @ [beta; 1] for each predictor.
    eta = np.column_stack(
        [
            exact_matmul(
                (
                    np.column_stack([matrix, state.offset]),
                    np.append(coefficients[state.coefficient_slice], 1.0),
                )
            )
            for matrix, state in zip(matrices, layout.predictors, strict=True)
        ]
    )
    sigma = context.family.scale_floor + np.exp(eta[:, 1])
    rows = gaussian_row_oracle(
        context.response,
        eta[:, 0],
        sigma,
        context.likelihood_plan.weights.values,
        semantics="prior",
        scale_floor=context.family.scale_floor,
    )
    geometry, sums = _combined(context, coefficients)
    # The location offset cancels a large intercept. Bound predictor roundoff
    # from absolute operands, then propagate it through the exact residual
    # polynomial; relative tolerance on the tiny residual would be inappropriate.
    n, q = len(context.response), len(coefficients)
    x, z = matrices
    eta_error = gamma(64 * q) * (
        np.abs(x) @ np.abs(coefficients[location.coefficient_slice]) + np.abs(offset) + 1
    )
    residual = context.response - eta[:, 0]
    weight = context.likelihood_plan.weights.values
    d = sigma - context.family.scale_floor
    residual2_error = 2 * np.abs(residual) * eta_error + eta_error**2
    ll_error = weight / (2 * sigma**2) * residual2_error
    score_error = np.column_stack(
        (
            weight / sigma**2 * eta_error,
            d * weight / sigma**3 * residual2_error,
        )
    )
    curvature_error = np.column_stack(
        (
            np.zeros(n),
            2 * weight * d / sigma**3 * eta_error,
            weight * (3 * d**2 / sigma**4 + d / sigma**3) * residual2_error,
        )
    )
    score_expected = np.concatenate(
        (exact_matmul((x.T, rows.link_score[:, 0])), exact_matmul((z.T, rows.link_score[:, 1])))
    )
    score_bound = np.concatenate((np.abs(x).T @ score_error[:, 0], np.abs(z).T @ score_error[:, 1]))
    score_bound += gamma(64 * n + 64 * q) * np.maximum(
        1,
        np.concatenate(
            (
                np.abs(x).T @ np.abs(rows.link_score[:, 0]),
                np.abs(z).T @ np.abs(rows.link_score[:, 1]),
            )
        ),
    )
    assert np.all(np.abs(geometry.score_data - score_expected) <= score_bound)
    expected = np.zeros((q, q))
    bound = np.zeros_like(expected)
    for channel, (a, b) in enumerate(((0, 0), (0, 1), (1, 1))):
        left, right = (x, z)[a], (x, z)[b]
        index = (layout.predictors[a].coefficient_slice, layout.predictors[b].coefficient_slice)
        expected[index] = exact_weighted_gram(
            left, right, rows.observed_link_curvature_packed[:, channel]
        )
        absolute = np.abs(left).T @ (
            np.abs(rows.observed_link_curvature_packed[:, channel, None]) * np.abs(right)
        )
        bound[index] = np.abs(left).T @ (curvature_error[:, channel, None] * np.abs(right)) + gamma(
            96 * n + 64 * q
        ) * np.maximum(1, absolute)
        if a != b:
            expected[index[::-1]] = expected[index].T
            bound[index[::-1]] = bound[index].T
    assert np.all(np.abs(geometry.data_curvature - expected) <= bound)
    likelihood_bound = np.sum(ll_error) + gamma(64 * n) * np.sum(
        np.abs(rows.optimizing_log_likelihood)
    )
    assert (
        abs(sums.optimizing_log_likelihood - math.fsum(rows.optimizing_log_likelihood))
        <= likelihood_bound
    )
    carrier_bound = gamma(64 * n) * max(1, np.sum(np.abs(rows.parameter_independent_carrier)))
    assert (
        abs(sums.parameter_independent_carrier - math.fsum(rows.parameter_independent_carrier))
        <= carrier_bound
    )


@pytest.mark.parametrize("family_type", [GaussianLS, GammaLS])
def test_small_complete_fit_preserves_stationarity_and_armijo_progress(monkeypatch, family_type):
    context, coefficients = _context(_family_problem(family_type))
    config = DenseSolverConfig(tolerance=1e-9, max_iterations=80)

    def fit():
        return solver_api.fit_dense_fixed_lambda(
            context.family,
            context.layout,
            context.response,
            context.likelihood_plan,
            context.penalty,
            initial=coefficients,
            chunk_size=7,
            config=config,
        )

    fused = fit()
    monkeypatch.setattr(solver_api, "_fused_first_trial_eligible", lambda context: False)
    baseline = fit()
    assert fused.converged and baseline.converged
    for result in (fused, baseline):
        assert all(step.objective_after >= step.objective_before for step in result.history)
    smallest = min(
        np.linalg.eigvalsh(result.terminal_penalized_curvature)[0] for result in (fused, baseline)
    )
    assert smallest > 0
    # On this well-conditioned fixture, observed residuals give a coefficient
    # backward-error budget through the positive curvature spectral gap.
    bound = (
        4 * sum(np.linalg.norm(result.terminal_score) for result in (fused, baseline)) / smallest
    )
    bound += gamma(128 * len(context.response) * len(coefficients)) * (
        1 + np.linalg.norm(coefficients)
    )
    assert np.linalg.norm(fused.coefficients - baseline.coefficients) <= bound
