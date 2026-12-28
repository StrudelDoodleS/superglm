"""Tests for immutable IRLS state snapshots and atomic trial selection."""

from __future__ import annotations

import numpy as np
import pytest

from superglm._fit_trace import MemoryTraceSink, NullTraceSink, TraceRun
from superglm.distributions import Gaussian, Poisson
from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
from superglm.links import IdentityLink, PowerLink, SqrtLink
from superglm.penalties.group_lasso import GroupLasso
from superglm.penalties.ridge import Ridge
from superglm.solvers import irls_state
from superglm.solvers.irls_direct import fit_irls_direct
from superglm.solvers.irls_state import (
    _evaluate_irls_state,
    _immutable_array,
    _irls_means_settled,
    _irls_objective_relative_change,
    _irls_objective_scale,
    _irls_trial_is_unsafe,
    _IRLSState,
    _IRLSStepDecision,
    _poisson_sqrt_halving_budget,
    _select_irls_trial,
    _stable_penalized_deviance_delta,
)
from superglm.solvers.pirls import fit_pirls
from superglm.types import GroupSlice


def _synthetic_state(
    deviance: float,
    *,
    beta: float = 0.0,
    eta: float = 0.0,
    penalized_deviance: float | None = None,
) -> _IRLSState:
    beta_values = _immutable_array(np.array([beta]))
    eta_values = _immutable_array(np.array([eta]))
    return _IRLSState(
        beta=beta_values,
        intercept=0.0,
        eta_unclipped=eta_values,
        eta=eta_values,
        mu=eta_values,
        deviance=deviance,
        penalized_deviance=penalized_deviance,
    )


def test_evaluate_irls_state_freezes_complete_gaussian_snapshot() -> None:
    X = np.array([[1.0], [2.0], [4.0]])
    dm = DesignMatrix([DenseGroupMatrix(X)], n=3, p=1)
    y = np.array([2.0, 5.0, 9.0])
    weights = np.array([1.0, 2.0, 0.5])
    offset = np.array([0.25, -0.5, 1.0])
    beta = np.array([2.0])

    state = _evaluate_irls_state(
        dm,
        y,
        weights,
        Gaussian(),
        IdentityLink(),
        offset,
        beta,
        intercept=-1.0,
    )

    expected_eta = X[:, 0] * 2.0 - 1.0 + offset
    np.testing.assert_allclose(state.eta_unclipped, expected_eta)
    np.testing.assert_allclose(state.eta, expected_eta)
    np.testing.assert_allclose(state.mu, expected_eta)
    assert state.deviance == pytest.approx(float(np.sum(weights * (y - expected_eta) ** 2)))
    assert not np.shares_memory(state.beta, beta)
    for values in (state.beta, state.eta_unclipped, state.eta, state.mu):
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values[0] = 123.0


def test_solver_state_excludes_relational_convergence_metadata() -> None:
    state = _synthetic_state(2.0)

    assert "convergence_value" not in state.__dataclass_fields__
    assert "termination_reason" not in state.__dataclass_fields__


def test_select_irls_trial_accepts_safe_full_without_evaluating_callback() -> None:
    decision = _select_irls_trial(
        committed=_synthetic_state(2.0),
        proposal=_synthetic_state(1.5),
        evaluate_state=lambda alpha: pytest.fail(f"unexpected trial at {alpha}"),
        extended_max_halving=lambda: pytest.fail("unexpected extended budget"),
    )

    assert decision == _IRLSStepDecision(1.0, 0, False, trials_attempted=1)


def test_select_irls_trial_does_not_extend_when_merit_delta_accepts_full() -> None:
    decision = _select_irls_trial(
        committed=_synthetic_state(2.0),
        proposal=_synthetic_state(10.0),
        evaluate_state=lambda alpha: pytest.fail(f"unexpected trial at {alpha}"),
        extended_max_halving=lambda: pytest.fail("unexpected extended budget"),
        merit_delta=lambda candidate, base: -1.0,
    )

    assert decision == _IRLSStepDecision(1.0, 0, False, trials_attempted=1)


def test_select_irls_trial_stops_at_largest_safe_fraction() -> None:
    visited: list[float] = []

    def evaluate(alpha: float) -> _IRLSState:
        visited.append(alpha)
        if alpha != 0.5:
            raise AssertionError("smaller fraction must not be evaluated")
        return _synthetic_state(1.5)

    decision = _select_irls_trial(
        committed=_synthetic_state(2.0),
        proposal=_synthetic_state(10.0),
        evaluate_state=evaluate,
        extended_max_halving=lambda: pytest.fail("unexpected extended budget"),
    )

    assert decision == _IRLSStepDecision(0.5, 1, False, trials_attempted=2)
    assert visited == [0.5]


def test_select_irls_trial_lazily_continues_into_extended_budget() -> None:
    visited: list[float] = []
    extension_calls = 0

    def evaluate(alpha: float) -> _IRLSState:
        visited.append(alpha)
        return _synthetic_state(1.5 if alpha == 0.125 else 10.0)

    def extended_budget() -> int:
        nonlocal extension_calls
        extension_calls += 1
        return 3

    decision = _select_irls_trial(
        committed=_synthetic_state(2.0),
        proposal=_synthetic_state(10.0),
        evaluate_state=evaluate,
        max_halving=1,
        extended_max_halving=extended_budget,
    )

    assert decision == _IRLSStepDecision(0.125, 3, False, trials_attempted=4)
    assert visited == [0.5, 0.25, 0.125]
    assert extension_calls == 1


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("response_scale", [1.0e-24, 1.0, 1.0e24])
def test_poisson_sqrt_halving_budget_is_response_scale_equivariant(
    sign: float,
    response_scale: float,
) -> None:
    eta_scale = np.sqrt(response_scale)
    committed = _synthetic_state(2.0, eta=0.0)
    proposal = _synthetic_state(3.0, eta=sign * 5.0e8 * eta_scale)

    budget = _poisson_sqrt_halving_budget(
        committed=committed,
        proposal=proposal,
        y=np.array([100.0 * response_scale]),
        weights=np.ones(1),
        family=Poisson(),
        link=SqrtLink(),
        default=20,
    )

    assert budget == 46


def test_poisson_sqrt_halving_budget_handles_inactive_zero_and_float_limits() -> None:
    committed = _synthetic_state(2.0, eta=0.0)
    stationary = _synthetic_state(3.0, eta=0.0)
    finite_proposal = _synthetic_state(3.0, eta=1.0)
    infinite_proposal = _synthetic_state(3.0, eta=np.inf)
    common = {
        "committed": committed,
        "family": Poisson(),
        "link": SqrtLink(),
        "default": 20,
    }

    assert (
        _poisson_sqrt_halving_budget(
            **common,
            proposal=stationary,
            y=np.ones(1),
            weights=np.ones(1),
        )
        == 20
    )
    assert (
        _poisson_sqrt_halving_budget(
            **common,
            proposal=finite_proposal,
            y=np.zeros(1),
            weights=np.ones(1),
        )
        == 20
    )
    assert (
        _poisson_sqrt_halving_budget(
            **common,
            proposal=finite_proposal,
            y=np.ones(1),
            weights=np.zeros(1),
        )
        == 20
    )
    assert (
        _poisson_sqrt_halving_budget(
            **common,
            proposal=infinite_proposal,
            y=np.ones(1),
            weights=np.ones(1),
        )
        == 20
    )
    assert (
        _poisson_sqrt_halving_budget(
            **common,
            proposal=_synthetic_state(3.0, eta=np.finfo(float).max),
            y=np.array([np.nextafter(0.0, 1.0)]),
            weights=np.ones(1),
        )
        == 1074
    )


def test_poisson_sqrt_halving_budget_is_exact_type_gated() -> None:
    committed = _synthetic_state(2.0, eta=0.0)
    proposal = _synthetic_state(3.0, eta=1.0e12)
    common = {
        "committed": committed,
        "proposal": proposal,
        "y": np.ones(1),
        "weights": np.ones(1),
        "default": 20,
    }

    assert (
        _poisson_sqrt_halving_budget(
            **common,
            family=Gaussian(),
            link=SqrtLink(),
        )
        == 20
    )
    assert (
        _poisson_sqrt_halving_budget(
            **common,
            family=Poisson(),
            link=PowerLink(0.5),
        )
        == 20
    )


def test_select_irls_trial_never_accepts_underflowed_zero_alpha() -> None:
    visited: list[float] = []

    def reject(alpha: float) -> _IRLSState:
        assert alpha > 0.0
        visited.append(alpha)
        return _synthetic_state(3.0)

    decision = _select_irls_trial(
        committed=_synthetic_state(2.0),
        proposal=_synthetic_state(3.0),
        evaluate_state=reject,
        max_halving=1075,
    )

    assert decision.step_rejected
    assert len(visited) == 1074
    assert visited[-1] == np.nextafter(0.0, 1.0)
    assert decision.trials_attempted == 1075


@pytest.mark.parametrize("response_scale", [1.0e-30, 1.0, 1.0e30])
def test_poisson_sqrt_objective_convergence_ratio_is_response_scale_equivariant(
    response_scale: float,
) -> None:
    objective_scale = _irls_objective_scale(
        y=np.array([response_scale]),
        weights=np.ones(1),
        family=Poisson(),
    )
    ratio = _irls_objective_relative_change(
        objective=0.5 * response_scale,
        previous=2.0 * response_scale,
        objective_scale=objective_scale,
    )

    # 1.5 over (2 + 1e-3) times response scale, invariant to units.
    assert ratio == pytest.approx(1.5 / 2.001)


def test_direct_sqrt_irls_computes_objective_scale_once_per_fit(monkeypatch) -> None:
    import superglm.solvers.irls_direct._fit as irls_direct

    real_scale = irls_direct._irls_objective_scale
    calls = 0

    def counted_scale(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_scale(*args, **kwargs)

    monkeypatch.setattr(irls_direct, "_irls_objective_scale", counted_scale)

    x = np.linspace(-1.0, 1.0, 40)
    dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=len(x), p=1)
    eta = 1.2 + 0.2 * x
    result, _ = irls_direct.fit_irls_direct(
        X=dm,
        y=eta**2,
        weights=np.ones(len(x)),
        family=Poisson(),
        link=SqrtLink(),
        groups=[GroupSlice(name="x", start=0, end=1)],
        lambda2=0.0,
        max_iter=3,
        tol=0.0,
        direct_solve="gram",
        compute_rank_info=False,
        _compute_fit_statistics=False,
        _compute_reml_geometry=False,
        weight_semantics="frequency",
    )

    assert result.n_iter == 3
    assert calls == 1


def test_poisson_sqrt_merit_roundoff_uses_response_units() -> None:
    scale = _irls_objective_scale(
        y=np.array([1.0e-30]),
        weights=np.ones(1),
        family=Poisson(),
    )

    assert _irls_trial_is_unsafe(
        _synthetic_state(3.0e-30),
        _synthetic_state(2.0e-30),
        merit_scale=scale,
    )


def test_nonfinite_proposal_coefficients_can_select_safe_half_step() -> None:
    proposal = _synthetic_state(1.0, beta=np.inf)
    visited: list[float] = []

    def evaluate(alpha: float) -> _IRLSState:
        visited.append(alpha)
        return _synthetic_state(1.5, beta=1.0)

    decision = _select_irls_trial(
        committed=_synthetic_state(2.0),
        proposal=proposal,
        evaluate_state=evaluate,
    )

    assert decision == _IRLSStepDecision(0.5, 1, False, trials_attempted=2)
    assert visited == [0.5]


def test_all_increasing_trials_restore_committed_state_after_twenty_halvings() -> None:
    visited: list[float] = []

    def evaluate(alpha: float) -> _IRLSState:
        visited.append(alpha)
        return _synthetic_state(2.0 + alpha)

    decision = _select_irls_trial(
        committed=_synthetic_state(2.0),
        proposal=_synthetic_state(10.0),
        evaluate_state=evaluate,
        max_halving=20,
    )

    assert decision == _IRLSStepDecision(0.0, 0, True, trials_attempted=21)
    assert visited == [2.0**-depth for depth in range(1, 21)]


def test_trial_guard_rejects_material_increase_but_allows_roundoff_plateau() -> None:
    committed = _synthetic_state(2.0)
    eps = np.finfo(float).eps

    assert not _irls_trial_is_unsafe(_synthetic_state(2.0 - eps), committed)
    assert not _irls_trial_is_unsafe(_synthetic_state(2.0 + 64.0 * eps), committed)
    assert _irls_trial_is_unsafe(_synthetic_state(2.0 + 256.0 * eps), committed)
    assert _irls_trial_is_unsafe(_synthetic_state(2.01), committed)


def test_default_halving_budget_can_recover_a_deep_descent_trial() -> None:
    visited: list[float] = []

    def evaluate(alpha: float) -> _IRLSState:
        visited.append(alpha)
        return _synthetic_state(1.0 if alpha == 2.0**-12 else 3.0)

    decision = _select_irls_trial(
        committed=_synthetic_state(2.0),
        proposal=_synthetic_state(4.0),
        evaluate_state=evaluate,
    )

    assert decision == _IRLSStepDecision(2.0**-12, 12, False, trials_attempted=13)
    assert visited == [2.0**-depth for depth in range(1, 13)]


def test_evaluate_state_can_reuse_a_precomputed_linear_predictor() -> None:
    X = np.array([[1.0], [2.0], [4.0]])
    dm = DesignMatrix([DenseGroupMatrix(X)], n=3, p=1)
    y = np.array([2.0, 5.0, 9.0])
    weights = np.ones(3)
    offset = np.array([0.25, -0.5, 1.0])
    beta = np.array([2.0])
    expected_eta = X[:, 0] * beta[0] - 1.0 + offset

    dm.matvec = lambda values: pytest.fail(f"unexpected matvec for {values}")  # type: ignore[method-assign]
    state = _evaluate_irls_state(
        dm,
        y,
        weights,
        Gaussian(),
        IdentityLink(),
        offset,
        beta,
        intercept=-1.0,
        eta_unclipped=expected_eta.copy(),
    )

    np.testing.assert_array_equal(state.eta_unclipped, expected_eta)
    assert not state.eta_unclipped.flags.writeable


def test_penalty_improving_trial_uses_penalized_deviance_merit() -> None:
    """Wood step halving must allow a raw-deviance increase that reduces D + beta'S beta."""
    committed = _synthetic_state(0.0, penalized_deviance=40.0)
    proposal = _synthetic_state(9.831, penalized_deviance=17.401)

    assert not _irls_trial_is_unsafe(proposal, committed)


def test_stable_composite_merit_accepts_ill_conditioned_penalty_plateau() -> None:
    """Penalty-quadratic cancellation must not manufacture a rejected IRLS step."""
    penalty = np.array(
        [
            [500000.49999999994, 499999.49999999994],
            [499999.49999999994, 500000.49999999994],
        ]
    )
    beta_committed = np.array([0.7071067882576153, -0.7071067741154796])
    beta_proposal = np.array([0.707106788257686, -0.7071067741154089])
    deviance_committed = 31.358012850845732
    deviance_proposal = 31.35801285084573

    def state(beta: np.ndarray, deviance: float) -> _IRLSState:
        eta = _immutable_array(np.zeros(1))
        return _IRLSState(
            beta=_immutable_array(beta),
            intercept=0.0,
            eta_unclipped=eta,
            eta=eta,
            mu=eta,
            deviance=deviance,
            penalized_deviance=float(deviance + beta @ penalty @ beta),
        )

    committed = state(beta_committed, deviance_committed)
    proposal = state(beta_proposal, deviance_proposal)
    assert _irls_trial_is_unsafe(proposal, committed)

    stable_delta = _stable_penalized_deviance_delta(proposal, committed, penalty)
    assert abs(stable_delta) < 1.0e-13
    decision = _select_irls_trial(
        committed=committed,
        proposal=proposal,
        evaluate_state=lambda alpha: pytest.fail(f"unexpected trial at {alpha}"),
        merit_delta=lambda candidate, base: _stable_penalized_deviance_delta(
            candidate,
            base,
            penalty,
        ),
    )

    assert decision == _IRLSStepDecision(1.0, 0, False, trials_attempted=1)


@pytest.mark.parametrize(
    ("committed_penalized", "candidate_penalized"),
    [(10.0, None), (None, 9.0)],
)
def test_trial_guard_rejects_incomparable_merit_definitions(
    committed_penalized: float | None,
    candidate_penalized: float | None,
) -> None:
    committed = _synthetic_state(1.0, penalized_deviance=committed_penalized)
    candidate = _synthetic_state(0.5, penalized_deviance=candidate_penalized)

    assert _irls_trial_is_unsafe(candidate, committed)


def test_direct_ridge_moves_away_from_an_interpolating_unpenalized_state() -> None:
    """A zero-deviance start must not make every positive-penalty proposal unsafe."""
    x = np.linspace(-1.0, 1.0, 21)
    y = 2.0 * x
    penalty = 10.0
    dm = DesignMatrix([DenseGroupMatrix(x)], n=len(x), p=1)

    result, _ = fit_irls_direct(
        X=dm,
        y=y,
        weights=np.ones(len(x)),
        family=Gaussian(),
        link=IdentityLink(),
        groups=[GroupSlice(name="x", start=0, end=1)],
        lambda2=penalty,
        S_override=np.array([[penalty]]),
        beta_init=np.array([2.0]),
        intercept_init=0.0,
        tol=1.0e-12,
        max_iter=10,
        weight_semantics="frequency",
    )

    expected_beta = float((x @ y) / (x @ x + penalty))
    assert result.converged
    assert result.termination_reason == "converged"
    assert result.beta[0] == pytest.approx(expected_beta, rel=1e-12, abs=1e-12)
    assert result.deviance > 0.0


def test_pirls_ridge_moves_away_from_an_interpolating_unpenalized_state() -> None:
    """The composite-penalty solver uses the same Wood penalized-deviance merit."""
    x = np.linspace(-1.0, 1.0, 21)
    y = 2.0 * x
    penalty = 10.0
    result = fit_pirls(
        X=x[:, None],
        y=y,
        weights=np.ones(len(x)),
        family=Gaussian(),
        link=IdentityLink(),
        groups=[GroupSlice(name="x", start=0, end=1)],
        penalty=Ridge(lambda1=penalty),
        beta_init=np.array([2.0]),
        intercept_init=0.0,
        max_iter_outer=20,
        max_iter_inner=50,
        tol=1.0e-10,
        weight_semantics="frequency",
    )

    expected_beta = float((x @ y) / (x @ x + penalty))
    assert result.converged
    assert result.termination_reason == "converged"
    # The BCD Hessian carries its documented 1e-4 conditioning ridge; the
    # regression target here is accepting the penalty-improving move.
    assert result.beta[0] == pytest.approx(expected_beta, rel=1e-4, abs=1e-4)
    assert result.deviance > 0.0


def test_custom_invalid_state_callback_triggers_halving() -> None:
    visited: list[float] = []

    def evaluate(alpha: float) -> _IRLSState:
        visited.append(alpha)
        return _synthetic_state(1.0, eta=0.0)

    decision = _select_irls_trial(
        committed=_synthetic_state(2.0),
        proposal=_synthetic_state(1.0, eta=10.0),
        evaluate_state=evaluate,
        invalid_state=lambda state: bool(state.eta[0] > 5.0),
    )

    assert decision == _IRLSStepDecision(0.5, 1, False, trials_attempted=2)
    assert visited == [0.5]


@pytest.mark.parametrize("max_halving", [0, -1])
def test_select_irls_trial_requires_positive_max_halving(max_halving: int) -> None:
    with pytest.raises(ValueError, match="max_halving"):
        _select_irls_trial(
            committed=_synthetic_state(2.0),
            proposal=_synthetic_state(3.0),
            evaluate_state=lambda alpha: _synthetic_state(alpha),
            max_halving=max_halving,
        )


class _ControlledDevianceGaussian(Gaussian):
    def __init__(self, deviance_for_mean):
        self._deviance_for_mean = deviance_for_mean

    def deviance_unit(self, y: np.ndarray, mu: np.ndarray) -> np.ndarray:
        total = self._deviance_for_mean(float(mu[0]))
        return np.full_like(y, total / len(y), dtype=float)


def _fit_controlled_pirls(
    deviance_for_mean,
    *,
    convergence: str = "deviance",
    trace_run: TraceRun | None = None,
    max_iter_outer: int = 1,
):
    n = 6
    X = np.zeros((n, 1))
    return fit_pirls(
        X,
        np.ones(n),
        np.ones(n),
        _ControlledDevianceGaussian(deviance_for_mean),
        IdentityLink(),
        [GroupSlice(name="x", start=0, end=1)],
        GroupLasso(lambda1=0.01),
        beta_init=np.zeros(1),
        intercept_init=0.0,
        max_iter_outer=max_iter_outer,
        max_iter_inner=1,
        tol=1e-12,
        record_diagnostics=True,
        convergence=convergence,
        trace_run=trace_run,
        weight_semantics="frequency",
    )


def test_pirls_accepts_largest_safe_fixed_endpoint_half_step() -> None:
    def deviance_for_mean(mu: float) -> float:
        if np.isclose(mu, 0.0):
            return 2.0
        if np.isclose(mu, 1.0):
            return 10.0
        if np.isclose(mu, 0.5):
            return 1.5
        raise AssertionError(f"unexpected trial mean {mu}")

    result = _fit_controlled_pirls(deviance_for_mean)

    assert result.intercept == pytest.approx(0.5)
    assert result.deviance == pytest.approx(1.5)
    assert not result.converged
    assert result.iteration_log is not None
    assert result.iteration_log[0].step_halvings == 1
    assert not result.iteration_log[0].step_rejected


def test_pirls_nonfinite_full_trial_can_accept_safe_half_step() -> None:
    def deviance_for_mean(mu: float) -> float:
        if np.isclose(mu, 0.0):
            return 2.0
        if np.isclose(mu, 1.0):
            return np.nan
        if np.isclose(mu, 0.5):
            return 1.5
        raise AssertionError(f"unexpected trial mean {mu}")

    result = _fit_controlled_pirls(deviance_for_mean)

    assert result.intercept == pytest.approx(0.5)
    assert result.deviance == pytest.approx(1.5)
    assert result.iteration_log is not None
    assert result.iteration_log[0].step_halvings == 1
    assert not result.iteration_log[0].step_rejected


def test_pirls_backtracking_reuses_the_endpoint_linear_predictor(monkeypatch) -> None:
    n = 6
    dm = DesignMatrix([DenseGroupMatrix(np.zeros((n, 1)))], n=n, p=1)
    original_matvec = dm.matvec
    matvec_calls = 0

    def counted_matvec(beta: np.ndarray) -> np.ndarray:
        nonlocal matvec_calls
        matvec_calls += 1
        return original_matvec(beta)

    monkeypatch.setattr(dm, "matvec", counted_matvec)
    # Beside a dense column the proximal solver forms X beta about its state
    # centre (issue #430), through ``centred_matvec`` rather than ``dm.matvec``.
    import superglm.solvers.pirls as pirls_module

    original_centred_matvec = pirls_module.centred_matvec

    def counted_centred_matvec(design, beta, center):
        nonlocal matvec_calls
        matvec_calls += 1
        return original_centred_matvec(design, beta, center)

    monkeypatch.setattr(pirls_module, "centred_matvec", counted_centred_matvec)

    def deviance_for_mean(mu: float) -> float:
        if np.isclose(mu, 0.0):
            return 2.0
        if np.isclose(mu, 0.5):
            return 1.5
        return 10.0

    result = fit_pirls(
        dm,
        np.ones(n),
        np.ones(n),
        _ControlledDevianceGaussian(deviance_for_mean),
        IdentityLink(),
        [GroupSlice(name="x", start=0, end=1)],
        GroupLasso(lambda1=0.01),
        beta_init=np.zeros(1),
        intercept_init=0.0,
        max_iter_outer=1,
        max_iter_inner=1,
        tol=1e-12,
        weight_semantics="frequency",
    )

    assert result.intercept == pytest.approx(0.5)
    # Initial evaluation, working residual, and proposal evaluation, by either
    # product. The fixed-endpoint line-search trial must not multiply X by beta again.
    assert matvec_calls == 3


@pytest.mark.parametrize("convergence", ["deviance", "coefficients"])
def test_pirls_rejects_all_unsafe_trials_without_false_convergence(convergence: str) -> None:
    def deviance_for_mean(mu: float) -> float:
        return 2.0 if np.isclose(mu, 0.0) else 10.0

    result = _fit_controlled_pirls(deviance_for_mean, convergence=convergence)

    np.testing.assert_array_equal(result.beta, np.zeros(1))
    assert result.intercept == 0.0
    assert result.deviance == pytest.approx(2.0)
    assert not result.converged
    assert result.iteration_log is not None
    assert len(result.iteration_log) == 1
    assert result.iteration_log[0].step_halvings == 0
    assert result.iteration_log[0].step_rejected


def test_pirls_rejected_proposal_does_not_select_restored_zero_group() -> None:
    x = np.linspace(-1.0, 1.0, 6)[:, None]

    def deviance_for_mean(mu: float) -> float:
        return 2.0 if np.isclose(mu, 0.0) else 10.0

    result = fit_pirls(
        x,
        x[:, 0],
        np.ones(len(x)),
        _ControlledDevianceGaussian(deviance_for_mean),
        IdentityLink(),
        [GroupSlice(name="x", start=0, end=1)],
        GroupLasso(lambda1=0.01),
        beta_init=np.zeros(1),
        intercept_init=0.0,
        max_iter_outer=1,
        max_iter_inner=1,
        tol=1e-12,
        record_diagnostics=True,
        weight_semantics="frequency",
    )

    np.testing.assert_array_equal(result.beta, np.zeros(1))
    assert result.iteration_log is not None
    assert result.iteration_log[0].step_rejected
    assert result.rank_info is not None
    assert result.rank_info.selected_group_names == ()
    assert result.rank_info.selected_columns.size == 0
    assert result.effective_df == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("outcome", "expected_alpha", "expected_attempts", "expected_committed_state"),
    [
        ("full", 1.0, 1, 2),
        ("half", 0.5, 2, 3),
        ("reject", 0.0, 21, 1),
    ],
)
def test_pirls_trace_decision_commits_an_evaluated_state(
    outcome: str,
    expected_alpha: float,
    expected_attempts: int,
    expected_committed_state: int,
) -> None:
    def deviance_for_mean(mu: float) -> float:
        if np.isclose(mu, 0.0):
            return 2.0
        if outcome == "full":
            return 1.0
        if outcome == "half" and np.isclose(mu, 0.5):
            return 1.5
        return 10.0

    sink = MemoryTraceSink()
    result = _fit_controlled_pirls(
        deviance_for_mean,
        trace_run=TraceRun(f"pirls-{outcome}", sink=sink, clock=lambda: 0.0),
    )

    evaluations = [event for event in sink.events if event.event_kind == "evaluation"]
    decisions = [event for event in sink.events if event.event_kind == "step_decision"]
    commits = [event for event in sink.events if event.event_kind == "state_commit"]
    assert len(decisions) == 1
    decision = decisions[0]
    terminal_commit = commits[-1]
    evaluated_ids = {event.payload["state_id"] for event in evaluations}

    assert decision.payload["base_state_id"] == 1
    assert decision.payload["proposal_state_id"] == 2
    assert decision.payload["accepted_alpha"] == expected_alpha
    assert decision.payload["trials_attempted"] == expected_attempts
    assert decision.payload["committed_state_id"] == expected_committed_state
    assert terminal_commit.payload["state_id"] == expected_committed_state
    assert all(commit.payload["state_id"] in evaluated_ids for commit in commits)
    assert result.state_id == expected_committed_state
    assert result.iteration_log is not None
    row = result.iteration_log[-1]
    assert row.base_state_id == 1
    assert row.proposal_state_id == 2
    assert row.committed_state_id == expected_committed_state
    assert row.trials_attempted == expected_attempts
    if outcome == "reject":
        assert not decision.payload["fit_converged"]
        assert not result.converged


def test_pirls_evaluation_trace_labels_trial_alpha_without_acceptance_claim() -> None:
    sink = MemoryTraceSink()
    _fit_controlled_pirls(
        lambda mu: 2.0 if np.isclose(mu, 0.0) else 10.0,
        trace_run=TraceRun("pirls-trial-alpha", sink=sink),
    )

    trial = next(
        event
        for event in sink.events
        if event.event_kind == "evaluation" and event.payload["phase"] == "line_search_trial"
    )
    assert trial.payload["trial_alpha"] == pytest.approx(0.5)
    assert trial.payload["penalized_deviance"] is not None
    assert "accepted_alpha" not in trial.payload


def test_pirls_trace_links_each_iteration_to_the_previous_commit() -> None:
    sink = MemoryTraceSink()
    result = _fit_controlled_pirls(
        lambda mu: 4.0 if np.isclose(mu, 0.0) else 2.0,
        trace_run=TraceRun("pirls-lineage", sink=sink),
        max_iter_outer=2,
    )

    decisions = [event for event in sink.events if event.event_kind == "step_decision"]
    assert len(decisions) == 2
    assert decisions[1].payload["base_state_id"] == decisions[0].payload["committed_state_id"]
    assert result.state_id == decisions[1].payload["committed_state_id"]
    assert result.converged


def test_pirls_null_trace_does_not_change_results_or_evaluation_count() -> None:
    counts: list[int] = []
    results = []
    for trace_run in (
        None,
        TraceRun("disabled", sink=NullTraceSink()),
        TraceRun("enabled", sink=MemoryTraceSink()),
    ):
        count = 0

        def deviance_for_mean(mu: float) -> float:
            nonlocal count
            count += 1
            return 2.0 if np.isclose(mu, 0.0) else 1.5

        results.append(_fit_controlled_pirls(deviance_for_mean, trace_run=trace_run))
        counts.append(count)

    assert counts == [counts[0]] * 3
    for result in results[1:]:
        np.testing.assert_array_equal(results[0].beta, result.beta)
        assert results[0].intercept == result.intercept
        assert results[0].deviance == result.deviance
        assert results[0].converged == result.converged
    assert results[0].state_id is None
    assert results[1].state_id is None
    assert results[2].state_id is not None


def test_pirls_convergence_claim_uses_the_committed_state_identity() -> None:
    sink = MemoryTraceSink()
    result = _fit_controlled_pirls(
        lambda mu: 2.0,
        trace_run=TraceRun("pirls-converged", sink=sink),
    )

    decision = next(event for event in sink.events if event.event_kind == "step_decision")
    commit = [event for event in sink.events if event.event_kind == "state_commit"][-1]
    assert result.converged
    assert decision.payload["fit_converged"]
    assert decision.payload["committed_state_id"] == result.state_id
    assert commit.payload["state_id"] == result.state_id
    assert commit.payload["fit_converged"]
    assert commit.payload["convergence_value"] == pytest.approx(0.0)


def _fit_controlled_direct(
    deviance_for_mean,
    *,
    convergence: str = "deviance",
    trace_run: TraceRun | None = None,
    max_iter: int = 1,
):
    n = 6
    X = np.zeros((n, 1))
    result, _ = fit_irls_direct(
        X,
        np.ones(n),
        np.ones(n),
        _ControlledDevianceGaussian(deviance_for_mean),
        IdentityLink(),
        [GroupSlice(name="x", start=0, end=1)],
        lambda2=0.0,
        beta_init=np.zeros(1),
        intercept_init=0.0,
        max_iter=max_iter,
        tol=1e-12,
        record_diagnostics=True,
        convergence=convergence,
        trace_run=trace_run,
        weight_semantics="frequency",
    )
    return result


def test_direct_accepts_largest_safe_fixed_endpoint_half_step_from_iteration_one() -> None:
    def deviance_for_mean(mu: float) -> float:
        if np.isclose(mu, 0.0):
            return 2.0
        if np.isclose(mu, 1.0):
            return 10.0
        if np.isclose(mu, 0.5):
            return 1.5
        raise AssertionError(f"unexpected trial mean {mu}")

    result = _fit_controlled_direct(deviance_for_mean)

    assert result.intercept == pytest.approx(0.5)
    assert result.deviance == pytest.approx(1.5)
    assert not result.converged
    assert result.iteration_log is not None
    assert result.iteration_log[0].step_halvings == 1
    assert not result.iteration_log[0].step_rejected


def test_direct_nonfinite_full_trial_can_accept_safe_half_step() -> None:
    def deviance_for_mean(mu: float) -> float:
        if np.isclose(mu, 0.0):
            return 2.0
        if np.isclose(mu, 1.0):
            return np.nan
        if np.isclose(mu, 0.5):
            return 1.5
        raise AssertionError(f"unexpected trial mean {mu}")

    result = _fit_controlled_direct(deviance_for_mean)

    assert result.intercept == pytest.approx(0.5)
    assert result.deviance == pytest.approx(1.5)
    assert result.iteration_log is not None
    assert result.iteration_log[0].step_halvings == 1
    assert not result.iteration_log[0].step_rejected


def test_direct_backtracking_reuses_the_endpoint_linear_predictor(monkeypatch) -> None:
    import superglm.solvers.irls_direct._fit as irls_direct_module

    n = 6
    dm = DesignMatrix([DenseGroupMatrix(np.zeros((n, 1)))], n=n, p=1)
    original_matvec = dm.matvec
    original_centred = irls_direct_module.centred_matvec
    matvec_calls = 0

    def counted_matvec(beta: np.ndarray) -> np.ndarray:
        nonlocal matvec_calls
        matvec_calls += 1
        return original_matvec(beta)

    def counted_centred(design, beta, center):
        # the centred PIRLS state forms eta about its fixed centre (design §3.8)
        nonlocal matvec_calls
        matvec_calls += 1
        return original_centred(design, beta, center)

    monkeypatch.setattr(dm, "matvec", counted_matvec)
    monkeypatch.setattr(irls_direct_module, "centred_matvec", counted_centred)

    def deviance_for_mean(mu: float) -> float:
        if np.isclose(mu, 0.0):
            return 2.0
        if np.isclose(mu, 0.5):
            return 1.5
        return 10.0

    result, _ = fit_irls_direct(
        dm,
        np.ones(n),
        np.ones(n),
        _ControlledDevianceGaussian(deviance_for_mean),
        IdentityLink(),
        [GroupSlice(name="x", start=0, end=1)],
        lambda2=0.0,
        beta_init=np.zeros(1),
        intercept_init=0.0,
        max_iter=1,
        tol=1e-12,
        weight_semantics="frequency",
    )

    assert result.intercept == pytest.approx(0.5)
    # Initial and proposal evaluation only. The line-search trial reuses the
    # predictor direction between those two immutable endpoint states.
    assert matvec_calls == 2


@pytest.mark.parametrize("convergence", ["deviance", "coefficients"])
def test_direct_rejects_all_unsafe_trials_without_false_convergence(convergence: str) -> None:
    def deviance_for_mean(mu: float) -> float:
        return 2.0 if np.isclose(mu, 0.0) else 10.0

    result = _fit_controlled_direct(deviance_for_mean, convergence=convergence)

    np.testing.assert_array_equal(result.beta, np.zeros(1))
    assert result.intercept == 0.0
    assert result.deviance == pytest.approx(2.0)
    assert not result.converged
    assert result.iteration_log is not None
    assert len(result.iteration_log) == 1
    assert result.iteration_log[0].step_halvings == 0
    assert result.iteration_log[0].step_rejected


@pytest.mark.parametrize(
    ("outcome", "expected_alpha", "expected_attempts", "expected_committed_state"),
    [
        ("full", 1.0, 1, 2),
        ("half", 0.5, 2, 3),
        ("reject", 0.0, 21, 1),
    ],
)
def test_direct_trace_decision_commits_an_evaluated_state(
    outcome: str,
    expected_alpha: float,
    expected_attempts: int,
    expected_committed_state: int,
) -> None:
    def deviance_for_mean(mu: float) -> float:
        if np.isclose(mu, 0.0):
            return 2.0
        if outcome == "full":
            return 1.0
        if outcome == "half" and np.isclose(mu, 0.5):
            return 1.5
        return 10.0

    sink = MemoryTraceSink()
    result = _fit_controlled_direct(
        deviance_for_mean,
        trace_run=TraceRun(f"direct-{outcome}", sink=sink, clock=lambda: 0.0),
    )

    evaluations = [event for event in sink.events if event.event_kind == "evaluation"]
    decision = next(event for event in sink.events if event.event_kind == "step_decision")
    commits = [event for event in sink.events if event.event_kind == "state_commit"]
    evaluated_ids = {event.payload["state_id"] for event in evaluations}
    assert decision.payload["base_state_id"] == 1
    assert decision.payload["proposal_state_id"] == 2
    assert decision.payload["accepted_alpha"] == expected_alpha
    assert decision.payload["trials_attempted"] == expected_attempts
    assert decision.payload["committed_state_id"] == expected_committed_state
    assert commits[-1].payload["state_id"] == expected_committed_state
    assert all(commit.payload["state_id"] in evaluated_ids for commit in commits)
    assert result.state_id == expected_committed_state
    assert result.iteration_log is not None
    row = result.iteration_log[-1]
    assert row.base_state_id == 1
    assert row.proposal_state_id == 2
    assert row.committed_state_id == expected_committed_state
    assert row.trials_attempted == expected_attempts
    if outcome == "reject":
        assert not decision.payload["fit_converged"]
        assert not result.converged


def test_direct_evaluation_trace_labels_trial_alpha_without_acceptance_claim() -> None:
    sink = MemoryTraceSink()
    _fit_controlled_direct(
        lambda mu: 2.0 if np.isclose(mu, 0.0) else 10.0,
        trace_run=TraceRun("direct-trial-alpha", sink=sink),
    )

    trial = next(
        event
        for event in sink.events
        if event.event_kind == "evaluation" and event.payload["phase"] == "line_search_trial"
    )
    assert trial.payload["trial_alpha"] == pytest.approx(0.5)
    assert trial.payload["penalized_deviance"] is not None
    assert "accepted_alpha" not in trial.payload


def test_noncanonical_direct_fit_commits_monotone_penalized_merit() -> None:
    """A difficult Poisson-sqrt fit must not publish legacy uphill steps."""
    rng = np.random.default_rng(10_001)
    n, p = 250, 3
    X = rng.normal(scale=0.6, size=(n, p))
    beta_true = rng.normal(scale=0.2, size=p)
    mu = (1.5 + X @ beta_true) ** 2
    y = rng.poisson(mu)
    beta_init = rng.normal(scale=2.5, size=p)
    intercept_init = float(rng.normal(scale=2.5))
    penalty = 0.01 * np.eye(p)
    dm = DesignMatrix([DenseGroupMatrix(X)], n=n, p=p)
    sink = MemoryTraceSink()

    result, _ = fit_irls_direct(
        dm,
        y,
        np.ones(n),
        Poisson(),
        SqrtLink(),
        [GroupSlice(name="x", start=0, end=p)],
        lambda2=0.01,
        S_override=penalty,
        beta_init=beta_init,
        intercept_init=intercept_init,
        max_iter=20,
        tol=1e-9,
        trace_run=TraceRun("poisson-sqrt-monotone", sink=sink),
        weight_semantics="frequency",
    )

    decisions = [event for event in sink.events if event.event_kind == "step_decision"]
    commits = [event for event in sink.events if event.event_kind == "state_commit"]
    merits = np.array([event.payload["penalized_deviance"] for event in commits])
    tolerance = 64.0 * np.finfo(float).eps * np.maximum(1.0, np.abs(merits[:-1]))

    assert result.converged
    assert any(0.0 < event.payload["accepted_alpha"] < 1.0 for event in decisions)
    assert np.all(np.diff(merits) <= tolerance)


def test_direct_null_trace_does_not_change_results_or_evaluation_count() -> None:
    counts: list[int] = []
    results = []
    for trace_run in (None, TraceRun("direct-disabled", sink=NullTraceSink())):
        count = 0

        def deviance_for_mean(mu: float) -> float:
            nonlocal count
            count += 1
            return 2.0 if np.isclose(mu, 0.0) else 1.5

        results.append(_fit_controlled_direct(deviance_for_mean, trace_run=trace_run))
        counts.append(count)

    assert counts[0] == counts[1]
    np.testing.assert_array_equal(results[0].beta, results[1].beta)
    assert results[0].intercept == results[1].intercept
    assert results[0].deviance == results[1].deviance
    assert results[0].converged == results[1].converged
    assert results[0].state_id is None
    assert results[1].state_id is None


@pytest.mark.pins_behaviour
def test_direct_convergence_claim_uses_the_committed_state_identity() -> None:
    """Pins that a converged fit's final trace events record the same state identity that the result publishes."""
    sink = MemoryTraceSink()
    result = _fit_controlled_direct(
        lambda mu: 2.0,
        trace_run=TraceRun("direct-converged", sink=sink),
        max_iter=2,  # Iteration 1 still moves the mean from 0 to 1.
    )

    decision = [event for event in sink.events if event.event_kind == "step_decision"][-1]
    commit = [event for event in sink.events if event.event_kind == "state_commit"][-1]
    assert result.converged
    assert decision.payload["fit_converged"]
    assert decision.payload["committed_state_id"] == result.state_id
    assert commit.payload["state_id"] == result.state_id
    assert commit.payload["fit_converged"]
    assert commit.payload["convergence_value"] == pytest.approx(0.0)


def test_stable_delta_omits_quadratic_when_penalty_matvec_is_none() -> None:
    """With no quadratic penalty the delta is a plain deviance difference."""
    committed = _synthetic_state(0.0, beta=-0.5, penalized_deviance=40.0)
    proposal = _synthetic_state(0.0, beta=0.25, penalized_deviance=17.0)
    delta = _stable_penalized_deviance_delta(proposal, committed)
    assert delta == pytest.approx(proposal.deviance - committed.deviance, abs=1e-15)


def test_stable_delta_includes_nonsmooth_penalty_term() -> None:
    """A non-quadratic penalty enters as two pre-scaled fsum terms."""
    committed = _synthetic_state(0.0, beta=-0.5, penalized_deviance=40.0)
    proposal = _synthetic_state(0.0, beta=0.25, penalized_deviance=17.0)

    def nonsmooth(beta: np.ndarray) -> float:
        return 2.0 * float(np.abs(beta).sum())

    delta = _stable_penalized_deviance_delta(proposal, committed, nonsmooth_penalty=nonsmooth)
    expected = (
        proposal.deviance
        - committed.deviance
        + nonsmooth(proposal.beta)
        - nonsmooth(committed.beta)
    )
    assert delta == pytest.approx(expected, abs=1e-15)
    # The two betas differ in L1, so an implementation that ignored
    # ``nonsmooth_penalty`` would return the bare deviance difference instead.
    assert expected != pytest.approx(proposal.deviance - committed.deviance, abs=1e-15)


def test_stable_delta_combines_quadratic_and_nonsmooth_terms() -> None:
    """Both penalty terms compose in a single fsum."""
    penalty = np.array([[2.0, 0.0], [0.0, 3.0]])
    committed_beta = np.array([0.25, -0.5])
    proposal_beta = np.array([0.5, -0.125])

    def state(beta: np.ndarray, deviance: float) -> _IRLSState:
        eta = _immutable_array(np.zeros(1))
        return _IRLSState(
            beta=_immutable_array(beta),
            intercept=0.0,
            eta_unclipped=eta,
            eta=eta,
            mu=eta,
            deviance=deviance,
            penalized_deviance=float(deviance + beta @ penalty @ beta),
        )

    def nonsmooth(beta: np.ndarray) -> float:
        return 2.0 * float(np.abs(beta).sum())

    committed = state(committed_beta, 10.0)
    proposal = state(proposal_beta, 9.0)
    delta = _stable_penalized_deviance_delta(
        proposal, committed, penalty, nonsmooth_penalty=nonsmooth
    )
    expected = (
        9.0
        - 10.0
        + proposal_beta @ penalty @ proposal_beta
        - committed_beta @ penalty @ committed_beta
        + nonsmooth(proposal_beta)
        - nonsmooth(committed_beta)
    )
    assert delta == pytest.approx(expected, rel=1e-12)


def test_pirls_merit_convention_matches_stable_delta() -> None:
    """The delta must reproduce pirls's merit: D + beta'S beta + 2 * penalty.eval."""
    penalty_matrix = np.array(
        [
            [500000.49999999994, 499999.49999999994],
            [499999.49999999994, 500000.49999999994],
        ]
    )
    beta_committed = np.array([0.7071067882576153, -0.7071067741154796])
    beta_proposal = np.array([0.707106788257686, -0.7071067741154089])
    deviance_committed = 31.358012850845732
    deviance_proposal = 31.35801285084573

    def selection(beta: np.ndarray) -> float:
        return 2.0 * 0.05 * float(np.linalg.norm(beta))

    def state(beta: np.ndarray, deviance: float) -> _IRLSState:
        eta = _immutable_array(np.zeros(1))
        return _IRLSState(
            beta=_immutable_array(beta),
            intercept=0.0,
            eta_unclipped=eta,
            eta=eta,
            mu=eta,
            deviance=deviance,
            penalized_deviance=float(deviance + beta @ penalty_matrix @ beta + selection(beta)),
        )

    committed = state(beta_committed, deviance_committed)
    proposal = state(beta_proposal, deviance_proposal)

    # The raw comparison rejects this safe terminal step.
    assert _irls_trial_is_unsafe(proposal, committed)

    delta = _stable_penalized_deviance_delta(
        proposal, committed, penalty_matrix, nonsmooth_penalty=selection
    )
    assert abs(delta) < 1.0e-13

    decision = _select_irls_trial(
        committed=committed,
        proposal=proposal,
        evaluate_state=lambda alpha: pytest.fail(f"unexpected trial at {alpha}"),
        merit_delta=lambda candidate, base: _stable_penalized_deviance_delta(
            candidate, base, penalty_matrix, nonsmooth_penalty=selection
        ),
    )
    assert decision == _IRLSStepDecision(1.0, 0, False, trials_attempted=1)


@pytest.mark.parametrize("rows_at_once", [1, 1 << 16])
@pytest.mark.parametrize("zero", [0, 1])
@pytest.mark.parametrize("family, settled", [(Gaussian(), False), (Poisson(), True)])
def test_only_a_bounded_mean_may_still_move_toward_a_zero_response(
    family, settled, zero, rows_at_once, monkeypatch
) -> None:
    """A Gaussian fit would claim convergence while a row's mean still moves toward a zero response.
    A Poisson fit would fail to stop while a row's mean moves toward 0, an edge it cannot reach.
    """
    monkeypatch.setattr(irls_state, "_ROWS_AT_ONCE", rows_at_once)
    y = np.roll([0.0, 2.0], zero)
    means = tuple(np.roll([mean, 2.0], zero) for mean in (0.8, 0.9, 1.0))
    assert _irls_means_settled(y, np.ones(2), family, means, 1e-8) == settled
