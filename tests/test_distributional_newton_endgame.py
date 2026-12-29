"""Newton-endgame primitives and their integration into the smoothing loop.

The fits budgets measured at the strict and practical EFS stops are recorded
in ``test_budget_is_no_worse_than_practical_efs``.
"""

from __future__ import annotations

import dataclasses
import math
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from superglm import SuperLSS, s
from superglm.distributional import GaussianLS, NegativeBinomialLS, Predictor, TweedieLSS
from superglm.distributional.layout import with_held
from superglm.distributional.model import fit_dense_distributional
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverConfig
from superglm.distributional.serialization import pickle_state
from superglm.distributional.smoothing.newton import (
    bfgs_direction,
    bfgs_update,
    bracket_beyond_cap,
    newton_direction,
    should_hand_off,
)
from superglm.distributional.smoothing.objective import joint_laplace_objective
from superglm.distributional.weights import WeightContract
from superglm.features import Spline
from tests._laml_oracle import probe_fit
from tests.test_distributional_endpoint_direction import (
    _cap_start,
    _GammaWithoutDirection,
    _linear_x_fixture,
    _mean_predictor,
    _tweedie_response,
)
from tests.test_distributional_laml_derivatives import _interior_case, _interior_data


def test_newton_direction_is_descent_and_capped() -> None:
    g = np.array([0.4, -0.2, 0.05])
    # indefinite third direction
    h = np.array([[2.0, 0.3, 0.0], [0.3, 1.0, 0.0], [0.0, 0.0, -0.5]])
    step, ridge = newton_direction(g, h, np.array([True, True, True]), max_log_step=5.0)
    assert ridge > 0.0  # perturbed to positive definite
    assert float(g @ step) < 0.0  # descent
    assert np.max(np.abs(step)) <= 5.0
    step2, ridge2 = newton_direction(g[:2], h[:2, :2], np.array([True, True]), max_log_step=0.1)
    assert ridge2 == 0.0 and np.max(np.abs(step2)) == pytest.approx(0.1)  # proportional cap
    frozen, _ = newton_direction(g, h, np.array([True, False, True]), max_log_step=5.0)
    assert frozen[1] == 0.0


def test_newton_direction_modifies_only_the_indefinite_directions() -> None:
    # Q |Lambda| Q' (Gill, Murray and Wright): the positive direction keeps its full
    # Newton step; a ridge large enough to make the block definite would damp it too.
    g = np.array([0.4, 0.05])
    step, raised = newton_direction(
        g, np.diag([2.0, -0.5]), np.array([True, True]), max_log_step=5.0
    )
    assert step == pytest.approx([-0.2, -0.1], rel=1e-12)
    assert raised == pytest.approx(1.0, rel=1e-12)
    coupled = np.array([[1.0, 2.0], [2.0, 1.0]])  # eigenvalues 3 and -1
    values, vectors = np.linalg.eigh(coupled)
    expected = -(vectors @ ((vectors.T @ g) / np.abs(values)))
    step, raised = newton_direction(g, coupled, np.array([True, True]), max_log_step=5.0)
    assert step == pytest.approx(expected, rel=1e-12) and float(g @ step) < 0.0
    assert raised == pytest.approx(2.0, rel=1e-12)


def test_bfgs_update_keeps_positive_definiteness_under_bad_curvature() -> None:
    B = np.eye(2)
    s = np.array([0.1, -0.05])
    yv = np.array([-0.3, 0.2])  # s'y < 0
    B2 = bfgs_update(B, s, yv)
    assert np.all(np.linalg.eigvalsh(B2) > 0.0)
    step = bfgs_direction(np.array([1.0, 1.0]), B2, np.array([True, True]), max_log_step=5.0)
    assert float(np.array([1.0, 1.0]) @ step) < 0.0


def test_bfgs_update_reads_no_curvature_from_a_coordinate_that_did_not_move() -> None:
    """A held term's gradient rounding stays out of the block that steps.

    Two smoothing parameters step beside one held at its cap, whose inverse
    curvature the memory holds at the modified-Newton floor, 1e8. The held
    term's gradient, which vanishes at the cap, moves by 6e-8 of rounding. The
    stepping block is updated as if it were alone, and the held entry keeps its
    value. Mutation check: with the held change in the pair, the second term's
    inverse curvature goes from 62 to 584, so its next step is nine times too long.
    """
    hessian = np.array([[0.94, 9.6e-4, 0.0], [9.6e-4, 1.72e-2, 0.0], [0.0, 0.0, 1.0e-8]])
    inverse = np.linalg.inv(hessian)
    step = np.array([3.3e-6, 1.641e-3, 0.0])
    change = np.array([[0.90, 1.1e-3], [1.1e-3, 1.60e-2]]) @ step[:2]
    alone = bfgs_update(inverse[:2, :2], step[:2], change)

    assert alone[1, 1] == pytest.approx(62.5, rel=1.0e-2)
    for rounding in (6.0e-8, -6.0e-8):
        updated = bfgs_update(inverse, step, np.append(change, rounding))
        assert updated[:2, :2] == pytest.approx(alone, rel=1.0e-12)
        assert updated[2, 2] == inverse[2, 2]
        assert not updated[:2, 2].any()


def test_should_hand_off_rules() -> None:
    cfg = DistributionalEFSConfig(outer="efs+newton", handoff_step=0.5, handoff_iterations=10)
    assert should_hand_off(None, max_accepted_step=0.4, iterations=2, config=cfg)
    assert not should_hand_off(None, max_accepted_step=2.0, iterations=2, config=cfg)
    assert should_hand_off(None, max_accepted_step=2.0, iterations=10, config=cfg)
    for reason in (
        "lambda_change",
        "objective_plateau",
        "practical_plateau",
        "objective_rejected",
        "max_iterations",
        "lambda_cap_unresolved",
    ):
        assert should_hand_off(reason, max_accepted_step=3.0, iterations=1, config=cfg)
    for reason in ("fixed_only", "coefficient_not_converged", "endpoint_revalidation_failed"):
        assert not should_hand_off(reason, max_accepted_step=0.0, iterations=1, config=cfg)
    assert not should_hand_off(
        "lambda_change",
        max_accepted_step=0.0,
        iterations=1,
        config=DistributionalEFSConfig(outer="efs"),
    )


def test_bracket_beyond_cap_finds_the_root_in_log_tau() -> None:
    # phi(u) = dF/dtau as a function of u = log(lambda/lambda_cap) in [0, log_span]; root at u = 2.3
    calls = []

    def phi(u):
        calls.append(u)
        return -(u - 2.3)

    out = bracket_beyond_cap(
        phi_at_cap=phi(0.0), phi_at_endpoint=-1.0, evaluate=phi, log_span=math.log(1e4)
    )
    assert out.found and abs(out.log_lambda_ratio - 2.3) < 1e-3 and len(calls) <= 13
    none = bracket_beyond_cap(
        phi_at_cap=0.5, phi_at_endpoint=0.2, evaluate=lambda u: 0.5, log_span=math.log(1e4)
    )
    assert not none.found and none.evaluations == 0


@pytest.mark.parametrize("multiplier", (1.0, 1.0e-11, 1.0e11))
def test_bracket_beyond_cap_root_decision_is_invariant_to_derivative_units(
    multiplier: float,
) -> None:
    def phi(u: float) -> float:
        return multiplier * (1.0 - u)

    out = bracket_beyond_cap(
        phi_at_cap=phi(0.0),
        phi_at_endpoint=phi(2.0),
        evaluate=phi,
        log_span=2.0,
    )

    assert out.found
    assert out.log_lambda_ratio == pytest.approx(1.0, abs=1.0e-3)


def test_bracket_beyond_cap_does_not_accept_small_positive_far_derivative() -> None:
    def phi(u: float) -> float:
        return 1.0e-11 * (3.0 - u)

    out = bracket_beyond_cap(
        phi_at_cap=phi(0.0),
        # The endpoint direction says the finite optimum lies beyond the cap;
        # the searched span still ends before this curve's root.
        phi_at_endpoint=-1.0,
        evaluate=phi,
        log_span=2.0,
    )

    assert not out.found
    assert out.log_lambda_ratio is None
    assert out.bracket == pytest.approx((0.0, 2.0))


# --- The endgame inside the loop ---------------------------------------------


def _fit_smoothing(kind: str, *, outer: str, family=None, **efs_overrides):
    """Fit the interior fixture with the given outer method."""
    frame, y, default_family, predictors = _interior_data(kind)
    efs = {"max_iterations": 250, "practical_convergence": False, "outer": outer}
    efs.update(efs_overrides)
    model = fit_dense_distributional(
        frame,
        y,
        family=default_family if family is None else family,
        predictors=predictors,
        weight_contract=WeightContract("prior"),
        config=DenseSolverConfig(max_iterations=500, tolerance=1.0e-11),
        efs_config=DistributionalEFSConfig(**efs),
        retain_rows=True,
    )
    smoothing = model.smoothing
    assert smoothing is not None
    return smoothing


def _efs_stop(kind: str, **cfg):
    """Strict (or practical) EFS result at the Fellner-Schall fixed point, outer="efs"."""
    return _fit_smoothing(kind, outer="efs", **cfg)


def _newton_stop(kind: str, *, family=None, **cfg):
    """The same problem under outer="efs+newton"."""
    return _fit_smoothing(kind, outer="efs+newton", family=family, **cfg)


def _finish_stop(kind: str, **cfg):
    """The same problem under the default schedule, outer="efs+finish"."""
    return _fit_smoothing(kind, outer="efs+finish", practical_convergence=True, **cfg)


def _face_components(result) -> tuple[str, ...]:
    face = result.terminal_fit.coefficient_face
    return () if face is None else face.component_names


def _scipy_optimum(kind: str, start) -> dict[str, float]:
    """Minimise the LAML objective with L-BFGS-B and tight warm refits (the ``optimum_cost`` oracle).

    Optimises over log smoothing parameters and held unpenalised scale coefficients, scaled in
    standard-error units and held fixed in each inner refit.
    """
    family, layout, y, plan, lambdas, fit, config, _session = _interior_case(kind, "fisher")
    layout = with_held(layout, family, plan.weights.values, scales=True)
    names, held = list(lambdas), list(layout.held)
    units = np.linalg.cholesky(np.asarray(fit.terminal_pseudo_inverse())[np.ix_(held, held)])
    x0 = np.array([*(math.log(start[name]) for name in names), *np.zeros(len(held))])

    def unpack(x):
        return {name: float(math.exp(x[k])) for k, name in enumerate(names)}

    def f(x):
        values, begun = unpack(x), fit.coefficients.copy()
        begun[held] += units @ x[len(names) :]
        moved = dataclasses.replace(fit, coefficients=begun)
        try:
            probe = probe_fit(family, layout, y, plan, values, moved, config)
        except RuntimeError:
            return 1.0e30
        return joint_laplace_objective(probe, layout=layout, lambdas=values)

    def g(x, h=0.01):
        out = np.empty_like(x)
        for i in range(x.size):
            central = []
            for step in (h, 0.5 * h):
                xp, xm = x.copy(), x.copy()
                xp[i] += step
                xm[i] -= step
                central.append((f(xp) - f(xm)) / (2.0 * step))
            out[i] = (4.0 * central[1] - central[0]) / 3.0
        return out

    # The Richardson gradient bottoms out near 1e-6, so a gtol of 1e-10 was never met and
    # L-BFGS-B stopped only when its line search failed, after up to nine times the probe
    # fits. On every iterate the distance to the optimum stayed within 1.2 |g|_inf, so
    # gtol 1e-5 leaves the reference a tenth of the 1e-4 bar it is judged against.
    res = minimize(
        f, x0, jac=g, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-16, "gtol": 1e-5}
    )
    # Objective rounding can stop L-BFGS-B's line search before gtol; checking the gradient
    # directly keeps the reference within 5e-5 (half the 1e-4 bar) however the search ends.
    assert np.max(np.abs(res.jac)) < 4.0e-5, res.message
    return unpack(res.x)


def _linear_effect_config(outer: str) -> tuple[DenseSolverConfig, DistributionalEFSConfig]:
    """The settings the endpoint tests fit with (``fit_reml`` values)."""
    return (
        DenseSolverConfig(max_iterations=150, tolerance=1.0e-9, coefficient_curvature="observed"),
        DistributionalEFSConfig(
            max_iterations=120, tolerance=1.0e-6, practical_convergence=False, outer=outer
        ),
    )


def _tweedie_linear_effect_fit(*, outer: str):
    frame, mu = _linear_x_fixture(seed=6)
    y = _tweedie_response(mu, seed=6)
    solver, efs = _linear_effect_config(outer)
    model = fit_dense_distributional(
        frame,
        y,
        family=TweedieLSS(),
        predictors=(_mean_predictor(), Predictor("dispersion", {}), Predictor("power", {})),
        weight_contract=WeightContract("prior"),
        lambdas=_cap_start(),
        config=solver,
        efs_config=efs,
        retain_rows=True,
    )
    smoothing = model.smoothing
    assert smoothing is not None
    return smoothing


def _nb2_linear_effect_fit(*, seed: int, outer: str):
    """NB2 cap-start fixture with n = 4,000 and an exactly linear ``x`` effect."""
    rng = np.random.default_rng(seed)
    n = 4000
    x = rng.uniform(-1.0, 1.0, n)
    w = rng.uniform(-1.0, 1.0, n)
    eta = 1.0 + 0.55 * np.sin(np.pi * w) + 0.15 * w + 0.3 * x
    mean = np.exp(eta)
    theta = 2.5
    y = rng.negative_binomial(theta, theta / (mean + theta)).astype(np.float64)
    frame = pd.DataFrame({"x": x, "w": w})
    solver, efs = _linear_effect_config(outer)
    model = fit_dense_distributional(
        frame,
        y,
        family=NegativeBinomialLS(),
        predictors=(
            Predictor(
                "mean", {"x": Spline(kind="cr", n_knots=5), "w": Spline(kind="cr", n_knots=5)}
            ),
            Predictor("theta", {}),
        ),
        weight_contract=WeightContract("prior"),
        lambdas=_cap_start(),
        config=solver,
        efs_config=efs,
        retain_rows=True,
    )
    smoothing = model.smoothing
    assert smoothing is not None
    return smoothing


@pytest.mark.parametrize("kind", ["gaussian", "gamma"])
def test_endgame_reaches_the_optimum_scipy_reaches(kind) -> None:
    efs = _efs_stop(kind)
    # the engine runs at 1e-9; scipy stops at gtol 1e-5, within about 1e-5 of the optimum
    # (4.2e-6 gamma, 2.6e-6 gaussian), a tenth of the 1e-4 log-lambda bar below
    newton = _newton_stop(kind, tolerance=1.0e-9)
    assert newton.converged and newton.convergence_reason == "stationary"
    assert newton.objective < efs.objective
    score_scale = 1.0 + abs(newton.objective)
    assert newton.terminal_projected_gradient_norm <= 1e-6 * score_scale
    # scipy L-BFGS-B on the finite-difference gradient from the EFS stop (the optimum_cost method)
    reference = _scipy_optimum(kind, start=efs.lambdas)
    for name in newton.lambdas:
        assert abs(math.log(newton.lambdas[name]) - math.log(reference[name])) < 1e-4, name
    newton_steps = [it for it in newton.history if it.stage == "newton"]
    assert 1 <= len(newton_steps) <= 8
    drops = [abs(it.objective_before - it.objective_after) for it in newton_steps if it.accepted]
    assert all(later <= earlier for earlier, later in zip(drops, drops[1:], strict=False))


@pytest.mark.parametrize("start", [1e-4, 0.1, 1e3])
def test_start_independence(start) -> None:
    result = _newton_stop("gamma", initial_lambda=start, tolerance=1.0e-9)
    reference = _newton_stop("gamma", initial_lambda=0.1, tolerance=1.0e-9)
    assert result.convergence_reason == "stationary"
    for name in result.lambdas:
        assert abs(math.log(result.lambdas[name]) - math.log(reference.lambdas[name])) < 1e-4


def test_flat_smooth_is_certified_not_capped() -> None:
    # Tweedie linear effect at a cap start: exact face, converged, no unresolved bound
    result = _tweedie_linear_effect_fit(outer="efs+newton")
    assert result.converged and not result.unresolved_upper_bound
    assert "mean:x#wiggle" in _face_components(result)
    # These NB2 samples ended lambda_cap_unresolved under the fixed-point route;
    # the seeds pin the exact-face regression.
    for seed in (2, 3):
        nb = _nb2_linear_effect_fit(seed=seed, outer="efs+newton")
        assert nb.convergence_reason in {"stationary", "lambda_change"} or _face_components(nb)
        assert nb.convergence_reason != "lambda_cap_unresolved"
        # the cap never certifies: a component resting at maximum_lambda without an
        # endpoint decision is stationary at a box bound, not a certified infinity
        at_cap = [
            name
            for name, value in nb.lambdas.items()
            if value == nb.config.maximum_lambda and name not in _face_components(nb)
        ]
        if at_cap:
            assert not nb.matched_certified, (seed, at_cap)


def test_budget_is_no_worse_than_practical_efs() -> None:
    """Coefficient fits, measured on the interior fixtures (inner 1e-11, outer 1e-6).

    Gaussian: strict EFS 17 fits (objective_plateau, F = 2385.075338603),
    practical EFS 10 fits (F = 2385.075333326), efs+newton 5 fits -- two EFS
    warm-up iterations, two Newton steps with drops 9.1e-4 and 3.6e-8 -- at
    F = 2385.074519794, the value scipy's L-BFGS-B reaches to 1e-9.
    Gamma: strict 12, practical 8, efs+newton 5 fits (drops 3.5e-3, 7.9e-7),
    F = 1538.766716693 against the strict stop's 1538.768410418.
    """
    for kind in ("gaussian", "gamma"):
        practical = _efs_stop(kind, practical_convergence=True)
        newton = _newton_stop(kind)
        # +2: the derivative-pass refits at the hand-off
        assert len(newton.coefficient_fits) <= len(practical.coefficient_fits) + 2, kind
        assert newton.objective <= practical.objective + 1e-9 * (1 + abs(practical.objective))


def test_gradient_unresolved_when_certificate_dominates() -> None:
    """A finite-difference step so small the certificate exceeds the stationarity bar.

    The certificate is finite-difference round-off, so the family must take the
    finite-difference path (GammaLS's analytic third derivative carries a zero
    certificate at any step).  Measured on this fixture: the gradient
    certificate passes ``tol * (1 + |F|) = 1.5e-3`` only at ``step = 1e-14``
    (2.9e-3; it is 3.4e-8 at ``step = 1e-9``).
    """
    result = _newton_stop("gamma", family=_GammaWithoutDirection(), derivative_step=1e-14)
    assert not result.converged and result.convergence_reason == "gradient_unresolved"
    assert max(result.terminal_gradient_certificate.values()) > 0.0


def test_bfgs_fallback_when_the_hessian_certificate_fails() -> None:
    """At ``step = 1e-9`` the Hessian certificate (2.1e2) dwarfs a tenth of its
    smallest diagonal (7.6e-2) while the gradient certificate stays 3.4e-8: the
    iteration must step by damped BFGS and still reach the optimum."""
    result = _newton_stop("gamma", family=_GammaWithoutDirection(), derivative_step=1e-9)
    assert result.converged and result.convergence_reason == "stationary"
    assert result.bfgs_fallback_iterations >= 1
    assert any(item.step_source == "bfgs" for item in result.history)
    reference = _newton_stop("gamma")
    for name in result.lambdas:
        assert abs(math.log(result.lambdas[name]) - math.log(reference.lambdas[name])) < 1e-3


# --- Derivative-pass cost: gradient first, Hessian on demand ------------------


def _derivative_pass_spy(monkeypatch) -> list[bool]:
    """Record every ``laml_derivatives`` call the endgame makes, as its ``want_hessian`` flag."""
    from superglm.distributional.smoothing import newton as newton_module

    calls: list[bool] = []
    real = newton_module.laml_derivatives

    def spy(*args, **kwargs):
        calls.append(bool(kwargs.get("want_hessian", True)))
        return real(*args, **kwargs)

    monkeypatch.setattr(newton_module, "laml_derivatives", spy)
    return calls


def test_endgame_forms_a_hessian_only_when_it_steps(monkeypatch) -> None:
    """Every pass evaluates the gradient; a Hessian is formed only to step, never to stop.

    A gradient-only pass leaves ``hessian_certificate`` ``None`` on its record; the terminal
    convergence check makes no trial fit, so it leaves no record at all (a
    ``DistributionalEFSIteration`` is one proposed update plus the refits that judged it) and
    the published smoothing Hessian is absent: it is exact at the terminal point or not there.
    """
    calls = _derivative_pass_spy(monkeypatch)
    newton = _newton_stop("gaussian")
    assert newton.convergence_reason == "stationary"
    passes = [it for it in newton.history if it.stage == "newton"]
    with_hessian = [it for it in passes if it.hessian_certificate is not None]
    # a Hessian is formed for a step, never for a convergence check
    assert len(with_hessian) <= len([it for it in passes if it.accepted])
    assert (with_hessian and with_hessian[0] is passes[0]) or passes[0].hessian_certificate is None
    # the first and the last derivative pass are gradient-only; every Hessian pass left a record
    assert calls[0] is False and calls[-1] is False
    assert sum(calls) == len(with_hessian)
    assert newton.smoothing_hessian is None


def _pass_spy(monkeypatch) -> dict[str, int]:
    """Count the derivative passes a fit makes: gradient passes and exact Hessian passes."""
    from superglm.distributional.smoothing import derivatives

    counts = {"gradient": 0, "hessian": 0}
    real_gradient, real_hessian = derivatives._gradient_pass, derivatives._hessian_pass

    def gradient_pass(*args, **kwargs):
        counts["gradient"] += 1
        return real_gradient(*args, **kwargs)

    def hessian_pass(*args, **kwargs):
        counts["hessian"] += 1
        return real_hessian(*args, **kwargs)

    monkeypatch.setattr(derivatives, "_gradient_pass", gradient_pass)
    monkeypatch.setattr(derivatives, "_hessian_pass", hessian_pass)
    return counts


@pytest.mark.parametrize("kind", ["gaussian", "gamma"])
def test_the_finish_steps_on_the_derivative_free_hessian(monkeypatch, kind) -> None:
    """Every gradient pass forms the LAML Hessian's terms that need no third or fourth
    likelihood derivative (Wood, Pya and Saefken 2016, sec. 3). Positive definite on the
    active set, they step the finish, which then forms no exact Hessian pass, and it ends
    stationary at the objective the exact-Hessian finish reaches, within the stationarity bar,
    in fewer derivative passes (an exact Hessian pass costing two gradient passes). The
    unfixed finish formed an exact Hessian pass for its first step."""
    counts = _pass_spy(monkeypatch)
    exact = _finish_stop(kind, newton_hessian="exact")
    exact_counts = dict(counts)
    counts.update(gradient=0, hessian=0)
    result = _finish_stop(kind)
    assert result.config.newton_hessian == "penalty"
    assert exact_counts["hessian"] >= 1
    assert result.convergence_reason == exact.convergence_reason == "stationary"
    steps = [it for it in result.history if it.stage == "newton"]
    assert steps and all(it.accepted for it in steps)
    assert all(it.hessian_certificate is None and it.newton_ridge == 0.0 for it in steps)
    assert counts["hessian"] == 0
    cost = counts["gradient"] + 2 * counts["hessian"]
    assert cost < exact_counts["gradient"] + 2 * exact_counts["hessian"]
    bar = result.config.tolerance * (1.0 + abs(exact.objective))
    assert abs(result.objective - exact.objective) <= bar
    assert result.terminal_projected_gradient_norm <= result.stationarity_bar


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("kind", ["gaussian", "gamma"])
def test_a_finish_ending_on_a_gradient_pass_publishes_no_smoothing_hessian(kind) -> None:
    """Pins the published smoothing Hessian of a finish whose last pass formed no exact Hessian:
    none, so the corrected covariance replays the exact one at the terminal fit
    (``posterior._correction_inputs``). Whatever curvature steered the steps, the published
    Hessian is an exact pass's or absent."""
    result = _finish_stop(kind)
    assert result.convergence_reason == "stationary"
    assert result.terminal_gradient is not None
    assert result.smoothing_hessian is None and result.smoothing_hessian_certificate is None


def test_a_modified_hessian_seeds_no_reusable_memory(monkeypatch) -> None:
    """An indefinite exact Hessian steps by its absolute-eigenvalue modification, and the
    next step forms the exact Hessian again instead of a quasi-Newton step from a memory
    whose curvature the modification reversed in sign."""
    from superglm.distributional.smoothing import newton as newton_module

    real = newton_module.laml_derivatives
    hessian_passes: list[int] = []

    def indefinite_first_hessian(*args, **kwargs):
        out = real(*args, **kwargs)
        if out.hessian is None:
            return out
        hessian_passes.append(1)
        if len(hessian_passes) > 1:
            return out
        hessian = np.array(out.hessian)
        # Coupling two diagonals at twice their geometric mean makes the pair indefinite;
        # the diagonal, and with it the certificate verdict, is unchanged.
        hessian[0, 1] = hessian[1, 0] = 2.0 * math.sqrt(hessian[0, 0] * hessian[1, 1])
        return dataclasses.replace(out, hessian=hessian)

    monkeypatch.setattr(newton_module, "laml_derivatives", indefinite_first_hessian)
    result = _newton_stop("gaussian")
    assert result.convergence_reason == "stationary"
    steps = [it for it in result.history if it.stage == "newton"]
    assert steps[0].step_source == "newton" and steps[0].newton_ridge > 0.0
    # The memory rule, not Wood's stop, must force that Hessian: the second iterate's
    # gradient is still outside the bar.
    bar = result.config.tolerance * (1.0 + abs(steps[1].objective_before))
    assert steps[1].projected_gradient_norm >= bar
    assert steps[1].step_source == "newton" and steps[1].hessian_certificate is not None
    assert steps[1].newton_ridge == 0.0


@pytest.mark.usefixtures("scale_at_the_fitted_means")
def test_stationary_handoff_never_forms_a_hessian(monkeypatch) -> None:
    """A hand-off point that already satisfies Wood's criterion ends stationary after one
    gradient pass: no Hessian, no step, no Newton record (a record needs a trial fit)."""
    calls = _derivative_pass_spy(monkeypatch)
    handed = _newton_stop("gaussian", tolerance=1.0e-3)  # loose bar: the warm-up lands inside it
    assert handed.convergence_reason == "stationary"
    assert calls == [False]
    assert handed.newton_iterations == 0 and handed.smoothing_hessian is None
    assert all(it.stage == "efs" for it in handed.history)


@pytest.mark.usefixtures("scale_at_the_fitted_means")
def test_the_strict_schedule_publishes_the_exact_hessian_of_its_stop(monkeypatch) -> None:
    """An ordinary fit under ``"efs+stationary"`` takes its stop on the quasi-Newton memory and
    then forms one exact Hessian there, positive definite, which it publishes. The unfixed
    search ended on the gradient pass and published none."""
    calls = _derivative_pass_spy(monkeypatch)
    strict = _fit_smoothing("gaussian", outer="efs+stationary")
    assert strict.convergence_reason == "stationary"
    stepped = [it for it in strict.history if it.hessian_certificate is not None]
    assert calls[-1] is True and sum(calls) == len(stepped) + 1
    assert strict.smoothing_hessian is not None
    assert np.min(np.linalg.eigvalsh(strict.smoothing_hessian)) > 0.0


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    ("outer", "passes"),
    [("efs+finish", [False] * 4), ("efs+newton", [False, False, True, False, False])],
)
def test_the_other_schedules_form_no_hessian_to_stop(monkeypatch, outer, passes) -> None:
    """Pins the derivative passes of the default schedule and of ``"efs+newton"`` on the same
    ordinary fit: gradient passes, with one exact Hessian for ``"efs+newton"``'s first step.
    Earlier EFS rounds also take a gradient pass once near hand-off to step the scale."""
    calls = _derivative_pass_spy(monkeypatch)
    practical = outer == "efs+finish"
    result = _fit_smoothing("gaussian", outer=outer, practical_convergence=practical)
    assert result.convergence_reason == "stationary"
    assert calls == passes


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.parametrize("failed_gradient_pass", [1, 2])
@pytest.mark.parametrize("efs_budget", [3, 250])
@pytest.mark.parametrize("newton_budget", [1, 4])
def test_unavailable_newton_gradient_resumes_efs_from_accepted_fit(
    monkeypatch, failed_gradient_pass: int, efs_budget: int, newton_budget: int
) -> None:
    """An unavailable gradient preserves the accepted fit and spends only EFS budget.

    The second-pass case reproduces the former opposite half-step recovery on a
    real Gaussian fit: its stale source gradient and premature objective refusal
    prevented EFS from continuing from the accepted Newton point.
    """
    from superglm.distributional.smoothing import loop as loop_module
    from superglm.distributional.smoothing import newton as newton_module
    from superglm.distributional.smoothing.derivatives import LamlDerivativeError

    real_derivatives = newton_module.laml_derivatives
    real_endgame = loop_module.run_newton_endgame
    gradient_fits = []
    gradient_lambdas = []
    outcomes = []

    def unavailable_gradient(*args, **kwargs):
        if not kwargs.get("want_hessian", True):
            gradient_fits.append(kwargs["fit"])
            gradient_lambdas.append(dict(kwargs["lambdas"]))
            if len(gradient_fits) >= failed_gradient_pass:
                raise LamlDerivativeError("injected unavailable gradient at accepted fit")
        return real_derivatives(*args, **kwargs)

    def record_endgame(*args, **kwargs):
        outcome = real_endgame(*args, **kwargs)
        outcomes.append(outcome)
        return outcome

    monkeypatch.setattr(newton_module, "laml_derivatives", unavailable_gradient)
    monkeypatch.setattr(loop_module, "run_newton_endgame", record_endgame)
    result = _newton_stop(
        "gaussian",
        max_iterations=efs_budget,
        max_newton_iterations=newton_budget,
        handoff_iterations=1,
    )

    assert len(outcomes) == 1
    outcome = outcomes[0]
    resumed = [
        item
        for item in result.history
        if item.stage == "efs" and item.source_fit_index == outcome.state.terminal_fit_index
    ]
    assert resumed, "EFS must resume from the last accepted fit, including an accepted Newton step"
    assert outcome.kind == "derivative_unavailable"
    assert outcome.derivatives is None and outcome.projected_gradient_norm is None
    assert len(gradient_fits) == failed_gradient_pass
    assert outcome.state.fit is gradient_fits[-1]
    assert dict(outcome.state.lambdas) == gradient_lambdas[-1]
    if failed_gradient_pass == 2:
        assert gradient_lambdas[0] != gradient_lambdas[1]
        assert gradient_fits[0] is not gradient_fits[1]
        assert any(item.stage == "newton" and item.accepted for item in result.history)

    assert dict(resumed[0].lambdas_before) == dict(outcome.state.lambdas)
    assert resumed[0].objective_before == outcome.state.objective
    accepted_objectives = [result.initial_objective] + [
        item.objective_after for item in result.history if item.accepted
    ]
    for before, after in zip(accepted_objectives, accepted_objectives[1:]):
        assert after <= before + result.config.objective_tolerance * (1.0 + abs(before))
    assert result.objective < outcome.state.objective
    assert result.terminal_gradient is None
    assert result.terminal_gradient_certificate is None
    assert result.terminal_projected_gradient_norm is None
    assert result.smoothing_hessian is None
    assert result.smoothing_hessian_certificate is None
    assert result.newton_iterations <= result.config.max_newton_iterations
    assert len(result.history) <= efs_budget
    if efs_budget == 3:
        assert not result.converged and result.convergence_reason == "max_iterations"
    else:
        assert result.converged and result.matched_certified
        assert result.convergence_reason in {"lambda_change", "objective_plateau"}


def test_unavailable_hessian_keeps_gradient_based_bfgs_fallback(monkeypatch) -> None:
    """A missing Hessian still permits steps with the fresh certified gradient."""
    from superglm.distributional.smoothing import newton as newton_module
    from superglm.distributional.smoothing.derivatives import LamlDerivativeError

    real_derivatives = newton_module.laml_derivatives

    def unavailable_hessian(*args, **kwargs):
        if kwargs.get("want_hessian", True):
            raise LamlDerivativeError("injected unavailable Hessian")
        return real_derivatives(*args, **kwargs)

    monkeypatch.setattr(newton_module, "laml_derivatives", unavailable_hessian)
    result = _newton_stop("gaussian")
    assert result.converged and result.convergence_reason == "stationary"
    assert any(item.accepted and item.step_source == "bfgs" for item in result.history)
    assert result.terminal_gradient is not None
    assert result.terminal_projected_gradient_norm <= result.stationarity_bar
    assert result.smoothing_hessian is None


@pytest.mark.usefixtures("scale_at_the_fitted_means")
def test_unavailable_gradient_after_cap_release_retains_uncertified_fit(monkeypatch) -> None:
    """A real bracket release must survive failure of its fresh derivative pass.

    The unfixed loop labels this missing-gradient state ``gradient_unresolved``,
    whose result validator requires a gradient, and raises instead of returning.
    """
    from superglm.distributional import GaussianLS
    from superglm.distributional.smoothing import loop as loop_module
    from superglm.distributional.smoothing import newton as newton_module
    from superglm.distributional.smoothing.derivatives import LamlDerivativeError

    rng = np.random.default_rng(17)
    x = np.linspace(0.0, 1.0, 200)
    y = 2.0 * np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.5, len(x))
    real_endgame = loop_module.run_newton_endgame
    released_states = []

    def unavailable_gradient(*args, **kwargs):
        raise LamlDerivativeError("injected fresh-gradient failure after real cap release")

    def fail_after_release(*args, **kwargs):
        if kwargs["upper_bounds"]:
            released_states.append(kwargs["state"])
            with monkeypatch.context() as local:
                local.setattr(newton_module, "laml_derivatives", unavailable_gradient)
                return real_endgame(*args, **kwargs)
        return real_endgame(*args, **kwargs)

    monkeypatch.setattr(loop_module, "run_newton_endgame", fail_after_release)
    model = fit_dense_distributional(
        pd.DataFrame({"x": x}),
        y,
        family=GaussianLS(),
        predictors=(
            Predictor("location", {"x": Spline(kind="cr", n_knots=5)}),
            Predictor("scale", {}),
        ),
        weight_contract=WeightContract("prior"),
        config=DenseSolverConfig(max_iterations=200, tolerance=1.0e-10),
        efs_config=DistributionalEFSConfig(
            outer="efs+newton",
            maximum_lambda=1.0e-4,
            initial_lambda=1.0e-4,
            maximum_lambda_conditioning=1.0,
            max_iterations=12,
        ),
        retain_rows=True,
    )
    result = model.smoothing
    assert result is not None
    assert result.convergence_reason == "derivative_unavailable"
    assert not result.converged and not result.matched_certified
    assert len(released_states) == 1
    retained = released_states[0]
    assert result.terminal_fit is retained.fit
    assert result.terminal_fit.converged
    assert result.objective == retained.objective
    assert dict(result.lambdas) == dict(retained.lambdas)
    assert result.beyond_cap_components == ("location:x#wiggle",)
    assert result.lambdas["location:x#wiggle"] > result.config.maximum_lambda
    assert result.history[-1].step_source == "bracket"
    assert result.history[-1].accepted_fit_index == result.terminal_fit_index
    assert result.objective < result.history[-1].objective_before
    assert result.terminal_gradient is None
    assert result.terminal_gradient_certificate is None
    assert result.terminal_projected_gradient_norm is None
    assert result.smoothing_hessian is None
    assert result.smoothing_hessian_certificate is None

    restored = pickle.loads(pickle_state(model)).smoothing
    assert restored.convergence_reason == "derivative_unavailable"
    assert restored.beyond_cap_components == result.beyond_cap_components
    assert restored.terminal_gradient is None and not restored.matched_certified


# Criterion change from the scale stopping tolerance of 1e-3 standard errors: 0.5 * (1e-3)^2.
_SCALE_AT_A_STOP = 0.5e-6


def _stop_under_a_cap_of_ten(outer):
    """Two location terms started at a cap of 10: one optimum beyond it, one two decades below."""
    rng = np.random.default_rng(7)
    x1 = np.sort(rng.uniform(0.0, 1.0, 600))
    x2 = np.clip(x1 + 0.15 * rng.normal(size=600), -0.5, 1.5)
    y = np.sin(12.0 * np.pi * x1) + 0.3 * np.sin(2.0 * x2) + 1e-3 * rng.normal(size=600)
    family = GaussianLS()
    model = SuperLSS(family, family.location(s("x1", k=12), s("x2", k=12)), family.scale())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(pd.DataFrame({"x1": x1, "x2": x2}), y, max_lambda=10.0, outer=outer)
    return model._require_fitted().smoothing


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("outer", [None, "efs+newton"], ids=["default", "efs+newton"])
def test_endgame_steps_a_free_term_beside_one_its_cap_holds(outer) -> None:
    """A smoothing parameter held at its cap leaves the other's Newton step alone (#735).

    Both terms start at a cap of 10. The second term's optimum lies beyond it and
    the first's two decades below it. A Newton step solved with the held term
    and clipped afterwards moved the first term uphill: the default search
    returned it at the cap, 116 nats above the Fellner-Schall search's stop, and
    ``efs+newton`` ended on a rejected line search.

    Pins that the free term still steps cleanly beside a capped term, to within the scale stopping tolerance.
    """
    fellner_schall, fitted = _stop_under_a_cap_of_ten("efs"), _stop_under_a_cap_of_ten(outer)
    assert fitted.convergence_reason == "lambda_cap_unresolved"
    assert fitted.unresolved_upper_bound == ("location:x2#wiggle",)
    assert fitted.lambdas["location:x2#wiggle"] == 10.0
    assert fitted.objective <= fellner_schall.objective + _SCALE_AT_A_STOP
    free = "location:x1#wiggle"
    assert math.log(fitted.lambdas[free] / fellner_schall.lambdas[free]) == pytest.approx(
        0.0, abs=1e-2
    )


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "outer", [None, "efs+newton", "efs+stationary"], ids=["default", "efs+newton", "efs+stationary"]
)
def test_endgame_keeps_the_fellner_schall_step_of_a_score_it_cannot_sign(
    monkeypatch, outer
) -> None:
    """A score at a cap whose certificate spans zero holds nothing there (#735).

    The first term's score at its cap is +15.9, into the box. Reported instead
    as -1e-9 with a certificate of 16.9, it reads as pointing out, but the
    certificate does not settle its sign. Held on that sign, the term lost the
    Fellner-Schall step such a score takes, and the search returned its start,
    116 nats above the Fellner-Schall search's stop.

    Pins that the uncertified-sign term keeps its Fellner-Schall step, to within the scale stopping tolerance.
    """
    from superglm.distributional.smoothing import newton as newton_module

    fellner_schall = _stop_under_a_cap_of_ten("efs")
    real = newton_module.laml_derivatives
    free = "location:x1#wiggle"
    true_scores = []

    def unsigned_at_the_cap(*args, lambdas, **kwargs):
        derivatives = real(*args, lambdas=lambdas, **kwargs)
        if lambdas[free] != 10.0:
            return derivatives
        k = derivatives.names.index(free)
        true_scores.append(float(derivatives.gradient[k]))
        gradient = derivatives.gradient.copy()
        certificate = derivatives.gradient_certificate.copy()
        certificate[k] = abs(gradient[k]) + 1.0
        gradient[k] = -1e-9
        return dataclasses.replace(derivatives, gradient=gradient, gradient_certificate=certificate)

    monkeypatch.setattr(newton_module, "laml_derivatives", unsigned_at_the_cap)
    fitted = _stop_under_a_cap_of_ten(outer)

    assert true_scores and min(true_scores) > 1.0
    assert fitted.lambdas["location:x2#wiggle"] == 10.0
    assert fitted.objective <= fellner_schall.objective + _SCALE_AT_A_STOP
    assert math.log(fitted.lambdas[free] / fellner_schall.lambdas[free]) == pytest.approx(
        0.0, abs=1e-2
    )
