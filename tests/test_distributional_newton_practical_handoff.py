"""Practical outward completion may precede the optional Newton phase."""

import dataclasses
import itertools
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import ConvergenceWarning, GaussianLS, SuperLSS, re, s
from superglm.distributional import Predictor, TweedieLSS
from superglm.distributional.model import fit_dense_distributional
from superglm.distributional.posterior import posterior_covariance
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverConfig
from superglm.distributional.smoothing import loop
from superglm.distributional.smoothing import newton as newton_module
from superglm.distributional.weights import WeightContract
from tests.test_distributional_endpoint_direction import (
    _cap_start,
    _linear_x_fixture,
    _mean_predictor,
    _tweedie_response,
)
from tests.test_distributional_practical_stop import _preempt_fixture

pytestmark = pytest.mark.usefixtures("scale_at_the_fitted_means")


@pytest.mark.usefixtures("no_endpoint_trial", "no_aitken_finish")
@pytest.mark.parametrize("outer", ["efs", "efs+newton", "efs+finish"])
@pytest.mark.parametrize("budget", [3, 4, 20])
def test_outward_practical_plateau_can_finish_before_newton(monkeypatch, outer, budget):
    """A sustained finite plateau needs no remaining budget for an exact face.

    Forcing a Newton handoff at this plateau changes the three-iteration fit
    into an unresolved cap, and the four-iteration fit exhausts its budget
    during face validation. Neither establishes that the practical fit failed.
    """
    real_endgame = loop.run_newton_endgame
    calls = []

    def record_endgame(*args, **kwargs):
        calls.append(kwargs["state"])
        return real_endgame(*args, **kwargs)

    monkeypatch.setattr(loop, "run_newton_endgame", record_endgame)
    frame, response = _preempt_fixture()
    family = GaussianLS(scale_floor=1.0e-4)
    model = SuperLSS(family, family.location(re("effect")), family.scale())
    model.fit_reml(
        frame,
        response,
        lambdas={"location:effect#wiggle": 1.0e6},
        max_lambda=1.0e6 * math.exp(1.8),
        max_log_step=0.6,
        max_reml_iter=budget,
        reml_tol=1.0e-8,
        inner_tol=1.0e-10,
        reml_plateau_tol=1.0e-6,
        practical_reml=True,
        outer=outer,
    )

    fitted = model._require_fitted()
    smoothing = fitted.smoothing
    assert fitted.result.converged
    assert np.all(np.isfinite(fitted.covariance))
    assert smoothing.converged
    assert smoothing.convergence_reason == "practical_plateau"
    assert not smoothing.matched_certified
    assert not calls
    assert smoothing.iterations <= budget
    assert smoothing.terminal_fit.coefficient_face is None
    assert smoothing.unresolved_upper_bound == ("location:effect#wiggle",)
    assert smoothing.terminal_raw_log_steps["location:effect#wiggle"] > 0.0
    assert smoothing.terminal_gradient is None


def _two_smooth_gaussian():
    """A small location-scale fit whose default search reaches an interior plateau."""
    rng = np.random.default_rng(7351)
    x = rng.uniform(-1.0, 1.0, 320)
    response = 0.6 * np.sin(2.4 * x) + np.exp(-1.0 + 0.5 * np.cos(1.8 * x)) * rng.standard_normal(
        len(x)
    )
    family = GaussianLS()
    model = SuperLSS(
        family,
        family.location(s("x", kind="cr", k=7)),
        family.scale(s("x", kind="cr", k=5)),
    )
    return model, pd.DataFrame({"x": x}), response


def _spy_on_the_endgame(monkeypatch, outcome=lambda outcome: outcome):
    real_endgame = loop.run_newton_endgame
    calls = []

    def record_endgame(*args, **kwargs):
        # A stalled finish run again on the exact Hessian, from the same state, is one finish.
        if not calls or kwargs["state"] is not calls[-1]["state"]:
            calls.append(kwargs)
        return outcome(real_endgame(*args, **kwargs))

    monkeypatch.setattr(loop, "run_newton_endgame", record_endgame)
    return calls


@pytest.mark.usefixtures("no_uphill_handoff")
def test_a_default_plateau_finishes_tighter_than_its_own_bar_within_the_budget(monkeypatch):
    calls = _spy_on_the_endgame(monkeypatch)
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response, reml_tol=1e-6)

    fitted = model._require_fitted()
    smoothing = fitted.smoothing
    (call,) = calls
    assert call["efs_config"].outer == "efs+newton"
    assert call["efs_config"].tolerance == pytest.approx(1e-7)
    assert call["budget"] == loop._FINISH_ITERATIONS
    assert smoothing.config.outer == "efs+finish"
    assert smoothing.convergence_reason == "stationary"
    assert smoothing.matched_certified
    # A stationary stop is what the correction expands about, so nothing is disclosed.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        corrected = posterior_covariance(fitted, kind="corrected")
    assert np.all(np.diag(corrected) >= np.diag(fitted.inference.covariance))


def test_an_explicit_efs_fit_never_runs_the_endgame(monkeypatch):
    calls = _spy_on_the_endgame(monkeypatch)
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response, outer="efs")

    smoothing = model._require_fitted().smoothing
    assert not calls
    assert smoothing.newton_iterations == 0
    assert smoothing.convergence_reason != "stationary"


def test_a_plateau_on_an_exact_face_finishes_on_the_components_off_it(monkeypatch):
    calls = _spy_on_the_endgame(monkeypatch)
    frame, mu = _linear_x_fixture(seed=6)
    smoothing = fit_dense_distributional(
        frame,
        _tweedie_response(mu, seed=6),
        family=TweedieLSS(),
        predictors=(_mean_predictor(), Predictor("dispersion", {}), Predictor("power", {})),
        weight_contract=WeightContract("prior"),
        lambdas=_cap_start(),
        config=DenseSolverConfig(
            max_iterations=150, tolerance=1.0e-9, coefficient_curvature="observed"
        ),
        efs_config=DistributionalEFSConfig(
            max_iterations=120, tolerance=1.0e-12, practical_convergence=True, outer="efs+finish"
        ),
        retain_rows=True,
    ).smoothing

    assert "mean:x#wiggle" in calls[0]["state"].face.component_names
    assert "mean:x#wiggle" in smoothing.terminal_fit.coefficient_face.component_names
    assert smoothing.convergence_reason != "practical_plateau"


def _assert_the_plateau_stood(smoothing, plain):
    assert smoothing.converged
    assert smoothing.convergence_reason == "practical_plateau"
    assert not smoothing.matched_certified
    assert smoothing.newton_iterations == 0
    assert smoothing.objective == plain.objective
    assert dict(smoothing.lambdas) == dict(plain.lambdas)
    assert smoothing.iterations == plain.iterations
    assert len(smoothing.coefficient_fits) == len(plain.coefficient_fits)
    assert smoothing.terminal_fit.eta is not None


def test_the_outward_stop_and_the_interior_stop_reach_one_stationary_point(monkeypatch):
    """Rounding can decide which of the two a fit meets first, so it must not decide the answer.
    Mutation check: an outward stop with no finish publishes its plateau uncertified."""
    interior, frame, response = _two_smooth_gaussian()
    interior.fit_reml(frame, response)
    calls = _spy_on_the_endgame(monkeypatch)
    monkeypatch.setattr(loop, "_practical_outward_window", lambda **kwargs: True)
    outward, _, _ = _two_smooth_gaussian()
    outward.fit_reml(frame, response)

    reference, smoothing = interior._require_fitted().smoothing, outward._require_fitted().smoothing
    (call,) = calls
    assert call["efs_config"].outer == "efs+newton"
    assert smoothing.convergence_reason == reference.convergence_reason == "stationary"
    assert smoothing.matched_certified
    assert smoothing.objective == pytest.approx(reference.objective, abs=1e-6)


@pytest.mark.parametrize(
    "recorded",
    [{}, {"step_source": "endpoint"}, {"accepted": False}],
    ids=["a step", "a landing on a bound", "a refused step"],
)
def test_a_finish_that_stalls_on_the_derivative_free_hessian_is_run_again_on_the_exact_one(
    monkeypatch, recorded
):
    """A step on the derivative-free Hessian never costs the default search its convergence: the
    finish it stalls is run again on the exact Hessian from where it started, and leaves no
    record. A step that also landed a term on its bound is recorded as the landing, and a refused
    one spent the finish's budget. Mutation checks: with no second run the search ends on its
    plateau; so do the last two cases where only an accepted ``"newton"`` row asks for it."""
    real_endgame, calls = loop.run_newton_endgame, []

    def stall_first(*args, **kwargs):
        named, rows = kwargs["efs_config"].newton_hessian, kwargs["history"]
        calls.append((named, kwargs["state"], len(rows)))
        outcome = real_endgame(*args, **kwargs)
        if len(calls) > 1:
            return outcome
        steps = rows[calls[0][2] :]
        assert steps and all(
            row.newton_ridge is not None and row.hessian_certificate is None for row in steps
        )
        rows[calls[0][2] :] = [dataclasses.replace(row, **recorded) for row in steps]
        return dataclasses.replace(outcome, kind="objective_rejected")

    monkeypatch.setattr(loop, "run_newton_endgame", stall_first)
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response)
    first, again = calls
    assert (first[0], again[0]) == ("penalty", "exact")
    assert again[1] is first[1] and again[2] == first[2]
    smoothing = model._require_fitted().smoothing
    assert smoothing.convergence_reason == "stationary"
    newton = [step for step in smoothing.history if step.step_source == "newton"]
    assert newton and all(step.hessian_certificate is not None for step in newton)


@pytest.mark.usefixtures("no_uphill_handoff")
def test_an_outward_stop_keeps_its_plateau_when_the_finish_stalls(monkeypatch):
    calls = _spy_on_the_endgame(
        monkeypatch, lambda outcome: dataclasses.replace(outcome, kind="gradient_unresolved")
    )
    monkeypatch.setattr(loop, "_practical_outward_window", lambda **kwargs: True)
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response)

    smoothing = model._require_fitted().smoothing
    assert len(calls) == 1
    assert smoothing.convergence_reason == "practical_plateau"
    assert not smoothing.matched_certified


@pytest.mark.usefixtures("no_uphill_handoff")
@pytest.mark.parametrize(
    "kind",
    ["gradient_unresolved", "max_iterations", "objective_rejected", "derivative_unavailable"],
)
def test_a_finish_that_stalled_leaves_the_fit_at_its_plateau(monkeypatch, kind):
    """A plateau held where the finish started says nothing about where it stalled."""

    def moved_then_stalled(outcome):
        kwargs = calls[-1]
        history, fits = kwargs["history"], kwargs["coefficient_fits"]
        history.append(dataclasses.replace(history[-1], iteration=len(history) + 1, stage="newton"))
        fits.append(fits[0])
        state = kwargs["state"]
        moved = dataclasses.replace(
            state,
            lambdas={name: 2.0 * value for name, value in state.lambdas.items()},
            fit=fits[0],
            objective=state.objective - 1.0,
            terminal_fit_index=len(fits) - 1,
        )
        return dataclasses.replace(outcome, kind=kind, state=moved)

    calls = _spy_on_the_endgame(monkeypatch, moved_then_stalled)
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response)
    plain_model, _, _ = _two_smooth_gaussian()
    plain_model.fit_reml(frame, response, outer="efs")

    fitted = model._require_fitted()
    assert len(calls) == 1
    _assert_the_plateau_stood(fitted.smoothing, plain_model._require_fitted().smoothing)
    with pytest.warns(ConvergenceWarning, match="before reaching an optimum"):
        corrected = posterior_covariance(fitted, kind="corrected")
    assert np.all(np.isfinite(corrected))


def _refuse_fellner_schall_steps_after(monkeypatch, rounds):
    """The objective refuses every Fellner-Schall step once ``rounds`` of them are accepted."""
    within, accepted = loop._within_ceiling, []

    def refuse_later_steps(*args):
        if len(accepted) < rounds and within(*args):
            accepted.append(args)
            return True
        return False

    monkeypatch.setattr(loop, "_within_ceiling", refuse_later_steps)


def test_a_step_rejected_at_every_length_hands_the_default_search_to_its_finish(monkeypatch):
    """A round rejected at every length, beside no trial's cap, goes to the early finish (#758).

    Neither smooth of this fit is flat, so no endpoint trial puts a penalty on its
    bound. The objective is made to refuse every Fellner-Schall step after the second
    round, so the third is rejected at all nine lengths; the finish takes the search
    from there at the plateau finish's bar and ends stationary. Mutation checks: with
    the round's ``reject`` hand-off removed, the fit stops ``objective_rejected`` at the
    third round and runs no finish, as master does; with that finish held at the
    objective's resolution instead, its tolerance is 1e-9, not the bar's 1e-7.
    """
    calls = _spy_on_the_endgame(monkeypatch)
    _refuse_fellner_schall_steps_after(monkeypatch, 2)
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response)

    smoothing = model._require_fitted().smoothing
    (call,) = calls
    assert call["efs_config"].tolerance == loop._FINISH_TOLERANCE * smoothing.config.tolerance
    assert [(row.stage, row.accepted) for row in smoothing.history[:3]] == [
        ("efs", True),
        ("efs", True),
        ("efs", False),
    ]
    assert smoothing.history[2].backtracks == smoothing.config.max_backtracks
    assert {row.stage for row in smoothing.history[3:]} == {"newton"}
    assert (smoothing.converged, smoothing.convergence_reason) == (True, "stationary")


def _reverse_the_third_round(monkeypatch):
    """Reverse the third round's Fellner-Schall step, so its slope is certified uphill."""
    real_backtrack, real_scaled = loop._SmoothingSearch._backtrack, loop._scaled_proposal
    third = []

    def note_the_round(search, round_):
        third.append(len(search.history) == 2)
        return real_backtrack(search, round_)

    def reverse_the_third(lambdas, log_steps, *args):
        if third[-1]:
            log_steps = {name: -value for name, value in log_steps.items()}
        return real_scaled(lambdas, log_steps, *args)

    monkeypatch.setattr(loop._SmoothingSearch, "_backtrack", note_the_round)
    monkeypatch.setattr(loop, "_scaled_proposal", reverse_the_third)


def test_an_uphill_step_goes_to_the_finish_without_shorter_trials(monkeypatch):
    """A rejected step the exact gradient certifies uphill is not tried shorter (#758).

    Backtracking makes progress only along a descent direction. The third round's
    Fellner-Schall step is reversed, so its slope is positive beyond its certificate:
    the round makes its one trial and hands off, and the finish starts from the
    gradient pass that test took. Mutation check: with no step judged uphill, the
    round tries all nine lengths before it hands off.
    """
    real_derivatives, gradient_fits = newton_module.laml_derivatives, []

    def note_gradients(*args, **kwargs):
        if not kwargs["want_hessian"]:
            gradient_fits.append(kwargs["fit"])
        return real_derivatives(*args, **kwargs)

    _reverse_the_third_round(monkeypatch)
    monkeypatch.setattr(newton_module, "laml_derivatives", note_gradients)
    calls = _spy_on_the_endgame(monkeypatch)
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response)

    smoothing = model._require_fitted().smoothing
    rejected = smoothing.history[2]
    assert (rejected.stage, rejected.accepted, rejected.backtracks) == ("efs", False, 0)
    (call,) = calls
    entry = call["entry"]
    assert entry is not None and entry.fit is call["state"].fit
    assert sum(fit is entry.fit for fit in gradient_fits) == 1
    assert (smoothing.converged, smoothing.convergence_reason) == (True, "stationary")


def test_an_uphill_step_in_the_budget_s_last_round_is_tried_shorter(monkeypatch):
    """The uphill test cuts a round short only when the endgame keeps an iteration after it.

    With ``max_reml_iter=3`` the reversed third round is the budget's last: recorded, it
    leaves the endgame none, so no gradient pass is taken and the round backtracks exactly
    as it does with the uphill test switched off. Mutation check: with the round left out
    of the test's budget, the round stops at its first trial and the fit ends
    ``objective_rejected`` where the plain search goes on to shorter steps.
    """
    real_entry, entries, fits = loop.entry_gradient, [], []
    for uphill_test in (True, False):
        with monkeypatch.context() as patch:
            _reverse_the_third_round(patch)
            patch.setattr(
                loop, "entry_gradient", lambda *a, **kw: entries.append(1) or real_entry(*a, **kw)
            )
            if not uphill_test:
                patch.setattr(loop._SmoothingSearch, "_uphill", lambda self, log_steps: False)
            model, frame, response = _two_smooth_gaussian()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit_reml(frame, response, max_reml_iter=3)
            fits.append(model._require_fitted().smoothing)

    tested, plain = fits
    assert entries == []
    assert tested.history[2].backtracks > 0
    assert [(row.stage, row.accepted, row.backtracks) for row in tested.history] == [
        (row.stage, row.accepted, row.backtracks) for row in plain.history
    ]
    assert tested.convergence_reason == plain.convergence_reason
    assert tested.lambdas == plain.lambdas


@pytest.mark.parametrize(
    ("distance", "slope_y", "taken"),
    [(0.125, 1.0, ((0.125, 0.0625), 4, [])), (1.5, 3.0, (None, 1, [(1.0, 0.5)]))],
    ids=["clipped-then-accepted", "tested-once-unclipped"],
)
def test_a_proposal_a_bound_cut_short_is_not_tested_uphill(distance, slope_y, taken):
    """Each coordinate is clipped on its own, so a clipped proposal's slope does not settle
    the shorter ones'. A controlled round: raw log steps ``(2, 1)``, the first coordinate's
    upper bound ``distance`` away, objective change ``-x + slope_y y + x^2 + y^2`` and its
    exact gradient ``(-1, slope_y)``. With the bound 0.125 away, the clipped trials up to
    scale 1/8 are rejected (the full one's slope is +0.875) and scale 1/16 is accepted,
    lowering the objective by 0.04296875. With it 1.5 away, the half step ``(1, 0.5)`` is the
    first no bound clipped: its slope +0.5 is tested there and hands off. Mutation check: the
    unfixed search tests the clipped full trial and hands off at once in both rounds."""
    upper = math.exp(distance)
    config = SimpleNamespace(
        max_backtracks=8,
        backtrack_factor=0.5,
        lower=lambda name: 1e-8,
        upper=lambda name: upper if name == "a" else 1e8,
    )
    tested = []

    def change(steps):
        x, y = steps["a"], steps["b"]
        return -x + slope_y * y + x * x + y * y

    def uphill(steps):
        tested.append((steps["a"], steps["b"]))
        return -steps["a"] + slope_y * steps["b"] >= 0.0

    search = SimpleNamespace(
        outer_config=config,
        state=SimpleNamespace(lambdas={"a": 1.0, "b": 1.0}),
        estimated_names=("a", "b"),
        phase_recorder=None,
        _trial=lambda round_, lambdas, log_steps: log_steps,
        _no_worse=lambda steps: change(steps) <= 0.0,
        _uphill=uphill,
    )
    search._clipped = lambda lambdas: loop._SmoothingSearch._clipped(search, lambdas)
    round_ = SimpleNamespace(
        update=SimpleNamespace(log_steps={"a": 2.0, "b": 1.0}),
        raw_backtracks=0,
        accepted=None,
        plateau_eligible=True,
    )
    loop._SmoothingSearch._backtrack(search, round_)

    accepted, backtracks, uphill_tests = taken
    assert round_.raw_backtracks == backtracks
    assert tested == pytest.approx(uphill_tests, rel=4 * 2.0**-53)
    if accepted is None:
        assert round_.accepted is None
    else:
        steps = (round_.accepted["a"], round_.accepted["b"])
        assert steps == pytest.approx(accepted, rel=4 * 2.0**-53)
        assert change(round_.accepted) == pytest.approx(-0.04296875, rel=16 * 2.0**-53)


def _forced_face_plateau_fit(monkeypatch, outcome, outer="efs+finish"):
    calls = _spy_on_the_endgame(monkeypatch, outcome)
    frame, mu = _linear_x_fixture(seed=6)
    smoothing = fit_dense_distributional(
        frame,
        _tweedie_response(mu, seed=6),
        family=TweedieLSS(),
        predictors=(_mean_predictor(), Predictor("dispersion", {}), Predictor("power", {})),
        weight_contract=WeightContract("prior"),
        lambdas=_cap_start(),
        config=DenseSolverConfig(
            max_iterations=150, tolerance=1.0e-9, coefficient_curvature="observed"
        ),
        efs_config=DistributionalEFSConfig(
            max_iterations=40,
            tolerance=1.0e-12,
            practical_convergence=True,
            outer=outer,
            # With held coefficients, a finish uses max_iterations rather than its own limit.
            max_newton_iterations=16,
        ),
        retain_rows=True,
    ).smoothing
    return calls, smoothing


def _refuse_every_exact_face(monkeypatch):
    monkeypatch.setattr(loop, "_try_joint_exact_face", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(loop, "_try_exact_face", lambda *args, **kwargs: (None, None))


@pytest.mark.parametrize("outer", ["efs+newton", "efs+finish"])
def test_a_refused_cap_lets_the_exact_gradient_decide_first(monkeypatch, outer):
    """A nomination is Fellner--Schall's proposal; the exact gradient answers it before a refusal.
    Mutation check: a finish that returns at the refusal never reaches the endgame."""
    _refuse_every_exact_face(monkeypatch)
    calls, _ = _forced_face_plateau_fit(monkeypatch, lambda outcome: outcome, outer)

    assert calls
    assert calls[0]["state"].evidence.unresolved_upper_bound


def test_plain_efs_has_no_gradient_to_answer_a_refused_cap(monkeypatch):
    _refuse_every_exact_face(monkeypatch)
    calls, smoothing = _forced_face_plateau_fit(monkeypatch, lambda outcome: outcome, "efs")

    assert not calls
    assert smoothing.convergence_reason == "lambda_cap_unresolved"


def test_a_stall_on_a_refused_cap_stays_unresolved(monkeypatch):
    """No plateau held and a stall decides nothing about the nominated cap.
    Mutation check: returning the plateau's stop here reports convergence that never happened."""
    _refuse_every_exact_face(monkeypatch)
    calls, smoothing = _forced_face_plateau_fit(
        monkeypatch, lambda outcome: dataclasses.replace(outcome, kind="max_iterations")
    )

    assert len(calls) == 1
    assert smoothing.convergence_reason == "lambda_cap_unresolved"
    assert not smoothing.converged


@pytest.mark.usefixtures("no_aitken_finish")
def test_a_finish_on_a_face_that_cannot_reach_stationary_leaves_the_stop_to_the_strict_test(
    monkeypatch,
):
    """Only the strict stop revalidates a face, so a plateau cannot publish one unchecked."""
    calls, smoothing = _forced_face_plateau_fit(
        monkeypatch, lambda outcome: dataclasses.replace(outcome, kind="max_iterations")
    )

    assert len(calls) == 1
    assert calls[0]["state"].face is not None
    assert smoothing.convergence_reason != "practical_plateau"
    # The search went back to Fellner--Schall from the plateau's state.
    assert smoothing.history[-1].stage == "efs"
    assert smoothing.terminal_gradient is None
    if smoothing.converged:
        assert tuple(smoothing.terminal_endpoint_directions) == tuple(
            smoothing.terminal_fit.coefficient_face.component_names
        )


def test_a_gradient_within_reml_tol_at_a_cap_is_not_cap_pressure(monkeypatch):
    """The finish stops an order tighter than ``reml_tol``; the cap decision stays at it."""
    stop_bar = 1e-4
    real_endgame = loop.run_newton_endgame
    real_derivatives = newton_module.laml_derivatives
    outward = {}
    verdicts = {}

    def forced_gradient(*args, **kwargs):
        derivatives = real_derivatives(*args, **kwargs)
        gradient = np.zeros_like(derivatives.gradient)
        gradient[derivatives.names.index(outward["name"])] = outward["value"]
        return dataclasses.replace(
            derivatives,
            gradient=gradient,
            gradient_certificate=np.zeros_like(derivatives.gradient_certificate),
        )

    def judge_then_run(*args, **kwargs):
        state = kwargs["state"]
        assert kwargs["cap_tolerance"] == state_tolerance
        outward["name"] = next(iter(state.lambdas))
        outward["value"] = -5.0 * stop_bar * (1.0 + abs(state.objective))
        with monkeypatch.context() as forced:
            forced.setattr(newton_module, "laml_derivatives", forced_gradient)
            for label, cap_tolerance in (("stop bar", None), ("reml_tol", 10.0 * stop_bar)):
                verdicts[label] = real_endgame(
                    *args,
                    **{
                        **kwargs,
                        "efs_config": dataclasses.replace(kwargs["efs_config"], tolerance=stop_bar),
                        "cap_tolerance": cap_tolerance,
                        "upper_bounds": {outward["name"]: state.lambdas[outward["name"]]},
                        "history": list(kwargs["history"]),
                        "coefficient_fits": list(kwargs["coefficient_fits"]),
                    },
                ).kind
        return real_endgame(*args, **kwargs)

    monkeypatch.setattr(loop, "run_newton_endgame", judge_then_run)
    state_tolerance = 1e-6
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response, reml_tol=state_tolerance)

    assert verdicts == {"stop bar": "cap_pressure", "reml_tol": "stationary"}


@pytest.mark.parametrize("outward", [False, True], ids=["interior-stop", "outward-stop"])
def test_a_finish_that_finds_cap_pressure_discloses_it(monkeypatch, outward):
    """Both stops report the same outcome, so rounding between them cannot choose one.
    Mutation check: an outward finish counting cap pressure as a stall keeps its plateau."""

    def at_the_cap(outcome):
        return dataclasses.replace(
            outcome, kind="cap_pressure", cap_pressure=("location:x#wiggle",)
        )

    calls = _spy_on_the_endgame(monkeypatch, at_the_cap)
    if outward:
        monkeypatch.setattr(loop, "_practical_outward_window", lambda **kwargs: True)
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response)

    fitted = model._require_fitted()
    smoothing = fitted.smoothing
    assert len(calls) == 1
    assert np.all(np.isfinite(fitted.inference.covariance))
    assert smoothing.convergence_reason == "lambda_cap_unresolved"
    assert not smoothing.converged


def test_a_default_fit_replays_with_the_finish():
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response)
    assert model._clone_with_replaced_terms({})._fit_settings["outer"] == "efs+finish"


def _search_on_a_linear_tail(rate, estimate_over_ceiling):
    """A default search after two ordinary rounds whose objective falls contract at ``rate``.

    Falls d / rate then d leave d rate / (1 - rate) to the limit (Aitken), set at
    ``estimate_over_ceiling`` times the plateau's ceiling ``plateau_tolerance * (1 + |V|)``.
    """
    name = "location:x#wiggle"
    config = DistributionalEFSConfig(outer="efs+finish", practical_convergence=True)
    search = loop._SmoothingSearch.__new__(loop._SmoothingSearch)
    search.outer_config, search.mode = config, loop._OUTER_MODES["efs+finish"]
    search.history, search.newton_budget = [], loop._FINISH_ITERATIONS
    search.aitken, search.layout = "available", SimpleNamespace(held=(), held_scales=())
    search.windows = loop._PlateauWindows()
    search.windows.ordinary_run = 2
    objective = 1.0e4
    ceiling = config.plateau_tolerance * (1.0 + objective)
    search.fall = estimate_over_ceiling * ceiling * (1.0 - rate) / rate
    search.previous_fall = search.fall / rate
    evidence = loop._FreshRawEvidence(
        (), (name,), SimpleNamespace(raw_log_steps={name: 0.1}), 10.0 * config.tolerance, (), ()
    )
    search.state = loop.EndgameState({name: 1.0}, None, objective, None, evidence, 0)
    return search, ceiling


@pytest.mark.parametrize("rate", [0.8, 0.95])
def test_aitken_s_estimate_of_the_fall_left_hands_a_linear_tail_to_the_finish(monkeypatch, rate):
    """Within the plateau's bar the estimated fall left starts the finish, once in a search.

    Beyond the bar every round's own fall is still within it: the estimate decides, not the
    one-round change the practical plateau reads.
    """
    started = []
    search, _ = _search_on_a_linear_tail(rate, 0.5)
    monkeypatch.setattr(search, "_run_endgame", lambda: started.append(search.aitken))
    search._stop_or_hand_off(loop._Round(3, None, 0.1))
    assert started == ["running"]
    search._stop_or_hand_off(loop._Round(4, None, 0.1))
    assert started == ["running"]

    search, ceiling = _search_on_a_linear_tail(rate, 2.0)
    monkeypatch.setattr(search, "_run_endgame", lambda: started.append(search.aitken))
    assert search.fall < ceiling
    assert search._stop_or_hand_off(loop._Round(3, None, 0.1)) is None
    assert started == ["running"]


@pytest.mark.parametrize(("shift", "fall"), [(0.0, 1.0), (0.1, 1.0), (0.1, 0.001)])
def test_a_held_step_that_gives_the_accepted_fit_back_is_no_step(monkeypatch, shift, fall):
    """A smoothing search with held parameters would loop indefinitely if it accepted an unmoved trial or one whose criterion drop is only rounding noise.

    A moved trial is accepted only when the criterion falls by at least 0.01 of its directional slope along the step.
    """
    accepted = np.array([1.0, 2.0])
    search = loop._SmoothingSearch.__new__(loop._SmoothingSearch)
    search.state = SimpleNamespace(
        fit=SimpleNamespace(coefficients=accepted), lambdas={}, objective=1.0
    )
    search.outer_config, search.mode = SimpleNamespace(max_backtracks=2), loop._OUTER_MODES["efs"]
    search.coefficient_fits, search.estimated_names, taken = [], (), []
    held = SimpleNamespace(
        length=1.0, step=np.ones(1), directions=np.eye(2)[:, :1], gradient=-np.ones(1)
    )
    search.held_pace = SimpleNamespace(
        least=0.0, last=None, step=lambda here, _: here, learn=lambda share: None
    )
    fit = SimpleNamespace(coefficients=accepted + shift)
    for name, value in (
        ("_held_here", held),
        ("_trial_fit", (fit, None, True)),
        ("_objective_of", 1.0 - fall),
        ("_active_set_changed", None),
    ):
        monkeypatch.setattr(search, name, lambda *_, value=value: value, raising=False)
    monkeypatch.setattr(loop, "rank_matched_objectives", lambda *pairs: pairs[1::2])
    monkeypatch.setattr(search, "_take", taken.append)
    gains = shift > 0.0 and fall > 0.01
    assert search._move_held() is gains
    assert [trial.fit for trial in taken] == ([fit] if gains else [])


@pytest.mark.usefixtures("no_uphill_handoff")
def test_a_stalled_aitken_finish_leaves_the_rounds_to_reach_their_plateau(monkeypatch):
    """The early finish runs at the objective's resolution; stalled, the rounds go on and the
    plateau's finish runs at its own bar."""
    monkeypatch.setattr(
        loop._SmoothingSearch, "_aitken_hands_off", lambda search: search.aitken == "available"
    )
    real_endgame, calls = loop.run_newton_endgame, []

    def stall_the_first(*args, **kwargs):
        calls.append((kwargs["efs_config"].tolerance, len(kwargs["history"])))
        if len(calls) == 1:
            return loop.NewtonEndgameOutcome(
                "gradient_unresolved", kwargs["state"], None, None, (), 0, 0
            )
        return real_endgame(*args, **kwargs)

    monkeypatch.setattr(loop, "run_newton_endgame", stall_the_first)
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response)

    smoothing = model._require_fitted().smoothing
    (early_bar, early_rounds), (plateau_bar, plateau_rounds) = calls
    assert early_bar == smoothing.config.objective_tolerance
    assert plateau_bar == loop._FINISH_TOLERANCE * smoothing.config.tolerance
    assert early_rounds < plateau_rounds
    assert smoothing.convergence_reason == "stationary"
    assert smoothing.matched_certified


@pytest.mark.parametrize("resolution", [0.0, 1.0e-9])
def test_an_early_finish_stops_at_the_finer_of_its_positive_tolerances(resolution):
    """The early finish stops at the objective's resolution where that is finer than the
    endgame's tolerance; zero resolution or a layout with held coefficients keeps the
    endgame's own tolerance."""
    config = DistributionalEFSConfig(
        outer="efs+finish",
        practical_convergence=True,
        plateau_tolerance=1.0e-4,
        objective_tolerance=resolution,
    )
    search = loop._SmoothingSearch.__new__(loop._SmoothingSearch)
    search.outer_config, search.endgame_config = config, loop._endgame_config(config)
    search.aitken, search.layout = "running", SimpleNamespace(held=())
    endgame = search.endgame_config.tolerance
    assert resolution < endgame
    assert search._finish_config().tolerance == (resolution or endgame)
    search.layout.held = (3,)
    assert search._finish_config().tolerance == endgame


def test_the_early_finish_walks_its_table():
    """Every move the table lists is made and every other is refused. Only ``available`` hands
    off and no move returns to it, so the finish runs once; a stall rewinds to ``spent``. A
    rejected round spends the hand-off and never starts it, so its finish keeps the plateau's
    bar."""
    moves = loop._AITKEN_MOVES
    for state, event in itertools.product(
        ("available", "running", "spent"), ("hand_off", "stall", "round", "reject")
    ):
        search = SimpleNamespace(aitken=state)
        target = moves.get((state, event))
        if target is None:
            with pytest.raises(ValueError, match=event):
                loop._SmoothingSearch._move_aitken(search, event)
        else:
            loop._SmoothingSearch._move_aitken(search, event)
        assert search.aitken == (target or state)
    assert {state for state, event in moves if event == "hand_off"} == {"available"}
    assert "available" not in {
        target for (state, _), target in moves.items() if state != "available"
    }
    assert moves[("running", "stall")] == "spent"
    assert {state: target for (state, event), target in moves.items() if event == "reject"} == {
        "available": "spent",
        "spent": "spent",
    }


def _gaussian_with_a_random_effect():
    """Sol's case: 160 rows with a random effect, whose early finish lands nothing."""
    rng = np.random.default_rng(83)
    x, z = rng.uniform(-1.0, 1.0, 160), rng.uniform(-1.0, 1.0, 160)
    frame = pd.DataFrame({"x": x, "z": z, "g": rng.choice(list("abcdefgh"), 160)})
    noise = np.exp(-0.2 + 0.25 * np.cos(2.0 * z)) * rng.normal(size=160)
    family = GaussianLS()
    model = SuperLSS(
        family,
        family.location(s("x", kind="cr", k=7), re("g")),
        family.scale(s("z", kind="cr", k=5)),
    )
    return model, frame, 0.3 * np.sin(4.4 * x) + noise, ()


def _gamma_with_an_endpoint_trial():
    """100 GammaLS rows (seed 51) whose early finish takes ``mean:x#wiggle`` to its bound."""
    from superglm.distributional import GammaLS

    rng = np.random.default_rng(51)
    x, z = rng.uniform(-1.0, 1.0, 100), rng.uniform(-1.0, 1.0, 100)
    shape = np.exp(0.2 + 0.25 * np.cos(2.0 * z))
    family = GammaLS()
    model = SuperLSS(
        family, family.mean(s("x", kind="cr", k=7)), family.scale(s("z", kind="cr", k=5))
    )
    return model, pd.DataFrame({"x": x, "z": z}), rng.gamma(shape, 1.0 / shape), ("mean:x#wiggle",)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("case", [_gaussian_with_a_random_effect, _gamma_with_an_endpoint_trial])
def test_a_stalled_early_finish_leaves_no_trace(monkeypatch, case):
    """Pins that a stalled early finish is rewound whole: the fit is the one its rounds reach
    without it.

    Each case's early finish runs its Newton steps and is then made to stall. In Sol's
    random-effect case a finish kept spent left the plateau no finish (random-effect EDF 0.471
    against 0.00078). The gamma case's early finish takes ``mean:x#wiggle`` to its bound; a
    trial kept from it leaves the rounds that follow neither that trial nor that cap to make.
    """
    model, frame, response, landed = case()
    reference = case()[0]
    with monkeypatch.context() as patch:
        patch.setattr(loop._SmoothingSearch, "_aitken_hands_off", lambda search: False)
        reference.fit_reml(frame, response, reml_plateau_tol=1e-4)
    real_endgame, real_round, early, resumed = (
        loop.run_newton_endgame,
        loop._SmoothingSearch._fellner_schall_round,
        [],
        [],
    )

    def search_state(search):
        return (
            search.newton_budget,
            set(search.endpoint_tried),
            set(search.endpoint_caps),
            len(search.history),
            len(search.coefficient_fits),
            search.state.objective,
        )

    def stall_the_early_finish(*args, **kwargs):
        started = search_state(kwargs["endpoint_trial"].__self__)
        outcome = real_endgame(*args, **kwargs)
        if not early:
            early.append((kwargs["efs_config"], outcome, started, kwargs["state"]))
        # The stalled finish runs again on the exact Hessian from where it started, and stalls.
        if kwargs["state"] is early[0][3]:
            outcome = dataclasses.replace(outcome, kind="gradient_unresolved")
        return outcome

    def note_the_round_after(search):
        if early and not resumed:
            resumed.append(search_state(search))
        return real_round(search)

    monkeypatch.setattr(loop, "run_newton_endgame", stall_the_early_finish)
    monkeypatch.setattr(loop._SmoothingSearch, "_fellner_schall_round", note_the_round_after)
    model.fit_reml(frame, response, reml_plateau_tol=1e-4)

    ((config, outcome, started, _state),) = early
    assert resumed == [started]
    assert config.tolerance == config.objective_tolerance
    assert outcome.newton_iterations > 0 and outcome.endpoint_components == landed
    fitted, expected = model._require_fitted().smoothing, reference._require_fitted().smoothing

    def rows(smoothing):
        return [
            (row.stage, dict(row.lambdas_after), row.objective_after, row.endpoint_components)
            for row in smoothing.history
        ]

    assert (fitted.convergence_reason, fitted.objective) == (
        expected.convergence_reason,
        expected.objective,
    )
    assert dict(fitted.lambdas) == dict(expected.lambdas)
    assert rows(fitted) == rows(expected)


def test_aitken_s_window_starts_again_where_the_retained_rank_changes(monkeypatch):
    """Falls measured over different retained subspaces are not one sequence.

    Sol's case: the rank-4 and rank-3 curvatures of the rank-matched comparison's test, two
    steps each falling 1 on the subspace both keep. Dropping the fourth direction turns the
    second raw fall into 1 - log(1e9) / 2 = -9.36, which Aitken's estimate reads as nothing
    left; the step that changes the rank starts the window again, so no finish is started.
    """
    from tests.test_distributional_efs import _rank_fit

    rng = np.random.default_rng(3)
    basis, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    shared = [3.0, 1.5, 0.7]
    fits = [_rank_fit(basis @ np.diag([*shared, last]) @ basis.T) for last in (1.0e-9, 1.0e-9, 0.0)]
    search, _ = _search_on_a_linear_tail(0.8, 0.5)
    name = next(iter(search.state.lambdas))
    search.estimated_names, search.windows.ordinary_run, search.penalty_memo = (name,), 0, None
    monkeypatch.setattr(search, "_evidence", lambda _memo: search.state.evidence)
    started = []
    monkeypatch.setattr(search, "_run_endgame", lambda: started.append(True))
    objective = search.state.objective
    for index, fit in enumerate(fits):
        fit.theta, fit.terminal_curvature = np.zeros((1, 2)), None
        rise = 0.0 if index < 2 else 0.5 * float(np.log(1.0e9))
        if index:
            objective += rise - 1.0
            trial = loop._Trial(fit, index, {name: 1.0 + index}, {name: 0.1}, objective)
            round_ = loop._Round(index, None, 0.1, fit_indices=[index])
            round_.accept_as_proposed(trial, search.estimated_names)
            before = search.state.fit
            search._adopt_round(round_, trial)
            search._count_plateau(round_, before)
            search._stop_or_hand_off(round_)
        else:
            search.state = dataclasses.replace(search.state, fit=fit, objective=objective)
    assert search.fall == pytest.approx(1.0 - 0.5 * math.log(1.0e9), abs=1.0e-9)
    assert search.windows.ordinary_run == 0
    assert started == []


def test_fits_that_discard_different_directions_retain_different_subspaces():
    """Equal ranks are one subspace only where the discarded directions agree."""
    from superglm.distributional.smoothing.objective import same_retained_subspace
    from tests.test_distributional_efs import _rank_fit

    rng = np.random.default_rng(5)
    basis, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    one, other, full = ([3.0, 1.5, 0.7, 0.0], [3.0, 1.5, 0.0, 0.7], [3.0, 1.5, 0.7, 0.4])
    fit = {
        key: _rank_fit(basis @ np.diag(values) @ basis.T)
        for key, values in (("one", one), ("other", other), ("full", full))
    }
    again = _rank_fit(basis @ np.diag([2.0, 1.0, 0.5, 0.0]) @ basis.T)
    assert same_retained_subspace(fit["one"], again)
    assert same_retained_subspace(fit["full"], fit["full"])
    assert not same_retained_subspace(fit["one"], fit["other"])
    assert not same_retained_subspace(fit["one"], fit["full"])


def _flat_direction(real_derivatives, slope, curvature):
    """Derivatives with one direction of slope ``slope`` and curvature ``curvature``."""

    def forced(*args, **kwargs):
        derivatives = real_derivatives(*args, **kwargs)
        count = len(derivatives.names)
        gradient = np.zeros(count)
        gradient[0] = slope
        hessian = curvature * np.eye(count)
        exact = derivatives.hessian is not None
        return dataclasses.replace(
            derivatives,
            gradient=gradient,
            gradient_certificate=np.zeros(count),
            penalty_hessian=hessian,
            hessian=hessian if exact else None,
            hessian_certificate=np.zeros((count, count)) if exact else None,
        )

    return forced


@pytest.mark.usefixtures("no_uphill_handoff")
def test_the_aitken_finish_holds_every_arm_of_its_stop_at_the_objective_s_resolution(
    monkeypatch,
):
    """One direction gets slope g, half the plateau finish's bar on the objective's scale, and
    unit curvature, which places its minimum (no flat-direction hold) with a decrement far
    inside the objective's resolution: the plateau's finish stops at once, and so would a
    finish whose decrement arm alone were tightened; the early finish takes the Newton step."""
    searches = []
    real_finish_config = loop._SmoothingSearch._finish_config

    def record_search(search):
        searches.append(search)
        return real_finish_config(search)

    monkeypatch.setattr(loop._SmoothingSearch, "_finish_config", record_search)
    real_endgame, real_derivatives = loop.run_newton_endgame, newton_module.laml_derivatives
    verdicts = {}

    def judge_once(*args, **kwargs):
        if not verdicts:
            entry, search = kwargs["state"], searches[-1]
            plateau = search.endgame_config
            started, search.aitken = search.aitken, "running"
            early = real_finish_config(search)
            search.aitken = started
            scale = 1.0 + abs(entry.objective)
            slope = 0.5 * plateau.tolerance * scale
            assert slope**2 / 2.0 < early.objective_tolerance * scale
            flat = _flat_direction(real_derivatives, slope, 1.0)
            with monkeypatch.context() as forced:
                forced.setattr(newton_module, "laml_derivatives", flat)
                for label, config in (("plateau", plateau), ("early", early)):
                    outcome = real_endgame(
                        *args,
                        **{
                            **kwargs,
                            "efs_config": config,
                            "endpoint_trial": None,
                            "history": list(kwargs["history"]),
                            "coefficient_fits": list(kwargs["coefficient_fits"]),
                        },
                    )
                    verdicts[label] = (
                        outcome.kind,
                        outcome.newton_iterations,
                        outcome.state is entry,
                    )
        return real_endgame(*args, **kwargs)

    monkeypatch.setattr(loop, "run_newton_endgame", judge_once)
    model, frame, response = _two_smooth_gaussian()
    model.fit_reml(frame, response)

    assert verdicts["plateau"] == ("stationary", 0, True)
    assert verdicts["early"][1] >= 1


def _thin_levels():
    """NEON: 150 positive rows on a wave, in 30 levels of 5 rows that have no effect."""
    rng = np.random.default_rng(7)
    frame = pd.DataFrame({"x": rng.uniform(-1.0, 1.0, 150), "g": np.arange(150) % 30})
    noise = np.exp((0.3 + 0.1 * frame["x"]) * rng.logistic(size=150))
    return frame, (np.exp(np.sin(3.0 * frame["x"])) * noise).to_numpy()


def test_a_held_scale_s_last_rounds_go_to_the_finish(monkeypatch):
    """NEON: Beside a variance close to zero the cheap Newton test never passes, and the rounds ran
    out before the finish was tried: it starts once only its own steps are left, and not at once
    in a search given few rounds.
    """
    search, _ = _search_on_a_linear_tail(0.95, 2.0)
    search.layout = SimpleNamespace(held=(0,), held_scales=(0,))
    monkeypatch.setattr(search, "_held_shift", lambda: np.zeros(1))
    monkeypatch.setattr(search, "_newton_is_near", lambda: False)

    def handed(limit, rounds):
        search.outer_config = dataclasses.replace(search.outer_config, max_iterations=limit)
        search.history = [None] * rounds
        return search._aitken_hands_off()

    steps = loop._FINISH_ITERATIONS
    assert [handed(100, 100 - steps - 1), handed(100, 100 - steps)] == [False, True]
    assert [handed(steps + 4, 4), handed(steps + 4, steps)] == [False, True]


@pytest.mark.parametrize("fails", ["first trial", "start fit", "first trial and stronger search"])
def test_a_start_with_a_failed_fit_is_left_for_a_stronger_one(monkeypatch, fails):
    """NEON: A start fit or first trial fit that does not converge sends the search to
    ``_SECOND_START``; where that search fails too, the family's own start is searched to its end.
    """
    frame, y = _thin_levels()
    fit = lambda **start: (  # noqa: E731
        SuperLSS(sg.LogLogisticLSS(), scale=[s("x", k=6), sg.cat("g")], shape=[s("x", k=5)])
        .fit_reml(frame, y, **start)
        ._require_fitted()
    )
    both = fails.endswith("search")
    expected = fit(**({} if both else {"initial_lambda": 10.0}))
    search, failed = loop._SmoothingSearch, []
    trial, first, run = search._trial_fit, search._first_fit, search.run

    def trial_fails_once(self, lambdas, shift):
        found, tolerance, stationary = trial(self, lambdas, shift)
        failed.append(stationary)
        return found, tolerance, stationary and len(failed) > 1

    def start_fails_once(self, *start):
        failed.append(True)
        return dataclasses.replace(first(self, *start), converged=len(failed) > 1)

    def ends(self):
        result = run(self)
        again = self.outer_config.initial_lambda == 10.0
        return dataclasses.replace(result, converged=result.converged and not again)

    if fails == "start fit":
        monkeypatch.setattr(search, "_first_fit", start_fails_once)
    else:
        monkeypatch.setattr(search, "_trial_fit", trial_fails_once)
    if both:
        monkeypatch.setattr(search, "run", ends)
    model = fit()
    assert failed[0]
    assert model.smoothing.set_aside.coefficient_fits >= 1
    np.testing.assert_array_equal(model.result.coefficients, expected.result.coefficients)
