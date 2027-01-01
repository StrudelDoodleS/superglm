"""Refresh an old negative-curvature verdict once BFGS approaches a stop."""

import math
from dataclasses import replace

import numpy as np
import pytest
from benchmarks._c3_c1_fixtures import lss_model, marked_book
from benchmarks.c3_c1_complete_fit import gaussian_fragmented_fixture

from superglm.distributional import GammaLS
from superglm.distributional.smoothing import newton
from superglm.distributional.smoothing.derivatives import LamlDerivativeError
from superglm.distributional.solver.curvature import CurvaturePolicyError

pytestmark = pytest.mark.usefixtures("scale_at_the_fitted_means")


def _case(kind):
    if kind == "gaussian":
        model, frame, y, *_ = gaussian_fragmented_fixture(4096, 4)
        return model, frame, y
    book = marked_book(10000, tail=True)
    keep = (book["policy"] < 10000) & (book["losses"] > 2000)
    frame = book["frame"].iloc[book["policy"][keep]].reset_index(drop=True)
    return lss_model(GammaLS(), 3), frame, book["losses"][keep] - 2000


@pytest.mark.pins_behaviour
@pytest.mark.usefixtures("no_endpoint_trial")
@pytest.mark.parametrize("kind", ["gaussian", "gamma"])
def test_newton_refreshes_indefinite_curvature_after_accepted_bfgs_steps(monkeypatch, kind):
    """Pin the fresh Hessian an endgame forms after its first one was indefinite.

    The old Hessian must not veto completion at every later accepted point.
    On the unfixed solver, the Gaussian fit exhausts the Newton budget despite
    satisfying the gradient, objective-change and remaining-gain checks: it
    requests one Hessian and retains its negative-curvature flag throughout.
    The search makes no endpoint trial, which would take a flat penalty to its
    cap past the point where the curvature is indefinite.
    """
    real_derivatives = newton.laml_derivatives
    real_freeze = newton.freeze_flat_directions
    hessians = []
    gradient_fits = []
    gradient_workspaces = []
    gradients = []
    active_masks = []

    def record_freeze(*args, **kwargs):
        result = real_freeze(*args, **kwargs)
        gradient = gradients[-1]
        active_masks.append(
            ~np.asarray(result.frozen) & (gradient.gradient_certificate < np.abs(gradient.gradient))
        )
        return result

    def record_derivatives(*args, **kwargs):
        if kwargs["want_hessian"]:
            assert kwargs["fit"] is gradient_fits[-1]
            assert kwargs["reuse"] is gradient_workspaces[-1]
        result = real_derivatives(*args, **kwargs)
        if kwargs["want_hessian"]:
            hessians.append((kwargs["fit"], dict(kwargs["lambdas"]), result, active_masks[-1]))
        else:
            gradient_fits.append(kwargs["fit"])
            gradient_workspaces.append(kwargs["reuse"])
            gradients.append(result)
        return result

    monkeypatch.setattr(newton, "laml_derivatives", record_derivatives)
    monkeypatch.setattr(newton, "freeze_flat_directions", record_freeze)
    model, frame, y = _case(kind)
    model.fit_reml(frame, y, outer="efs+newton", practical_reml=False)
    smoothing = model._require_fitted().smoothing

    first_fit, first_lambdas, first, active = hessians[0]
    # The initial negative eigenvalue is separated from both the derivative
    # certificate and a conservative relative perturbation of the matrix.
    block = first.hessian[np.ix_(active, active)]
    error = np.linalg.norm(first.hessian_certificate[np.ix_(active, active)], 2)
    error += np.sqrt(np.finfo(float).eps) * np.linalg.norm(block, 2)
    assert np.linalg.eigvalsh(block)[0] < -error
    assert len(hessians) > 1, "an old indefinite Hessian needs a fresh evaluation near a stop"
    assert hessians[-1][0] is not first_fit
    assert hessians[-1][1] != first_lambdas
    assert any(item.accepted and item.step_source == "bfgs" for item in smoothing.history)
    assert smoothing.converged and smoothing.matched_certified
    assert smoothing.convergence_reason == "stationary"
    assert smoothing.iterations < smoothing.config.max_iterations
    assert gradient_fits[-1] is smoothing.terminal_fit
    assert smoothing.terminal_evidence_fresh
    assert smoothing.terminal_projected_gradient_norm <= smoothing.stationarity_bar
    assert all(
        value <= smoothing.stationarity_bar
        for value in smoothing.terminal_gradient_certificate.values()
    )


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("failure", ["unavailable", "untrusted"])
def test_failed_curvature_refresh_keeps_bounded_bfgs_fallback(monkeypatch, failure):
    """A refresh failure keeps the accepted state and the existing inverse memory.

    Pins the fallback for the two refreshes that fail; an indefinite refresh is curvature
    the modified Newton step takes, not a failure (#758).

    ``max_reml_iter=30`` bounds warm-up and endgame together. Whether the fallback
    reaches stationarity inside it depends on the BLAS build's path, so the test
    checks whichever stop it takes.
    """
    real_derivatives = newton.laml_derivatives
    hessian_calls = []
    gradient_fits = []
    gradients = []

    def fail_refresh(*args, **kwargs):
        if kwargs["want_hessian"]:
            hessian_calls.append(dict(kwargs["lambdas"]))
            if len(hessian_calls) > 1 and failure == "unavailable":
                raise LamlDerivativeError("injected unavailable Hessian at curvature refresh")
        else:
            gradient_fits.append(kwargs["fit"])
        result = real_derivatives(*args, **kwargs)
        if not kwargs["want_hessian"]:
            gradients.append(result)
        if kwargs["want_hessian"] and len(hessian_calls) > 1 and failure == "untrusted":
            result = replace(
                result,
                hessian_certificate=np.full_like(
                    result.hessian, 1.0 + np.linalg.norm(result.hessian, 2)
                ),
            )
        return result

    monkeypatch.setattr(newton, "laml_derivatives", fail_refresh)
    model, frame, y = _case("gaussian")
    model.fit_reml(frame, y, outer="efs+newton", practical_reml=False, max_reml_iter=30)
    smoothing = model._require_fitted().smoothing

    assert len(hessian_calls) > 1
    assert any(
        item.accepted
        and item.step_source == "bfgs"
        and dict(item.lambdas_before) == hessian_calls[1]
        for item in smoothing.history
    )
    assert smoothing.iterations <= smoothing.config.max_iterations
    assert gradient_fits[-1] is smoothing.terminal_fit
    assert smoothing.terminal_fit.converged
    assert dict(smoothing.terminal_gradient) == dict(
        zip(gradients[-1].names, gradients[-1].gradient, strict=True)
    )
    assert dict(smoothing.terminal_gradient_certificate) == dict(
        zip(gradients[-1].names, gradients[-1].gradient_certificate, strict=True)
    )
    assert smoothing.smoothing_hessian is None
    assert smoothing.smoothing_hessian_certificate is None
    if failure == "unavailable":
        assert len(hessian_calls) > 2
    if not smoothing.converged:
        assert smoothing.convergence_reason == "max_iterations"
    if smoothing.converged:
        # The existing fallback contract certifies first-order stationarity;
        # it does not claim a positive-definite terminal Hessian.
        assert smoothing.convergence_reason == "stationary"
        assert smoothing.terminal_evidence_fresh
        assert smoothing.terminal_projected_gradient_norm <= smoothing.stationarity_bar
        assert all(
            value <= smoothing.stationarity_bar
            for value in smoothing.terminal_gradient_certificate.values()
        )


class _EndgameEntryError(Exception):
    """Raised in place of the endgame, carrying the call the search made."""


def _controlled_endgame(
    monkeypatch,
    value,
    gradient,
    hessian,
    certificate,
    budget,
    *,
    penalty_hessian=lambda r: np.eye(r.size),
    newton_hessian="exact",
    outer="efs+newton",
    handed_off=False,
):
    """The endgame from log lambdas ``(0, 0)`` on a controlled objective with exact derivatives.

    The entry call is the two-smooth Gaussian search's own. Every trial fit returns the entry fit
    with ``value`` at the trial's log lambdas; every derivative pass reports ``gradient``, the
    derivative-free Hessian ``penalty_hessian`` and, when asked, ``hessian`` with a Hessian
    certificate of ``certificate`` in every entry; the endgame steps on the curvature
    ``newton_hessian`` names, under the schedule ``outer``. ``handed_off`` starts it behind the
    warm-up's last round, at no objective change, so the start may itself be a stop. Returns the
    outcome, the iteration records and each ``newton``/``bfgs`` direction's active mask.
    """
    from superglm.distributional.smoothing import loop

    from .test_distributional_newton_practical_handoff import _two_smooth_gaussian

    def capture(*args, **kwargs):
        raise _EndgameEntryError(args, kwargs)

    model, frame, y = _two_smooth_gaussian()
    with monkeypatch.context() as patch, pytest.raises(_EndgameEntryError) as entry:
        patch.setattr(loop, "run_newton_endgame", capture)
        model.fit_reml(frame, y, outer="efs+newton", practical_reml=False)
    args, kwargs = entry.value.args
    state = kwargs["state"]
    real_derivatives, real = newton.laml_derivatives, {}

    def derivatives(*a, **kw):
        result = real.setdefault("pass", real_derivatives(*a, **kw))
        rho = np.log([kw["lambdas"][name] for name in result.names])
        h = hessian(rho) if kw["want_hessian"] else None
        return replace(
            result,
            gradient=gradient(rho),
            gradient_certificate=np.zeros(rho.size),
            penalty_hessian=penalty_hessian(rho),
            hessian=h,
            hessian_certificate=None if h is None else np.full_like(h, certificate),
        )

    events = []
    real_newton, real_bfgs = newton.newton_direction, newton.bfgs_direction
    monkeypatch.setattr(newton, "laml_derivatives", derivatives)
    monkeypatch.setattr(
        newton,
        "newton_direction",
        lambda g, h, active, **kw: (
            events.append(("newton", active.copy())) or real_newton(g, h, active, **kw)
        ),
    )
    monkeypatch.setattr(
        newton,
        "bfgs_direction",
        lambda g, m, active, **kw: (
            events.append(("bfgs", active.copy())) or real_bfgs(g, m, active, **kw)
        ),
    )
    monkeypatch.setattr(
        newton._TrialFitter,
        "fit",
        lambda self, lambdas, **kw: (kw["reuse_source"], value(np.log(list(lambdas.values())))),
    )
    monkeypatch.setattr(newton, "_fresh_raw_evidence", lambda *a, **kw: state.evidence)
    start = replace(
        state,
        lambdas=dict.fromkeys(state.lambdas, 1.0),
        objective=value(np.zeros(2)),
        terminal_fit_index=0,
    )
    history = []
    if handed_off:
        history.append(
            replace(
                kwargs["history"][-1],
                lambdas_after=dict(start.lambdas),
                objective_before=start.objective,
                objective_after=start.objective,
            )
        )
    outcome = newton.run_newton_endgame(
        *args,
        **{
            **kwargs,
            "state": start,
            "efs_config": replace(kwargs["efs_config"], newton_hessian=newton_hessian, outer=outer),
            "history": history,
            "coefficient_fits": [state.fit],
            "budget": budget,
            "endpoint_trial": None,
            "upper_bounds": None,
        },
    )
    return outcome, [item for item in history if item.stage == "newton"], events


def test_a_hessian_with_an_uncertified_diagonal_steps_the_rest_by_newton(monkeypatch):
    """WPS16 §3.1 4(b), (e): an exact Hessian whose certificate signs some active diagonals but
    not all steps the signed terms by Newton on their block and the others by the quasi-Newton
    step on theirs, so the step descends. Hessian ``diag(1, 0.05)`` under a certificate of
    ``0.05``, which signs only the first; the unfixed search discarded the Hessian and stepped
    every term by BFGS from the identity."""
    outcome, steps, events = _controlled_endgame(
        monkeypatch,
        lambda r: 0.02 * (r[0] + r[1]) + 0.5 * r[0] ** 2 + 0.025 * r[1] ** 2,
        lambda r: np.array([0.02 + r[0], 0.02 + 0.05 * r[1]]),
        lambda r: np.diag([1.0, 0.05]),
        certificate=0.05,
        budget=1,
    )
    assert [(kind, mask.tolist()) for kind, mask in events[:2]] == [
        ("newton", [True, False]),
        ("bfgs", [False, True]),
    ]
    (step,) = steps
    assert step.step_source == "newton" and step.accepted
    np.testing.assert_allclose(list(step.proposed_log_steps.values()), [-0.02, -0.02], rtol=1e-12)
    assert outcome.newton_iterations == 1 and outcome.bfgs_iterations == 0


@pytest.mark.pins_behaviour
def test_a_refused_mixed_step_retries_the_full_quasi_newton_step(monkeypatch):
    """Pins the retry of #846, on a diagonal its certificate cannot sign (#758 signs a negative one).

    WPS16 §3.1 4(e): when every backtrack of the mixed step is refused, the full quasi-Newton
    step from the same point is tried on the Hessian pass already formed. On
    ``0.02 (x + y) + 5e-5 x^2 + 1e5 x^4 - 5e-7 y^2`` from ``(0, 0)`` under a certificate of
    ``1e-6``, which signs ``x``'s curvature but not ``y``'s, the mixed step ``(-5, -0.02)``
    fails all its trials and the step ``(-0.02, -0.02)`` is accepted at a quarter of its length.
    Mutation check: without the retry the search ends ``objective_rejected`` where it started."""
    hessian_passes = []
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        lambda r: 0.02 * (r[0] + r[1]) + 5e-5 * r[0] ** 2 + 1e5 * r[0] ** 4 - 5e-7 * r[1] ** 2,
        lambda r: np.array([0.02 + 1e-4 * r[0] + 4e5 * r[0] ** 3, 0.02 - 1e-6 * r[1]]),
        lambda r: hessian_passes.append(r) or np.diag([1e-4 + 1.2e6 * r[0] ** 2, -1e-6]),
        certificate=1e-6,
        budget=2,
    )
    mixed, retry = steps
    np.testing.assert_allclose(list(mixed.proposed_log_steps.values()), [-5.0, -0.02], rtol=1e-12)
    assert mixed.step_source == "newton" and not mixed.accepted
    assert retry.step_source == "bfgs" and retry.accepted
    np.testing.assert_allclose(list(retry.proposed_log_steps.values()), [-0.02, -0.02], rtol=1e-12)
    np.testing.assert_allclose(np.log(list(outcome.state.lambdas.values())), [-0.005, -0.005])
    assert len(hessian_passes) == 1
    assert outcome.kind == "max_iterations" and outcome.bfgs_iterations == 1


def test_a_certified_negative_curvature_takes_the_modified_newton_step(monkeypatch):
    """A diagonal its certificate signs is curvature, whichever its sign (#758).

    Hessian ``diag(1, -0.1)`` with a zero certificate on ``0.02 (x + y) + x^2 / 2 - y^2 / 20``:
    the indefinite block takes the modified Newton step ``-g / |h|`` (Gill, Murray and
    Wright 1981; WPS16 §3.1 4(d)), ``(-0.02, -0.2)``, raising the negative eigenvalue by 0.2.
    The unfixed search counted the negative diagonal unsigned and stepped ``y`` by BFGS from
    the identity, ``-0.02``, as it stepped ``lss_gamma``'s ``VehPower`` for two iterations.
    """
    outcome, steps, events = _controlled_endgame(
        monkeypatch,
        lambda r: 0.02 * (r[0] + r[1]) + 0.5 * r[0] ** 2 - 0.05 * r[1] ** 2,
        lambda r: np.array([0.02 + r[0], 0.02 - 0.1 * r[1]]),
        lambda r: np.diag([1.0, -0.1]),
        certificate=0.0,
        budget=1,
    )
    assert [(kind, mask.tolist()) for kind, mask in events] == [("newton", [True, True])]
    (step,) = steps
    assert step.step_source == "newton" and step.accepted
    # The eigensolver's backward error, amplified by the block's condition number of 10.
    tolerance = 64 * 10 * np.finfo(float).eps
    np.testing.assert_allclose(
        list(step.proposed_log_steps.values()), [-0.02, -0.2], rtol=tolerance
    )
    assert step.newton_ridge == pytest.approx(0.2, rel=tolerance)
    assert outcome.newton_iterations == 1 and outcome.bfgs_iterations == 0


def test_a_refused_modified_newton_step_retries_the_full_quasi_newton_step(monkeypatch):
    """A refused modified Newton step falls back as a refused mixed one does (WPS16 §3.1 4(e)).

    On ``0.02 (x + y) + 5e-5 x^2 + 1e5 x^4 - y^2 / 2 + y^4`` from ``(0, 0)`` a zero certificate
    signs both diagonals, ``1e-4`` and ``-1``, and the modified Newton step ``-g / |h|``, capped,
    fails all its trials on the quartic in ``x``. The quasi-Newton step from the identity,
    ``(-0.02, -0.02)``, is accepted at a quarter of its length, and the search ends stationary
    at the objective's minimum. Mutation checks: with no retry the search ends
    ``objective_rejected`` where it started; with the refused step's ``|Lambda|`` seeding the
    memory, the retry repeats that step and is refused too.
    """

    def value(r):
        return (
            0.02 * (r[0] + r[1]) + 5e-5 * r[0] ** 2 + 1e5 * r[0] ** 4 - 0.5 * r[1] ** 2 + r[1] ** 4
        )

    def slope(r):
        return np.array([0.02 + 1e-4 * r[0] + 4e5 * r[0] ** 3, 0.02 - r[1] + 4 * r[1] ** 3])

    def curvature(r):
        return np.diag([1e-4 + 1.2e6 * r[0] ** 2, -1.0 + 12 * r[1] ** 2])

    outcome, steps, _events = _controlled_endgame(
        monkeypatch, value, slope, curvature, certificate=0.0, budget=25
    )
    modified, retry, *_ = steps
    assert modified.step_source == "newton" and modified.newton_ridge > 0.0
    assert not modified.accepted
    assert retry.step_source == "bfgs" and retry.accepted
    np.testing.assert_allclose(np.log(list(retry.lambdas_after.values())), [-0.005, -0.005])
    assert outcome.kind == "stationary"
    # Separable: the minimiser takes the real root of each coordinate's cubic slope with the
    # lower value. About it the objective is strongly convex with modulus ``mu``, its smaller
    # curvature (about 2.1), so ``f - f* <= |g|^2 / (2 mu)``; the factor 2 covers the
    # curvature's change over the distance ``|g| / mu`` left, and ``8 eps`` the rounding of
    # objectives below 1 in size.
    roots = np.roots([4e5, 0.0, 1e-4, 0.02])
    x = roots[np.argmin(np.abs(roots.imag))].real
    y = min(np.roots([4.0, 0.0, -1.0, 0.02]).real, key=lambda t: value([0.0, t]))
    minimiser = np.array([x, y])
    mu = float(np.min(np.diag(curvature(minimiser))))
    final = slope(np.log(list(outcome.state.lambdas.values())))
    gap = outcome.state.objective - value(minimiser)
    eps = np.finfo(float).eps
    assert -8 * eps <= gap <= final @ final / mu + 8 * eps


# ``lss_gamma``'s VehPower tail (#758) as a cubic: f'(0) = 0.154, f'(-1.25) = -0.3 and
# f(-1.25) just below f(0), with the curvature 0.0127 at 0 that asks Newton for -12.2.
_TAIL = (0.154, 0.006335, -0.09347)


def _tail(x):
    a, b, c = _TAIL
    return a * x + b * x**2 + c * x**3, a + 2 * b * x + 3 * c * x**2, 2 * b + 6 * c * x


def test_an_overshooting_newton_step_is_resolved_by_one_interpolation_fit(monkeypatch):
    """The step back into a bracketed minimum resolves an overshoot in at most two fits.

    On ``f(x) + y^2 / 2`` from ``(0, 0)`` the Newton step ``-12.2`` is capped at ``-5`` and
    halving accepts ``x = -1.25``, past the minimum, where the slope along the step has
    turned to twice its size at the start. The minimum along the step is bracketed and the
    objective is cubic along it, so the cubic through both ends (Nocedal and Wright 2006,
    eq. 3.59) is the objective itself and the interpolation step lands on its minimum.
    (``y``, whose gradient is zero, takes its Fellner-Schall step beside ``x``.) Mutation
    check: without that step the quasi-Newton secant steps take seven fits, through the
    points ``lss_gamma``'s took (-0.42, -0.63, -0.74, -0.72, ...).
    """
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        lambda r: _tail(r[0])[0] + 0.5 * r[1] ** 2,
        lambda r: np.array([_tail(r[0])[1], r[1]]),
        lambda r: np.diag([_tail(r[0])[2], 1.0]),
        certificate=0.0,
        budget=8,
    )
    overshoot, *after = steps
    x, y = overshoot.lambdas_after
    eps = np.finfo(float).eps
    assert overshoot.accepted
    assert abs(math.log(overshoot.lambdas_after[x]) + 1.25) <= 4 * eps
    assert after[0].step_source == "interpolation" and after[0].accepted
    assert sum(len(step.coefficient_fit_indices) for step in after) <= 2
    # The minimum of phi(t) = f(t x1) + (t y1)^2 / 2 on the step from (0, 0) to (x1, y1):
    # phi'(t) = 3 c x1^3 t^2 + (2 b x1^2 + y1^2) t + a x1.
    a, b, c = _TAIL
    x1, y1 = (math.log(overshoot.lambdas_after[name]) for name in (x, y))
    quadratic, linear, constant = 3 * c * x1**3, 2 * b * x1**2 + y1**2, a * x1
    fraction = (-linear + math.sqrt(linear**2 - 4 * quadratic * constant)) / (2 * quadratic)
    landed = math.log(after[0].lambdas_after[x])
    # One cubic solve from slopes of size 0.4 over a step of size 1.25: a few roundings of u.
    assert abs(landed - fraction * x1) <= 64 * eps
    assert outcome.kind == "stationary"


@pytest.mark.parametrize(
    ("scale", "slope_after", "overshot"),
    [(1.0, -0.3, True), (1.0e-12, -0.3, False), (1.0, -0.1, False)],
    ids=["overshot", "within-resolution", "within-wolfe-bar"],
)
def test_the_interpolation_step_needs_a_resolvable_overshoot(scale, slope_after, overshot):
    """The zoom takes a step only past a bracketed minimum whose gain clears the objective's
    resolution: a fall the size of rounding locates nothing (the step back could undo a
    step taken within rounding), and a slope within the strong Wolfe bar (0.9 of the start's)
    is no overshoot."""
    step = np.array([-1.25, 0.0])
    start = (np.array([0.154, 0.0]) * scale, np.zeros(2))
    end = (np.array([slope_after, 0.0]) * scale, np.zeros(2))
    fraction = newton.overshoot_minimiser(step, -4.3e-5 * scale, start, end, 1.0e-9)
    assert (fraction is not None) is overshot
    if overshot:
        assert 0.0 < fraction < 1.0


@pytest.mark.pins_behaviour
def test_an_interpolation_step_that_freezing_erases_falls_back_to_the_next_direction(monkeypatch):
    """Pins master's next direction where freezing erases the step back into an overshoot.

    The step back runs along the last step; erased by freezing, it gives way to the next
    direction, as a refused interpolation step does, and the search goes on as master's does.

    On ``f(x) + y / 64 + y^2 / 2``, ``f`` the overshooting tail above, with ``y`` held in the
    first iteration, Newton accepts ``x = -1.25`` past ``f``'s minimum. ``x`` is held from the
    second iteration on, which zeroes the step back along ``x``; ``y``, whose gradient is
    ``1/64``, then takes the unit-curvature step ``-1/64`` and the search ends stationary.
    Mutation check: with an erased interpolation step ending the search, it stops
    ``objective_rejected`` at ``(-1.25, 0)``.
    """
    real_freeze, held = newton.freeze_flat_directions, []

    def hold(*args, **kwargs):
        decision = real_freeze(*args, **kwargs)
        held.append(np.array([False, True]) if not held else np.array([True, False]))
        return replace(decision, frozen=np.asarray(decision.frozen) | held[-1])

    monkeypatch.setattr(newton, "freeze_flat_directions", hold)
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        lambda r: _tail(r[0])[0] + r[1] / 64 + 0.5 * r[1] ** 2,
        lambda r: np.array([_tail(r[0])[1], 1 / 64 + r[1]]),
        lambda r: np.diag([_tail(r[0])[2], 1.0]),
        certificate=0.0,
        budget=8,
    )
    overshoot, after = steps
    eps = np.finfo(float).eps
    assert overshoot.accepted
    np.testing.assert_allclose(
        np.log(list(overshoot.lambdas_after.values())), [-1.25, 0.0], rtol=0, atol=4 * eps
    )
    assert after.step_source != "interpolation" and after.accepted
    # The log lambdas round-trip through exp: a few roundings of u on values of size 1.25.
    np.testing.assert_allclose(
        np.log(list(after.lambdas_after.values())), [-1.25, -1 / 64], rtol=0, atol=4 * eps
    )
    assert outcome.kind == "stationary"


def _counted(curvature, calls):
    """``curvature`` that records each call: the endgame asks for it only on an exact pass."""
    return lambda r: calls.append(r.copy()) or curvature(r)


def _saddle_under_a_small_slope(monkeypatch, outer, budget):
    """The endgame handed off at a saddle of ``100 + x^2/2 - z^2/2 + z^4/4``, ``z = y + 3e-8``.

    At the start ``(0, 0)`` the gradient is ``(0, -3e-8)``, under the stop's bar, and the exact
    Hessian ``diag(1, -1)``; the derivative-free one is the identity everywhere. The minima are
    at ``x = 0``, ``z = 1`` and ``z = -1``. Returns the outcome, the records and the log lambdas
    of every exact Hessian pass.
    """
    exact_passes = []
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        lambda r: 100.0 + r[0] ** 2 / 2 + (r[1] + 3e-8) ** 2 * ((r[1] + 3e-8) ** 2 / 4 - 0.5),
        lambda r: np.array([r[0], (r[1] + 3e-8) * ((r[1] + 3e-8) ** 2 - 1.0)]),
        _counted(lambda r: np.diag([1.0, 3.0 * (r[1] + 3e-8) ** 2 - 1.0]), exact_passes),
        certificate=0.0,
        budget=budget,
        outer=outer,
        handed_off=True,
    )
    return outcome, steps, exact_passes


def test_the_strict_stop_stands_on_an_exact_hessian_formed_there(monkeypatch):
    """``"efs+stationary"`` publishes ``stationary`` only where the exact Hessian, formed at the
    stop itself, is positive definite on the active terms: handed off at a saddle whose slope
    is under the bar, it steps off along the negative curvature to the minimum, and publishes
    that Hessian. The unfixed endgame stopped at the saddle and formed none."""
    outcome, steps, exact_passes = _saddle_under_a_small_slope(monkeypatch, "efs+stationary", 100)
    assert outcome.kind == "stationary"
    assert steps and steps[0].newton_ridge > 0.0
    rho = np.log(list(outcome.state.lambdas.values()))
    np.testing.assert_allclose(rho, [0.0, 1.0], atol=1e-6)
    np.testing.assert_array_equal(exact_passes[-1], rho)
    np.testing.assert_allclose(outcome.derivatives.hessian, np.diag([1.0, 2.0]), rtol=1e-5)


def test_the_strict_search_that_runs_out_on_a_saddle_says_so(monkeypatch):
    """One step from the saddle is not off it: at the iteration limit the search has run out,
    and says so. The unfixed endgame called the saddle ``stationary``."""
    outcome, steps, exact_passes = _saddle_under_a_small_slope(monkeypatch, "efs+stationary", 1)
    assert outcome.kind == "max_iterations"
    assert len(steps) == 1 and steps[0].accepted
    assert len(exact_passes) == 1  # at the hand-off, whose step is taken on it


def test_the_strict_stop_reads_the_terms_whose_slope_has_no_sign(monkeypatch):
    """A free term with no slope to sign takes no step, but the exact Hessian still curves
    downward along it, so the strict search does not call the point ``stationary``. The unfixed
    endgame did."""
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        lambda r: 100.0 + 3e-8 * r[0] + r[0] ** 2 / 2 - r[1] ** 2 / 2 + r[1] ** 4 / 4,
        lambda r: np.array([3e-8 + r[0], r[1] ** 3 - r[1]]),
        lambda r: np.diag([1.0, 3.0 * r[1] ** 2 - 1.0]),
        certificate=0.0,
        budget=100,
        outer="efs+stationary",
        handed_off=True,
    )
    assert outcome.kind == "gradient_unresolved"
    np.testing.assert_allclose(outcome.derivatives.hessian, np.diag([1.0, -1.0]))


@pytest.mark.pins_behaviour
def test_the_other_schedules_stop_at_a_hand_off_on_the_curvature_at_hand(monkeypatch):
    """Pins that only the strict schedule forms the stop's Hessian: ``"efs+newton"`` still ends
    at that hand-off, judged on the derivative-free Hessian, with no step and no exact pass."""
    outcome, steps, exact_passes = _saddle_under_a_small_slope(monkeypatch, "efs+newton", 100)
    assert outcome.kind == "stationary"
    assert not steps and not exact_passes


def test_an_indefinite_derivative_free_hessian_takes_the_exact_pass(monkeypatch):
    """The derivative-free Hessian steps only where its active block is positive definite.

    On ``0.02 (x + y) + (x^2 + y^2) / 2`` from ``(0, 0)`` it is ``[[1, 2], [2, 1]]``,
    indefinite, so the step forms the exact Hessian, the identity, and takes its Newton step
    ``(-0.02, -0.02)`` to the minimum. Mutation check: stepping on that matrix's
    absolute-eigenvalue modification instead proposes ``-g / 3``, ``(-0.0067, -0.0067)``,
    and forms no exact Hessian.
    """
    exact_passes = []
    outcome, steps, events = _controlled_endgame(
        monkeypatch,
        lambda r: 0.02 * (r[0] + r[1]) + 0.5 * (r[0] ** 2 + r[1] ** 2),
        lambda r: np.array([0.02 + r[0], 0.02 + r[1]]),
        _counted(lambda r: np.eye(2), exact_passes),
        certificate=0.0,
        budget=1,
        penalty_hessian=lambda r: np.array([[1.0, 2.0], [2.0, 1.0]]),
        newton_hessian="penalty",
    )
    (step,) = steps
    assert step.step_source == "newton" and step.accepted
    assert step.hessian_certificate is not None and step.newton_ridge == 0.0
    np.testing.assert_allclose(list(step.proposed_log_steps.values()), [-0.02, -0.02], rtol=1e-12)
    assert len(exact_passes) == 1
    assert outcome.newton_iterations == 1 and outcome.bfgs_iterations == 0


def test_a_refused_derivative_free_step_falls_back_to_the_exact_pass(monkeypatch):
    """A refused step on the derivative-free Hessian is retried from the same point on the exact one.

    On ``0.02 (x + y) + 5000 (x^2 + y^2)`` from ``(0, 0)`` the derivative-free Hessian
    ``1e-6 I`` is positive definite and its Newton step, capped at ``(-5, -5)``, fails every
    backtrack (the smallest, ``1/256`` of it, still overshoots the minimum ``2e-6`` away a
    thousand times over). The same point then forms the exact Hessian ``1e4 I``, whose step
    ``(-2e-6, -2e-6)`` is accepted, and the search ends stationary. Mutation check: with no
    fallback the search retries the same refused step until its budget runs out.
    """
    exact_passes = []
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        lambda r: 0.02 * (r[0] + r[1]) + 5.0e3 * (r[0] ** 2 + r[1] ** 2),
        lambda r: np.array([0.02 + 1.0e4 * r[0], 0.02 + 1.0e4 * r[1]]),
        _counted(lambda r: 1.0e4 * np.eye(2), exact_passes),
        certificate=0.0,
        budget=4,
        penalty_hessian=lambda r: 1.0e-6 * np.eye(2),
        newton_hessian="penalty",
    )
    refused, retry = steps
    assert refused.step_source == "newton" and refused.hessian_certificate is None
    assert not refused.accepted and refused.backtracks == 8
    np.testing.assert_allclose(list(refused.proposed_log_steps.values()), [-5.0, -5.0])
    assert retry.step_source == "newton" and retry.hessian_certificate is not None
    assert retry.accepted and retry.lambdas_before == refused.lambdas_before
    np.testing.assert_allclose(list(retry.proposed_log_steps.values()), [-2e-6, -2e-6], rtol=1e-9)
    assert len(exact_passes) == 1
    assert outcome.kind == "stationary"


@pytest.mark.pins_behaviour
def test_an_old_indefinite_verdict_is_refreshed_by_the_exact_pass(monkeypatch):
    """Pins the stop's refresh: its positive definite arm reads the last exact Hessian's verdict, so
    a finish stepping on the derivative-free Hessian forms the exact one again before it stops.

    On ``2e-4 (x + y) + (x^2 + y^2) / 2`` from ``(0, 0)`` the derivative-free Hessian is
    indefinite at the start, so the first step is the exact Hessian's, ``diag(1, -0.9)`` there:
    its modified Newton step, accepted whole. From then on the derivative-free Hessian
    is ``0.9 I``; its steps leave a ninth of the gradient each, and once the gradient is under
    the bar the old indefinite verdict alone holds the stop. That point forms the exact
    Hessian, the identity, and the search ends stationary. Mutation check:
    without the refresh the verdict never clears and the derivative-free steps run the budget
    out (``max_iterations``).
    """
    exact_passes = []
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        lambda r: 2.0e-4 * (r[0] + r[1]) + 0.5 * (r[0] ** 2 + r[1] ** 2),
        lambda r: np.array([2.0e-4 + r[0], 2.0e-4 + r[1]]),
        _counted(lambda r: np.diag([1.0, -0.9]) if not r.any() else np.eye(2), exact_passes),
        certificate=0.0,
        budget=8,
        penalty_hessian=lambda r: (
            np.array([[1.0, 2.0], [2.0, 1.0]]) if not r.any() else 0.9 * np.eye(2)
        ),
        newton_hessian="penalty",
    )
    assert all(step.accepted and step.step_source == "newton" for step in steps)
    exact = [step.hessian_certificate is not None for step in steps]
    assert exact[0] and exact[-1] and len(exact) > 2 and not any(exact[1:-1])
    assert (
        steps[0].backtracks == 0 and steps[0].newton_ridge > 0.0 and steps[-1].newton_ridge == 0.0
    )
    # The refresh was the stop's: the gradient it stepped from was already under the bar.
    assert steps[-1].projected_gradient_norm < 1.0e-6 * (1.0 + abs(steps[-1].objective_before))
    assert len(exact_passes) == 2
    assert outcome.kind == "stationary"


def test_a_derivative_free_step_that_does_not_contract_sends_the_next_step_exact(monkeypatch):
    """The derivative-free Hessian ``B`` takes the next step only where its last one at least
    halved the gradient along itself.

    A Newton step ``s`` on ``B`` multiplies the gradient along ``s`` by ``1 - s'y / s'Bs``,
    ``y`` the gradient's change over the step. On ``0.02 (x + y) + (x^2 + y^2) / 2`` from
    ``(0, 0)``, ``B = 0.6 I`` against the exact identity: its step ``-g / 0.6`` is accepted
    whole and leaves ``1 - 1 / 0.6 = -2/3`` of the gradient, outside ``[-1/2, 1/2]``, so the
    next step forms the exact Hessian and lands on the minimum ``(-0.02, -0.02)``. Mutation
    checks: without the check the second step is ``B``'s again and overshoots; with the band
    widened to one it is ``B``'s too.
    """
    exact_passes = []
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        lambda r: 0.02 * (r[0] + r[1]) + 0.5 * (r[0] ** 2 + r[1] ** 2),
        lambda r: np.array([0.02 + r[0], 0.02 + r[1]]),
        _counted(lambda r: np.eye(2), exact_passes),
        certificate=0.0,
        budget=3,
        penalty_hessian=lambda r: 0.6 * np.eye(2),
        newton_hessian="penalty",
    )
    # A third step on B, of rounding size, follows only because Wood's criterion also
    # asks the objective's change to fall below its bar.
    first, second, *_ = steps
    assert first.step_source == "newton" and first.hessian_certificate is None
    assert first.accepted and first.backtracks == 0
    np.testing.assert_allclose(list(first.proposed_log_steps.values()), [-0.02 / 0.6] * 2)
    assert second.step_source == "newton" and second.hessian_certificate is not None
    assert second.accepted and second.newton_ridge == 0.0
    # The log lambdas round-trip through exp: a few roundings of u on values of size 0.03.
    np.testing.assert_allclose(
        np.log(list(second.lambdas_after.values())), [-0.02, -0.02], rtol=0, atol=1e-15
    )
    assert len(exact_passes) == 1
    assert outcome.kind == "stationary"


def _saddle(scale):
    """``2e-4 x + 1e-8 y + (x^2 - y^2) / 2`` with the derivative-free Hessian ``scale I``.

    Returns the objective, its gradient, its exact Hessian ``diag(1, -1)`` and ``scale I``.
    """
    linear, exact = np.array([2.0e-4, 1.0e-8]), np.diag([1.0, -1.0])
    return (
        lambda r: float(linear @ r + 0.5 * r @ exact @ r),
        lambda r: linear + exact @ r,
        lambda r: exact,
        lambda r: scale * np.eye(2),
    )


def test_a_refuted_derivative_free_hessian_waits_for_an_exact_pass(monkeypatch):
    """A step on ``B`` that failed the contraction test shows ``B`` wrong: until an exact Hessian
    pass is formed, ``B`` takes no step and the stop's positive definite arm is not judged on it.

    On the saddle ``2e-4 x + 1e-8 y + (x^2 - y^2) / 2`` from ``(0, 0)`` with ``B = 0.13 I`` the
    step on ``B`` is accepted at a quarter of its length, past the minimum along ``x``, where the
    gradient's change along it is 7.7 times ``B``'s prediction. An interpolation step back into
    that minimum leaves a gradient of ``2e-8``, under the bar. The next pass forms the exact
    Hessian, which is indefinite, and its modified Newton steps descend along ``y`` until the
    budget runs out, as the exact Hessian's path does. Mutation check: with the refutation held
    for one pass only, the interpolation step spends it and the search ends ``stationary`` at
    the saddle, on ``B``'s curvature.
    """
    value, gradient, hessian, penalty = _saddle(0.13)
    exact_passes = []
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        value,
        gradient,
        _counted(hessian, exact_passes),
        certificate=0.0,
        budget=5,
        penalty_hessian=penalty,
        newton_hessian="penalty",
    )
    on_b, back, *after = steps
    assert on_b.step_source == "newton" and on_b.hessian_certificate is None
    assert on_b.accepted and on_b.backtracks == 2
    assert back.step_source == "interpolation" and back.accepted
    assert after and all(step.hessian_certificate is not None for step in after)
    assert all(step.accepted and step.newton_ridge > 0.0 for step in after)
    assert len(exact_passes) == len(after)
    assert outcome.kind == "max_iterations"


@pytest.mark.pins_behaviour
def test_a_finish_with_no_exact_pass_judges_its_stop_on_the_derivative_free_hessian(monkeypatch):
    """Pins the default's stop where no exact Hessian was formed: its curvature is judged on ``B``
    and on the gradient's change along the steps taken, and is not certified.

    On the saddle above with ``B = I`` one step on ``B`` lands on the minimum along ``x``; the
    gradient's change along it is what ``B`` predicts, and the gradient left, ``2e-8``, is under
    the bar. The search ends ``stationary`` with no exact Hessian pass, though the exact Hessian
    there, ``diag(1, -1)``, is indefinite. Only ``"efs+finish"`` runs such a finish (the next
    test); a request for the corrected covariance replays the exact Hessian and discloses
    one that is not positive definite.
    """
    value, gradient, hessian, penalty = _saddle(1.0)
    exact_passes = []
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        value,
        gradient,
        _counted(hessian, exact_passes),
        certificate=0.0,
        budget=5,
        penalty_hessian=penalty,
        newton_hessian="penalty",
    )
    (step,) = steps
    assert step.step_source == "newton" and step.hessian_certificate is None and step.accepted
    assert not exact_passes
    assert outcome.kind == "stationary" and outcome.derivatives.hessian is None


def test_a_derivative_free_step_the_line_search_cut_short_sends_the_next_step_exact(monkeypatch):
    """A step on ``B`` that the line search cut short barely reduced the gradient along itself,
    so ``B`` does not take the next one, however well it predicted the short step's change.

    On ``0.02 (x + y) + (x^2 + y^2) / 2`` from ``(0, 0)`` with ``B`` the exact identity, a wall at
    ``x = -1e-3`` cuts the step ``-0.02`` to a 32nd of itself: the gradient's change is exactly
    ``B``'s, and 97% of the gradient is left. Mutation check: judged on that change alone, ``B``
    takes the second step too.
    """
    exact_passes = []
    _outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        lambda r: 0.02 * (r[0] + r[1]) + 0.5 * (r @ r) + (1.0 if r[0] < -1.0e-3 else 0.0),
        lambda r: 0.02 + r,
        _counted(lambda r: np.eye(2), exact_passes),
        certificate=0.0,
        budget=2,
        newton_hessian="penalty",
    )
    short, after = steps
    assert short.step_source == "newton" and short.hessian_certificate is None
    assert short.accepted and short.backtracks == 5
    assert after.hessian_certificate is not None and len(exact_passes) == 1


def test_a_curvature_too_weak_to_step_whole_is_not_stepped_on_twice(monkeypatch):
    """A shortened step on weak curvature triggers an exact Hessian pass so the search does not
    keep halving steps until its budget runs out.

    With ``B = 0.4 I`` against exact ``I`` on ``0.02 (x + y) + (x^2 + y^2) / 2`` from ``(0, 0)``,
    the first step is 2.5 times too long, is refused whole and accepted at half length, landing
    a quarter past the minimum where the gradient is already reduced below half. Because the step
    was shortened while stepping held coefficients, the next step forms the exact Hessian and
    lands on ``(-0.02, -0.02)``. Mutation check: without ``loop.shortened``, ``B`` steps again.
    """
    monkeypatch.setattr(newton._NewtonEndgame, "_steps_beside", True)
    exact_passes = []
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        lambda r: 0.02 * (r[0] + r[1]) + 0.5 * (r @ r),
        lambda r: 0.02 + r,
        _counted(lambda r: np.eye(2), exact_passes),
        certificate=0.0,
        budget=4,
        penalty_hessian=lambda r: 0.4 * np.eye(2),
        newton_hessian="penalty",
    )
    short, after, *_ = steps
    assert short.hessian_certificate is None and short.accepted and short.backtracks == 1
    assert after.hessian_certificate is not None and after.accepted and after.backtracks == 0
    np.testing.assert_allclose(
        np.log(list(after.lambdas_after.values())), [-0.02, -0.02], rtol=0, atol=1e-15
    )
    assert outcome.kind == "stationary" and len(exact_passes) == 1


def _memory_step_at_a_wall(monkeypatch, hessian, wall=-0.0126, beside=True):
    """Run a three-step search whose second, BFGS step is cut back by a wall at ``wall``.

    On ``0.02 (x + y) + (x^2 + y^2) / 2`` from ``(0, 0)``, the first exact pass (``2 I`` against
    true ``I``) steps whole to ``(-0.01, -0.01)``; its secant makes the BFGS memory exact along
    ``(1, 1)``, so the memory steps towards ``(-0.02, -0.02)``, hits ``wall`` and is accepted at
    a quarter length (``-0.0125``).
    """
    monkeypatch.setattr(newton._NewtonEndgame, "_steps_beside", beside)
    passes = []
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        lambda r: 0.02 * (r[0] + r[1]) + 0.5 * (r @ r) + (1.0 if r[0] < wall else 0.0),
        lambda r: 0.02 + r,
        _counted(lambda r: hessian(len(passes)), passes),
        certificate=0.0,
        budget=3,
    )
    return outcome, steps, passes


def test_a_memory_step_the_line_search_cut_short_sends_the_next_step_exact(monkeypatch):
    """A shortened BFGS step refreshes the exact Hessian when held coefficients step beside
    smoothing penalties, avoiding repeated cut-back steps from stale curvature.

    Without a wall nothing is shortened and the single initial Hessian pass suffices.
    Mutation check: without ``loop.shortened``, the third step reuses the BFGS memory instead.
    """

    def first_wrong(count):
        return (2.0 if count == 1 else 1.0) * np.eye(2)

    _outcome, steps, passes = _memory_step_at_a_wall(monkeypatch, first_wrong)
    exact, memory, after = steps
    assert exact.hessian_certificate is not None and exact.backtracks == 0
    assert memory.step_source == "bfgs" and memory.accepted and memory.backtracks == 2
    assert after.step_source == "newton" and after.hessian_certificate is not None
    assert len(passes) == 2

    outcome, steps, passes = _memory_step_at_a_wall(monkeypatch, first_wrong, wall=-np.inf)
    assert all(step.backtracks == 0 for step in steps)
    assert outcome.kind == "stationary" and len(passes) == 1

    # Without held coefficients, a shortened BFGS step keeps its memory and skips the extra pass.
    _outcome, steps, passes = _memory_step_at_a_wall(monkeypatch, first_wrong, beside=False)
    assert steps[1].backtracks == 2 and steps[2].step_source == "bfgs" and len(passes) == 1


def test_a_shortened_memory_does_not_step_where_the_exact_pass_fails(monkeypatch):
    """When the exact Hessian pass after a shortened BFGS step fails, the fallback reseeds from
    the last trusted Hessian rather than reusing the discredited memory.

    The second exact pass raises ``LamlDerivativeError``, so the fallback proposes ``-g / 2``
    from the initial ``2 I`` Hessian instead of ``-g`` from the BFGS memory.
    """

    def first_only(count):
        if count > 1:
            raise LamlDerivativeError("no exact Hessian here")
        return 2.0 * np.eye(2)

    _outcome, steps, passes = _memory_step_at_a_wall(monkeypatch, first_only)
    _exact, memory, after = steps
    assert memory.step_source == "bfgs" and memory.backtracks == 2 and len(passes) == 2
    assert after.step_source == "bfgs"
    left = 0.02 + math.log(next(iter(memory.lambdas_after.values())))
    np.testing.assert_allclose(list(after.proposed_log_steps.values()), [-left / 2] * 2, rtol=1e-9)


@pytest.mark.parametrize("outer", ["efs+finish", "efs+newton", "efs+stationary"])
def test_only_a_finish_the_search_can_set_aside_steps_on_the_derivative_free_hessian(
    monkeypatch, outer
):
    """The endgame may step on ``B`` under ``"efs+finish"``, which sets aside a finish that is not
    stationary. ``"efs+newton"`` and ``"efs+stationary"`` publish the state their endgame ends at,
    so it runs on the exact Hessian. Mutation check: a schedule's own config handed on unchanged
    steps on ``B`` under all three.
    """
    from superglm.distributional.smoothing import loop

    from .test_distributional_newton_practical_handoff import _two_smooth_gaussian

    real, named = loop.run_newton_endgame, []
    monkeypatch.setattr(
        loop,
        "run_newton_endgame",
        lambda *a, **kw: named.append(kw["efs_config"].newton_hessian) or real(*a, **kw),
    )
    model, frame, y = _two_smooth_gaussian()
    model.fit_reml(frame, y, outer=outer)
    assert set(named) == {"penalty" if outer == "efs+finish" else "exact"}


def test_a_derivative_free_step_that_rounds_onto_the_current_point_takes_the_exact_pass(
    monkeypatch,
):
    """A step on ``B`` that rounds back onto the current lambdas is refused there, like any other
    refused step on ``B``: the exact Hessian is formed at that point.

    On ``0.02 (x + y) + (x^2 + y^2) / 2`` from ``(0, 0)`` with ``B = 1e16 I`` the step on ``B``,
    ``-2e-18`` in each log lambda, leaves both lambdas unchanged, so no trial fit is made. The
    exact Hessian, the identity, then steps to the minimum ``(-0.02, -0.02)``. There the step on
    ``B`` rounds away again, the exact Hessian finds no step left, and the search ends
    stationary, as the exact Hessian's path does. Mutation check: with a collapsed step on ``B``
    ending the search, it stops ``objective_rejected`` at ``(0, 0)`` with no step taken.
    """
    exact_passes = []
    outcome, steps, _events = _controlled_endgame(
        monkeypatch,
        lambda r: 0.02 * (r[0] + r[1]) + 0.5 * (r[0] ** 2 + r[1] ** 2),
        lambda r: np.array([0.02 + r[0], 0.02 + r[1]]),
        _counted(lambda r: np.eye(2), exact_passes),
        certificate=0.0,
        budget=5,
        penalty_hessian=lambda r: 1.0e16 * np.eye(2),
        newton_hessian="penalty",
    )
    (step,) = steps
    assert step.step_source == "newton" and step.hessian_certificate is not None
    assert step.accepted and step.newton_ridge == 0.0
    # The log lambdas round-trip through exp: a few roundings of u on values of size 0.02.
    np.testing.assert_allclose(
        np.log(list(step.lambdas_after.values())), [-0.02, -0.02], rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(exact_passes, [[0.0, 0.0], [-0.02, -0.02]], rtol=0, atol=1e-15)
    assert outcome.kind == "stationary"


def test_a_trial_step_whose_curvature_cannot_be_read_is_shortened(monkeypatch):
    """When a trial step lands where no curvature can be read (``CurvaturePolicyError``), the
    Newton endgame refuses it, tries a shorter step, and reaches the same predictions; without
    this guard, the error aborts the whole fit."""
    real, trials = newton._fit_fixed_state, []

    def unreadable_at_first(*args, **kwargs):
        trials.append(kwargs["lambdas"])
        if len(trials) == 1:
            raise CurvaturePolicyError("nearest semidefinite curvature is materially indefinite")
        return real(*args, **kwargs)

    model, frame, y = _case("gamma")
    expected = model.fit_reml(frame, y, outer="efs+newton").predict(frame)
    monkeypatch.setattr(newton, "_fit_fixed_state", unreadable_at_first)
    found = _case("gamma")[0].fit_reml(frame, y, outer="efs+newton").predict(frame)
    assert len(trials) > 1
    np.testing.assert_allclose(found, expected, rtol=1e-4)
