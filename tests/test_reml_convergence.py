"""Pure convergence decisions shared by exact and discrete REML."""

from __future__ import annotations

import numpy as np
import pytest

from superglm.reml.convergence import (
    DECREMENT_GRADIENT_CEILING,
    FLAT_DIRECTION_CURVATURE_ANCHOR,
    FLAT_DIRECTION_CURVATURE_REL,
    FLAT_DIRECTION_FREEZE_FLOOR,
    bound_held_directions,
    bound_held_step,
    classify_dead_feasible_exit,
    concave_live_directions,
    evaluate_reml_candidate,
    freeze_flat_directions,
    mask_frozen_stop_gradient,
    newton_predicted_decrease,
    project_reml_gradient,
    revalidate_stop,
    trial_counts_as_precision_evidence,
)


def test_project_reml_gradient_respects_fixed_and_active_bounds() -> None:
    gradient = np.array([-3.0, 4.0, 5.0, 6.0, -7.0])
    rho = np.array([10.0, -10.0, 0.0, 10.0, -10.0])
    estimated = np.array([True, True, False, True, True])

    projected = project_reml_gradient(
        gradient,
        rho,
        estimated,
        log_lower=-10.0,
        log_upper=10.0,
    )

    np.testing.assert_array_equal(projected, np.array([0.0, 0.0, 0.0, 6.0, -7.0]))
    np.testing.assert_array_equal(gradient, np.array([-3.0, 4.0, 5.0, 6.0, -7.0]))


def test_bound_held_directions_are_the_estimated_scores_the_projection_zeroes() -> None:
    """Held: an outward score within the window of either bound, read alike by stop and step."""
    #                    upper  lower  fixed  inward at each  in window  outside it  no score
    gradient = np.array([-3.0, 4.0, 5.0, 6.0, -7.0, 2.0, -2.0, 0.0])
    rho = np.array([10.0, -10.0, 0.0, 10.0, -10.0, -9.995, 9.98, -10.0])
    estimated = np.array([True, True, False, True, True, True, True, True])
    box = {"log_lower": -10.0, "log_upper": 10.0}

    held = bound_held_directions(gradient, rho, estimated, **box)

    np.testing.assert_array_equal(held, [True, True, False, False, False, True, False, False])
    projected = project_reml_gradient(gradient, rho, estimated, **box)
    np.testing.assert_array_equal(projected, np.where(held | ~estimated, 0.0, gradient))
    np.testing.assert_array_equal(
        bound_held_directions(gradient, rho, estimated, **box, bound_window=0.0),
        held & (rho != -9.995),
    )
    # Each held direction's own step lands it on the bound holding it; no other moves.
    step = bound_held_step(gradient, rho, held, **box)
    np.testing.assert_array_equal((rho + step)[held], [10.0, -10.0, -10.0])
    assert step[5] < 0.0 and not step[~held].any()


def test_project_reml_gradient_rejects_misaligned_inputs() -> None:
    with np.testing.assert_raises_regex(ValueError, "identical shapes"):
        project_reml_gradient(
            np.ones(2),
            np.ones(3),
            np.ones(2, dtype=bool),
            log_lower=-10.0,
            log_upper=10.0,
        )


def test_evaluated_candidate_requires_two_evaluations() -> None:
    first = evaluate_reml_candidate(
        iteration=0,
        objective=12.0,
        previous_objective=12.0,
        projected_gradient=np.zeros(2),
        tolerance=1.0,
    )
    second = evaluate_reml_candidate(
        iteration=1,
        objective=12.0,
        previous_objective=12.0,
        projected_gradient=np.zeros(2),
        tolerance=1.0,
    )

    assert not first.converged
    assert np.isinf(first.objective_change)
    assert second.converged
    assert second.objective_change == 0.0
    assert second.projected_gradient_norm == 0.0
    assert second.score_scale == 13.0


def test_freeze_judges_curvature_relative_to_the_strongest_direction() -> None:
    """score_scale = 1+|objective| grows with n while log-lambda curvature
    saturates, so an absolute curvature bar freezes informative directions
    at large n (measured: the flat-lambda stress design froze f7 at 400k
    rows and everything at 1e6, publishing lambdas a factor e^5.6 off).
    The curvature arm therefore judges each direction's row curvature
    against the strongest estimated direction, not against the objective's
    magnitude."""
    tiny = np.full(3, 1e-9)
    hess = np.diag([4.0, 0.03, 0.5])
    estimated = np.ones(3, dtype=bool)

    decision = freeze_flat_directions(
        tiny, hess, np.ones(3), estimated, objective=1e7, tolerance=1e-6
    )

    # Bar = REL * max(|H_jj|) = 0.01 * 4.0: only the 0.03 direction is flat.
    # Under the old absolute bar (1e-7 * 1e7 = 1.0) the 0.5 direction froze.
    np.testing.assert_array_equal(decision.frozen, np.array([False, True, False]))
    assert decision.curvature_bar == pytest.approx(0.04)

    # The verdict is invariant to the objective's magnitude.
    small_objective = freeze_flat_directions(
        tiny, hess, np.ones(3), estimated, objective=1e3, tolerance=1e-6
    )
    np.testing.assert_array_equal(decision.frozen, small_objective.frozen)


def test_freeze_holds_a_convex_tail_but_not_a_concave_shoulder() -> None:
    """A flat direction is held as at a virtual bound (Wood's working
    infinity), which projected Newton allows only when descent leads into
    that bound. Only the tail below the absolute score bar can be held.
    The second term has a resolvable decrease toward the interior."""
    gradient = np.array([-6e-5, 1.8e-5, -6e-3])
    hess = np.diag([6e-5, -1.9e-5, 6e-3])
    ranks = np.array([10.0, 10.0, 10.0])
    estimated = np.ones(3, dtype=bool)

    decision = freeze_flat_directions(
        gradient, hess, ranks, estimated, objective=8.5e4, tolerance=1e-9, step_bound=5.0
    )
    np.testing.assert_array_equal(decision.frozen, [True, False, False])
    np.testing.assert_array_equal(decision.shoulder, [False, True, False])

    first_order = freeze_flat_directions(
        gradient, hess, ranks, estimated, objective=8.5e4, tolerance=1e-9
    )
    np.testing.assert_array_equal(first_order.frozen, [True, True, False])
    assert not first_order.shoulder.any()


def test_concave_live_needs_a_decrease_the_stop_rule_can_resolve() -> None:
    """Negative curvature alone is no evidence: a rounding-level negative
    diagonal on a flat direction promises less than the stopping
    resolution over the whole step and leaves the first-order verdict
    alone; a zero projected gradient (a bound holding the direction) is
    never live."""
    hess = np.diag([-1e-12, -2e-3, -2e-3, -2.5e-3, -6e-4])
    gradient = np.array([1e-12, 2e-3, 0.0, 2e-5, 2e-3])
    live = concave_live_directions(
        gradient,
        hess,
        np.ones(5, dtype=bool),
        objective=8.5e4,
        tolerance=1e-9,
        step_bound=5.0,
    )
    # The last two columns are off the shoulder signature: curvature 125
    # times the gradient (above the band; roughness, not a shoulder) and 0.3
    # times it (below the band) -- both with a model decrease, 0.031 and
    # 0.018, far above the 8.5e-5 resolution, so only the band excludes them.
    np.testing.assert_array_equal(live, [False, True, False, False, False])


def test_negative_curvature_on_a_tail_falling_into_the_plateau_is_not_a_shoulder() -> None:
    """At the lambda -> infinity end the criterion is ``V_inf + c exp(-j rho)``,
    so ``H_ii = -j g_i``: a shoulder (``H_ii < 0``) has ``g_i > 0``.  A
    negative diagonal beside a negative gradient, which descends into the
    plateau, is an error in that entry, and the hold stands at any ratio.
    Measured: the aliased-level fixture's frozen ``x`` direction read at
    g = -2.66e-4, H = -1.41e-4 (ratio 0.53, inside the band; objective 3714.8,
    resolution 3.7e-6), which the unsigned ratio took for a shoulder.  The
    mirrored read (g = +2.66e-4) is one.
    """
    gradient = np.array([-2.66e-4, 2.66e-5, -2.66e-5])
    hess = np.diag([-1.41e-4, -1.41e-5, -1.41e-5])
    estimated = np.ones(3, dtype=bool)
    live = concave_live_directions(
        gradient, hess, estimated, objective=3714.8, tolerance=1e-9, step_bound=5.0
    )
    np.testing.assert_array_equal(live, [False, True, False])
    decision = freeze_flat_directions(
        gradient,
        hess,
        np.full(3, 4.0),
        estimated,
        objective=3714.8,
        tolerance=1e-9,
        step_bound=5.0,
    )
    np.testing.assert_array_equal(decision.frozen, [False, False, True])
    np.testing.assert_array_equal(decision.shoulder, [False, True, False])


def test_freeze_normalizes_curvature_by_penalty_rank() -> None:
    """Row curvature scales with penalty rank: a 600-level random effect
    measures ~255 while an informative low-rank spline measures ~2.5, and
    the raw ratio-to-strongest bar (1e-2 * 255 = 2.55) froze the spline
    with real signal (measured on the mixed-rank fixture). Per rank the
    same directions measure ~0.43 and ~0.82 -- commensurate -- so the
    curvature arm compares curvature per penalty dimension."""
    tiny = np.full(2, 1e-9)
    hess = np.diag([255.0, 2.45])
    ranks = np.array([600.0, 3.0])

    decision = freeze_flat_directions(
        tiny, hess, ranks, np.ones(2, dtype=bool), objective=1e5, tolerance=1e-6
    )

    np.testing.assert_array_equal(decision.frozen, np.array([False, False]))
    np.testing.assert_allclose(decision.row_curvature, [255.0, 2.45])


def test_freeze_normalizes_coupled_curvature_symmetrically() -> None:
    """A shared cross-term belongs to BOTH directions: dividing each row
    by its own rank alone reads H=[[0, .5], [.5, 0]] with ranks [1000, 1]
    as per-rank [5e-4, 0.5] -- the high-rank half freezes, and the
    reduced Newton solve on its orphaned partner sees a zero
    one-dimensional Hessian where the only curvature was joint. The
    matrix is scaled symmetrically (H_ij / sqrt(r_i * r_j), diagonals
    unchanged), so a coupled pair freezes together or stays together."""
    tiny = np.full(2, 1e-9)
    coupled = np.array([[0.0, 0.5], [0.5, 0.0]])
    ranks = np.array([1000.0, 1.0])

    decision = freeze_flat_directions(
        tiny, coupled, ranks, np.ones(2, dtype=bool), objective=1e5, tolerance=1e-6
    )

    np.testing.assert_array_equal(decision.frozen, np.array([False, False]))
    # Both halves judge the shared term at the same normalized value.
    np.testing.assert_allclose(
        decision.normalized_curvature, [0.5 / np.sqrt(1000.0), 0.5 / np.sqrt(1000.0)]
    )

    # A genuinely flat coupled pair freezes together, not asymmetrically.
    weak = freeze_flat_directions(
        tiny,
        np.array([[0.0, 3e-3], [3e-3, 0.0]]),
        ranks,
        np.ones(2, dtype=bool),
        objective=1e5,
        tolerance=1e-6,
    )
    np.testing.assert_array_equal(weak.frozen, np.array([True, True]))


def test_freeze_sees_coupled_curvature_not_just_the_diagonal() -> None:
    """REML Hessians carry cross-terms (multi-penalty anisotropy adds them
    explicitly) and need not be positive definite: a coordinate can hold a
    small diagonal with large off-diagonal curvature. A [[0, c], [c, 0]]
    block has zero diagonals yet real curvature in the coupled
    eigenvector -- judged by the diagonal alone, both directions freeze at
    tiny gradients and the pair is never solved. The curvature arm judges
    each direction's row over the estimated block."""
    tiny = np.full(2, 1e-9)
    coupled = np.array([[0.0, 0.5], [0.5, 0.0]])

    decision = freeze_flat_directions(
        tiny, coupled, np.ones(2), np.ones(2, dtype=bool), objective=1e3, tolerance=1e-6
    )

    np.testing.assert_array_equal(decision.frozen, np.array([False, False]))

    # Coupling to a FIXED direction does not keep a direction alive: the
    # fixed lambda never moves, so that cross-curvature is not exploitable.
    fixed_partner = freeze_flat_directions(
        tiny,
        np.array([[5e-4, 0.5], [0.5, 4.0]]),
        np.ones(2),
        np.array([True, False]),
        objective=1e3,
        tolerance=1e-6,
    )
    np.testing.assert_array_equal(fixed_partner.frozen, np.array([True, True]))


def test_freeze_anchors_the_curvature_scale_when_every_direction_is_weak() -> None:
    """An all-null model has no strong direction to anchor the ratio; the
    absolute anchor bounds its march instead of letting the last null
    direction chase the lambda cap forever. In per-rank units the
    calibrated span is: fully null directions measure <= 6e-5, the
    tightest informative direction 5.2e-3, so the anchored bar
    1e-2 * 0.1 = 1e-3 splits them."""
    assert FLAT_DIRECTION_CURVATURE_ANCHOR == 0.1
    tiny = np.full(2, 1e-9)
    hess = np.diag([4e-4, 2e-4])

    decision = freeze_flat_directions(
        tiny, hess, np.ones(2), np.ones(2, dtype=bool), objective=1e3, tolerance=1e-6
    )

    np.testing.assert_array_equal(decision.frozen, np.array([True, True]))


def test_freeze_requires_the_gradient_arm_and_fixed_lambdas_stay_frozen() -> None:
    gradient = np.array([5.0, 1e-9, 1e-9])
    hess = np.diag([4e-4, 2e-4, 3.0])
    estimated = np.array([True, True, False])

    decision = freeze_flat_directions(
        gradient, hess, np.ones(3), estimated, objective=1e3, tolerance=1e-6
    )

    # A live gradient keeps a weak-curvature direction active; a fixed
    # lambda is frozen whatever its curvature.
    np.testing.assert_array_equal(decision.frozen, np.array([False, True, True]))


def test_freeze_gradient_arm_still_couples_to_a_loose_tolerance() -> None:
    assert FLAT_DIRECTION_FREEZE_FLOOR == 1e-7
    assert FLAT_DIRECTION_CURVATURE_REL == 1e-2
    gradient = np.array([0.5])
    hess = np.diag([2e-4])
    estimated = np.ones(1, dtype=bool)

    tight = freeze_flat_directions(
        gradient, hess, np.ones(1), estimated, objective=1e3, tolerance=1e-6
    )
    loose = freeze_flat_directions(
        gradient, hess, np.ones(1), estimated, objective=1e3, tolerance=1e-2
    )

    # freeze_tol = max(0.1*tol, floor): 0.5 is live at 1e-4*scale but
    # under the loose 1e-3*scale bar.
    np.testing.assert_array_equal(tight.frozen, np.array([False]))
    np.testing.assert_array_equal(loose.frozen, np.array([True]))


def test_stop_mask_passes_a_reactivated_direction_through() -> None:
    """The stop criterion judges iteration k with iteration k-1's freeze
    mask; a frozen direction whose gradient has since grown past the
    freeze bar must not be hidden by that stale mask."""
    previous = np.array([True, False])

    still_flat = mask_frozen_stop_gradient(
        np.array([1e-9, 2.0]), previous, objective=1e3, tolerance=1e-6
    )
    reactivated = mask_frozen_stop_gradient(
        np.array([0.5, 2.0]), previous, objective=1e3, tolerance=1e-6
    )
    unmasked = mask_frozen_stop_gradient(np.array([0.5, 2.0]), None, objective=1e3, tolerance=1e-6)

    np.testing.assert_array_equal(still_flat, np.array([0.0, 2.0]))
    np.testing.assert_array_equal(reactivated, np.array([0.5, 2.0]))
    np.testing.assert_array_equal(unmasked, np.array([0.5, 2.0]))


def _revalidate(gradient, hessian, previously_frozen, profile, *, freeze=freeze_flat_directions):
    """``revalidate_stop`` as the engines call it: their own bindings, objective 1e3.

    At ``tolerance=1e-9`` the live-gradient bar is 1e-6 * 1.001 and the freeze
    bar is the 1e-7 floor times the same scale: 1.001e-4 -- a gradient between
    the two is the live masked gradient the revalidation exists for.
    """
    gradient = np.asarray(gradient, dtype=np.float64)
    size = len(gradient)
    return revalidate_stop(
        gradient,
        np.asarray(hessian, dtype=np.float64),
        previously_frozen,
        np.ones(size, dtype=bool),
        objective=1e3,
        tolerance=1e-9,
        score_scale=1001.0,
        step_bound=5.0,
        names=["x1", "x2"][:size],
        iteration=7,
        profile=profile,
        concave_live=concave_live_directions,
        freeze=freeze,
        ranks=lambda: np.ones(size),
    )


def _forbidden(*args, **kwargs):
    raise AssertionError("the stop was revalidated")


@pytest.mark.parametrize(
    ("gradient", "previously_frozen"),
    [
        ([1e-7, 1e-8], [True, False]),
        ([5e-3, 1e-8], None),
    ],
    ids=["masked-below-the-bar", "no-mask"],
)
def test_a_held_term_with_new_curvature_is_released_even_below_the_free_score_bar(
    gradient, previously_frozen
) -> None:
    """Curvature alone can change the free set. With no held term no reread is needed."""
    profile: dict = {}
    stop, refused = _revalidate(
        gradient,
        np.diag([2.0, 3.0]),
        None if previously_frozen is None else np.array(previously_frozen),
        profile,
        freeze=_forbidden if previously_frozen is None else freeze_flat_directions,
    )
    assert stop == (previously_frozen is None)
    assert not refused
    assert bool(profile.get("reml_freeze_revalidated")) == (previously_frozen is not None)


def test_a_live_masked_gradient_whose_mask_survives_revalidation_lets_the_stop_stand() -> None:
    """x1's gradient, 1e-5, is ten times the live bar and a tenth of the freeze
    bar, and its row of the Hessian is flat beside x2's: the freeze decision
    is remade, holds x1, and the stop stands on it.  The revalidation is the
    published freeze decision."""
    profile: dict = {}
    stop, refused = _revalidate(
        [1e-5, 1e-8], np.diag([1e-5, 2.0]), np.array([True, False]), profile
    )

    assert (stop, refused) == (True, False)
    assert profile["reml_freeze_revalidated"] is True
    assert profile["reml_freeze_decision"]["frozen"] == [True, False]
    assert profile["reml_freeze_decision"]["proj_grad"] == [1e-5, 1e-8]
    assert "reml_concave_stop_refusal" not in profile


def test_a_live_masked_gradient_reactivated_by_curvature_refuses_the_stop() -> None:
    """The same gradient, but a coupled partner's update has raised x1's row
    curvature past the freeze bar: revalidation releases x1, and the stop is
    refused though no shoulder is involved (``refused`` is the shoulder's
    flag alone).  Without a profile the verdict is the same."""
    profile: dict = {}
    hessian = np.diag([1.0, 2.0])
    stop, refused = _revalidate([1e-5, 1e-8], hessian, np.array([True, False]), profile)

    assert (stop, refused) == (False, False)
    assert profile["reml_freeze_revalidated"] is True
    assert profile["reml_freeze_decision"]["frozen"] == [False, False]
    assert "reml_concave_stop_refusal" not in profile
    assert _revalidate([1e-5, 1e-8], hessian, np.array([True, False]), None) == (False, False)


def test_a_shoulder_refuses_the_stop_without_a_mask() -> None:
    """x2 is flat by both bars and sits on a concave shoulder (g = 5e-5, H = -5e-5:
    curvature equal to the gradient, and a step of 5 promises 8.75e-4 against
    a resolution of 1e-6), with ``previously_frozen=None``: nothing was held,
    so only the shoulder refuses, and it is recorded."""
    profile: dict = {}
    stop, refused = _revalidate([1e-8, 5e-5], np.diag([2.0, -5e-5]), None, profile)

    assert (stop, refused) == (False, True)
    record = profile["reml_concave_stop_refusal"]
    assert record["names"] == ["x2"] and record["iter"] == 7 and record["step_bound"] == 5.0
    assert profile["reml_freeze_revalidated"] is True
    assert profile["reml_freeze_decision"]["shoulder"] == [False, True]


def test_precision_evidence_needs_a_converged_finite_trial() -> None:
    """On the Fisher path an exhausted-PIRLS trial is still scored; its
    objective sits at a non-stationary beta, so an Armijo rejection of it
    proves nothing about the true profile objective. Only a converged
    trial with a finite objective is evidence for the precision exit --
    the same standard the observed-geometry path enforces by skipping
    unconverged trials before evaluation."""
    assert trial_counts_as_precision_evidence(True, 12.5)
    assert not trial_counts_as_precision_evidence(False, 12.5)
    assert not trial_counts_as_precision_evidence(True, float("nan"))
    assert not trial_counts_as_precision_evidence(True, float("inf"))


def test_dead_feasible_exit_needs_an_evaluated_trial() -> None:
    """had_feasible_trial only means a rho proposal differed. On the
    observed-geometry path every trial can be SKIPPED -- PIRLS did not
    converge, geometry failed, the mode did not certify -- without any
    objective evaluated. A dead search that evaluated nothing is no proof
    the optimum is resolved; it stays an honest failure."""
    starved = classify_dead_feasible_exit(
        1e-9, objective=1e4, tolerance=1e-6, evaluated_trial=False
    )
    evidenced = classify_dead_feasible_exit(
        1e-9, objective=1e4, tolerance=1e-6, evaluated_trial=True
    )

    assert starved == "line_search_failed"
    assert evidenced == "converged_at_precision"


def test_dead_feasible_exit_classifies_against_the_resolved_tolerance() -> None:
    """A dead feasible line search at reml_tol=1e-3 with the active
    gradient at 1e-5 of scale has met the precision the caller asked for;
    holding it to the 1e-7 floor misreported it as line_search_failed."""
    loose = classify_dead_feasible_exit(0.09, objective=1e4, tolerance=1e-3)
    tight = classify_dead_feasible_exit(0.1, objective=1e4, tolerance=1e-11)
    tight_resolved = classify_dead_feasible_exit(9e-5, objective=1e4, tolerance=1e-11)

    assert loose == "converged_at_precision"
    assert tight == "line_search_failed"
    assert tight_resolved == "converged_at_precision"
    assert classify_dead_feasible_exit(2e-4, objective=1e4, tolerance=1e-11) == "line_search_failed"


def test_dead_feasible_exit_resolves_a_negligible_predicted_decrease() -> None:
    """#459: a dead search whose active gradient sits just above the bar is
    resolved when the Newton model predicts a decrease below the stop
    resolution ``tol * (1 + |objective|)``. The numbers are the panel
    model's measured endgame on 0.37.1 (natural row order): gradient 1.009
    times the bar, half the squared decrement 2.948e-9 against a resolution
    of 2.06e-6, evaluation noise at fixed lambda 4.2e-7.

    Fails unfixed: 0.37.1 has no ``predicted_decrease`` arm (TypeError).
    Mutation: dropping the arm from the classifier turns ``resolved`` into
    line_search_failed. The arm grants nothing without evaluated evidence,
    without a definite model (None), or at a decrease the stop rule can
    still resolve -- the comparison is strict, as in the compound criterion.
    """
    objective, tolerance = 2060.7156437253107, 1e-9
    resolution = tolerance * (1.0 + objective)
    gradient = 1.009 * max(FLAT_DIRECTION_FREEZE_FLOOR, tolerance) * (1.0 + objective)

    def classify(predicted_decrease, evaluated_trial=True):
        return classify_dead_feasible_exit(
            gradient,
            objective=objective,
            tolerance=tolerance,
            evaluated_trial=evaluated_trial,
            predicted_decrease=predicted_decrease,
        )

    assert classify(2.948e-9) == "converged_at_precision"
    assert classify(None) == "line_search_failed"
    assert classify(resolution) == "line_search_failed"
    assert classify(2.948e-9, evaluated_trial=False) == "line_search_failed"


def test_decrement_arm_never_grants_a_gradient_orders_above_the_bar() -> None:
    """The default outer Hessian (``w_correction_order=1``) is a modified
    approximation; one that overstates curvature by K understates the
    decrement by K, so a tiny predicted decrease alone is no proof. The arm
    applies only within ``DECREMENT_GRADIENT_CEILING`` (10) bars: a dead
    search with its gradient 1000 bars up and a predicted decrease of
    1e-12 resolutions -- a quasi-Newton Hessian off by 1e12 -- stays a
    failure, as an undetermined stall must.

    Mutation: removing the ceiling grants ``far`` and ``at_ceiling``."""
    objective, tolerance = 2060.7156437253107, 1e-9
    bar = 1e-4
    negligible = 1e-12 * tolerance * (1.0 + objective)

    def classify(gradient):
        return classify_dead_feasible_exit(
            gradient,
            objective=objective,
            tolerance=tolerance,
            predicted_decrease=negligible,
        )

    assert DECREMENT_GRADIENT_CEILING == 10.0
    assert classify(1e3 * bar) == "line_search_failed"  # far
    assert classify(DECREMENT_GRADIENT_CEILING * bar) == "line_search_failed"  # at_ceiling
    assert classify(0.5 * DECREMENT_GRADIENT_CEILING * bar) == "converged_at_precision"


def test_newton_predicted_decrease_needs_a_definite_model() -> None:
    """Half of g' H^-1 g for a positive definite Hessian (Boyd & Vandenberghe
    2004, sec. 9.5.1), judged on the caller's modified-Newton floor; None
    when an eigenvalue is negative or below that floor, since then the
    quadratic model has no minimizer to predict a decrease from.

    The reference solves H x = g directly; both evaluations are backward
    stable, so they agree to a few units of u times cond(H)."""
    u = np.finfo(np.float64).eps / 2.0
    hessian = np.array([[7.35, 0.4], [0.4, 0.983]])
    gradient = np.array([1.2e-7, 2.08e-4])
    values, vectors = np.linalg.eigh(hessian)
    floor = float(values.max()) * np.finfo(np.float64).eps ** 0.7

    predicted = newton_predicted_decrease(gradient, values, vectors, eigenvalue_floor=floor)

    expected = 0.5 * float(gradient @ np.linalg.solve(hessian, gradient))
    assert predicted == pytest.approx(
        expected, rel=32 * hessian.shape[0] * u * np.linalg.cond(hessian)
    )
    indefinite = np.array([values[0], -values[1]])
    assert newton_predicted_decrease(gradient, indefinite, vectors, eigenvalue_floor=floor) is None
    below_floor = np.array([0.5 * floor, values[1]])
    assert newton_predicted_decrease(gradient, below_floor, vectors, eigenvalue_floor=floor) is None
    assert (
        newton_predicted_decrease(np.zeros(0), np.zeros(0), np.zeros((0, 0)), eigenvalue_floor=0.0)
        is None
    )


def test_evaluated_candidate_requires_both_score_and_objective_tolerance() -> None:
    score_failure = evaluate_reml_candidate(
        iteration=2,
        objective=9.0,
        previous_objective=9.0,
        projected_gradient=np.array([2.0]),
        tolerance=0.1,
    )
    objective_failure = evaluate_reml_candidate(
        iteration=2,
        objective=9.0,
        previous_objective=7.0,
        projected_gradient=np.zeros(1),
        tolerance=0.1,
    )

    assert not score_failure.converged
    assert not objective_failure.converged


def _noise_spline_fit(seed: int, **fit_kwargs):
    """150 Poisson rows: a P-spline on an x with no effect beside a cr spline."""
    import warnings

    import pandas as pd

    from superglm import Numeric, Spline, SuperGLM

    rng = np.random.default_rng(seed)
    n = 150
    x1, x4, x3 = rng.uniform(0, 10, n), rng.uniform(0, 1, n), rng.normal(0, 1, n)
    exposure = rng.uniform(0.2, 1, n)
    y = rng.poisson(exposure * np.exp(-0.5 + 0.5 * x4 - 0.2 * x3)).astype(float)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"x1": Spline(kind="ps", k=10), "x4": Spline(kind="cr", k=8), "x3": Numeric()},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(
            pd.DataFrame({"x1": x1, "x4": x4, "x3": x3}), y, offset=np.log(exposure), **fit_kwargs
        )
    return model


def test_a_reversing_order_one_newton_step_takes_the_exact_hessian() -> None:
    """The order-1 outer Hessian zigzags; the exact one converges within the default budget.

    On 53cefda2 this fit's x4 smoothing parameter alternates around its optimum
    with the gradient contracting about 0.87 a step: not converged at the
    default max_reml_iter=20, converged after 76 iterations at 200. Mutation
    check: never escalating to the exact Hessian restores that. A fit stopped
    short of its optimum still reports it: capped at 5 iterations it is not
    converged.
    """
    reference = _noise_spline_fit(52, max_reml_iter=200, w_correction_order=2)._reml_result
    assert reference.converged

    # Whether this trajectory reverses twice at a slow rate, so that the fit escalates by
    # itself, depends on how the BLAS build rounds, so only the outcome is asserted here;
    # the wiring is tested on a forced escalation below.
    fit = _noise_spline_fit(52)._reml_result
    assert fit.converged
    assert fit.termination_reason in {"score_objective_tolerance", "newton_step_tolerance"}
    # Both stop at the same optimum: the objective agrees to the REML stop's own
    # resolution (reml_tol=1e-9 relative to a criterion of about 72).
    assert fit.objective == pytest.approx(reference.objective, rel=1e-9)

    capped = _noise_spline_fit(52, max_reml_iter=5)._reml_result
    assert not capped.converged
    assert capped.termination_reason == "max_reml_iter"


def test_an_order_one_newton_step_that_creeps_up_from_one_side_takes_the_exact_hessian() -> None:
    """When the order-1 outer Hessian overestimates curvature (about 4x here), the smoothing
    search creeps monotonically toward the optimum and misses a 20-iteration budget instead of
    escalating to the exact REML Hessian. Escalating on monotone slow steps converges to the
    order-2 reference objective within 20 iterations, regardless of BLAS rounding.
    """
    reference = _noise_spline_fit(49, max_reml_iter=200, w_correction_order=2)._reml_result
    fit = _noise_spline_fit(49, max_reml_iter=20)._reml_result
    assert reference.converged and fit.converged
    assert fit.objective == pytest.approx(reference.objective, rel=1e-9)


def test_an_escalation_switches_the_fit_to_the_exact_hessian(monkeypatch) -> None:
    """Wiring, on a forced event: once the gate says escalate, the order becomes 2 and
    the fit goes on to the reference optimum. Mutation check: dropping the
    ``w_correction_order = 2`` at the gate's call leaves the order at 1."""
    from superglm.reml import direct

    reference = _noise_spline_fit(52, max_reml_iter=200, w_correction_order=2)._reml_result
    calls = []

    def escalate_from_the_third_step(*args):
        calls.append(args)
        return len(calls) >= 3

    monkeypatch.setattr(direct, "_escalates_to_exact_hessian", escalate_from_the_third_step)
    model = _noise_spline_fit(52)
    assert model._reml_profile["reml_w_correction_order"] == 2
    assert len(calls) == 3  # the gate is not asked again once the exact Hessian is in use
    assert model._reml_result.converged
    assert model._reml_result.objective == pytest.approx(reference.objective, rel=1e-9)


def test_the_escalation_gate_reads_a_fixed_horizon_not_the_cap(monkeypatch) -> None:
    """The gate asks whether a linear rate finishes by outer iteration 20, so
    a fit capped at 20 asks it exactly what the same fit capped at 200 asks.
    Mutation check: passing ``max_reml_iter - n_iter``, as master did, gives
    the two fits iterations left 180 apart."""
    from superglm.reml import direct

    real_gate = direct._escalates_to_exact_hessian
    asked: list[tuple] = []

    def recorded(*args):
        asked.append(args)
        return real_gate(*args)

    monkeypatch.setattr(direct, "_escalates_to_exact_hessian", recorded)
    _noise_spline_fit(52, max_reml_iter=200)
    uncapped = list(asked)
    asked.clear()
    _noise_spline_fit(52, max_reml_iter=20)
    assert asked
    assert asked == uncapped[: len(asked)]


class TestExactHessianEscalationGates:
    """Each arm of the escalation, on inputs where only that arm is false.

    Deleting an arm from ``direct.py`` makes the case that isolates it escalate.
    """

    TOL = 1e-9
    SLOW = {
        "contraction": 0.87,
        "excess_decrease": -1e-9,
        "obj_change": 1e-5,
        "obj": 70.0,
        "tol": TOL,
    }

    @pytest.mark.parametrize(
        "change",
        [
            {"contraction": 0.5},
            {"contraction": 0.3},
            {"contraction": 1.0},
            {"contraction": 1.4},
            {"excess_decrease": 1e-6},
            {"excess_decrease": np.inf},
            {"obj_change": 0.5},
        ],
        ids=[
            "contraction at one half",
            "fast contraction",
            "no contraction",
            "growing gradient",
            "objective fell more than twice the model's prediction (a drifting mode)",
            "no model to compare with",
            "objective not settled to sqrt(tol)",
        ],
    )
    def test_a_step_missing_one_condition_is_not_slow(self, change):
        from superglm.reml.direct import _slow_step

        assert _slow_step(**self.SLOW)
        assert not _slow_step(**{**self.SLOW, **change})

    @pytest.mark.parametrize(
        ("kwargs", "escalates"),
        [
            ({}, True),
            ({"slow_steps": 1}, False),  # one slow step is no pattern
            ({"iterations_left": 100}, False),  # the linear rate finishes within the budget
            ({"iterations_left": 0}, True),
            # past the horizon the iterations left are negative, and a gradient
            # under the bar (log ratio > 0, so steps < 0) must still not escalate
            ({"proj_grad_norm": 9e-10, "iterations_left": -2}, False),
        ],
        ids=[
            "all gates",
            "one slow step",
            "enough budget",
            "out of budget",
            "gradient under the bar past the horizon",
        ],
    )
    def test_escalation_needs_two_slow_steps_and_a_budget_the_rate_cannot_meet(
        self, kwargs, escalates
    ):
        from superglm.reml.direct import _escalates_to_exact_hessian

        arguments = {
            "slow_steps": 2,
            "tol": self.TOL,
            "score_scale": 1.0,
            "proj_grad_norm": 1e-3,
            "contraction": 0.87,  # 99 steps from 1e-3 to 1e-9
            "iterations_left": 50,
        }
        assert _escalates_to_exact_hessian(**{**arguments, **kwargs}) is escalates
