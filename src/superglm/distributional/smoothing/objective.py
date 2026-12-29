"""The joint Laplace objective and the isolated Wood-Fasiolo update it drives."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import cast

import numpy as np
from numpy.typing import NDArray

from superglm._roundoff import UNIT_ROUNDOFF, gamma, gamma_up
from superglm.distributional.layout import StackedLayout
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverResult, RetainedCoordinates
from superglm.distributional.smoothing.counter_curvature import of_a_search
from superglm.distributional.smoothing.endpoint_laml import evaluate_endpoint_laplace
from superglm.distributional.smoothing.penalty_face import PenaltyFace
from superglm.distributional.smoothing.penalty_geometry import (
    _admit_penalty_logdet,
    _PenaltyEvaluationMemo,
)
from superglm.distributional.smoothing.proposals import _scaled_proposal
from superglm.reml.efs_update import EFSComponentState, EFSUpdateResult
from superglm.reml.penalty_algebra import (
    _compute_penalty_logdet_evaluation,
    _PenaltyLogdetEvaluation,
    penalty_component_dense_matrix,
)
from superglm.solvers._structured.arrow import (
    Arrow,
    Matrix,
    levels_of,
    quadratic_form,
    row_counts,
    same_matrix,
)
from superglm.solvers.rank import RankDecomposition, _eigensolver_relative_bar
from superglm.types import LambdaPolicy, reported_lambdas


def joint_laplace_objective(
    result: DenseSolverResult,
    *,
    layout: StackedLayout,
    lambdas: Mapping[str, float],
    objective_tolerance: float = DistributionalEFSConfig.objective_tolerance,
    penalty_memo: _PenaltyEvaluationMemo | None = None,
) -> float:
    """Return the generic joint negative Laplace criterion, up to constants.

    This evaluates the objective used to safeguard EFS fixed-point proposals;
    it does not introduce a Newton/LAML smoothing optimizer and it does not
    profile a scalar dispersion.  A modeled scale remains part of ``result``'s
    observation-level joint likelihood.
    """
    if not isinstance(result, DenseSolverResult):
        raise TypeError("result must be a DenseSolverResult")
    if not isinstance(layout, StackedLayout):
        raise TypeError("layout must be a StackedLayout")
    if not isinstance(lambdas, Mapping):
        raise TypeError("lambdas must be a mapping")
    if not same_matrix(result.penalty, layout.penalty_matrix(lambdas, levels_of(result.penalty))):
        raise ValueError("result penalty does not match layout and lambdas")
    cached = None if penalty_memo is None else penalty_memo.get(layout, lambdas, None)
    penalty_evaluation = (
        _compute_penalty_logdet_evaluation(
            dict(lambdas),
            list(layout.penalties),
        )
        if cached is None
        else cached
    )
    assert result.penalized_optimizing_log_likelihood is not None
    objective = -result.penalized_optimizing_log_likelihood + 0.5 * (
        result.terminal_rank.log_pdet - penalty_evaluation.logdet
    )
    if not math.isfinite(objective):
        raise ValueError("joint Laplace objective is non-finite")
    _admit_penalty_logdet(penalty_evaluation, objective, objective_tolerance)
    if penalty_memo is not None and cached is None:
        penalty_memo.put(layout, lambdas, None, penalty_evaluation)
    return float(objective)


def _discarded_space_error(rank: RankDecomposition) -> float:
    """Bound on the sine between a computed discarded subspace and the exact one.

    Measured in the decomposition's equilibrated coordinates, where ``eigh``
    is backward stable: the computed eigenvectors are exact for ``G + E``
    with ``||E||_2 <= p(n) u ||G||_2`` (*LAPACK Users' Guide*, 3rd ed., sec.
    4.7, whose ``epsilon`` is ``u``). ``cutoff`` is
    ``_eigensolver_relative_bar(n) * max|w|``, i.e. ``2 n u ||G||``, so it
    bounds ``||E||`` with ``p(n) = 2n``. By Weyl the exact retained
    eigenvalues are at least ``min(retained) - cutoff`` and the computed
    discarded ones are at most ``cutoff``, so the sin theta theorem (Davis
    and Kahan, SIAM J. Numer. Anal. 7, 1970; Stewart and Sun, *Matrix
    Perturbation Theory*, 1990, ch. V) gives
    ``cutoff / (min(retained) - 2 cutoff)``; ``inf`` when that separation is
    not positive. Structural (zero-diagonal) columns are discarded as exact
    unit vectors and add nothing.
    """
    if rank.rank == 0 or int(np.count_nonzero(rank.column_scale)) == rank.rank:
        return 0.0
    gap = float(np.min(cast(NDArray, rank.retained_values))) - 2.0 * rank.cutoff
    return rank.cutoff / gap if gap > 0.0 else math.inf


def _restricted_objective(
    result: DenseSolverResult,
    objective: float,
    other: RankDecomposition,
) -> float | None:
    """``objective`` with its log-determinant taken off the other fit's discarded span.

    The Laplace log-determinant is the pseudo-determinant of the penalized
    curvature ``C`` over the subspace it retains. Restricting it to the
    orthogonal complement of the other fit's discarded directions ``N`` puts
    both fits on the same retained subspace when this fit's own discarded
    directions lie in ``span(N)``. Otherwise (fits that discard different
    directions) ``None``: compare as computed.

    Containment is tested to the accuracy the two decompositions determine
    their discarded spaces. In this fit's equilibrated coordinates its own
    space is within ``e_own`` of exact and the other's within ``k e_other``
    (:func:`_discarded_space_error`; ``k`` is the condition number of the
    diagonal map between the two fits' equilibrations, which stretches a
    sine by at most ``k``). Exactly nested spaces then have principal sines
    at most ``e_own + k e_other``, plus ``2 n u`` for forming the sines; a
    larger sine shows the spaces are not nested. Near a vanishing curvature
    the gap is small and the bound wide, so a pair is restricted unless the
    decompositions resolve that it is not nested. Measured in parameter
    coordinates the sines mislead: on the 20k freMTPL NB2 sample a pair at
    5.1e-4 there is at 3e-10 in either fit's equilibrated coordinates.

    For nested spaces Jacobi's complementary-minor identity (Brualdi and
    Schneider, Linear Algebra Appl. 52/53, 1983), in its pseudo-determinant
    form, gives the restriction without rotating ``C``:
    ``log det(Q'CQ) = log pdet(C) + log det(B'C^+B)``, with ``B`` an
    orthonormal basis of the part of ``span(N)`` orthogonal to this fit's own
    null space. ``C^+`` comes from the fit's own equilibrated decomposition,
    and ``B`` is formed from the columns of ``N``, so a coefficient whose
    curvature is ``1e-30`` beside ``1e9`` (a size near its Poisson limit) keeps
    the exact zeros the rotated ``Q'CQ`` would fill with rounding.

    Within the tolerance ``own`` may still be turned out of ``span(N)``, by
    principal angles ``theta_i`` in parameter coordinates (the coordinates
    of ``log pdet``). Write its principal vectors as
    ``u_i = cos theta_i n_i + sin theta_i r_i``, with ``n_i`` in ``span(N)``
    and ``r_i`` in ``R = span(N)^perp``. The identity covers
    ``(own + B)^perp``, which is ``R`` with each ``r_i`` replaced by
    ``w_i = r_i / cos theta_i - tan theta_i u_i``; ``C u_i = 0`` gives
    ``C w_i = C r_i / cos theta_i``, so its log-determinant exceeds the one
    over ``R`` by ``-2 sum log cos theta_i``. Adding ``sum log cos theta_i``
    to the half log-determinant makes the value exact at any admitted angle,
    including those a vacuous bound admits. The cosines are the singular
    values of ``Q_own' Q_N`` (Bjorck and Golub, Math. Comp. 27, 1973); their
    absolute error of order ``u`` is one of ``u / cos theta_i`` in the log.
    """
    null = np.asarray(other.parameter_null_basis, dtype=np.float64)
    rank = result.terminal_rank
    own = rank.parameter_null_basis
    alignment = 0.0
    if own is not None and own.shape[1]:
        own = np.asarray(own, dtype=np.float64)
        cosines = _nested_cosines(rank, other)
        if cosines is None:
            return None
        alignment = float(np.sum(np.log(cosines)))
        null = null @ np.linalg.svd(own.T @ null)[2][own.shape[1] :].T
    inverse = np.column_stack([rank.solve(column) for column in null.T])
    sign, log_det = np.linalg.slogdet(null.T @ inverse)
    _, log_gram = np.linalg.slogdet(null.T @ null)
    value = objective + 0.5 * (log_det - log_gram) + alignment
    return value if sign > 0 and math.isfinite(value) else None


def _nested_cosines(rank: RankDecomposition, other: RankDecomposition) -> NDArray | None:
    """Cosines of the principal angles from ``rank``'s discarded space into ``other``'s.

    ``None`` when the decompositions resolve that the first space does not lie in
    the second (the containment test of :func:`_restricted_objective`), or when the
    pair is closer to orthogonal than to nested.
    """
    own = np.asarray(rank.parameter_null_basis, dtype=np.float64)
    null = np.asarray(other.parameter_null_basis, dtype=np.float64)
    scale, other_scale = rank.column_scale, other.column_scale
    weight = np.where(scale > 0.0, scale, np.where(other_scale > 0.0, other_scale, 1.0))
    stretch = weight[other_scale > 0.0] / other_scale[other_scale > 0.0]
    other_error = _discarded_space_error(other)
    tolerance = _discarded_space_error(rank) + _eigensolver_relative_bar(rank.width)
    if other_error:
        tolerance += float(stretch.max() / stretch.min()) * other_error
    basis = np.linalg.qr(weight[:, None] * null)[0]
    own_basis = np.linalg.qr(weight[:, None] * own)[0]
    sines = np.linalg.svd(own_basis - basis @ (basis.T @ own_basis), compute_uv=False)
    if sines.max() > tolerance:
        return None
    cosines = np.linalg.svd(np.linalg.qr(own)[0].T @ np.linalg.qr(null)[0], compute_uv=False)
    # A vacuous bound admits any angle, and the correction falls without
    # limit as one nears 90 degrees: a pair closer to orthogonal than to
    # nested compares as computed, which caps the correction at log(2)/2
    # per discarded direction.
    if float(np.min(cosines)) ** 2 <= 0.5:
        return None
    return cosines


def same_retained_subspace(left: DenseSolverResult, right: DenseSolverResult) -> bool:
    """Whether two fits' Laplace objectives are taken over the same coefficient subspace.

    Equal ranks whose discarded spaces the decompositions do not resolve apart
    (:func:`_nested_cosines`; at equal dimension containment is equality). Across a
    change of either the pseudo-determinant jumps by an amount the smoothing
    parameters did not cause (:func:`rank_matched_objectives`), so a difference of
    the two objectives is no fall the search made.
    """
    left_rank, right_rank = left.terminal_rank, right.terminal_rank
    if (left_rank.width, left_rank.rank) != (right_rank.width, right_rank.rank):
        return False
    own, other = left_rank.parameter_null_basis, right_rank.parameter_null_basis
    if own is None or other is None or not own.shape[1]:
        return True
    return _nested_cosines(left_rank, right_rank) is not None


def rank_matched_objectives(
    current: DenseSolverResult,
    current_objective: float,
    trial: DenseSolverResult,
    trial_objective: float,
) -> tuple[float, float]:
    """Two fits' Laplace objectives over the same retained curvature subspace.

    A coefficient direction whose curvature vanishes (a size heading to its
    Poisson limit, a level whose rows all sit on the response boundary) is
    retained while its eigenvalue is above the rank cutoff and discarded once
    below it; the pseudo-determinant then drops a log-eigenvalue near the
    cutoff's, a jump the smoothing parameters did not cause. Wood, Pya and
    Saefken (JASA 111, 2016, sec. 3.1.2) drop such unidentifiable
    coefficients and evaluate the criterion in the reduced space; two fits
    are compared there, the higher-rank one restricted to the complement of
    the lower-rank one's discarded directions. Equal ranks, active faces, and
    fits whose discarded spaces are not nested compare as computed.
    """

    current_rank, trial_rank = current.terminal_rank, trial.terminal_rank
    if (
        current_rank.rank == trial_rank.rank
        or current.coefficient_face is not None
        or trial.coefficient_face is not None
    ):
        return current_objective, trial_objective
    if trial_rank.rank < current_rank.rank:
        if trial_rank.parameter_null_basis is None:
            return current_objective, trial_objective
        restricted = _restricted_objective(current, current_objective, trial_rank)
        return (current_objective if restricted is None else restricted), trial_objective
    if current_rank.parameter_null_basis is None:
        return current_objective, trial_objective
    restricted = _restricted_objective(trial, trial_objective, current_rank)
    return current_objective, (trial_objective if restricted is None else restricted)


def _laplace_objective(
    result: DenseSolverResult,
    *,
    layout: StackedLayout,
    lambdas: Mapping[str, float],
    face: PenaltyFace | None,
    objective_tolerance: float,
    penalty_memo: _PenaltyEvaluationMemo | None = None,
) -> float:
    curved = of_a_search(layout, result)
    gain = 0.0 if curved is None else curved.value
    if face is None:
        return gain + joint_laplace_objective(
            result,
            layout=layout,
            lambdas=lambdas,
            objective_tolerance=objective_tolerance,
            penalty_memo=penalty_memo,
        )
    evaluation = evaluate_endpoint_laplace(
        result,
        layout=layout,
        lambdas=lambdas,
        face=face,
        penalty_memo=penalty_memo,
        objective_tolerance=objective_tolerance,
    )
    return gain + evaluation.objective


def laplace_objective_rounding(result: DenseSolverResult) -> float:
    """How far the float64 penalty leaves a fit's Laplace objective undetermined.

    The penalty ``P = sum_j lambda_j S_j`` is stored to about ``gamma_k |P|``
    entrywise, ``k`` the most nonzeros in a row plus two (the roundings
    ``_score_within_rounding_floor`` counts in a row of ``P b``). In the data's
    coordinates a null direction of ``S_j`` is therefore null in ``P`` only to
    that, and at a large ``lambda_j`` the stored penalty charges it; a block in
    its penalty's null coordinates stores exact zeros there. The criterion reads
    ``P`` in ``b'Pb / 2`` and in ``log|H + P| / 2``. A change ``dP`` moves those by
    ``b'dPb / 2`` and, to first order, ``tr((H + P)^-1 dP) / 2``, so by at most
    ``gamma_k (|b|'|P||b| + sum_ij |(H + P)^-1|_ij |P|_ij) / 2``. On an exact
    face the component's range is eliminated and its penalty is zero, which
    takes this back to a few ``u``: a 100-row fit with one penalty at 1e10
    has 4e-6 here and differs from its face by 1e-7, against 1e-14 on the face.

    This is the scale of one error, ``u`` times the penalty's magnitude and the
    curvature's conditioning, not a bound on every rounding in ``V``; the
    comparisons that read it add it to their own tolerance.
    """
    face = result.coefficient_face
    rank = result.terminal_rank if face is None else result.terminal_reduced_rank
    assert rank is not None
    coefficients = np.abs(np.asarray(result.coefficients, dtype=np.float64))
    penalty = abs(result.penalty)
    roundings = int(row_counts(penalty).max(initial=0)) + 2
    inverse: Matrix = rank.pseudo_inverse()
    quadratic = quadratic_form(penalty, coefficients)
    retained = penalty if face is None else abs(face.reduce_matrix(result.penalty))
    if isinstance(retained, Arrow):
        log_determinant = inverse.overlap(retained)
    else:
        log_determinant = float(np.sum(np.abs(inverse) * retained))
    return 0.5 * float(gamma(roundings)) * (quadratic + log_determinant)


def no_higher_within_rounding(
    candidate: float,
    candidate_fit: DenseSolverResult,
    reference: float,
    reference_fit: DenseSolverResult,
    objective_tolerance: float,
) -> bool:
    """Whether one fit's Laplace objective is no higher than another's.

    Each value carries its stored penalty's rounding
    (``laplace_objective_rounding``), which beside a penalty at its bound in
    the data's coordinates exceeds the tolerance. A difference inside the
    rounding of the two values is not an order: a comparison of values known to
    ``e_a`` and ``e_b`` is relaxed by ``e_a + e_b`` (Shi, Xie, Byrd and Nocedal,
    arXiv 2010.04352, sec. 4.2). What decides there is the caller's: evidence
    it resolves, or its tie rule.
    """
    ceiling = reference + objective_tolerance * (1.0 + abs(reference))
    if candidate <= ceiling:
        return True
    rounding = laplace_objective_rounding(candidate_fit) + laplace_objective_rounding(reference_fit)
    return candidate <= ceiling + rounding


def _penalty_lambdas(
    lambdas: Mapping[str, float],
    face: PenaltyFace | None,
) -> dict[str, float]:
    values = dict(lambdas)
    if face is not None:
        for name in face.component_names:
            values[name] = 0.0
    return values


def initialize_distributional_lambdas(
    layout: StackedLayout,
    supplied: Mapping[str, float] | None,
    config: DistributionalEFSConfig,
) -> dict[str, float]:
    """Resolve qualified initial values while keeping ``LambdaPolicy`` authoritative."""
    values: Mapping[str, float] = {} if supplied is None else supplied
    if not isinstance(values, Mapping):
        raise TypeError("lambdas must be a qualified penalty-name mapping")
    unknown = set(reported_lambdas(values)) - set(layout.penalty_names)
    if unknown:
        raise ValueError(f"unknown penalty lambda names: {sorted(unknown)}")

    resolved: dict[str, float] = {}
    for component in layout.penalties:
        policy = component.lambda_policy
        if policy is not None and policy.mode == "fixed":
            fixed_value = policy.value
            if fixed_value is None:  # Defensive against malformed deserialized policies.
                raise ValueError(f"fixed policy for {component.name!r} has no value")
            value = float(fixed_value)
        else:
            value = float(values.get(component.name, config.initial_lambda))
            # A relative box is known only once the data's units are; the start
            # is then clipped into it (``prepare_distributional_initialization``).
            if not config.relative_box and not (
                config.lower(component.name) <= value <= config.upper(component.name)
            ):
                raise ValueError(
                    f"initial lambda for {component.name!r} lies outside configured bounds"
                )
            if config.relative_box and not value > 0.0:
                raise ValueError(f"initial lambda for {component.name!r} must be positive")
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"lambda for {component.name!r} must be finite and non-negative")
        resolved[component.name] = value
    return resolved


def _component_states(
    layout: StackedLayout,
    lambdas: Mapping[str, float],
    *,
    evaluation: _PenaltyLogdetEvaluation | None = None,
    held: Sequence[EFSComponentState] = (),
) -> tuple[EFSComponentState, ...]:
    """Every component's state at ``lambdas``.

    ``held`` are states of the same layout at other smoothing parameters, whose
    validated penalties these take.
    """
    if evaluation is None:
        evaluation = _compute_penalty_logdet_evaluation(dict(lambdas), list(layout.penalties))
    effective_ranks = evaluation.gradient
    by_name = {state.name: state for state in held}
    states: list[EFSComponentState] = []
    for component in layout.penalties:
        rank = float(effective_ranks[component.name])
        lambda_value = lambdas[component.name]
        if component.name in by_name:
            states.append(by_name[component.name].at(rank=rank, lambda_value=lambda_value))
            continue
        policy = component.lambda_policy
        if policy is None:
            policy = LambdaPolicy.estimate()
        if component.penalty_kind == "identity":
            states.append(
                EFSComponentState.identity(
                    component.name,
                    component.group_sl,
                    rank=rank,
                    lambda_value=lambda_value,
                    policy=policy,
                )
            )
            continue
        states.append(
            EFSComponentState(
                name=component.name,
                coefficient_slice=component.group_sl,
                # ``EFSComponentState`` demands a dense (width, width) block, but a
                # PenaltyComponent stores a compact representation whose expansion
                # depends on ``penalty_kind``: ``identity`` carries no array at all,
                # ``repeated`` a single diagonal block, ``sum_to_zero`` a raw-level
                # block needing the contrast.  Reading ``omega_ssp``/``omega_raw``
                # directly gets three of the four kinds wrong, so delegate to the one
                # expander that owns that algebra rather than restating it here.
                penalty=penalty_component_dense_matrix(component),
                rank=rank,
                lambda_value=lambda_value,
                policy=policy,
            )
        )
    return tuple(states)


def _estimated_names(components: tuple[EFSComponentState, ...]) -> tuple[str, ...]:
    return tuple(component.name for component in components if component.policy.mode == "estimate")


def _slices_overlap(left: slice, right: slice) -> bool:
    return left.start < right.stop and right.start < left.stop


def _stable_isolated_gfs_update(
    components: tuple[EFSComponentState, ...],
    fit: DenseSolverResult,
    inverse: Matrix,
    update: EFSUpdateResult,
    config: DistributionalEFSConfig,
) -> tuple[EFSUpdateResult, frozenset[str]]:
    """Replace cancellation-prone GFS quotients where an exact identity applies.

    For one isolated penalty S with range projector P and penalized curvature
    H = A + λS, ``rank(S) - λ tr(H⁻¹S) = tr(P H⁻¹ A)``; the right side avoids
    the left's cancellation between two numbers near ``rank(S)`` as λ grows.
    A certified coordinate representative is a full-rank model on its retained
    coefficients. If these include the entire isolated block, both S and its
    rank are unchanged there (Wood and Fasiolo 2017, eq. 3). A row-decided
    inverse belongs to its retained factor, which can differ from the formed
    curvature. Evaluate the trace against that factor.
    """
    rank = fit.terminal_rank
    if fit.coefficient_face is not None:
        return update, frozenset()
    reduced = None
    if rank.rank != len(fit.coefficients):
        reduced = RetainedCoordinates.of(rank)
        if reduced is None or not fit.terminal_curvature.certified:
            return update, frozenset()

    grey = rank.grey_columns if rank.row_decided else None
    epsilon = np.finfo(np.float64).eps
    stable_raw_steps: dict[str, float] = {}
    stable_quadratics: dict[str, float] = {}
    stable_traces: dict[str, float] = {}
    stable_stationarity: dict[str, float] = {}
    for component in components:
        name = component.name
        if update.proposal_kinds[name] == "inactive":
            continue
        if component.rank <= 0.0:
            continue
        # This is an algebra-selection gate, not an endpoint classifier.  The
        # direct numerator is well behaved until its trace term has absorbed
        # nearly the whole effective rank; changing formulas earlier would
        # perturb ordinary EFS trajectories for no numerical benefit.
        saturation = component.lambda_value * float(update.trace_terms[name]) / component.rank
        block = component.coefficient_slice
        if reduced is not None and np.any(reduced.dropped[block]):
            continue
        trace_scale = component.absolute_inverse_trace(inverse)
        trace_error = (2 * (block.stop - block.start) + 4) * epsilon
        trace_bound = trace_error * trace_scale / (1.0 - trace_error)
        saturation_bound = component.lambda_value * trace_bound / component.rank
        if saturation + saturation_bound < 1.0 - math.sqrt(epsilon):
            continue
        if any(
            other.name != name
            and _slices_overlap(component.coefficient_slice, other.coefficient_slice)
            for other in components
        ):
            continue

        try:
            if block in levels_of(inverse):  # an identity's, not formed: each direction is its own
                values, vectors = cast(NDArray, component.diagonal), None
            else:
                values, vectors = np.linalg.eigh(cast(NDArray, component.penalty))
        except np.linalg.LinAlgError:
            continue
        penalty_scale = float(np.max(np.abs(values), initial=0.0))
        if penalty_scale == 0.0:
            continue
        width = len(values)
        cutoff = 64.0 * max(width, 1) * epsilon * penalty_scale
        active = values > cutoff
        numerical_rank = int(np.count_nonzero(active))
        rank_tolerance = (
            256.0
            * max(width, 1)
            * epsilon
            * max(
                1.0,
                abs(component.rank),
            )
        )
        if numerical_rank == 0 or abs(component.rank - numerical_rank) > rank_tolerance:
            continue
        range_basis = None if vectors is None else vectors[:, active]
        if grey is None or range_basis is None:
            resolved = _formed_numerator(component, fit, inverse, range_basis)
        elif reduced is not None:
            resolved = _retained_numerator(component, rank, range_basis, values[active])
        else:
            resolved = _representative_numerator(component, fit, grey, range_basis, values[active])
        if resolved is None:
            continue
        numerator, numerator_bound = resolved
        # Squaring in the penalty range avoids cancellation against its null space.
        range_beta = fit.coefficients[block]
        if range_basis is not None:
            range_beta = range_basis.T @ range_beta
        quadratic = float(np.dot(values[active], range_beta * range_beta))
        if (
            not math.isfinite(numerator_bound)
            or numerator <= numerator_bound
            or numerator >= component.rank
            or quadratic <= 0.0
        ):
            continue
        delta = (numerator - component.lambda_value * quadratic) / component.rank
        if not math.isfinite(delta) or delta >= 1.0:
            continue
        raw_step = math.log(numerator) - math.log(quadratic) - math.log(component.lambda_value)
        trace = (component.rank - numerator) / component.lambda_value
        if math.isfinite(raw_step) and math.isfinite(trace):
            stable_raw_steps[name] = raw_step
            stable_quadratics[name] = quadratic
            stable_traces[name] = trace
            stable_stationarity[name] = -math.log1p(-delta)

    if not stable_raw_steps:
        return update, frozenset()

    raw_steps = dict(update.raw_log_steps)
    raw_steps.update(stable_raw_steps)
    quadratics = dict(update.quadratic_forms)
    quadratics.update(stable_quadratics)
    traces = dict(update.trace_terms)
    traces.update(stable_traces)
    proposal_kinds = dict(update.proposal_kinds)
    stationarity_residuals = dict(update.stationarity_log_residuals)
    stationarity_residuals.update(stable_stationarity)
    for name in stable_raw_steps:
        proposal_kinds[name] = "gfs"
    bounded_steps = {
        name: float(np.clip(raw_steps[name], -config.max_log_step, config.max_log_step))
        for name in raw_steps
    }
    proposed_lambdas, log_steps = _scaled_proposal(
        {component.name: component.lambda_value for component in components},
        bounded_steps,
        tuple(component.name for component in components if component.policy.mode == "estimate"),
        1.0,
        config,
    )
    return (
        replace(
            update,
            lambdas=proposed_lambdas,
            log_steps=log_steps,
            raw_log_steps=raw_steps,
            quadratic_forms=quadratics,
            trace_terms=traces,
            proposal_kinds=proposal_kinds,
            stationarity_log_residuals=stationarity_residuals,
        ),
        frozenset(stable_raw_steps),
    )


def _retained_numerator(
    component: EFSComponentState,
    rank: RankDecomposition,
    range_basis: NDArray[np.float64],
    range_values: NDArray[np.float64],
) -> tuple[float, float]:
    """Rank minus the scaled trace on the certified representative's retained axes.

    Write H_K⁻¹ = L L' and S = U diag(s) U'. Then λ tr(H_K⁻¹ S)
    is ||diag(√(λs)) U' L||²_F. Projecting L before squaring removes the
    spline's unpenalized space, whose entries in L L' can dwarf the trace.
    This needs neither a new solve nor a formed approximation to a row-decided
    eigenvalue. Only a deficit resolved above arithmetic noise supplies a step.
    """
    solution = np.asarray(rank.solution_basis)[component.coefficient_slice]
    root = solution / np.sqrt(np.asarray(rank.retained_values))
    weight = math.sqrt(component.lambda_value) * np.sqrt(range_values)[:, None]
    with np.errstate(over="ignore", invalid="ignore"):
        projected = weight * (range_basis.T @ root)
        trace = float(np.sum(projected * projected))
        # For these stored factors (Higham 2002, eq. 3.5), each weighted dot has error e at the
        # scale of its absolute products, and its square costs (2|z|+e)e.
        # Include root formation, weighting and gradual underflow in the dot.
        width = len(range_basis)
        absolute_dot = np.abs(range_basis).T @ np.abs(root)
        error = gamma_up(width + 8) * (weight * absolute_dot)
        subnormal = np.finfo(float).smallest_subnormal
        error += subnormal * absolute_dot + (2 * width + 4) * subnormal * (weight + 1.0)
        bound = float(np.sum((2 * np.abs(projected) + error) * error))
        bound += gamma_up(projected.size + 3) * max(component.rank, trace)
        bound *= 1.0 + gamma_up(width + projected.size + 16)
    return component.rank - trace, bound


def _formed_numerator(
    component: EFSComponentState,
    fit: DenseSolverResult,
    inverse: Matrix,
    range_basis: NDArray[np.float64] | None,
) -> tuple[float, float] | None:
    """``tr(P H⁻¹ A)`` from the formed curvatures and its bound; ``None`` if unauthenticated.

    ``range_basis`` is ``None`` for an arrow's levels, whose ``P`` is the identity.
    """
    block = component.coefficient_slice
    margin = 1024.0 * max(len(fit.coefficients), 1) * np.finfo(np.float64).eps
    projector = None if range_basis is None else range_basis @ range_basis.T

    def projected_trace(curvature: Matrix) -> tuple[float, float]:
        """``tr(P H⁻¹ C)`` and the size of its terms."""
        if projector is None:
            return inverse.level_trace(curvature, inverse.levels.index(block))
        trace = float(np.trace(projector @ (inverse[block, :] @ curvature[:, block])))
        absolute = np.abs(inverse[block, :]) @ np.abs(curvature[:, block])
        return trace, float(np.sum(np.abs(projector) * absolute.T))

    # Authenticate the projector identity before using its non-cancelling
    # form.  A truncated inverse or unresolved solve is not silently
    # promoted into convergence authority.
    identity_trace, identity_scale = projected_trace(fit.terminal_penalized_curvature)
    identity_bound = margin * max(1.0, abs(component.rank), identity_scale)
    if (
        not math.isfinite(identity_trace)
        or not math.isfinite(identity_bound)
        or abs(identity_trace - component.rank) > identity_bound
    ):
        return None

    numerator, numerator_scale = projected_trace(fit.terminal_data_curvature)
    return numerator, margin * max(numerator_scale, np.finfo(np.float64).tiny)


def _representative_numerator(
    component: EFSComponentState,
    fit: DenseSolverResult,
    grey: NDArray[np.bool_],
    range_basis: NDArray[np.float64],
    range_values: NDArray[np.float64],
) -> tuple[float, float]:
    """``tr(P G⁻¹ A)`` for the matrix a row-decided rank inverts, and its bound.

    With dual bases ``W'E = I`` and the penalty's range ``U diag(s) U'``,
    ``tr(P G⁻¹ A) = Σ_j α_j' U'(A w_j) / r_j``, ``α_j = U'w_j``.  The grey
    columns, evaluated from the rows, take the representative's own
    ``A w_j = r_j e_j - λ S w_j``, so their share is ``α_j'ε_j - λ α_j'
    diag(s) α_j / r_j`` with ``ε_j = U'e_j``: squaring in the range keeps
    ``S``'s null space out of the subtraction (Wood, Pya and Säfken 2016,
    Suppl. C).  The bound is written in ``u`` in the comment below.
    """
    # Bound, in u (Higham 2002, eq. 3.5 per dot product). Other columns: 2048 p u
    # times the absolute products, which covers the eigenvector residual, plus the
    # grey block's coupling V_g Z', at most ||ε_g||_F ||Z||_F ||α_j / r_j||_F.
    # A grey column, with a = |U|'|w_j|, b = |U|'|e_j|, α~ = |α| + γ_m a and
    # ε~ = |ε| + γ_m b (m the block width): γ_m (α~'b + a'ε~ + 2 λ s'(a α~) / r_j)
    # + γ_(k+3) (α~'ε~ + λ s'α~² / r_j), plus λ α~'|R|'|w_j| / r_j for the
    # eigensolver residual R = S U - U diag(s), within γ_(m+1) (|S||U| + |U|
    # diag(s)). Every term is a product with α or ε, so a grey column in S's null
    # space keeps a bound at rounding level. At full rank W E' = I, so
    # rank(S) = tr(P W E') needs no authentication.
    rank = fit.terminal_rank
    block = component.coefficient_slice
    solution = np.asarray(rank.solution_basis, dtype=np.float64)
    retained = np.asarray(rank.retained_values, dtype=np.float64)
    top = ~grey
    width, count = range_basis.shape
    absolute_basis = np.abs(range_basis)
    alpha = range_basis.T @ solution[block, :]

    top_solution = solution[:, top]
    data_rows = fit.terminal_data_curvature[block, :]
    data_top = range_basis.T @ (data_rows @ top_solution)
    top_share = float(np.sum(np.sum(alpha[:, top] * data_top, axis=0) / retained[top]))
    top_size = (absolute_basis.T @ np.abs(solution[block][:, top])) * (
        absolute_basis.T @ (np.abs(data_rows) @ np.abs(top_solution))
    )
    top_scale = float(np.sum(np.sum(top_size, axis=0) / retained[top]))

    lam = component.lambda_value
    grey_solution = solution[block][:, grey]
    grey_factor = np.asarray(rank.estimable_functional_basis, dtype=np.float64)[block][:, grey]
    grey_alpha = alpha[:, grey]
    grey_epsilon = range_basis.T @ grey_factor
    weight = lam / retained[grey]
    grey_share = float(
        np.sum(
            np.sum(grey_alpha * grey_epsilon, axis=0)
            - weight * (range_values @ (grey_alpha * grey_alpha))
        )
    )

    gamma_m = gamma_up(width)
    penalty = component.penalty
    residual_size = np.abs(penalty @ range_basis - range_basis * range_values) + gamma_up(
        width + 1
    ) * (np.abs(penalty) @ absolute_basis + absolute_basis * range_values)
    a = absolute_basis.T @ np.abs(grey_solution)
    b = absolute_basis.T @ np.abs(grey_factor)
    alpha_size = np.abs(grey_alpha) + gamma_m * a
    epsilon_size = np.abs(grey_epsilon) + gamma_m * b
    grey_bound = (
        gamma_m
        * (
            np.sum(alpha_size * b + a * epsilon_size, axis=0)
            + 2.0 * weight * (range_values @ (a * alpha_size))
        )
        + gamma_up(count + 3)
        * (
            np.sum(alpha_size * epsilon_size, axis=0)
            + weight * (range_values @ (alpha_size * alpha_size))
        )
        + weight * np.sum(alpha_size * (residual_size.T @ np.abs(grey_solution)), axis=0)
    )
    # ``coupling`` is ``||Z||_F`` relative to the largest formed eigenvalue.
    coupling = float((rank.grey_subspace or {}).get("coupling", math.inf))
    coupling *= float(np.max(retained[top], initial=0.0))
    coupling_bound = (
        float(np.linalg.norm(epsilon_size))
        * coupling
        * float(np.linalg.norm(alpha[:, top] / retained[top]))
    )
    bound = (
        2048.0 * len(fit.coefficients) * UNIT_ROUNDOFF * max(top_scale, np.finfo(np.float64).tiny)
        + coupling_bound
        + float(np.sum(grey_bound))
    ) * (1.0 + gamma_up(width + count + 16))
    return top_share + grey_share, bound


def _maximum_step(update: EFSUpdateResult, estimated_names: tuple[str, ...]) -> float:
    return max((abs(update.log_steps[name]) for name in estimated_names), default=0.0)


def _complete_mapping(
    names: Mapping[str, float],
    values: Mapping[str, float],
    *,
    missing: float | Mapping[str, float],
) -> dict[str, float]:
    defaults = missing if isinstance(missing, Mapping) else None
    completed: dict[str, float] = {}
    for name in names:
        if name in values:
            value = values[name]
        elif defaults is not None:
            value = defaults[name]
        else:
            value = cast(float, missing)
        completed[name] = float(value)
    return completed


def remaining_fall(fall: float, previous_fall: float, resolution: float) -> float:
    """Aitken's estimate of how far a linearly converging objective still has to fall.

    Successive falls d' then d of an objective converging at a constant rate
    a = d / d' leave d a / (1 - a) to its limit. Stopping on that estimate
    rather than on d itself is the convergence criterion of Boehning, Dietz,
    Schaub, Schlattmann and Lindsay (1994) for EM iterations, which a
    Fellner--Schall round approximates: one round's change is a measure of
    progress, not of distance, and a slow steady drift keeps it small. A fall
    within ``resolution`` is none; one that is not contracting, or has no
    finite fall before it, has no such limit.
    """
    if fall <= resolution:
        return 0.0
    if previous_fall <= fall or not math.isfinite(previous_fall):
        return math.inf
    rate = fall / previous_fall
    return fall * rate / (1.0 - rate)
