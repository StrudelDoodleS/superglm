"""Information-scaled starting penalties for distributional smoothing."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from superglm._lambda_box import information_unit, relative_bounds
from superglm._roundoff import PENALTY_RANK_CUT
from superglm._row_arrays import row_blocks
from superglm.distributional.family import (
    DistributionalFamily,
    FamilyLikelihoodPlan,
    complete_row_plan,
    expected_information_provider,
    plan_observation,
)
from superglm.distributional.layout import StackedLayout
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.smoothing import DistributionalEFSResult
from superglm.distributional.results.solver import DenseSolverConfig
from superglm.distributional.smoothing.objective import initialize_distributional_lambdas
from superglm.distributional.solver.assembly import (
    _evaluate_predictors_from_matrices,
    grouped_curvature,
)
from superglm.distributional.solver.chunks import (
    ChunkSize,
    _theta_chunk,
    materialize_terminal_predictions,
)
from superglm.distributional.solver.derivatives import (
    transform_natural_derivatives,
    transform_natural_information,
)
from superglm.distributional.solver.packing import packed_pairs
from superglm.distributional.solver.solver import (
    _DenseObservedReuseSession,
    _initial_coefficients,
    _validated_context,
)
from superglm.distributional.timing import FitPhaseRecorder
from superglm.links import Link
from superglm.reml.penalty_algebra import penalty_component_dense_matrix
from superglm.reml.second_start import _SECOND_SEARCH_MAX_COEFFICIENTS, agreed_basin

# Minimum REML drop in the terminal working model required to trigger a second search from a
# lower place.
_SECOND_SEARCH_MARGIN = 0.5


def _information_scaled_lambda(fisher: NDArray, penalty: NDArray, rank: float) -> float | None:
    """Calibrate one penalty after profiling its unpenalized directions.

    Unsupported Fisher directions contribute no EDF. A penalty whose declared
    rank cannot be resolved at working precision has no certified start.
    The largest supported generalized eigenvalue makes every resolved mode's
    starting EDF at most one half. Components sharing coefficients are
    calibrated separately; this is not a constraint on their joint EDF.
    """
    width = len(penalty)
    if width == 0 or rank <= 0 or rank != int(rank) or rank > width:
        return None
    if not np.all(np.isfinite(fisher)) or not np.all(np.isfinite(penalty)):
        return None
    # Symmetric eigensolves and matrix products have normwise backward errors
    # proportional to dimension * epsilon. Account for the two decompositions
    # and the whitening/projection products, in their respective matrix units.
    arithmetic = (8 * width + 4) * np.finfo(float).eps
    s, u = np.linalg.eigh((penalty + penalty.T) * 0.5)
    s_error = arithmetic * np.max(np.abs(s))
    nullity = width - int(rank)
    if s[nullity] <= s_error or np.any(np.abs(s[:nullity]) > s_error):
        return None
    r = u[:, nullity:] / np.sqrt(s[nullity:])
    n = u[:, :nullity]
    f, v = np.linalg.eigh((fisher + fisher.T) * 0.5)
    f_error = arithmetic * np.max(np.abs(f))
    if np.min(f) < -f_error:
        return None
    supported = f > f_error
    if not np.any(supported):
        return None
    factor = np.sqrt(f[supported])[:, None] * v[:, supported].T
    a = factor @ r
    b = factor @ n
    a_norm = np.linalg.norm(a, 2)
    lifted = r
    projection_margin = 1.0
    if nullity:
        q, singular, vt = np.linalg.svd(b, full_matrices=False)
        # Uncertainty in a Gram factor is bounded on the square-root scale.
        b_error = np.sqrt(f_error) * np.linalg.norm(n, 2)
        active = singular > b_error
        b_roundoff = arithmetic * np.linalg.norm(factor, 2) * np.linalg.norm(n, 2)
        if np.any((singular > b_roundoff) & ~active):
            # A small but unresolved nuisance direction can still span all of
            # A. Discarding it would invent supported penalized information.
            return None
        q = q[:, active]
        if np.any(active):
            nuisance = (vt[active].T / singular[active]) @ (q.T @ a)
            lifted = r - n @ nuisance
            projection_margin = 1.0 - f_error / np.min(singular[active]) ** 2
        a = a - q @ (q.T @ a)
    singular = np.linalg.svd(a, compute_uv=False)
    d = singular**2
    # The profiled quadratic is evaluated on R - N B^+ A. Its sensitivity
    # includes the conditioning of the supported nuisance solve, not merely R.
    # Penalty eigenspace/whitening error scales with its certified positive gap;
    # the final term covers cancellation in the projection and residual SVD.
    d_error = (
        f_error * np.linalg.norm(lifted, 2) ** 2 / projection_margin
        + s_error / (s[nullity] - s_error) * a_norm**2
        + arithmetic * (a_norm + np.linalg.norm(factor, 2) * np.linalg.norm(lifted, 2)) ** 2
    )
    d = d[d > d_error]
    if len(d) == 0:
        return None
    return float(np.max(d))


def _estimated(layout: StackedLayout) -> set[str]:
    return {
        component.name
        for component in layout.penalties
        if component.lambda_policy is None or component.lambda_policy.mode != "fixed"
    }


def has_second_start(
    family: DistributionalFamily,
    layout: StackedLayout,
    plan: FamilyLikelihoodPlan,
    supplied: Mapping[str, float] | None,
    config: DistributionalEFSConfig,
) -> bool:
    """Return whether a truncated or censored fit also has a complete-row scaled start.

    Any entry in ``supplied``, an explicit ``config.initial_lambda``, or a family
    without automatic information-scaled starts leaves the fit with one search.
    """
    return (
        not (plan_observation(plan).is_complete or supplied or config.initial_lambda is not None)
        and bool(_estimated(layout))
        and getattr(family, "information_scaled_start", True)
        and expected_information_provider(family, complete_row_plan(plan)) is not None
    )


def shown_noise(
    family: DistributionalFamily,
    y: NDArray,
    plan: FamilyLikelihoodPlan,
    links: Sequence[Link],
    eta: NDArray,
    theta: NDArray,
) -> NDArray[np.float64]:
    """Return each predictor's score dispersion at a fit, clamped below at 1.

    Forms ``sum(score^2) / sum(information)`` per predictor using Fisher expected information where
    the family provides it and observed curvature otherwise (returning ``1.0`` where total
    information is non-positive or non-finite). It is about 1 where the rows follow the law. With
    varying case weights it reads above 1 even then, because such weights make the score total
    noisier; in small groups or with many coefficients per row it reads too small. It is a screen,
    not a test.
    """
    provider = expected_information_provider(family, plan)
    counted = plan.weights.provenance.contract.semantics == "frequency"
    diagonal = [packed_pairs(len(links)).index((k, k)) for k in range(len(links))]
    squares, known = np.zeros((2, len(links)))
    for rows in row_blocks(len(eta)):
        part, at, values = plan.take(np.r_[rows]), eta[rows], theta[rows]
        natural = family.evaluate_natural(y[rows], values, part, derivative_order=2)
        own = transform_natural_derivatives(natural, at, links, theta=values)
        information = own.curvature_packed
        if provider is not None:
            expected = provider.expected_information_natural(values, part)
            information = transform_natural_information(expected, at, links)
        # A frequency weight stands for that many rows with one score each.
        each = part.weights.values[:, None] if counted else 1.0
        squares += np.sum(own.score_eta**2 / each, axis=0)
        known += information[:, diagonal].sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        noise = squares / known
    return np.where(np.isfinite(noise) & (known > 0.0), np.maximum(noise, 1.0), 1.0)


def lower_start(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    plan: FamilyLikelihoodPlan,
    supplied: Mapping[str, float] | None,
    first: DistributionalEFSResult,
) -> dict[str, float] | None:
    """Return smoothing parameters for a second search at a lower REML value, or ``None``.

    Checks converged complete-row fits with no supplied starts and at most
    ``_SECOND_SEARCH_MAX_COEFFICIENTS`` coefficients, holding fixed smoothing penalties and
    random-effect smoothing parameters constant. Returns all layout smoothing parameters when a
    minimum lies more than ``_SECOND_SEARCH_MARGIN`` REML units below ``first`` (moving a search
    that stopped on a slope as well as one in a higher basin); falls back to Fisher expected
    information if the terminal observed data curvature has a negative direction.

    A curve gets a new start only if it moves the same way when each predictor's signal is scaled
    by ``1 / sqrt(shown_noise)``. REML reads noise the law does not expect (heavy tails or
    overdispersion) as signal, so its unscaled minimum can fit a wave to noise.
    """
    fit, config, estimated = first.terminal_fit, first.config, _estimated(layout)
    # Keep fixed smoothing parameters and identity (random-effect) penalties fixed. Start each
    # curve's range tenfold above its search box floor (capped at the box ceiling), because a
    # second search started on the floor remains pinned there and fails to terminate.
    bounds = [
        (min(10.0 * config.lower(part.name), config.upper(part.name)), config.upper(part.name))
        if part.name in estimated and part.penalty_kind != "identity"
        else None
        for part in layout.penalties
    ]
    asked = plan_observation(plan).is_complete and not supplied and config.initial_lambda is None
    asked = asked and first.converged and layout.n_coefficients <= _SECOND_SEARCH_MAX_COEFFICIENTS
    if not (asked and any(bounds)):
        return None
    penalties = [penalty_component_dense_matrix(part) for part in layout.penalties]
    blocks = [(part.group_sl.start, part.group_sl.stop) for part in layout.penalties]
    strengths = [first.lambdas[part.name] for part in layout.penalties]
    links = tuple(state.link for state in layout.predictors)
    eta, theta = fit.eta, fit.theta
    assert eta is not None and theta is not None  # Terminal fit keeps its row arrays.
    # Recover the unpenalised log-likelihood score as penalised score plus smoothing-penalty
    # gradient; on an exact face the penalty gradient is zero, so the score carries the whole pull.
    pull = fit.terminal_score + fit.penalty @ fit.coefficients
    seen = np.ones(len(pull))
    seen[list(layout.held)] = 0.0

    def found(curvature: NDArray) -> tuple[NDArray, float] | None:
        # Match ``second_start.another_start``: freeze columns omitted from ``log|H|`` (here the
        # held coefficients, whose terminal score is stored as zero) and add a tiny diagonal
        # curvature in directions left open by the data.
        data = seen[:, None] * curvature * seen + np.diag(1.0 - seen)
        data += PENALTY_RANK_CUT * np.diag(np.abs(np.diag(data)))

        def calmer() -> NDArray | None:
            noise = shown_noise(family, y, plan, links, eta, theta)
            if np.all(noise == 1.0):
                return None
            # Scale each predictor's coefficients and score by ``1 / sqrt(noise)`` so the criterion
            # weighs its signal in units of its own noise against the law's information.
            unit = np.ones(len(pull))
            for state, own in zip(layout.predictors, noise, strict=True):
                unit[state.coefficient_slice] = 1.0 / np.sqrt(own)
            return data @ (unit * fit.coefficients) + unit * pull

        target = data @ fit.coefficients + pull
        asked = penalties, blocks, strengths, bounds, _SECOND_SEARCH_MARGIN
        return agreed_basin(data, target, calmer, *asked)

    try:
        lower = found(fit.terminal_data_curvature)
    except np.linalg.LinAlgError:
        # Terminal observed data curvature has a negative direction; fall back to expected
        # information.
        provider = expected_information_provider(family, plan)
        if provider is None:
            return None
        natural = provider.expected_information_natural(theta, plan)
        information = transform_natural_information(natural, eta, links)
        lower = found(grouped_curvature(layout, np.ascontiguousarray(information.T)))
    if lower is None:
        return None
    return dict(zip(layout.penalty_names, lower[0].tolist(), strict=True))


def prepare_distributional_initialization(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    supplied: Mapping[str, float] | None,
    config: DistributionalEFSConfig,
    solver_config: DenseSolverConfig,
    initial: NDArray | None,
    chunk_size: ChunkSize | None,
    reuse_session: _DenseObservedReuseSession,
    phase_recorder: FitPhaseRecorder | None,
    bounded_as_complete: bool = False,
) -> tuple[dict[str, float], NDArray | None, tuple[tuple[str, float], ...]]:
    """Resolve overrides, then calibrate missing starts at admitted coefficients.

    Families without expected information, families that set
    ``information_scaled_start = False``, and blocks with unresolved numerical
    rank retain the fallback start (``family.starting_lambda`` if declared,
    otherwise ``0.1``), clipped to the requested box bounds. A positive numeric
    ``information_scaled_start`` multiplies each calibrated start (for example,
    ``0.1`` starts each smooth ten times less strongly penalised). Truncated or
    censored plans also have no expected information, so they keep the fallback
    unless ``bounded_as_complete=True`` reads their expected information as
    complete rows. That changes only the starting smoothing parameters and the
    search box, never the likelihood.

    The third value, under ``config.relative_box``, is each penalty's
    information unit (``_lambda_box``): the mean expected information of its
    predictor at the starting coefficients, one row at a time. Plans without
    expected information have none, and every component then keeps the unit
    box. Estimated starts are clipped to their component's box, and the
    starting coefficients that pass computes are returned for the first fit.
    """
    levels = reuse_session.levels
    if config.initial_lambda is not None:
        resolved = initialize_distributional_lambdas(layout, supplied, config)
    else:
        start = getattr(family, "starting_lambda", 0.1)
        fallback = float(np.clip(start, config.minimum_lambda, config.maximum_lambda))
        resolved = initialize_distributional_lambdas(
            layout, supplied, replace(config, initial_lambda=fallback)
        )
    estimated = _estimated(layout)
    automatic = {
        name
        for name in estimated
        if config.initial_lambda is None and (supplied is None or name not in supplied)
    }
    information_plan = (
        complete_row_plan(likelihood_plan) if bounded_as_complete else likelihood_plan
    )
    provider = expected_information_provider(family, information_plan)
    share = float(getattr(family, "information_scaled_start", True))
    calibrate = bool(automatic) and share > 0.0
    if provider is None or not (calibrate or (config.relative_box and estimated)):
        if config.relative_box:
            for name in estimated:
                resolved[name] = float(
                    np.clip(resolved[name], config.minimum_lambda, config.maximum_lambda)
                )
        return resolved, initial, ()
    matrices = (
        reuse_session.dense_matrices(layout, phase_recorder=phase_recorder)
        if chunk_size is None
        else None
    )
    # The starting coefficients are solved under the starts clipped to the unit box, as
    # before the box was relative: a finite start far outside it (1e308) would overflow
    # its penalty before the information units that place it are known.
    unit_starts = {
        name: float(np.clip(value, config.minimum_lambda, config.maximum_lambda))
        if name in estimated
        else value
        for name, value in resolved.items()
    }
    context = _validated_context(
        family,
        layout,
        y,
        likelihood_plan,
        layout.penalty_matrix(unit_starts, levels),
        coefficient_curvature=solver_config.coefficient_curvature,
        chunk_size=chunk_size,
        coefficient_face=None,
        dense_matrices=matrices,
        _reuse_session=reuse_session,
    )
    coefficients = (
        _initial_coefficients(context) if initial is None else np.asarray(initial, dtype=np.float64)
    )
    if coefficients.shape != (layout.n_coefficients,) or not np.all(np.isfinite(coefficients)):
        raise ValueError("initial must be a finite vector with the global layout shape")
    if context.chunk_size is None:
        assert context.dense_matrices is not None
        eta = _evaluate_predictors_from_matrices(layout, coefficients, context.dense_matrices)
        theta = _theta_chunk(layout, eta)
    else:
        eta, theta = materialize_terminal_predictions(
            layout,
            coefficients,
            chunk_size=context.chunk_size,
            pass_factors=context.pass_factors,
        )
    information = transform_natural_information(
        provider.expected_information_natural(theta, information_plan), eta, context.links
    )
    diagonal = {
        left: packed_index
        for packed_index, (left, right) in enumerate(packed_pairs(len(layout.predictors)))
        if left == right
    }
    size = float(context.likelihood_plan.weights.likelihood_count)
    units: list[tuple[str, float]] = []
    for state in layout.predictors:
        weights = information[:, diagonal[state.parameter_index]]
        unit = information_unit(weights, size) if config.relative_box else 1.0
        bounds = relative_bounds(config.minimum_lambda, config.maximum_lambda, unit)
        grams: dict[int, NDArray] = {}
        for component in state.penalties:
            units.append((component.name, unit))
            if component.name in estimated and config.relative_box:
                resolved[component.name] = float(np.clip(resolved[component.name], *bounds))
            if not calibrate or component.name not in automatic:
                continue
            if levels and component.penalty_kind == "identity":
                # A level's rows are its own, so its information is their sum: the Gram is
                # diagonal, and its largest entry is the calibration's eigenvalue.
                effect = state.design.group_matrices[component.group_index]
                largest = float(np.max(effect.rmatvec(weights)))
                if math.isfinite(largest) and largest > 0.0:
                    resolved[component.name] = float(np.clip(share * largest, *bounds))
                continue
            if component.group_index not in grams:
                grams[component.group_index] = state.design.group_matrices[
                    component.group_index
                ].gram(weights)
            value = _information_scaled_lambda(
                grams[component.group_index],
                penalty_component_dense_matrix(component),
                component.rank,
            )
            if value is not None:
                resolved[component.name] = float(np.clip(share * value, *bounds))
    return resolved, coefficients, tuple(units) if config.relative_box else ()
