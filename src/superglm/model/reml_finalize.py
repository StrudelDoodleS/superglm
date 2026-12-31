"""Internal REML fit finalization helpers."""

from __future__ import annotations

import time as _time
import warnings
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import scipy.linalg

from superglm._family_link import pair_of
from superglm._fit_trace import TraceRun
from superglm._group_matrix._lookup_tables import release_lookup_plan
from superglm._reporting_state import (
    FactorSmoothLevelSupport,
    StructuredLevelSupport,
    build_reporting_support_state,
)
from superglm._warn import warn_caller
from superglm._weight_units import likelihood_scale, scale_penalties
from superglm.diagnostics.separation import refuse_published_separation
from superglm.distributions import Gamma, Gaussian, Tweedie, scale_is_known
from superglm.features.constraint import rules_of
from superglm.model import change_point_ops
from superglm.model.base import rebuild_dm_with_lambdas
from superglm.model.reml_setup import restore_qp_constraints
from superglm.model.reml_state import update_reml_r_inv
from superglm.model.separated_levels import separated_columns
from superglm.model.thin_levels import thin_level_record
from superglm.reml.identified import (
    IdentifiedLaplace,
    SmoothingIdentificationWarning,
    WeakIdentificationWarning,
    coefficient_labels,
    dense_hessian,
    dense_near_cut_slopes,
    final_mode_weak_slopes,
    nested_leaf_rows,
    separated_set_labels,
    smoothing_identification_note,
    structural_generators,
)
from superglm.reml.objective import REMLObjectiveEvaluation, reml_laml_objective
from superglm.reml.observed_geometry import (
    ObservedGeometryInfeasibleError,
    ObservedModeNotConvergedError,
    build_observed_reml_geometry,
    classify_reml_curvature,
    mode_certification_hint,
    observed_penalized_mode_score,
    stopped_on_iteration_budget,
)
from superglm.reml.penalty_algebra import (
    build_penalty_context,
    build_penalty_matrix,
    build_tensor_pair_logdet_summaries,
    compute_penalty_nullity,
    evaluate_tensor_pair_logdet_summaries,
    total_penalty_matvec,
    total_penalty_quadratic,
)
from superglm.reml.result import _map_beta_between_bases, _map_centred_state_between_bases
from superglm.reml.scale import TweedieScaleProfile, prepare_reml_scale_data
from superglm.solvers._structured.balance_tree import (
    ProfiledSumToZeroTreeFactor,
    SumToZeroLeafSystem,
)
from superglm.solvers._structured.block_leaves import (
    FactorSmoothLeafSystem,
    ProfiledFactorSmoothLeafFactor,
    release_leaf_memo,
)
from superglm.solvers._structured.moments import (
    NestedStructuredSystem,
)
from superglm.solvers._structured.nested import (
    NestedDataOperator,
    NestedPenalizedOperator,
    ProfiledNestedSchurFactor,
)
from superglm.solvers._structured.operators import (
    BlockSymmetricOperator,
    CenteredBlockOperator,
    SumToZeroBlockOperator,
    compact_operator_diagonal,
)
from superglm.solvers._structured.state import (
    StructuredLinearSystemState,
    centred_data_operator,
)
from superglm.solvers.clip_rows import clip_rows_after, on_likelihood_rows
from superglm.solvers.constrained_qp import NullSpaceDescentError
from superglm.solvers.dispersion import (
    DEVIANCE_FORM,
    REML_PROFILE,
    dispersion_likelihood_size,
    model_weight_semantics,
    observation_count,
    publish_scales,
)
from superglm.solvers.hessian_factor import as_hessian_factor
from superglm.solvers.irls_direct import fit_irls_direct
from superglm.solvers.mode_score import (
    centred_warm_start,
    linear_predictor,
    mode_certification_bar,
)
from superglm.solvers.rank import SHARED_RANK_POLICY


def _build_structured_linear_system_state(
    *,
    factor,
    data_operator,
    cache: dict,
    support_totals: dict[
        str,
        StructuredLevelSupport | FactorSmoothLevelSupport,
    ],
) -> StructuredLinearSystemState | None:
    """Distill a final structured refit into compact persistent state."""
    if not isinstance(
        factor,
        ProfiledFactorSmoothLeafFactor | ProfiledSumToZeroTreeFactor | ProfiledNestedSchurFactor,
    ):
        return None
    system = cache.get("structured_system")
    penalized_operator = cache.get("penalized_operator")
    if not isinstance(
        system,
        FactorSmoothLeafSystem | SumToZeroLeafSystem | NestedStructuredSystem,
    ) or not isinstance(
        penalized_operator,
        BlockSymmetricOperator | SumToZeroBlockOperator | NestedPenalizedOperator,
    ):
        raise RuntimeError("terminal structured refit omitted its compact system state")
    if not isinstance(
        data_operator,
        BlockSymmetricOperator | SumToZeroBlockOperator | NestedDataOperator,
    ):
        raise RuntimeError("terminal structured refit omitted its compact data operator")

    # No raw-coordinate coefficient factor: the slope covariance is M_ss, the
    # slope block of the augmented inverse, which ``profiled_factor`` serves.
    if isinstance(system, FactorSmoothLeafSystem | SumToZeroLeafSystem):
        if data_operator is not system.operator:
            raise RuntimeError("terminal structured refit's data operator is not its system's")
        # on the c0-shifted moments: the estimability, the column scales and
        # the small data factor read its numbers
        centered_data_operator = centred_data_operator(
            system, row_column_norm=cache.get("structured_row_column_norm")
        )
        # the published state keeps no row-scale leaf arrays: the system and
        # factor are copies keeping only what a published factor reads
        own = factor.augmented_factor.system is system
        system = system.published()
        factor = factor.published(system if own else None)
    else:
        xtw = np.empty(system.operator.shape[0], dtype=np.float64)
        xtw[system.operator.small_indices] = system.xtw_small
        xtw[system.operator.structured_indices] = system.xtw_structured
        centered_data_operator = CenteredBlockOperator(
            raw=data_operator,
            cross=xtw,
            total=system.sum_w,
            center=xtw / system.sum_w,
            row_column_norm=cache.get("structured_row_column_norm"),
        )

    return StructuredLinearSystemState(
        profiled_factor=factor,
        augmented_factor=factor.augmented_factor,
        system=system,
        penalized_operator=penalized_operator,
        centered_data_operator=centered_data_operator,
        support_totals=support_totals,
    )


def _structured_information_by_group(cache: dict) -> dict[int, np.ndarray]:
    """Reuse dominant Fisher blocks already assembled by a structured refit.

    Every nested chain level reports its node weights, the subtree sums of
    the leaf information.
    """
    system = cache.get("structured_system")
    if isinstance(system, NestedStructuredSystem):
        return dict(
            zip(
                system.chain_group_indices,
                system.operator.tree.split(system.xtw_structured),
                strict=True,
            )
        )
    if isinstance(
        system,
        FactorSmoothLeafSystem | SumToZeroLeafSystem,
    ):
        return {system.dominant_group_index: system.operator.D}
    return {}


def _structured_geometry_groups(
    state: StructuredLinearSystemState | None,
) -> tuple[int | None, tuple[int, ...]]:
    """Return the leaf group index and the nested chain (``()`` for one level)."""
    if state is None:
        return None, ()
    if isinstance(state.system, NestedStructuredSystem):
        return state.system.chain_group_indices[-1], state.system.chain_group_indices
    return state.system.dominant_group_index, ()


def _build_reml_reporting_support_state(
    model,
    *,
    result,
    y,
    sample_weight,
    offset_arr,
    durable_retain_fit_state: bool | None = None,
    force: bool = False,
    information_by_group_index: dict[int, np.ndarray] | None = None,
):
    """Distill structured report support under the durable retention contract."""
    if bool(getattr(model, "_suppress_reporting_support", False)):
        return None
    retain_reporting_rows = (
        bool(getattr(model, "_retain_fit_state", True))
        if durable_retain_fit_state is None
        else bool(durable_retain_fit_state)
    )
    if retain_reporting_rows and not force:
        return None
    return build_reporting_support_state(
        dm=model._dm,
        groups=model._groups,
        result=result,
        distribution=model._distribution,
        link=model._link,
        sample_weight=sample_weight,
        y=y,
        offset=offset_arr,
        retain_fit_state=retain_reporting_rows,
        information_by_group_index=information_by_group_index,
    )


def restore_qp_group_state(model, qp_saved_state) -> None:
    """Restore monotone-engine/constraint state for QP passthrough groups."""
    restore_qp_constraints(model, qp_saved_state)


def _penalized_deviance_and_nullity(
    model, pirls_result, lambdas, reml_penalties, hessian_rank: int | None
) -> tuple[float, float]:
    """The penalized deviance at a result and the penalty nullity on its coefficient range.

    ``hessian_rank`` stands for a result that has lost its own certified rank; the
    coefficient width counts every alias, so it is the last resort.
    """
    p_dim = model._dm.p
    penalized_deviance = float(
        pirls_result.deviance
        + total_penalty_quadratic(
            pirls_result.beta, lambdas, reml_penalties, list(model._dm.group_matrices)
        )
    )
    if hessian_rank is None:
        hessian_rank = pirls_result.reml_hessian_rank
    nullity = compute_penalty_nullity(
        None,
        hessian_rank=1 + p_dim if hessian_rank is None else hessian_rank,
        penalties=reml_penalties,
        lambdas=lambdas,
        coefficient_width=p_dim,
    )
    return penalized_deviance, nullity


def compute_profiled_phi(
    model,
    *,
    y,
    sample_weight,
    lambdas,
    reml_penalties,
    pirls_result,
    hessian_rank: int | None = None,
) -> float:
    """Return REML-profiled phi for estimated-scale families.

    Gaussian and Gamma: the phi of their scale profile, whose ``ValueError`` is
    raised where the profile has no interior optimum (zero penalized deviance
    or no residual likelihood size). Any other family: the deviance form.
    """
    distribution = model._distribution
    if scale_is_known(distribution):
        return 1.0
    penalized_deviance, M_p = _penalized_deviance_and_nullity(
        model, pirls_result, lambdas, reml_penalties, hessian_rank
    )
    weight_semantics = model_weight_semantics(model)
    if isinstance(distribution, Gaussian | Gamma):
        profile = prepare_reml_scale_data(
            distribution, y, sample_weight, weight_semantics=weight_semantics
        )
        return profile.phi(penalized_deviance, M_p)
    # The deviance form (Tweedie's published convention, and a family with no
    # scale profile): the residual likelihood dimension is the penalty nullity
    # on the identified coefficient range, not the penalty rank. The size is
    # the declared contract's, not the row count.
    size = dispersion_likelihood_size(sample_weight, weight_semantics=weight_semantics)
    return float(max(penalized_deviance / max(size - M_p, 1.0), 1e-10))


def profiled_likelihood_scale(
    model,
    *,
    y,
    sample_weight,
    lambdas,
    reml_penalties,
    pirls_result,
    hessian_rank: int | None = None,
) -> tuple[float | None, str]:
    """The likelihood scale a REML route publishes beside Pearson's, and its method.

    Gaussian and Gamma: their Wood (2011) Eq. 4 profile (``compute_profiled_phi``).
    Tweedie: the same profile of its exact likelihood at the penalized deviance and
    penalty nullity. Other estimated-scale families: the deviance form. None where the
    profile has no interior optimum; ``publish_scales`` then stands Pearson in and says so.
    ``hessian_rank`` overrides ``pirls_result``'s certified rank, for a result that no
    longer carries one (a coefficient revision clears it).
    """
    from superglm.solvers.dispersion import KNOWN, profile_likelihood_scale

    distribution = model._distribution
    if scale_is_known(distribution):
        return 1.0, KNOWN
    if isinstance(distribution, Tweedie):
        penalized_deviance, nullity = _penalized_deviance_and_nullity(
            model, pirls_result, lambdas, reml_penalties, hessian_rank
        )
        phi = profile_likelihood_scale(
            distribution,
            y,
            sample_weight,
            weight_semantics=model_weight_semantics(model),
            deviance=penalized_deviance,
            nullity=nullity,
        )
        return phi, REML_PROFILE
    try:
        phi = compute_profiled_phi(
            model,
            y=y,
            sample_weight=sample_weight,
            lambdas=lambdas,
            reml_penalties=reml_penalties,
            pirls_result=pirls_result,
            hessian_rank=hessian_rank,
        )
    except ValueError:
        return None, REML_PROFILE
    return phi, REML_PROFILE if isinstance(distribution, Gaussian | Gamma) else DEVIANCE_FORM


def variance_component_scale(model, component=None):
    """The scale a penalty component's variance pairs with lambda, as a ``likelihood_scale`` view.

    It is the REML profile lambda was selected against (mgcv's ``gam.vcomp`` pairs
    ``sp`` with ``reml.scale``), which every REML route publishes as ``phi_likelihood``.
    ``estimate_p(fit_mode="reml")`` publishes the ML ``phi_hat`` there for its densities
    and keeps its REML profile as ``variance_component_phi``.
    Uses Pearson's dispersion ``phi`` when ``component`` has a fixed smoothing
    parameter (``LambdaPolicy.fixed``) or belongs to a term without a
    between-level spread (ordinary smooths, tensor surfaces or ridge). This is
    the single authority for dispersion pairing; pass ``component=None`` for
    the REML profile scale of the search itself. Under ``cluster=``, a component whose
    lambda was chosen with a noise factor pairs with Pearson's dispersion times that factor,
    as its search does.
    """
    shared = getattr(model, "_shared_noise", None)
    times = None if component is None or shared is None else shared.priors.get(component.name)
    scale = _paired_scale(model, component, pearson=times is not None)
    return scale if times is None else scale.times(times)


def _paired_scale(model, component, *, pearson: bool = False):
    """Return ``variance_component_scale`` before multiplying by a ``cluster=`` noise factor."""
    from types import SimpleNamespace

    from superglm.solvers.dispersion import REML_PROFILE, scale_fields

    solver = model._solver_pirls_result()
    if component is not None:
        feature = model._groups[component.group_index].feature_name
        term = model._specs.get(feature) or model._interaction_specs.get(feature)
        if pearson or _is_stated(component) or not getattr(term, "requires_reml", False):
            unit = {name: getattr(solver, name, None) for name in ("phi", "solver_phi")}
            exponent = getattr(solver, "weight_exponent", 0)
            return likelihood_scale(SimpleNamespace(**unit, weight_exponent=exponent))
    phi = getattr(getattr(model, "_reml_result", None), "variance_component_phi", None)
    if phi is None:
        return likelihood_scale(solver)
    fields = scale_fields(
        solver, distribution=model._distribution, likelihood_phi=phi, likelihood_method=REML_PROFILE
    )
    return likelihood_scale(
        SimpleNamespace(phi=solver.phi, weight_exponent=solver.weight_exponent, **fields)
    )


def _is_stated(component) -> bool:
    """Return whether ``component`` carries a fixed smoothing parameter."""
    policy = component.lambda_policy
    return policy is not None and policy.mode == "fixed"


def has_group_spread(model) -> bool:
    """Return whether ``model`` includes a random effect or factor smooth with a between-level spread."""
    terms = [*model._specs.values(), *(getattr(model, "_interaction_specs", None) or {}).values()]
    return any(getattr(term, "requires_reml", False) for term in terms)


def warn_overstated_spread(model, name, components, credibility=None) -> None:
    """Warn when row noise is far above the likelihood dispersion REML used for a group spread.

    Compares ``FitStats.row_noise`` against the likelihood dispersion REML used
    for the spread. For a random effect (``credibility`` supplied), ``own`` is
    the part of the printed variance between levels that is not noise, times the
    sum of squared credibilities; warns when expected out-of-sample effects fall
    below half of the fitted ones (below half, the fit predicts better without
    the term). For a ``FactorSmooth(basis="fs")`` (``credibility is None``),
    checks only whether row noise exceeds twice the likelihood dispersion and
    makes no claim about new rows. Silent for fixed smoothing parameters, for
    terms whose smoothing used cluster-measured noise, and for models saved
    before ``FitStats.row_noise`` was recorded.
    """
    noise = getattr(getattr(model, "_fit_stats", None), "row_noise", None)
    estimated = [component for component in components if not _is_stated(component)]
    if noise is None or not estimated:
        return
    shared = getattr(model, "_shared_noise", None)
    if shared is not None and estimated[0].name in shared.priors:
        return  # REML's dispersion was already scaled by the noise measured on this term.
    times = noise / float(variance_component_scale(model, estimated[0]).phi)
    told = times > 2.0
    if credibility is not None:
        z = credibility[credibility < 1.0]
        square = z @ z
        own = square - (times - 1.0) * (z @ (1.0 - z))
        # 1.25 guards against sampling noise in ``times`` when the distribution holds.
        told = times > 1.25 and own * (z @ (z / (1.0 - z))) < (times * square - own) * square
    if told:
        # Curves check row noise only, so their warning makes no claim about new rows.
        shown = (
            "The spread between levels and their credibility are overstated."
            if credibility is None
            else "The spread between levels and their credibility are overstated, and new rows are "
            "expected to show less than half of a fitted effect."
        )
        warn_caller(
            f"{name!r}: the rows vary {times:.1f} times as much as the fitted distribution allows. "
            f"{shown} Cap the largest responses, use broader levels, or leave the term out."
        )


def variance_component(scale, lambda_value: float, exponent: int = 0) -> float:
    """Return the prior variance ``phi / lambda_value`` under ``scale``, or ``inf`` at ``0``.

    ``exponent`` is the solver's ``weight_exponent`` used to lift smoothing penalties into
    the objective unit.
    """
    from superglm._weight_units import physical_variance

    if lambda_value == 0.0:
        return float("inf")
    if exponent:
        return float(physical_variance(1.0 / scale_penalties(lambda_value, exponent), scale))
    return float(scale.phi) / float(lambda_value)


#: How a constrained refit can end where its warm start left it.
_STALLS = ("mean_space_boundary", "constraint_infeasible", "constraint_kkt_incomplete")


def maybe_qp_passthrough_refit(
    model,
    *,
    qp_passthrough: bool,
    qp_saved_state,
    y,
    sample_weight,
    offset_arr,
    lambdas,
    pirls_result,
    max_pirls_iter,
    pirls_tol,
    reml_penalties,
    direct_solve: str,
    trace_run: TraceRun | None = None,
    released: bool = False,
):
    """Run the constrained post-REML refit for QP passthrough flows when needed.

    A model with change points is searched from it. NEON: ``released`` says that the rules, now
    back on the groups, stop a direction the search ran off along: its end is no place to start.
    """
    if not qp_passthrough:
        return pirls_result

    refit = partial(
        fit_irls_direct,
        X=model._dm,
        y=y,
        weights=sample_weight,
        family=model._distribution,
        link=model._link,
        groups=model._groups,
        lambda2=lambdas,
        offset=offset_arr,
        max_iter=max_pirls_iter,
        tol=pirls_tol,
        convergence="deviance",
        direct_solve=direct_solve,
        reml_penalties=reml_penalties,
        trace_run=trace_run,
        trace_purpose="reml_qp_final",
        separation="record",
        weight_semantics=model_weight_semantics(model),
        _published=True,
    )
    start: dict[str, Any] = {}
    if not released:
        start = dict(beta_init=pirls_result.beta, intercept_init=float(pirls_result.intercept))
    try:
        qp_output = refit(**start)
    except NullSpaceDescentError:
        # ``pirls_result`` ran unconstrained, so an unbounded direction can drift to
        # vanishing working weights and lose curvature at the warm start; a cold start
        # restores positive working weights for the constrained refit.
        start, qp_output = {}, refit()
    stop = qp_output[0].termination_reason
    if start and stop in _STALLS:
        # Near probability 1 the Fisher working weight mu / (1 - mu) can pin the
        # warm start on the boundary even when a fit-time rule moves the maximum
        # inside; keep a cold refit if it converges with no worse penalised deviance.
        # NEON: Far outside the rules no step from the warm start may be taken at all.
        cold = refit()
        warm_merit, cold_merit = (
            end.deviance
            + total_penalty_quadratic(end.beta, lambdas, reml_penalties, model._dm.group_matrices)
            for end in (qp_output[0], cold[0])
        )
        better = cold[0].converged and cold_merit <= warm_merit
        if stop == "constraint_infeasible" or better:
            qp_output = cold
    return change_point_ops.search(
        model,
        qp_output[0],
        y,
        sample_weight,
        offset_arr,
        lambda2=lambdas,
        tol=pirls_tol,
        reml_penalties=reml_penalties,
        theta_open=True,
        max_iter=max_pirls_iter,
        direct_solve=direct_solve,
        trace_run=trace_run,
        trace_purpose="reml_qp_final",
    )


def _interaction_rule_changes(model, change, sample_weight) -> dict[str, float]:
    """How far each interaction's own rules moved it over the training rows, less its mean.

    ``change`` is that of the coefficients, from the fit without the rules.
    """
    changes = {}
    for name, ispec in model._interaction_specs.items():
        if rules_of(ispec):
            own = np.zeros_like(change)
            for group in model._groups:
                if group.feature_name == name:
                    own[group.sl] = change[group.sl]
            effect = model._dm.matvec(own)
            effect -= np.average(effect, weights=sample_weight)
            changes[name] = float(np.max(np.abs(effect)))
    return changes


def nb_half_leverage(
    model, y, sample_weight, offset_arr, result, geometry, working: Any = None
) -> float:
    """Return ``NBProfileResult._half_leverage`` at a fitted NB2 mean.

    Computes ``d(log|H| / 2) / dtheta`` divided by ``determinant_slope`` from
    the observed ``geometry`` used by the REML criterion. When ``geometry`` is
    ``None`` (Fisher-curvature REML fits such as shape-constrained or binned
    fits, and the initial size search), uses Fisher working weights and the
    direct solver's ``working`` dict (``cache_out`` plus ``"factor"``).
    """
    from superglm.profiling.nb import determinant_slope, size_row_derivatives
    from superglm.reml.w_derivatives import compute_dW_deta, half_log_det_derivative

    link = model._link
    if geometry is not None:
        eta, mu, weights = geometry.eta, geometry.mu, geometry.weights
        factor, mean_x, sum_w = geometry.hessian_inverse, geometry.mean_x, geometry.sum_w
        weight_slope, curvature = geometry.weight_derivative, link.deriv2_inverse(eta)
    else:
        from superglm._family_link import working_mean
        from superglm.solvers.irls_state import working_eta

        eta = linear_predictor(model._dm, result, offset_arr)
        eta = working_eta(model._distribution, link, eta, sample_weight)
        mu, weights = working_mean(model._distribution, link, eta), sample_weight
        factor, curvature = working["factor"], None
        mean_x, sum_w = working["mean_x"], working["sum_W"]
        weight_slope: Any = compute_dW_deta(link, model._distribution, mu, eta, sample_weight)
    theta = float(model._distribution.theta)
    slope = link.deriv_inverse(eta)
    moved = size_row_derivatives(y, mu, sample_weight, theta, slope, curvature)
    pull = half_log_det_derivative(
        model._dm, as_hessian_factor(factor), mean_x, sum_w, weights, weight_slope, *moved
    )
    return pull / determinant_slope(mu, sample_weight, theta)


def _disclose_thin_levels(profile: dict, factor) -> None:
    """Name the ``sz`` levels too thin to identify their polynomial deviation.

    A level with fewer than ``m`` distinct weighted ``x`` values (the penalty's
    null space) beside the required global Spline makes an exact alias of the
    main effect's polynomial with that level's deviation, and a level with no
    weight lets the others' constants reproduce the intercept.  The balance
    tree keeps the level and truncates the alias;
    ``profile["structured_thin_levels"]`` and one ``UserWarning`` name it.
    """
    levels = tuple(getattr(factor, "thin_levels", ()) or ())
    if not levels:
        return
    profile["structured_thin_levels"] = levels
    names = ", ".join(str(level) for level in levels)
    warnings.warn(
        f"FactorSmooth term {factor.dominant_group_name!r} (basis='sz') has levels with too few "
        "distinct values of its smooth column in positive-weight rows (fewer than m, 2 by "
        f"default) to fit a curve of their own, or no weight: {names}. The fit keeps those "
        "levels, so some raw coefficients of this term and its main effect — possibly all of "
        "them — cannot be separated and carry no standard error. The reported main curve in "
        "relativities(), term_inference() and summary() still keeps its standard errors where "
        "the data determine its shape; use summary()['intercept'], not result.intercept, as the "
        "base that goes with those curves.",
        UserWarning,
        stacklevel=4,
    )


def _disclose_weak_identification(
    model,
    *,
    profile: dict,
    identified: IdentifiedLaplace,
    result,
    factor,
    y,
    sample_weight,
    offset_arr,
    lambdas,
    reml_penalties,
    at_mode: bool,
    held_columns=(),
    held_sets=(),
    smoothing_note: str | None = None,
    dense_geometry: tuple | None = None,
) -> None:
    """Publish every weakly identified slope of a finished REML fit.

    Records final-mode, Laplace-excluded and border-flagged slopes in
    ``profile["reml_weakly_identified"]`` and ``model.diagnostics()`` under one
    ``WeakIdentificationWarning``.  Near-cut slopes (``near_cut_slopes``,
    ``dense_near_cut_slopes``) join ``profile["reml_near_cut_slopes"]`` outside the
    standard-error rule.  Structured dropped near copies (``_near_copies``) join
    ``diagnostics()``, warn separately and are recorded in
    ``profile["reml_near_copies"]``, which blanks their standard errors.  An NB2
    theta alternation holds these warnings and ``smoothing_note`` for its final fit.
    """
    flagged: set[int] = set(held_columns)
    if at_mode:
        flagged.update(
            int(index)
            for index in final_mode_weak_slopes(
                dm=model._dm,
                distribution=model._distribution,
                link=model._link,
                sample_weight=sample_weight,
                offset_arr=offset_arr,
                result=result,
                lambdas=lambdas,
                penalties=reml_penalties,
            )
        )
    flagged.update(int(index) for index in identified.weak)
    # A factor that tells the columns a weak direction names from those it
    # moves (an sz balance tree) discloses the named ones; the certificate
    # left every moved column ungated, so its own flags count beyond those.
    moved = {int(index) for index in getattr(factor, "weakly_identified_slopes", ()) or ()}
    named = getattr(factor, "weakly_identified_named_slopes", None)
    flagged.update(moved if named is None else (int(index) for index in named))
    _disclose_thin_levels(profile, factor)
    flagged.update(
        int(index)
        for index in profile.get("reml_terminal_weakly_identified", ()) or ()
        if int(index) not in moved
    )
    indices = tuple(sorted(flagged))
    specs = {**model._specs, **model._interaction_specs}
    profile["reml_weakly_identified"] = indices
    profile["reml_weakly_identified_labels"] = coefficient_labels(model._groups, indices, specs)
    # everything the Laplace term leaves out, each index paired with its
    # label: the weakly identified slopes, then the separated unpenalized
    # sets (``reml.identified.separated_directions``) by their pivots
    profile["reml_laplace_excluded"] = identified.disclosed
    profile["reml_laplace_separated"] = tuple(int(index) for index in identified.separated_pivots)
    profile["reml_laplace_separated_labels"] = separated_set_labels(
        model._groups, identified.separated_sets, specs
    )
    profile["reml_laplace_excluded_labels"] = (
        coefficient_labels(model._groups, tuple(int(index) for index in identified.weak), specs)
        + profile["reml_laplace_separated_labels"]
    )
    # The warning leaves out coefficients of a separated level or cell: the fit's
    # separation disclosure names them, unless ``separation="ignore"`` turned it off.
    named = separated_columns(model, y, sample_weight) | set(held_columns)
    sets = [
        described
        for pivot, described in zip(
            identified.separated_pivots, identified.separated_sets, strict=True
        )
        if int(pivot) not in named
    ]
    separated_labels = separated_set_labels(model._groups, sets, specs)
    excluded_labels = (
        coefficient_labels(
            model._groups, [int(i) for i in identified.weak if int(i) not in named], specs
        )
        + separated_labels
    )
    # a separated set the Laplace term leaves out is explained in plain words,
    # beside any weakly identified coefficient or alone (a reference level
    # without events has no coefficient of its own)
    separated = (
        f" Every response on the rows of {', '.join(separated_labels)} is 0, or every one "
        "is 1, so the model has no finite estimate for them. They stay in the model, their "
        "fitted means approach that limit, and they are left out of smoothing-parameter "
        "selection."
        if separated_labels
        else ""
    )
    # Sets held by the REML level hold (``REMLLevelHold.held_sets``) for the separation notice.
    profile["reml_held_separated_labels"] = tuple(held_sets)

    def disclose(stacklevel: int) -> None:
        # The kept side is read on the fit the caller receives alone: a discarded fit (a
        # power-search candidate, a drop1 comparison) and a fold cross_validate scores and
        # drops (``_scored_only``) have no reader for it.
        unread = getattr(model, "_discarded_fit", False) or getattr(model, "_scored_only", False)
        copies = set() if unread else _near_copies(model, named, lambdas, reml_penalties)
        near_cut = (
            set()
            if unread
            else {*map(int, _near_cut_slopes(factor, dense_geometry)), *copies} - flagged
        )
        shown = tuple(sorted(flagged | near_cut))
        if near_cut:
            profile["reml_near_cut_slopes"] = tuple(sorted(near_cut))
            profile["reml_weakly_identified_labels"] = coefficient_labels(
                model._groups, shown, specs
            )
        if copies:
            profile["reml_near_copies"] = tuple(sorted(copies))
            warnings.warn(
                "These columns repeat one another too closely for the fit to separate them: "
                f"{', '.join(coefficient_labels(model._groups, sorted(copies), specs))}. "
                "The fit kept their shared effect and dropped the small difference between "
                "them, so they have no separate standard errors. "
                "If that difference matters, replace one column with it directly (for example, "
                "with the difference between two nearly equal columns, or with one minus a "
                "multiple of another).",
                WeakIdentificationWarning,
                stacklevel=stacklevel + 1,
            )
        rest = [i for i in shown if i not in named | copies]
        labels = coefficient_labels(model._groups, rest, specs)
        if labels:
            left_out = (
                f" Left out of smoothing-parameter selection: {', '.join(excluded_labels)}."
                if excluded_labels
                else " None of them is left out of smoothing-parameter selection."
            )
            warnings.warn(
                "These coefficients carry information only at the noise level of the data "
                "(a factor level or column with little or no weight, observations or "
                "information, or columns that repeat one another to within rounding): "
                f"{', '.join(labels)}. They stay in the model, and their "
                f"estimates and standard errors carry little information.{left_out}{separated}",
                WeakIdentificationWarning,
                stacklevel=stacklevel + 1,
            )
        elif separated:
            warnings.warn(separated.strip(), WeakIdentificationWarning, stacklevel=stacklevel + 1)
        if smoothing_note is not None and not unread:
            # At the user's call, which sits at a different depth on each route.
            warn_caller(smoothing_note, SmoothingIdentificationWarning)

    # A refit of an NB2 theta alternation may be superseded by the next one, so each holds
    # its disclosure in place of the last and the alternation makes the one it publishes
    # (``disclose_held_weak_identification``).
    if getattr(model, "_nb_theta_search", False):
        model._held_weak_identification = disclose
    else:
        disclose(4)


def _near_copies(model, separated: set[int], lambdas, penalties) -> set[int]:
    """Return border slopes of near-copy columns dropped by a structured factor.

    Evaluates each dropped null direction's penalised curvature ``d'(X'WX + S)d``
    on the weighted centred rows (penalties in solver weight units) relative to
    its columns' own norms.  Directions clearing the dense Gram rank cutoff plus
    column rounding are not exact copies, and name every non-separated border
    slope to which they would contribute over half its variance (Belsley, Kuh &
    Welsch 1980).
    """
    state = model._linear_system_state
    if state is None or not state.profiled_factor.rank_truncated:
        return set()
    from superglm.model.state_ops import _solver_space_working_weights

    factor, raw = state.profiled_factor, state.centered_data_operator.raw
    null, border = factor.null_directions(), np.asarray(raw.small_indices)
    size = np.sqrt(compact_operator_diagonal(raw))[:, None]
    null = null[:, np.any(size * null, axis=0)]
    null = null / np.max(size * np.abs(null), axis=0)
    own = size * null
    carriers = border[np.any(np.abs(own[border]) > SHARED_RANK_POLICY.factor_rcond, axis=1)]
    if len({*carriers.tolist()} - separated) < 2:
        return set()
    weights, matvec, rest = _solver_space_working_weights(model), model._dm.matvec, null.copy()
    rest[carriers] = 0.0
    columns = np.column_stack([matvec(np.eye(1, len(null), j)[0]) for j in carriers])
    # Shift by a weighted row first so a large column origin cancels before centring.
    columns -= columns[np.flatnonzero(weights)[0]]
    columns -= np.average(columns, axis=0, weights=weights)
    rows = columns @ null[carriers] + np.column_stack([matvec(d) for d in rest.T])
    rows -= np.average(rows, axis=0, weights=weights)
    lambdas = scale_penalties(lambdas, model._solver_result.weight_exponent)
    held = [total_penalty_matvec(d, lambdas, penalties, model._dm.group_matrices) for d in null.T]
    spread = np.sqrt(weights @ columns**2)
    own[carriers] = np.where(spread > 0.0, spread, size[carriers, 0])[:, None] * null[carriers]
    _, norms, turn = scipy.linalg.svd(own, full_matrices=False)
    live = norms > SHARED_RANK_POLICY.factor_rcond * norms[0]
    turn = (turn[live] / norms[live, None]).T
    whole = rows.T @ (weights[:, None] * rows) + np.array(held) @ null
    curvature, vectors = scipy.linalg.eigh(turn.T @ whole @ turn)
    scaled, unit = size * (null @ turn @ vectors), np.finfo(np.float64).eps / 2
    cut = SHARED_RANK_POLICY.gram_rcond * max(1.0, curvature[-1])
    kept = curvature > cut + np.sum((unit * scaled) ** 2, axis=0)
    share = np.sum(scaled[border][:, kept] ** 2 / curvature[kept], axis=1)
    held = size[border, 0] ** 2 * factor.selected_inverse_diagonal(border)
    named = {*border[share > held].tolist()} - separated
    return named if len(named) > 1 else set()


def _near_cut_slopes(factor, dense_geometry: tuple | None) -> tuple[int, ...]:
    """A structured factor's ``near_cut_slopes``, else a dense fit's (``dense_near_cut_slopes``)."""
    slopes = getattr(factor, "near_cut_slopes", None)
    if slopes is not None:
        return slopes
    return () if dense_geometry is None else dense_near_cut_slopes(*dense_geometry)


def _dense_geometry(model, factor, cache: dict, result, identified) -> tuple | None:
    """``dense_near_cut_slopes``'s arguments for a dense terminal refit, else ``None``."""
    width = int(model._dm.p)
    hessian = cache.get("centered_hessian")
    rank = result.reml_hessian_rank
    if (
        not isinstance(factor, np.ndarray)
        or not isinstance(hessian, np.ndarray)
        or rank is None
        or factor.shape != (width, width)
        or hessian.shape != (width, width)
    ):
        return None
    rows, leaf = int(cache["n_rows"]), nested_leaf_rows(model._dm)
    generators = structural_generators(model._dm)
    return dense_hessian(cache), factor, int(rank), rows, leaf, generators, identified


def smoothing_identification(
    model, *, estimated_names, likelihood_size: float
) -> dict[str, object] | None:
    """The record of a fit whose data may not determine its smoothing, else None.

    Such a fit estimates at least one smoothing parameter and has at least as many
    coefficients, intercept included, as its ``N`` likelihood units (``N`` the rows
    carrying weight or the frequency weights' sum, compared unrounded): the Laplace
    approximation is outside its regime, and the criterion can have several near-equal
    minima. A fit whose smoothing is all fixed searches nothing, so it is not one. The
    record holds the counts and the ``SmoothingIdentificationWarning`` message.
    """
    width = int(model._dm.p)
    if not estimated_names or width + 1 < likelihood_size:
        return None
    return {
        "coefficients": width + 1,
        "observations": float(likelihood_size),
        "note": smoothing_identification_note(width + 1, likelihood_size),
    }


def disclose_held_weak_identification(model) -> None:
    """Make the disclosure an NB2 theta alternation held for the fit it publishes.

    Called once the alternation keeps its last refit, before that fit is published; a
    refit drops the held disclosure of the fit it replaces
    (``fit_ops._clear_fit_inference_caches``).
    """
    held = model.__dict__.pop("_held_weak_identification", None)
    if held is not None:
        held(2)


def finalize_reml_fit(
    model,
    *,
    best,
    reml_groups,
    reml_penalties,
    y,
    sample_weight,
    offset,
    offset_arr,
    max_pirls_iter,
    pirls_tol,
    qp_passthrough: bool,
    qp_saved_state,
    profile: dict,
    total_start: float,
    compute_fit_stats,
    trace_run: TraceRun | None = None,
    durable_retain_fit_state: bool | None = None,
    level_hold=None,
    estimated_names=(),
):
    """Finalise model state after a successful REML optimisation run.

    ``sample_weight`` carries every row's original weight; when ``level_hold`` is active,
    the refit and REML criterion use ``level_hold.weights`` (zero on excluded rows).
    """
    given_weight = sample_weight
    if level_hold is not None:
        sample_weight = level_hold.weights
    model._result = best.pirls_result
    model._reml_lambdas = best.lambdas

    model._reml_penalties = reml_penalties
    model._reml_result = best
    lambdas = best.lambdas
    # Reuse the optimizer's filled Tweedie saturated-density cache, so the
    # terminal evaluations do not re-solve a (Dp, Mp) the search already solved.
    terminal_rows = getattr(best, "tweedie_scale_data", None)
    terminal_scale_profile = None if terminal_rows is None else TweedieScaleProfile(terminal_rows)
    n_reml_iter = best.n_reml_iter
    converged = best.converged

    solver_result = best.pirls_result
    # The terminal refit takes the backend the optimizer did: one decision
    # from the model's terms (``resolve_structured_backend``), never switched.
    direct_solve = model._direct_solve
    final_xtwx = None
    final_factor = None
    final_cache: dict = {}
    # Whether the terminal refit met the mode certificate (None: a route the
    # certificate does not judge -- constrained, QP passthrough).
    terminal_certified: bool | None = None
    terminal_curvature = best.curvature_source
    if terminal_curvature is None:
        terminal_curvature = (
            "fisher"
            if model._discrete
            else classify_reml_curvature(model._distribution, model._link)
        )
    best.curvature_source = terminal_curvature
    # The Laplace approximation's identified part (``reml.identified``): the
    # terminal objective leaves out the slopes the optimizer did. ``disclosed``
    # is the record disclosed, which on the QP passthrough differs from it.
    identified = IdentifiedLaplace()
    disclosed = identified
    old_gms = model._dm.group_matrices
    model._dm = rebuild_dm_with_lambdas(model, lambdas, given_weight)  # Original build weights.
    reml_penalties, _, _ = build_penalty_context(
        model._dm.group_matrices,
        reml_groups,
        _reuse_raw_from=reml_penalties,
    )
    model._reml_penalties = reml_penalties
    if getattr(best, "reml_penalties", None) is not None:
        # The carrier must not keep obsolete optimizer owners and their
        # weighted evaluations alive alongside the terminal context.
        best.reml_penalties = reml_penalties

    beta_init = _map_beta_between_bases(
        solver_result.beta,
        old_gms,
        model._dm.group_matrices,
        model._groups,
    )
    disclosed = IdentifiedLaplace.for_design(
        model._dm,
        sample_weight,
        reml_penalties,
        y=y,
        distribution=model._distribution,
        link=model._link,
    )
    if not qp_passthrough:
        identified = disclosed
    observed_terminal = terminal_curvature == "observed" and not qp_passthrough
    # Every unconstrained terminal refit stops on the certificate's centred
    # score over the identified coefficients at ``MODE_CERTIFICATION_BAR``: an
    # objective change is blind to a coefficient with a small share of the
    # likelihood whose log-curvature still enters log|H|. A refit short of the
    # bar is published as not converged, never refused. A linearly constrained
    # mode is certified by its QP/KKT state and keeps the objective stop.
    shaped = any(getattr(group, "constraints", None) is not None for group in model._groups)
    certified_terminal = observed_terminal or (not qp_passthrough and not shaped)
    final_tolerance = min(pirls_tol, 1e-10) if certified_terminal else pirls_tol
    terminal_bar = mode_certification_bar(profile.get("reml_tol_resolved"))
    # Rank metadata is read only by retained-fit inference: a discarded
    # power-search candidate and a QP passthrough skip it, an NB2 auto-theta
    # refit defers it to the published refit, and other shaped fits keep it.
    discard_rank_info = qp_passthrough or (
        not shaped and bool(getattr(model, "_discard_rank_info", False))
    )
    deferred_rank_info: list | None = (
        []
        if not (shaped or discard_rank_info) and bool(getattr(model, "_defer_rank_info", False))
        else None
    )
    final_output = fit_irls_direct(
        X=model._dm,
        y=y,
        weights=sample_weight,
        family=model._distribution,
        link=model._link,
        groups=model._groups,
        lambda2=lambdas,
        offset=offset_arr,
        beta_init=beta_init,
        intercept_init=float(best.pirls_result.intercept),
        # the optimizer's centred state, read in the rebuilt basis as beta_init is
        _centred_init=_map_centred_state_between_bases(
            centred_warm_start(best.pirls_result),
            solver_result.beta,
            old_gms,
            model._dm.group_matrices,
            model._groups,
        ),
        max_iter=max_pirls_iter,
        tol=final_tolerance,
        convergence="mode_score" if certified_terminal else "deviance",
        return_xtwx=True,
        cache_out=final_cache,
        direct_solve=direct_solve,
        reml_penalties=reml_penalties,
        trace_run=trace_run,
        trace_purpose="reml_final",
        separation="record",
        weight_semantics=model_weight_semantics(model),
        _published=True,
        _clip_rows=clip_rows_after(best.pirls_result),
        _laplace_excluded=tuple(int(index) for index in identified.weak),
        _mode_bar=terminal_bar,
        compute_rank_info=not discard_rank_info and deferred_rank_info is None,
        _defer_rank_info=deferred_rank_info,
    )
    if len(final_output) != 3:  # pragma: no cover - return_xtwx contract
        raise RuntimeError("terminal direct REML refit omitted its working Gram")
    solver_result, final_factor, final_xtwx = final_output
    if deferred_rank_info:
        model._deferred_rank_info = deferred_rank_info[0]
    if certified_terminal:
        terminal_certified = bool(solver_result.converged)

    sizing = bool(getattr(model, "_nb_theta_search", False))
    if sizing and not observed_terminal:
        working = {**final_cache, "factor": final_factor}
        model._nb_half_leverage = nb_half_leverage(
            model, y, sample_weight, offset_arr, solver_result, None, working
        )
    searched = level_hold
    if qp_passthrough and level_hold is None:
        restore_qp_group_state(model, qp_saved_state)
    elif qp_passthrough:
        refit = reml_penalties, qp_saved_state
        level_hold, solver_result = level_hold.under_rules(model, solver_result, *refit)
        sample_weight = given_weight if level_hold is None else level_hold.weights
        offset_arr = np.zeros(len(y)) if offset is None else offset
        offset_arr = offset_arr if level_hold is None else level_hold.offset
    final_pirls = maybe_qp_passthrough_refit(
        model,
        qp_passthrough=qp_passthrough,
        qp_saved_state=qp_saved_state,
        y=y,
        sample_weight=sample_weight,
        offset_arr=offset_arr,
        lambdas=lambdas,
        pirls_result=solver_result,
        max_pirls_iter=max_pirls_iter,
        pirls_tol=pirls_tol,
        reml_penalties=reml_penalties,
        direct_solve=direct_solve,
        trace_run=trace_run,
        released=level_hold is not searched,
    )
    # Typed so a power search scores an infeasible terminal QP mode as this
    # point's infeasibility, not a crash. A feasible mode short of its KKT
    # certificate is published as not converged, its stop named in
    # ``terminal_refit_termination``.
    if final_pirls.termination_reason == "constraint_infeasible":
        raise ObservedModeNotConvergedError(
            "terminal constrained REML refit ended at an infeasible coefficient mode"
        )
    moved = final_pirls.beta - solver_result.beta
    if qp_passthrough and (changes := _interaction_rule_changes(model, moved, sample_weight)):
        profile["interaction_rule_changes"] = changes
    structured_terminal = not qp_passthrough and isinstance(
        final_factor,
        (
            ProfiledFactorSmoothLeafFactor,
            ProfiledSumToZeroTreeFactor,
            ProfiledNestedSchurFactor,
        ),
    )
    # Profiled-family publication may retain rows transiently so it can
    # synchronize phi and fit statistics after this refit. Compact reporting
    # must still follow the durable public retention contract.
    reporting_state = _build_reml_reporting_support_state(
        model,
        result=final_pirls,
        y=y,
        sample_weight=given_weight,
        offset_arr=offset_arr,
        durable_retain_fit_state=durable_retain_fit_state,
        force=structured_terminal,
        information_by_group_index=_structured_information_by_group(final_cache),
    )
    structured_linear_state = (
        _build_structured_linear_system_state(
            factor=final_factor,
            data_operator=final_xtwx,
            cache=final_cache,
            support_totals=({} if reporting_state is None else reporting_state.support_totals),
        )
        if not qp_passthrough
        else None
    )

    terminal_evaluation: REMLObjectiveEvaluation | None = None
    terminal_tensor_pair_evaluations = None
    if model._discrete:
        tensor_pair_summaries = build_tensor_pair_logdet_summaries(
            model._dm.group_matrices,
            reml_penalties,
        )
        terminal_tensor_pair_evaluations = evaluate_tensor_pair_logdet_summaries(
            tensor_pair_summaries,
            lambdas,
        )
    if qp_passthrough:
        # Lambda was selected on the unconstrained surrogate, but the published
        # state is the constrained Fisher/QP refit, so its terminal evaluation
        # is recomputed as one coherent whole.
        terminal_curvature = "fisher"
        best.curvature_source = terminal_curvature
        if final_pirls.log_det_H is None or final_pirls.reml_hessian_rank is None:
            raise RuntimeError("terminal QP REML refit omitted its Fisher geometry")
        S_final = build_penalty_matrix(
            model._dm.group_matrices,
            model._groups,
            lambdas,
            model._dm.p,
            reml_penalties=reml_penalties,
        )
        terminal_value = reml_laml_objective(
            model._dm,
            model._distribution,
            model._link,
            model._groups,
            y,
            final_pirls,
            lambdas,
            sample_weight,
            offset_arr,
            log_det_H=final_pirls.log_det_H,
            hessian_rank=final_pirls.reml_hessian_rank,
            S_override=S_final,
            reml_penalties=reml_penalties,
            tensor_pair_evaluations=terminal_tensor_pair_evaluations,
            scale_profile=terminal_scale_profile,
            weight_semantics=model_weight_semantics(model),
            return_evaluation=True,
        )
        if not isinstance(terminal_value, REMLObjectiveEvaluation):  # pragma: no cover
            raise RuntimeError("terminal QP REML evaluation omitted its scale state")
        terminal_evaluation = terminal_value
        best.objective = terminal_evaluation.value
    if terminal_curvature == "observed" and not qp_passthrough:
        # A mode short of the certificate is published as not converged
        # (``terminal_certified``). So is one on the mean-space boundary, on
        # every link: the line search keeps every mean inside the space, so
        # the state is finite and its stop is disclosed. Typed: a structural
        # failure is one more point a power search scores infeasible.
        if not (
            final_pirls.converged
            or final_pirls.termination_reason == "mean_space_boundary"
            or stopped_on_iteration_budget(final_pirls)
        ):
            raise ObservedModeNotConvergedError(
                "terminal observed REML refit did not converge to a penalized coefficient mode",
                hint=mode_certification_hint(model._distribution),
            )
        S_final = (
            None
            if structured_linear_state is not None
            else build_penalty_matrix(
                model._dm.group_matrices,
                model._groups,
                lambdas,
                model._dm.p,
                reml_penalties=reml_penalties,
            )
        )
        structured_group_index, structured_chain = _structured_geometry_groups(
            structured_linear_state
        )
        geometry_start = _time.perf_counter()
        try:
            terminal_geometry = build_observed_reml_geometry(
                dm=model._dm,
                distribution=model._distribution,
                link=model._link,
                y=y,
                sample_weight=sample_weight,
                offset_arr=offset_arr,
                result=final_pirls,
                penalty=S_final,
                derivative_order=int(sizing),
                # the identified part rebuilds the structured factor returned here
                compute_inverse=bool(identified) or sizing,
                groups=model._groups,
                lambdas=lambdas,
                reml_penalties=reml_penalties,
                structured_group_index=structured_group_index,
                structured_chain_group_indices=structured_chain,
            )
        except ObservedGeometryInfeasibleError as exc:
            # A budget-exhausted iterate can carry observed information the
            # geometry refuses; retype that refusal so the power search and the
            # publication handlers score the point infeasible. The build's other
            # ValueErrors are caller-contract bugs and stay bare.
            raise ObservedModeNotConvergedError(
                f"terminal observed REML geometry refused the penalized coefficient mode: {exc}",
                hint=mode_certification_hint(model._distribution),
                infeasible_detail="terminal observed geometry refused the penalized mode",
            ) from exc
        profile["reml_terminal_observed_geometry_s"] = _time.perf_counter() - geometry_start
        objective_geometry = identified.geometry(terminal_geometry)
        if sizing:
            model._nb_half_leverage = nb_half_leverage(
                model, y, sample_weight, offset_arr, final_pirls, objective_geometry
            )
        try:
            mode_score = observed_penalized_mode_score(
                dm=model._dm,
                distribution=model._distribution,
                link=model._link,
                y=y,
                sample_weight=sample_weight,
                result=final_pirls,
                penalty=S_final,
                geometry=terminal_geometry,
                lambdas=lambdas if structured_linear_state is not None else None,
                reml_penalties=reml_penalties if structured_linear_state is not None else None,
                excluded=identified.weak,
                bar=terminal_bar,
            )
        except ObservedGeometryInfeasibleError as exc:
            # Retyped as the build's refusal is; argument-shape refusals stay bare.
            raise ObservedModeNotConvergedError(
                "terminal observed REML refit could not score its penalized "
                f"coefficient mode: {exc}",
                hint=mode_certification_hint(model._distribution),
                infeasible_detail="terminal observed mode score refused the penalized mode",
            ) from exc
        # The certificate is the terminal PIRLS's own stop residual
        # (``final_pirls.converged`` under ``convergence="mode_score"``); the
        # geometry's score here is published as a diagnostic, never gated.
        profile["reml_terminal_observed_mode_residual"] = mode_score.relative_max
        # Disclose a binding floor and every coefficient flagged weakly
        # identified and kept, which the certificate did not gate.
        profile["reml_terminal_mode_floor_binding"] = mode_score.floor_binding
        profile["reml_terminal_weakly_identified"] = mode_score.weakly_identified
        profile["reml_terminal_raw_mode_residual"] = mode_score.raw_relative_max
        final_pirls = replace(
            final_pirls,
            log_det_H=terminal_geometry.log_det_H,
            reml_hessian_rank=terminal_geometry.hessian_rank,
        )
        terminal_value = reml_laml_objective(
            model._dm,
            model._distribution,
            model._link,
            model._groups,
            y,
            final_pirls,
            lambdas,
            sample_weight,
            offset_arr,
            XtWX=final_xtwx,
            log_det_H=objective_geometry.log_det_H,
            hessian_rank=objective_geometry.hessian_rank,
            S_override=S_final,
            reml_penalties=reml_penalties,
            tensor_pair_evaluations=terminal_tensor_pair_evaluations,
            scale_profile=terminal_scale_profile,
            weight_semantics=model_weight_semantics(model),
            return_evaluation=True,
        )
        if not isinstance(terminal_value, REMLObjectiveEvaluation):  # pragma: no cover
            raise RuntimeError("terminal observed REML evaluation omitted its scale state")
        terminal_evaluation = terminal_value
        best.objective = terminal_evaluation.value

    if terminal_evaluation is None:
        # The final refit can move the coefficients at unchanged lambdas, so
        # evaluate LAML once more from the state that will be published.
        if final_xtwx is None:  # pragma: no cover - final direct-refit contract
            raise RuntimeError("terminal Fisher REML refit omitted its working Gram")
        if final_pirls.log_det_H is None or final_pirls.reml_hessian_rank is None:
            raise RuntimeError("terminal Fisher REML refit omitted its retained geometry")
        S_final = (
            None
            if structured_linear_state is not None
            else build_penalty_matrix(
                model._dm.group_matrices,
                model._groups,
                lambdas,
                model._dm.p,
                reml_penalties=reml_penalties,
            )
        )
        terminal_value = reml_laml_objective(
            model._dm,
            model._distribution,
            model._link,
            model._groups,
            y,
            final_pirls,
            lambdas,
            sample_weight,
            offset_arr,
            XtWX=final_xtwx,
            log_det_H=identified.log_det(
                final_factor, final_pirls.log_det_H, dense_hessian(final_cache)
            ),
            hessian_rank=identified.rank(
                final_pirls.reml_hessian_rank, final_factor, dense_hessian(final_cache)
            ),
            S_override=S_final,
            reml_penalties=reml_penalties,
            tensor_pair_evaluations=terminal_tensor_pair_evaluations,
            scale_profile=terminal_scale_profile,
            weight_semantics=model_weight_semantics(model),
            return_evaluation=True,
        )
        if not isinstance(terminal_value, REMLObjectiveEvaluation):  # pragma: no cover
            raise RuntimeError("terminal Fisher REML evaluation omitted its scale state")
        terminal_evaluation = terminal_value
        best.objective = terminal_evaluation.value
    # A log-link maximum on the mean-space boundary is constrained, not
    # stationary, so the Laplace criterion is undefined there; its evaluation
    # still supplies the scale state. A binomial/identity boundary state is a
    # feasible mode and keeps its score.
    if getattr(best, "termination_reason", None) == "mean_space_boundary" or (
        getattr(final_pirls, "termination_reason", None) == "mean_space_boundary"
        and pair_of(model._distribution, model._link).mean_space_violation is not None
    ):
        best.objective = None

    # Profile dispersion from the state actually returned. The deviance-form
    # branches divide by the declared contract's likelihood size: `sum(w)`
    # under "frequency", the positive-row count under "prior".
    published_likelihood_size = dispersion_likelihood_size(
        sample_weight,
        weight_semantics=model_weight_semantics(model),
    )
    # ``phi`` stays the final solve's Pearson estimate on the fitting design, which standard
    # errors read; the REML criterion's own profile is the likelihood scale densities and
    # variance components read (``publish_scales``).
    if terminal_evaluation is not None and terminal_evaluation.profiled_scale is not None:
        likelihood_phi = terminal_evaluation.profiled_scale.phi
        likelihood_method = REML_PROFILE
    elif (
        terminal_evaluation is not None
        and not isinstance(model._distribution, Tweedie)
        and not scale_is_known(model._distribution)
    ):
        penalty_nullity = float(terminal_evaluation.penalty_nullity or 0.0)
        likelihood_phi = max(
            float(terminal_evaluation.penalized_deviance)
            / max(published_likelihood_size - penalty_nullity, 1.0),
            1.0e-10,
        )
        likelihood_method = DEVIANCE_FORM
    else:
        likelihood_phi, likelihood_method = profiled_likelihood_scale(
            model,
            y=y,
            sample_weight=sample_weight,
            lambdas=lambdas,
            reml_penalties=reml_penalties,
            pirls_result=final_pirls,
        )

    if level_hold is not None:
        final_pirls = level_hold.lift(model, final_pirls)
        disclosed = IdentifiedLaplace.for_design(
            model._dm,
            given_weight,
            reml_penalties,
            y=y,
            distribution=model._distribution,
            link=model._link,
        )
    corrected = publish_scales(
        final_pirls,
        distribution=model._distribution,
        likelihood_phi=likelihood_phi,
        likelihood_method=likelihood_method,
    )
    model._result = model._solver_result = corrected
    model._reml_result.pirls_result = corrected
    # Under "error" a separated fit is refused before anything describes it.
    refuse_published_separation(model, corrected)
    size = observation_count(given_weight, weight_semantics=model_weight_semantics(model))
    smoothing_record = smoothing_identification(
        model, estimated_names=estimated_names, likelihood_size=size
    ) or thin_level_record(model, y, final_xtwx, estimated_names, size)
    if smoothing_record is not None:
        profile["reml_smoothing_identification"] = smoothing_record
    model._linear_system_state = structured_linear_state
    _disclose_weak_identification(
        model,
        profile=profile,
        identified=disclosed,
        result=corrected,
        factor=final_factor,
        y=y,
        sample_weight=given_weight,
        offset_arr=offset if level_hold is not None else offset_arr,
        lambdas=lambdas,
        reml_penalties=reml_penalties,
        at_mode=not qp_passthrough,
        # Exclude the healthy pivot column used to hold a separated base or joint set.
        held_columns=[
            int(pin)
            for held in getattr(level_hold, "findings", ())
            if held.terms or len(held.at) == 1
            for pin in held.pins
        ],
        held_sets=() if level_hold is None else level_hold.held_sets,
        smoothing_note=None if smoothing_record is None else smoothing_record["note"],
        dense_geometry=_dense_geometry(model, final_factor, final_cache, solver_result, disclosed),
    )
    model._reporting_support_state = reporting_state
    release_leaf_memo(getattr(model._dm, "_structured_layout_cache", None))
    release_lookup_plan(getattr(model._dm, "_structured_layout_cache", None))

    update_reml_r_inv(model, reml_groups, lambdas)

    # A terminal mode short of the certificate is published as not converged,
    # never refused; so is a route the certificate does not judge when its fit
    # stopped before its own convergence test.
    if terminal_certified is not None:
        profile["reml_terminal_mode_certified"] = terminal_certified
        profile["reml_terminal_mode_termination"] = solver_result.termination_reason
        unconverged_terminal = None if terminal_certified else solver_result
    else:
        unconverged_terminal = None if final_pirls.converged else final_pirls
    if unconverged_terminal is not None:
        converged = False
        best.converged = False
        # The disclosure names this stage, not the search's own stop.
        best.terminal_refit_termination = str(unconverged_terminal.termination_reason)
    profile["total_s"] = _time.perf_counter() - total_start
    profile["n_reml_iter"] = n_reml_iter
    profile["converged"] = converged
    model._reml_profile = profile

    from superglm._family_link import working_mean
    from superglm.solvers.irls_state import working_eta

    eta_unclipped = linear_predictor(model._dm, model._result, offset)
    eta = working_eta(model._distribution, model._link, eta_unclipped, given_weight)
    mu = working_mean(model._distribution, model._link, eta)

    model._fit_stats = compute_fit_stats(
        y,
        mu,
        given_weight,
        offset,
        model._distribution,
        model._link,
        likelihood_scale(model._result).phi,
        weight_semantics=model_weight_semantics(model),
        likelihood_eta=eta_unclipped if on_likelihood_rows(model._result) else None,
        row_noise=has_group_spread(model),
    )

    from superglm.model import fit_method

    meta = {
        "direct_backend": corrected.direct_backend,
        "direct_fallback_reason": corrected.direct_fallback_reason,
    }
    if qp_passthrough:
        meta["lambda_strategy"] = "qp_passthrough"
    fit_method.record(model, "fit_reml", **meta)

    restore_qp_group_state(model, qp_saved_state)
    return lambdas, n_reml_iter, converged
