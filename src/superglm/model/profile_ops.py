"""Profile estimation for NB theta and Tweedie p."""

from __future__ import annotations

import copy
import logging
import operator
from dataclasses import fields, replace
from functools import partial

import numpy as np

from superglm._tweedie import TweedieRows, solve_ml_phi, weighted_deviance
from superglm.diagnostics.convergence import initial_precision_advisory
from superglm.distributions import NegativeBinomial, Tweedie
from superglm.model.fit_state import configured_family
from superglm.model.input_validation import THETA_ESTIMATED
from superglm.profiling._reporting import cached_tweedie_profile_ci
from superglm.profiling._scalar import warn_caller
from superglm.reml.observed_geometry import ObservedModeNotCertifiedError
from superglm.solvers.dispersion import PRIOR_WEIGHTS, model_weight_semantics

logger = logging.getLogger(__name__)


class PublicationModeError(RuntimeError):
    """Raised when the final REML refit at a profiled ``p`` or ``theta`` fails to converge.

    Emitted by :meth:`~superglm.SuperGLM.estimate_p` or
    :meth:`~superglm.SuperGLM.estimate_theta` when the final REML refit at the
    selected parameter cannot verify a converged penalised optimum. The
    underlying solver failure is chained as ``__cause__``, and the message
    lists alternatives such as publishing with ``fit_mode="fit"`` or narrowing
    the search bounds.
    """


def _publication_mode_failure(exc, *, parameter, value, decoupled) -> PublicationModeError:
    """Turn a mode-certification failure during publication into user guidance.

    Names the parameter value that failed certification and the available ways
    out (publishing with ``fit_mode="fit"``, narrowing the search bounds, or —
    for a decoupled Tweedie search — searching with ``fit_mode="reml"``).
    """
    score = getattr(exc, "relative_max", float("inf"))
    achieved = (
        f"relative mode score {score:.3e} against a bar of {exc.tolerance:.3e}"
        if np.isfinite(score)
        # A raise site that reached a mode and failed at a later stage names
        # that stage; every site that does mean "PIRLS found no mode" leaves it
        # unset and keeps this wording verbatim.
        else (getattr(exc, "infeasible_detail", None) or "PIRLS found no converged penalized mode")
    )
    region = (
        "  The certifiable region is a property of this data; its boundary moves "
        "with the realisation and cannot be widened by solver settings.\n"
    )
    if parameter == "theta":
        how = f"The REML fit at theta={value:.6g} cannot certify a penalised mode ({achieved})."
        options = (
            "  Options: fit_mode='fit' publishes the ML fit at the selected theta; "
            "or restrict theta_bounds away from the failing region."
        )
    else:
        if decoupled:
            how = (
                f"The ML search selected {parameter}={value:.6g} without evaluating REML "
                "certifiability, and the REML publication refit cannot certify a "
                f"penalized mode there ({achieved})."
            )
        else:
            how = (
                f"The search certified {parameter}={value:.6g}, but the publication refit "
                f"-- which runs at the final smoothing parameters -- cannot ({achieved})."
            )
        if decoupled:
            options = (
                "  Options: fit_mode='reml' searches only certifiable points (it may "
                "warn that the optimum is boundary-censored); fit_mode='fit' publishes "
                f"the ML fit at the selected {parameter}; or restrict p_bounds away "
                "from the failing region."
            )
        else:
            # A coupled search already ran fit_mode='reml', so do not
            # recommend the configuration that just failed.
            options = (
                f"  Options: fit_mode='fit' publishes the ML fit at the selected "
                f"{parameter}; or restrict p_bounds away from the failing region."
            )
    return PublicationModeError(f"{how}\n{region}{options}")


def estimate_p(
    model,
    X,
    y,
    sample_weight=None,
    offset=None,
    *,
    fit_mode=None,
    search_fit_mode=None,
    p_bounds=(1.05, 1.95),
    xatol=1e-3,
    ci_alpha=None,
    max_reml_iter=None,
    progress_callback=None,
):
    """Estimate Tweedie p and atomically publish one profiled final fit."""
    from superglm.model import fit_ops

    publish_mode, search_mode, reml_budget = _resolve_power_request(
        model,
        fit_mode=fit_mode,
        search_fit_mode=search_fit_mode,
        p_bounds=p_bounds,
        xatol=xatol,
        ci_alpha=ci_alpha,
        max_reml_iter=max_reml_iter,
    )
    report = progress_callback or _ignore_progress
    references = {"X_ref": X, "y_ref": y, "sample_weight_ref": sample_weight, "offset_ref": offset}
    validated = fit_ops._validate_entrypoint_input(model, X, y, sample_weight, offset)
    X, y, sample_weight, offset = validated
    fit_ops._check_random_effect_nesting(model, X)
    _refuse_replication_weights(model, sample_weight)
    anchors_by_power = {}
    result = _search_power_privately(
        model,
        validated,
        fit_mode=search_mode,
        p_bounds=p_bounds,
        xatol=xatol,
        report=report,
        anchors_by_power=anchors_by_power,
    )
    result.fit_mode = publish_mode
    if ci_alpha is not None:
        # The winner's caution was raised when the search ended; raise only the interval's own.
        result._interval(ci_alpha)
        for message in result._interval_warnings(ci_alpha):
            warn_caller(message)
    # A fresh payload per phase: a callback may keep or annotate the first.
    report("best_found", {"profile_estimate": _tweedie_estimate_payload(result)})
    report("final_refit", {"profile_estimate": _tweedie_estimate_payload(result)})
    _publish_profiled_family(
        model,
        validated,
        references | {"level_anchors": anchors_by_power.get(result.p_hat)}
        if publish_mode == "fit_reml"
        else references,
        fit_mode=publish_mode,
        family=Tweedie(p=result.p_hat),
        parameter="p",
        synchronize=partial(_install_tweedie_profile, X=X, y=y, offset=offset, result=result),
        decoupled=search_mode != publish_mode,
        max_reml_iter=reml_budget,
    )
    return result


def _search_power_privately(
    model, validated, *, fit_mode, p_bounds, xatol, report, anchors_by_power
):
    """The power search on an attempt-local copy of the model.

    The result's lazy interval keeps refitting this private model, never the
    caller's installed fitted revision.
    """
    from superglm.model.fit_workspace import FitWorkspace
    from superglm.profiling.tweedie import search_power

    profile_workspace = FitWorkspace.start(
        model, mode="estimate_p_profile", validated_inputs=validated
    )
    profile_workspace.model._profile_anchors_by_power = anchors_by_power
    return search_power(
        profile_workspace.model,
        *validated,
        fit_mode=fit_mode,
        p_bounds=p_bounds,
        xatol=xatol,
        on_evaluation=lambda row: report("profiling", {"profile_trace": [row]}),
    )


def _ignore_progress(phase, payload=None) -> None:
    """The progress sink when the caller passed none."""


def _require_positive_tolerance(xatol) -> None:
    """Refuse a search tolerance before any candidate fit runs.

    An infinite one lets the bounded search stop at once and publish its best
    endpoint; NaN or a negative one fails only after expensive candidate fits.
    """
    if not (np.isfinite(xatol) and xatol > 0.0):
        raise ValueError(f"xatol must be finite and strictly positive, got {xatol!r}")


def _resolve_power_request(
    model, *, fit_mode, search_fit_mode, p_bounds, xatol, ci_alpha, max_reml_iter
):
    """Validate an estimate_p call before any data is read.

    Returns the publication fit mode, the search fit mode and the REML
    publication budget.
    """
    family = configured_family(model)
    if not isinstance(family, Tweedie):
        raise ValueError(
            f"estimate_p requires a Tweedie family, got {family!r}. "
            "Use families.tweedie(p=...) to create one."
        )
    # The compound Poisson-gamma density exists only strictly inside (1, 2).
    if not 1.0 < p_bounds[0] < p_bounds[1] < 2.0:
        raise ValueError(
            f"p_bounds must be increasing and strictly inside (1, 2), got {p_bounds!r}"
        )
    _require_positive_tolerance(xatol)
    # The interval checks its level too; this one fails before the search runs.
    if ci_alpha is not None and not 0.0 < ci_alpha < 1.0:
        raise ValueError(f"ci_alpha must be strictly between 0 and 1, got {ci_alpha!r}")
    if fit_mode is None:
        # Default: publish under the model's last fit mode, while searching with ordinary fits.
        fit_mode, search_fit_mode = "inherit", search_fit_mode or "fit"
    publish_mode = _resolve_profile_fit_mode(model, fit_mode)
    search_mode = (
        publish_mode
        if search_fit_mode is None
        else _resolve_profile_fit_mode(model, search_fit_mode, parameter="search_fit_mode")
    )
    _validate_profile_selection_mode(model, publish_mode)
    _validate_profile_selection_mode(model, search_mode)
    return (
        publish_mode,
        search_mode,
        _publication_reml_budget(max_reml_iter, publish_mode, fit_mode),
    )


def _publication_reml_budget(max_reml_iter, publish_mode: str, fit_mode) -> int | None:
    """Outer-iteration budget of the REML publication refit; candidate fits keep their own.

    ``None`` stays ``None``: the refit resolves it as ``fit_reml`` does (50).
    """
    if max_reml_iter is None:
        return None
    # Refused under an ML publication: a mode-scoped parameter that silently
    # no-ops is how inert knobs are born.
    if publish_mode != "fit_reml":
        raise ValueError(
            "max_reml_iter controls the REML publication refit and requires "
            f"fit_mode='reml'; this call publishes with fit_mode={fit_mode!r}, "
            "which has no REML iteration to budget"
        )
    # An iteration count is a non-boolean integer (the integer-index protocol):
    # coercing first let 1.9, True and "5" through as budgets. np.bool_ is not
    # a Python bool but implements __index__, so it is named explicitly.
    message = f"max_reml_iter must be an integer iteration count, got {max_reml_iter!r}"
    if isinstance(max_reml_iter, (bool, np.bool_)):
        raise ValueError(message)
    try:
        budget = operator.index(max_reml_iter)
    except TypeError:
        raise ValueError(message) from None
    if budget < 1:
        raise ValueError(
            "max_reml_iter must be >= 1: the publication refit needs at least "
            f"one REML iteration, got {max_reml_iter!r}"
        )
    return budget


def _refuse_replication_weights(model, weights) -> None:
    """The power profile is the prior-weight EDM likelihood.

    Read as replication counts, the weights would need the unit-weight density
    counted w times: a different objective, not a rescaled one. The two
    contracts coincide only at unit weights, so those are admitted.
    """
    semantics = model_weight_semantics(model)
    if semantics != PRIOR_WEIGHTS and np.any(weights != 1.0):
        remedy = (
            'Fit with weight_semantics="prior" if the weights are reproductive EDM '
            "precisions, or evaluate profile power on unit-weighted rows."
            if semantics == "case"
            else 'Fit with weight_semantics="prior", or expand the rows the replication '
            "counts stand for and profile with unit weights."
        )
        raise ValueError(
            "estimate_p profiles the Tweedie power against the EDM "
            "prior-weight likelihood, so it cannot honour "
            f'weight_semantics="{semantics}" with non-unit weights. {remedy}'
        )


def _publish_profiled_family(
    model,
    validated,
    references,
    *,
    fit_mode,
    family,
    parameter,
    synchronize,
    decoupled=False,
    max_reml_iter=None,
    nb_start=None,
    theta_bounds=None,
    on_evaluation=None,
):
    """Refit at the selected parameter on a private candidate, then install it atomically.

    ``synchronize(final_model)`` restates the refit around the profile estimate
    while it still holds its fitted rows; durable state is compacted only
    afterwards. When ``nb_start`` is given, a REML refit alternates theta from
    that estimate within ``theta_bounds`` as in ``fit_reml``, forwarding each
    refit step to ``on_evaluation`` if given, and publishes the resulting family.
    Returns what ``synchronize`` returns.
    """
    from superglm.model import fit_method, fit_ops
    from superglm.model.fit_workspace import FitWorkspace

    final_workspace = FitWorkspace.start(
        model,
        mode=fit_mode,
        validated_inputs=validated,
        config_overrides={"family": family, "retain_fit_state": True},
    )
    final_model = final_workspace.model
    if nb_start is not None and theta_bounds is not None:
        fit_ops.open_nb_size_search(final_model, theta_bounds)
    try:
        with initial_precision_advisory(
            final_model, enabled=not getattr(model, "_discarded_fit", False)
        ) as precision:
            debug_recorder = _refit_selected(
                final_model,
                validated,
                references,
                fit_mode,
                max_reml_iter,
                model._retain_fit_state,
            )
        if nb_start is not None:
            final_model._nb_profile_result = nb_start
            debug_recorder = fit_ops.close_nb_size_search(
                final_model,
                validated,
                references,
                durable_retain_fit_state=bool(model._retain_fit_state),
                debug_recorder=debug_recorder,
                refit_kwargs=_reml_publication_limits(final_model, max_reml_iter),
                on_evaluation=on_evaluation,
            )
    except ObservedModeNotCertifiedError as exc:
        value = float(getattr(final_model.family, parameter))
        raise _publication_mode_failure(
            exc, parameter=parameter, value=value, decoupled=decoupled
        ) from exc
    budget = {} if max_reml_iter is None else {"max_reml_iter": max_reml_iter}
    fit_method.annotate(final_model, initial_precision=precision or None, arguments=budget)
    published = synchronize(final_model)
    _install_refit(model, final_workspace, final_model.family)
    if fit_mode == "fit_reml":
        fit_ops._record_reml_terminal_best_effort(model, debug_recorder)
        # The published refit warns once, as fit_reml does, at the caller's line.
        fit_ops.warn_published_reml_nonconvergence(model)
    elif model._result.termination_reason == "mean_space_boundary":
        fit_ops.warn_published_coefficient_nonconvergence(model)
    return published


def _install_refit(model, final_workspace, family) -> None:
    """Compact the synchronized refit as the model asks, then swap it in as one revision."""
    from superglm.model import fit_ops
    from superglm.model.fit_state import (
        ModelConfigPublication,
        _install_fit_state,
        capture_fit_state,
    )

    final_model = final_workspace.model
    if not model._retain_fit_state:
        final_model._retain_fit_state = False
        fit_ops._maybe_release_fit_state(final_model)
    candidate = capture_fit_state(
        final_workspace,
        model,
        revision=model._fit_revision + 1,
        config_publication=replace(
            ModelConfigPublication.capture(model),
            config=model._config.with_value(family=family),
            revision=model._config_revision + 1,
            family=final_model._family_config,
        ),
    )
    _install_fit_state(model, candidate)


def _refit_selected(final_model, validated, references, fit_mode, max_reml_iter, retain):
    """The publication fit: REML at the tight publication default, or an ordinary fit."""
    from superglm.model import fit_ops

    if fit_mode != "fit_reml":
        fit_ops._fit_in_workspace(final_model, *validated, **references)
        return None
    return fit_ops._fit_reml_in_workspace(
        final_model,
        *validated,
        **references,
        **_reml_publication_limits(final_model, max_reml_iter),
        durable_retain_fit_state=bool(retain),
    )


def _reml_publication_limits(final_model, max_reml_iter) -> dict:
    """Return the REML and PIRLS iteration limits and tolerance for a published REML refit."""
    return dict(
        max_reml_iter=max_reml_iter,
        pirls_tol=final_model._tol,
        max_pirls_iter=final_model._max_iter,
    )


def _install_tweedie_profile(final_model, *, X, y, offset, result) -> None:
    """Restate the refit at the profiled dispersion and attach the result.

    The installed copy shares the searched objective but owns its interval
    cache and warnings: an interval computed through the returned result must
    not reach the model's summary.
    """
    # The canonical public mean (a discretized design's matvec only
    # approximates it): predict's values, without predict's user-facing warning.
    from superglm.model import base

    _synchronize_tweedie_profile_refit(
        final_model, y, base.predict_exact(final_model, X, offset, warn=False), result
    )
    result.converged = _published_converged(final_model, result.converged)
    installed = _detached_copy(result)
    # The centre each cached interval was inverted from belongs with that cache.
    installed._ci_centres = dict(result._ci_centres)
    final_model._tweedie_profile_result = installed


def _published_converged(final_model, converged: bool) -> bool:
    """An estimate is converged only if the fit it is published with is."""
    reml = getattr(final_model, "_reml_result", None)
    return bool(converged and final_model.result.converged and (reml is None or reml.converged))


def _detached_copy(result):
    """A copy that owns its interval cache and warnings, so later intervals stay apart."""
    detached = copy.copy(result)
    detached._ci_cache = dict(result._ci_cache)
    detached._ci_cautions = dict(result._ci_cautions)
    detached.warnings = list(result.warnings)
    return detached


def _replace_dataclass_preserving_dynamic_attributes(instance, **changes):
    """Replace dataclass fields without dropping solver-added attributes."""
    replacement = replace(instance, **changes)
    declared_names = {field.name for field in fields(instance)}
    for name, value in vars(instance).items():
        if name not in declared_names:
            setattr(replacement, name, value)
    return replacement


def _replace_pirls_phi(result, phi, distribution):
    """Return the result with ``phi`` as its likelihood scale, runtime metadata intact.

    The profiled ML is what the density and its interval read; ``phi`` stays the
    published refit's Pearson estimate, which standard errors read.
    """
    from superglm.solvers.dispersion import ML_AT_MEAN, scale_fields

    changes = scale_fields(
        result, distribution=distribution, likelihood_phi=phi, likelihood_method=ML_AT_MEAN
    )
    return _replace_dataclass_preserving_dynamic_attributes(result, **changes)


def _reprofile_published_dispersion(result, y_arr, weights, mu) -> None:
    """Profile phi at the PUBLISHED mean; the searched curve keeps search_nll for the CI.

    The publication refit does not reproduce the candidates' means, so the
    search's phi would describe coefficients the caller never receives.
    """
    rows = TweedieRows.profile(y_arr, weights, result.p_hat)
    solved = solve_ml_phi(rows, weighted_deviance(y_arr, mu, result.p_hat, weights))
    result.phi_hat = solved.phi
    result.nll = solved.criterion / float(len(y_arr))


def _synchronize_tweedie_profile_refit(model, y, public_mu, profile_result) -> None:
    """Atomically synchronize a retained final refit to the profiled dispersion."""
    from superglm.model.fit_ops import _compute_fit_stats, _compute_null_mu
    from superglm.model.reml_finalize import has_group_spread
    from superglm.solvers.dispersion import REML_PROFILE

    distribution = model._distribution
    weights = model._fit_weights
    offset_arr = model._fit_offset
    _reprofile_published_dispersion(profile_result, y, weights, public_mu)
    null_mu = _compute_null_mu(
        y,
        weights,
        offset_arr,
        distribution,
        model._link,
        weight_semantics=model_weight_semantics(model),
    )
    replacement_public = _replace_pirls_phi(model.result, profile_result.phi_hat, distribution)
    replacement_solver = _replace_pirls_phi(
        model._solver_pirls_result(), profile_result.phi_hat, distribution
    )
    # The summary statistics describe the mean the published dispersion was
    # profiled at, in the unit every other density reader takes it in.
    from superglm._weight_units import likelihood_scale

    fit_stats = _compute_fit_stats(
        y,
        public_mu,
        weights,
        offset_arr,
        distribution,
        model._link,
        likelihood_scale(replacement_solver).phi,
        null_mu=null_mu,
        weight_semantics=model_weight_semantics(model),
        solver_result=replacement_solver,
        row_noise=has_group_spread(model),
    )
    reml_result = getattr(model, "_reml_result", None)
    # A REML publication refit's own profile, which its lambda was selected against.
    reml_profile = (
        model.result.phi_likelihood
        if getattr(model.result, "phi_likelihood_method", None) == REML_PROFILE
        else None
    )
    replacement_reml = (
        None
        if reml_result is None
        else _replace_dataclass_preserving_dynamic_attributes(
            reml_result, pirls_result=replacement_solver, variance_component_phi=reml_profile
        )
    )

    model._result = replacement_public
    model._solver_result = replacement_solver
    if reml_result is not None:
        model._reml_result = replacement_reml
    model._fit_mu = public_mu
    model._fit_null_mu = null_mu
    model._fit_stats = fit_stats

    for cache_name in (
        "_coef_covariance",
        "_fit_active_info",
        "_fit_inference_info",
        "_group_edf",
    ):
        model.__dict__.pop(cache_name, None)
    model._fit_metrics_cache = None
    model._fit_metrics_cache_signature = None
    model._summary_cache = None


def estimate_theta(
    model,
    X,
    y,
    sample_weight=None,
    offset=None,
    *,
    fit_mode="inherit",
    theta_bounds=(1e-8, 1e8),
    xatol=1e-2,
    ci_alpha=None,
    max_reml_iter=None,
    progress_callback=None,
):
    """Estimate NB theta and atomically publish one profiled final fit."""
    from superglm.model import fit_ops

    publish_mode = _resolve_theta_request(
        model, fit_mode=fit_mode, theta_bounds=theta_bounds, xatol=xatol, ci_alpha=ci_alpha
    )
    reml_budget = _publication_reml_budget(max_reml_iter, publish_mode, fit_mode)
    report = progress_callback or _ignore_progress
    references = {"X_ref": X, "y_ref": y, "sample_weight_ref": sample_weight, "offset_ref": offset}
    # The family holds a numeric theta, but this call re-estimates it and refits.
    validated = fit_ops._validate_entrypoint_input(
        model, X, y, sample_weight, offset, theta_role=THETA_ESTIMATED
    )
    fit_ops._check_random_effect_nesting(model, validated[0])
    # A REML publication refit continues into the joint search, so suppress initial warnings.
    alternates = publish_mode == "fit_reml"
    on_evaluation = lambda row: report("profiling", {"profile_trace": [row]})  # noqa: E731

    def announce_winner(estimate) -> None:
        for phase in ("best_found", "final_refit"):
            report(phase, {"profile_estimate": _theta_estimate_payload(estimate)})

    result = _search_theta_privately(
        model,
        validated,
        theta_bounds=theta_bounds,
        xatol=xatol,
        on_evaluation=on_evaluation,
        announce=not alternates,
    )
    if not alternates:
        announce_winner(result)
    return _publish_profiled_family(
        model,
        validated,
        references,
        fit_mode=publish_mode,
        family=NegativeBinomial(theta=result.theta_hat),
        parameter="theta",
        synchronize=partial(
            _install_nb_profile,
            y=validated[1],
            result=result,
            ci_alpha=ci_alpha,
            # Under REML, defer winner announcements until the joint refits finish.
            announce=announce_winner if alternates else None,
        ),
        max_reml_iter=reml_budget,
        nb_start=result if alternates else None,
        theta_bounds=theta_bounds,
        on_evaluation=on_evaluation,
    )


def _resolve_theta_request(model, *, fit_mode, theta_bounds, xatol, ci_alpha):
    """Validate an estimate_theta call before any data is read; returns the publication mode."""
    family = configured_family(model)
    if not isinstance(family, NegativeBinomial):
        raise ValueError(
            f"estimate_theta requires a NegativeBinomial family, got {family!r}. "
            "Use families.nb2(theta=...) to create one."
        )
    lower, upper = theta_bounds
    if not 0.0 < lower < upper < np.inf:
        raise ValueError(f"theta_bounds must satisfy 0 < lower < upper < inf, got {theta_bounds!r}")
    _require_positive_tolerance(xatol)
    if ci_alpha is not None and not 0.0 < ci_alpha < 1.0:
        raise ValueError(f"ci_alpha must be strictly between 0 and 1, got {ci_alpha!r}")
    publish_mode = _resolve_profile_fit_mode(model, fit_mode)
    _validate_profile_selection_mode(model, publish_mode)
    return publish_mode


def _search_theta_privately(model, validated, *, theta_bounds, xatol, on_evaluation, announce):
    """The theta alternation on an attempt-local copy of the model.

    Returning drops the copy's design before the publication refit builds its own.
    """
    from superglm.model.fit_workspace import FitWorkspace
    from superglm.profiling.nb import estimate_nb_theta

    profile_workspace = FitWorkspace.start(
        model, mode="estimate_theta_profile", validated_inputs=validated
    )
    return estimate_nb_theta(
        profile_workspace.model,
        *validated,
        theta_bounds=theta_bounds,
        xatol=xatol,
        on_evaluation=on_evaluation,
        announce=announce,
    )


def _install_nb_profile(final_model, *, y, result, ci_alpha, announce=None):
    """Restate the estimate at the published mean and attach it; the caller gets its own copy.

    The NLL and interval belong to the published mean rather than the last
    alternation step. A REML refit stores its joint-search estimate on
    ``final_model._nb_profile_result``, which supersedes ``result``. If given,
    ``announce`` is called with the restated estimate before intervals are
    computed or the copy is installed.
    """
    result = final_model._nb_profile_result or result
    published = result._at_mean(y, final_model._fit_mu, final_model._fit_weights)
    published.converged = _published_converged(final_model, published.converged)
    if announce is not None:
        announce(published)
    if ci_alpha is not None:
        published.interval(ci_alpha)
    final_model._nb_profile_result = _detached_copy(published)
    return published


def _resolve_profile_fit_mode(model, fit_mode: str, *, parameter: str = "fit_mode") -> str:
    """Resolve public profile fit mode to an internal final-refit method."""
    valid_fit_modes = {"fit", "reml", "inherit"}
    if fit_mode not in valid_fit_modes:
        raise ValueError(
            f"{parameter}={fit_mode!r} is not valid, expected one of {sorted(valid_fit_modes)}"
        )
    if fit_mode == "reml":
        return "fit_reml"
    if fit_mode == "inherit":
        from superglm.model import fit_method

        return fit_method.traits_of(model).refit_as
    return "fit"


def _validate_profile_selection_mode(model, resolved_mode: str) -> None:
    """Fail doomed profile requests before allocating a profile workspace.

    Each regime preflights its own final-fit restrictions, so features an ML
    publication rejects (RandomEffect, FactorSmooth, lambda_policy) fail
    before the search rather than after it.
    """
    if resolved_mode != "fit_reml":
        from superglm.model import fit_ops

        fit_ops._reject_random_effect_selection_fit(model, "fit")
        fit_ops._reject_lambda_policy_fit(model, "fit")
        return
    from superglm.model.base import validate_selection_penalty_for_reml
    from superglm.model.fit_state import configured_penalty

    validate_selection_penalty_for_reml(configured_penalty(model))


def _tweedie_estimate_payload(result):
    ci, ci_status = cached_tweedie_profile_ci(result, 0.05)
    ci_low, ci_high = (None, None) if ci is None else ci
    return {
        "parameter": "p",
        "label": "p_hat",
        "value": result.p_hat,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_status": ci_status,
        "objective": result.nll,
        "objective_label": "loss",
        "lower_is_better": True,
    }


def _theta_estimate_payload(result):
    # Reported before publication: the interval is measured at the published
    # mean, so none exists yet.
    return {
        "parameter": "theta",
        "label": "theta_hat",
        "value": result.theta_hat,
        "ci_low": None,
        "ci_high": None,
        "objective": result.nll,
        "objective_label": "loss",
        "lower_is_better": True,
    }
