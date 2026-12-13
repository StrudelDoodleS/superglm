"""Inference, plotting delegation, and feature diagnostics."""

from __future__ import annotations

import dataclasses
import warnings
from functools import partial

import numpy as np

from superglm._warn import warn_caller
from superglm.inference._term_covariance import simultaneous_band_and_critical_value
from superglm.inference._term_model_ops import (
    drop1 as _drop1,
)
from superglm.inference._term_model_ops import (
    refit_unpenalised as _refit_unpenalised,
)
from superglm.inference._term_model_ops import (
    relativities as _relativities,
)
from superglm.inference._term_ops import (
    term_inference as _term_inference,
)
from superglm.model.fit_state import fitted_lambda2, fitted_penalty, given_weights

_EDITOR_STALE_INFERENCE_MESSAGE = (
    "Editor coefficient edits make fitted standard errors and confidence "
    "intervals reference-only; returning term inference without SE/CI."
)


def _shape_repaired_features(model) -> set[str]:
    """The features whose published coefficients came out of a shape repair.

    Routed through ``report_ops.shape_repaired_feature_names`` rather than
    reading ``_shape_repairs`` directly, so this half of the contract cannot
    disagree with the summary's half about which terms are repaired -- that
    helper falls back to ``_monotone_repairs`` for a model pickled before
    ``_shape_repairs`` existed, and reading the newer attribute alone would
    withhold in ``summary()`` and publish here on exactly the input the
    fallback was written for.
    """
    from superglm.model.report_ops import shape_repaired_feature_names

    return {str(key) for key in shape_repaired_feature_names(model)}


def _shape_repaired(model, name) -> bool:
    """Whether this term's published coefficients came out of a shape repair.

    A repair replaces them with a projection onto the shape cone. The
    projection is a constrained estimator whose reference distribution is not
    the unconstrained fit's -- the effective dimension depends on the number of
    active cone edges, a random variable (Meyer & Woodroofe, *Ann. Statist.*
    28(4):1083-1104, 2000) -- and a binding repair sits on the boundary, where
    the constrained and unconstrained estimators stop agreeing. The curve and
    the point estimate are an improvement whatever produced them (Chernozhukov,
    Fernandez-Val & Galichon, *Biometrika* 96(3):559-575, 2009, Prop. 1); the
    band around them belongs to a model that was not fitted.
    """
    return str(name) in _shape_repaired_features(model)


_SHAPE_REPAIRED_INFERENCE_MESSAGE = (
    "This term's coefficients were replaced by a post-fit shape projection, so "
    "fitted standard errors and confidence intervals reference the "
    "unconstrained fit rather than the published one; returning term inference "
    "without SE/CI. Fit the constraint (Constraint.fit.*) if you need a band."
)


def _resolve_robust_slope_covariance(model, covariance):
    """Validate fit-bound ``SandwichCovariance`` and return ``(Cov_slopes, active_groups)``."""
    from superglm.inference.sandwich import bound_covariance

    covariance = bound_covariance(model, covariance)
    return covariance.slope_covariance, list(covariance.active_groups)


def _aliased_features(model, covariance) -> set[str]:
    """Terms holding a coefficient the fit does not determine, by ``str`` as the readers key them.

    The term readers report contrasts of a whole block, so a robust reader
    withholds the errors of such a term, as it does a repaired one's;
    ``summary(covariance=...)`` blanks the coefficients themselves.
    """
    active = {group.name for group in covariance.active_groups}
    estimable = covariance.coefficient_estimable
    return {
        str(group.feature_name)
        for group in model._groups
        if group.name in active and not estimable[group.sl].all()
    }


def _default_determinacy(model, names):
    """The default covariance's ``Determinacy``, the summary's mask and decomposition, for
    the main terms ``names``; ``None`` where none of them reads it (``reads_determinacy``).

    The mask is read without the rest of the fit's inference record
    (``fit_coefficient_mask``); the decider forms that record on the first contrast the
    mask leaves open (``fit_contrast_estimable``), and gives the same rule over data alone
    to a result that keeps it (``fit_data_contrast_estimable``).  The summary intercept's
    decision (``intercept_determined``) is read on request, on the summary's selection.
    """
    from superglm.inference._term_covariance import (
        Determinacy,
        FitRule,
        intercept_determined,
        reads_determinacy,
    )
    from superglm.model.state_ops import (
        fit_coefficient_mask,
        fit_contrast_estimable,
        fit_data_contrast_estimable,
        fit_intercept_centre,
    )
    from superglm.solvers.rank import selected_group_name_set

    if not any(reads_determinacy(model._specs.get(name)) for name in names):
        return None

    def decide(*args, **kwargs) -> bool:
        decider = fit_contrast_estimable(model, model._fit_inference_info)
        return decider is not None and bool(decider(*args, **kwargs))

    rule = FitRule(decide, partial(fit_data_contrast_estimable, model))
    mask = fit_coefficient_mask(model)

    def intercept() -> bool:
        inference = model._fit_inference_info
        centre = None if np.all(mask) else fit_intercept_centre(model, inference)
        penalty = fitted_penalty(model)
        selected = selected_group_name_set(model.result, model._groups, penalty=penalty)
        return intercept_determined(model._specs, model._groups, selected, centre, mask, rule)

    return Determinacy(mask, rule, intercept)


_ALIASED_INFERENCE_MESSAGE = (
    "The fit does not determine every coefficient of {terms} (aliased with another term "
    "or the intercept), so the robust standard errors of {terms} are withheld. "
    "summary(covariance=...) blanks the coefficients concerned; drop or merge the "
    "aliased terms and refit to get them."
)


def metrics(model, X, y, sample_weight=None, offset=None):
    """Compute comprehensive diagnostics for the fitted model.

    Every statistic of the fitted mean is computed from the model's
    predictions on ``X`` (the values ``predict`` returns) rather than reusing
    the fit's internal mean, likelihood, or null statistics, so results do not
    depend on object identity or whether the model was pickled (and discrete
    fits evaluate on the exact prediction path). When the fit's data guard
    confirms the training objects are unchanged, the cached ``ModelMetrics``
    instance and fit geometry used by leverage are reused, and the fit-time
    weight-contract check is not repeated. Prediction disclosures about
    separated or partly identified levels are suppressed on every dataset.
    """
    from superglm.inference.metrics import ModelMetrics

    if offset is not None and X is not None:
        from superglm._frame import as_eager_frame
        from superglm.model.input_validation import check_offset_index

        check_offset_index(offset, as_eager_frame(X))

    cache_signature = (id(model.result), id(getattr(model, "_reml_penalties", None)))
    same_fit_objects = (
        X is getattr(model, "_fit_X_ref", None)
        and y is getattr(model, "_fit_y_ref", None)
        and sample_weight is getattr(model, "_fit_sample_weight_ref", None)
        and offset is getattr(model, "_fit_offset_ref", None)
    )
    fit_data_guard = getattr(model, "_fit_data_guard", None)
    same_fit_refs = bool(
        same_fit_objects
        and fit_data_guard is not None
        and fit_data_guard.matches(
            X,
            y,
            sample_weight,
            offset,
            fit_weights=given_weights(model),
            fit_offset=getattr(model, "_fit_offset", None),
            own_frame=True,
        )
    )
    if (
        same_fit_refs
        and model._fit_metrics_cache is not None
        and model._fit_metrics_cache_signature == cache_signature
    ):
        cached = model._fit_metrics_cache
        if cached._capped_warning is not None:
            # each call warns under the caller's current filter, as a computed one does
            warn_caller(cached._capped_warning)
        return cached

    metrics_obj = ModelMetrics(
        model,
        X,
        y,
        sample_weight,
        offset,
        _fit_data_matches=same_fit_refs,
        _contract_checked=same_fit_refs,
    )
    if same_fit_refs:
        model._fit_metrics_cache = metrics_obj
        model._fit_metrics_cache_signature = cache_signature
    return metrics_obj


def drop1(model, X, y, sample_weight=None, offset=None, test="Chisq"):
    """Drop-one deviance analysis for each feature."""
    return _drop1(
        model,
        X,
        y,
        sample_weight=sample_weight,
        offset=offset,
        test=test,
    )


def refit_unpenalised(model, X, y, sample_weight=None, offset=None, keep_smoothing=True):
    """Refit with only active features and no selection penalty."""
    return _refit_unpenalised(
        model,
        X,
        y,
        sample_weight=sample_weight,
        offset=offset,
        keep_smoothing=keep_smoothing,
    )


def relativities(model, with_se=False, centering="native", *, covariance=None):
    """Extract plot-ready relativity DataFrames for all features.

    By default returns the canonical fitted term contributions under
    the model's identifiability constraint (``centering="native"``).
    Pass ``centering="mean"`` to shift so geometric mean of
    relativities = 1 — a reporting convenience, not the fitted term.
    """
    robust_cov = None
    if covariance is not None:
        if model._result is None:
            raise RuntimeError("Model must be fitted before calling relativities().")
        robust_cov = _resolve_robust_slope_covariance(model, covariance)
    if getattr(model, "_editor_inference_stale", False) and with_se:
        warnings.warn(_EDITOR_STALE_INFERENCE_MESSAGE, UserWarning, stacklevel=2)
        with_se = False
    from superglm.model.fit_ops import _ensure_factor_smooth_levels_recorded

    _ensure_factor_smooth_levels_recorded(model)
    cov_fn = (
        (lambda: robust_cov)
        if (with_se and robust_cov is not None)
        else ((lambda: model._coef_covariance) if with_se else None)
    )
    frames = _relativities(
        model._feature_order,
        model._interaction_order,
        model._specs,
        model._interaction_specs,
        model._groups,
        model.result,
        with_se=with_se,
        covariance_fn=cov_fn,
        centering=centering,
        determines=(
            _default_determinacy(model, model._feature_order)
            if with_se and robust_cov is None
            else None
        ),
    )
    # Per FEATURE, not for the whole call: this returns every term at once, and
    # dropping the band on unrepaired terms because one term was projected
    # would be the over-reach the repair record already avoids. Only the
    # repaired frames lose their SE column; the curve stays in all of them.
    if with_se:
        repaired = _shape_repaired_features(model)
        # Iterate the FRAMES and normalize on the way in, rather than
        # intersecting the two key sets: `_shape_repaired_features` stringifies
        # so that one spelling answers for every surface, while `_relativities`
        # keys its output by the original feature label -- which need not be a
        # string. A feature named `0` or `None` would make that intersection
        # empty and leave this guard silently inert, which is the failure mode
        # the whole PR is about.
        for name in [key for key in frames if str(key) in repaired]:
            frame = frames[name]
            if "se_log_relativity" in frame.columns:
                warnings.warn(_SHAPE_REPAIRED_INFERENCE_MESSAGE, UserWarning, stacklevel=2)
                frames[name] = frame.drop(columns=["se_log_relativity"])
        aliased = _aliased_features(model, covariance) if robust_cov is not None else set()
        withheld = [
            key
            for key in frames
            if str(key) in aliased and "se_log_relativity" in frames[key].columns
        ]
        for name in withheld:
            frames[name] = frames[name].assign(se_log_relativity=np.nan)
        if withheld:
            terms = ", ".join(repr(name) for name in withheld)
            warnings.warn(_ALIASED_INFERENCE_MESSAGE.format(terms=terms), UserWarning, stacklevel=2)
    return frames


def simultaneous_bands(
    model,
    feature,
    *,
    alpha=0.05,
    n_sim=10_000,
    n_points=200,
    seed=42,
    covariance=None,
):
    """Simultaneous confidence bands for a spline feature.

    On the default covariance a point the fit does not determine has a NaN error, and the
    curve then no band (``simultaneous_band_and_critical_value``).
    """
    if model._result is None:
        raise RuntimeError("Model must be fitted before calling simultaneous_bands().")
    robust_cov = (
        _resolve_robust_slope_covariance(model, covariance) if covariance is not None else None
    )
    if getattr(model, "_editor_inference_stale", False):
        raise RuntimeError(
            "Editor coefficient edits make simultaneous bands unavailable until the model is refit."
        )
    if _shape_repaired(model, feature):
        raise RuntimeError(
            f"Feature {feature!r} carries a post-fit shape repair, so simultaneous bands "
            "would be simulated from the unconstrained fit's covariance around constrained "
            "coefficients. Fit the constraint (Constraint.fit.*) if you need a band."
        )
    if robust_cov is not None and str(feature) in _aliased_features(model, covariance):
        raise RuntimeError(_ALIASED_INFERENCE_MESSAGE.format(terms=repr(feature)))
    from superglm.model.fit_ops import _ensure_factor_smooth_levels_recorded

    _ensure_factor_smooth_levels_recorded(model)
    bands, _ = simultaneous_band_and_critical_value(
        feature,
        result=model.result,
        groups=model._groups,
        specs=model._specs,
        interaction_specs=model._interaction_specs,
        covariance_fn=(lambda: robust_cov)
        if robust_cov is not None
        else (lambda: model._coef_covariance),
        alpha=alpha,
        n_sim=n_sim,
        n_points=n_points,
        seed=seed,
        determines=_default_determinacy(model, [feature]) if robust_cov is None else None,
    )
    return bands


def term_inference(
    model,
    name,
    *,
    with_se=True,
    simultaneous=False,
    n_points=200,
    alpha=0.05,
    n_sim=10_000,
    seed=42,
    centering="native",
    covariance=None,
):
    """Per-term inference: curve, uncertainty, and metadata in one object."""
    if model._result is None:
        raise RuntimeError("Model must be fitted before calling term_inference().")
    robust_cov = (
        _resolve_robust_slope_covariance(model, covariance) if covariance is not None else None
    )
    if getattr(model, "_editor_inference_stale", False) and with_se:
        warnings.warn(_EDITOR_STALE_INFERENCE_MESSAGE, UserWarning, stacklevel=2)
        with_se = False
        simultaneous = False
    repaired = _shape_repaired(model, name)
    if repaired and with_se:
        warnings.warn(_SHAPE_REPAIRED_INFERENCE_MESSAGE, UserWarning, stacklevel=2)
        with_se = False
        simultaneous = False
    if robust_cov is not None and with_se and str(name) in _aliased_features(model, covariance):
        warnings.warn(
            _ALIASED_INFERENCE_MESSAGE.format(terms=repr(name)), UserWarning, stacklevel=2
        )
        with_se = False
        simultaneous = False
    from superglm.model.fit_ops import _ensure_factor_smooth_levels_recorded

    _ensure_factor_smooth_levels_recorded(model)
    inference = _term_inference(
        name,
        result=model.result,
        groups=model._groups,
        specs=model._specs,
        interaction_specs=model._interaction_specs,
        covariance_fn=(lambda: robust_cov)
        if robust_cov is not None
        else (lambda: model._coef_covariance),
        reml_lambdas=getattr(model, "_reml_lambdas", None),
        lambda2=fitted_lambda2(model),
        group_edf=model._group_edf,
        with_se=with_se,
        simultaneous=simultaneous,
        n_points=n_points,
        alpha=alpha,
        n_sim=n_sim,
        seed=seed,
        centering=centering,
        determines=(
            _default_determinacy(model, [name]) if robust_cov is None and with_se else None
        ),
        placements=getattr(model, "_change_points", None),
    )
    if covariance is not None and hasattr(inference, "covariance_method"):
        inference = dataclasses.replace(
            inference,
            covariance_method=covariance.method_label,
            covariance_n_units=covariance.n_units,
            covariance_n_clusters=covariance.n_clusters,
        )
    # `_term_ops` has no model handle, so it hard-codes `monotone_repaired=False`
    # with a comment inviting the caller to override. This is that caller: a
    # consumer that reads the object rather than the summary text has no other
    # way to learn the curve came out of a projection.
    if repaired and not inference.monotone_repaired:
        inference = dataclasses.replace(inference, monotone_repaired=True)
    # A path fits the term without the rows its build made; the rule line says so. An
    # interaction's line is its parents' rules that reach it, so it takes theirs.
    from superglm.features.constraint import declared_rules, rule_reach, rules_of
    from superglm.model.change_point_ops import reports

    rules = rules_of(model._specs.get(name))
    if found := tuple(report for report in reports(model) if name in report.terms):
        shown = model._change_points.read(declared_rules(model._specs[name])).describe() or None
        inference = dataclasses.replace(inference, monotone=shown, change_points=found)
    from superglm.inference.summary import unenforced_owners_tag
    from superglm.model.report_ops import rules_enforced

    if not rules_enforced(model) and getattr(inference, "monotone", None):
        held = rule_reach(model._specs, model._interaction_specs).held.get(name)
        owners = held or ((name, rules),)
        tag = unenforced_owners_tag(owners, model._groups)
        if tag is not None:
            inference = dataclasses.replace(inference, monotone=f"{inference.monotone} ({tag})")
    return inference


def term_importance(model, X, sample_weight=None, *, offset=None):
    """Weighted variance of each term's contribution to eta."""
    from superglm.diagnostics.term_diagnostics import term_importance as _term_importance

    return _term_importance(model, X, sample_weight, offset=offset)


def term_drop_diagnostics(
    model,
    X,
    y,
    sample_weight=None,
    offset=None,
    *,
    mode="refit",
    X_val=None,
    y_val=None,
    sample_weight_val=None,
    offset_val=None,
):
    """Drop-term diagnostics wrapper."""
    from superglm.diagnostics.term_diagnostics import (
        term_drop_diagnostics as _term_drop_diagnostics,
    )

    return _term_drop_diagnostics(
        model,
        X,
        y,
        sample_weight,
        offset,
        mode=mode,
        X_val=X_val,
        y_val=y_val,
        sample_weight_val=sample_weight_val,
        offset_val=offset_val,
    )


def spline_redundancy(model, X, sample_weight=None, *, offset=None):
    """Spline redundancy diagnostics."""
    from superglm.diagnostics.spline_checks import spline_redundancy as _spline_redundancy

    return _spline_redundancy(model, X, sample_weight, offset=offset)


def discretization_impact(model, X, y, sample_weight=None, **kwargs):
    """Analyse the impact of discretizing this fit's smooth terms.

    Spline and polynomial main effects into bins, and a
    continuous-by-continuous interaction onto the grid its rating-table
    block is sampled on."""
    from superglm.diagnostics.discretize import discretization_impact as _disc_impact

    return _disc_impact(model, X, y, sample_weight, **kwargs)
