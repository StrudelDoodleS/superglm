"""Actuarial reporting for fitted scalar random effects."""

from __future__ import annotations

import warnings
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm._lambda_box import fitted_lambda_box
from superglm._reporting_state import ReportingSupportState
from superglm.distributions import _VARIANCE_FLOOR, Binomial, Poisson
from superglm.features.random_effect import RandomEffect
from superglm.group_matrix import RandomEffectGroupMatrix
from superglm.inference.covariance import covariance_selected_diagonal
from superglm.links import LogLink, is_multiplicative, stabilize_eta
from superglm.model.fit_data_guard import FitGeometryGuard, require_unchanged_fit_data
from superglm.model.retired_state import retained_linear_state
from superglm.model.state_ops import _solver_space_working_weights
from superglm.solvers._structured.state import (
    StructuredLevelSupport,
    StructuredLinearSystemState,
)
from superglm.solvers.working_rows import fisher_working_weights
from superglm.types import GroupSlice, PenaltyComponent

#: Effective degrees of freedom below which an estimated random effect is treated as collapsed
#: (flat-criterion stops leave 0.0001 to 0.01 EDF, while a small real spread leaves 0.1 or more).
COLLAPSED_EDF = 0.05


@dataclass(frozen=True)
class RandomEffectResult:
    """Variance-component summary and one row per fitted factor level."""

    name: str
    lambda_value: float
    phi: float
    tau_squared: float
    standard_deviation: float
    effective_df: float
    collapsed: bool
    at_lower_boundary: bool
    at_upper_boundary: bool
    table: pd.DataFrame
    diagnostics: dict[str, Any]

    @property
    def variance_component(self) -> float:
        """Alias for the random-effect variance ``phi / lambda``."""
        return self.tau_squared

    @property
    def smoothing_lambda(self) -> float:
        """Named alias for the fitted penalty multiplier."""
        return self.lambda_value


def vectorized_conditional_unpooled_effect(
    *,
    codes: NDArray,
    n_levels: int,
    y: NDArray,
    sample_weight: NDArray,
    base_eta: NDArray,
    distribution,
    link,
    initial: NDArray | None = None,
    max_iter: int = 100,
    tolerance: float = 1.0e-11,
) -> NDArray:
    """Solve every unpenalized conditional level update simultaneously."""
    codes = np.asarray(codes, dtype=np.intp)
    y = np.asarray(y, dtype=np.float64)
    sample_weight = np.asarray(sample_weight, dtype=np.float64)
    base_eta = np.asarray(base_eta, dtype=np.float64)
    if (
        codes.ndim != 1
        or y.shape != codes.shape
        or sample_weight.shape != codes.shape
        or base_eta.shape != codes.shape
    ):
        raise ValueError("unpooled-effect row arrays must be one-dimensional and aligned")
    if np.any((codes < 0) | (codes >= n_levels)):
        raise ValueError("unpooled-effect codes must refer to fitted levels")
    if np.any(sample_weight < 0.0) or not np.all(np.isfinite(sample_weight)):
        raise ValueError("sample_weight must be finite and non-negative")

    # The canonical Poisson/log case has an exact aggregate update. Keeping
    # this branch explicit makes the actuarial actual/expected identity exact,
    # including the meaningful -inf result for zero-actual levels.
    if isinstance(distribution, Poisson) and isinstance(link, LogLink):
        stable_base_eta = stabilize_eta(base_eta, link)
        expected = np.bincount(
            codes,
            weights=sample_weight * np.exp(stable_base_eta),
            minlength=n_levels,
        )
        actual = np.bincount(
            codes,
            weights=sample_weight * y,
            minlength=n_levels,
        )
        result = np.full(n_levels, np.nan, dtype=np.float64)
        positive_expected = expected > 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            result[positive_expected] = np.log(
                actual[positive_expected] / expected[positive_expected]
            )
        return result

    effects = (
        np.zeros(n_levels, dtype=np.float64)
        if initial is None
        else np.array(initial, dtype=np.float64, copy=True)
    )
    if effects.shape != (n_levels,):
        raise ValueError(f"initial must have shape ({n_levels},)")
    informed = (
        np.bincount(
            codes,
            weights=sample_weight,
            minlength=n_levels,
        )
        > 0.0
    )

    from superglm._family_link import working_mean

    # Safeguarded Newton: once both bounds are known, each level's score root lies in
    # [low, high] (score > 0 at low, score < 0 at high). Fall back to bisection whenever a
    # Newton step leaves [low, high] or shrinks by less than half. A level whose score never
    # changes sign has no finite unpooled effect (all responses sit on one boundary).
    low, high = np.full(n_levels, -np.inf), np.full(n_levels, np.inf)
    update = np.full(n_levels, np.inf)
    for _ in range(max_iter):
        eta = stabilize_eta(base_eta + effects[codes], link)
        mu = working_mean(distribution, link, eta)
        variance = np.maximum(distribution.variance(mu), _VARIANCE_FLOOR)
        derivative = link.deriv_inverse(eta)
        score = np.bincount(
            codes,
            weights=sample_weight * (y - mu) * derivative / variance,
            minlength=n_levels,
        )
        information = np.bincount(
            codes,
            weights=fisher_working_weights(
                distribution=distribution,
                link=link,
                mu=mu,
                eta=eta,
                sample_weight=sample_weight,
                dmu_deta=derivative,
                variance=variance,
            ),
            minlength=n_levels,
        )
        valid = informed & np.isfinite(score) & np.isfinite(information) & (information > 0.0)
        low = np.where(valid & (score > 0.0), effects, low)
        high = np.where(valid & (score < 0.0), effects, high)
        before, update = np.abs(update), np.zeros(n_levels, dtype=np.float64)
        update[valid] = score[valid] / information[valid]
        reached = effects + update
        halve = np.isfinite(low) & np.isfinite(high)
        halve &= (reached < low) | (reached > high) | (np.abs(update) > 0.5 * before)
        update[halve] = 0.5 * (low[halve] + high[halve]) - effects[halve]
        effects[valid] += update[valid]
        if np.max(np.abs(update[valid]), initial=0.0) <= tolerance:
            break
    else:
        moving = np.abs(update) > 1.0e-6 * np.abs(effects)  # Larger than floating-point noise.
        effects[moving & np.isinf(low) & (update < 0.0)] = -np.inf
        effects[moving & np.isinf(high) & (update > 0.0)] = np.inf
    if isinstance(distribution, Binomial) and isinstance(link, LogLink):
        # Under a log link, probabilities cannot exceed 1 (eta <= 0), so each level's
        # effect cannot exceed ``-base_eta`` on any of its positive-weight rows.
        own = sample_weight > 0.0
        np.minimum.at(effects, codes[own], -base_eta[own])

    effects[~informed] = np.nan
    return effects


def _resolve_random_effect(model, name: Hashable) -> tuple[GroupSlice, RandomEffect]:
    matches: list[tuple[GroupSlice, RandomEffect]] = []
    for group in model._groups:
        if group.name != name and group.feature_name != name:
            continue
        spec = model._specs.get(group.feature_name)
        if isinstance(spec, RandomEffect):
            matches.append((group, spec))
    if not matches:
        raise KeyError(f"No fitted RandomEffect term named {name!r}.")
    if len(matches) > 1:
        raise ValueError(f"RandomEffect name {name!r} is ambiguous.")
    return matches[0]


def _spread_component(model, group: GroupSlice) -> PenaltyComponent:
    lambdas = getattr(model, "_reml_lambdas", None)
    penalties = getattr(model, "_reml_penalties", None)
    if lambdas is None or penalties is None:
        raise RuntimeError("random_effects() requires a fit_reml() result")
    matching = [
        component
        for component in penalties
        if component.group_name == group.name and component.penalty_kind == "identity"
    ]
    if len(matching) != 1:
        raise RuntimeError(
            f"RandomEffect term {group.name!r} does not have one identity REML component."
        )
    return matching[0]


def _support_from_retained_design(
    model,
    group: GroupSlice,
) -> StructuredLevelSupport | None:
    if model._dm is None or model._fit_weights is None:
        return None
    group_index = model._groups.index(group)
    group_matrix = model._dm.group_matrices[group_index]
    if not isinstance(group_matrix, RandomEffectGroupMatrix):
        return None
    working_weights = _solver_space_working_weights(model)
    return StructuredLevelSupport(
        count=np.bincount(
            group_matrix.codes,
            minlength=group_matrix.n_levels,
        ),
        fit_weight=np.bincount(
            group_matrix.codes,
            weights=model._fit_weights,
            minlength=group_matrix.n_levels,
        ),
        information=group_matrix.rmatvec(working_weights),
    )


def _stored_support(model, group: GroupSlice) -> StructuredLevelSupport | None:
    reporting = getattr(model, "_reporting_support_state", None)
    if isinstance(reporting, ReportingSupportState):
        support = reporting.support_totals.get(group.name)
        if isinstance(support, StructuredLevelSupport):
            return support
    state = retained_linear_state(model)
    if isinstance(state, StructuredLinearSystemState):
        support = state.support_totals.get(group.name)
        if support is not None:
            return support
    return _support_from_retained_design(model, group)


def _reporting_rows(
    model,
    group: GroupSlice,
    spec: RandomEffect,
    *,
    X,
    y,
    sample_weight,
    offset,
) -> tuple[NDArray, NDArray, NDArray, NDArray] | None:
    explicit = any(value is not None for value in (X, y, sample_weight, offset))
    if explicit and (X is None or y is None):
        raise ValueError("X and y must be supplied together for random-effect row diagnostics.")

    if X is None:
        if model._fit_X_ref is None or model._fit_y_ref is None or model._fit_weights is None:
            return None
        require_unchanged_fit_data(model, model._fit_X_ref, model._fit_y_ref)
        X = model._fit_X_ref
        y = model._fit_y_ref
        sample_weight = model._fit_weights
        offset = model._fit_offset

    frame = as_eager_frame(X)
    feature_name = group.feature_name
    codes = spec._prediction_codes(frame.column_array(feature_name))
    if np.any(codes < 0):
        raise ValueError("random-effect reporting rows contain unseen fitted levels")
    y_values = np.asarray(y, dtype=np.float64)
    n = len(codes)
    if y_values.shape != (n,):
        raise ValueError("y must be one-dimensional and match X")
    weights = (
        np.ones(n, dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )
    if weights.shape != (n,):
        raise ValueError("sample_weight must be one-dimensional and match X")
    from superglm.model.input_validation import check_offset_index, rows_of

    check_offset_index(offset, frame)
    offset_values = (
        np.zeros(n, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64)
    )
    if offset_values.shape != (n,):
        raise ValueError("offset must be one-dimensional and match X")
    if explicit:
        y_values, weights = rows_of(model, y_values, weights)
        guard = getattr(model, "_fit_geometry_guard", None)
        if not isinstance(guard, FitGeometryGuard) or not guard.matches_training(
            frame,
            y_values,
            weights,
            offset_values,
            own_frame=X is model._fit_X_ref,
        ):
            raise ValueError(
                "random-effect reporting rows must reproduce fitted training rows, "
                "response, sample_weight, and offset; out-of-time evaluation "
                "diagnostics are not supported by random_effects()."
            )
    eta = model._predict_eta_exact(
        frame,
        offset=offset_values,
        random_effects="conditional",
        fitted=True,
    )
    base_eta = eta - model.result.beta[group.sl][codes]
    return codes, y_values, weights, base_eta


def random_effect_result(
    model,
    name: Hashable,
    *,
    exposure: NDArray | None = None,
    X=None,
    y: NDArray | None = None,
    sample_weight: NDArray | None = None,
    offset: NDArray | None = None,
) -> RandomEffectResult:
    """Build a compact actuarial report for one fitted random effect."""
    if model._result is None:
        raise RuntimeError("random_effects() requires a fitted model")
    group, spec = _resolve_random_effect(model, name)
    component = _spread_component(model, group)
    lambda_value = float(model._reml_lambdas[component.name])
    from superglm._weight_units import scale_penalties, standard_errors
    from superglm.model.reml_finalize import (
        variance_component,
        variance_component_scale,
        warn_overstated_spread,
    )
    from superglm.model.separated_levels import level_flags
    from superglm.model.state_ops import unscaled_covariance

    solver = model._solver_pirls_result()
    scale = variance_component_scale(model, component)
    phi = float(scale.phi)
    solver_lambda = scale_penalties(lambda_value, solver.weight_exponent)
    tau_squared = variance_component(scale, lambda_value, solver.weight_exponent)
    box = fitted_lambda_box(model)
    at_lower_boundary = box.side(lambda_value) == "floor"
    at_upper_boundary = box.side(lambda_value) == "ceiling"
    effective_df = float((model._group_edf or {}).get(group.name, np.nan))
    policy = spec._lambda_policy
    # A user-fixed smoothing parameter was not estimated, so do not mark it as collapsed.
    flat = effective_df < COLLAPSED_EDF and not (policy and policy.mode == "fixed")
    collapsed = at_upper_boundary or flat
    if at_upper_boundary:
        warnings.warn(
            f"RandomEffect term {group.name!r} is collapsed at the upper lambda boundary.",
            UserWarning,
            stacklevel=3,
        )
    elif flat:
        warnings.warn(
            f"RandomEffect term {group.name!r} is collapsed: no spread between levels was found "
            f"(effective degrees of freedom {effective_df:.2g}), so its tau_squared understates level spread.",
            UserWarning,
            stacklevel=3,
        )

    support = _stored_support(model, group)
    if support is None:
        raise RuntimeError(
            f"RandomEffect support for {group.name!r} is unavailable; refit with "
            "retain_fit_state=True or direct_solve='structured'."
        )
    rows = _reporting_rows(
        model,
        group,
        spec,
        X=X,
        y=y,
        sample_weight=sample_weight,
        offset=offset,
    )
    if rows is None:
        if support.unpooled_effect is None:
            raise RuntimeError(
                "Training rows were released and unpooled effects were not precomputed; "
                "supply X and y (plus the original sample_weight and offset when used)."
            )
        codes = None
        unpooled = np.asarray(support.unpooled_effect, dtype=np.float64)
        count = np.asarray(support.count)
        fit_weight = np.asarray(support.fit_weight)
    else:
        codes, y_values, weights, base_eta = rows
        count = np.bincount(codes, minlength=len(spec._levels))
        fit_weight = np.bincount(
            codes,
            weights=weights,
            minlength=len(spec._levels),
        )
        unpooled = vectorized_conditional_unpooled_effect(
            codes=codes,
            n_levels=len(spec._levels),
            y=y_values,
            sample_weight=weights,
            base_eta=base_eta,
            distribution=model._distribution,
            link=model._link,
            initial=model.result.beta[group.sl],
        )

    if exposure is None:
        exposure_total = np.full(len(spec._levels), np.nan, dtype=np.float64)
    else:
        exposure_values = np.asarray(exposure, dtype=np.float64)
        if exposure_values.ndim != 1:
            raise ValueError("exposure must be one-dimensional")
        if codes is None:
            raise ValueError(
                "exposure aggregation requires X after row-scale fit state has been released"
            )
        if exposure_values.shape != codes.shape:
            raise ValueError("exposure must have the same length as X")
        exposure_total = np.bincount(
            codes,
            weights=exposure_values,
            minlength=len(spec._levels),
        )

    inference = model._fit_inference_info
    active_group = next(
        (active for active in inference["active_groups"] if active.name == group.name),
        None,
    )
    if active_group is None:
        raise RuntimeError(f"RandomEffect term {group.name!r} is absent from fitted inference.")
    augmented_indices = np.arange(
        1 + active_group.start,
        1 + active_group.end,
        dtype=np.intp,
    )
    inverse_diagonal = covariance_selected_diagonal(unscaled_covariance(model), augmented_indices)
    posterior_se = standard_errors(inverse_diagonal, solver)
    separated, _ = level_flags(
        model._groups, model._specs, model._interaction_specs, name, spec._levels
    )
    if separated is not None:  # Separated levels have no finite estimate or standard error.
        posterior_se = np.where(separated, np.nan, posterior_se)

    information = np.asarray(support.information, dtype=np.float64)
    with np.errstate(invalid="ignore"):  # 0 / 0 when a level is held out with zero smoothing.
        credibility = information / (information + solver_lambda)
    if not collapsed:
        warn_overstated_spread(model, group.name, [component], credibility)
    credibility_violation = bool(
        np.any(credibility < -1.0e-10) or np.any(credibility > 1.0 + 1.0e-10)
    )
    effect = np.asarray(model.result.beta[group.sl], dtype=np.float64)
    relativity = (
        np.exp(effect)
        if is_multiplicative(model._link)
        else np.full(effect.shape, np.nan, dtype=np.float64)
    )
    has_information = np.isfinite(information) & (information > 0.0)
    finite = (
        np.isfinite(unpooled)
        & np.isfinite(effect)
        & np.isfinite(posterior_se)
        & np.isfinite(credibility)
    )

    table = pd.DataFrame(
        {
            "level": spec._levels,
            "count": count.astype(np.int64, copy=False),
            "fit_weight": fit_weight,
            "exposure": exposure_total,
            "unpooled_effect": unpooled,
            "effect": effect,
            "relativity": relativity,
            "posterior_se": posterior_se,
            "credibility": credibility,
            "shrinkage": 1.0 - credibility,
            "finite": finite,
            "has_information": has_information,
            "collapsed": np.full(len(effect), collapsed, dtype=bool),
        }
    )
    diagnostics = {
        "credibility_out_of_bounds": credibility_violation,
        "unpooled_finite": bool(np.all(np.isfinite(unpooled))),
        "n_levels_without_information": int(np.count_nonzero(~has_information)),
        "lambda_lower_bound": box.floor,
        "lambda_upper_bound": box.ceiling,
        "backend": getattr(model.result, "direct_backend", None),
        "fallback_reason": getattr(model.result, "direct_fallback_reason", None),
        "row_source": "fit",
    }
    return RandomEffectResult(
        name=group.name,
        lambda_value=lambda_value,
        phi=phi,
        tau_squared=tau_squared,
        standard_deviation=float(
            standard_errors(1.0 / solver_lambda, scale)
            if solver.weight_exponent and lambda_value
            else np.sqrt(tau_squared)
        ),
        effective_df=effective_df,
        collapsed=collapsed,
        at_lower_boundary=at_lower_boundary,
        at_upper_boundary=at_upper_boundary,
        table=table,
        diagnostics=diagnostics,
    )


__all__ = [
    "RandomEffectResult",
    "random_effect_result",
    "vectorized_conditional_unpooled_effect",
]
