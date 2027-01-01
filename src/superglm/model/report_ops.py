"""Model report and reconstruction helpers."""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any, cast

import numpy as np
import scipy.linalg

from superglm.diagnostics.convergence import (
    coefficient_nonconvergence_message,
    ncv_bound_message,
    ncv_loss_message,
    search_nonconvergence_message,
    stop_report,
)
from superglm.diagnostics.separation import left_out_notes
from superglm.distributions import scale_is_known
from superglm.features._stretch import stretch_texts
from superglm.features.hand_drawn import drawn_on, point_change
from superglm.features.missing import LEVEL
from superglm.features.points import points_of
from superglm.inference._term_helpers import (
    ordered_level_fit,
    spline_group_enrichment,
    spline_groups,
)
from superglm.inference._term_model_ops import _requires_reml_term_names
from superglm.inference._term_types import MissingLevel, blank_notes
from superglm.inference.covariance import covariance_selected_diagonal
from superglm.inference.summary import _CoefRow
from superglm.model import fit_method
from superglm.model.fit_state import (
    edited_statistics_fallback_note,
    edited_statistics_unavailable,
    fitted_lambda2,
    fitted_penalty,
)
from superglm.model.separated_levels import separated_labels
from superglm.penalties.base import selection_shrunk_group_names
from superglm.profiling._reporting import (
    cached_tweedie_profile_ci,
    reported_size,
    tweedie_profile_report_identity,
)
from superglm.solvers.rank import SHARED_RANK_POLICY, selected_group_name_set
from superglm.terms import TermResults
from superglm.types import GroupSlice, reported_groups


def _scale_info(res) -> dict:
    """The two published scales and their estimators, for the summary."""
    from superglm._weight_units import likelihood_scale
    from superglm.solvers.dispersion import likelihood_scale_method, scale_method

    return {
        "phi_method": scale_method(res),
        "phi_likelihood": likelihood_scale(res).phi,
        "phi_likelihood_method": likelihood_scale_method(res),
        "pearson_divisor_ratio": res.pearson_divisor_ratio,
    }


def _terminal_stop(model, res) -> tuple[str | None, str | None]:
    """The last fitting stage's stop and its non-convergence note: the smoothing search's,
    in the words of its own method, when smoothing was searched, otherwise the coefficient
    fit's."""
    criterion = fit_method.search_criterion(model)
    if criterion is None:
        return getattr(res, "termination_reason", None), coefficient_nonconvergence_message(res)
    search = model._reml_result
    return search.termination_reason, search_nonconvergence_message(criterion, search)


def _standardized_column(matrix, index, positive, weights, sqrt_weights):
    """A centred, unit-norm column in the training sample's weight units."""
    unit = np.zeros(matrix.shape[1])
    unit[index] = 1.0
    values = matrix.matvec(unit)[positive]
    maximum = np.max(np.abs(values), initial=0.0)
    if maximum == 0.0:
        return None
    with np.errstate(under="ignore"):
        # Power-of-two scaling, then two weighted centring passes: the second
        # removes the first's rounding, and no single row sets the centre.
        values = np.ldexp(values, -np.frexp(maximum)[1])
        values = values - np.dot(weights, values)
        values -= np.dot(weights, values)
        values *= sqrt_weights
        maximum = np.max(np.abs(values))
        if maximum == 0.0:
            return None
        values /= maximum
        return values / np.linalg.norm(values)


def _null_pairs(basis: np.ndarray, rcond: float) -> list[tuple[int, int]]:
    """Row pairs ``(i, j)`` that alone carry a direction of ``span(basis)``.

    Independent of the basis chosen for that span. A pair qualifies when the
    unit null vector closest to its two coordinates, ``w = Q u`` with ``u``
    the top right singular vector of ``Q[[i, j]]``, has every other entry
    within ``rcond`` of its larger pair entry and both pair entries above it.
    ``w`` is formed directly, so no ``1 - s**2`` cancellation enters.
    """
    Q = np.linalg.qr(basis, mode="reduced")[0]
    row_sq = np.einsum("ij,ij->i", Q, Q)
    # a column that is a null direction by itself pairs with nothing
    loaded = np.flatnonzero(
        (row_sq > rcond**2 * np.max(row_sq, initial=0.0)) & (row_sq < 1.0 - 1e-6)
    )
    R = Q[loaded]
    # The pair's top squared singular value, at most a + b + 2|c|, must be 1.
    reach = row_sq[loaded, None] + row_sq[None, loaded] + 2.0 * np.abs(R @ R.T)
    pairs = []
    for a, b in zip(*np.nonzero(np.triu(reach >= 1.0 - 1e-6, k=1)), strict=True):
        i, j = int(loaded[a]), int(loaded[b])
        w = Q @ np.linalg.svd(Q[[i, j]])[2][0]
        top, low = sorted((abs(w[i]), abs(w[j])), reverse=True)
        rest = np.abs(np.delete(w, [i, j]))
        if np.max(rest, initial=0.0) <= rcond * top and low > rcond * top:
            pairs.append((i, j))
    return pairs


def _rank_dependencies(model, result, specs) -> tuple[list, list]:
    """Name supports of fitted data-rank directions, and read genuine pairs only."""
    rank = getattr(result, "rank_info", None)
    if rank is None or rank.data.rank == rank.data.width:
        return [], []
    data = rank.data
    equilibrated = getattr(data, "equilibrated_null_basis", None)
    null = data.parameter_null_basis if equilibrated is None else equilibrated
    if null is None:
        return [], []

    from superglm.reml.identified import coefficient_labels

    groups = {column: group for group in model._groups for column in range(group.start, group.end)}
    dependencies: list[list[str]] = []
    with np.errstate(under="ignore"):
        scaled = null if equilibrated is not None else null * data.column_scale[:, None]
        pairs = {
            tuple(sorted((int(rank.selected_columns[i]), int(rank.selected_columns[j]))))
            for i, j in _null_pairs(scaled, SHARED_RANK_POLICY.factor_rcond)
        }
        for direction in null.T:
            # The rank cut is in equilibrated coordinates. Use the same scale
            # before deciding which entries of a discarded direction to name.
            load = np.abs(direction if equilibrated is not None else direction * data.column_scale)
            active = load > SHARED_RANK_POLICY.factor_rcond * np.max(load, initial=0.0)
            columns = tuple(int(i) for i in rank.selected_columns[active])
            if len(columns) < 2:
                continue
            terms = list(dict.fromkeys(groups[i].feature_name for i in columns))
            if terms not in dependencies:
                dependencies.append(terms)

    aliases: list[dict] = []
    if pairs and model._dm is not None and model._fit_weights is not None:
        matrices = dict(zip((g.name for g in model._groups), model._dm.group_matrices, strict=True))
        positive = model._fit_weights > 0.0
        weights = model._fit_weights[positive]
        with np.errstate(under="ignore"):
            weights = weights / np.max(weights)
            weights /= np.sum(weights)
            roots = np.sqrt(weights)
        for left, right in sorted(pairs):
            x, y = (
                _standardized_column(
                    matrices[groups[i].name], i - groups[i].start, positive, weights, roots
                )
                for i in (left, right)
            )
            if x is not None and y is not None:
                aliases.append(
                    {
                        "columns": list(coefficient_labels(model._groups, (left, right), specs)),
                        "correlation": float(np.clip(np.dot(x, y), -1.0, 1.0)),
                    }
                )
    return dependencies, aliases


def _separation_report(result, specs, interactions) -> dict:
    levels = {
        name: list(labels) for name, spec in specs.items() if (labels := separated_labels(spec))
    }
    cells, ranges = {}, {}
    for name, spec in interactions.items():
        if labels := separated_labels(spec):
            cells[name] = [list(cell) for cell in labels]
        if separated := getattr(spec, "_separated_levels", ()):
            levels[name] = [spec._levels[code] for code in separated]
        if held := getattr(spec, "_separated_ranges", None):
            ranges[name] = [
                {"level": level, "low": low, "high": high} for level, (low, high) in held.items()
            ]
        if curves := getattr(spec, "_separated_curves", ()):
            ranges[name] = [asdict(curve) for curve in curves]
    for name, spec in specs.items():
        if curves := getattr(spec, "_separated_curves", ()):
            ranges[name] = [asdict(curve) for curve in curves]
    return {
        "levels": levels,
        "cells": cells,
        "ranges": ranges,
        "runtime_message": getattr(result, "separation_message", None),
        "runtime_terms": list(getattr(result, "separation_groups", ()) or ()),
    }


def diagnostics(model) -> dict[str, Any]:
    """Per-group diagnostics and the scalar convergence report under `_model`.

    Initial precision findings include zero-based example rows, counts for
    row events, and the minimum and maximum values for wide spreads.
    Smoothing evidence describes the search's last test, before any final
    coefficient refit. Objective roundoff describes formation of the
    objective from its computed terms. Pair correlations use the fitted
    design on training rows, weighted by sample weight.
    """
    from superglm.features.spline import _SplineBase

    res = model.result
    group_edf = model._group_edf
    reml_lam = getattr(model, "_reml_lambdas", None)
    # design §3.9: the slopes a REML fit flagged weakly identified and kept, with those a
    # direction in the window about its rank cut touches
    reml_profile = getattr(model, "_reml_profile", None) or {}
    weak_indices = sorted(
        {
            *(reml_profile.get("reml_weakly_identified", ()) or ()),
            *(reml_profile.get("reml_near_cut_slopes", ()) or ()),
        }
    )
    penalty = fitted_penalty(model)
    lambda2 = fitted_lambda2(model)
    selected_names = selected_group_name_set(res, model._groups, penalty=penalty)

    out = {}
    for g in reported_groups(model._groups):
        bg = res.beta[g.sl]
        entry: dict[str, Any] = {
            "active": g.name in selected_names,
            "group_norm": float(np.linalg.norm(bg)),
            "n_params": g.size,
        }
        spec = model._specs.get(g.feature_name)
        if isinstance(spec, _SplineBase):
            entry.update(spline_group_enrichment(g.name, spec, group_edf, reml_lam, lambda2))
        entry["weakly_identified"] = [
            int(index) - g.start for index in weak_indices if g.start <= int(index) < g.end
        ]
        out[g.name] = entry
    termination_reason, convergence_note = _terminal_stop(model, res)
    out["_model"] = {
        "intercept": res.intercept,
        "deviance": res.deviance,
        "phi": res.phi,
        "phi_likelihood": _scale_info(res)["phi_likelihood"],
        "effective_df": res.effective_df,
        "n_iter": (
            model._reml_result.n_reml_iter
            if getattr(model, "_reml_result", None) is not None
            else res.n_iter
        ),
        "converged": (
            model._reml_result.converged
            if getattr(model, "_reml_result", None) is not None
            else res.converged
        ),
        "termination_reason": termination_reason,
        "convergence_note": convergence_note,
        "lambda1": penalty.lambda1,
        "weakly_identified": list(reml_profile.get("reml_weakly_identified_labels", ()) or ()),
        "excluded_from_smoothing_selection": list(
            reml_profile.get("reml_laplace_excluded_labels", ()) or ()
        ),
    }
    if fit_method.search_criterion(model) == "ncv":
        # A held-out search names its method beside its verdict, and the terms it left on a bound.
        out["_model"]["smoothing_search"] = fit_method.method_of(model)
        out["_model"]["smoothing_bound_note"] = ncv_bound_message(model._reml_result)
    statistics_reason = edited_statistics_unavailable(model)
    if statistics_reason is not None:
        out["_model"]["fit_statistics_unavailable"] = statistics_reason
    # rows a direction the factorization truncated moves (binomial/log,
    # ``mode_score.truncated_direction_ratio``): at their own maximum, not
    # certifiable at float64 precision, or rising towards the boundary,
    # probability 1, along it (the fit is not converged in either of those)
    from superglm.reml.identified import coefficient_labels

    records = getattr(res, "truncated_directions", ()) or ()
    specs = {**model._specs, **model._interaction_specs}
    precision = (getattr(model, "_last_fit_meta", None) or {}).get("initial_precision", {})
    out["_model"]["initial_precision"] = {
        kind: dict(finding) for kind, finding in precision.items()
    }
    dependencies, aliases = _rank_dependencies(model, res, specs)
    reml = getattr(model, "_reml_result", None)
    refit_reason = (
        getattr(reml, "terminal_refit_termination", None)
        if termination_reason != "coefficients_revised"
        else None
    )
    out["_model"]["convergence"] = {
        "smoothing": None if reml is None else stop_report(reml, smoothing=True),
        "coefficients": stop_report(model._solver_pirls_result(), refit_reason=refit_reason),
        "rank_dependencies": dependencies,
        "near_aliases": aliases,
        "separation": _separation_report(res, model._specs, model._interaction_specs),
    }
    for key, keep in (
        ("weakly_identified_rows", lambda record: record.at_maximum),
        ("unresolved_rows", lambda record: not record.at_maximum and not record.boundary),
        ("boundary_rows", lambda record: record.boundary),
    ):
        out["_model"][key] = [
            {
                "rows": list(record.rows),
                "row_count": record.row_count,
                "coefficients": list(coefficient_labels(model._groups, record.columns, specs)),
                "information_ratio": record.information_ratio,
                # judged at an iterate before the one returned: history
                "earlier": bool(getattr(record, "earlier", False)),
                # the basis could not show whether the direction moves rows
                "unresolved_basis": bool(getattr(record, "unresolved_basis", False)),
            }
            for record in records
            if keep(record)
        ]
    smoothing = reml_profile.get("reml_smoothing_identification") or getattr(
        getattr(model, "_reml_result", None), "smoothing_identification", None
    )
    if smoothing:
        # a REML or NCV fit with about as many coefficients as observations
        # (``SmoothingIdentificationWarning``)
        out["_model"]["smoothing_identification"] = dict(smoothing)
    if out["_model"]["weakly_identified"]:
        from superglm.reml.identified import WEAK_IDENTIFICATION_NOTE

        out["_model"]["weakly_identified_note"] = WEAK_IDENTIFICATION_NOTE
    return out


def how_fitted(model) -> dict[str, Any]:
    """Return the summary-header fit entries: method, selection penalty, stopping state and notes.

    ``report_notes`` lists footer notes stating where factors with per-level numeric slopes are
    evaluated and naming any sets of terms the training rows cannot tell apart.
    """
    from superglm.features.interaction import average_note
    from superglm.inference.prediction_errors import glm_repeated_terms
    from superglm.inference.undetermined import repeated_note

    said = [average_note(name, model._interaction_specs) for name in model._specs]
    said += [repeated_note(terms) for terms in glm_repeated_terms(model)]
    penalty = fitted_penalty(model)
    if penalty.lambda1 == 0:
        penalty_name = "None"
    else:
        penalty_name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", type(penalty).__name__)

    has_select = any(
        getattr(model._specs.get(g.feature_name), "select", False) for g in model._groups
    )
    penalty_abbrevs: dict[str, str] = {}
    if has_select:
        short = {"Group Lasso": "GL", "Sparse Group Lasso": "SGL", "Group Elastic Net": "GEN"}
        abbrev = short.get(penalty_name)
        if abbrev is not None:
            penalty_abbrevs[abbrev] = penalty_name
            penalty_name = abbrev
        penalty_abbrevs["SEL"] = "double penalty selection (Wood, 2011)"
        penalty_name += " + SEL"

    meta = model._last_fit_meta or {}
    method_parts = [fit_method.traits_of(model).summary_label]
    if meta.get("discrete"):
        method_parts.append("discrete")

    reml = getattr(model, "_reml_result", None)
    stopped = model.result if reml is None else reml
    return {
        "penalty": penalty_name,
        "penalty_abbrevs": penalty_abbrevs,
        "method": ", ".join(method_parts),
        "lambda1": penalty.lambda1,
        "converged": stopped.converged,
        "n_iter": stopped.n_iter if reml is None else stopped.n_reml_iter,
        "report_notes": [f"{note}." for note in said if note],
    }


def summary(
    model,
    alpha: float = 0.05,
    detail: str = "compact",
    level_display: str = "expanded",
    *,
    covariance=None,
):
    """Rich model summary with coefficient table (statsmodels-style)."""
    from superglm.inference.coef_tables import (
        build_basis_detail,
        build_coef_rows,
        rule_reach_record,
        term_test_bases,
    )
    from superglm.inference.information import (
        counted_parameters,
        ebic_term,
        information_criteria,
    )
    from superglm.inference.summary import ModelSummary
    from superglm.inference.summary_levels import (
        build_level_universes,
        build_summary_level_display,
        validate_level_display,
    )

    level_display = validate_level_display(level_display)

    statistics_reason = edited_statistics_unavailable(model)
    if statistics_reason is not None:
        raise RuntimeError(statistics_reason)
    if covariance is not None:
        from superglm.inference.sandwich import bound_covariance

        if model._fit_stats is None or model._result is None:
            raise RuntimeError("No fit stats — call fit() or fit_reml() first.")
        bound_covariance(model, covariance)

    cache = model._summary_cache
    if cache is None:
        cache = {}
        model._summary_cache = cache
    tw_pr = getattr(model, "_tweedie_profile_result", None)
    tweedie_identity = None if tw_pr is None else tweedie_profile_report_identity(tw_pr, alpha)
    # Read any cached REML profile or invert the cheap fixed-mean profile without refitting.
    nb_pr = getattr(model, "_nb_profile_result", None)
    sized = {} if nb_pr is None else reported_size(nb_pr, alpha)
    nb_identity = sized.get("nb_theta_ci"), sized.get("nb_theta_ci_status")
    key = (float(alpha), detail, level_display, tweedie_identity, nb_identity)
    if covariance is None:
        cached = cache.get(key)
        if cached is not None:
            return cached

    if model._fit_stats is None:
        raise RuntimeError("No fit stats — call fit() or fit_reml() first.")
    from superglm.model.fit_ops import _ensure_factor_smooth_levels_recorded

    _ensure_factor_smooth_levels_recorded(model)

    fs = model._fit_stats
    res = model.result
    edf = res.effective_df
    n = fs.n_obs
    ll = fs.log_likelihood
    from superglm.solvers.dispersion import (
        model_weight_semantics,
        observation_count,
    )

    likelihood_weights = getattr(model, "_fit_weights", None)
    # The fit records its own likelihood size, which is the only source that
    # survives ``retain_fit_state=False``: a released fit has no weights, and
    # standing in all-ones would report ``n`` for a prior-contract fit that
    # carried zero weights. The recomputation is the fallback for fits pickled
    # before the field existed.
    recorded_size = getattr(fs, "likelihood_size", None)
    if recorded_size is not None:
        likelihood_size = float(recorded_size)
    else:
        likelihood_size = observation_count(
            np.ones(n, dtype=np.float64) if likelihood_weights is None else likelihood_weights,
            weight_semantics=model_weight_semantics(model),
        )

    counted = counted_parameters(model, likelihood_size)
    criteria = information_criteria(ll, counted, likelihood_size)
    selected_names = selected_group_name_set(res, model._groups, penalty=fitted_penalty(model))
    n_active = len(selected_names)
    criteria["ebic"] = criteria["bic"] + ebic_term(len(model._groups), n_active)

    data = {
        "information_criteria": {
            "log_likelihood": ll,
            "null_log_likelihood": fs.null_log_likelihood,
            **criteria,
        },
        "deviance": {
            "deviance": res.deviance,
            "null_deviance": fs.null_deviance,
            "explained_deviance": fs.explained_deviance,
        },
        "fit": {
            "phi": res.phi,
            "phi_likelihood": _scale_info(res)["phi_likelihood"],
            "effective_df": edf,
            "aic_df": counted.aic_df,
            "pearson_chi2": fs.pearson_chi2,
            "n_obs": n,
            "n_active_groups": n_active,
        },
        "level_universes": TermResults(
            build_level_universes(model._specs, model._interaction_specs)
        ),
    }

    link_name = type(model._link).__name__
    if link_name.endswith("Link"):
        link_name = link_name[:-4]

    model_info = {
        "family": {"NegativeBinomial": "Neg. Binomial"}.get(
            type(model._distribution).__name__, type(model._distribution).__name__
        ),
        "link": link_name,
        **how_fitted(model),
        "n_obs": n,
        "effective_df": edf,
        **counted.summary_info(likelihood_size),
        # Named only where it can matter.  At unit weight the two contracts
        # publish the same numbers, so a row saying which one produced them
        # would be noise on the majority of summaries.
        "weight_semantics": (
            model_weight_semantics(model)
            if (
                fs.weighted
                if getattr(fs, "weighted", None) is not None
                else (likelihood_weights is not None and not np.all(likelihood_weights == 1.0))
            )
            else None
        ),
        # The scale this summary's standard errors read: 1 for a known-scale family,
        # whose ``fit_path`` result still carries Pearson's statistic in ``phi``.
        "phi": 1.0 if scale_is_known(model._distribution) else res.phi,
        **_scale_info(res),
        "pearson_chi2": fs.pearson_chi2,
        "deviance": res.deviance,
        "log_likelihood": ll,
        **criteria,
    }
    from superglm.inference.summary import shared_cell_row_notes

    model_info["shared_cell_rows"] = shared_cell_row_notes(model._interaction_specs)
    ranges = left_out_notes({**model._specs, **model._interaction_specs}, driven=True)
    model_info["left_out_rows"] = [f"{name}: {note}." for name, note in ranges.items()]
    add_change_points(model, data, model_info)
    termination_reason, convergence_note = _terminal_stop(model, res)
    if convergence_note is None and termination_reason == "converged_at_precision":
        convergence_note = (
            "Smoothing selection stopped at numerical precision. "
            "See model.diagnostics()['_model'] for the stopping test and objective evidence."
        )
    if convergence_note is not None:
        model_info["termination_reason"] = termination_reason
        model_info["convergence_note"] = convergence_note
    if fit_method.search_criterion(model) == "ncv":
        model_info["smoothing_bound_note"] = ncv_bound_message(model._reml_result)
        model_info["heldout_loss_note"] = ncv_loss_message(model._reml_result)
    editor_meta = getattr(model, "_editor_edits", None)
    if getattr(model, "_editor_inference_stale", False):
        model_info["editor_inference_stale"] = True
        model_info["editor_edited_terms"] = list((editor_meta or {}).get("terms", []))
        model_info["editor_message"] = (editor_meta or {}).get(
            "message",
            "Manual editor edits were applied; fitted inference is reference-only.",
        )
    fallback = edited_statistics_fallback_note(model)
    if fallback:
        model_info["editor_statistics_note"] = fallback

    offset_meta = getattr(model, "_editor_offset", None)
    if offset_meta is not None:
        model_info["editor_offset_terms"] = list(offset_meta.get("terms", []))
        model_info["editor_offset_message"] = offset_meta.get(
            "message",
            "Manual editor terms are fixed as an offset.",
        )

    # The editor marks a basis whose shape it chose (EDITOR_CHOSEN_SHAPE_ATTRIBUTE);
    # read by name so this layer never imports the editor.
    shape_terms = [name for name, spec in model._specs.items() if _editor_chose_shape(spec)]
    if shape_terms:
        model_info["editor_shape_terms"] = shape_terms

    if nb_pr is not None:
        model_info.update(sized)
        model_info["nb_profile_nll"] = nb_pr.nll

    if tw_pr is not None:
        ci, ci_status = cached_tweedie_profile_ci(tw_pr, alpha)
        model_info["tweedie_p"] = tw_pr.p_hat
        model_info["tweedie_p_ci"] = ci
        model_info["tweedie_p_ci_status"] = ci_status
        model_info["tweedie_phi"] = tw_pr.phi_hat
        model_info["tweedie_profile_nll"] = tw_pr.nll

    stretches = stretch_texts(model._interaction_specs)
    if stretches:
        data["stretches"] = stretches
    editor_inference_stale = bool(model_info.get("editor_inference_stale", False))
    if editor_inference_stale:
        coef_rows = _build_editor_stale_coef_rows(model)
        for row in coef_rows:
            row.stretch = stretches.get(row.group)
        _suppress_editor_inference(coef_rows)
        data["standard_errors"] = {"inference_stale": True}
        level_presentation = build_summary_level_display(
            coef_rows,
            specs=model._specs,
            groups=model._groups,
            level_display=level_display,
        )
        summary_obj = ModelSummary(
            data,
            model_info,
            coef_rows,
            alpha=alpha,
            detail=detail,
            level_presentation=level_presentation,
        )
        cache[key] = summary_obj
        return summary_obj

    reach = rule_reach_record(
        model._groups,
        model._specs,
        model._interaction_specs,
        rules_enforced=rules_enforced(model),
        placements=getattr(model, "_change_points", None),
    )
    if reach is not None:
        data["rule_reach"] = reach

    inf = model._fit_inference_info
    if covariance is not None:
        XtWX_inv_aug = covariance.covariance
        active_groups = list(covariance.active_groups)
        coef_estimable_override = covariance.coefficient_estimable
        contrast_estimable = intercept_centre = None
        model_info["standard_error_note"] = None
        model_info |= covariance.report_info
    else:
        active_groups = inf["active_groups"]
        coef_estimable_override = inf.get("coefficient_estimable")
        from superglm.model.state_ops import (
            fit_contrast_estimable,
            fit_intercept_centre,
            saved_standard_error_note,
            unscaled_covariance,
        )

        XtWX_inv_aug = unscaled_covariance(model)
        contrast_estimable = fit_contrast_estimable(model, inf)
        # read only beside a coefficient the mask leaves open (``contrast_determined``)
        intercept_centre = (
            None if np.all(inf["coefficient_estimable"]) else fit_intercept_centre(model, inf)
        )

        model_info["standard_error_note"] = saved_standard_error_note(
            model, inf["coefficient_estimable"]
        )
    known_scale = scale_is_known(model._distribution)
    from superglm._weight_units import solved_weights, standard_errors

    coef_rows = build_coef_rows(
        groups=model._groups,
        specs=model._specs,
        interaction_specs=model._interaction_specs,
        result=res,
        X_a=np.empty((0, 0)),
        W=inf["W"],
        XtWX_inv_aug=XtWX_inv_aug,
        active_groups=active_groups,
        known_scale=known_scale,
        group_edf_map=inf["group_edf_map"],
        reml_lambdas=getattr(model, "_reml_lambdas", None),
        lambda2=fitted_lambda2(model),
        n_obs=n,
        alpha=alpha,
        monotone_repairs=shape_repaired_feature_names(model),
        rules_enforced=rules_enforced(model),
        change_points=getattr(model, "_change_points", None),
        precomputed_R_a=inf["R_a"],
        precomputed_edf=inf["edf"],
        precomputed_edf1=inf["edf1"],
        test_bases=term_test_bases(model),
        closed_influence=inf.get("closed_influence"),
        fit_inverse=inf["XtWX_inv_aug"],
        coefficient_estimable_override=coef_estimable_override,
        selected_group_names=selected_names,
        group_matrices=model._dm.group_matrices if model._dm is not None else None,
        sample_weights=solved_weights(model._fit_weights, res),
        weight_semantics=model_weight_semantics(model),
        recorded_likelihood_size=likelihood_size,
        selection_shrunk_group_names=selection_shrunk_group_names(
            fitted_penalty(model), model._groups
        ),
        sandwich_covariance=covariance,
        contrast_estimable=contrast_estimable,
        intercept_centre=intercept_centre,
        shared_noise=None if covariance is not None else getattr(model, "_shared_noise", None),
        level_experience=inf.get("level_experience"),
    )
    _withhold_repaired_term_inference(coef_rows, shape_repaired_feature_names(model))
    add_blank_notes(model, coef_rows, model_info, alpha)
    if covariance is None:
        add_thin_factor_note(model, coef_rows, model_info)
        add_shared_noise(model, data, model_info)
    mark_binding_rules(model, coef_rows)
    mark_interaction_rules(model, coef_rows)

    se_dict: dict[str, np.ndarray] = {}
    se_raw_dict: dict[str, np.ndarray] = {}
    for g in model._groups:
        if g.name not in selected_names:
            se_dict[g.name] = np.zeros(g.size)
            se_raw_dict[g.name] = np.zeros(g.size)
        else:
            ag = next((a for a in active_groups if a.name == g.name), None)
            if ag is None:
                se_dict[g.name] = np.zeros(g.size)
                se_raw_dict[g.name] = np.zeros(g.size)
            else:
                augmented_indices = np.arange(
                    1 + ag.start,
                    1 + ag.end,
                    dtype=np.intp,
                )
                if covariance is not None:
                    # the result's own errors: blank where the fit determines nothing
                    se_vals = np.array(covariance.se[augmented_indices])
                    se_raw_dict[g.name] = se_vals
                    se_dict[g.name] = se_vals
                else:
                    # blank where the fit does not determine the coefficient, as the table
                    # and ``metrics().summary()`` are
                    shown = np.asarray(inf["coefficient_estimable"], dtype=bool)[g.sl]
                    # Raw standard errors use unit dispersion for row noise and group spreads alike.
                    raw, read = (
                        covariance_selected_diagonal(matrix, augmented_indices)
                        for matrix in (inf["XtWX_inv_aug"], XtWX_inv_aug)
                    )
                    se_raw_dict[g.name] = np.where(
                        shown, standard_errors(raw, res, raw=True), np.nan
                    )
                    se_dict[g.name] = np.where(shown, standard_errors(read, res), np.nan)

    if covariance is not None:
        data["standard_errors"] = {
            "coefficient_se": se_dict,
            "coefficient_se_raw": se_raw_dict,
            "coefficient_se_scale": "sandwich",
            "rendered_coefficient_se_scale": "sandwich",
            "covariance_method": covariance.cov_type,
            "covariance_label": covariance.method_label,
            "covariance_centered": covariance.centered,
            "covariance_correction": covariance.correction,
            "covariance_n_units": covariance.n_units,
            "covariance_n_clusters": covariance.n_clusters,
        }
    else:
        data["standard_errors"] = {
            "coefficient_se": se_dict,
            "coefficient_se_raw": se_raw_dict,
            "coefficient_se_scale": "clusters" if "clusters" in data else "fitted-family",
            "rendered_coefficient_se_scale": "clusters" if "clusters" in data else "fitted-family",
        }
    basis_detail = build_basis_detail(
        groups=model._groups,
        specs=model._specs,
        interaction_specs=model._interaction_specs,
        result=res,
        XtWX_inv_aug=XtWX_inv_aug,
        active_groups=active_groups,
        known_scale=known_scale,
        alpha=alpha,
        coefficient_estimable_override=coef_estimable_override,
        selected_group_names=selected_names,
        sandwich_covariance=covariance,
        shared_noise=None if covariance is not None else getattr(model, "_shared_noise", None),
    )
    _drop_repaired_basis_detail(basis_detail, model._groups, shape_repaired_feature_names(model))

    level_presentation = build_summary_level_display(
        coef_rows,
        specs=model._specs,
        groups=model._groups,
        level_display=level_display,
    )
    summary_obj = ModelSummary(
        data,
        model_info,
        coef_rows,
        alpha=alpha,
        detail=detail,
        basis_detail=basis_detail,
        level_presentation=level_presentation,
    )
    if covariance is None:
        cache[key] = summary_obj
    return summary_obj


def feature_groups(model, name: str) -> list[GroupSlice]:
    """Get all groups belonging to a feature."""
    return [g for g in model._groups if g.feature_name == name]


def _build_editor_stale_coef_rows(model) -> list[_CoefRow]:
    from superglm.features.interaction import (
        PolynomialCategorical,
        SplineCategorical,
        slopes_at_averages,
    )
    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.features.piecewise import Piecewise
    from superglm.inference._ordered_reference import ordered_reference_intercept

    intercept = ordered_reference_intercept(
        model.result.intercept,
        model.result.beta,
        model._feature_order,
        model._specs,
        model._groups,
        model._interaction_specs,
    )
    rows = [_CoefRow(name="Intercept", coef=intercept)]
    group_edf = getattr(model, "_group_edf", None)
    reml_lambdas = getattr(model, "_reml_lambdas", None)
    selected_names = selected_group_name_set(
        model.result,
        model._groups,
        penalty=fitted_penalty(model),
    )
    handled_ordered_features: set[str] = set()

    for g in cast(list[Any], reported_groups(model._groups)):
        beta_g = np.asarray(model.result.beta[g.sl], dtype=float)
        norm = float(np.linalg.norm(beta_g))
        active = g.name in selected_names
        spec = model._specs.get(g.feature_name) or model._interaction_specs.get(g.feature_name)
        edf = group_edf.get(g.name) if group_edf else None

        if isinstance(spec, OrderedCategorical):
            if g.feature_name in handled_ordered_features:
                continue
            handled_ordered_features.add(g.feature_name)

            feature_groups = [fg for fg in model._groups if fg.feature_name == g.feature_name]
            # Mirrors coef_tables: the smooth row describes the spline block,
            # while reconstruct() still needs the full-width coefficients.
            smooth_groups = spline_groups(feature_groups)
            beta_combined = np.concatenate([model.result.beta[fg.sl] for fg in feature_groups])
            beta_smooth = np.concatenate([model.result.beta[fg.sl] for fg in smooth_groups])
            feature_edf = (
                sum(group_edf.get(fg.name, 0.0) for fg in smooth_groups) if group_edf else None
            )
            raw = spec.reconstruct(beta_combined)
            if spec.basis_kind == "spline":
                metadata = spline_group_enrichment(
                    smooth_groups[0].name,
                    spec._spline,
                    group_edf,
                    reml_lambdas,
                    fitted_lambda2(model),
                )
                metadata["edf"] = feature_edf
                rows.append(
                    _CoefRow(
                        name=g.feature_name,
                        group=g.feature_name,
                        is_spline=True,
                        n_params=len(beta_smooth),
                        active=any(fg.name in selected_names for fg in smooth_groups),
                        group_norm=float(np.linalg.norm(beta_smooth)),
                        subgroup_type="ordered_spline",
                        **metadata,
                    )
                )
            else:
                # Piecewise/Polynomial inner basis: no smoothing parameter and
                # no spline enrichment to attach -- attaching the global ridge
                # as a "lambda" here is exactly the mislabelling the numeric
                # Piecewise branch below exists to prevent. Statistics stay
                # withheld on this whole path (editor-stale inference).
                rows.append(
                    _CoefRow(
                        name=g.feature_name,
                        group=g.feature_name,
                        is_spline=True,
                        n_params=len(beta_smooth),
                        active=any(fg.name in selected_names for fg in smooth_groups),
                        group_norm=float(np.linalg.norm(beta_smooth)),
                        subgroup_type=(
                            "ordered_piecewise"
                            if spec.basis_kind == "piecewise"
                            else "ordered_polynomial"
                        ),
                        edf=feature_edf,
                    )
                )
            # Mirrors coef_tables: match on the labels `reconstruct`
            # exported, not the string-coerced `spec._specials`, or a
            # non-str special (`specials=[9]` -> "9" vs level 9) reads
            # "smooth" on the editor-stale path too -- and the Fit word
            # matches the whole-term classification (a parametric-hosted
            # level is "piecewise"/"polynomial", never "smooth").
            special_labels = set(raw.get("special_levels") or ()) if spec.has_specials else None
            pinned_labels = set(raw.get("pinned_specials") or ())
            main_fit = "smooth" if spec.basis_kind == "spline" else spec.basis_kind
            for level in raw["levels"]:
                rows.append(
                    _CoefRow(
                        name=f"{g.feature_name}[{level}]",
                        group=g.feature_name,
                        coef=float(raw["level_log_relativities"][level]),
                        level_fit=ordered_level_fit(
                            level,
                            special_labels=special_labels,
                            pinned_labels=pinned_labels,
                            main_fit=main_fit,
                        ),
                    )
                )
            continue

        if g.subgroup_type == "points":
            rows.extend(
                _CoefRow(
                    name=f"{g.feature_name}[{point}]",
                    group=g.feature_name,
                    coef=size + point_change(drawn_on(spec), point),
                    point=point,
                )
                for point, size in zip(points_of(spec), beta_g.tolist(), strict=True)
            )
            continue

        if isinstance(spec, SplineCategorical | PolynomialCategorical):
            metadata = spline_group_enrichment(
                g.name,
                spec,
                group_edf,
                reml_lambdas,
                fitted_lambda2(model),
            )
            rows.append(
                _CoefRow(
                    name=g.name,
                    group=g.feature_name,
                    is_spline=True,
                    n_params=g.size,
                    active=active,
                    group_norm=norm,
                    subgroup_type=g.subgroup_type,
                    **metadata,
                )
            )
            continue

        if isinstance(spec, Piecewise):
            # Mirrors the `coef_tables` branch: one row per non-base knot, then
            # one whole-term row.  Without it the term falls to the generic tail
            # below, which is the spline fallback: every per-knot row disappears,
            # the surviving row is labelled "spline", and `spline_group_enrichment`
            # attaches `fitted_lambda2(model)` -- the global ridge -- as a
            # smoothing parameter on a term that has no penalty matrix at all.
            # The edited knot values are the whole point of an editor edit, and
            # they are exactly what that fallback drops from the console summary
            # and from the exported Summary sheet.
            knots = spec._knots
            for i, knot_index in enumerate(spec._non_base_indices):
                rows.append(
                    _CoefRow(
                        name=f"{g.name}[{float(knots[knot_index]):.10g}]",
                        group=g.name,
                        coef=float(beta_g[i]),
                    )
                )
            rows.append(
                _CoefRow(
                    name=g.name,
                    group=g.feature_name,
                    is_spline=True,
                    n_params=g.size,
                    active=active,
                    group_norm=norm,
                    # Same reason as in `coef_tables`: this names the row for what
                    # it is in both renderers, and keeps its fixed J+1 df out of
                    # the summary header's smooth bucket.
                    subgroup_type="piecewise",
                    edf=edf,
                )
            )
            continue

        non_base = getattr(spec, "_non_base", None)
        # Exact width match only: for every spec that reaches here the emitted
        # column count IS len(_non_base), and a mismatch must fail loudly
        # rather than silently truncate and mislabel coefficient rows.
        if non_base is not None and len(non_base) == g.size:
            added = slopes_at_averages(
                g.feature_name, model._interaction_specs, model._groups, model.result.beta
            )
            for i, level in enumerate(non_base):
                rows.append(
                    _CoefRow(
                        name=f"{g.name}[{level}]",
                        group=g.name,
                        coef=float(beta_g[i]) + added.get(level, 0.0),
                        edf=edf if i == 0 else None,
                    )
                )
            continue

        pairs = getattr(spec, "_pairs", None)
        if pairs is not None and len(pairs) >= g.size:
            for i, (lev1, lev2) in enumerate(pairs[: g.size]):
                rows.append(
                    _CoefRow(
                        name=f"{g.name}[{lev1}:{lev2}]",
                        group=g.name,
                        coef=float(beta_g[i]),
                        edf=edf if i == 0 else None,
                    )
                )
            continue

        if g.size == 1:
            rows.append(_CoefRow(name=g.name, group=g.name, coef=float(beta_g[0]), edf=edf))
            continue

        metadata = (
            spline_group_enrichment(
                g.name,
                spec,
                group_edf,
                reml_lambdas,
                fitted_lambda2(model),
            )
            if spec is not None
            else {}
        )
        rows.append(
            _CoefRow(
                name=g.name,
                group=g.feature_name,
                is_spline=True,
                n_params=g.size,
                active=active,
                group_norm=norm,
                subgroup_type=g.subgroup_type,
                **metadata,
            )
        )

    return rows


def add_shared_noise(model, data: dict, model_info: dict) -> None:
    """Populate ``data["clusters"]`` and header/footnote metadata for a ``cluster=`` summary."""
    shared = getattr(model, "_shared_noise", None)
    if shared is None:
        return
    data["clusters"] = {
        "column": shared.column,
        "labels": shared.labels,
        "horizon": shared.horizon,
        "noise": dict(shared.factors),
        "equal_clusters": dict(shared.carried),
    }
    model_info["shared_noise"] = {
        "column": shared.column,
        "labels": shared.labels,
        "horizon": shared.horizon,
        "searched": getattr(model, "_reml_result", None) is not None
        and fit_method.search_criterion(model) == "reml",
    }


def add_change_points(model, data: dict, model_info: dict) -> None:
    """What the fit found of its change points, to a summary's dictionary and its footer."""
    from superglm.model.change_point_ops import reports

    found = reports(model)
    if found:
        data["change_points"] = [report.to_dict() for report in found]
        model_info["change_point_notes"] = [" ".join(report.sentences) for report in found]


def add_blank_notes(model, rows: list[_CoefRow], model_info: dict, alpha: float) -> None:
    """Populate ``model_info["blank_notes"]`` with one footer note per opted-in term.

    Reads each fitted blank-row level and standard error from the formatted
    coefficient ``rows`` and delegates note formatting to ``blank_notes``.
    """
    import scipy.spatial
    from scipy.stats import norm

    from superglm._link_display import transform_for_link
    from superglm.features.interaction import slopes_at_averages
    from superglm.inference._term_types import critical_value

    ratio = transform_for_link(model._link).kind != "additive"  # Includes logit odds ratios.
    printed, read, reach, alone = {row.name: row for row in rows}, {}, {}, []
    shared = getattr(model, "_shared_noise", None)
    for name, spec in model._specs.items():
        # Blank rows serving as the base level have no separate non-base note.
        if getattr(spec, "_blank", None) is None or getattr(spec, "_base_level", 0) == LEVEL:
            continue
        beta, level = [model.result.beta[g.sl] for g in feature_groups(model, name)], None
        slopes = name, model._interaction_specs, model._groups, model.result.beta
        # Shift factor levels to their numeric slopes' averages (averaged blanks carry no slope).
        if spec._blank.fitted and (added := slopes_at_averages(*slopes)):
            beta = [beta[0] + np.array([added.get(level, 0.0) for level in spec._non_base])]
        reach[name] = norm.isf(alpha / 2.0)
        if spec._blank.fitted:
            row = printed[f"{name}[{LEVEL}]"]
            if row.interval_df is not None:
                reach[name] = critical_value(alpha, row.interval_df)
            own = cast(float, row.coef), row.se, reach[name]
            level = MissingLevel._of(spec, *own, beside=row.beside_average, ratio=ratio)
            column = feature_groups(model, name)[-1].end  # blank-row column (after intercept)
            if row.se is not None and np.isnan(row.se) and shared is not None:
                alone += [name] if shared.silent[column] else []
        read[name] = spec, level, np.concatenate(beta)
    counted = scale_is_known(model._distribution)
    notes = blank_notes(read, reach, counted=counted, alone=alone)
    if said := [f"{name}[{LEVEL}]: {note}." for name, note in notes.items() if note]:
        model_info["blank_notes"] = said


def add_thin_factor_note(model, rows: list[_CoefRow], model_info: dict) -> None:
    """Append a note to ``model_info['report_notes']`` for significant multi-coefficient tests on thin data.

    Flags each joint heading line with ``p < 0.05``, more than one tested
    coefficient, and fewer than 10 non-zero responses per tested coefficient
    (on non-Gaussian estimated-scale fits). Names ``drop1()`` only for main
    effects outside any interaction in models without variance-component terms.
    """
    held, thin = getattr(model._fit_stats, "nonzero", None) or np.inf, {}
    for line in (row.heading for row in rows if row.heading is not None):
        p, df = line.wald_p, line.ref_df or 0.0
        if p is not None and p < 0.05 and df > 1.5 and held < 10.0 * df:
            thin[line.group] = f"{line.group!r} ({held / df:.1f})"
    if thin:
        parents = {p for spec in model._interaction_specs.values() for p in spec.parent_names}
        own = [] if _requires_reml_term_names(model) else set(model._feature_order) - parents
        testable = ", ".join(repr(name) for name in thin if name in own)
        advice = f"Use drop1() to re-test {testable}. " if testable else ""
        model_info["report_notes"].append(
            f"The p-value and level standard errors can read too small for {', '.join(thin.values())}: "
            "non-zero responses per tested coefficient are shown in brackets, and about 10 are needed. "
            f"{advice}Pool thin levels or compare models on held-out data."
        )


def rules_enforced(model) -> bool:
    """False for a model last fitted by ``fit_path``, which fits every term without its rows."""
    return fit_method.traits_of(model).enforces_caps


def _rule_slack(model, name) -> tuple[np.ndarray, float]:
    """Return ``(slack, tolerance)`` for fit-time constraint rows on term ``name``.

    Includes linked interaction columns in ``A @ beta - b``; slacks at or below ``tolerance``
    are treated as binding within floating-point rounding.
    """
    beta = np.asarray(model.result.beta, dtype=np.float64)
    named = {group.name: beta[group.sl] for group in model._groups}
    slack, size = [np.zeros(0)], [np.array([abs(model.result.intercept)])]
    for group in model._groups:
        if group.feature_name == name and (rows := group.constraints) is not None:
            parts = [(rows.A, named[group.name]), *((A, named[at]) for at, A in rows.linked)]
            slack.append(sum(A @ b for A, b in parts) - rows.b)
            size.append(sum(np.abs(A) @ np.abs(b) for A, b in parts))
    return np.concatenate(slack), 1e-9 * float(np.max(np.concatenate(size)))


def mark_binding_rules(model, rows: list[_CoefRow]) -> None:
    """Record how many constraint checkpoints bind at the fit on each main term's rule rows.

    Skipped on ``fit_path`` results (which do not enforce constraints) and after hand edits.
    """
    if not rules_enforced(model) or getattr(model, "_editor_inference_stale", False):
        return
    for name in {row.group for row in rows if row.monotone_engine == "qp"}:
        slack, rounding = _rule_slack(model, name)
        if binding := int(np.count_nonzero(slack <= rounding)):
            for row in rows:
                if row.group == name:
                    row.monotone_rows, row.monotone_binding = len(slack), binding


def mark_interaction_rules(model, rows: list[_CoefRow]) -> None:
    """Put each interaction's own rules, and what they did to the fit, on its rows."""
    from superglm.features._interaction_rules import rules_outcome, rules_text
    from superglm.features.constraint import rules_of
    from superglm.inference.summary import NOT_ENFORCED_ON_PATH
    from superglm.links import is_multiplicative

    changes = (getattr(model, "_reml_profile", None) or {}).get("interaction_rule_changes", {})
    for name, ispec in model._interaction_specs.items():
        if not rules_of(ispec):
            continue
        slack, rounding = _rule_slack(model, name)
        if not rules_enforced(model):
            status = NOT_ENFORCED_ON_PATH
        elif np.any(slack < -rounding):
            status = "qp, not met"
        else:
            binding = int(np.count_nonzero(slack <= rounding))
            log_scale = is_multiplicative(model._link)
            status = f"qp, {rules_outcome(len(slack), binding, changes.get(name), log_scale)}"
        text = rules_text(ispec, model._specs)
        for row in rows:
            if row.group != name:
                continue
            if row.monotone is None:
                row.monotone, row.monotone_engine, row.monotone_held = text, status, True
            else:  # a parent's rule that reaches it, with that line's own mark to come
                row.monotone = f"{text} ({status}); {row.monotone}"


def shape_repaired_feature_names(model) -> dict:
    """Every feature whose published coefficients came out of a shape repair.

    ``_shape_repairs``, not ``_monotone_repairs``: the engine records a
    curvature repair only in the former, so reading the monotone dict alone
    left ``convex``/``concave`` repairs unmarked and un-withheld on every
    reporting surface.
    """
    repairs = getattr(model, "_shape_repairs", None)
    if repairs:
        return dict(repairs)
    return dict(getattr(model, "_monotone_repairs", None) or {})


def _withhold_repaired_term_inference(coef_rows, repaired_features) -> None:
    """Withhold the term statistics a shape repair invalidates.

    A post-fit repair projects the fitted curve onto the monotone or curvature
    cone. The projection is a CONSTRAINED estimator, and its reference
    distribution is not the unconstrained fit's: the effective dimension of a
    shape-restricted fit depends on the number of active cone edges, which is a
    random variable (Meyer & Woodroofe, "On the degrees of freedom in
    shape-restricted regression", *Ann. Statist.* 28(4):1083-1104, 2000), and
    the null distribution of the corresponding test is a mixture of betas --
    equivalently a chi-square mixture -- rather than the fixed-df chi-square
    the Wood test computes (Meyer, "Inference using shape-restricted regression
    splines", *Ann. Appl. Statist.* 2(3):1013-1033, 2008, Sec. 3). A binding
    repair is by definition on the boundary of the constrained parameter space,
    which is exactly where the constrained and unconstrained estimators are NOT
    asymptotically equivalent.

    The point estimate is fine and stays: projecting onto the cone is a weak
    L_p improvement whatever produced the original estimate (Chernozhukov,
    Fernandez-Val & Galichon, "Improving point and interval estimators of
    monotone functions by rearrangement", *Biometrika* 96(3):559-575, 2009,
    Prop. 1). It is only the uncertainty reported beside it that belongs to a
    model that was not fitted, so that is what is withheld -- the same move the
    editor-stale path already makes for statistics it cannot certify, rather
    than printing a correct-looking number attached to the wrong null.

    Every uncertainty field on the term's rows goes, not only the whole-term
    ones. A repaired ``OrderedCategorical``'s LEVEL rows carry per-level
    standard errors and intervals from the same unconstrained covariance, and
    ``detail="full"`` prints a per-coefficient SE, z, p and interval below the
    term line; leaving those would let one summary say "inference withheld" and
    then show the withheld quantities immediately underneath.
    """
    if not repaired_features:
        return
    repaired_labels = {str(name) for name in repaired_features}
    for row in coef_rows:
        if row.group not in repaired_labels:
            continue
        row.se = None
        row.z = None
        row.p = None
        row.ci_low = None
        row.ci_high = None
        row.wald_chi2 = None
        row.wald_p = None
        row.ref_df = None
        row.curve_se_min = None
        row.curve_se_max = None


def _drop_repaired_basis_detail(basis_detail, groups, repaired_features) -> None:
    """Drop the per-coefficient detail rows of a shape-repaired term.

    ``build_basis_detail`` is a second, independent pass and does not go through
    the coefficient rows, so withholding there does not reach it. Its rows are
    nothing BUT inference beside a coefficient -- SE, z, p and an interval -- so
    for a repaired term there is nothing left to keep once the uncertainty goes,
    and the entry is dropped rather than blanked.
    """
    if not basis_detail or not repaired_features:
        return
    repaired_labels = {str(name) for name in repaired_features}
    for group in groups:
        if str(group.feature_name) in repaired_labels:
            basis_detail.pop(group.name, None)


def _editor_chose_shape(spec) -> bool:
    # An ordered term hosts its basis; a numeric term is its own basis.
    return bool(getattr(getattr(spec, "_spline_obj", spec), "_editor_chosen_shape", False))


def _suppress_editor_inference(coef_rows) -> None:
    for row in coef_rows:
        row.se = None
        row.z = None
        row.p = None
        row.ci_low = None
        row.ci_high = None
        row.wald_chi2 = None
        row.wald_p = None
        row.ref_df = None
        row.curve_se_min = None
        row.curve_se_max = None


def reconstruct_feature(model, name: str) -> dict[str, Any]:
    """Reconstruct a fitted feature's curve or effect on its original scale."""
    res = model.result
    groups = feature_groups(model, name)
    beta_combined = np.concatenate([res.beta[g.sl] for g in groups])
    in_main = name in model._specs
    in_inter = name in model._interaction_specs
    if in_main and in_inter:
        raise ValueError(
            f"Ambiguous name {name!r}: exists as both a main effect "
            f"and an interaction. Use the feature or interaction spec "
            f"directly to disambiguate."
        )
    from superglm.features.factor_smooth import with_population_curve
    from superglm.model.fit_ops import _ensure_factor_smooth_levels_recorded

    _ensure_factor_smooth_levels_recorded(model)
    if in_main:
        raw = cast(dict[str, Any], model._specs[name].reconstruct(beta_combined))
        return with_population_curve(
            raw, name, model._interaction_specs, model._groups, res.beta, model._specs[name]
        )
    if in_inter:
        raw = cast(dict[str, Any], model._interaction_specs[name].reconstruct(beta_combined))
        if "pairs" in raw:
            from superglm.features.interaction import warn_shared_cell_labels

            warn_shared_cell_labels(
                name, raw, "the lists `pair_relativities` and `pair_log_relativities`"
            )
        return raw
    raise KeyError(f"Feature not found: {name}")


def knot_summary(model) -> dict[str, dict[str, Any]]:
    """Return fitted knot metadata for all spline features."""
    from superglm.features._spline_penalties import difference_penalty_kind
    from superglm.features.spline import _SplineBase

    out: dict[str, dict[str, Any]] = {}
    for name, spec in model._specs.items():
        if not isinstance(spec, _SplineBase):
            continue
        entry: dict[str, Any] = {
            "kind": type(spec).__name__,
            "knot_strategy": spec._knot_strategy_actual,
            "interior_knots": spec.fitted_knots,
            "boundary": spec.fitted_boundary,
            "n_basis": spec._n_basis,
            "difference_penalty": difference_penalty_kind(spec),
        }
        if spec._knot_strategy_actual == "quantile_tempered":
            entry["knot_alpha"] = spec.knot_alpha
        out[name] = entry
    return out
