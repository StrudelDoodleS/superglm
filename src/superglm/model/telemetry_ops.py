"""Dependency-free training telemetry extraction helpers."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np

from superglm import __version__
from superglm.diagnostics.convergence import (
    coefficient_nonconvergence_message,
    reml_nonconvergence_message,
    search_nonconvergence_message,
)
from superglm.features.constraint import RuledTerm, rules_of
from superglm.inference.information import counted_parameters
from superglm.model import fit_method
from superglm.model.fit_state import edited_statistics_unavailable


def training_telemetry(model) -> dict[str, Any]:
    """Return JSON-serializable telemetry for an already-fitted model.

    The payload is intentionally tracking-system agnostic. It contains plain
    Python objects that callers can send to MLflow, logs, files, model cards, or
    other governance systems. A ``fit_ncv`` fit files its search under ``"ncv"``
    (``ncv_diagnostics()``); its ``"reml"`` entry says the criterion was not REML.
    """
    result = _fitted_result(model)
    payload = {
        "package": {
            "name": "superglm",
            "version": __version__,
        },
        "model": _model_config(model),
        "rank_policy": _rank_policy_payload(result),
        "fit": _fit_payload(model, result),
        "fit_statistics": _fit_statistics_payload(model),
        "features": feature_schema(model),
        "edf": edf_by_term(model),
        "reml": reml_diagnostics(model),
    }
    search = _ncv_search(model)
    if search is not None:
        payload["ncv"] = search
    return _json_ready(payload)


def _ncv_search(model) -> dict[str, Any] | None:
    """``ncv_diagnostics()`` of a ``fit_ncv`` fit, or None for a fit whose smoothing it did
    not choose."""
    if fit_method.search_criterion(model) != "ncv":
        return None
    from superglm.model.ncv_ops import ncv_diagnostics

    return ncv_diagnostics(model)


def _rank_policy_payload(result) -> dict[str, Any]:
    """The rank policy this fit's zeros were decided under.

    ``RankPolicy.version`` is stamped onto every ``RankDecomposition`` and
    ``RankInfo``, so a governed fit can be traced to the rule that chose its exact
    zeros.  It is read off the fitted result, not the live shared policy, so a
    result carried across a version boundary reports the version that decided it.
    """
    rank_info = getattr(result, "rank_info", None)
    version = getattr(rank_info, "policy_version", None)
    return {
        "version": int(version) if version is not None else None,
        "coordinate_space": getattr(rank_info, "coordinate_space", None),
    }


_NOT_REML = (
    "The smoothing was chosen by fit_ncv, by held-out prediction, not by REML, so this fit "
    "has no REML score; model.ncv_diagnostics() reports its search."
)


def reml_diagnostics(model) -> dict[str, Any]:
    """Return REML telemetry for an already-fitted model.

    If the model was not fit with REML, the returned payload has
    ``enabled=False`` and empty lambda/history fields. A ``fit_ncv`` fit's
    payload says so and carries no REML score: ``criterion`` is ``"ncv"``,
    ``lambdas`` the smoothing it chose, ``converged``, ``termination_reason``,
    ``convergence_note`` and ``terminal_refit_termination`` the verdict of its
    search and of its final fit in its own words, and ``note`` where the search
    is reported (``ncv_diagnostics()``). A ``fit_reml`` fit with
    no smoothing to select fits its coefficients directly; its payload also
    carries that fit's ``converged``, ``termination_reason``,
    ``convergence_note`` and ``terminal_refit_termination``.
    ``terminal_refit_termination`` names the final coefficient fit's stop when
    that fit missed its convergence test, and is None otherwise.
    """
    reml = getattr(model, "_reml_result", None)
    lambdas = _model_lambdas(model)
    profile = getattr(model, "_reml_profile", None) or {}
    criterion = fit_method.search_criterion(model)
    if criterion == "ncv":
        search = model._reml_result
        return _json_ready(
            {
                "enabled": False,
                "criterion": criterion,
                "lambdas": dict(search.lambdas),
                "lambda_history": [],
                "profile": {},
                "converged": bool(search.converged),
                "termination_reason": search.termination_reason,
                "convergence_note": search_nonconvergence_message(criterion, search),
                "terminal_refit_termination": search.terminal_refit_termination,
                "note": _NOT_REML,
            }
        )
    if reml is None:
        payload: dict[str, Any] = {
            "enabled": False,
            "lambdas": {},
            "lambda_history": [],
            "profile": profile,
        }
        if fit_method.traits_of(model).criterion is not None:
            # The ConvergenceWarning points here; the coefficient fit is the
            # only stage, so its stop is the terminal fit's.
            result = getattr(model, "_result", None)
            converged = None if result is None else bool(result.converged)
            reason = getattr(result, "termination_reason", None)
            payload.update(
                converged=converged,
                termination_reason=reason,
                convergence_note=coefficient_nonconvergence_message(result),
                terminal_refit_termination=None if converged is not False else reason,
            )
        return _json_ready(payload)
    return _json_ready(
        {
            "enabled": True,
            "lambdas": getattr(reml, "lambdas", None) or lambdas,
            "lambda_history": getattr(reml, "lambda_history", None) or [],
            "n_reml_iter": getattr(reml, "n_reml_iter", None),
            # Cached-W updates of the exact path's pre-solve, run before the
            # exact loop that n_reml_iter counts (0 when it did not run).
            "n_presolve_iter": int((profile or {}).get("reml_presolve_n_iter", 0)),
            "converged": getattr(reml, "converged", None),
            "termination_reason": getattr(reml, "termination_reason", None),
            "convergence_note": reml_nonconvergence_message(reml),
            "terminal_refit_termination": getattr(reml, "terminal_refit_termination", None),
            "objective": getattr(reml, "objective", None),
            "objective_history": getattr(reml, "objective_history", None),
            "inner_iter_history": getattr(reml, "inner_iter_history", None),
            # The monotone (SCOP) engine's step per iteration ("newton", "efs",
            # "efs_fisher", "efs_uncorrected") and why the run fell back to EFS steps, or None
            # (``REMLResult.scop_newton_fallback`` lists the reasons).
            "scop_outer_steps": getattr(reml, "scop_outer_steps", None),
            "scop_newton_fallback": getattr(reml, "scop_newton_fallback", None),
            # Whether a second search ran from a lower basin of the working model, and whether its
            # answer was kept over the first search's.
            "second_search": profile.get("reml_second_search") is not None,
            "second_search_kept": profile.get("reml_second_search") == "kept",
            "profile": profile,
        }
    )


def feature_schema(model) -> dict[str, Any]:
    """Return feature, interaction, group, and constraint telemetry."""
    specs = getattr(model, "_specs", {}) or {}
    interaction_specs = getattr(model, "_interaction_specs", {}) or {}
    feature_order = list(getattr(model, "_feature_order", []) or specs.keys())
    interaction_order = list(getattr(model, "_interaction_order", []) or interaction_specs.keys())

    features = {}
    constraints = {}
    for name in feature_order:
        payload = _feature_spec_payload(specs.get(name))
        features[name] = payload
        if payload["constraint"] is not None:
            constraints[name] = payload["constraint"]

    interactions = {
        name: _interaction_spec_payload(interaction_specs.get(name)) for name in interaction_order
    }

    groups = []
    for group in getattr(model, "_groups", []) or []:
        groups.append(
            {
                "name": str(getattr(group, "name", "")),
                "feature_name": str(getattr(group, "feature_name", "")),
                "subgroup_type": getattr(group, "subgroup_type", None),
                "start": getattr(group, "start", None),
                "end": getattr(group, "end", None),
                "size": _group_size(group),
            }
        )

    return _json_ready(
        {
            "feature_order": feature_order,
            "interaction_order": interaction_order,
            "features": features,
            "interactions": interactions,
            "constraints": constraints,
            "groups": groups,
        }
    )


def edf_by_term(model) -> dict[str, Any]:
    """Return effective degrees of freedom by solver group and feature term."""
    group_edf = _group_edf(model)
    by_feature: dict[str, float] = {}
    for group in getattr(model, "_groups", []) or []:
        group_name = str(getattr(group, "name", ""))
        feature_name = str(getattr(group, "feature_name", group_name))
        by_feature[feature_name] = by_feature.get(feature_name, 0.0) + float(
            group_edf.get(group_name, 0.0)
        )
    return {
        "by_group": {str(k): float(v) for k, v in group_edf.items()},
        "by_feature": by_feature,
        "total": float(sum(float(v) for v in group_edf.values())),
    }


def metrics_for_logging(model, *, prefix: str = "train") -> dict[str, float]:
    """Flatten common fitted-model telemetry into scalar metrics.

    This helper is independent of any tracking package. A caller can pass the
    returned dictionary directly to a logger such as ``mlflow.log_metrics``.
    A ``fit_ncv`` fit's search is under ``{prefix}.ncv.``: its steps, criterion
    evaluations, criterion and its mean, and its overall, search and final-fit
    verdicts (1.0 or 0.0); a ``fit_reml`` search's is under ``{prefix}.reml.``.
    """
    result = _fitted_result(model)
    metrics: dict[str, float] = {
        f"{prefix}.deviance": float(result.deviance),
        f"{prefix}.effective_df": float(result.effective_df),
        f"{prefix}.aic_df": counted_parameters(model).aic_df,
        f"{prefix}.phi": float(result.phi),
        f"{prefix}.n_iter": float(result.n_iter),
        f"{prefix}.converged": 1.0 if bool(result.converged) else 0.0,
    }
    fit_stats = getattr(model, "_fit_stats", None)
    if fit_stats is not None:
        for attr in (
            "log_likelihood",
            "null_log_likelihood",
            "null_deviance",
            "explained_deviance",
            "pearson_chi2",
            "n_obs",
        ):
            value = getattr(fit_stats, attr, None)
            if _is_number(value):
                metrics[f"{prefix}.{attr}"] = float(value)
    for key, value in _model_lambdas(model).items():
        metrics[f"{prefix}.lambda.{_metric_part(key)}"] = float(value)
    for key, value in _group_edf(model).items():
        metrics[f"{prefix}.edf.{_metric_part(key)}"] = float(value)
    search = _ncv_search(model)
    if search is not None:
        for key in ("n_iter", "n_evaluations", "criterion", "criterion_mean"):
            value = search[key]
            if value is not None:
                metrics[f"{prefix}.ncv.{key}"] = float(value)
        for key in ("converged", "search_converged", "coefficients_converged"):
            metrics[f"{prefix}.ncv.{key}"] = 1.0 if search[key] else 0.0
        return metrics
    reml = getattr(model, "_reml_result", None)
    if reml is not None:
        metrics[f"{prefix}.reml.n_iter"] = float(reml.n_reml_iter)
        metrics[f"{prefix}.reml.converged"] = 1.0 if bool(reml.converged) else 0.0
        if getattr(reml, "objective", None) is not None:
            metrics[f"{prefix}.reml.objective"] = float(reml.objective)
    return metrics


def _model_config(model) -> dict[str, Any]:
    penalty = getattr(model, "penalty", None)
    return {
        "family": _class_or_value(
            getattr(model, "_distribution", None), getattr(model, "family", None)
        ),
        "link": _class_or_value(getattr(model, "_link", None), getattr(model, "link", None)),
        "penalty": type(penalty).__name__ if penalty is not None else None,
        "selection_penalty": getattr(penalty, "lambda1", None),
        "spline_penalty": getattr(model, "lambda2", None),
        "direct_solve": getattr(model, "_direct_solve", None),
        "discrete": bool(getattr(model, "_discrete", False)),
        "n_bins": getattr(model, "_n_bins", None),
        "tol": getattr(model, "_tol", None),
        "max_iter": getattr(model, "_max_iter", None),
        "convergence": getattr(model, "_convergence", None),
        "retain_fit_state": bool(getattr(model, "_retain_fit_state", True)),
    }


def _fit_payload(model, result) -> dict[str, Any]:
    fit_meta = dict(getattr(model, "_last_fit_meta", None) or {})
    payload = {
        "method": fit_method.method_of(model),
        "fit_meta": fit_meta,
        "deviance": float(result.deviance),
        "effective_df": float(result.effective_df),
        "aic_df": counted_parameters(model).aic_df,
        "phi": float(result.phi),
        "n_iter": int(result.n_iter),
        "converged": bool(result.converged),
        "intercept": float(result.intercept),
    }
    statistics_reason = edited_statistics_unavailable(model)
    if statistics_reason is not None:
        payload["deviance"] = None
        payload["fit_statistics_unavailable"] = statistics_reason
    return payload


def _fit_statistics_payload(model) -> dict[str, Any]:
    fit_stats = getattr(model, "_fit_stats", None)
    if fit_stats is None:
        return {}
    return _json_ready(fit_stats)


def _fitted_result(model):
    try:
        result = getattr(model, "result")
    except RuntimeError as exc:
        raise RuntimeError("Training telemetry requires a fitted SuperGLM model.") from exc
    if result is None:
        result = getattr(model, "_result", None)
    if result is None:
        raise RuntimeError("Training telemetry requires a fitted SuperGLM model.")
    return result


def _model_lambdas(model) -> dict[str, float]:
    lambdas = getattr(model, "_reml_lambdas", None)
    if lambdas is None:
        reml = getattr(model, "_reml_result", None)
        lambdas = getattr(reml, "lambdas", None)
    if lambdas is None:
        lambdas = getattr(model, "lambda2", None)
    if lambdas is None:
        return {}
    if not isinstance(lambdas, Mapping):
        return {"lambda2": float(lambdas)}
    return {str(k): float(v) for k, v in lambdas.items()}


def _group_edf(model) -> dict[str, float]:
    try:
        group_edf = getattr(model, "_group_edf", None)
    except Exception:
        group_edf = None
    if not group_edf:
        return {}
    return {str(k): float(v) for k, v in group_edf.items()}


def _feature_spec_payload(spec) -> dict[str, Any]:
    payload = {
        "class": type(spec).__name__ if spec is not None else None,
        "constraint": _constraint_payload(spec),
        "config": {},
    }
    if spec is None:
        return payload
    for attr in (
        "kind",
        "base",
        "select",
        "n_knots",
        "degree",
        "_n_knots",
        "_degree",
    ):
        if hasattr(spec, attr):
            payload["config"][attr] = getattr(spec, attr)
    # A categorical or a piecewise term states its constraint fields only when it holds a rule.
    if not isinstance(spec, RuledTerm) or rules_of(spec):
        for attr in ("constraint_kind", "constraint_mode"):
            if hasattr(spec, attr):
                payload["config"][attr] = getattr(spec, attr)
    return payload


def _interaction_spec_payload(spec) -> dict[str, Any]:
    payload = {
        "class": type(spec).__name__ if spec is not None else None,
        "parents": [],
        "config": {},
    }
    if spec is None:
        return payload
    parent_names = getattr(spec, "parent_names", None)
    if parent_names is not None:
        payload["parents"] = [str(parent) for parent in parent_names]
    else:
        parents = []
        for attr in ("feat1", "feat2", "name1", "name2", "spline_name", "cat_name"):
            value = getattr(spec, attr, None)
            if isinstance(value, str) and value not in parents:
                parents.append(value)
        payload["parents"] = parents
    for attr in ("constraint", "by", "tensor_kind"):
        if hasattr(spec, attr):
            payload["config"][attr] = getattr(spec, attr)
    return payload


def _constraint_payload(spec) -> dict[str, Any] | None:
    if spec is None:
        return None
    kind = getattr(spec, "constraint_kind", None) or getattr(spec, "monotone", None)
    mode = getattr(spec, "constraint_mode", None) or getattr(spec, "monotone_mode", None)
    if kind is None:
        return None
    return {
        "kind": str(kind),
        "mode": str(mode),
        "rules": [rule.describe() for rule in rules_of(spec)],
    }


def _group_size(group) -> int:
    size = getattr(group, "size", None)
    if size is not None:
        return int(size)
    return int(getattr(group, "end", 0) - getattr(group, "start", 0))


def _class_or_value(obj: Any, fallback: Any = None) -> str | None:
    if obj is not None:
        return type(obj).__name__
    if fallback is None:
        return None
    return str(fallback)


def _json_ready(value: Any) -> Any:
    value = _jsonable(value)
    # Fail early if a new telemetry field is not JSON serializable.
    json.dumps(value)
    return value


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, tuple | list | set):
        return [_jsonable(v) for v in value]
    if hasattr(value, "to_dict"):
        try:
            return _jsonable(value.to_dict(orient="list"))
        except TypeError:
            return _jsonable(value.to_dict())
    if hasattr(value, "__dict__"):
        return {
            str(k): _jsonable(v)
            for k, v in vars(value).items()
            if not str(k).startswith("_") and k != "figure"
        }
    return repr(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float | np.integer | np.floating | bool) and not isinstance(
        value, complex
    )


def _metric_part(value: str) -> str:
    key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._-")
    return key or "metric"
