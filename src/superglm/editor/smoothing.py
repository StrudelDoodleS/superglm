"""The Smoothing panel: each term's penalty strengths, held or estimated, and staged for Refit."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

from superglm.editor.errors import EditorValueError
from superglm.editor.lss.view import is_lss
from superglm.editor.terms import resolve_refit_method
from superglm.features._spline_build import held_splines
from superglm.features.random_effect import RandomEffect
from superglm.features.rebuild import EDITOR_SMOOTHING_ATTRIBUTE, source_spline
from superglm.model.fit_state import fitted_lambda2
from superglm.model.reml_setup import fitted_penalties
from superglm.types import LambdaPolicy

_SHRINK_OFF_WAITS = (
    "Shrink off waits for Refit on {term!r}, which takes this penalty away; undo it to set its λ."
)


def smoothing_components(session) -> dict:
    """Each term's penalties, by the editor's term name: strength in force, mode, and what waits."""
    model = session.model
    if model is None:
        return {}
    lss = is_lss(model)
    if lss:
        source = model.lss
        settings = source._fit_settings
        if settings is None:
            return {}
        allow_auto = settings["method"] == "fit_reml"
        fitted = source.smoothing_parameters_
        recorded = (
            (
                f"{predictor.name}:{predictor.groups[component.group_index].feature_name}",
                component,
                component.name.rsplit("#", 1)[-1],
                fitted[component.name],
            )
            for predictor in model._fitted.layout.predictors
            for component in predictor.penalties
        )
    else:
        allow_auto = resolve_refit_method(model, "auto") == "fit_reml"
        owners = {group.name: group.feature_name for group in model._groups}
        recorded = (
            (
                owners[component.group_name],
                component,
                "wiggle"
                if component.name == component.group_name
                else component.name.removeprefix(f"{component.group_name}:"),
                value,
            )
            for component, value in fitted_penalties(model) or ()
        )
    pending = {
        (step.term, step.params["component"]): {
            "mode": step.params["mode"],
            "value": step.params["value"],
        }
        for step in session.pending
        if step.operation == "smoothing"
    }
    terms: dict = {}
    for name, component, suffix, value in recorded:
        spec = model._specs.get(name)
        if source_spline(spec) is None and not isinstance(spec, RandomEffect):
            continue
        policy = component.lambda_policy
        auto = allow_auto and (policy is None or policy.mode == "estimate")
        terms.setdefault(name, []).append(
            {
                "name": component.name,
                "component": suffix,
                "value": float(value) if math.isfinite(value) else None,
                "mode": "auto" if auto else "fixed",
                "allow_auto": allow_auto,
                "pending": pending.get((name, component.name)),
            }
        )
    return terms


def smoothing_feature_spec(session, name, params, draft):
    """The term's ``draft`` (else its declaration) with one penalty held or estimated, and the
    change's metadata.

    A SuperGLM ``fit`` takes no lambda policy, so there the spec is as it was and the
    strength waits for the refit's ``lambda2`` (:func:`with_fixed_smoothing`).
    """
    options = smoothing_components(session).get(name, ())
    component = next(
        (option for option in options if option["name"] == params.get("component")), None
    )
    if component is None:
        raise EditorValueError(f"Choose a fitted smoothing component of {name!r}.")
    mode = params.get("mode")
    if mode not in ("auto", "fixed") or (mode == "auto" and not component["allow_auto"]):
        raise EditorValueError("Choose an available smoothing mode for this fit.")
    value = None
    if mode == "fixed":
        raw = params.get("value")
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise EditorValueError("Enter a finite, nonnegative λ.")
        try:
            value = float(raw)
        except OverflowError as exc:
            raise EditorValueError("Enter a finite, nonnegative λ.") from exc
        if not math.isfinite(value) or value < 0.0:
            raise EditorValueError("Enter a finite, nonnegative λ.")
    if draft is None:
        # Not the fitted spec: its reference is the fit's, and would stay on other rows.
        declared = dict(session.model._config.feature_templates)
        draft = declared.get(name, session.model._specs[name])
    replacement = copy.deepcopy(draft)
    waiting = source_spline(replacement)
    if component["component"] == "null" and waiting is not None and not waiting.select:
        raise EditorValueError(_SHRINK_OFF_WAITS.format(term=name))
    fixed_glm = not is_lss(session.model) and not component["allow_auto"]
    if not fixed_glm:
        policy = LambdaPolicy.estimate() if value is None else LambdaPolicy.fixed(value)
        if isinstance(replacement, RandomEffect):
            replacement._lambda_policy = policy
        else:
            spline = source_spline(replacement)
            if spline is None:
                raise EditorValueError(f"The waiting version of {name!r} has no spline penalty.")
            previous = spline._lambda_policy
            chosen = getattr(spline, EDITOR_SMOOTHING_ATTRIBUTE, frozenset())
            if isinstance(previous, LambdaPolicy):
                # One policy for the whole term: this panel names each penalty it has.
                names = {option["component"] for option in options} - {"null"}
                chosen |= names | ({"null"} if spline.select else set())
                policies = dict.fromkeys(sorted(chosen), previous)
            else:
                policies = dict(previous or {})
            policies[component["component"]] = policy
            chosen |= {component["component"]}
            for held in held_splines(replacement):
                held._lambda_policy = dict(policies)
                setattr(held, EDITOR_SMOOTHING_ATTRIBUTE, chosen)
    label = (
        f"Estimate smoothing for {name}"
        if value is None
        else f"Fix smoothing for {name} at {value:g}"
    )
    return replacement, {
        "label": label,
        "component": component["name"],
        "mode": mode,
        "value": value,
        "fixed_glm": fixed_glm,
    }


def with_fixed_smoothing(session, refit_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """``refit_kwargs`` with the strengths waiting on a fit that holds its smoothing in ``lambda2``.

    ``lambda2`` replaces the whole map, so every other term keeps the strength it
    was fitted with, or the one the caller gives.
    """
    updates = {
        step.params["component"]: step.params["value"]
        for step in session.pending
        if step.operation == "smoothing" and step.metadata["fixed_glm"]
    }
    if not updates:
        return dict(refit_kwargs)
    model = session.model
    if resolve_refit_method(model, refit_kwargs.get("method", "auto")) != "fit":
        raise EditorValueError("These smoothing values were staged for a fixed-smoothing fit.")
    strength = refit_kwargs.get("lambda2", ...)
    if strength is ...:
        strength = fitted_lambda2(model)
    full = (
        dict(strength)
        if isinstance(strength, Mapping)
        else {str(group.name): float(strength or 0.0) for group in model._groups}
    )
    return {**refit_kwargs, "lambda2": {**full, **updates}}
