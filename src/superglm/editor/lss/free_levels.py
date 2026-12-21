"""An ordered SuperLSS term's curve beside its levels fitted free.

The alternate is the one fitted beside the model (``compare_free_levels``) where that frees the
term, else a replay of the model's own fit with this one term freed. The other predictors, and
the other terms of this one, stay as the model declares them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from superglm._warn import quiet_warnings
from superglm.distributional.free_levels import clone_lss_free_levels, without_lss_smoothing
from superglm.distributional.terms import _compiled_spec, _resolve_term
from superglm.distributional.thresholds import _identified
from superglm.editor.display import display_for
from superglm.editor.errors import EditorValueError
from superglm.editor.free_levels import _NO_DATA, free_level_overlay, holds_free_levels
from superglm.editor.lss.availability import refit_reason
from superglm.editor.lss.view import split_key
from superglm.features.categorical import Categorical
from superglm.features.free_levels import categorical_from_ordered
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.terms import resolve_label


def _fit_alternate(session, view, key, spec):
    """The model's fit replayed on the session's training rows with the term ``key`` free."""
    X, y, weights, offsets = session._resolve_refit_data(None, None, None, None)
    if y is None:
        raise EditorValueError(_NO_DATA)
    refusal = refit_reason(view, weights, offsets, y)
    if refusal is not None:
        raise EditorValueError(refusal)
    source = view.lss
    parameter, name = split_key(key)
    predictor = next(p for p in source._predictors if p.name == parameter)
    column = resolve_label(name, predictor.features)
    replacements = {(parameter, column): categorical_from_ordered(spec)}
    alternate = clone_lss_free_levels(source, replacements)
    settings = dict(source._fit_settings)
    settings["lambdas"] = without_lss_smoothing(view._fitted, replacements, settings.get("lambdas"))
    alternate._fit_settings = settings
    # Separated levels are recorded and named here, whatever the model's own rule for them says.
    alternate._separation = "warn"
    with quiet_warnings():
        return alternate._replay_fit(X, y, weights, offsets)


def _unidentified_levels(fit, parameter, name, spec):
    """The levels whose contrast with the reference the fit's own rank decision leaves open."""
    _, _, block = _resolve_term(fit, parameter, name)
    contrasts = np.eye(block.stop - block.start)
    return {
        str(level)
        for level, contrast in zip(spec._non_base, contrasts, strict=True)
        if not _identified(fit.result, block, contrast)
    }


def lss_free_level_comparison(session, term, spec):
    """The chart's payload for ``term``: its free estimates and pointwise intervals."""
    view = session.model
    parameter, name = split_key(term.name)
    alternate = view.lss.free_levels_model_
    free_spec: Any = (
        None if alternate is None else _compiled_spec(alternate._require_fitted(), parameter, name)
    )
    prefitted = holds_free_levels(alternate, free_spec)
    if not prefitted:
        alternate = _fit_alternate(session, view, term.name, spec)
        free_spec = _compiled_spec(alternate._require_fitted(), parameter, name)
    fit = alternate._require_fitted()
    pinned = {str(level) for level in free_spec._pinned_levels}
    unidentified = _unidentified_levels(fit, parameter, name, free_spec)
    separated = {str(level) for level in free_spec._separated_levels_at_fit}
    unavailable = pinned | unidentified | separated
    notes = []
    if pinned or unidentified:
        notes.append(f"Levels without a free estimate: {', '.join(sorted(pinned | unidentified))}.")
    if separated:
        notes.append(f"Separated levels have no free estimate: {', '.join(sorted(separated))}.")
    reference = str(free_spec._base_level)
    if reference != str(spec._base_level):
        notes.append(f"The free estimates are shown against {reference}.")
    if not alternate.result_.converged:
        notes.append("The free-level fit stopped before it converged.")
    estimates = {}
    if reference in separated:
        notes.append(f"The free-level intervals require a finite estimate at {reference}.")
    else:
        effect = alternate.term_inference(parameter, name, X_train=view.X_train, simultaneous=False)
        estimates = {
            str(level): (value, lo, hi)
            for level, value, lo, hi in zip(
                effect.levels, effect.effect, effect.lower, effect.upper, strict=True
            )
            if str(level) not in unavailable and np.isfinite((value, lo, hi)).all()
        }
    joint = (
        prefitted
        and sum(
            isinstance(_compiled_spec(fit, *split_key(key)), Categorical)
            for key, original in view._specs.items()
            if isinstance(original, OrderedCategorical)
        )
        > 1
    )
    return free_level_overlay(
        term,
        spec,
        estimates,
        reference,
        display_for(view, term.name),
        prefitted=prefitted,
        joint=joint,
        notes=notes,
    )
