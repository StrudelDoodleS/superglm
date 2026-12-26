"""The alternate a SuperLSS fit compares its ordered terms with: their levels free.

``check_lss_free_levels`` refuses a selector before the fit, ``lss_free_level_replacements``
chooses the terms after it, ``clone_lss_free_levels`` builds the unfitted alternate and ``without_lss_smoothing`` drops the strengths of penalties it
no longer has. ``SuperLSS._fit`` runs them, and the editor for a model fitted without one.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import replace
from typing import Any

from superglm.distributional.binding import BoundPredictor, comparison_predictor_name
from superglm.distributional.rebuild import unfitted_clone
from superglm.features.free_levels import check_free_level_selector, free_level_replacements
from superglm.terms import BoundTerm

type LSSFreeLevels = bool | tuple[BoundPredictor | Callable[..., BoundPredictor], BoundTerm]


def _selection(family, selector: LSSFreeLevels) -> tuple[str | None, bool | BoundTerm]:
    """The predictor ``selector`` names, None for every one, and what it selects in it."""
    if selector is True:
        return None, True
    if isinstance(selector, tuple) and len(selector) == 2 and isinstance(selector[1], BoundTerm):
        return comparison_predictor_name(family, selector[0]), selector[1]
    raise TypeError("compare_free_levels must be a bool or a (predictor, bound term) pair")


def check_lss_free_levels(family, predictors, selector: LSSFreeLevels) -> None:
    """Refuse a ``selector`` that names no ordered term the ``predictors`` declare."""
    selected, term = _selection(family, selector)
    for predictor in predictors:
        if predictor.name == selected:
            check_free_level_selector(predictor.features, term)


def lss_free_level_replacements(family, fitted, selector: LSSFreeLevels) -> dict:
    """The categorical that frees each selected ordered term, by ``(predictor, column label)``."""
    selected, term = _selection(family, selector)
    replacements = {}
    for predictor in fitted.compiled_predictors:
        name = predictor.name
        if selected is not None and selected != name:
            continue
        parents = (
            parent
            for interaction in predictor.compiled.interaction_specs.values()
            for parent in interaction.parent_names
        )
        replacements.update(
            {
                (name, column): spec
                for column, spec in free_level_replacements(
                    predictor.compiled.specs, parents, term
                ).items()
            }
        )
    return replacements


def clone_lss_free_levels(model, replacements: Mapping[tuple[str, Hashable], Any]):
    """An unfitted model on ``model``'s own declarations, with the selected terms replaced."""
    templates = tuple(
        replace(
            predictor,
            features={
                label: replacements.get((predictor.name, label), feature)
                for label, feature in predictor.features.items()
            },
        )
        for predictor in model._predictors
    )
    return unfitted_clone(model, templates)


def without_lss_smoothing(fitted, replacements, values):
    """``values`` less the strengths of the penalties ``fitted`` compiled for the replaced terms."""
    if not isinstance(values, Mapping):  # None, or one strength for every penalty
        return values
    removed = {
        component.name
        for predictor in fitted.layout.predictors
        for component in predictor.penalties
        if (predictor.name, predictor.groups[component.group_index].feature_name) in replacements
    }
    return {key: value for key, value in values.items() if key not in removed}
