"""The plain categorical that frees each level of a fitted ordered term."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from typing import Any

from superglm.features.categorical import Categorical
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.terms import BoundTerm

type FitProgress = Callable[[str, dict[str, Any]], None]


def check_free_level_selector(specs: Mapping[Hashable, Any], selector: bool | BoundTerm) -> None:
    """Refuse a ``selector`` that names no ordered term of ``specs``, by column.

    A fit asks it of its declared terms before it starts, so a slip does not cost the fit.
    """
    if selector is True:
        return
    if not isinstance(selector, BoundTerm):
        raise TypeError("compare_free_levels must be a bool or a bound term")
    name = selector.column
    if name not in specs:
        raise ValueError(f"Unknown term for free levels: {name!r}")
    if not isinstance(specs[name], OrderedCategorical):
        raise ValueError(f"Term {name!r} must be an OrderedCategorical to compare free levels")


def free_level_replacements(
    specs: Mapping[Hashable, Any],
    interaction_parents: Iterable[Hashable],
    selector: bool | BoundTerm,
) -> dict[Hashable, Categorical]:
    """The categorical for each fitted ordered term ``selector`` names, by column.

    ``True`` names every one that no interaction uses; one term named by itself is refused
    where it cannot be freed.
    """
    check_free_level_selector(specs, selector)
    parents = frozenset(interaction_parents)
    if not isinstance(selector, BoundTerm):
        return {
            name: categorical_from_ordered(spec)
            for name, spec in specs.items()
            if isinstance(spec, OrderedCategorical) and name not in parents
        }
    name = selector.column
    if name in parents:
        raise ValueError(f"Term {name!r} is used by an interaction and cannot be fitted free")
    return {name: categorical_from_ordered(specs[name])}


def categorical_from_ordered(spec: OrderedCategorical) -> Categorical:
    """``spec``'s levels, each with an effect of its own: the same groups and fitted reference."""
    grouping = spec._grouping
    levels = (
        [*spec._declared_smooth_levels, *spec._special_display]
        if grouping is None
        else list(grouping.all_original_levels)
    )
    if grouping is not None:
        base = str(spec._base_level)
    else:
        base = spec._base_level
    free = Categorical(base=base, grouping=grouping, levels=levels, missing=spec.missing)
    free._base_is_level = True
    free._ordered_level_labels = tuple(levels)
    return free
