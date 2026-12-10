"""Internal interaction-term inference helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from superglm.features._stretch import stretch_texts
from superglm.inference._term_types import InteractionInference
from superglm.solvers.rank import selected_group_name_set

if TYPE_CHECKING:
    from superglm.solvers.pirls import PIRLSResult
    from superglm.types import GroupSlice


def _interaction_inference(
    name: str,
    *,
    result: PIRLSResult,
    groups: list[GroupSlice],
    interaction_specs: dict[str, Any],
    specs: dict[str, Any] | None = None,
) -> InteractionInference:
    """Build an InteractionInference from a fitted interaction.

    ``specs`` (the main effects) lets a crossed term flag the cells a separated level
    or cell moves (``separated_levels.pair_flags``).
    """
    ispec = interaction_specs[name]
    feature_groups = [g for g in groups if g.feature_name == name]
    beta_combined = np.concatenate([result.beta[g.sl] for g in feature_groups])
    selected_names = selected_group_name_set(result, groups)
    active = any(group.name in selected_names for group in feature_groups)

    raw = ispec.reconstruct(beta_combined)
    stretch = stretch_texts({name: ispec}).get(name)

    if "per_level" in raw and "x" in raw:
        return InteractionInference(
            name=name,
            kind="spline_categorical",
            active=active,
            x=raw["x"],
            levels=raw["levels"],
            per_level=raw["per_level"],
            stretch=stretch,
        )

    if "pairs" in raw:
        from superglm.features.interaction import interaction_cells, warn_shared_cell_labels

        warn_shared_cell_labels(name, raw, "`pair_relativity` and `pair_log_relativity`")
        from superglm.model.separated_levels import pair_flags

        return InteractionInference(
            name=name,
            kind="categorical",
            active=active,
            pairs=raw["pairs"],
            log_relativity=raw["log_relativities"],
            relativity=raw["relativities"],
            pair_log_relativity=interaction_cells(raw, "log_relativities"),
            pair_relativity=interaction_cells(raw),
            separated=pair_flags(groups, specs or {}, interaction_specs, name, raw["pairs"]),
        )

    if "relativities_per_unit" in raw:
        return InteractionInference(
            name=name,
            kind="numeric_categorical",
            active=active,
            levels=raw["levels"],
            relativities_per_unit=raw["relativities_per_unit"],
            log_relativities_per_unit=raw["log_relativities_per_unit"],
        )

    if "relativity_per_unit_unit" in raw:
        return InteractionInference(
            name=name,
            kind="numeric",
            active=active,
            relativity_per_unit_unit=raw["relativity_per_unit_unit"],
            coef=raw["coef"],
        )

    return InteractionInference(
        name=name,
        kind="surface",
        active=active,
        stretch=stretch,
    )


__all__ = ["_interaction_inference"]
