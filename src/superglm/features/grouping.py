"""Level grouping for categorical features.

Provides ``LevelGrouping`` and ``collapse_levels()`` to let users merge
sparse categorical levels for fitting, with automatic expansion back to
original levels at inference/plotting time.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm.features.missing import LEVEL


@dataclass(frozen=True)
class LevelGrouping:
    """Mapping between original categorical levels and grouped levels.

    Parameters
    ----------
    original_to_group : dict[str, str]
        Maps each original level to its group label.  Identity-mapped
        levels map to themselves.
    group_to_originals : dict[str, list[str]]
        Inverse mapping: group label -> list of original levels in that group.
    all_original_levels : list[str]
        All original level names, in their original order.
    grouped_levels : list[str]
        The unique group labels, in order.
    """

    original_to_group: dict[str, str]
    group_to_originals: dict[str, list[str]]
    all_original_levels: list[str]
    grouped_levels: list[str]

    def _members_of(self, levels: Iterable[Any]) -> list[str]:
        """NEON: The original levels whose group is one of the fitted ``levels``, in their order."""
        fitted, group = set(map(str, levels)), self.original_to_group
        return [level for level in self.all_original_levels if str(group[level]) in fitted]


def read_at(spec: Any, levels: Sequence[Any] | NDArray) -> NDArray:
    """Return an input label that ``spec`` maps to each fitted level in ``levels``.

    Uses a group's first member so ``transform`` reads that group rather than
    another group's original level that shares the same name.
    """
    grouping = getattr(spec, "_grouping", None)
    members = {} if grouping is None else grouping.group_to_originals
    return np.array([members.get(str(level), [level])[0] for level in levels], dtype=object)


def native_by_text(*sources) -> dict[str, Any]:
    """Each value by its text, the first one seen winning.

    A grouping matches levels as text; this gives a level known only by its
    text its native type back, so an integer level stays 3, not "3".
    """
    native: dict[str, Any] = {}
    for value in chain.from_iterable(sources):
        native.setdefault(str(value), value)
    return native


def collapse_levels(
    data: pd.Series | NDArray | list[str],
    *,
    from_level: str | None = None,
    below: str | None = None,
    groups: dict[str, list[str]] | None = None,
    order: list[str] | None = None,
) -> LevelGrouping:
    """Build a ``LevelGrouping`` from data and grouping rules.

    Three modes (mutually exclusive with ``groups``):

    - ``from_level="25"`` — levels at position >= ``"25"`` (in sorted order)
      collapse to group label ``"25+"``.
    - ``below="3"`` — levels at position < ``"3"`` collapse to ``"<3"``.
    - ``groups={"South": ["TX", "FL"]}`` — explicit mapping; unlisted levels
      are identity-mapped.

    ``from_level`` and ``below`` can be combined, but neither can be mixed
    with ``groups``.

    Parameters
    ----------
    data : Series, array, or list of str
        The categorical column.  Used to discover all unique levels.
    from_level : str or None
        Collapse levels at or after this position (inclusive) into a
        single ``"<from_level>+"`` group.
    below : str or None
        Collapse levels before this position (exclusive) into a single
        ``"<<below>"`` group.
    groups : dict[str, list[str]] or None
        Explicit mapping of group labels to lists of original levels. Including
        ``"(missing)"`` as a member folds blank values into that group on an
        opted-in term; naming a group ``"(missing)"`` folds its members with
        blanks.
    order : list[str] or None
        Optional explicit level ordering.  If not given, levels are
        sorted lexicographically.

    Returns
    -------
    LevelGrouping

    Raises
    ------
    ValueError
        If distinct levels share a text form, if a level appears in multiple
        groups, if mentioned levels don't exist in data, or if
        ``from_level``/``below`` are used with ``groups``.
    """
    # Keep native levels beside their text so conversion cannot merge two.
    # Blanks are dropped here; a grouping places them explicitly via "(missing)".
    if isinstance(data, pd.Series):
        values = data.dropna()
        labels = values.astype(str)
    else:
        native = getattr(data, "drop_nulls", lambda: data)()  # Polars Series support.
        native = native.ravel() if isinstance(native, np.ndarray) else native
        values = pd.Series(native, dtype=object)
        labels = list(map(str, native))
    levels = pd.DataFrame({"value": values, "label": labels}).drop_duplicates()
    repeated = levels["label"].duplicated()
    if repeated.any():
        label = levels.loc[repeated, "label"].iloc[0]
        first, second = levels.loc[levels["label"] == label, "value"].iloc[:2]
        raise ValueError(
            f"collapse_levels found distinct levels {first!r} and {second!r} with the same "
            f"text {label!r}. Cast the column to one type before grouping."
        )
    unique_levels = levels["label"].tolist()

    if order is not None:
        all_levels = list(order)
    else:
        all_levels = sorted(unique_levels)

    if groups and LEVEL not in all_levels and LEVEL in chain.from_iterable(groups.values()):
        all_levels.append(LEVEL)

    level_set = set(all_levels)

    # Validate mode exclusivity
    positional = from_level is not None or below is not None
    explicit = groups is not None
    if positional and explicit:
        raise ValueError(
            "Cannot mix from_level/below with groups. "
            "Use either positional collapsing or explicit groups, not both."
        )

    if not positional and not explicit:
        # Identity grouping — nothing to collapse
        mapping: dict[str, str] = {lev: lev for lev in all_levels}
        inv: dict[str, list[str]] = {lev: [lev] for lev in all_levels}
        return LevelGrouping(
            original_to_group=mapping,
            group_to_originals=inv,
            all_original_levels=all_levels,
            grouped_levels=all_levels,
        )

    mapping = {}

    if explicit:
        # Explicit groups mode
        assert groups is not None
        seen: set[str] = set()
        for group_label, members in groups.items():
            for m in members:
                if str(m) not in level_set:
                    raise ValueError(
                        f"Level {m!r} in group {group_label!r} not found in data. "
                        f"Known levels: {sorted(level_set)}"
                    )
                if str(m) in seen:
                    raise ValueError(f"Level {m!r} appears in multiple groups.")
                seen.add(str(m))
                mapping[str(m)] = group_label

        # Identity-map unlisted levels
        for lev in all_levels:
            if lev not in mapping:
                mapping[lev] = lev
    else:
        # Positional mode (from_level and/or below)
        if from_level is not None and str(from_level) not in level_set:
            raise ValueError(f"from_level={from_level!r} not found in levels: {sorted(level_set)}")
        if below is not None and str(below) not in level_set:
            raise ValueError(f"below={below!r} not found in levels: {sorted(level_set)}")

        from_idx = None
        below_idx = None
        if from_level is not None:
            from_idx = all_levels.index(str(from_level))
        if below is not None:
            below_idx = all_levels.index(str(below))

        from_label = f"{from_level}+" if from_level is not None else None
        below_label = f"<{below}" if below is not None else None

        for i, lev in enumerate(all_levels):
            if below_idx is not None and i < below_idx:
                mapping[lev] = below_label
            elif from_idx is not None and i >= from_idx:
                mapping[lev] = from_label
            else:
                mapping[lev] = lev

    # Build inverse mapping and grouped_levels (preserving order)
    inv = {}
    grouped_levels_ordered = []
    for lev in all_levels:
        g = mapping[lev]
        if g not in inv:
            inv[g] = []
            grouped_levels_ordered.append(g)
        inv[g].append(lev)

    return LevelGrouping(
        original_to_group=mapping,
        group_to_originals=inv,
        all_original_levels=all_levels,
        grouped_levels=grouped_levels_ordered,
    )
