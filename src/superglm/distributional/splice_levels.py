"""Cross-piece level handling for a splice piece fitted on its own rows.

Each piece of a splice is fitted on its own rows with its declared terms so its fit matches
that piece fitted alone. :class:`PieceLevels` prepares a piece's predictors before the fit,
omitting any factor that cannot be fitted on fewer than two levels (with its interactions)
and letting a named ``base=`` without rows here fall back to ``"most_exposed"`` when levels
are inferred from the data. :meth:`PieceLevels.lambdas` drops held smoothing parameters for
omitted terms and absent level curves, and :meth:`PieceLevels.teach` registers levels from
other rows of the splice on the fitted terms afterwards and emits consolidated warnings.

Not here: levels absent from every training row of the splice remain unknown to any piece
that still reads the column and follow each term's own ``unseen`` policy.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame
from superglm._predictor_compiler import _labels_of
from superglm._warn import quiet_warnings, warn_caller
from superglm.distributional.prediction_design import _required_columns
from superglm.distributional.predictor import Predictor
from superglm.features.categorical import _UNSEEN_POLICIES, Categorical
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.missing import LEVEL, takes_blanks
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.random_effect import RandomEffect
from superglm.features.rebuild import base_names_level


def _factors(specs: Mapping, smooths: Mapping) -> list[tuple[Hashable, Any, Hashable]]:
    """Return ``(term, spec, column)`` for every level-keyed term in one parameter."""
    kinds = Categorical | OrderedCategorical | RandomEffect
    return [(name, spec, name) for name, spec in specs.items() if isinstance(spec, kinds)] + [
        (name, spec, spec.group) for name, spec in smooths.items() if isinstance(spec, FactorSmooth)
    ]


def _read(spec: Any, values: Any) -> list:
    """Return the level labels ``spec`` reads from ``values``, skipping blanks it rejects."""
    return _labels_of(spec, values if takes_blanks(spec) else values[~pd.isna(values)])


def _absent(spec: Any, values: Any, here: Any) -> list:
    """Return distinct levels ``spec`` reads from ``values`` that do not appear in ``here``."""
    own = set(_read(spec, here))
    return [level for level in dict.fromkeys(_read(spec, values)) if level not in own]


def _has_one_level(spec: Any, here: Any, absent: Sequence) -> bool:
    """Return whether ``spec`` cannot be fitted because ``here`` has fewer than two of the splice's levels.

    ``absent`` holds the levels read from other rows of the splice. Probes ``spec`` on the
    distinct values in ``here`` that do not map to the blank level, so pooled terms and
    ordered P-splines stay when they can fit one level. Returns ``False`` when ``here``
    contains a blank ``spec`` rejects, leaving that error to the fit.
    """
    own = _read(spec, here)
    # Under missing="average", blanks carry no level of their own.
    averaged = {LEVEL} if spec.missing == "average" else set()
    if not len({*own} - averaged) < 2 <= len({*own, *absent} - averaged) or len(own) < len(here):
        return False
    build = getattr(spec, "resolve_binding", None) or copy.deepcopy(spec).build
    try:
        with quiet_warnings():
            build(here[np.array([level != LEVEL for level in own])])
    except ValueError:
        return True
    return False


class PieceLevels:
    """Cross-piece level state for one ``piece`` of a splice fitted on ``rows`` of ``frame``.

    ``frame`` holds all retained training rows of the splice and ``coded`` returns a
    column's factorised codes and distinct values over ``frame`` (blanks included).
    ``predictors`` holds the piece's predictors with unfittable single-level factors omitted
    and absent inferred ``base=`` levels reset to ``"most_exposed"``, without mutating the
    declared predictors.
    """

    def __init__(
        self,
        piece: str,
        predictors: Sequence[Predictor],
        frame: EagerFrame,
        rows: NDArray[np.intp],
        coded: Callable[[Hashable], tuple[NDArray, Any]],
    ) -> None:
        self._piece, self._frame, self._rows, self._coded = piece, frame, rows, coded
        self._left_out: list[tuple[str, Hashable, str]] = []
        self._gone: list[str] = []
        self.predictors = tuple(map(self._without_single_levels, predictors))

    def _met(self, column: Hashable) -> tuple[Any, Any]:
        """Return distinct values of ``column`` across the splice and across this piece's rows."""
        codes, values = self._coded(column)
        return values, values[np.bincount(codes[self._rows], minlength=len(values)) > 0]

    def _without_single_levels(self, predictor: Predictor) -> Predictor:
        """Return ``predictor`` prepared for this piece without mutating it.

        Omits any factor that cannot be fitted on fewer than two levels (with its interactions),
        resets an absent inferred ``base=`` to ``"most_exposed"``, and records omitted terms and
        absent level-curve prefixes for :meth:`lambdas` and fit warnings.
        """
        at, features, specs = predictor.name, predictor.features, predictor.interaction_specs
        parents = {f"{left}:{right}": (left, right) for left, right in predictor.interactions} | {
            name: s.parent_names for name, s in specs.items() if not isinstance(s, FactorSmooth)
        }
        dropped: set[Hashable] = set()
        rebased: dict[Hashable, Categorical] = {}
        for name, spec, column in _factors(features, specs):
            if column not in self._frame.columns:
                continue  # The fit names the columns X lacks.
            values, here = self._met(column)
            users = [term for term, pair in parents.items() if name in pair]
            absent = _absent(spec, values, here)
            self._gone += [f"{at}:{term}[{level}]" for term in users for level in absent]
            if _has_one_level(spec, here, absent):
                terms = [term for term in (name, *users) if term not in dropped]
                level = min(_read(spec, here), key=lambda level: level == LEVEL)
                text = (
                    f"column {column!r} has rows for only one level ({level!r}), so the "
                    f"{self._piece} omits {', '.join(map(str, terms))}."
                )
                self._left_out.append((at, column, text))
                dropped.update(terms)
            elif isinstance(spec, Categorical) and self._lacks_base(spec, column, absent):
                rebased[name] = copy.copy(spec)
                rebased[name].base, rebased[name]._base_is_level = "most_exposed", False
        self._gone += [f"{at}:{term}" for term in dropped]
        if not dropped and not rebased:
            return predictor
        return replace(
            predictor,
            features={n: rebased.get(n, spec) for n, spec in features.items() if n not in dropped},
            interactions=tuple(
                pair for pair in predictor.interactions if ":".join(map(str, pair)) not in dropped
            ),
            interaction_specs={name: s for name, s in specs.items() if name not in dropped},
            interaction_order=tuple(n for n in predictor.interaction_order if n not in dropped),
        )

    def _lacks_base(self, spec: Categorical, column: Hashable, absent: Sequence) -> bool:
        """Return whether ``spec.base`` names a level in ``absent`` without declared levels.

        When levels are declared via ``levels=`` or a category column, :class:`Categorical`
        already includes the absent level and falls back to another reference level itself.
        """
        declared = spec._declared_levels or self._frame.column_declared_categories(column)
        return declared is None and base_names_level(spec) and spec.base in absent

    def lambdas(self, given: Mapping[str, float]) -> dict[str, float]:
        """Return ``given`` without smoothing parameters for omitted terms or absent level curves."""
        starts = tuple(f"{name}{end}" for name in self._gone for end in "#[")
        return {
            name: value
            for name, value in given.items()
            if name not in self._gone and not name.startswith(starts)
        }

    def teach(self, compiled: Sequence[Any]) -> None:
        """Register levels from other splice rows on fitted terms in ``compiled`` and warn.

        For each fitted factor, levels present elsewhere in the splice are recorded without
        widening a declared universe (``levels=`` or a grouping): ``Categorical`` pins them to
        its reference level under ``unseen`` ``"error"`` or ``"base"``, ``RandomEffect`` and
        ``FactorSmooth`` read them at the population value, and ``OrderedCategorical`` emits a
        warning for absent curve levels. Emits one warning per distinct notice across
        parameters.
        """
        said: dict[str, list[str]] = {}
        needed = _required_columns(compiled)
        for parameter, column, text in self._left_out:
            if column not in needed:
                text += f" The {self._piece} does not read this column."
            said.setdefault(text, []).append(parameter)
        for predictor in compiled:
            smooths = predictor.compiled.interaction_specs
            for _, spec, column in _factors(predictor.compiled.specs, smooths):
                absent, read = self._taught(spec, column, smooths)
                if absent:
                    text = (
                        f"column {column!r} has no rows for levels {sorted(absent, key=str)}. "
                        f"They {read}."
                    )
                    said.setdefault(text, []).append(predictor.name)
        for text, parameters in said.items():
            warn_caller(f"Splice {self._piece} ({', '.join(dict.fromkeys(parameters))}): {text}")

    def _taught(self, spec: Any, column: Hashable, smooths: Mapping) -> tuple[Sequence, str]:
        """Register absent splice levels on ``spec`` and return ``(warned_levels, reading)``.

        Ordered factors are not mutated and report only absent curve levels. Other terms
        record ``_levels_elsewhere`` within any declared or grouped universe; ``Categorical``
        also pins absent levels under ``unseen`` ``"error"`` or ``"base"`` and updates
        interaction smooths sharing ``column``.
        """
        absent = _absent(spec, *self._met(column))
        if isinstance(spec, OrderedCategorical):
            # Special levels sit off the curve and carry OrderedCategorical's own warning.
            named = spec._canonical(np.array(absent, dtype=object))
            on_curve = [level for level in named if level in spec._smooth_levels]
            return on_curve, f"take their place on the {self._piece}'s curve"
        grouping = getattr(spec, "_grouping", None)
        if spec._declared_levels is not None or grouping is not None:
            known = spec._levels if grouping is None else grouping.grouped_levels
            absent = [level for level in absent if level in known]
        spec._levels_elsewhere = tuple(absent)
        if not isinstance(spec, Categorical):
            named = absent if spec.unseen == "error" else ()
            return named, f"use the {self._piece}'s population value"
        if spec.unseen in _UNSEEN_POLICIES:
            spec.add_levels_without_rows(absent)
            for smooth in smooths.values():
                for side in ("cat", "cat1", "cat2"):
                    if getattr(smooth, f"{side}_name", None) == column:
                        setattr(smooth, f"_{side}_levels", list(spec._levels))
        return spec._pinned_levels, f"use the {self._piece}'s reference level {spec._base_level!r}"
