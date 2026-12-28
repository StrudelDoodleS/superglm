"""Cross-piece level handling for a splice piece fitted on its own rows.

Each piece of a splice is fitted on its own rows with its declared terms so its fit matches
that piece fitted alone. :class:`PieceLevels` prepares a piece's predictors before the fit,
omitting any factor that cannot be fitted on fewer than two levels (with its interactions),
lowering any ordered polynomial to the powers the piece's observed curve levels can identify,
pinning the reference level implied by held level-curve smoothing strengths, and letting an
absent named ``base=`` fall back to ``"most_exposed"`` when levels are inferred from the data.
:meth:`PieceLevels.lambdas` drops held smoothing parameters for omitted terms and absent level
curves, and :meth:`PieceLevels.teach` registers levels from other rows of the splice on the
fitted terms afterwards and returns consolidated notes. ``threshold_stability`` uses the same
preparation for each candidate threshold.

Not here: levels absent from every training row of the splice remain unknown to any piece
that still reads the column and follow each term's own ``unseen`` policy.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame
from superglm._predictor_compiler import _labels_of
from superglm._warn import quiet_warnings
from superglm.distributional.prediction_design import _required_columns
from superglm.distributional.predictor import Predictor
from superglm.features.categorical import _UNSEEN_POLICIES, Categorical
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.missing import LEVEL, labelled, takes_blanks
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.polynomial import Polynomial
from superglm.features.random_effect import RandomEffect
from superglm.features.rebuild import base_names_level


def factorised(frame: EagerFrame) -> Callable[[Hashable], tuple[NDArray, Any]]:
    """Return a cached column factoriser yielding codes and distinct values (including blanks) for ``frame``."""
    return cache(lambda column: pd.factorize(frame.column_labels(column), use_na_sentinel=False))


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


def _covered(spec: Any, values: Any) -> tuple[Any, list]:
    """Return the raw ``values`` mapped by a ``Categorical`` grouping (including blanks) and the uncovered labels."""
    if not isinstance(spec, Categorical) or spec._grouping is None:
        return values, []
    known, labels = spec._grouping.original_to_group, np.asarray(labelled(spec, values)).tolist()
    mapped = np.array([pd.isna(label) or str(label) in known for label in labels], dtype=bool)
    return values[mapped], _read(spec, values[~mapped])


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


def _on_curve(spec: OrderedCategorical, levels: Sequence) -> list:
    """Return the distinct levels in ``levels`` that lie on ``spec``'s smooth curve (neither special nor blank)."""
    named = spec._canonical(np.array(levels, dtype=object))
    return [level for level in dict.fromkeys(named) if level in spec._smooth_levels]


def lower_degree(spec: Any, values: Any, column: Hashable, piece: str) -> tuple[Any, str] | None:
    """Return ``spec`` reduced to the polynomial powers identifiable from ``values``, and a warning note.

    Returns ``None`` when no reduction applies or no requested power is below the number of
    observed curve levels (``n`` distinct points identify powers up to ``n - 1``).
    """
    curve = getattr(spec, "_spline_obj", None)
    if not isinstance(curve, Polynomial):
        return None
    met = len(_on_curve(spec, _read(spec, values)))
    powers = [power for power in curve.powers if power < met]
    if not powers or len(powers) == len(curve.powers):
        return None
    lower = copy.copy(spec)
    lower._spline_obj = lower._spline = Polynomial(powers=powers)
    return lower, (
        f"column {column!r} has rows for {met} curve levels, too few for {curve!r}, "
        f"so the {piece} fits {lower._spline_obj!r} instead."
    )


class PieceLevels:
    """Cross-piece level state for one ``piece`` of a splice fitted on ``rows`` of ``frame``.

    ``frame`` holds all retained training rows of the splice and ``coded`` is its
    :func:`factorised` reader, shared between pieces. ``predictors`` holds the piece's
    predictors with unfittable single-level factors omitted, unidentifiable ordered
    polynomials lowered, held-strength reference levels pinned, and absent inferred
    ``base=`` levels reset to ``"most_exposed"``, without mutating the declared
    predictors. ``given`` is the caller's ``lambdas`` for the piece, and ``counts`` holds
    per-row frequency counts for ``frame`` (``None`` treats each row as one observation).
    """

    def __init__(
        self,
        piece: str,
        predictors: Sequence[Predictor],
        frame: EagerFrame,
        rows: NDArray[np.intp],
        coded: Callable[[Hashable], tuple[NDArray, Any]],
        given: Mapping[str, float] | float | None,
        counts: NDArray | None = None,
    ) -> None:
        self._piece, self._frame, self._rows, self._coded = piece, frame, rows, coded
        self._given, self._counts = given, None if counts is None else counts[rows]
        self._names = tuple(given) if isinstance(given, Mapping) else ()
        self._altered: list[tuple[str, Hashable, str]] = []
        self._gone: list[str] = []
        self.predictors = tuple(map(self._without_single_levels, predictors))

    def _met(self, column: Hashable) -> tuple[Any, Any, NDArray]:
        """Return distinct values of ``column`` in the splice and in this piece, with this piece's row counts."""
        codes, values = self._coded(column)
        counts = np.bincount(codes[self._rows], self._counts, minlength=len(values))
        return values, values[counts > 0], counts[counts > 0]

    def _without_single_levels(self, predictor: Predictor) -> Predictor:
        """Return ``predictor`` prepared for this piece without mutating it.

        Omits any factor that cannot be fitted on fewer than two levels (with its interactions),
        pins the reference level implied by held level-curve smoothing strengths, resets an
        absent inferred ``base=`` to ``"most_exposed"``, lowers any ordered polynomial this
        piece cannot identify, and records omitted terms and absent level-curve prefixes.
        """
        at, features, specs = predictor.name, predictor.features, predictor.interaction_specs
        parents = {f"{left}:{right}": (left, right) for left, right in predictor.interactions} | {
            name: s.parent_names for name, s in specs.items() if not isinstance(s, FactorSmooth)
        }
        dropped: set[Hashable] = set()
        changed: dict[Hashable, Any] = {}
        for name, spec, column in _factors(features, specs):
            if column not in self._frame.columns:
                continue  # The fit names the columns X lacks.
            values, here, counts = self._met(column)
            users = [term for term, pair in parents.items() if name in pair]
            absent = _absent(spec, values, here)
            own = list(dict.fromkeys(_read(spec, here)))
            declared = getattr(spec, "_declared_levels", None)
            declared = pd.Series(declared or self._frame.column_declared_categories(column) or [])
            named = _read(spec, declared.to_numpy())
            gone = [*absent, *(level for level in named if level not in own)]
            curves = [f"{at}:{term}[" for term in users]
            self._gone += [f"{curve}{level}]" for curve in curves for level in gone]
            if _has_one_level(spec, here, absent):
                terms = [term for term in (name, *users) if term not in dropped]
                level = min(_read(spec, here), key=lambda level: level == LEVEL)
                text = (
                    f"column {column!r} has rows for only one level ({level!r}), so the "
                    f"{self._piece} omits {', '.join(map(str, terms))}."
                )
                if outside := _covered(spec, here)[1]:
                    text += f" Its grouping does not cover {outside}."
                self._altered.append((at, column, text))
                dropped.update(terms)
            elif isinstance(spec, Categorical):
                if base_names_level(spec) and spec.base not in gone:
                    continue  # An explicit base= with rows here stands; the fit rejects an unknown one.
                base = self._unnamed(curves, own)
                # The reference level implied by the held strengths has no rows in this piece.
                lost = not base and self._unnamed(curves, gone)
                changed[name] = fresh = copy.copy(spec)
                if lost or (base_names_level(spec) and declared.empty):
                    fresh.base, fresh._base_is_level = "most_exposed", False
                if lost:
                    fresh._pinned_base = None
                    base = [fresh.resolve_binding(here, counts).base]
                    self._gone += [f"{curve}{base[0]}]" for curve in curves]
                if len(base) == 1:
                    fresh._pinned_base = base[0]
            elif (lower := lower_degree(spec, here, column, self._piece)) is not None:
                changed[name], text = lower
                self._altered.append((at, column, text))
        self._gone += [f"{at}:{term}" for term in dropped]
        if not dropped and not changed:
            return predictor
        return replace(
            predictor,
            features={n: changed.get(n, spec) for n, spec in features.items() if n not in dropped},
            interactions=tuple(
                pair for pair in predictor.interactions if ":".join(map(str, pair)) not in dropped
            ),
            interaction_specs={name: s for name, s in specs.items() if name not in dropped},
            interaction_order=tuple(n for n in predictor.interaction_order if n not in dropped),
        )

    def _unnamed(self, curves: Sequence[str], levels: Sequence) -> list:
        """Return elements of ``levels`` absent from the held smoothing names for ``curves``.

        A level curve carries a smoothing name for every level except the reference, so an
        unnamed level identifies the reference; returns ``[]`` if no held name matches ``curves``.
        """
        names = [name for name in self._names if name.startswith(tuple(curves))]
        named = {v for v in levels for c in curves for n in names if n.startswith(f"{c}{v}]")}
        return [level for level in levels if names and level not in {LEVEL, *named}]

    def lambdas(self) -> Mapping[str, float] | float | None:
        """Return the piece's smoothing strengths without omitted terms or absent level curves.

        A scalar strength is returned unchanged; an empty mapping becomes ``None``.
        """
        if not isinstance(self._given, Mapping):
            return self._given
        starts = tuple(f"{name}{end}" for name in self._gone for end in "#[")
        return {
            name: value
            for name, value in self._given.items()
            if name not in self._gone and not name.startswith(starts)
        } or None

    def teach(self, compiled: Sequence[Any]) -> list[str]:
        """Register levels from other splice rows on fitted terms in ``compiled`` and return notes.

        For each fitted factor, levels present elsewhere in the splice are recorded without
        widening a declared universe (``levels=`` or a grouping): ``Categorical`` pins them to
        its reference level under ``unseen`` ``"error"`` or ``"base"``, ``RandomEffect`` and
        ``FactorSmooth`` read them at the population value, and ``OrderedCategorical`` notes
        absent curve levels. Levels outside a grouping under ``unseen="error"`` are noted too.
        Returns one consolidated note per distinct message across parameters.
        """
        said: dict[str, list[str]] = {}
        needed = _required_columns(compiled)
        for parameter, column, text in self._altered:
            if column not in needed:
                text += f" The {self._piece} does not read this column."
            said.setdefault(text, []).append(parameter)
        for predictor in compiled:
            smooths = predictor.compiled.interaction_specs
            for _, spec, column in _factors(predictor.compiled.specs, smooths):
                values, here, _ = self._met(column)
                covered, outside = _covered(spec, values)
                if outside and spec.unseen == "error":
                    text = (
                        f"column {column!r} has levels {sorted(outside, key=str)} not covered by "
                        f"the {self._piece}'s grouping. The {self._piece} will refuse them at "
                        "prediction; add them to the grouping or pass unseen='base'."
                    )
                    said.setdefault(text, []).append(predictor.name)
                absent = _absent(spec, covered, here)
                absent, read = self._taught(spec, column, smooths, absent)
                if absent:
                    text = (
                        f"column {column!r} has no rows for levels {sorted(absent, key=str)}. "
                        f"They {read}."
                    )
                    said.setdefault(text, []).append(predictor.name)
        return [
            f"{self._piece} ({', '.join(dict.fromkeys(parameters))}): {text}"
            for text, parameters in said.items()
        ]

    def _taught(
        self, spec: Any, column: Hashable, smooths: Mapping, absent: list
    ) -> tuple[Sequence, str]:
        """Register the splice levels ``absent`` here on ``spec`` and return ``(warned_levels, reading)``.

        Ordered factors are not mutated and report only absent curve levels. Other terms
        record ``_levels_elsewhere`` within any declared or grouped universe; ``Categorical``
        also pins absent levels under ``unseen`` ``"error"`` or ``"base"`` and updates
        interaction smooths sharing ``column``.
        """
        if isinstance(spec, OrderedCategorical):
            # Special levels sit off the curve and carry OrderedCategorical's own warning.
            return _on_curve(spec, absent), f"take their place on the {self._piece}'s curve"
        if spec._declared_levels is not None and getattr(spec, "_grouping", None) is None:
            absent = [level for level in absent if level in spec._levels]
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
