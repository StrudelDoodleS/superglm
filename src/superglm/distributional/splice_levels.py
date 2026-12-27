"""NEON: the factor levels a splice was trained on, as a piece fitted on part of the rows reads
them. :func:`piece_levels` gives a level only other rows have a reading in the piece's terms,
before the piece is fitted, and leaves out a factor of which the piece has one level;
:func:`warn_piece_levels` says both, after. A level no training row has is not known here, so
each term refuses it, or reads it by its own ``unseen=``, as before.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm._frame import EagerFrame
from superglm._predictor_compiler import _labels_of
from superglm._warn import warn_caller
from superglm.distributional.predictor import Predictor
from superglm.features.categorical import _UNSEEN_POLICIES, Categorical
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.missing import LEVEL, takes_blanks
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.random_effect import RandomEffect


class PieceLevels(NamedTuple):
    """NEON: ``predictors`` as the piece's rows can fit them; ``left_out``, the ``(parameter,
    column, level, terms)`` of each factor with one level there; ``gone``, the beginnings of the
    penalty names of the terms and level curves the piece does not have (``"scale:x:g[c]"``)."""

    predictors: tuple[Predictor, ...]
    left_out: tuple[tuple[str, Hashable, Any, tuple[Hashable, ...]], ...] = ()
    gone: tuple[str, ...] = ()

    def lambdas(self, given: Mapping[str, float]) -> dict[str, float]:
        """NEON: ``given`` less the names of the terms and level curves the piece does not have."""
        starts = tuple(f"{name}{end}" for name in self.gone for end in "#[")
        return {
            name: value
            for name, value in given.items()
            if name not in self.gone and not name.startswith(starts)
        }


def _reading(
    spec: Any, here: NDArray, elsewhere: NDArray, *, blanks: bool, declared: bool
) -> tuple[Any, set]:
    """NEON: a factor term for a piece with rows at the labels ``here`` and none at ``elsewhere``,
    and the term's levels without rows. The term is None where one level has rows, unless its
    levels share one curve or one variance. ``blanks``: the piece has blank rows; ``declared``:
    the column's dtype gives the levels."""
    own = set(_labels_of(spec, here))
    others = set(_labels_of(spec, elsewhere)) - own
    if not others or (blanks and not takes_blanks(spec)):  # NEON: the fit refuses the blank rows
        return spec, set()
    if blanks and spec.missing == "level":
        own.add(LEVEL)
    pooled = isinstance(spec, RandomEffect) or (
        isinstance(spec, FactorSmooth) and spec.basis == "fs"
    )
    if len(own) < 2 and not pooled:
        return None, others
    spec = copy.copy(spec)
    ordered = isinstance(spec, OrderedCategorical)
    spec._levels_elsewhere = tuple(others if ordered else elsewhere.tolist())
    if isinstance(spec, Categorical):
        routed = spec.unseen not in _UNSEEN_POLICIES and spec.unseen in own
        if not (declared or routed):
            distinct = np.concatenate([here, elsewhere])
            if spec._grouping is not None:
                covered = spec._grouping.original_to_group
                distinct = distinct[[str(label) in covered for label in distinct]]
            spec.apply_level_binding(replace(spec.resolve_binding(distinct), base=None))
    elif isinstance(spec, FactorSmooth) and spec._declared_levels and not pooled:
        if not spec._selects_lines:
            spec._declared_levels = [level for level in spec._declared_levels if level in own]
    return spec, others


def piece_levels(
    predictors: Sequence[Predictor],
    frame: EagerFrame,
    rows: NDArray[np.intp],
    coded: Callable[[Hashable], tuple[NDArray, Any]],
) -> PieceLevels:
    """NEON: ``predictors`` for a piece fitted on ``rows`` of ``frame``, the splice's training
    rows, each column's codes and distinct labels read from ``coded``. The terms given are not
    changed, and are the ones returned where every level has rows."""
    if len(rows) == len(frame):
        return PieceLevels(tuple(predictors))
    fitted, left_out, gone = [], [], []
    for predictor in predictors:
        at, features = predictor.name, dict(predictor.features)
        specs = dict(predictor.interaction_specs)
        factors = [
            (features, name, name)
            for name, spec in features.items()
            if isinstance(spec, Categorical | OrderedCategorical | RandomEffect)
        ] + [(specs, name, s.group) for name, s in specs.items() if isinstance(s, FactorSmooth)]
        parents = {f"{left}:{right}": (left, right) for left, right in predictor.interactions} | {
            name: s.parent_names for name, s in specs.items() if not isinstance(s, FactorSmooth)
        }
        dropped: dict[Hashable, Hashable] = {}
        only: dict[Hashable, Any] = {}
        for terms, name, column in factors:
            if column not in frame.columns:
                continue
            codes, distinct = coded(column)
            counts = np.bincount(codes[rows] + 1, minlength=len(distinct) + 1)
            met = counts[1:] > 0
            if met.all():
                continue
            labels = np.asarray(distinct)
            terms[name], others = _reading(
                terms[name],
                labels[met],
                labels[~met],
                blanks=bool(counts[0]),
                declared=frame.column_declared_categories(column) is not None,
            )
            users = [term for term, pair in parents.items() if terms is features and name in pair]
            gone += [f"{at}:{term}[{level}]" for term in users for level in others]
            if terms[name] is None:
                own = _labels_of(predictor.features.get(column), labels[met])
                only[column] = own[0] if own else LEVEL
                dropped |= {term: column for term in (name, *users) if term not in dropped}
        gone += [f"{at}:{term}" for term in dropped]
        left_out += [
            (at, column, level, tuple(term for term, of in dropped.items() if of == column))
            for column, level in only.items()
        ]
        fitted.append(
            replace(
                predictor,
                features={name: spec for name, spec in features.items() if name not in dropped},
                interactions=tuple(
                    pair
                    for pair in predictor.interactions
                    if ":".join(map(str, pair)) not in dropped
                ),
                interaction_specs={n: spec for n, spec in specs.items() if n not in dropped},
                interaction_order=tuple(n for n in predictor.interaction_order if n not in dropped),
            )
        )
    return PieceLevels(tuple(fitted), tuple(left_out), tuple(gone))


def warn_piece_levels(piece: str, levels: PieceLevels, compiled: Sequence[Any]) -> None:
    """NEON: one warning for each factor the ``piece`` left out and for each it reads without
    rows, naming the piece, the column and the levels. ``compiled``: its fitted predictors."""
    said: dict[str, list[str]] = {}
    for parameter, column, level, terms in levels.left_out:
        text = (
            f"column {column!r} has rows at one level only, {level!r}, so there is nothing to "
            f"estimate: left out of the {piece}: {', '.join(map(str, terms))}. Other levels read "
            f"the same {piece} as {level!r}."
        )
        said.setdefault(text, []).append(parameter)
    for predictor in compiled:
        specs, smooths = predictor.compiled.specs, predictor.compiled.interaction_specs
        for column, spec in [
            *specs.items(),
            *((s.group, s) for s in smooths.values() if isinstance(s, FactorSmooth)),
        ]:
            absent, read = getattr(spec, "_pinned_levels", ()), f"the {piece}'s population value"
            if absent:
                read = f"the {piece}'s reference level {spec._base_level!r}"
            elif isinstance(spec, RandomEffect | FactorSmooth) and spec.unseen == "error":
                absent = spec._levels_elsewhere
            elif isinstance(spec, OrderedCategorical):
                # NEON: a special level is off the curve, and the library's own warning names it.
                free = {str(level) for level in spec._special_display}
                absent = [v for v in getattr(spec, "_levels_elsewhere", ()) if str(v) not in free]
                read = f"their place on the {piece}'s curve"
            if absent:
                text = (
                    f"column {column!r} has no rows at levels {sorted(absent, key=str)}, which "
                    f"are read at {read}."
                )
                said.setdefault(text, []).append(predictor.name)
    for text, parameters in said.items():
        warn_caller(f"NEON: splice {piece} ({', '.join(dict.fromkeys(parameters))}): {text}")
