"""Align factor terms across a splice's pieces when trained levels are absent from one piece.

Each piece of a splice is fitted on its own subset of the training rows (for
example, the tail sees only rows above the threshold), so a factor level present
elsewhere in the splice may have no rows in that piece, or the piece may see
fewer than two levels of a factor.

:func:`piece_levels` returns a :class:`PieceLevels` with adapted copies of the
piece's predictors before fitting: it records absent trained levels on each
factor term, omits non-pooled factors with fewer than two levels present
(together with their interactions), and collects dropped smoothing-penalty
prefixes so :meth:`PieceLevels.lambdas` strips their fixed smoothing parameters.
:func:`warn_piece_levels` reports omitted factors and absent trained levels
after the piece is fitted.

Not here: levels absent from every training row of the splice remain unknown
here and follow each term's own ``unseen`` policy.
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
    """Adapted predictors and drop metadata for fitting one piece of a splice.

    ``predictors`` holds the piece's adapted predictor definitions; ``left_out``
    records ``(parameter, column, level, terms)`` for each omitted single-level
    factor; ``gone`` lists smoothing-penalty name prefixes for omitted terms and
    absent level curves (such as ``"scale:x:g[c]"``).
    """

    predictors: tuple[Predictor, ...]
    left_out: tuple[tuple[str, Hashable, Any, tuple[Hashable, ...]], ...] = ()
    gone: tuple[str, ...] = ()

    def lambdas(self, given: Mapping[str, float]) -> dict[str, float]:
        """Return ``given`` without smoothing parameters for omitted terms or absent level curves."""
        starts = tuple(f"{name}{end}" for name in self.gone for end in "#[")
        return {
            name: value
            for name, value in given.items()
            if name not in self.gone and not name.startswith(starts)
        }


def _reading(
    spec: Any, here: NDArray, elsewhere: NDArray, *, blanks: bool, declared: bool
) -> tuple[Any, set]:
    """Adapt a factor spec for a piece with rows at ``here`` and none at ``elsewhere``.

    Returns ``(adapted_spec, absent_levels)``, leaving ``spec`` unchanged when no
    grouped levels are absent or the piece fit will reject blank rows itself.
    Returns ``None`` as the spec when fewer than two levels have rows, unless
    ``spec`` is a ``RandomEffect`` or a ``FactorSmooth`` with ``basis="fs"``.
    ``blanks`` flags missing values in the piece; ``declared`` flags a column
    whose dtype declares its categories.
    """
    own = set(_labels_of(spec, here))
    others = set(_labels_of(spec, elsewhere)) - own
    # Leave blank-row rejection to the piece fit when the term refuses blanks.
    if not others or (blanks and not takes_blanks(spec)):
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
    """Adapt ``predictors`` for a splice piece fitted on ``rows`` of ``frame``.

    ``frame`` holds all training rows kept by the splice and ``coded`` returns
    cached ``(codes, distinct_labels)`` pairs per column. The declared terms are
    never mutated and remain unchanged for any factor whose trained levels all
    have rows in the piece.
    """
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
    """Emit one warning per omitted factor or factor with absent trained levels in ``piece``.

    ``compiled`` holds the piece's fitted compiled predictors; identical messages
    across parameters of the same piece are combined into one warning.
    """
    said: dict[str, list[str]] = {}
    for parameter, column, level, terms in levels.left_out:
        text = (
            f"column {column!r} has rows for only one level ({level!r}), so the {piece} omits "
            f"{', '.join(map(str, terms))}. Other levels use the same {piece} as {level!r}."
        )
        said.setdefault(text, []).append(parameter)
    for predictor in compiled:
        specs, smooths = predictor.compiled.specs, predictor.compiled.interaction_specs
        for column, spec in [
            *specs.items(),
            *((s.group, s) for s in smooths.values() if isinstance(s, FactorSmooth)),
        ]:
            absent, read = (
                getattr(spec, "_pinned_levels", ()),
                f"use the {piece}'s population value",
            )
            if absent:
                read = f"use the {piece}'s reference level {spec._base_level!r}"
            elif isinstance(spec, RandomEffect | FactorSmooth) and spec.unseen == "error":
                absent = spec._levels_elsewhere
            elif isinstance(spec, OrderedCategorical):
                # Special levels sit off the curve and carry OrderedCategorical's own warning.
                free = {str(level) for level in spec._special_display}
                absent = [v for v in getattr(spec, "_levels_elsewhere", ()) if str(v) not in free]
                read = f"take their place on the {piece}'s curve"
            if absent:
                text = (
                    f"column {column!r} has no rows for levels {sorted(absent, key=str)}. "
                    f"They {read}."
                )
                said.setdefault(text, []).append(predictor.name)
    for text, parameters in said.items():
        warn_caller(f"Splice {piece} ({', '.join(dict.fromkeys(parameters))}): {text}")
