"""NEON: Each term's columns before any coordinate its fit learned from the rows.

A fitted term reads a row through a basis that never moves (knots, levels, boundary) and then
through maps its fit learned: the smoothing transform, the centring of a margin or of a level's
curve, the orthogonal components of a polynomial, the average a blank row reads. ``raw_rows``
gives the columns before those maps, so sums of raw columns over different rows can be added and
the maps learned again from the total (``model.learned_terms``). ``averaged_rows`` gives the
further columns a term needs the average of, ``slope_rows`` those behind a number's average slope,
``numbers_by_level`` the number each level's own line or curve reads, ``numbers_read`` the one or
two that a number, a curve or a tensor reads. They read a factor as its ``places``, and
``term_inputs`` gives a term's inputs from a frame.

Not here: the rows kept between updates (``model.squeezed_rows``) and the learned maps.
"""

from __future__ import annotations

import copy
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from superglm.features.categorical import unseen_routing_quiet
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericCategorical,
    PolynomialCategorical,
    PolynomialInteraction,
    SplineCategorical,
    SplineNumeric,
    TensorInteraction,
    _margin_rows,
)
from superglm.features.missing import blank_rows, has_level, numbers_of, unpaired
from superglm.features.numeric import NumberScale, Numeric
from superglm.features.ordered_categorical import (
    OrderedCategorical,
    resolve_interaction_parent_of,
)
from superglm.features.polynomial import Polynomial
from superglm.features.spline import _SplineBase
from superglm.types import TensorMarginalInfo


def term_inputs(frame, name: Hashable, spec: Any, terms: Mapping, rows: NDArray) -> list[NDArray]:
    """NEON: Return the columns ``spec`` reads, on ``rows`` of ``frame``, as ``predict`` reads them."""
    parents = getattr(spec, "parent_names", None)
    if parents is None:
        return [frame.column_array(name)[rows]]
    return [
        resolve_interaction_parent_of(spec, terms.get(parent), frame.column_array(parent)[rows])[1]
        for parent in parents
    ]


def raw_rows(spec: Any, inputs: Sequence[NDArray]) -> NDArray[np.float64]:
    """NEON: Return ``spec``'s columns on ``inputs`` before any map its fit learned.

    A blank row is zero in the term's own columns. A main effect that takes blanks ends with a
    column marking them, which is its level's column where it has a level of its own. A level new
    to the first fit, which only a row of weight zero may have, reads as the base.
    """
    with unseen_routing_quiet():
        rows = np.asarray(_bare(spec).transform(*inputs), dtype=np.float64)
    if getattr(spec, "_blank", None) is None or has_level(spec):
        return rows
    return np.column_stack([rows, blank_rows(spec, inputs[0])])


def places(marks: NDArray[np.float64]) -> NDArray[np.intp]:
    """NEON: Return each row's place in a factor from its ``raw_rows``: 0 the base, j column j - 1.

    Blank rows that read the factor's average come after its levels.
    """
    return (marks @ np.arange(1.0, marks.shape[1] + 1.0)).astype(np.intp)


def averaged_rows(spec: Any, inputs: Sequence[NDArray]) -> NDArray[np.float64]:
    """NEON: Return the further columns whose average over the rows ``spec``'s maps are learned from.

    The first column marks the rows that count: those with a value (in both parents). The others
    are zero elsewhere: an ordered term's levels, the margins of a tensor or a level's curve, and
    for a number that a slope is measured in, its place in its training range, that squared, and
    whether it has decimals. A pair of factors gives ``_blank_pairs`` alone.
    """
    if isinstance(spec, CategoricalInteraction):
        return _blank_pairs(spec, inputs)
    if getattr(spec, "_blank", None) is not None:
        there = ~blank_rows(spec, inputs[0])
        return np.column_stack([there, *_ordered_levels(spec, inputs[0])]).astype(np.float64)
    if not isinstance(spec, TensorInteraction | SplineCategorical | NumericCategorical):
        return np.zeros((len(inputs[0]), 0))
    blanks = isinstance(spec, TensorInteraction | SplineCategorical) and spec._reads_blanks
    there = ~unpaired(*inputs) if blanks else np.ones(len(inputs[0]), dtype=bool)
    found = np.column_stack([np.ones(np.count_nonzero(there)), *_averaged(spec, inputs, there)])
    rows = np.zeros((len(there), found.shape[1]))
    rows[there] = found
    return rows


def _ordered_levels(spec: Any, column: NDArray) -> list[NDArray]:
    """NEON: Return a mark for each level of an ordered term but its blank one."""
    if not isinstance(spec, OrderedCategorical):
        return []
    labels = spec._resolved_labels(column)
    return [labels == level for level in spec._ordered_levels[:-1]]


def _blank_pairs(spec: CategoricalInteraction, inputs: Sequence[NDArray]) -> NDArray[np.float64]:
    """NEON: Mark the rows where one factor reads its average, by the other's level, and both.

    The first factor's levels come first, its base leading, then the second's, then both blank.
    """
    levels, others = np.arange(len(spec._non_base1) + 1), np.arange(len(spec._non_base2) + 1)
    first, second = (place[:, None] for place in inputs)
    one, other = first == len(levels), second == len(others)
    marks = [other & (first == levels), one & (second == others), one & other]
    return np.hstack(marks).astype(np.float64)


def numbers_by_level(spec: Any, inputs: Sequence[NDArray]) -> list[NDArray[np.float64]]:
    """NEON: Return the number that each level's own line or curve reads, blank on other rows.

    One column a level, the factor's base first; none for a term that is not by a factor.
    """
    if not isinstance(spec, SplineCategorical | NumericCategorical | PolynomialCategorical):
        return []
    x, place = np.asarray(inputs[0], dtype=np.float64), inputs[1]
    return [np.where(place == j, x, np.nan) for j in range(len(spec._non_base) + 1)]


def numbers_read(spec: Any, inputs: Sequence[NDArray]) -> list[NDArray[np.float64]]:
    """NEON: Return the numbers that a number, a curve or a tensor reads, blank on rows it does not.

    A tensor reads both of its numbers, on the rows that have both.
    """
    if isinstance(spec, Numeric | _SplineBase):
        return [numbers_of(spec, inputs[0])]
    if not isinstance(spec, TensorInteraction):
        return []
    there = ~unpaired(*inputs)
    return [np.where(there, np.asarray(each, dtype=np.float64), np.nan) for each in inputs]


def slope_rows(lines: Mapping, number: Hashable, inputs: Mapping) -> NDArray[np.float64]:
    """NEON: Return what each of ``lines`` in ``number`` adds per unit, on all rows and by level.

    The columns are 1 and each line's own (``inference._number_slope.keep_averages``), first on
    every row with a number and then, for each line by a factor, on those of each of its levels.
    """
    along = next(name for name, spec in lines.items() if isinstance(spec, SplineNumeric))
    each, marks = [(~unpaired(inputs[along][1])[:, None]).astype(np.float64)], []
    for name, spec in lines.items():
        if isinstance(spec, SplineNumeric):
            width = cast(TensorMarginalInfo, spec._marginal1).projection.shape[0]
            each.append(averaged_rows(spec, inputs[name])[:, 1 : 1 + width])
        elif isinstance(spec, NumericCategorical):
            marks.append(inputs[name][1][:, None] == np.arange(len(spec._non_base) + 1))
            each.append(marks[-1][:, 1:])
        else:
            other = inputs[name][int(spec.parent_names[0] == number)]
            each.append(np.asarray(other, dtype=np.float64)[:, None])
    columns = np.hstack(each)
    where = np.hstack([np.ones((len(columns), 1)), *marks])
    return (where[:, :, None] * columns[:, None, :]).reshape(len(columns), -1)


def _averaged(spec: Any, inputs: Sequence[NDArray], there: NDArray[np.bool_]) -> list[NDArray]:
    first, second = (np.asarray(each)[there] for each in inputs)
    if isinstance(spec, NumericCategorical):
        assert spec._number is not None
        return _number_columns(spec._number, np.asarray(first, dtype=np.float64))
    if isinstance(spec, SplineCategorical):
        return [np.asarray(spec._raw_rows(np.asarray(first, dtype=np.float64)))]
    margins = [_margin_rows(spec._marginal1, first)]
    if isinstance(spec, SplineNumeric):
        assert spec._number is not None
        return [*margins, *_number_columns(spec._number, np.asarray(second, dtype=np.float64))]
    return [*margins, _margin_rows(spec._marginal2, second)]


def _number_columns(scale: NumberScale, z: NDArray[np.float64]) -> list[NDArray]:
    """NEON: Return ``z``'s place in the first fit's range, that squared, and whether it has decimals."""
    place = (z - scale.lo) / ((scale.hi - scale.lo) or 1.0)
    return [place, place**2, z != np.rint(z)]


def _bare(spec: Any) -> Any:
    """NEON: Return a shallow copy of a built ``spec`` whose ``transform`` applies no learned map."""
    bare = copy.copy(spec)
    blank = getattr(spec, "_blank", None)
    if blank is not None:
        bare._blank = replace(blank, row=np.zeros_like(blank.row))
    for name in ("unseen", "_cat_unseen", "_cat1_unseen", "_cat2_unseen"):
        if hasattr(spec, name):
            setattr(bare, name, "base")
    if isinstance(spec, _SplineBase):
        bare._R_inv = bare._point_means = None
    elif isinstance(spec, OrderedCategorical):
        bare._spline = _bare(spec._basis_spline)
    elif isinstance(spec, Polynomial):
        _bare_polynomial(bare)
    elif isinstance(spec, PolynomialCategorical):
        bare._poly = _bare(spec._poly)
    elif isinstance(spec, PolynomialInteraction):
        bare._poly1, bare._poly2 = _bare(spec._poly1), _bare(spec._poly2)
        bare._n1, bare._n2 = len(bare._poly1.powers), len(bare._poly2.powers)
    elif isinstance(spec, SplineCategorical):
        bare._R_inv_dict, bare._projection = {}, None
    elif isinstance(spec, TensorInteraction):
        bare._R_inv = None
        bare._marginal1, bare._p1 = _uncentred(spec._marginal1)
        bare._marginal2, bare._p2 = _uncentred(spec._marginal2)
    return bare


def _bare_polynomial(bare: Polynomial) -> None:
    """NEON: Make ``bare`` give every Legendre column, the constant first, unscaled."""
    bare.powers = tuple(range(bare.degree + 1))
    bare._R = np.eye(bare.degree + 1)
    if bare._blank is not None:
        bare._blank = replace(bare._blank, row=np.zeros(bare.degree + 1))


def _uncentred(margin: Any) -> tuple[Any, int]:
    """NEON: Return ``margin`` reading its raw basis columns, and how many there are."""
    width = margin.projection.shape[0]
    return replace(margin, projection=np.eye(width)), width
