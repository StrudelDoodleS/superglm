"""NEON: Each term's columns before any coordinate its fit learned from the rows.

A fitted term reads a row through a basis that never moves (knots, levels, boundary) and then
through maps its fit learned: the smoothing transform, the centring of a margin or of a level's
curve, the orthogonal components of a polynomial, the average a blank row reads. ``raw_rows``
gives the columns before those maps, so sums of raw columns over different rows can be added and
the maps learned again from the total (``model.learned_terms``). ``averaged_rows`` gives the
further columns a term needs the average of, and ``term_inputs`` a term's inputs from a frame.

Not here: the rows kept between updates (``model.squeezed_rows``) and the learned maps.
"""

from __future__ import annotations

import copy
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm.features.interaction import (
    NumericCategorical,
    PolynomialCategorical,
    PolynomialInteraction,
    SplineCategorical,
    SplineNumeric,
    TensorInteraction,
    _margin_rows,
)
from superglm.features.missing import blank_rows, has_level, unpaired
from superglm.features.numeric import NumberScale
from superglm.features.ordered_categorical import (
    OrderedCategorical,
    resolve_interaction_parent_of,
)
from superglm.features.polynomial import Polynomial
from superglm.features.spline import _SplineBase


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
    column marking them, which is its level's column where it has a level of its own.
    """
    rows = np.asarray(_bare(spec).transform(*inputs), dtype=np.float64)
    if getattr(spec, "_blank", None) is None or has_level(spec):
        return rows
    return np.column_stack([rows, blank_rows(spec, inputs[0])])


def averaged_rows(spec: Any, inputs: Sequence[NDArray]) -> NDArray[np.float64]:
    """NEON: Return the further columns whose average over the rows ``spec``'s maps are learned from.

    The first column marks the rows that count: those with a value in both parents. The others
    are zero elsewhere: the margins of a tensor or a level's curve, and for a number that a slope
    is measured in, its place in its training range, that squared, and whether it has decimals.
    """
    if not isinstance(spec, TensorInteraction | SplineCategorical | NumericCategorical):
        return np.zeros((len(inputs[0]), 0))
    blanks = isinstance(spec, TensorInteraction | SplineCategorical) and spec._reads_blanks
    there = ~unpaired(*inputs) if blanks else np.ones(len(inputs[0]), dtype=bool)
    found = np.column_stack([np.ones(np.count_nonzero(there)), *_averaged(spec, inputs, there)])
    rows = np.zeros((len(there), found.shape[1]))
    rows[there] = found
    return rows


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
