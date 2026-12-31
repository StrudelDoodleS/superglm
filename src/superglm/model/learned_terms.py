"""NEON: Learn each term's coordinates again from what sums of raw rows say, as a build learns them.

``Told`` holds what the rows kept say of one term: averages of its columns and its squeezed rows.
``learned`` returns the term with the maps a build on those rows would give it (a polynomial's
components, a blank row's average, a tensor's or a level curve's centring, the average a slope is
measured from), and ``own_columns`` its raw rows in those coordinates. ``keep_slope_averages``
records what ``inference._number_slope.keep_averages`` does. Knots, levels, boundaries, and the
smoothing transform, which the fit moves, are not touched here.

Not here: the raw columns (``model.raw_rows``) and the design blocks (``model.squeezed_design``).
"""

from __future__ import annotations

import copy
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, cast

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm._predictor_compiler import curve_info
from superglm.features._spline_build import projected_penalty, tensor_marginal_info
from superglm.features._spline_identifiability import projection_centred_on
from superglm.features._spline_penalties import structural_penalty_ranks
from superglm.features.interaction import (
    NumericCategorical,
    PolynomialCategorical,
    PolynomialInteraction,
    SplineCategorical,
    SplineNumeric,
    TensorInteraction,
    _declare_curve,
    _normalize_cardinal_margin,
    _normalize_tensor_penalty,
    _zero_at_blanks,
)
from superglm.features.missing import has_level
from superglm.features.numeric import NumberScale, scale_of
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.polynomial import Polynomial
from superglm.features.spline import CardinalCRSpline, _SplineBase
from superglm.types import GroupInfo, GroupSlice, TensorMarginalInfo


@dataclass(frozen=True)
class Told:
    """NEON: What the rows kept say of one term.

    ``average`` and ``weighted`` are the averages of its raw columns, and ``averaged`` and
    ``fitted`` those of its ``averaged_rows``: the first of each pair under the weights a build
    centres on, the second under the fit's weights. ``counts`` are the rows behind each raw column,
    and ``shift`` is the weighted total of the offset on a main effect's blank rows.
    """

    average: NDArray[np.float64]
    weighted: NDArray[np.float64]
    averaged: NDArray[np.float64]
    fitted: NDArray[np.float64]
    counts: NDArray[np.float64]
    shift: float
    rows: NDArray[np.float64]
    weights: NDArray[np.float64]


def learned(spec: Any, told: Told, terms: Mapping[Hashable, Any]) -> Any:
    """NEON: Return a copy of built ``spec`` in the coordinates a build on the rows kept would learn.

    ``terms`` holds the main effects already learned, which an interaction reads.
    """
    found = copy.deepcopy(spec)
    if isinstance(found, TensorInteraction):
        _learn_margins(found, told, terms)
    elif isinstance(found, NumericCategorical):
        found._number = _scale(cast(NumberScale, found._number), told.averaged)
    elif isinstance(found, PolynomialCategorical):
        found._poly = _zero_at_blanks(terms[found.poly_name])
    elif isinstance(found, PolynomialInteraction):
        found._poly1 = _zero_at_blanks(terms[found.poly1_name])
        found._poly2 = _zero_at_blanks(terms[found.poly2_name])
    elif not isinstance(found, SplineCategorical):
        _learn_main_effect(found, told)
    return found


def own_columns(spec: Any, rows: NDArray[np.float64]) -> NDArray[np.float64]:
    """NEON: Return raw ``rows`` of a ``learned`` term in its own coordinates, blank rows filled in.

    A curve's columns stay on its raw basis, where its block's own projection reads them.
    """
    if isinstance(spec, TensorInteraction):
        assert spec._marginal1 is not None and spec._marginal2 is not None
        return rows @ np.kron(spec._marginal1.projection, spec._marginal2.projection)
    if isinstance(spec, PolynomialInteraction):
        return rows @ np.kron(_components(spec._poly1), _components(spec._poly2))
    if isinstance(spec, PolynomialCategorical):
        return rows @ np.kron(np.eye(len(spec._non_base)), _components(spec._poly))
    if getattr(spec, "_blank", None) is None:
        return rows @ _components(spec) if polynomial_behind(spec) is not None else rows
    own, gap = rows[:, :-1], rows[:, -1:]
    if polynomial_behind(spec) is not None:
        own = own @ _components(spec)
    fill = spec._blank.row if len(spec._blank.row) == own.shape[1] else np.zeros(own.shape[1])
    own = own + gap * fill
    return np.column_stack([own, gap]) if has_level(spec) else own


# ── main effects ──────────────────────────────────────────────────────────────


def polynomial_behind(spec: Any) -> Polynomial | None:
    """NEON: Return the polynomial behind a main effect, an ordered term's inner one included."""
    inner = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
    return inner if isinstance(inner, Polynomial) else None


def _components(spec: Any) -> NDArray[np.float64]:
    """NEON: Return the map from Legendre columns, the constant first, to a polynomial's columns."""
    poly = cast(Polynomial, polynomial_behind(spec))
    whole = scipy.linalg.solve_triangular(poly._R, np.eye(poly.degree + 1), lower=False)
    return whole[:, list(poly.powers)]


def _learn_main_effect(found: Any, told: Told) -> None:
    """NEON: Set a polynomial's components and the average a blank row reads on ``found`` in place."""
    poly, blank = polynomial_behind(found), getattr(found, "_blank", None)
    own = told.rows if blank is None else told.rows[:, :-1]
    if poly is not None:
        # The components are orthonormal over the rows with a value.
        there = 1.0 if blank is None else 1.0 - told.weighted[-1]
        poly._R = poly._factor_of(own[:, : poly.degree + 1], told.weights) / np.sqrt(there)
    if blank is None:
        return
    row = blank.row
    learns = isinstance(found, _SplineBase | Polynomial) or found._term_kind == "numeric"
    if learns or not has_level(found):
        streams = getattr(found, "_build_weight", "sample")
        average = told.average if streams == "geometry" else told.weighted
        row = average[:-1] / (1.0 - average[-1])
        row = row if poly is None else row @ _components(found)
    found._blank = replace(blank, row=row, n_rows=round(float(told.counts[-1])))


# ── interactions ──────────────────────────────────────────────────────────────


def _scale(first: NumberScale, averaged: NDArray) -> NumberScale:
    """NEON: Return a number's scale from averages of its place in the ``first`` fit's range."""
    if first.hi == first.lo:
        return first
    there, (place, square, decimals) = averaged[0], averaged[-3:]
    middle, span = place / there, first.hi - first.lo
    spread = span * np.sqrt(max(square / there - middle**2, 0.0))
    return scale_of(first.lo, first.hi, first.lo + span * middle, spread, whole=decimals == 0.0)


def _learn_margins(found: TensorInteraction, told: Told, terms: Mapping) -> None:
    """NEON: Centre both margins of ``found`` on the rows kept, in place."""
    first, second = cast(TensorMarginalInfo, found._marginal1), found._marginal2
    assert second is not None
    width = first.projection.shape[0]
    if isinstance(found, SplineNumeric):
        found._number = _scale(cast(NumberScale, found._number), told.averaged)
        # The curve is centred on the fitting weights (``SplineNumeric._marginal_ingredients``).
        found._marginal1 = _centred(first, told.fitted[1 : 1 + width], terms[found.feat1_name])
        found._marginal2 = replace(second, projection=found._in_spreads(second.knots[1:-1]))
        return
    found._marginal1 = _centred(first, told.averaged[1 : 1 + width], terms[found.feat1_name])
    found._marginal2 = _centred(second, told.averaged[1 + width :], terms[found.feat2_name])


def _centred(margin: TensorMarginalInfo, average: NDArray, parent: Any) -> TensorMarginalInfo:
    """NEON: Return ``margin`` centred on rows whose raw basis columns have this ``average``.

    ``tensor_marginal_info`` reads the rows only through that average, so it is given a few points
    of the range with (signed) weights under which the basis has it.
    """
    spline: Any = cast(Any, margin.raw_basis_eval).__self__
    ends = np.concatenate([[margin.lo], np.sort(spline.fitted_knots), [margin.hi]])
    points = np.unique(ends[:-1, None] + np.diff(ends)[:, None] * np.linspace(0.0, 1.0, 6))
    basis = np.asarray(spline._basis_matrix(points).toarray())
    found = tensor_marginal_info(
        spline,
        points,
        support=points,
        counts=np.linalg.lstsq(basis.T, average, rcond=None)[0],
        precision=np.ones(len(points)),
        root_coordinates=margin.penalty_root is not None,
    )
    inner = parent._basis_spline if isinstance(parent, OrderedCategorical) else parent
    borrowed = isinstance(spline, CardinalCRSpline) and not isinstance(inner, CardinalCRSpline)
    if borrowed or spline.period is not None:
        _normalize_cardinal_margin(found)
    return replace(found, basis=np.empty((0, found.K_eff)))


def curve_info_of(
    spec: Any, told: Told, group: GroupSlice, rows: NDArray, weights: NDArray
) -> GroupInfo:
    """NEON: Return the penalty of a curve, or of a level's curve, centred on the rows kept.

    ``rows`` are its squeezed raw columns, which say whether the rows settle its straight part.
    """
    if not isinstance(spec, SplineCategorical):
        curve = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
        centred = partial(projection_centred_on, told.average[: rows.shape[1]])
        return curve_info(curve, *projected_penalty(curve, centred), rows, weights)
    curve = spec._spline_spec
    projected_penalty(curve, partial(projection_centred_on, told.averaged[1:]))
    projection = spec._projection = curve._interaction_projection
    omega = curve._build_penalty()
    omega = omega if projection is None else projection.T @ omega @ projection
    info = GroupInfo(
        columns=None,
        n_cols=len(omega),
        penalty_matrix=omega,
        reparametrize=True,
        projection=projection,
    )
    info.structural_ranks = structural_penalty_ranks(curve, info)
    _declare_curve(spec, group.level, info, rows, weights, True)
    return info


def tensor_infos(spec: TensorInteraction, split: bool) -> list[GroupInfo]:
    """NEON: Return the groups of a ``learned`` tensor: its penalties in its new coordinates.

    ``split`` says whether the first fit gave a decomposed tensor its bilinear group.
    """
    m1, m2 = cast(TensorMarginalInfo, spec._marginal1), cast(TensorMarginalInfo, spec._marginal2)
    first, second = (
        _normalize_tensor_penalty(m.penalty) if m.normalize_penalty else m.penalty for m in (m1, m2)
    )
    omegas = np.kron(first, np.eye(m2.K_eff)), np.kron(np.eye(m1.K_eff), second)
    infos = spec._build_group_infos(*omegas, unidentified=int(spec._decompose and not split))
    return [infos] if isinstance(infos, GroupInfo) else infos


def keep_slope_averages(interactions: Mapping, told: Mapping[Hashable, Told]) -> None:
    """NEON: Record on each curve-by-number term what the number's other slopes add on average."""
    for slope in interactions.values():
        if isinstance(slope, SplineNumeric):
            slope._beside = {
                name: _slope_average(name, interactions[name], slope, told)
                for name in slope._beside
            }


def _slope_average(name: Hashable, spec: Any, slope: SplineNumeric, told: Mapping) -> NDArray:
    """NEON: Return what ``spec`` adds per unit of ``slope``'s number, averaged over the rows."""
    if isinstance(spec, SplineNumeric):
        margin = cast(TensorMarginalInfo, spec._marginal1)
        width = margin.projection.shape[0]
        return spec._per_spread(told[name].fitted[1 : 1 + width] @ margin.projection)
    first, second = spec.parent_names
    if isinstance(spec, NumericCategorical):
        return told[second].weighted[: len(spec._non_base)]
    average = told[second if first == slope.feat2_name else first].weighted[:1]
    assert slope._number is not None
    return average if first != second else 2.0 * average + slope._number.step
