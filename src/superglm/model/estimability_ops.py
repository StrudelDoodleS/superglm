"""Predictions that lean on what neither the training data nor the penalty determine.

R's ``predict.lm(rankdeficient = "warnif")`` (R >= 4.3): a rank-deficient fit
determines ``x' beta`` only for rows ``x`` in the row space of its design, so
a prediction off that space is returned as computed and named in one warning.
A row ``r`` is off the space when its share along the undetermined directions
exceeds a tolerance relative to its own size,

    ||r N|| > tol ||r||,    tol = 1e-6,

with ``N`` an orthonormal basis of those directions: Lenth, *Estimability
Tools for Package Developers*, R Journal 7(1), 2015, whose test this is
(rotation invariant, so no choice of basis moves it), at ``predict.lm``'s
default ``tol``.  A row of the training design reads rounding there.  A row
the record treats as determined only up to its rank cut (a near alias the
data rank truncated) can read a share near ``tol`` and warn, as it does in
``predict.lm``.  The warning is advisory: the prediction is unchanged.

**Which fits are tested.**  Dense ``SuperGLM`` fits that carry both rank records
below, and structured fits whose nested factor is retained (``_structured_null``).
A newly binned fit records directions from its fitted bin representatives
and tests the exact rows it predicts. Older binned saves are silent, as are
fits with a ``FactorSmooth`` term, structured factors kept for a lazy rebuild,
and fits whose column centres make the check unresolvable in float64
(``_resolvable``). ``SuperLSS`` has its own ``predict``.

**The directions.**  The fit's data rank (``RankInfo.data``, the decomposition
of the centred data Gram ``X_c' W X_c`` the fit already decided) records the
null space of the centred design.  A penalised fit determines a direction of
that space wherever its penalty ``S`` has curvature there (a random effect's
level sum under its zero-mean prior, a spline's wiggle): along a data-null
``n``, ``n' (X_c' W X_c + S) n = n' S n``, so the null space of the penalised
Hessian, which the fit also decided (``RankInfo.augmented``, at its own
scale-aware rank cut), is exactly the part no penalty curves.  Only the
intersection of the two recorded null spaces is tested: the principal
directions between them whose squared sine is at most ``FREE_SINE_CUT``.
Penalty null spaces are structural, so a shared direction's squared sine is
the bases' rounding and any penalised one's is one. The check uses the fit's
existing rank records without reading any training rows.

A structured fit has no dense records: its nested factor decided the penalised
Hessian's rank on its border, so the null basis it holds, ``[-F z; z]`` for
every border direction it dropped, exact or a truncated near copy, is that
intersection already, read in the centred data columns' norms.

The design with its intercept, ``[1, X]``, has null vectors ``[-c' n; n]`` for
each such ``n`` (``c`` the record's weighted column centre), so a scoring row
``[1, x]`` reads ``(x - c)' n``.

A direction of a level's curve that its rows and its penalty both leave unseen is in no
record: the fit's design leaves it out.  ``unseen_curve_rows`` names the rows that read it.

**The scale.**  The record decided its rank on columns equilibrated by
``D = column_scale`` (the norms of the centred weighted columns); the
intercept's column has norm ``sqrt(sum W)``.  The test is read in that scale,
where the bases are orthonormal: a row is ``[1 / sqrt(sum W), (x - c) / D]``
and a direction ``D n``, normalised.  A column the record holds structurally
null (``D = 0``: constant on the training rows) takes the intercept's norm when
it belongs to a whitened curve, and unit scale otherwise (``_with_units``).
Each row is scaled by a power of two (exact) before it is divided by ``D``,
projected or its norm taken, LAPACK's ``xLASSQ`` scaled sum of squares, so no
finite row overflows.

**Coordinates.**  The record is in the solver's columns.  A spline term whose
public columns lose their training means ``m`` (``runtime_canonicalize``)
keeps its coefficients, so a direction is the same coefficient vector in the
public model and its centre is ``c - m`` there.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from superglm._roundoff import SQRT_EPS, UNIT_ROUNDOFF
from superglm._row_arrays import row_blocks

# ``predict.lm``'s ``tol`` (R >= 4.3, ``rankdeficient = "warnif"``), on the
# share ``||r N|| / ||r||`` of Lenth (2015).  Training rows read rounding,
# about ``u`` times the record's null-space error; a constructed row off the
# span reads order one.  The gap between the two is reported by the tests.
PREDICTION_TOLERANCE = 1e-6

#: Relative tolerance for exact REML level-hold directions (which shift excluded rows by
#: order 1): a projection below this fraction of 1 and of the contrast's term sum is rounding.
HELD_TOLERANCE = 1e-12

# A data-null direction is free when its squared sine to the penalised Hessian's
# null space is at most this: a shared direction reads the two recorded bases'
# rounding (below 1e-15 on every sweep fixture), a penalised one reads one.
FREE_SINE_CUT = SQRT_EPS

# Rows per block when a term's design rows are formed: about 2**20 entries.
_BLOCK_ENTRIES = 2**20

_QUIET: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "superglm_non_estimable_prediction_quiet", default=False
)


class NonEstimablePredictionWarning(UserWarning):
    """Some predicted rows lean on directions the training data and the penalty do not determine.

    ``rows`` holds their positions in the order predicted, as R's
    ``"non-estim"`` attribute does.  Their predictions are returned unchanged:
    the published fit's values, which its constraint fixes there rather than
    the data. Dense fits, including fits with binned splines, and structured
    random-effect fits can give this warning (``superglm.model.estimability_ops``).
    """

    def __init__(self, message: str, rows: NDArray) -> None:
        super().__init__(message)
        self.rows = np.asarray(rows, dtype=np.intp)

    def __reduce__(self):
        # pickled with its rows, so a warning raised in a worker process arrives whole
        return (type(self), (str(self), self.rows))


@contextlib.contextmanager
def non_estimable_warning_quiet():
    """Inside, ``predict`` does not test its rows: a reader of its means, not ``predict``."""
    token = _QUIET.set(True)
    try:
        yield
    finally:
        _QUIET.reset(token)


@dataclass(frozen=True)
class DataNullDirections:
    """The tested directions in public coordinates, with the scale they are read in.

    ``dual`` (``p x k``) is orthonormal: ``D n`` on the record's columns, zero
    elsewhere.  ``scale`` is ``D`` (one on a structurally null column, zero on
    a column outside the record, which no direction reaches) and ``centre``
    the public centre rows are read about.  ``alpha_scale`` is ``sqrt(sum W)``.
    ``outside`` holds, for every data-null direction, its squared sine to the
    penalised Hessian's null space, ascending; the kept directions are those
    at or below ``FREE_SINE_CUT`` (the restriction's evidence: its gap).
    """

    dual: NDArray
    scale: NDArray
    centre: NDArray
    alpha_scale: float
    outside: NDArray


def _has_binned_spline(model) -> bool:
    from superglm.dm_builder import should_discretize

    discrete = bool(getattr(model, "_discrete", False))
    return any(should_discretize(spec, discrete) for spec in getattr(model, "_specs", {}).values())


def _has_factor_smooth(model) -> bool:
    from superglm.features.factor_smooth import FactorSmooth

    interactions = getattr(model, "_interaction_specs", {}) or {}
    return any(isinstance(spec, FactorSmooth) for spec in interactions.values())


def _records(model):
    """The fit's result and its two dense rank records, or ``None`` when either is missing."""
    result = getattr(model, "_result", None)
    rank_info = getattr(result, "rank_info", None)
    data = getattr(rank_info, "data", None)
    augmented = getattr(rank_info, "augmented", None)
    if result is None or data is None or augmented is None:
        return None
    return result, rank_info, data


def _dual_null_basis(record) -> NDArray | None:
    """The record's null basis in its equilibrated scale, columns normalised, or ``None``."""
    null = record.null_basis()
    if null.shape[1] == 0:
        return None
    column_scale = np.asarray(record.column_scale, dtype=np.float64)
    scaled = column_scale > 0.0
    dual = np.array(null, dtype=np.float64)
    if record.equilibrated_null_basis is not None:
        dual[scaled] = record.equilibrated_null_basis[scaled]
    else:
        dual[scaled] = null[scaled] * column_scale[scaled, None]
    norms = np.linalg.norm(dual, axis=0)
    kept = norms > np.finfo(np.float64).eps
    if not np.any(kept):
        return None
    return dual[:, kept] / norms[kept]


def _orthonormal(basis: NDArray) -> NDArray:
    """An orthonormal basis of ``basis``'s columns (a thin QR of a few columns)."""
    if basis.shape[1] == 0:
        return basis
    q, _ = np.linalg.qr(basis)
    return q


def _penalty_free(rank_info, dual: NDArray, local_scale: NDArray):
    """The part of ``span(dual)`` the penalised Hessian leaves null, and every squared sine.

    ``dual`` is the data-null basis in the record's scale.  The penalised
    Hessian's recorded null basis, read in the same scale, is orthonormalised;
    the singular values of their overlap are the cosines of the principal
    angles between the two spaces.  A direction is kept when its squared sine
    is at most ``FREE_SINE_CUT``.
    """
    augmented = rank_info.augmented
    if augmented is rank_info.data:  # unpenalised: one decomposition
        return dual, np.zeros(dual.shape[1])
    if augmented.width != dual.shape[0]:
        return dual[:, :0], np.ones(dual.shape[1])
    held = augmented.null_basis()
    if held.shape[1] == 0:
        return dual[:, :0], np.ones(dual.shape[1])
    held = _orthonormal(held * local_scale[:, None])
    basis = _orthonormal(dual)
    left, cosines, _ = np.linalg.svd(basis.T @ held, full_matrices=True)
    sines = np.ones(dual.shape[1])
    sines[: cosines.size] = np.maximum(0.0, 1.0 - cosines**2)
    order = np.argsort(sines, kind="stable")
    sines, left = sines[order], left[:, order]
    return basis @ left[:, sines <= FREE_SINE_CUT], sines


def _resolvable(null: DataNullDirections) -> bool:
    """Whether float64 resolves a row's share at the tolerance, given the stored centre.

    The centre ``c`` is held to rounding, ``u |c_j|`` per column, which moves
    a row's dual entry by ``u |c_j| / D_j``; over a row of size at least
    ``1 / sqrt(sum W)`` and the unit directions that bounds the share's error
    by ``u sqrt(sum W) || (|c| / D)' |N| ||``.  A fit where that reaches a
    sixteenth of the tolerance (a column offset from zero by many times its
    spread, 2**40 against a spread of a few units) is not tested.
    """
    covered = null.scale > 0.0
    weight = np.abs(null.centre[covered]) / null.scale[covered]
    bound = UNIT_ROUNDOFF * null.alpha_scale * np.linalg.norm(weight @ np.abs(null.dual[covered]))
    return bool(bound < PREDICTION_TOLERANCE / 16.0)


def capture_binned_estimability(model, *, fresh_fit: bool) -> None:
    """Record exact-scoring directions from the fitted bins' existing rank evidence."""
    # A revision refreshes a record the fit published. A refit can also opt in.
    if not (hasattr(model, "_binned_estimability") or (fresh_fit and _has_binned_spline(model))):
        return
    record = None if _has_factor_smooth(model) else _record_directions(model)
    if record is not None:
        for array in (record.dual, record.scale, record.centre, record.outside):
            array.setflags(write=False)
    model._binned_estimability = record


def data_null_directions(model, *, curves: bool = False) -> DataNullDirections | None:
    """Return the tested null directions of the published fit, or ``None`` for a silent fit.

    Set ``curves=True`` to include fits containing a ``FactorSmooth`` term (where
    ``predict`` itself stays silent).
    """
    if curves and _has_factor_smooth(model):
        return _record_directions(model)
    if hasattr(model, "_binned_estimability"):
        return model._binned_estimability
    # Preserve the behaviour of models saved before binned publication; a fit that bins
    # no spline is an unbinned fit regardless of ``discrete``.
    if _has_binned_spline(model) or _has_factor_smooth(model):
        return None
    return _record_directions(model)


def keep_directions(model) -> None:
    """Cache the fit's null directions before a post-fit revision clears solver rank records.

    Revising coefficients changes neither the training design nor the smoothing penalties.
    """
    model.__dict__.setdefault("_fit_directions", _record_directions(model))


def _record_directions(model) -> DataNullDirections | None:
    if "_fit_directions" in model.__dict__:
        return model._fit_directions
    result = getattr(model, "_result", None)
    if result is None:
        return None
    width = int(np.asarray(result.beta).size)
    records = _records(model)
    found = _structured_null(model) if records is None else _dense_null(model, records, width)
    if found is None:
        return None
    dual, scale, mean_x, sum_w, outside = found
    from superglm.model.runtime_canonicalize import _public_column_shifts

    terms = (getattr(model, "_runtime_canonical_state", None) or {}).get("terms", {})
    # Scoring uses the original indicators for held prices. In the free design
    # their contribution is an offset, and cannot leave the training span.
    if held_columns := getattr(result, "held_level_columns", ()):
        held = list(held_columns)
        scale[held] = 0.0
        dual[held] = 0.0
        if not np.any(dual):
            return None
    null = DataNullDirections(
        dual=dual,
        scale=scale,
        centre=mean_x - _public_column_shifts(terms, width),
        alpha_scale=float(np.sqrt(sum_w)) if sum_w > 0.0 else 1.0,
        outside=outside,
    )
    return null if _resolvable(null) else None


def _with_units(column_scale: NDArray, groups, sum_w: float) -> NDArray[np.float64]:
    """Return ``column_scale`` with a fallback unit where a training column has zero norm.

    A whitened curve's columns have order-one entries regardless of its covariate's units, so
    their weighted norm is the intercept's (``sqrt(sum_w)`` when ``sum_w > 0``). A unit of one
    would make rounding in a row predicted at the curve's single training value look like a move
    under large weights. Every other zero-norm column takes unit scale ``1``.
    """
    units = np.ones(len(column_scale))
    for group in groups:
        if group.ssp_spline and sum_w > 0.0:
            units[group.sl] = np.sqrt(sum_w)
    return np.where(column_scale > 0.0, column_scale, units)


def _dense_null(model, records, width: int):
    """``(dual, scale, mean_x, sum_w, outside)`` from a dense fit's rank records, or ``None``."""
    _result, rank_info, record = records
    dual_local = _dual_null_basis(record)
    if dual_local is None:
        return None
    selected = np.asarray(rank_info.selected_columns, dtype=np.intp)
    mean_x = np.asarray(rank_info.mean_x, dtype=np.float64)
    if selected.size != record.width or mean_x.shape != (width,):
        return None
    norms = np.zeros(width)
    norms[selected] = np.asarray(record.column_scale, dtype=np.float64)
    local_scale = _with_units(norms, model._groups, float(rank_info.sum_w))[selected]
    dual_local, outside = _penalty_free(rank_info, dual_local, local_scale)
    if dual_local.shape[1] == 0:
        return None
    scale = np.zeros(width)
    scale[selected] = local_scale
    dual = np.zeros((width, dual_local.shape[1]))
    dual[selected] = dual_local
    return dual, scale, mean_x, float(rank_info.sum_w), outside


def _structured_null(model):
    """``(dual, scale, mean_x, sum_w, outside)`` from a structured fit's factor, or ``None``.

    The factor decided the penalised Hessian's rank itself, so its null basis is
    already the part no penalty curves: every direction its border dropped, exact
    or a truncated near copy, along which the published split is the factor's
    convention rather than the data's.  Its columns are read in the centred data
    columns' norms (``_centered_operator_column_scale``).  A factor kept for a
    lazy rebuild (a save from another build) is not rebuilt for this.
    """
    from superglm.solvers._structured.geometry import _centered_operator_column_scale

    state = getattr(model, "_linear_system_state", None)
    if state is None:
        return None
    factor = state.profiled_factor
    if not hasattr(type(factor), "null_directions") or "_retired_state" in vars(factor):
        return None
    null = factor.null_directions()
    if null.shape[1] == 0:
        return None
    column_scale = _centered_operator_column_scale(state.centered_data_operator)
    scale = _with_units(column_scale, model._groups, float(factor.sum_w))
    dual = _orthonormal(null * scale[:, None])
    return (
        dual,
        scale,
        np.asarray(factor.mean_x, dtype=np.float64),
        factor.sum_w,
        np.zeros(dual.shape[1]),
    )


def _dense_rows(rows) -> NDArray:
    if hasattr(rows, "toarray"):  # a SciPy sparse block
        rows = rows.toarray()
    return np.asarray(rows, dtype=np.float64)


class _ScaledRows:
    """Per row, the projections ``r N`` and ``||r||^2``, each held as ``value * 2**e``.

    A block of a row's entries is added at the row's running exponent, raised
    first to cover the block's largest entry (``xLASSQ``); every rescaling is
    by a power of two, so it is exact and nothing finite overflows.
    """

    def __init__(self, n: int, k: int) -> None:
        self.exponent = np.zeros(n, dtype=np.intc)
        self.projection = np.zeros((n, k))
        self.square = np.zeros(n)

    def _raise(self, rows: slice, needed: NDArray) -> None:
        """Raise each row's running exponent to ``needed`` where that is higher, sums rescaled."""
        current = self.exponent[rows]
        raised = np.flatnonzero(needed > current)
        if raised.size:
            at = np.arange(rows.start, rows.stop)[raised]
            change = current[raised] - needed[raised]
            self.projection[at] = np.ldexp(self.projection[at], change[:, None])
            self.square[at] = np.ldexp(self.square[at], 2 * change)
            self.exponent[at] = needed[raised]

    def add(self, rows: slice, entries: NDArray, null: NDArray, shift: NDArray) -> None:
        """Add a block of entries ``entries * 2**shift`` (``rows x m``) and their null rows.

        ``shift`` (per row) carries the power of two the caller scaled the
        entries by before dividing them by the column scale.
        """
        _, needed = np.frexp(np.max(np.abs(entries), axis=1, initial=0.0))
        self._raise(rows, needed + shift)
        # ``ldexp`` on the entries themselves: exact, and no multiplier that
        # could overflow where the scaled entry is finite
        scaled = np.ldexp(entries, (shift - self.exponent[rows])[:, None])
        if np.any(null):
            self.projection[rows] += scaled @ null
        self.square[rows] += np.einsum("ij,ij->i", scaled, scaled)

    def add_reduced(
        self, rows: slice, largest: NDArray, projection: NDArray, square: NDArray, shift: int
    ) -> None:
        """``add`` for a block known by its reductions at ``2**shift``, entries at most one.

        Per row: its largest entry's magnitude, its projection ``r N`` and ``||r||^2``,
        each moved to the row's running exponent by a power of two.
        """
        _, needed = np.frexp(largest)
        self._raise(rows, needed + shift)
        move = shift - self.exponent[rows]
        self.projection[rows] += np.ldexp(projection, move[:, None])
        self.square[rows] += np.ldexp(square, 2 * move)

    def shares(self) -> NDArray:
        projected = np.sqrt(np.einsum("ij,ij->i", self.projection, self.projection))
        size = np.sqrt(self.square)
        return np.divide(projected, size, out=np.zeros_like(size), where=size > 0.0)


def _population_skipped(spec, random_effects: str) -> bool:
    """Whether a population prediction leaves the term out (``base._predict_eta``)."""
    from superglm.features.random_effect import RandomEffect

    return random_effects == "population" and isinstance(spec, RandomEffect)


def _scaled_entries(rows: NDArray, centre: NDArray, scale: NDArray) -> tuple[NDArray, NDArray]:
    """``((rows - centre) * 2**-e) / scale`` and its per-row ``e``: the dual entries, unscaled later.

    Each row is scaled by a power of two to magnitude at most one before it is
    divided by the column scale, so a finite row cannot overflow there.
    """
    centred = rows - centre
    _, shift = np.frexp(np.max(np.abs(centred), axis=1, initial=0.0))
    centred = np.ldexp(centred, -shift[:, None])
    centred /= scale
    return centred, shift


def _one_hot_reductions(level: NDArray, centre: NDArray, scale: NDArray, null: NDArray):
    """``add_reduced``'s arguments for one-hot rows, read from their positions ``level``.

    Row ``i`` is ``(e_k - c) / D``: the shared ``b = -c / D`` with ``1 / D_k`` added at its
    position ``k`` (``-1``: no position, the row is ``b``), so ``r N = b N + N_k / D_k`` and
    ``||r||^2 = ||b||^2 - b_k^2 + ((1 - c_k) / D_k)^2``: O(rows k + levels), no row of the
    levels' width. Entries are formed at ``2**-shift``, the power covering the largest, so
    none overflows. ``||b||^2`` less its largest square is summed directly; less any other
    it keeps the largest, so the difference loses at most a factor of the levels in ``u``.
    """
    _, top = np.frexp(max(1.0, float(np.max(np.abs(centre))), float(np.max(np.abs(1.0 - centre)))))
    _, low = np.frexp(scale)  # D_j >= 2**(low_j - 1)
    shift = int(top) + int(np.max(1 - low))
    background = np.ldexp(-centre, -shift) / scale
    own = np.ldexp(1.0 - centre, -shift) / scale
    step = np.ldexp(1.0, -shift) / scale
    squares = background**2
    first = int(np.argmax(squares))
    others = np.delete(squares, first)
    total, rest = float(np.sum(squares)), float(np.sum(others))
    known = level >= 0
    at = level[known]
    largest = np.full(level.size, math.sqrt(squares[first]))
    second = math.sqrt(float(np.max(others, initial=0.0)))
    largest[known] = np.maximum(np.where(at == first, second, largest[known]), np.abs(own[at]))
    projection = np.repeat((background @ null)[None, :], level.size, axis=0)
    projection[known] += step[at, None] * null[at]
    square = np.full(level.size, total)
    square[known] = np.where(at == first, rest, total - squares[at]) + own[at] ** 2
    return largest, projection, square, shift


def prediction_shares(model, frame, plan, random_effects: str) -> NDArray | None:
    """Each predicted row's share ``||r N|| / ||r||`` along the tested directions, or ``None``.

    ``None``, with no pass over the rows, when the fit has no tested direction
    (``data_null_directions``).  Otherwise one pass forms each term's design
    rows in blocks, a random effect's from its level codes
    (``_one_hot_reductions``), and accumulates both the projection and the
    norm; a term a population prediction leaves out has a zero row.  The rows' unseen-level
    notice was ``predict``'s own to give, so the pass gives none
    (``unseen_routing_quiet``, a context variable: no warning filter moves).
    """
    null = data_null_directions(model)
    lines = getattr(model._solver_pirls_result(), "held_level_lines", None)
    # the line of a curve that lost its rows moves those alone, which ``predict`` names
    if null is None or lines is not None and not np.any(null.dual[lines[0] == 0.0]):
        return None
    from superglm.features.categorical import unseen_routing_quiet
    from superglm.features.random_effect import RandomEffect
    from superglm.model.base import _term_columns

    n = len(frame)
    k = null.dual.shape[1]
    accumulated = _ScaledRows(n, k)
    intercept = np.full((n, 1), 1.0 / null.alpha_scale)
    accumulated.add(slice(0, n), intercept, np.zeros((1, k)), np.zeros(n, dtype=np.intc))
    # A rescaled part may underflow to zero, which the share cannot see; ``errstate``
    # is NumPy's per-context floating-point mode, not a warning filter.
    with unseen_routing_quiet(), np.errstate(under="ignore"):
        for term in (*plan["features"], *plan["interactions"]):
            index = np.asarray(term["beta_idx"], dtype=np.intp)
            covered = null.scale[index] > 0.0
            if not np.any(covered):
                continue
            scale, centre = null.scale[index][covered], null.centre[index][covered]
            term_null = null.dual[index][covered]
            spec = term["spec"]
            skipped = _population_skipped(spec, random_effects)
            columns = None if skipped else _term_columns(term, frame)
            if isinstance(spec, RandomEffect):
                # one-hot rows, read from their levels' codes (``_one_hot_reductions``)
                codes = np.full(n, -1) if columns is None else spec._prediction_codes(*columns)
                position = np.full(index.size, -1, dtype=np.intp)
                position[covered] = np.arange(int(np.count_nonzero(covered)))
                level = np.where(codes >= 0, position[np.maximum(codes, 0)], -1)
                reductions = _one_hot_reductions(level, centre, scale, term_null)
                accumulated.add_reduced(slice(0, n), *reductions)
                continue
            block = max(1, _BLOCK_ENTRIES // max(1, index.size))
            for start in range(0, n, block):
                stop = min(n, start + block)
                rows = slice(start, stop)
                if columns is None:
                    design = np.zeros((stop - start, centre.size))
                else:
                    design = _dense_rows(spec.transform(*(column[rows] for column in columns)))
                    design = design if bool(np.all(covered)) else design[:, covered]
                entries, shift = _scaled_entries(design, centre, scale)
                accumulated.add(rows, entries, term_null, shift)
    return accumulated.shares()


def held_direction_rows(model, frame, plan, random_effects: str) -> NDArray | None:
    """Which predicted rows a held direction that no record names moves, or ``None`` without one.

    A direction ``(d_0, d)`` (``unnamed_directions``) moves a row ``[1, x]`` by
    ``d_0 + x @ d``, one on its set's rows and none on the fit's other rows; the data do not
    determine a row it moves (``reml_level_hold.held_direction_moves``). One pass forms the
    design rows of the terms a direction reaches, in blocks.
    """
    from superglm.features.categorical import unseen_routing_quiet
    from superglm.model.base import _term_columns
    from superglm.model.separated_levels import unnamed_directions

    held = unnamed_directions(model)
    if held is None:
        return None
    found, terms = np.zeros(len(frame), dtype=bool), []
    with unseen_routing_quiet():
        for term in (*plan["features"], *plan["interactions"]):
            slopes = held[1:][np.asarray(term["beta_idx"], dtype=np.intp)]
            if np.any(slopes) and not _population_skipped(term["spec"], random_effects):
                terms.append((term["spec"], _term_columns(term, frame), slopes))
        widest = max((max(slopes.shape) for _, _, slopes in terms), default=1)
        for rows in row_blocks(len(frame), max(1, _BLOCK_ENTRIES // widest)):
            moved = np.repeat(held[:1], rows.stop - rows.start, axis=0)
            size = np.abs(moved)
            for spec, columns, slopes in terms:
                design = _dense_rows(spec.transform(*(column[rows] for column in columns)))
                moved += design @ slopes
                size += np.abs(design) @ np.abs(slopes)
            found[rows] = np.any(np.abs(moved) > HELD_TOLERANCE * (1.0 + size), axis=1)
    return found


def unseen_curve_rows(frame, plan) -> NDArray | None:
    """Which predicted rows read a part of their level's curve its training rows never saw, or
    ``None`` where every level saw all of its curve (``SplineCategorical._unseen``)."""
    from superglm.features.categorical import unseen_routing_quiet
    from superglm.model.base import _term_columns

    found = None
    with unseen_routing_quiet():
        for term in plan["interactions"]:
            if getattr(term["spec"], "_unseen", None):
                rows = term["spec"].unseen_rows(*_term_columns(term, frame), PREDICTION_TOLERANCE)
                found = rows if found is None else found | rows
    return found


def disclose_non_estimable(model, frame, random_effects: str) -> None:
    """Warn once, naming the predicted rows off the determined space.

    Nothing when the fit has no tested direction, inside
    ``non_estimable_warning_quiet``, or when every row is on the space.  A
    row a held separated set's direction moves is off it (``held_direction_rows``),
    and so is one on a part of a level's curve the fit left out (``unseen_curve_rows``).
    Rows already named by ``predict`` at a separated level, value or cell are excluded
    (``named_rows``) so they are not reported twice.
    """
    if _QUIET.get():
        return
    from superglm.model.base import _prediction_plan

    plan = _prediction_plan(model)
    shares = prediction_shares(model, frame, plan, random_effects)
    held = held_direction_rows(model, frame, plan, random_effects)
    unseen = unseen_curve_rows(frame, plan)
    if shares is None and held is None and unseen is None:
        return
    off = np.zeros(len(frame), dtype=bool) if shares is None else shares > PREDICTION_TOLERANCE
    for found in (held, unseen):
        off = off if found is None else off | found
    from superglm.model.separated_levels import named_rows

    rows = np.flatnonzero(off & ~named_rows(model, frame) if off.any() else off)
    if rows.size == 0:
        return
    from superglm._warn import warn_caller

    warn_caller(NonEstimablePredictionWarning(non_estimable_message(rows), rows))


def non_estimable_message(rows: NDArray) -> str:
    """The warning's text for the off-span rows ``rows``."""
    count = int(rows.size)
    first = ", ".join(str(int(row)) for row in rows[:5]) + (", ..." if count > 5 else "")
    subject = "1 predicted row combines" if count == 1 else f"{count} predicted rows combine"
    return (
        f"{subject} covariate values in a way the training data do not determine (rows "
        f"{first}): the fit cannot separate some of its terms on the training rows, and "
        "these rows tell them apart. Their predictions are the fitted model's, which rest on "
        "how the fit split those terms rather than on the data. The warning's `rows` "
        "attribute lists them; check those rows' levels and values against the training data, "
        "or merge the terms the fit cannot separate."
    )
