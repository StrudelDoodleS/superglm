"""Memory-bounded design operations for post-fit evaluation diagnostics."""

from __future__ import annotations

import math
import operator
from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm.features.ordered_categorical import resolve_interaction_parent_of
from superglm.group_matrix import DesignMatrix
from superglm.solvers._structured.nested import NestedSchurFactor
from superglm.solvers.centered_system import (
    augmented_rows,
    grouped_augmented_row_quadratic_forms,
)

# Diagnostic algebra can keep the dense block, a shifted copy, a weighted copy,
# and matrix-product workspaces live at the same time.  Budget five row-sized
# buffers for those arrays.  Exact feature transforms also return one term-width
# block; feature-specific transform internals (for example a raw spline basis)
# are separate opaque workspaces, but share this bounded row dimension.
_MAX_DESIGN_CHUNK_BYTES = 16 * 1024 * 1024
_MAX_DESIGN_CHUNK_ROWS = 8192
_LIVE_ALGEBRA_ROW_BUFFERS = 5

# Leverage threshold above which a grouped NestedSchurFactor row form is read
# again directly from the factor, which rounds less than the reference-row pass.
_NEAR_ONE = 0.999


class MappedColumnFactor:
    """Rectangular factor stored only on a narrow set of global columns."""

    def __init__(
        self,
        local_factor: NDArray,
        column_indices: NDArray,
        width: int,
    ):
        local = np.asarray(local_factor, dtype=np.float64)
        indices = np.asarray(column_indices, dtype=np.intp)
        if local.ndim != 2 or indices.shape != (local.shape[1],):
            raise ValueError("local factor columns must match mapped column indices")
        if width < 0 or np.any((indices < 0) | (indices >= width)):
            raise ValueError("mapped factor columns must lie within its global width")
        if len(indices) and not np.array_equal(indices, np.unique(indices)):
            raise ValueError("mapped factor columns must be sorted and unique")
        self.local_factor = np.array(local, copy=True)
        self.column_indices = np.array(indices, copy=True)
        self.width = int(width)
        self.shape = (local.shape[0], self.width)
        self.ndim = 2
        self.dtype = self.local_factor.dtype

    @property
    def storage_nbytes(self) -> int:
        """Bytes owned by the compact representation."""
        return int(self.local_factor.nbytes + self.column_indices.nbytes)

    def _selected_columns(self, selector) -> tuple[NDArray[np.intp], bool]:
        if isinstance(selector, slice):
            start, stop, step = selector.indices(self.width)
            selected = np.arange(start, stop, step, dtype=np.intp)
            scalar = False
        elif isinstance(selector, (int, np.integer)):
            column = operator.index(selector)
            if column < 0:
                column += self.width
            if not 0 <= column < self.width:
                raise IndexError("mapped factor column is out of bounds")
            selected = np.array([column], dtype=np.intp)
            scalar = True
        else:
            scalar = False
            selected = np.asarray(selector)
            if selected.dtype == bool:
                if selected.shape != (self.width,):
                    raise IndexError("boolean mapped factor index has the wrong width")
                selected = np.flatnonzero(selected)
            else:
                selected = np.asarray(selected, dtype=np.intp)
                selected = np.where(selected < 0, selected + self.width, selected)
                if np.any((selected < 0) | (selected >= self.width)):
                    raise IndexError("mapped factor column is out of bounds")
        return np.asarray(selected, dtype=np.intp), bool(scalar)

    def selected_columns(self, selector) -> NDArray:
        """Materialize only the requested global columns."""
        selected, _scalar = self._selected_columns(selector)
        result = np.zeros((self.shape[0], len(selected)), dtype=np.float64)
        if len(selected) and len(self.column_indices):
            positions = np.searchsorted(self.column_indices, selected)
            present = positions < len(self.column_indices)
            present[present] &= self.column_indices[positions[present]] == selected[present]
            result[:, present] = self.local_factor[:, positions[present]]
        return result

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise IndexError("mapped factors require two-dimensional indexing")
        rows, columns = key
        selected, scalar_column = self._selected_columns(columns)
        result = self.selected_columns(selected)[rows]
        if scalar_column:
            result = result[..., 0]
        return result

    def __array__(self, dtype=None, copy=None) -> NDArray:
        """Materialize the global rectangle only on explicit NumPy conversion."""
        result = np.zeros(self.shape, dtype=np.float64)
        result[:, self.column_indices] = self.local_factor
        if dtype is not None:
            result = result.astype(dtype, copy=False)
        if copy:
            result = result.copy()
        return result

    @property
    def T(self) -> NDArray:
        """Dense transpose for explicit legacy matrix algebra."""
        return np.asarray(self).T


def _bounded_chunk_rows(*, algebra_width: int, transform_width: int = 0) -> int:
    """Return a row count bounded for explicit dense buffers in this module."""
    cells_per_row = _LIVE_ALGEBRA_ROW_BUFFERS * max(algebra_width, 1)
    cells_per_row += max(transform_width, 0)
    bytes_per_row = np.dtype(np.float64).itemsize * cells_per_row
    return max(
        1,
        min(_MAX_DESIGN_CHUNK_ROWS, _MAX_DESIGN_CHUNK_BYTES // bytes_per_row),
    )


def _as_dense_block(values, *, n_rows: int, n_columns: int, term_name: str) -> NDArray:
    if hasattr(values, "toarray"):
        values = values.toarray()
    block = np.asarray(values, dtype=np.float64)
    if block.ndim == 1:
        block = block[:, None]
    expected = (n_rows, n_columns)
    if block.shape != expected:
        raise ValueError(
            f"runtime transform for {term_name!r} returned {block.shape}, expected {expected}"
        )
    return block


def _exact_runtime_design_block(
    model,
    X: EagerFrame,
    selected_columns: NDArray,
) -> NDArray:
    """Evaluate selected frozen prediction-plan columns on one row chunk."""
    from superglm.model import base

    plan = base._prediction_plan(model)
    selected_columns = np.asarray(selected_columns, dtype=np.intp)
    selected_positions = {int(column): position for position, column in enumerate(selected_columns)}
    block = np.zeros((len(X), len(selected_columns)), dtype=np.float64)
    assigned = np.zeros(len(selected_columns), dtype=bool)

    for term in plan["features"]:
        indices = np.asarray(term["beta_idx"], dtype=np.intp)
        projection = [
            (term_column, selected_positions[int(column)])
            for term_column, column in enumerate(indices)
            if int(column) in selected_positions
        ]
        if not projection:
            continue
        transformed = term["spec"].transform(X.column_array(term["name"]))
        transformed = _as_dense_block(
            transformed,
            n_rows=len(X),
            n_columns=len(indices),
            term_name=term["name"],
        )
        term_columns, output_columns = map(np.asarray, zip(*projection, strict=True))
        block[:, output_columns] = transformed[:, term_columns]
        assigned[output_columns] = True

    for term in plan["interactions"]:
        indices = np.asarray(term["beta_idx"], dtype=np.intp)
        projection = [
            (term_column, selected_positions[int(column)])
            for term_column, column in enumerate(indices)
            if int(column) in selected_positions
        ]
        if not projection:
            continue
        left_name, right_name = term["parent_names"]
        # An interaction transform consumes the geometry its parents contribute (an
        # OrderedCategorical parent contributes mapped level scores), resolved as the fit and
        # exact-predict paths do, including the FactorSmooth exception. A plan cached before
        # ``parent_specs`` was stashed lacks the key; ``None`` then resolves through identity.
        left_spec, right_spec = term.get("parent_specs", (None, None))
        ispec = term["spec"]
        _, left = resolve_interaction_parent_of(ispec, left_spec, X.column_array(left_name))
        _, right = resolve_interaction_parent_of(ispec, right_spec, X.column_array(right_name))
        transformed = ispec.transform(left, right)
        transformed = _as_dense_block(
            transformed,
            n_rows=len(X),
            n_columns=len(indices),
            term_name=term["name"],
        )
        term_columns, output_columns = map(np.asarray, zip(*projection, strict=True))
        block[:, output_columns] = transformed[:, term_columns]
        assigned[output_columns] = True

    if not np.all(assigned):
        missing = selected_columns[~assigned]
        raise RuntimeError(f"prediction plan did not define fitted columns {missing.tolist()}")
    return block


class EvaluationDesign:
    """Lazy exact design on evaluation rows in public fitted coordinates.

    ``shift`` (one entry per selected column) is added to every row, which maps
    public rows into the solver coordinates of a covariance retained in them.
    """

    def __init__(
        self,
        model,
        X: FrameLike | EagerFrame,
        selected_columns: NDArray,
        shift: NDArray | None = None,
    ):
        self._model = model
        self._X = as_eager_frame(X)
        self._selected_columns = np.asarray(selected_columns, dtype=np.intp)
        held = getattr(model.result, "held_level_columns", ())
        self._held = np.flatnonzero(np.isin(self._selected_columns, held)) if held else ()
        self._shift = np.zeros(len(self._selected_columns)) if shift is None else shift
        self.n = len(self._X)
        self.p = len(self._selected_columns)
        self.shape = (self.n, self.p)
        self._transform_width = self._selected_transform_width()

    def _selected_transform_width(self) -> int:
        """Largest transform block among terms represented in this design."""
        if self.p == 0:
            return 0
        try:
            from superglm.model import base

            plan = base._prediction_plan(self._model)
        except (AttributeError, RuntimeError):
            return len(self._model.result.beta)
        selected = set(map(int, self._selected_columns))
        max_width = 0
        for term in (*plan["features"], *plan["interactions"]):
            indices = np.asarray(term["beta_idx"], dtype=np.intp)
            if selected.intersection(map(int, indices)):
                max_width = max(max_width, len(indices))
        return max_width

    @property
    def chunk_rows(self) -> int:
        return _bounded_chunk_rows(
            algebra_width=self.p,
            transform_width=self._transform_width,
        )

    def iter_dense_chunks(self) -> Iterator[tuple[int, int, NDArray]]:
        for start in range(0, self.n, self.chunk_rows):
            stop = min(start + self.chunk_rows, self.n)
            rows = np.arange(start, stop, dtype=np.intp)
            X_chunk = as_eager_frame(self._X.take_rows(rows))
            block = _exact_runtime_design_block(
                self._model,
                X_chunk,
                self._selected_columns,
            )
            block += self._shift
            if len(self._held):
                block[:, self._held] = 0.0
            yield start, stop, block

    def toarray(self) -> NDArray:
        result = np.empty(self.shape, dtype=np.float64)
        for start, stop, block in self.iter_dense_chunks():
            result[start:stop] = block
        return result

    def weighted_moments(self, W: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        W = np.asarray(W, dtype=np.float64)
        if W.shape != (self.n,):
            raise ValueError("working weights must match evaluation design rows")
        return _anchored_weighted_moments(self.iter_dense_chunks, W, self.p)


class ProjectedDesign:
    """A design's rows projected on a face ``Z``, ``x_i' Z``, one bounded block at a time.

    A constrained fit's leverage and EDF read its active face's inverse
    ``Z (Z' M Z)^+ Z'``; its published covariance holds no row. Weights far apart can put curvature off the face that is ``1e15`` or more
    times the curvature on it, and a quadratic form of that covariance with
    full rows, or its product with the full data Gram, then cancels at that
    ratio times ``u``.  Rows projected before any product carry only their own
    rounding, ``gamma_p |x_i|' |Z|``, so leverage and EDF are read here.
    """

    def __init__(self, design: MetricsDesign, basis: NDArray):
        self._design = design
        self._basis = np.asarray(basis, dtype=np.float64)
        self.n = int(design.shape[0])
        self.p = int(self._basis.shape[1])
        self.shape = (self.n, self.p)

    def iter_dense_chunks(self) -> Iterator[tuple[int, int, NDArray]]:
        for start, stop, block in iter_dense_chunks(self._design):
            yield start, stop, block @ self._basis

    def weighted_moments(self, W: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        W = np.asarray(W, dtype=np.float64)
        if W.shape != (self.n,):
            raise ValueError("working weights must match projected design rows")
        return _anchored_weighted_moments(self.iter_dense_chunks, W, self.p)


MetricsDesign = DesignMatrix | EvaluationDesign | ProjectedDesign | NDArray


def centered_gram_from_moments(gram: NDArray, xtw1: NDArray, sum_w: float) -> NDArray:
    """Profile the intercept with an exponent-scaled binary64 outer product."""
    if sum_w <= 0.0:
        raise ValueError("working weights must have positive total weight")
    mantissa, exponent = np.frexp(np.asarray(xtw1, dtype=np.float64))
    weight, weight_exponent = np.frexp(sum_w)
    correction = np.ldexp(
        np.outer(mantissa / weight, mantissa),
        exponent[:, None] + exponent[None, :] - weight_exponent,
    )
    centered = np.asarray(gram, dtype=np.float64) - correction
    return 0.5 * centered + 0.5 * centered.T


def iter_dense_chunks(design: MetricsDesign) -> Iterator[tuple[int, int, NDArray]]:
    """Yield bounded dense row blocks from grouped or evaluation designs."""
    if isinstance(design, EvaluationDesign | ProjectedDesign):
        yield from design.iter_dense_chunks()
        return

    if isinstance(design, np.ndarray):
        n, p = design.shape
        chunk_rows = _bounded_chunk_rows(algebra_width=p)
        for start in range(0, n, chunk_rows):
            stop = min(start + chunk_rows, n)
            yield start, stop, np.asarray(design[start:stop], dtype=np.float64)
        return

    chunk_rows = _bounded_chunk_rows(algebra_width=design.p)
    for start in range(0, design.n, chunk_rows):
        stop = min(start + chunk_rows, design.n)
        rows = np.arange(start, stop, dtype=np.intp)
        yield start, stop, np.asarray(design.row_subset(rows).toarray(), dtype=np.float64)


def quadratic_form_diagonal(
    design: MetricsDesign, matrix: NDArray, *, center: NDArray | None = None
) -> NDArray:
    """Return row-wise ``(x - center) @ matrix @ (x - center)`` without retaining a dense design."""
    result = np.empty(design.shape[0], dtype=np.float64)
    for start, stop, block in iter_dense_chunks(design):
        rows = block if center is None else block - center
        result[start:stop] = np.sum((rows @ matrix) * rows, axis=1)
    return result


def augmented_row_quadratic_forms(design: MetricsDesign, factor, weights: NDArray) -> NDArray:
    """Return ``[1, x_i] H_aug^+ [1, x_i]'`` per row from an augmented factor.

    ``factor`` puts the intercept at index 0; ``weights`` are the working weights,
    and returned forms are not multiplied by them.  On a grouped design, non-nested
    factors already call ``factor.row_quadratic_forms`` once, so no second read is
    made.  For ``NestedSchurFactor``, the first pass reads rows relative to each
    level's heaviest row; rows with ``h = weights * forms > _NEAR_ONE`` are read
    again directly in ``_bounded_chunk_rows`` chunks for the dense border, rounding
    less where Cook's distance divides by ``(1 - h)^2`` (leverages sum to the
    effective degrees of freedom, so at most about that many rows are read again).
    Other designs add a leading column of ones to each bounded dense block.
    """
    if isinstance(design, DesignMatrix):
        forms = grouped_augmented_row_quadratic_forms(design, factor, weights)
        if isinstance(factor, NestedSchurFactor):
            near = np.flatnonzero(weights * forms > _NEAR_ONE)
            size = _bounded_chunk_rows(algebra_width=len(factor.small_indices))
            for start in range(0, len(near), size):
                rows = near[start : start + size]
                forms[rows] = factor.row_quadratic_forms(augmented_rows(design, rows))
        return forms
    result = np.empty(design.shape[0], dtype=np.float64)
    for start, stop, block in iter_dense_chunks(design):
        ones = np.ones((stop - start, 1))
        rows = np.hstack((ones, np.asarray(block, dtype=np.float64)))
        result[start:stop] = factor.row_quadratic_forms(rows)
    return result


def weighted_center(design: MetricsDesign, W: NDArray) -> NDArray:
    """Working-weighted column means in the shifted form, ``x_ref + sum W (x - x_ref) / sum W``.

    ``x_ref`` is the first row with a nonzero weight, so the rounding scales
    with the columns' spread about it rather than their offset (Chan, Golub
    and LeVeque 1983); rows before it carry zero weight and add nothing.
    """
    W = np.asarray(W, dtype=np.float64)
    anchor = None
    total = np.zeros(design.shape[1], dtype=np.float64)
    for start, stop, block in iter_dense_chunks(design):
        weights = W[start:stop]
        if anchor is None:
            weighted = np.flatnonzero(weights != 0.0)
            if not weighted.size:
                continue
            anchor = np.array(block[weighted[0]], dtype=np.float64, copy=True)
        total += (block - anchor).T @ weights
    if anchor is None:
        return total
    return anchor + total / float(np.sum(W))


def _merge_weights(total: float, chunk_weight: float) -> tuple[float, float, float]:
    """``(sqrt(m), f_a, f_b)`` for the pairwise merge of two positive weights, without over- or underflow.

    ``m = w_a w_b / (w_a + w_b)`` is formed as ``min(w_a, w_b) * (max / (w_a +
    w_b))`` and the shares ``f_a = w_a / (w_a + w_b)``, ``f_b = w_b / (w_a +
    w_b)`` from both weights scaled by the larger one's power of two, so the
    sum cannot overflow and ``max / sum`` lies in ``[1/2, 1]``: ``m``
    underflows only where its value does, avoiding premature underflow in
    ``w_b / (w_a + w_b)`` when weights span many orders of magnitude.
    """
    exponent = math.frexp(max(total, chunk_weight))[1]
    scaled_total = math.ldexp(total, -exponent)
    scaled_chunk = math.ldexp(chunk_weight, -exponent)
    scaled_sum = scaled_total + scaled_chunk
    share = max(scaled_total, scaled_chunk) / scaled_sum
    root = math.sqrt(min(total, chunk_weight)) * math.sqrt(share)
    return root, scaled_total / scaled_sum, scaled_chunk / scaled_sum


def _anchored_weighted_moments(chunks, W: NDArray, p: int) -> tuple[NDArray, NDArray, NDArray]:
    """Raw Gram, ``X'W1`` and the centred Gram (merged from chunk co-moments) in one traversal.

    Each chunk is centred about its weighted mean as an exact pair ``(hi, lo)``
    (``mode_score.corrected_two_pass_pair``; Chan, Golub and LeVeque 1983); co-moments merge by
    ``C = C_a + C_b + m d d'``, ``m = w_a w_b / (w_a + w_b)`` (Chan et al. 1979; Pebay,
    Terriberry, Kolla and Bennett 2016). ``d = (hi_b - hi_a) + (lo_b - lo_a)`` is exact within a
    factor two (Sterbenz), else rounds at ``u |d|``; the running mean stays an exact pair (TwoSum)
    and ``m d d'`` is the outer product of ``sqrt(m) d``, so nothing over- or underflows that the
    term does not. A diagonal entry is accurate to ``O(gamma_{n + K})`` relative, ``K`` the
    chunks, an off-diagonal one to that times ``sqrt(C_ii C_jj)``. Weights are non-negative and
    no row is shifted by another chunk's mean.
    """
    from superglm.solvers.mode_score import corrected_two_pass_pair

    gram = np.zeros((p, p), dtype=np.float64)
    xtw1 = np.zeros(p, dtype=np.float64)
    total = 0.0
    mean_hi = np.zeros(p, dtype=np.float64)
    mean_lo = np.zeros(p, dtype=np.float64)
    comoment = np.zeros((p, p), dtype=np.float64)
    for start, stop, block in chunks():
        weights = W[start:stop]
        gram += block.T @ (weights[:, None] * block)
        xtw1 += block.T @ weights
        chunk_weight = float(np.sum(weights))
        if not chunk_weight > 0.0:
            continue
        count = stop - start
        rows = np.asarray(block, dtype=np.float64)
        hi, lo = corrected_two_pass_pair(
            lambda rows=rows: iter(((0, count, rows),)), weights, chunk_weight, p
        )
        centred = (rows - hi) - lo
        chunk_comoment = centered_gram_from_moments(
            centred.T @ (weights[:, None] * centred), centred.T @ weights, chunk_weight
        )
        if total == 0.0:
            mean_hi, mean_lo = np.array(hi, dtype=np.float64), np.array(lo, dtype=np.float64)
            comoment, total = chunk_comoment, chunk_weight
            continue
        delta = (hi - mean_hi) + (lo - mean_lo)
        root, share_total, share_chunk = _merge_weights(total, chunk_weight)
        scaled = delta * root
        comoment = comoment + chunk_comoment + np.outer(scaled, scaled)
        # the running mean as an exact pair, from the heavier side: its head
        # plus (tail + the lighter side's share of d), the head's rounding
        # carried exactly into the tail (TwoSum)
        if share_chunk > share_total:
            base, step = hi, lo - delta * share_total
        else:
            base, step = mean_hi, mean_lo + delta * share_chunk
        head = base + step
        tail_part = head - base
        mean_lo = (base - (head - tail_part)) + (step - tail_part)
        mean_hi = head
        total = total + chunk_weight
    if not total > 0.0:
        raise ValueError("working weights must have positive total weight")
    gram = 0.5 * (gram + gram.T)
    return gram, xtw1, 0.5 * (comoment + comoment.T)


def weighted_moments(design: MetricsDesign, W: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Return raw Gram, intercept cross-product, and centered data Gram."""
    W = np.asarray(W, dtype=np.float64)
    if isinstance(design, EvaluationDesign | ProjectedDesign):
        return design.weighted_moments(W)

    if isinstance(design, np.ndarray):
        if W.shape != (design.shape[0],):
            raise ValueError("working weights must match dense design rows")
        return _anchored_weighted_moments(
            lambda: iter_dense_chunks(design), W, int(design.shape[1])
        )

    from superglm.solvers.centered_system import build_centered_system

    system = build_centered_system(
        dm=design,
        W=W,
        z_off=np.zeros(design.n, dtype=np.float64),
        penalty=np.zeros((design.p, design.p), dtype=np.float64),
    )
    gram, xtw1, _, _ = system.raw_weighted_moments()
    return gram, xtw1, system.data_gram


def factor_from_gram(data_gram: NDArray) -> NDArray:
    """Return a square factor R satisfying ``R.T @ R == data_gram``."""
    if data_gram.shape == (0, 0):
        return np.empty((0, 0), dtype=np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (data_gram + data_gram.T))
    eigenvalues = np.maximum(eigenvalues, 0.0)
    return (eigenvectors * np.sqrt(eigenvalues)).T
