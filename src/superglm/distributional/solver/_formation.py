"""How far forming the joint curvature from its rows can have moved it.

The terminal rank certificate (``certificate.py``) bounds the formed
penalised curvature ``G`` against the exact matrix ``H = sum_r X_r' C_r X_r +
S`` of the stored design, the computed channels and the stored penalty.  Any
kernel forms an entry of the data curvature as sums of products of the
design's stored factors and the row channels, in some association, so its
error is at most ``gamma_m`` times the same sums taken in absolute value
(Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., 2002,
eq. 3.13).  The absolute sums are those of the *absolute design* ``X^abs``:
the product of the absolute values of a group's finest stored factors
(``|B_unique| |R_inv|`` for a support, ``kron(|B_1|, |B_2|) |R_inv|`` for a
tensor, ``|M|`` for a dense block, the one-hot rows for a categorical), which
dominates every representation a kernel contracts, materialised or not.

Each assembly records, from the channels it already holds:

``majorant[i] >= sum_r w_rk (X^abs_ri)^2`` for column ``i`` of predictor
``k``, with the row weights of :func:`channel_weights`, which dominate the
row's ``K x K`` block ``|C_r|`` by a diagonal one and take absolute values, so
a channel of either sign needs no special case.  A chunk adds one bin, level
or cell sum of the weights per group (a dense block: one squared product);
each group closes its sums once per assembly, a factored support through
Cauchy-Schwarz, ``(sum_a b_a r_a)^2 <= (sum_a b_a) (sum_a b_a r_a^2)`` for
``b, r >= 0``, so no support table is formed.

Groups with no absolute design here (factor smooths, unknown subclasses,
designs that are not a plain ``DesignMatrix``) leave the statistics
unavailable, and the terminal decision is then the formed one, as before.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._group_matrix._group_matrix_core import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    RandomEffectGroupMatrix,
    SparseGroupMatrix,
    SparseSSPGroupMatrix,
    SplineCategoricalGroupMatrix,
)
from superglm._group_matrix._group_matrix_discretized import (
    DiscretizedSCOPGroupMatrix,
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
    DiscretizedTensorGroupMatrix,
    SupportCompressedSplineCategoricalGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)
from superglm._group_matrix._group_matrix_range import _category_rows, _exact_category_basis
from superglm._parallel import pooled_row_blocks
from superglm._row_arrays import row_blocks
from superglm.distributional.layout import StackedLayout
from superglm.distributional.solver.packing import packed_pairs
from superglm.group_matrix import DesignMatrix

_U = 2.0**-53
# Rows a dense block squares at a time, whose squares stay in a core's cache, and the rows of a
# pooled block of the dense route. Both fixed, as the sums' rounding follows the cut.
_SQUARE_TILE_ROWS = 2**11
_SQUARE_BLOCK_ROWS = 2**15
# The entries of a dense matrix up to which one thread reads it in well under a millisecond,
# where a pooled section saves little or nothing over waking its threads.
_POOL_ENTRIES = 2**21


def gamma(count: float) -> float:
    """``gamma_count = count u / (1 - count u)``, rounded up; ``inf`` once ``count u >= 1``."""
    product = count * _U
    if not product < 1.0:
        return math.inf
    return float(np.nextafter(product / (1.0 - product), np.inf))


@dataclass(frozen=True, eq=False)
class CurvatureFormation:
    """The data curvature's formation statistics, for :func:`certificate.formation_bound`.

    ``rows`` counts the rows summed and ``chunks`` the partial sums the
    assembly added into its accumulator (one per chunk, or per contracted
    block); ``inner`` is the largest inner length of a group's factor
    chain (the basis width a support or spline row sums over). ``route`` is
    ``"dense"`` when the dense predictor matrices formed the curvature, so the
    absolute design is ``|toarray()|`` itself; ``range_geometry`` records how
    the chunk stream evaluated its predictors, so a row pass replays it.
    When ``solver._holding`` transforms the data curvature into
    ``T' H T + A``, ``change`` holds ``(columns, T_block, A_block)``, where
    ``T`` is the identity and ``A`` is zero outside ``columns``, and
    ``majorant`` bounds ``T' H T``.
    """

    rows: int
    chunks: int
    inner: int
    majorant: NDArray[np.float64] = field(repr=False)
    route: Literal["dense", "chunked"]
    range_geometry: bool = False
    change: tuple[NDArray[np.intp], NDArray, NDArray] | None = field(default=None, repr=False)

    def changed(self, columns: NDArray, turn: NDArray, added: NDArray) -> CurvatureFormation:
        """Return these statistics transformed for ``T' H T + A``, recording ``change``.

        Bounds the transformed diagonal majorant by Cauchy-Schwarz,
        ``(|T|' W |T|)_ii <= (sum_j |T_ji| sqrt(W_jj))^2``, leaving directly
        set columns (zero column in ``turn``) with zero row-sum majorant.
        Inflates the majorant so the row-sum rounding factor in
        :func:`certificate.formation_bound` (at least ``rows``) also covers
        forming ``T' H T + A`` and this bound's own arithmetic.
        """
        majorant, root = np.array(self.majorant), np.sqrt(self.majorant[columns])[:, None]
        majorant[columns] = np.sum(np.where(turn == 0.0, 0.0, np.abs(turn) * root), axis=0) ** 2
        majorant *= (1.0 + (2 * len(columns) + 3) / self.rows) * (1.0 + gamma(2 * len(columns) + 9))
        return replace(self, majorant=majorant, change=(columns, turn, added))

    __hash__ = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CurvatureFormation):
            return NotImplemented
        scalars = (
            "rows",
            "chunks",
            "inner",
            "route",
            "range_geometry",
        )
        return all(getattr(self, name) == getattr(other, name) for name in scalars) and (
            np.array_equal(self.majorant, other.majorant)
        )


def _abs_csr(matrix: sp.csr_matrix) -> sp.csr_matrix:
    return sp.csr_matrix(
        (np.abs(matrix.data), matrix.indices, matrix.indptr), shape=matrix.shape, copy=False
    )


def _bin_sums(index: NDArray, values: NDArray, length: int) -> NDArray:
    """``sums[b] = sum of values[r] over rows with index[r] == b``, column by column."""
    sums = np.empty((length, values.shape[1]))
    for column in range(values.shape[1]):
        sums[:, column] = np.bincount(index, weights=values[:, column], minlength=length)
    return sums


def repays_pool(matrix: NDArray) -> bool:
    """Whether one pass over a dense matrix is long enough to repay waking the pool's threads."""
    return matrix.size > _POOL_ENTRIES


def _weighted_squares(rows, weights: NDArray) -> NDArray:
    """Return each column's weighted sum of squares even when squaring first fails.

    A small weight can keep a large square finite, just as a large weight can
    keep a tiny square normal. Use ``x (w x)`` for a tile whose squares overflow
    or underflow, and for sparse blocks, whose products set no hardware flag.
    """
    if sp.issparse(rows):
        weighted = sp.csr_matrix(rows.multiply(weights[:, None]))
        return np.asarray(weighted.multiply(rows).sum(axis=0)).ravel()
    n_rows, width = rows.shape
    total = np.zeros(width)
    scratch = np.empty((min(n_rows, _SQUARE_TILE_ROWS), width))
    for tile in row_blocks(n_rows, _SQUARE_TILE_ROWS):
        signed, tile_weights = rows[tile], weights[tile]
        products = scratch[: len(signed)]
        try:
            with np.errstate(under="raise", over="raise"):
                np.multiply(signed, signed, out=products)
        except FloatingPointError:
            np.multiply(signed, tile_weights[:, None], out=products)
            products *= signed
            total += products.sum(axis=0)
        else:
            total += np.dot(products.T, tile_weights)
    return total


class _AbsDense:
    """A dense or CSR block: ``X^abs = |M|``; a row sums nothing before its product."""

    inner = 0

    def __init__(self, matrix):
        self._matrix = matrix

    def _rows(self, start, stop):
        rows = self._matrix[start:stop]
        return _abs_csr(sp.csr_matrix(rows)) if sp.issparse(rows) else np.abs(rows)

    def square_partial(self, start, stop, weights):
        # Squares need no absolute values: a dense block's signed rows enter as a
        # view, a CSR slice as a copy.
        return _weighted_squares(self._matrix[start:stop], weights)

    def square_close(self, partial):
        return partial

    def matvec(self, start, stop, values):
        return np.asarray(self._rows(start, stop) @ values)

    def rmatvec(self, start, stop, values):
        return np.asarray(self._rows(start, stop).T @ values)


class _AbsCategorical:
    """One-hot rows, exact; the sink code (the base level) is the zero row."""

    inner = 0

    def __init__(self, group):
        self._codes = np.asarray(group.codes, dtype=np.intp)
        self._levels = int(group.n_levels)

    def square_partial(self, start, stop, weights):
        codes = self._codes[start:stop]
        return np.bincount(codes, weights=weights, minlength=self._levels + 1)[: self._levels]

    def square_close(self, partial):
        return partial

    def matvec(self, start, stop, values):
        table = np.vstack((values, np.zeros((1, values.shape[1]))))
        return table[self._codes[start:stop]]

    def rmatvec(self, start, stop, values):
        return _bin_sums(self._codes[start:stop], values, self._levels + 1)[: self._levels]


class _AbsTable:
    """Rows that index a support ``X^abs = basis[index] transform``; level groups use some rows only.

    With a transform the squared statistic takes Cauchy-Schwarz, as
    :class:`_AbsFactoredCSR` does, so a chunk adds one bin sum, and a row pass
    applies ``transform`` and ``basis`` in turn: the table ``basis transform``
    is never formed, and level groups that index one support share its array.
    """

    def __init__(self, basis, index, inner, transform=None, level_group=None):
        self._basis = np.ascontiguousarray(basis, dtype=np.float64)
        self._transform = transform
        self._index = index
        self.inner = int(inner)
        self._level = level_group

    def _rows(self, start, stop):
        """``(local rows or None for every row, the table rows they index)``."""
        if self._level is None:
            return None, self._index[start:stop]
        located = _category_rows(self._level, start, stop)
        if located is not None and located[1] is not None:
            return located
        row_idx = np.asarray(self._level.row_idx, dtype=np.intp)
        positions = np.flatnonzero((row_idx >= start) & (row_idx < stop))
        return row_idx[positions] - start, np.asarray(self._level.bin_idx_level)[positions]

    def square_partial(self, start, stop, weights):
        local, bins = self._rows(start, stop)
        values = weights if local is None else weights[local]
        return np.bincount(bins, weights=values, minlength=len(self._basis))

    def square_close(self, sums):
        if self._transform is None:
            return (self._basis * self._basis).T @ sums
        aggregate = self._basis.T @ (sums * self._basis.sum(axis=1))
        return (self._transform * self._transform).T @ aggregate

    def matvec(self, start, stop, values):
        local, bins = self._rows(start, stop)
        if self._transform is not None:
            values = self._transform @ values
        gathered = (self._basis @ values)[bins]
        if local is None:
            return gathered
        out = np.zeros((stop - start, values.shape[1]))
        out[local] = gathered
        return out

    def rmatvec(self, start, stop, values):
        local, bins = self._rows(start, stop)
        rows = values if local is None else values[local]
        aggregate = self._basis.T @ _bin_sums(bins, rows, len(self._basis))
        return aggregate if self._transform is None else self._transform.T @ aggregate


class _AbsFactoredCSR:
    """A CSR basis ``B`` times ``R_inv``: ``X^abs = |B| |R_inv|``, used without forming it.

    The squared statistic takes Cauchy-Schwarz, ``(sum_a |b_a| |r_a|)^2 <=
    (sum_a |b_a|) (sum_a |b_a| r_a^2)``, so it costs one sparse transpose
    product, as the score's does.
    """

    def __init__(self, group):
        self._group = group
        self._transform = np.abs(np.asarray(group.R_inv, dtype=np.float64))
        self.inner = int(self._transform.shape[0])

    def _basis(self, start, stop):
        group = self._group
        if type(group) is SparseSSPGroupMatrix:
            return None, _abs_csr(group.B[start:stop])
        located = _category_rows(group, start, stop)
        if located is None:
            row_idx = np.asarray(group.row_idx, dtype=np.intp)
            level_rows = np.flatnonzero((row_idx >= start) & (row_idx < stop))
            rows = row_idx[level_rows]
            if group.B is not None:
                rows.sort()
            located = rows - start, level_rows
        local, level_rows = located
        return local, _abs_csr(_exact_category_basis(group, start, local, level_rows))

    def square_partial(self, start, stop, weights):
        local, basis = self._basis(start, stop)
        values = weights if local is None else weights[local]
        row_sums = np.asarray(basis.sum(axis=1)).ravel()
        return np.asarray(basis.T @ (values * row_sums)).ravel()

    def square_close(self, aggregate):
        return (self._transform * self._transform).T @ aggregate

    def matvec(self, start, stop, values):
        local, basis = self._basis(start, stop)
        rows = np.asarray(basis @ (self._transform @ values))
        if local is None:
            return rows
        out = np.zeros((stop - start, values.shape[1]))
        out[local] = rows
        return out

    def rmatvec(self, start, stop, values):
        local, basis = self._basis(start, stop)
        rows = values if local is None else values[local]
        return self._transform.T @ np.asarray(basis.T @ rows)


class _AbsTensor:
    """A tensor's absolute support ``kron(M_1[i], M_2[j]) A`` on the bin grid.

    Kernels contract the marginals ``B_1``, ``B_2`` (or, with a raw band, the
    raw margins and ``projection = kron(P_1, P_2)``) and then ``R_inv``, so
    the grid row ``(i, j)`` is ``kron(|B_1[i]|, |B_2[j]|) |R|``, or with the
    band ``kron(|raw_1[i]|, |raw_2[j]|) |projection| |R|``, which dominates the
    first: ``|B_k| = |raw_k P_k| <= |raw_k| |P_k|`` and ``|kron(P_1, P_2)| =
    kron(|P_1|, |P_2|)``.  The joint table ``B_unique = fl(kron(B_1, B_2))``
    is within ``1 + u`` of the first, so every row carries ``1 + 4u``.

    The squared statistic takes Cauchy-Schwarz over the separable rows: the
    cell sums ``S_ij`` weighted by the margins' row sums give ``sum_ij S_ij
    kron(M_1[i], M_2[j]) = vec(M_1' S M_2)``, then ``(A o A)'`` of that.  The
    row pass contracts the margins on its rows, as the group's own products
    do, so no basis row of the bin grid is formed.
    """

    def __init__(self, group: DiscretizedTensorGroupMatrix):
        self._group = group
        self._n2 = int(group.n_bins2)
        transform = np.abs(np.asarray(group.R_inv, dtype=np.float64))
        band = group._current_raw_channels()
        if band is None:
            self._first = np.abs(np.asarray(group.B1_unique_t, dtype=np.float64))
            self._second = np.abs(np.asarray(group.B2_unique_t, dtype=np.float64))
            self._transform = transform
            chain = 0
        else:

            def placed(offsets, values, width):
                # Each window lies inside the raw columns (``TensorRawChannels``).
                rows = np.zeros((len(offsets), width))
                for column in range(values.shape[1]):
                    rows[np.arange(len(offsets)), offsets + column] = np.abs(values[:, column])
                return rows

            projection = np.abs(np.asarray(band.projection, dtype=np.float64))
            k2_raw = int(band.k2_raw)
            offsets1 = np.asarray(band.offsets1, dtype=np.intp)
            offsets2 = np.asarray(band.offsets2, dtype=np.intp)
            self._first = placed(offsets1, band.values1, projection.shape[0] // k2_raw)
            self._second = placed(offsets2, band.values2, k2_raw)
            self._transform = projection @ transform
            chain = 2 * projection.shape[1]
        width1, width2 = self._first.shape[1], self._second.shape[1]
        # The kron row (and the projection with a band), the margins' row
        # sums, and Cauchy-Schwarz's product.
        self.inner = width1 * width2 + chain + width1 + width2 + 4

    def _margins(self, start, stop):
        group = self._group
        first = np.asarray(group.idx1[start:stop], dtype=np.intp)
        return first, np.asarray(group.idx2[start:stop], dtype=np.intp)

    def _cells(self, start, stop):
        first, second = self._margins(start, stop)
        return first * self._n2 + second

    def square_partial(self, start, stop, weights):
        cells = len(self._first) * self._n2
        return np.bincount(self._cells(start, stop), weights=weights, minlength=cells)

    def square_close(self, sums):
        cells = sums.reshape(len(self._first), self._n2)
        cells = cells * np.outer(self._first.sum(axis=1), self._second.sum(axis=1))
        aggregate = (self._first.T @ cells @ self._second).reshape(-1)
        return (self._transform * self._transform).T @ aggregate * (1.0 + 16.0 * _U)

    def matvec(self, start, stop, values):
        # Row (i, j) of kron(M_1, M_2) A v is M_2[j] . (M_1 reshape(A v))[i].
        width1, width2 = self._first.shape[1], self._second.shape[1]
        count = values.shape[1]
        combined = (self._transform @ values).reshape(width1, width2 * count)
        left = (self._first @ combined).reshape(-1, width2, count)
        first, second = self._margins(start, stop)
        rows = np.einsum("rb,rbg->rg", self._second[second], left[first])
        return rows * (1.0 + 4.0 * _U)

    def rmatvec(self, start, stop, values):
        width1, width2 = self._first.shape[1], self._second.shape[1]
        count = values.shape[1]
        first, second = self._margins(start, stop)
        weighted = (self._second[second][:, :, None] * values[:, None, :]).reshape(
            -1, width2 * count
        )
        summed = _bin_sums(first, weighted, len(self._first))
        aggregate = (self._first.T @ summed).reshape(width1 * width2, count)
        return self._transform.T @ aggregate * (1.0 + 4.0 * _U)


class _AbsGroup(Protocol):
    """One group's absolute design over row ranges, and its squared statistic."""

    inner: int

    def square_partial(self, start: int, stop: int, weights: NDArray, /) -> NDArray: ...

    def square_close(self, partial: NDArray, /) -> NDArray: ...

    def matvec(self, start: int, stop: int, values: NDArray, /) -> NDArray: ...

    def rmatvec(self, start: int, stop: int, values: NDArray, /) -> NDArray: ...


def _absolute(array, shared: dict | None) -> NDArray:
    """``|array|`` in float64, formed once per source array that ``shared`` has seen."""
    if shared is None:
        return np.abs(np.asarray(array, dtype=np.float64))
    # The entry holds its source, so the id cannot be reused while it lives.
    entry = shared.get(id(array))
    if entry is None:
        entry = shared[id(array)] = (array, np.abs(np.asarray(array, dtype=np.float64)))
    return entry[1]


def abs_group(group, shared: dict | None = None) -> _AbsGroup | None:
    """The absolute design of one group matrix, or ``None`` when none is defined here.

    ``shared`` maps source arrays to their absolute values across the groups
    of one design, so the levels of a spline-by-category term, which index
    one support, hold one absolute copy of it.
    """
    kind = type(group)
    if kind is DenseGroupMatrix:
        return _AbsDense(np.asarray(group.M, dtype=np.float64))
    if kind is SparseGroupMatrix:
        return _AbsDense(sp.csr_matrix(group.M, dtype=np.float64))
    if kind in (CategoricalGroupMatrix, RandomEffectGroupMatrix):
        return _AbsCategorical(group)
    if kind in (DiscretizedSSPGroupMatrix, SupportCompressedSSPGroupMatrix):
        basis = _absolute(group.B_unique, shared)
        transform = _absolute(group.R_inv, shared)
        index = np.asarray(group.bin_idx)
        return _AbsTable(basis, index, basis.shape[1], transform=transform)
    if kind is DiscretizedTensorGroupMatrix:
        return _AbsTensor(group)
    if kind is DiscretizedSCOPGroupMatrix:
        return _AbsTable(_absolute(group.B_scop_unique, shared), np.asarray(group.bin_idx), 0)
    if kind in (
        DiscretizedSplineCategoricalGroupMatrix,
        SupportCompressedSplineCategoricalGroupMatrix,
    ):
        basis = _absolute(group.B_unique, shared)
        transform = _absolute(group.R_inv, shared)
        return _AbsTable(basis, None, basis.shape[1], transform=transform, level_group=group)
    if kind in (SparseSSPGroupMatrix, SplineCategoricalGroupMatrix):
        return _AbsFactoredCSR(group)
    return None


class AbsDesign:
    """Every predictor's absolute design over row ranges, intercepts included."""

    def __init__(self, layout: StackedLayout):
        self.layout = layout
        self.supported = True
        self.inner = 0
        self.predictors: list[tuple[int | None, list[tuple[slice, _AbsGroup]]]] = []
        shared: dict = {}
        for state in layout.predictors:
            design = state.design
            if type(design) is not DesignMatrix:
                self.supported = False
                return
            column = state.coefficient_slice.start
            intercept = None
            if state.intercept_index is not None:
                intercept = column
                column += 1
            groups = []
            for group in design.group_matrices:
                width = int(group.shape[1])
                absolute = abs_group(group, shared)
                if absolute is None:
                    self.supported = False
                    return
                groups.append((slice(column, column + width), absolute))
                self.inner = max(self.inner, absolute.inner)
                column += width
            self.predictors.append((intercept, groups))

    def matvec(self, k: int, start: int, stop: int, values: NDArray) -> NDArray:
        """``X^abs_k values`` on rows ``[start, stop)``; ``values`` nonnegative, global columns."""
        intercept, groups = self.predictors[k]
        out = np.zeros((stop - start, values.shape[1]))
        if intercept is not None:
            out += values[intercept]
        for columns, absolute in groups:
            out += absolute.matvec(start, stop, values[columns])
        return out

    def rmatvec(self, k: int, start: int, stop: int, values: NDArray, out: NDArray) -> None:
        """Add ``X^abs_k' values`` (rows ``[start, stop)``) into ``out``'s global rows."""
        intercept, groups = self.predictors[k]
        if intercept is not None:
            out[intercept] += np.sum(values, axis=0)
        for columns, absolute in groups:
            out[columns] += absolute.rmatvec(start, stop, values)


class FormationAccumulator:
    """Collect the formation statistics of one chunked assembly, chunk by chunk."""

    def __init__(self, layout: StackedLayout, *, range_geometry: bool = False):
        self._design = AbsDesign(layout)
        self._width = layout.n_coefficients
        k_parameters = len(layout.predictors)
        pairs = packed_pairs(k_parameters)
        self._diagonal = [pairs.index((k, k)) for k in range(k_parameters)]
        self._cross = [(index, k, j) for index, (k, j) in enumerate(pairs) if k != j]
        self._majorant = np.zeros(self._width)
        # Each group's chunk partials, summed over the assembly and closed once.
        self._partials = [[None] * len(groups) for _, groups in self._design.predictors]
        self._rows = 0
        self._chunks = 0
        self._range_geometry = bool(range_geometry)

    def add(self, start: int, stop: int, curvature_packed: NDArray) -> None:
        self._rows += stop - start
        self._chunks += 1
        if not self._design.supported:
            return
        channels = np.asarray(curvature_packed, dtype=np.float64)
        row_weights = channel_weights(channels, self._diagonal, self._cross)
        for k, weights in enumerate(row_weights):
            intercept, groups = self._design.predictors[k]
            if intercept is not None:
                self._majorant[intercept] += float(np.sum(weights))
            partials = self._partials[k]
            for position, (_, absolute) in enumerate(groups):
                partial = absolute.square_partial(start, stop, weights)
                if partials[position] is None:
                    partials[position] = partial
                else:
                    partials[position] += partial

    def add_joint_rows(self, rows: int, blocks: int, tables) -> None:
        """Add rows whose weights' level sums joint tables have formed, in ``blocks`` blocks."""
        self._rows += rows
        self._chunks += blocks
        if not self._design.supported:
            return
        for k in range(len(self._design.predictors)):
            intercept = self._design.predictors[k][0]
            if intercept is not None:
                self._majorant[intercept] += tables.majorant_total(k)
        for k, position, sums in tables.majorant_sums():
            partials = self._partials[k]
            partials[position] = (
                np.array(sums) if partials[position] is None else partials[position] + sums
            )

    def finish(self) -> CurvatureFormation | None:
        if not self._design.supported:
            return None
        majorant = np.array(self._majorant, dtype=np.float64)
        for (_, groups), partials in zip(self._design.predictors, self._partials, strict=True):
            for (columns, absolute), partial in zip(groups, partials, strict=True):
                if partial is not None:
                    majorant[columns] += absolute.square_close(partial)
        majorant.setflags(write=False)
        return CurvatureFormation(
            rows=self._rows,
            chunks=self._chunks,
            inner=self._design.inner,
            majorant=majorant,
            route="chunked",
            range_geometry=self._range_geometry,
        )


def channel_weights(channels: NDArray, diagonal: list[int], cross) -> list[NDArray[np.float64]]:
    """Row weights ``w_rk`` with ``t' |C_r| t <= sum_k w_rk t_k^2`` for every ``t >= 0``.

    ``2 |c_kl| t_k t_l <= |c_kl| (rho t_k^2 + t_l^2 / rho)`` for any ``rho >
    0``, so ``w_rk = |c_kk| + sum_(l != k) |c_kl| rho_kl`` with ``rho_kl
    rho_lk = 1``.  ``rho_kl = sqrt(|c_kk|) / sqrt(|c_ll|)`` where both
    diagonals are positive, which gives ``w_rk = |c_kk| (1 + sum_l kappa_rkl)``
    with ``kappa_rkl = |c_kl| / sqrt(|c_kk c_ll|)`` and is invariant under
    rescaling a predictor, and ``1`` where either is zero, so a row whose
    block is indefinite with a zero diagonal (observed curvature at an exact
    residual) still has a finite weight.  Each term is two square roots, a
    quotient and a product, and a weight sums ``K`` terms: within
    ``gamma_(K + 4)`` of its exact value, which
    :func:`certificate.formation_bound` applies.
    """
    totals = [np.abs(channels[:, index]) for index in diagonal]
    if not cross:
        return totals
    roots = [np.sqrt(total) for total in totals]
    # A predictor whose diagonal is positive on every row needs no per-row
    # masks, which is the common case; NaN fails the test and takes the masks.
    positive = [bool(np.min(root, initial=np.inf) > 0.0) for root in roots]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for index, k, j in cross:
            numerator = np.abs(channels[:, index])
            if positive[k] and positive[j]:
                balance = roots[k] / roots[j]
            else:
                balanced = (roots[k] > 0.0) & (roots[j] > 0.0)
                balance = np.where(balanced, roots[k] / roots[j], 1.0)
            totals[k] += numerator * balance
            totals[j] += numerator / balance
    return totals


def dense_formation(
    layout: StackedLayout, matrices: tuple[NDArray, ...], curvature_packed: NDArray
) -> CurvatureFormation:
    """The statistics of a dense assembly, whose absolute design is ``|toarray()|``."""
    k_parameters = len(matrices)
    pairs = packed_pairs(k_parameters)
    diagonal = [pairs.index((k, k)) for k in range(k_parameters)]
    cross = [(index, k, j) for index, (k, j) in enumerate(pairs) if k != j]
    channels = np.asarray(curvature_packed, dtype=np.float64)
    majorant = np.zeros(layout.n_coefficients)
    row_weights = channel_weights(channels, diagonal, cross)
    for state, matrix, weights in zip(layout.predictors, matrices, row_weights, strict=True):

        def squares(start: int, stop: int) -> NDArray:
            return _weighted_squares(matrix[start:stop], weights[start:stop])

        if repays_pool(matrix):
            tile_bytes = 8 * _SQUARE_TILE_ROWS * matrix.shape[1]
            total = np.add.reduce(
                pooled_row_blocks(squares, len(matrix), _SQUARE_BLOCK_ROWS, item_bytes=tile_bytes)
            )
        else:
            total = squares(0, len(matrix))
        majorant[state.coefficient_slice] = total
    majorant.setflags(write=False)
    return CurvatureFormation(
        rows=int(channels.shape[0]),
        chunks=1,
        inner=0,
        majorant=majorant,
        route="dense",
    )


__all__ = [
    "AbsDesign",
    "CurvatureFormation",
    "FormationAccumulator",
    "abs_group",
    "channel_weights",
    "dense_formation",
    "gamma",
    "repays_pool",
]
