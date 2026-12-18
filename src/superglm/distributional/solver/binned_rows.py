"""A binned layout's design rows, gathered from bin tables formed once per pass.

A binned layout's group rows are lookups (Wood, Li, Shaddick and Augustin 2017,
*JASA* 112:1199): row ``i`` of a support or tensor is row ``k(i)`` of its table
``S = B R``, a categorical or random effect reads the one-hot row of its code,
and the intercept reads ``[1]``. A spline's curves over a factor's levels are on
disjoint rows, so they are one lookup, whose table holds a row for each curve's
bin and a zero row for the rows of no curve; its cost per row is one curve's.
A dense group is a lookup in its own values, ``k(i) = i``. :class:`BinnedRows`
forms each table once, so a pass gathers its row chunks from the tables instead
of re-forming ``B R`` for every chunk.

A pass that needs only products of the rows reads them without forming a row:
``X C`` is a sum of gathers from each term's ``T C``, and the leverage ``x_i' V
y_i`` is a sum of gathers from each term pair's ``T_t V_tu T_u'``, the scattered
form of GLAM's ``diag(X S X')`` (Currie, Durban and Eilers, *JRSS-B* 68:259, 2006,
eq. 2.7), so its cost per row does not depend on the number of columns. A dense
term's table is as long as the rows, so its part is the row's values times ``X V``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from superglm._group_matrix._group_matrix_core import ONE_HOT_CODE_TYPES, DenseGroupMatrix
from superglm._group_matrix._group_matrix_discretized import (
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
    DiscretizedTensorGroupMatrix,
    SupportCompressedSplineCategoricalGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)
from superglm._group_matrix._group_matrix_kernels import _ssp_gram_needs_exact
from superglm._group_matrix._lookup_tables import (
    CROSS_ACCUMULATE,
    CROSS_BLOCK_ROWS,
    CROSS_DIAGONAL,
    CROSS_ROWS,
    CROSS_TABLE,
    _cross_job,
    _first_appearance,
    _gather_channels,
    _gather_sums,
    _joint_cells,
    _row_cell_map,
    _same_partition,
    gather_jobs,
)
from superglm._parallel import pooled_for, pooled_row_blocks, resolve_max_memory
from superglm._row_arrays import row_array
from superglm.distributional.layout import PredictorState, StackedLayout
from superglm.distributional.solver._joint_tables import curve_columns
from superglm.distributional.solver.packing import packed_pairs
from superglm.group_matrix import DesignMatrix
from superglm.solvers._structured.arrow import tied_entries

_SUPPORTS = (
    DiscretizedSSPGroupMatrix,
    SupportCompressedSSPGroupMatrix,
    DiscretizedTensorGroupMatrix,
)
_LEVELS = (DiscretizedSplineCategoricalGroupMatrix, SupportCompressedSplineCategoricalGroupMatrix)
_GROUPS = (*_SUPPORTS, *_LEVELS, *ONE_HOT_CODE_TYPES, DenseGroupMatrix)
# Cells the leverage's term-pair tables may hold together; a layout past this
# (a wide random effect) keeps the row products.
_LEVERAGE_MAX_CELLS = 1 << 26
# Rows of every predictor's products a block of :meth:`BinnedRows.direction_rows` forms.
_PRODUCT_ROWS = 2048
# Rows of every term's table rows a block of :meth:`BinnedRows._index` forms.
_INDEX_ROWS = 1 << 15
# The compiled kernel every leverage job and every cross job calls (``pooled_for``'s ``kernels``).
LEVERAGE_KERNELS = (_gather_channels,)
CROSS_KERNELS = (_cross_job,)
# Groups of term pairs (:meth:`BinnedRows._cross_groups`) a cross job sweeps the rows for, and the
# cells of their tables, where no pair's alone has more: enough that forming the rows' weights
# is a small part of its sweep.
_CROSS_JOB_GROUPS = 12
_CROSS_JOB_CELLS = 1 << 16


def binned_layout(layout: StackedLayout) -> bool:
    """Whether every group reads its rows as a lookup or dense values, and one is binned.

    The tables are the product ``B R`` the dense rows form, on the same operands,
    so any range or dtype a support has reads the same rows either way; any
    other group or design type leaves the layout to its ordinary row chunks.
    """
    if any(type(state.design) is not DesignMatrix for state in layout.predictors):
        return False
    groups = [group for state in layout.predictors for group in state.design.group_matrices]
    return all(type(group) in _GROUPS for group in groups) and any(
        type(group) in (*_SUPPORTS, *_LEVELS) for group in groups
    )


@dataclass(frozen=True, eq=False)
class _Term:
    """Groups' rows on their predictor ``columns``: row ``i`` is row ``codes[i]`` of ``table``.

    No ``groups`` is the intercept, whose table has one row. A one-hot term reads its code's
    column and keeps no table. Consecutive level curves on disjoint rows are one term: its
    table holds each curve's rows on that curve's columns, after a zero row that the rows of
    no curve read. A dense group's table is its values, each row its own.
    """

    columns: slice
    groups: tuple
    table: NDArray | None
    codes: NDArray | None = None

    @property
    def width(self) -> int:
        return self.columns.stop - self.columns.start

    @property
    def one_hot(self) -> bool:
        return self.table is None

    @property
    def dense(self) -> bool:
        return bool(self.groups) and type(self.groups[0]) is DenseGroupMatrix


def _terms(state: PredictorState) -> tuple[_Term, ...]:
    """A predictor's intercept and groups, each on its columns of the predictor's block."""
    column = 0
    terms = []
    if state.intercept_index is not None:
        terms.append(_Term(slice(0, 1), (), np.ones((1, 1))))
        column = 1
    groups: tuple[Any, ...] = state.design.group_matrices
    curves = curve_columns(groups, state.design.n)
    if curves is None:
        raise ValueError(f"a level of predictor {state.name!r} reads a row or bin it does not have")

    def column_of(position: int) -> object:
        """What the curves of one term share: their index column. Another group is its own."""
        return id(curves[position][0]) if position in curves else (position,)

    for _, run in itertools.groupby(range(len(groups)), key=column_of):
        positions = list(run)
        members = tuple(groups[position] for position in positions)
        width = sum(group.shape[1] for group in members)
        columns, column = slice(column, column + width), column + width
        first = members[0]
        if not width:
            continue
        if type(first) is DenseGroupMatrix:
            table, codes = np.asarray(first.M, dtype=np.float64), None
        elif type(first) in ONE_HOT_CODE_TYPES:
            table, codes = None, first.codes
        elif type(first) in _SUPPORTS:
            table, codes = first.B_unique @ first.R_inv, first.bin_idx
        else:
            codes, rows, _ = curves[positions[0]]
            table, at = np.zeros((rows, width)), 0
            for position, curve in zip(positions, members, strict=True):
                own = slice(at, at + curve.shape[1])
                table[curves[position][2], own] = curve.B_unique @ curve.R_inv
                at = own.stop
        terms.append(_Term(columns, members, table, codes))
    return tuple(terms)


def _codes(term: _Term, start: int, stop: int) -> NDArray[np.intp]:
    """The table rows (one-hot: columns) that rows ``[start, stop)`` read."""
    if term.dense:
        return np.arange(start, stop, dtype=np.intp)
    if term.codes is None:
        return np.zeros(stop - start, dtype=np.intp)
    return term.codes[start:stop]


def _table_codes(term: _Term, start: int, stop: int) -> NDArray[np.intp]:
    """The rows of the term's lookup table that rows ``[start, stop)`` read."""
    codes = _codes(term, start, stop)
    return np.minimum(codes, term.width) if term.one_hot else codes


def _table_rows(term: _Term) -> int:
    """How many rows the term's lookup table has; a categorical's is its identity over a zero row."""
    return term.width + 1 if term.table is None else term.table.shape[0]


def _table_times(term: _Term, values: NDArray) -> NDArray[np.float64]:
    """``T values`` for the term's lookup table; a categorical's forms no identity."""
    if term.table is None:
        # A categorical's base level reads its code past the last column: a zero row.
        return np.vstack((values, np.zeros((1, values.shape[1]))))
    return term.table @ values


class RowProducts:
    """``X_q[rows] @ coefficients`` as a call on a row slice, each term's product formed once.

    ``terms`` come with their rows of ``index`` (:meth:`BinnedRows._index`), which a compiled
    gather reads; with no index, each term forms its codes.
    """

    __slots__ = ("_dense", "_index", "_lookups", "_offsets", "_places", "_values", "n")

    def __init__(
        self,
        terms: list[tuple[int, _Term]],
        coefficients: NDArray,
        n: int,
        index: NDArray[np.int32] | None,
    ) -> None:
        self._dense = [(t.table, coefficients[t.columns]) for _, t in terms if t.dense]
        self._lookups = [term for _, term in terms if not term.dense]
        self._places = np.array([at for at, term in terms if not term.dense], dtype=np.int64)
        parts = [_table_times(term, coefficients[term.columns]) for term in self._lookups]
        # The lookups' products, one under another from their offsets.
        self._offsets = np.cumsum([0] + [len(part) for part in parts], dtype=np.int64)
        self._values = np.vstack([np.zeros((0, coefficients.shape[1])), *parts])
        self._index = index
        self.n = n

    def __call__(self, rows: slice) -> NDArray[np.float64]:
        start, stop, _ = rows.indices(self.n)
        out = row_array(stop - start, self._values.shape[1])
        self.fill(start, stop, out)
        return out

    def fill(self, start: int, stop: int, out: NDArray[np.float64]) -> None:
        """Rows ``[start, stop)``'s products into ``out``'s rows."""
        if self._index is not None:
            _gather_sums(start, stop, self._index, self._places, self._offsets, self._values, out)
        else:
            out[:] = 0.0
            for term, offset in zip(self._lookups, self._offsets[:-1], strict=True):
                out += self._values[offset + _table_codes(term, start, stop)]
        for matrix, local in self._dense:
            out += np.dot(matrix[start:stop], local)


class BinnedRows:
    """A binned layout's design rows, read from each term's table formed once.

    ``rows(q, start, stop)`` is ``X_q[start:stop]`` as dense C-order float64.
    Owner: the pass that builds it, for that pass, or a fit's session, which keeps
    one per layout object for every pass of the fit (``binned_reader``); the tables
    and the plans it fills depend only on the layout's fixed bases and index
    columns, so nothing invalidates them while it lives. Build it with
    :func:`binned_rows`, which declines a layout that is not binned. A non-finite
    table or dense group raises as the dense rows' design check does.
    """

    __slots__ = (
        "_codes",
        "_cross_bound",
        "_cross_groups_plan",
        "_cross_packed",
        "_crosses_plan",
        "_exact_tables",
        "_leverage_plan",
        "_partitions",
        "_terms",
        "_widths",
        "layout",
        "n",
    )

    def __init__(self, layout: StackedLayout) -> None:
        if not binned_layout(layout):
            raise ValueError("BinnedRows needs a binned layout; see binned_rows")
        self._terms = tuple(_terms(state) for state in layout.predictors)
        for state, terms in zip(layout.predictors, self._terms, strict=True):
            if not all(term.one_hot or np.all(np.isfinite(term.table)) for term in terms):
                raise ValueError(f"design for predictor {state.name!r} must be finite")
        self._widths = tuple(
            state.coefficient_slice.stop - state.coefficient_slice.start
            for state in layout.predictors
        )
        self.n = layout.predictors[0].design.n
        self.layout = layout
        self._codes: NDArray[np.int32] | None = None
        self._partitions: list[_Partition] | None = None
        self._exact_tables: bool | None = None
        self._cross_packed: tuple | None = None
        self._cross_bound: tuple[int, int] | None = None
        self._cross_groups_plan: tuple[list[_CrossGroup], int] | None = None
        self._crosses_plan: tuple[list[tuple[int, int, int, int, int]], int] | None = None
        self._leverage_plan: tuple[list[tuple[int, int, str, int, int]], int] | None = None

    def rows(self, q: int, start: int, stop: int) -> NDArray[np.float64]:
        """Predictor ``q``'s design rows ``[start, stop)``."""
        if not 0 <= start <= stop <= self.n:
            raise ValueError("rows must lie inside the design")
        out = np.zeros((stop - start, self._widths[q]), dtype=np.float64)
        for term in self._terms[q]:
            if term.dense:
                out[:, term.columns] = term.table[start:stop]
            elif term.one_hot:
                # A categorical's base level reads its code past the last column: a zero row.
                codes = _codes(term, start, stop)
                hit = np.flatnonzero(codes < term.width)
                out[hit, term.columns.start + codes[hit]] = 1.0
            else:
                out[:, term.columns] = term.table[_codes(term, start, stop)]
        return out

    def row_products(self, q: int, coefficients: NDArray, *, dense: bool = True) -> RowProducts:
        """``X_q[rows] @ coefficients`` for ``coefficients`` of shape ``(P_q, m)``; ``dense``
        false leaves the dense terms' columns out."""
        terms = [
            (t, term)
            for t, (p, term) in enumerate(self._flat_terms())
            if p == q and (dense or not term.dense)
        ]
        index = self._index() if self._index_fits() else None
        return RowProducts(terms, coefficients, self.n, index)

    def direction_rows(self, coefficients: NDArray, slices: tuple[slice, ...]) -> NDArray | None:
        """``X_q @ coefficients[slices[q]]`` for every predictor and row, as ``(K, n, m)``.

        :meth:`row_products` in fixed row blocks on the fit's crew. None for an index past
        its budget, where the caller reads :meth:`row_products` over the rows it needs.
        """
        if not self._index_fits():
            return None
        out = row_array(len(self._terms), self.n, coefficients.shape[1])
        for q, block in enumerate(slices):
            products = self.row_products(q, coefficients[block])
            pooled_row_blocks(
                lambda start, stop, q=q, products=products: products.fill(
                    start, stop, out[q, start:stop]
                ),
                self.n,
                _PRODUCT_ROWS,
                kernels=(_gather_sums,),
            )
        return out

    def _flat_terms(self) -> list[tuple[int, _Term]]:
        """Every predictor's terms in layout order, each with its predictor's index."""
        return [(q, term) for q, predictor in enumerate(self._terms) for term in predictor]

    def _index(self) -> NDArray[np.int32]:
        """Each term's table rows for every row, ``(T, n)`` int32: formed once per reader."""
        if self._codes is None:
            terms = self._flat_terms()
            codes = row_array(len(terms), self.n, dtype=np.int32)

            def fill(start: int, stop: int) -> None:
                for t, (_, term) in enumerate(terms):
                    codes[t, start:stop] = _table_codes(term, start, stop)

            pooled_row_blocks(fill, self.n, _INDEX_ROWS)
            self._codes = codes
        return self._codes

    def _index_fits(self) -> bool:
        """Whether :meth:`_index` fits a quarter of ``max_memory`` (as ``lookup_plan`` bounds its own)."""
        return 4 * len(self._flat_terms()) * self.n <= resolve_max_memory() // 4

    def _same_codes(self, terms, sizes, t: int, u: int) -> bool:
        """Whether terms ``t`` and ``u`` read the same table rows on every row, a term with itself."""
        (_, a), (_, b) = terms[t], terms[u]
        if t == u or (a.dense and b.dense):
            return True
        if sizes[t] != sizes[u] or a.one_hot != b.one_hot or a.dense != b.dense:
            return False
        if sizes[t] == 1:
            return True
        codes = self._index()
        return bool(np.array_equal(codes[t], codes[u]))

    def leverages(self, inverse: NDArray, slices: tuple[slice, ...]) -> NDArray | None:
        """``G_i = X_i V X_i'`` for every row, packed ``(n, K(K+1)/2)``; None without a lookup.

        ``G_i[q, r] = sum_t sum_u x_t(i)' V_tu x_u(i)``, ``t`` over predictor ``q``'s terms
        and ``u`` over ``r``'s; a diagonal channel reads each unordered pair once at twice
        its value. A pair whose terms read the same rows (a term with itself) gathers the
        diagonal of ``T_t V_tu T_u'``; another its whole table while it has no more cells
        than rows; two supports past that dot ``T_x V_xy`` with ``T_y``'s row, Li and Wood
        (2020)'s accumulation. The dense terms' pairs are their rows dotted with the other
        side's products with ``V``. More than ``_LEVERAGE_MAX_CELLS`` cells, or cells and
        index past a quarter of ``max_memory`` (as ``lookup_plan`` bounds its own), return
        None, and the caller forms the rows.
        """
        section = self.leverage_jobs(inverse, slices)
        if section is None:
            return None
        jobs, out = section
        pooled_for(_run, jobs, 1 << 12, kernels=LEVERAGE_KERNELS)
        return out

    def leverage_jobs(
        self, inverse: NDArray, slices: tuple[slice, ...]
    ) -> tuple[list[Callable[[], None]], NDArray] | None:
        """:meth:`leverages` as row-block jobs and the array they fill, or None where it declines.

        The tables are formed here; each job gathers one fixed block of rows and writes
        only those, so the caller may run them on the fit's crew beside other work.
        """
        terms = self._flat_terms()
        if not self._index_fits():
            return None
        sizes = [_table_rows(term) for _, term in terms]
        widths = [term.width for _, term in terms]
        forms, cells = self._leverage_pairs()
        index_bytes = 4 * len(terms) * self.n
        if cells > _LEVERAGE_MAX_CELLS or 8 * cells + index_bytes > resolve_max_memory() // 4:
            return None
        channels = {pair: index for index, pair in enumerate(packed_pairs(len(self._terms)))}
        # Every diagonal and table pair's table, scaled, written once into one buffer.
        tables = np.empty(
            max(
                1,
                sum(
                    sizes[t] if form == "diagonal" else sizes[t] * sizes[u]
                    for t, u, form, _x, _y in forms
                    if form != "dot"
                ),
            ),
            dtype=np.float64,
        )
        pairs, offset = [], 0
        q_parts, a_parts, dots, q_offset, a_offset = [], [], [], 0, 0
        for t, u, form, x, y in forms:
            q, term_t = terms[t]
            r, term_u = terms[u]
            at, beside = _shifted(term_t.columns, slices[q]), _shifted(term_u.columns, slices[r])
            # One-hot terms on the same rows read the diagonal alone (``_diagonal_table``).
            tied = form == "diagonal" and term_t.one_hot
            local = tied_entries(inverse, at, beside) if tied else inverse[at, beside]
            scale = 2.0 if q == r and t != u else 1.0
            if form == "dot":
                term_x, term_y = terms[x][1], terms[y][1]
                block = local if x == t else local.T
                left = _table_times(term_x, scale * block)
                q_parts.append(left.ravel())
                a_parts.append(term_y.table.ravel())
                dots.append((channels[(q, r)], x, y, q_offset, a_offset, widths[y]))
                q_offset += left.size
                a_offset += term_y.table.size
                continue
            if form == "diagonal":
                block = _diagonal_table(term_t, term_u, local)
                second = 0
            else:
                block = _table_times(term_t, local)
                block = _table_times(term_u, block.T).T
                second = sizes[u]
            np.multiply(block, scale, out=tables[offset : offset + block.size].reshape(block.shape))
            pairs.append((channels[(q, r)], t, u, offset, second))
            offset += block.size
        out = row_array(self.n, len(channels))
        lines = self._line_products(inverse, slices)

        def add_lines(start: int, stop: int) -> None:
            for channel, products, dense in lines:
                left, at = products(slice(start, stop)), 0
                for term in dense:
                    own = left[:, at : at + term.width]
                    out[start:stop, channel] += np.einsum("ij,ij->i", own, term.table[start:stop])
                    at += term.width

        jobs = gather_jobs(
            self._index(),
            np.array(pairs, dtype=np.int64).reshape(-1, 5),
            tables,
            np.array(dots, dtype=np.int64).reshape(-1, 6),
            _joined(q_parts),
            _joined(a_parts),
            out,
            add_lines if lines else None,
        )
        return jobs, out

    def _line_products(
        self, inverse: NDArray, slices: tuple[slice, ...]
    ) -> list[tuple[int, RowProducts, list[_Term]]]:
        """The dense terms' part of the leverages: for each predictor with dense ``terms``, and
        each predictor ``q``, ``(channel, X_q V, terms)``, the row products that the terms' rows
        dot. Each pair of terms is in one of them, at its scale."""
        channels = {pair: index for index, pair in enumerate(packed_pairs(len(self._terms)))}
        parts = []
        for r, own in enumerate(self._terms):
            dense = [term for term in own if term.dense]
            if not dense:
                continue
            columns = np.r_[tuple(_shifted(term.columns, slices[r]) for term in dense)]
            for q, terms in enumerate(self._terms):
                local = inverse[slices[q], columns]
                for term in terms:
                    if q == r and not term.dense:
                        local[term.columns] *= 2.0
                # Two predictors' dense terms pair once, in the later one's products.
                products = self.row_products(q, local, dense=q <= r)
                parts.append((channels[(min(q, r), max(q, r))], products, dense))
        return parts

    def _leverage_pairs(self) -> tuple[list[tuple[int, int, str, int, int]], int]:
        """Each pair of lookups' ``(t, u, form, x, y)`` for :meth:`leverages`, and the cells they hold.

        Owner: this reader; it reads only the layout's fixed index columns and tables, so
        nothing invalidates it while the reader lives.
        """
        if self._leverage_plan is None:
            terms = self._flat_terms()
            sizes = [_table_rows(term) for _, term in terms]
            widths = [term.width for _, term in terms]
            one_hot = [term.one_hot for _, term in terms]
            lookups = [t for t, (_, term) in enumerate(terms) if not term.dense]
            forms, cells = [], 0
            for t, u in itertools.combinations_with_replacement(lookups, 2):
                if self._same_codes(terms, sizes, t, u):
                    form = "diagonal"
                elif sizes[t] * sizes[u] <= self.n or (one_hot[t] and one_hot[u]):
                    form = "table"
                else:
                    form = "dot"
                # The rows of ``y``'s own table, which a categorical has none of.
                x, y = (t, u)
                if form == "dot" and (one_hot[u] or (widths[t] < widths[u] and not one_hot[t])):
                    x, y = (u, t)
                forms.append((t, u, form, x, y))
                cells += {
                    "diagonal": sizes[t],
                    "table": sizes[t] * sizes[u],
                    "dot": (sizes[x] + sizes[y]) * widths[y],
                }[form]
            self._leverage_plan = (forms, cells)
        return self._leverage_plan

    def crosses(
        self, first: NDArray, eta: NDArray, slices: tuple[slice, ...], width: int
    ) -> NDArray | None:
        """``X' diag(W_j) X`` for every set ``j`` of packed row weights, as ``(J, P, P)``.

        Channel ``c``'s weights are ``W[r, j] = sum_q first[q, r, c] eta[q, r, j]``, ``first``
        ``(K, n, K(K+1)/2)`` and ``eta`` ``(K, n, J)``, both C-order. Each term pair's index columns
        are swept once for all ``J`` sets, Li and Wood (2020)'s tables with ``J`` entries a cell: the
        1-D table of a pair reading the same rows, a 2-D table while it has no more cells
        than rows or both sides are one-hot, else the narrower support's rows, or a dense
        term's, accumulated by the other side's (their Algorithms 1-3). Each pair's sums take the
        rows in row order and its block is its own, so the bits depend neither on the workers nor
        on which job sweeps it. None for weights or tables outside the range the group route reads
        without its exact arithmetic (``_ssp_gram_needs_exact`` on the weights, tables and
        the factors ``B``, ``R`` the tables round; no route reads dense values exactly), or
        index or scratch past a quarter of ``max_memory``.
        """
        section = self.cross_jobs(first, eta, slices, width)
        if section is None:
            return None
        jobs, finish, job_bytes = section
        pooled_for(_run, jobs, job_bytes, kernels=CROSS_KERNELS)
        return finish()

    def cross_jobs(
        self, first: NDArray, eta: NDArray, slices: tuple[slice, ...], width: int
    ) -> tuple[list[Callable[[], None]], Callable[[], NDArray | None], int] | None:
        """:meth:`crosses` as jobs, what reads its value once they have run, and a job's scratch bytes.

        None where :meth:`crosses` declines before any job runs. A job forms the rows' weights a
        cache's worth at a time and takes them through its groups' tables, so no array holds
        every row's; the caller runs the jobs on the fit's crew.
        """
        terms = self._flat_terms()
        if not self._index_fits() or self._tables_need_exact():
            return None
        n_sets = eta.shape[2]
        # A job holds its groups' tables, and one member's relabelled copy or sums at a time. The
        # index, the plan this reader keeps and the pairs' own tables (which bound the cell maps
        # grouping forms) are charged before the plan is formed.
        cells = self._cross_job_cells()
        kept = 4 * len(terms) * self.n + self._cross_plan_bound()[0]
        if kept + 16 * cells * n_sets > resolve_max_memory() // 4:
            return None
        codes = self._index()
        batches, *packed = self._cross_packing(slices)
        out = np.zeros((n_sets, width, width), dtype=np.float64)
        plain = [True] * len(batches)

        def sweep(at: int) -> None:
            plain[at] = _cross_job(*batches[at], codes, *packed, first, eta, out)

        def finish() -> NDArray | None:
            return 0.5 * (out + np.transpose(out, (0, 2, 1))) if all(plain) else None

        jobs = [partial(sweep, at) for at in range(len(batches))]
        return jobs, finish, 16 * cells * n_sets

    def _cross_packing(self, slices: tuple[slice, ...]) -> tuple:
        """:meth:`_cross_groups` packed for :func:`_cross_job`: per job its groups' heads, the
        bounds of their members and the members, and then the cell codes, cell maps, tables and
        table rows they index.

        Owner: this reader, for the coefficient ``slices`` it was packed at (one layout's);
        other slices pack afresh.
        """
        if self._cross_packed is not None and self._cross_packed[0] == slices:
            return self._cross_packed[1]
        terms = self._flat_terms()
        pairs, _ = self._cross_pairs()
        groups, _ = self._cross_groups()
        channels = {pair: index for index, pair in enumerate(packed_pairs(len(self._terms)))}
        sizes = [_table_rows(term) for _, term in terms]
        operands = [_cross_operand(term) for _, term in terms]
        meta = np.zeros((len(terms), 4), dtype=np.int64)
        table_parts, offset = [], 0
        for t, (table, rows, width_t, hot) in enumerate(operands):
            meta[t] = (offset, rows, width_t, hot)
            if not hot:
                table_parts.append(table.ravel())
                offset += table.size
        code_parts: list[NDArray] = []
        map_parts: list[NDArray] = []
        code_offset = map_offset = 0

        def cell_codes(values: NDArray) -> int:
            nonlocal code_offset
            code_parts.append(values)
            code_offset += len(values)
            return code_offset - len(values)

        heads, members = [], []
        for lead, group in groups:
            if isinstance(lead, int):
                t, u, form, x, y = pairs[lead]
                own = sizes[x] if form == CROSS_DIAGONAL else sizes[x] * sizes[y]
                channel = channels[(terms[t][0], terms[u][0])]
                beside = 0 if form == CROSS_DIAGONAL else sizes[y]
                head = (form, x, 0, y, 0, 0, beside, channel, own)
            else:
                channel, cell_of_row, partition_cells = lead
                if cell_of_row is None:
                    # A dense term's one pair: its own sums, for each set, are the cells.
                    _t, _u, form, x, y = pairs[group[0][0]]
                    rows_x = terms[x][1].width if form == CROSS_DIAGONAL else sizes[x]
                    head = (CROSS_ROWS, -1, 0, -1, 0, 0, 0, channel, rows_x * terms[y][1].width)
                else:
                    start = cell_codes(cell_of_row)
                    head = (
                        CROSS_DIAGONAL, -1, start, -1, start, len(cell_of_row), 0, channel,
                        partition_cells,
                    )  # fmt: skip
            rows = []
            for index, reads in group:
                t, u, form, x, y = pairs[index]
                (q, term_t), (r, term_u) = terms[t], terms[u]
                sources = (x, 0, y, 0, 0)
                map_start = map_length = 0
                if isinstance(reads, tuple):
                    # An accumulating pair reads its partition's cells as its rows.
                    sources = (-1, cell_codes(reads[0]), -1, cell_codes(reads[1]), len(reads[0]))
                elif reads is not None:
                    map_parts.append(reads)
                    map_start, map_length = map_offset, len(reads)
                    map_offset += len(reads)
                rows.append(
                    (
                        form, *sources, channels[(q, r)], x, y, x == t,
                        slices[q].start + term_t.columns.start,
                        slices[r].start + term_u.columns.start,
                        t != u, map_start, map_length,
                        sizes[x] if form == CROSS_DIAGONAL else sizes[x] * sizes[y],
                    )
                )  # fmt: skip
            heads.append(head)
            members.append(rows)
        packed = (
            [
                (
                    np.array([heads[g] for g in batch], dtype=np.int64),
                    np.cumsum([0] + [len(members[g]) for g in batch], dtype=np.int64),
                    np.array([row for g in batch for row in members[g]], dtype=np.int64),
                )
                for batch in self._cross_batches(heads)
            ],
            np.ascontiguousarray(np.concatenate(code_parts), dtype=np.int32)
            if code_parts
            else np.zeros(0, dtype=np.int32),
            np.concatenate(map_parts).astype(np.int64) if map_parts else np.zeros(0, np.int64),
            _joined(table_parts),
            meta,
        )
        self._cross_packed = (slices, packed)
        return packed

    def _cross_job_cells(self) -> int:
        """The most cells a cross job's tables hold together: a bound on one group's, or more
        where that is few and the rows many (``_CROSS_JOB_CELLS``)."""
        group = max(self._cross_pairs()[1], self._cross_plan_bound()[1])
        return max(group, min(self.n, _CROSS_JOB_CELLS))

    def _cross_batches(self, heads: list[tuple]) -> list[list[int]]:
        """The groups each cross job sweeps the rows for, as positions in ``heads``: one channel's,
        in order, at most ``_CROSS_JOB_GROUPS`` and :meth:`_cross_job_cells`.

        The partition reads the layout alone, so it is one at every worker count.
        """
        most = self._cross_job_cells()
        batches: list[list[int]] = []
        held, cells = None, 0
        for g in sorted(range(len(heads)), key=lambda g: heads[g][7]):
            channel, own = heads[g][7], heads[g][8]
            if channel != held or cells + own > most or len(batches[-1]) == _CROSS_JOB_GROUPS:
                batches.append([])
                held, cells = channel, 0
            batches[-1].append(g)
            cells += own
        return batches

    def _tables_need_exact(self) -> bool:
        """Whether a table, or a factor ``B``, ``R`` it rounds, is outside the range the group
        route reads without its exact arithmetic (``_ssp_gram_needs_exact``).

        The tables are rounded products: the range is read on the factors they come from, as
        the group route reads it. Owner: this reader; the factors are the layout's fixed bases.
        """
        if self._exact_tables is None:
            operands = []
            for _, term in self._flat_terms():
                if term.groups and not (term.one_hot or term.dense):
                    operands.append(term.table)
                    for group in term.groups:
                        operands += [group.B_unique, group.R_inv]
            self._exact_tables = bool(operands) and _ssp_gram_needs_exact(*operands)
        return self._exact_tables

    def _cross_pairs(self) -> tuple[list[tuple[int, int, int, int, int]], int]:
        """Each term pair's ``(t, u, form, x, y)`` for :meth:`crosses`, and the most cells one holds.

        Owner: this reader; it reads only the layout's fixed index columns and tables, so
        nothing invalidates it while the reader lives.
        """
        if self._crosses_plan is None:
            terms = self._flat_terms()
            sizes = [_table_rows(term) for _, term in terms]
            widths = [term.width for _, term in terms]
            one_hot = [term.one_hot for _, term in terms]
            dense = [term.dense for _, term in terms]
            pairs, largest = [], 0
            for t in range(len(terms)):
                for u in range(t, len(terms)):
                    if self._same_codes(terms, sizes, t, u):
                        form, x, y, cells = CROSS_DIAGONAL, t, u, sizes[t]
                        if dense[t]:
                            cells = min(cells, CROSS_BLOCK_ROWS) * widths[t]
                    elif dense[t] or dense[u]:
                        form, (x, y) = CROSS_ACCUMULATE, (t, u) if dense[u] else (u, t)
                        cells = sizes[x] * widths[y]
                    elif sizes[t] * sizes[u] <= self.n or (one_hot[t] and one_hot[u]):
                        form, x, y, cells = CROSS_TABLE, t, u, sizes[t] * sizes[u]
                    else:
                        supports = [s for s in (u, t) if not one_hot[s]]
                        y = min(supports, key=lambda s: widths[s])
                        x = t + u - y
                        form, cells = CROSS_ACCUMULATE, sizes[x] * widths[y]
                    largest = max(largest, cells)
                    pairs.append((t, u, form, x, y))
            self._crosses_plan = (pairs, largest)
        return self._crosses_plan

    def _row_partitions(self) -> list[_Partition]:
        """Each term's :class:`_Partition` of the rows, terms on one partition sharing a class.

        Owner: this reader; it reads only the layout's fixed index columns, so nothing
        invalidates it while the reader lives.
        """
        if self._partitions is None:
            codes = self._index()
            partitions: list[_Partition] = []
            for t, (_, term) in enumerate(self._flat_terms()):
                if term.dense:
                    partitions.append(_Partition(-1, np.zeros(0, np.int64), np.zeros(0, np.int64)))
                    continue
                rank, order = _first_appearance(codes[t], _table_rows(term))
                klass = -1 if len(order) <= 1 else t
                for s in range(t if klass >= 0 else 0):
                    held = partitions[s]
                    if (
                        held.klass == s
                        and len(held.order) == len(order)
                        and _same_partition(codes[s], held.rank, codes[t], rank)
                    ):
                        klass = s
                        break
                partitions.append(_Partition(klass, rank, order))
            self._partitions = partitions
        return self._partitions

    def _cross_keys(self) -> list[tuple[int, tuple[int, ...] | None, bool]]:
        """Each of :meth:`crosses`' pairs' group: its channel, its columns' row-partition classes
        (``-1``, a column every row reads alike, left out; None, a dense term's, whose rows are
        each its own class) and whether it accumulates."""
        terms = self._flat_terms()
        partitions = self._row_partitions()
        channels = {pair: index for index, pair in enumerate(packed_pairs(len(self._terms)))}
        return [
            (
                channels[(terms[t][0], terms[u][0])],
                None
                if terms[y][1].dense
                else tuple(sorted({partitions[s].klass for s in (x, y)} - {-1})),
                form == CROSS_ACCUMULATE,
            )
            for t, u, form, x, y in self._cross_pairs()[0]
        ]

    def _cross_plan_bound(self) -> tuple[int, int]:
        """Upper bounds on the bytes :meth:`_cross_groups` and its packing keep, and on the cells
        of an accumulating group's table, known before either is formed.

        An accumulating partition keeps each row's cell (int32) and an accumulating pair its
        two codes at each cell (int32; a partition has at most a cell a row), another member
        of a diagonal or table group a cell map (int64 a lead cell), each twice (the plan and
        its packing), beside the packed tables, the jobs' descriptor rows (``_cross_job``'s
        ``heads``, ``bounds`` and ``members``, at most a head, two bounds and a member a pair) and
        the partitions' ranks. Owner: this reader; it reads only the layout's fixed index
        columns and tables.
        """
        if self._cross_bound is not None:
            return self._cross_bound
        terms = self._flat_terms()
        pairs, _ = self._cross_pairs()
        partitions = self._row_partitions()
        sizes = [_table_rows(term) for _, term in terms]
        leads: dict[tuple, int] = {}
        partitioned: set[tuple[int, ...]] = set()
        plan = largest = 0
        for pair, key in zip(pairs, self._cross_keys(), strict=True):
            _channel, classes, accumulates = key
            if classes is None:
                continue
            if accumulates:
                cells = min(self.n, math.prod(len(partitions[c].order) for c in classes))
                if classes not in partitioned:
                    partitioned.add(classes)
                    plan += 4 * self.n
                plan += 8 * cells
                largest = max(largest, cells)
            elif key in leads:
                plan += 8 * leads[key]
            else:
                leads[key] = _table_cells(pair, sizes)
        tables = sum(8 * term.table.size for _, term in terms if not term.one_hot)
        self._cross_bound = (
            2 * plan
            + tables
            + 8 * (9 + 16 + 2) * len(pairs)
            + 16 * sum(len(p.rank) for p in partitions),
            largest,
        )
        return self._cross_bound

    def _cross_groups(self) -> tuple[list[_CrossGroup], int]:
        """:meth:`crosses`' pairs grouped by the row sums they read, and the most cells one holds.

        Pairs of one channel whose columns partition the rows alike (one a relabelling of the
        other, or beside a column every row reads alike) sum the same rows into each cell. A
        diagonal or table group's first pair leads; each member reads its table through
        ``cell_map`` (the member's cell of each lead cell, ``-1`` unread; None: as it is), bit
        for bit the table it would form. Accumulating pairs share their partition's cell sums
        (:meth:`_partition_cells`), each with its codes ``(x, y)`` at every cell. A dense
        term's pair is a group of its own, on the rows themselves. Owner: this reader; it
        reads only the layout's fixed index columns.
        """
        if self._cross_groups_plan is None:
            pairs, _ = self._cross_pairs()
            terms = self._flat_terms()
            partitions = self._row_partitions()
            sizes = [_table_rows(term) for _, term in terms]
            groups: list[_CrossGroup] = []
            leads: dict[tuple, _CrossGroup] = {}
            cells: dict[tuple[int, ...], tuple[NDArray[np.int32], NDArray]] = {}
            table_cells = 0
            for index, ((_t, _u, form, x, y), key) in enumerate(
                zip(pairs, self._cross_keys(), strict=True)
            ):
                channel, classes, _accumulates = key
                group = leads.get(key)
                if classes is None:
                    groups.append(((channel, None, 0), [(index, None)]))
                elif form == CROSS_ACCUMULATE:
                    if classes not in cells:
                        cells[classes] = self._partition_cells(classes)
                    cell_of_row, labels = cells[classes]
                    if group is None:
                        leads[key] = group = ((channel, cell_of_row, len(labels)), [])
                        groups.append(group)
                        table_cells = max(table_cells, len(labels))
                    # A column every row reads alike has no class: its one code at every cell.
                    reads = tuple(
                        np.full(len(labels), partitions[s].order[0], dtype=np.int32)
                        if partitions[s].klass < 0
                        else partitions[s]
                        .order[labels[:, classes.index(partitions[s].klass)]]
                        .astype(np.int32)
                        for s in (x, y)
                    )
                    group[1].append((index, reads))
                elif group is None:
                    leads[key] = group = (index, [(index, None)])
                    groups.append(group)
                else:
                    lead = cast(int, group[0])
                    group[1].append((index, self._cell_map(pairs[lead], pairs[index], sizes)))
            self._cross_groups_plan = (groups, table_cells)
        return self._cross_groups_plan

    def _cell_map(
        self,
        lead: tuple[int, int, int, int, int],
        member: tuple[int, int, int, int, int],
        sizes: list[int],
    ) -> NDArray[np.int64] | None:
        """The member's cell of each of the lead's cells, ``-1`` where no row reads it.

        Both pairs partition the rows alike, so a lead cell's rows are one member cell's.
        None where the member's cells are the lead's: the same columns in the same places.
        """
        codes = self._index()
        lead_x, lead_y, lead_rows = _cell_columns(lead, sizes)
        member_x, member_y, member_rows = _cell_columns(member, sizes)
        if (lead_x, lead_y, lead_rows) == (member_x, member_y, member_rows):
            return None
        cells = _table_cells(lead, sizes)
        cell_map = _row_cell_map(
            codes[lead_x], codes[lead_y], lead_rows,
            codes[member_x], codes[member_y], member_rows, cells,
        )  # fmt: skip
        read = cell_map >= 0
        if _table_cells(member, sizes) == cells and np.array_equal(
            cell_map[read], np.flatnonzero(read)
        ):
            return None
        return cell_map

    def _partition_cells(self, classes: tuple[int, ...]) -> tuple[NDArray[np.int32], NDArray]:
        """Each row's cell of the partition the classes' columns make together, and each cell's labels.

        Cells are numbered by first appearance; ``labels[cell, i]`` is the rank of first
        appearance (:class:`_Partition`) that class ``classes[i]``'s columns read there. With
        no class, every row is in one cell.
        """
        if not classes:
            return np.zeros(self.n, dtype=np.int32), np.zeros((1, 0), dtype=np.intp)
        codes = self._index()
        partitions = self._row_partitions()
        first = partitions[classes[0]]
        if len(classes) == 1:
            return first.rank[codes[classes[0]]].astype(np.int32), np.arange(len(first.order))[
                :, None
            ]
        second = partitions[classes[1]]
        return _joint_cells(
            codes[classes[0]], first.rank, len(first.order),
            codes[classes[1]], second.rank, len(second.order),
        )  # fmt: skip


# A pair's reading of its group's row sums: a cell map (None: the lead's own cells) for a
# diagonal or table pair, the codes ``(x, y)`` at each partition cell for an accumulating one.
_Reads = NDArray | tuple[NDArray, NDArray] | None
# ``(lead, [(pair, reads), ...])``; the lead is a pair, or an accumulating group's
# ``(channel, cell of each row, cells)``, with no cells where each row is its own.
_CrossGroup = tuple[int | tuple[int, NDArray | None, int], list[tuple[int, _Reads]]]


class _Partition(NamedTuple):
    """How a term's index column partitions the rows.

    ``rank[code]`` is the code's rank of first appearance (``-1``: no row reads it) and
    ``order[rank]`` the code; ``klass`` is the first term whose column partitions the rows
    alike, or ``-1`` where every row reads one code.
    """

    klass: int
    rank: NDArray[np.int64]
    order: NDArray[np.int64]


def _table_cells(pair: tuple[int, int, int, int, int], sizes: list[int]) -> int:
    """The cells of a diagonal or table pair's table of row sums."""
    _t, _u, form, x, y = pair
    return sizes[x] if form == CROSS_DIAGONAL else sizes[x] * sizes[y]


def _cell_columns(pair: tuple[int, int, int, int, int], sizes: list[int]) -> tuple[int, int, int]:
    """A diagonal or table pair's cell as ``x * rows + y``: its two terms and ``rows``
    (``rows`` 0: a diagonal table, whose cell is ``y`` alone)."""
    _t, _u, form, x, y = pair
    if form == CROSS_DIAGONAL:
        return y, y, 0
    return x, y, sizes[y]


def _run(job: Callable[[], None]) -> None:
    job()


def _cross_operand(term: _Term) -> tuple[NDArray[np.float64], int, int, bool]:
    """A term as the cross-product kernels read it: table, table rows, width, one-hot."""
    if term.table is None:
        return np.zeros((0, 0)), term.width + 1, term.width, True
    table = np.ascontiguousarray(term.table, dtype=np.float64)
    return table, table.shape[0], term.width, False


def _joined(parts: list) -> NDArray[np.float64]:
    return np.ascontiguousarray(np.concatenate(parts)) if parts else np.zeros(1)


def _diagonal_table(term_t: _Term, term_u: _Term, local: NDArray) -> NDArray[np.float64]:
    """``(T_t V T_u')[a, a]`` for every table row ``a``: what a pair reading the same rows reads.

    Two one-hot terms read ``V``'s diagonal, which ``local`` then is (zero at the base level,
    which reads a zero row).
    """
    if term_t.one_hot:
        return np.append(local, 0.0)
    return np.einsum("ij,ij->i", cast(NDArray, term_t.table) @ local, cast(NDArray, term_u.table))


def _shifted(columns: slice, block: slice) -> slice:
    """A term's columns of its predictor's block, in the coefficients of the whole layout."""
    return slice(block.start + columns.start, block.start + columns.stop)


def binned_rows(layout: StackedLayout) -> BinnedRows | None:
    """The layout's :class:`BinnedRows`, or None where it is not binned, or where the tables of
    a predictor's level curves, all their bins by all their columns, could pass a quarter of
    ``max_memory``."""
    cells = 0
    for state in layout.predictors:
        groups: tuple[Any, ...] = state.design.group_matrices
        curves = [group for group in groups if type(group) in _LEVELS]
        cells += sum(int(g.n_bins) for g in curves) * sum(int(g.shape[1]) for g in curves)
    if 8 * cells > resolve_max_memory() // 4 or not binned_layout(layout):
        return None
    return BinnedRows(layout)
