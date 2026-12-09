"""A binned layout's design rows, gathered from bin tables formed once per pass.

A binned layout's group rows are lookups (Wood, Li, Shaddick and Augustin 2017,
*JASA* 112:1199): row ``i`` of a support, tensor or spline-by-category level is
row ``k(i)`` of its table ``S = B R`` (a level reads a zero row off its rows), a
categorical or random effect reads the one-hot row of its code, and the
intercept reads ``[1]``; dense groups keep their values. :class:`BinnedRows`
forms each table once, so a pass gathers its row chunks from the tables instead
of re-forming ``B R`` for every chunk.

A pass that needs only products of the rows reads them without forming a row:
``X C`` is a sum of gathers from each term's ``T C``, and the leverage ``x_i' V
y_i`` is a sum of gathers from each term pair's ``T_t V_tu T_u'``, the scattered
form of GLAM's ``diag(X S X')`` (Currie, Durban and Eilers, *JRSS-B* 68:259, 2006,
eq. 2.7), so its cost per row does not depend on the number of columns.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple, cast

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
from superglm._group_matrix._group_matrix_range import _category_rows
from superglm._group_matrix._lookup_tables import (
    CROSS_ACCUMULATE,
    CROSS_DIAGONAL,
    CROSS_TABLE,
    _cross_group,
    _first_appearance,
    _gather_channels,
    _joint_cells,
    _row_cell_map,
    _same_partition,
    gather_jobs,
    gather_sums,
)
from superglm._parallel import pooled_for, resolve_max_memory
from superglm.distributional.layout import PredictorState, StackedLayout
from superglm.distributional.solver.packing import packed_pairs
from superglm.group_matrix import DesignMatrix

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
# The compiled kernel every leverage job and every cross job calls (``pooled_for``'s ``kernels``).
LEVERAGE_KERNELS = (_gather_channels,)
CROSS_KERNELS = (_cross_group,)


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
    """One group's rows (``group`` None: the intercept) on its predictor ``columns``.

    ``table`` holds the rows the codes read (``S = B R``, a level's with a zero
    row last); a one-hot term reads its code's column and keeps no table, a
    dense term reads its values.
    """

    columns: slice
    group: object
    table: NDArray | None


def _terms(state: PredictorState) -> tuple[_Term, ...]:
    """A predictor's intercept and groups, each on its columns of the predictor's block."""
    column = 0
    terms = []
    if state.intercept_index is not None:
        terms.append(_Term(slice(0, 1), None, np.ones((1, 1))))
        column = 1
    for group in state.design.group_matrices:
        width = group.shape[1]
        table = None
        if type(group) in (*_SUPPORTS, *_LEVELS):
            table = group.B_unique @ group.R_inv
            if type(group) in _LEVELS:
                table = np.vstack((table, np.zeros((1, width))))
        if width:
            terms.append(_Term(slice(column, column + width), group, table))
        column += width
    return tuple(terms)


def _codes(term: _Term, start: int, stop: int) -> NDArray[np.intp]:
    """The table rows (one-hot: columns) that rows ``[start, stop)`` read."""
    group = term.group
    if group is None:
        return np.zeros(stop - start, dtype=np.intp)
    if type(group) in _SUPPORTS:
        return group.bin_idx[start:stop]
    if type(group) in ONE_HOT_CODE_TYPES:
        return group.codes[start:stop]
    # A level's rows off its level read the table's last, zero row.
    codes = np.full(stop - start, group.n_bins, dtype=np.intp)
    located = _category_rows(group, start, stop)
    if located is None:
        sub = group.row_subset(np.arange(start, stop, dtype=np.intp))
        located = sub.row_idx, sub.bin_idx_level
    codes[located[0]] = located[1]
    return codes


def _table_codes(term: _Term, start: int, stop: int) -> NDArray[np.intp]:
    """The rows of the term's lookup table that rows ``[start, stop)`` read."""
    codes = _codes(term, start, stop)
    if type(term.group) in ONE_HOT_CODE_TYPES:
        return np.minimum(codes, term.columns.stop - term.columns.start)
    return codes


def _table_rows(term: _Term) -> int:
    """How many rows the term's lookup table has; a categorical's is its identity over a zero row."""
    if type(term.group) in ONE_HOT_CODE_TYPES:
        return term.columns.stop - term.columns.start + 1
    return term.table.shape[0]


def _table_times(term: _Term, values: NDArray) -> NDArray[np.float64]:
    """``T values`` for the term's lookup table; a categorical's forms no identity."""
    if type(term.group) in ONE_HOT_CODE_TYPES:
        # A categorical's base level reads its code past the last column: a zero row.
        return np.vstack((values, np.zeros((1, values.shape[1]))))
    return term.table @ values


class RowProducts:
    """``X_q[rows] @ coefficients`` as a call on a row slice, each term's product formed once."""

    __slots__ = ("_dense", "_gathers", "_width", "n")

    def __init__(self, terms: tuple[_Term, ...], coefficients: NDArray, n: int) -> None:
        self._gathers, self._dense = [], []
        for term in terms:
            local = coefficients[term.columns]
            if type(term.group) is DenseGroupMatrix:
                self._dense.append((term.group.M, local))
            else:
                self._gathers.append((term, _table_times(term, local)))
        self._width = coefficients.shape[1]
        self.n = n

    @property
    def gathered(self) -> bool:
        """Whether every term is a gather, so a row's product adds its own table rows alone and
        any span of rows holding it gives its bits; a dense term's product is a matrix product
        over the rows asked for."""
        return not self._dense

    def __call__(self, rows: slice) -> NDArray[np.float64]:
        start, stop, _ = rows.indices(self.n)
        out = np.zeros((stop - start, self._width), dtype=np.float64)
        for term, values in self._gathers:
            out += values[_table_codes(term, start, stop)]
        for matrix, local in self._dense:
            out += matrix[start:stop] @ local
        return out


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
            values = (
                term.group.M if type(term.group) is DenseGroupMatrix else term.table
                for term in terms
                if term.table is not None or type(term.group) is DenseGroupMatrix
            )
            if not all(np.all(np.isfinite(value)) for value in values):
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
            if type(term.group) is DenseGroupMatrix:
                out[:, term.columns] = term.group.M[start:stop]
            elif type(term.group) in ONE_HOT_CODE_TYPES:
                # A categorical's base level reads its code past the last column: a zero row.
                codes = _codes(term, start, stop)
                hit = np.flatnonzero(codes < term.columns.stop - term.columns.start)
                out[hit, term.columns.start + codes[hit]] = 1.0
            else:
                out[:, term.columns] = term.table[_codes(term, start, stop)]
        return out

    def row_products(self, q: int, coefficients: NDArray) -> RowProducts:
        """``X_q[rows] @ coefficients`` for ``coefficients`` of shape ``(P_q, m)``."""
        return RowProducts(self._terms[q], coefficients, self.n)

    def direction_rows(self, coefficients: NDArray, slices: tuple[slice, ...]) -> NDArray | None:
        """``X_q @ coefficients[slices[q]]`` for every predictor and row, as ``(K, n, m)``.

        Bitwise :meth:`row_products` over every row: one gather of the index per
        predictor (``gather_sums``), each entry adding the terms' ``T C`` in layout
        order from zero, in row blocks on the fit's crew. None for a dense term or an
        index past its budget, where the caller reads :meth:`row_products`.
        """
        terms = self._flat_terms()
        if any(type(term.group) is DenseGroupMatrix for _, term in terms) or not self._index_fits():
            return None
        codes = self._index()
        out = np.empty((len(self._terms), self.n, coefficients.shape[1]), dtype=np.float64)
        for q, block in enumerate(slices):
            local = coefficients[block]
            own = [t for t, (p, _) in enumerate(terms) if p == q]
            if not own:
                out[q] = 0.0
                continue
            parts = [_table_times(terms[t][1], local[terms[t][1].columns]) for t in own]
            offsets = np.cumsum([0] + [part.shape[0] for part in parts[:-1]], dtype=np.int64)
            values = np.ascontiguousarray(np.vstack(parts), dtype=np.float64)
            gather_sums(codes, np.array(own, dtype=np.int64), offsets, values, out[q])
        return out

    def _flat_terms(self) -> list[tuple[int, _Term]]:
        """Every predictor's terms in layout order, each with its predictor's index."""
        return [(q, term) for q, predictor in enumerate(self._terms) for term in predictor]

    def _index(self) -> NDArray[np.int32]:
        """Each term's table rows for every row, ``(T, n)`` int32: formed once per reader."""
        if self._codes is None:
            terms = self._flat_terms()
            codes = np.empty((len(terms), self.n), dtype=np.int32)
            for t, (_, term) in enumerate(terms):
                codes[t] = _table_codes(term, 0, self.n)
            self._codes = codes
        return self._codes

    def _index_fits(self) -> bool:
        """Whether :meth:`_index` fits a quarter of ``max_memory`` (as ``lookup_plan`` bounds its own)."""
        return 4 * len(self._flat_terms()) * self.n <= resolve_max_memory() // 4

    def _same_codes(self, terms, sizes, t: int, u: int) -> bool:
        """Whether terms ``t`` and ``u`` read the same table rows on every row, a term with itself."""
        if t == u:
            return True
        one_hot = tuple(type(terms[s][1].group) in ONE_HOT_CODE_TYPES for s in (t, u))
        if sizes[t] != sizes[u] or one_hot[0] != one_hot[1]:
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
        (2020)'s accumulation. A dense term, more than ``_LEVERAGE_MAX_CELLS`` cells, or
        cells and index past a quarter of ``max_memory`` (as ``lookup_plan`` bounds its
        own) return None, and the caller forms the rows.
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
        if any(type(term.group) is DenseGroupMatrix for _, term in terms) or not self._index_fits():
            return None
        sizes = [_table_rows(term) for _, term in terms]
        widths = [term.columns.stop - term.columns.start for _, term in terms]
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
            local = inverse[
                _shifted(term_t.columns, slices[q]), _shifted(term_u.columns, slices[r])
            ]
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
        out = np.zeros((self.n, len(channels)), dtype=np.float64)
        jobs = gather_jobs(
            self._index(),
            np.array(pairs, dtype=np.int64).reshape(-1, 5),
            tables,
            np.array(dots, dtype=np.int64).reshape(-1, 6),
            _joined(q_parts),
            _joined(a_parts),
            out,
        )
        return jobs, out

    def _leverage_pairs(self) -> tuple[list[tuple[int, int, str, int, int]], int]:
        """Each term pair's ``(t, u, form, x, y)`` for :meth:`leverages`, and the cells they hold.

        Owner: this reader; it reads only the layout's fixed index columns and tables, so
        nothing invalidates it while the reader lives.
        """
        if self._leverage_plan is None:
            terms = self._flat_terms()
            sizes = [_table_rows(term) for _, term in terms]
            widths = [term.columns.stop - term.columns.start for _, term in terms]
            one_hot = [type(term.group) in ONE_HOT_CODE_TYPES for _, term in terms]
            forms, cells = [], 0
            for t in range(len(terms)):
                for u in range(t, len(terms)):
                    if self._same_codes(terms, sizes, t, u):
                        form = "diagonal"
                    elif sizes[t] * sizes[u] <= self.n or one_hot[t] or one_hot[u]:
                        form = "table"
                    else:
                        form = "dot"
                    x, y = (t, u) if form != "dot" or widths[u] <= widths[t] else (u, t)
                    forms.append((t, u, form, x, y))
                    cells += {
                        "diagonal": sizes[t],
                        "table": sizes[t] * sizes[u],
                        "dot": (sizes[x] + sizes[y]) * widths[y],
                    }[form]
            self._leverage_plan = (forms, cells)
        return self._leverage_plan

    def crosses(self, weights: NDArray, slices: tuple[slice, ...], width: int) -> NDArray | None:
        """``X' diag(W_j) X`` for every set ``j`` of packed row weights, as ``(J, P, P)``.

        ``weights`` is ``(K(K+1)/2, n, J)`` C-order. Each term pair sweeps its index columns
        once for all ``J`` sets, Li and Wood (2020)'s tables with ``J`` entries a cell: the
        1-D table of a pair reading the same rows, a 2-D table while it has no more cells
        than rows or both sides are one-hot, else the narrower support's rows accumulated
        by the other side's (their Algorithms 1-3). Each pair is one compiled task on the
        fit's crew writing its own block, so the bits do not depend on the workers. None for
        a dense term, weights or tables outside the range the group route reads without its
        exact arithmetic (``_ssp_gram_needs_exact`` on the weights, tables and the factors
        ``B``, ``R`` the tables round), or index or scratch past a quarter of ``max_memory``.
        """
        section = self.cross_jobs(weights, slices, width)
        if section is None:
            return None
        jobs, out, job_bytes = section
        pooled_for(_run, jobs, job_bytes, kernels=CROSS_KERNELS)
        return 0.5 * (out + np.transpose(out, (0, 2, 1)))

    def cross_jobs(
        self, weights: NDArray, slices: tuple[slice, ...], width: int
    ) -> tuple[list[Callable[[], None]], NDArray, int] | None:
        """:meth:`crosses` as one job per term pair, the array they fill and a job's scratch bytes.

        None where :meth:`crosses` declines. The array holds each pair's block and its
        mirror, not yet symmetrised; the caller runs the jobs on the fit's crew.
        """
        terms = self._flat_terms()
        if any(type(term.group) is DenseGroupMatrix for _, term in terms) or not self._index_fits():
            return None
        n_sets = weights.shape[2]
        if self._tables_need_exact() or _ssp_gram_needs_exact(weights.reshape(-1, n_sets)):
            return None
        # A group's job holds its table and one member's relabelled copy or sums at a time. The
        # index, the plan this reader keeps and the pairs' own tables (which bound the cell maps
        # grouping forms) are charged before the plan is formed.
        _pairs, cells = self._cross_pairs()
        plan_bytes, plan_cells = self._cross_plan_bound()
        kept = 4 * len(terms) * self.n + plan_bytes
        if kept + 16 * max(cells, plan_cells) * n_sets > resolve_max_memory() // 4:
            return None
        cells = max(cells, self._cross_groups()[1])
        codes = self._index()
        heads, members, cell_codes, cell_maps, tables, meta = self._cross_packing(slices)
        out = np.zeros((n_sets, width, width), dtype=np.float64)
        jobs = [
            partial(
                _cross_group, head, rows, codes, cell_codes, cell_maps, tables, meta, weights, out
            )
            for head, rows in zip(heads, members, strict=True)
        ]
        return jobs, out, 16 * cells * n_sets

    def _cross_packing(self, slices: tuple[slice, ...]) -> tuple:
        """:meth:`_cross_groups` packed for :func:`_cross_group`: per group its ``head`` and
        member rows, and the cell codes, cell maps, tables and table rows they index.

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
                head = (form, x, 0, y, 0, 0, sizes[y], channel, own)
            else:
                channel, cell_of_row, partition_cells = lead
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
        # One array each for the heads and the member rows, sliced per group.
        head_rows = np.array(heads, dtype=np.int64).reshape(-1, 9)
        member_rows = np.array([row for rows in members for row in rows], dtype=np.int64)
        bounds = np.cumsum([0] + [len(rows) for rows in members])
        packed = (
            list(head_rows),
            [member_rows.reshape(-1, 16)[a:b] for a, b in itertools.pairwise(bounds)],
            np.ascontiguousarray(np.concatenate(code_parts), dtype=np.int32)
            if code_parts
            else np.zeros(0, dtype=np.int32),
            np.concatenate(map_parts).astype(np.int64) if map_parts else np.zeros(0, np.int64),
            _joined(table_parts),
            meta,
        )
        self._cross_packed = (slices, packed)
        return packed

    def _tables_need_exact(self) -> bool:
        """Whether a table, or a factor ``B``, ``R`` it rounds, is outside the range the group
        route reads without its exact arithmetic (``_ssp_gram_needs_exact``).

        The tables are rounded products: the range is read on the factors they come from, as
        the group route reads it. Owner: this reader; the factors are the layout's fixed bases.
        """
        if self._exact_tables is None:
            operands = []
            for _, term in self._flat_terms():
                if term.group is not None and term.table is not None:
                    operands += [term.table, term.group.B_unique, term.group.R_inv]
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
            widths = [term.columns.stop - term.columns.start for _, term in terms]
            one_hot = [type(term.group) in ONE_HOT_CODE_TYPES for _, term in terms]
            pairs, largest = [], 0
            for t in range(len(terms)):
                for u in range(t, len(terms)):
                    if self._same_codes(terms, sizes, t, u):
                        form, x, y, cells = CROSS_DIAGONAL, t, u, sizes[t]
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

    def _cross_keys(self) -> list[tuple[int, tuple[int, ...], bool]]:
        """Each of :meth:`crosses`' pairs' group: its channel, its columns' row-partition classes
        (``-1``, a column every row reads alike, left out) and whether it accumulates."""
        terms = self._flat_terms()
        partitions = self._row_partitions()
        channels = {pair: index for index, pair in enumerate(packed_pairs(len(self._terms)))}
        return [
            (
                channels[(terms[t][0], terms[u][0])],
                tuple(sorted({partitions[s].klass for s in (x, y)} - {-1})),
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
        its packing), beside the packed tables, the groups' descriptor rows (``_cross_group``'s
        ``head`` and ``members``, at most one each a pair) and the partitions' ranks. Owner:
        this reader; it reads only the layout's fixed index columns and tables.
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
        tables = sum(
            8 * term.table.size
            for _, term in terms
            if type(term.group) not in ONE_HOT_CODE_TYPES and term.table is not None
        )
        self._cross_bound = (
            2 * plan + tables + 8 * (9 + 16) * len(pairs) + 16 * sum(sizes),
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
        (:meth:`_partition_cells`), each with its codes ``(x, y)`` at every cell. Owner: this
        reader; it reads only the layout's fixed index columns.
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
                if form == CROSS_ACCUMULATE:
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
        appearance (:class:`_Partition`) that class ``classes[i]``'s columns read there.
        """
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
# ``(channel, cell of each row, cells)``.
_CrossGroup = tuple[int | tuple[int, NDArray, int], list[tuple[int, _Reads]]]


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
    width = term.columns.stop - term.columns.start
    if type(term.group) in ONE_HOT_CODE_TYPES:
        return np.zeros((0, 0)), width + 1, width, True
    table = np.ascontiguousarray(term.table, dtype=np.float64)
    return table, table.shape[0], width, False


def _joined(parts: list) -> NDArray[np.float64]:
    return np.ascontiguousarray(np.concatenate(parts)) if parts else np.zeros(1)


def _diagonal_table(term_t: _Term, term_u: _Term, local: NDArray) -> NDArray[np.float64]:
    """``(T_t V T_u')[a, a]`` for every table row ``a``: what a pair reading the same rows reads.

    Two one-hot terms read ``V``'s diagonal (zero at the base level, which reads a zero row).
    """
    if type(term_t.group) in ONE_HOT_CODE_TYPES:
        return np.append(np.diagonal(local), 0.0)
    return np.einsum("ij,ij->i", cast(NDArray, term_t.table) @ local, cast(NDArray, term_u.table))


def _shifted(columns: slice, block: slice) -> slice:
    """A term's columns of its predictor's block, in the coefficients of the whole layout."""
    return slice(block.start + columns.start, block.start + columns.stop)


def binned_rows(layout: StackedLayout) -> BinnedRows | None:
    """The layout's :class:`BinnedRows`, or None where it is not binned."""
    return BinnedRows(layout) if binned_layout(layout) else None
