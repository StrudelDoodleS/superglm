"""Row passes of a design of lookups through per-term-pair tables: Grams, leverages, ``X_c' v``.

A *lookup* group's row ``r`` is row ``k_t(r)`` of a small table ``A_t``: a
categorical's identity, a binned or support-compressed spline's ``B_unique
R_inv``, a tensor's occupied cells, a spline-by-category level.  When every
group of a design is a lookup or a dense column (``DenseGroupMatrix``), each
row pass reduces to sweeps over the term index columns:

- **Gram** ``X_c' W X_c`` (Li & Wood, *Stat. Comput.* 30:19, 2020, Algorithm
  1): per term pair the weighted 2-D histogram ``T_tu[k_t, k_u] = sum W_r``,
  then ``A_t' T_tu A_u`` in coefficient space; a pair whose histogram would be
  too large is *accumulated* (their Algorithms 2/3), ``M[k_t] += W_r
  A_u[k_u(r)]`` over the nonzero window of ``A_u``'s row, then ``A_t' M``.
- **Leverages** ``h_r = x_r' V x_r``: ``G_tu = A_t V_tu A_u'`` gathered per row
  (the scattered-row form of GLAM's ``diag(X S X')``, Currie, Durban & Eilers,
  *JRSS-B* 68:259, 2006, eq. 2.7), or ``Q_tu = A_t V_tu`` dotted with the window.
- ``X_c' v``: one 1-D histogram per term.

Consecutive spline-by-category levels with disjoint rows merge into one term
(their table stacks the levels' rows; a row outside every level reads a zero
row).  NEON: Rows that several levels share whole, as blank rows do, are one more stretch of that
table, which reads all of those levels (``_level_partition.SharedRows``).
The structural plan (:func:`lookup_plan`) depends on the design and the
effective memory budget (``resolve_max_memory``); it is held in the design's
``_structured_layout_cache`` (owner: the ``DesignMatrix``; lifetime: one fit,
released by :func:`release_lookup_plan`; invalidated when the memory budget
changes or, checked by identity, when any group matrix, its basis, transform
or index array, or a dense group's values are replaced).  Weights, centre and
inverse enter per call.

**Centring.**  Rows are the profiled-intercept rows ``x_r = (raw_r - c) -
c_lo``.  The Gram centres every table before its product (``A_t - c_t``; a
zero row centres to ``-c_t``); an accumulated pair reads a raw window of a term
with a zero row, since its row side is centred about the weighted mean
(``A_t' m_t = 0``).  The leverage reads such a term raw with its centre ``z`` as
constants, as the support route does (``reml/_leverage_rows.py``), or, read
centred, centres that table as well, so that ``z = 0`` in the leverage's bound
below (the NCV engine's single rows, ``ncv/rows.py``).  Dense
columns are centred about the pair used everywhere: the Gram about the rounded
anchor with Bjorck's two-pass correction (``centered_system.two_pass_centred_gram``),
the leverage and ``X_c' v`` as ``(x - c) - c_lo``.

**Error** (``u = 2**-53``, ``gamma_k = k u / (1 - k u)``, Higham 2002, secs.
3.1, 3.5, Lemma 3.3; ``|.|`` entrywise).
- Gram: a histogram cell sums nonnegative weights, within ``gamma_n``
  relatively, and ``A_t' T A_u`` adds ``gamma_(m_t + m_u)``; an entry is within
  ``gamma_(n + 2m + 2) sum_r W_r (|x_r| + |c|)(|x_r| + |c|)'`` (``m`` the
  largest table, ``c`` the centre, on every lookup column).  A whole support's
  table is anchored before ``R`` applies, ``(B - B[a]) R`` with the shared row
  ``B[a] R`` kept apart (``_anchor_center_support``), so a common component of
  ``B`` that ``R`` cancels never enters a product; a categorical's rows are
  indicators.  The leverage and ``X_c' v`` read a whole support as ``raw - (c -
  B[a] R)``, which differs from the Gram's shift by up to ``u |c|`` (a design
  whose offset dwarfs its rows past ``_SEPARATION_LIMIT`` is declined).  A
  spline-by-category level is projected unanchored, so a level whose ``B``
  carries a common component that ``R`` cancels keeps a ``u C |R|`` error
  (rounding level for B-spline levels, ``|B| <= 1``).
- Leverage: with ``eta_r = (|a_r| + |z| + |d_r|)' |V| (|a_r| + |z| + |d_r|)``
  (``a_r`` the table rows read, ``d_r`` the centred dense values), ``|h_r(computed)
  - h_r| <= gamma_K eta_r`` with ``K = 3p + S + 2`` and ``S <= 1 + T + P + n_d (T
  + n_d + 3)`` the terms summed in a row.
- ``X_c' v``: compensated (Neumaier) sums per bin (Higham 2002, sec. 4.3),
  within ``2u |s| + O(n u^2) sum |terms|``, then ``gamma_(m+1)`` in coefficient
  space.

**Determinism.**  Every Gram table is filled by one owner, in row order; a
leverage row is summed in one fixed order inside a fixed row block.  Results
are bitwise identical for any worker count.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np
import numpy.random
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray

from ._kept_tables import release_kept_tables
from ._level_partition import SharedRows, level_tail

# Fixed row blocks of the leverage gather: the partition never depends on the worker count.
_BLOCK_ROWS = 8192
# Row blocks of the SuperLSS passes' gathers (``gather_jobs``, ``RowProducts``,
# ``cross_weights``), one item each on the fit's crew: a row is written by one block alone,
# in a fixed order, so the bits depend on neither the partition nor the workers.
_GATHER_ROWS = 2048
# A pair histogram larger than this many cells is accumulated instead.
_CELL_CAP = 1 << 22
# Declines (to the chunked route) where float64 cannot keep what the tables
# keep apart: a quantity rounded at ``u`` times a magnitude this many times
# the one it must resolve has lost more than ``sqrt(u)`` of it.
_SEPARATION_LIMIT = 2.0**26
# Relative cost of one coefficient-space multiply-add (BLAS, in cache) against
# one random row access (prototype measurement, solver-scaling report sec. 7).
_P_SPACE_WEIGHT = 0.1
_CACHE_KEY = "lookup_tables"
# Tests only: every pair read through a full table ("table") or accumulated
# ("accumulate") instead of the cost model's choice.
_FORCE_PAIR_FORM: str | None = None
# The Gram takes the tables from this many rows: below it a Gram pass is
# milliseconds on every route, and the established rungs keep small fits.
_MIN_TABLE_GRAM_ROWS = 20_000
# ...and only while the design has at least this many columns per row sweep of
# the tables (one per term, term pair, term and dense block, and dense pair).
# The tables cost a sweep each, the chunked rungs about one pass per column;
# below the crossover the rungs win for a main-effects design, the tables for a
# spline-by-factor pair.
_TABLE_GRAM_COLUMNS_PER_SWEEP = 6

_gram_override: ContextVar[bool | None] = ContextVar("superglm_table_gram", default=None)
_plan_budget: ContextVar[int | None] = ContextVar("superglm_lookup_plan_budget", default=None)


@contextmanager
def table_gram_config(enabled: bool | None) -> Iterator[None]:
    """Hidden override for tests and measurement: force the table Gram on or off (``None``: the rule)."""
    token = _gram_override.set(enabled)
    try:
        yield
    finally:
        _gram_override.reset(token)


@dataclass(frozen=True)
class _Term:
    """One lookup term: rows ``raw[codes]`` on ``columns``; ``raw_read`` when it has a zero row."""

    columns: NDArray  # (p_t,) global coefficient columns
    raw: NDArray  # (m_t, p_t) float64, uncentred
    raw_read: bool  # a categorical or a spline-by-category run: read raw, centre as a constant
    lo: NDArray  # (m_t,) int32 window start the kernels read (raw rows if raw_read, else 0)
    hi: NDArray  # (m_t,) int32 window stop (raw rows if raw_read, else p_t)
    offset: NDArray  # (p_t,) the rows' common part: a design row is raw[k] + offset
    identity: bool = False  # a categorical: raw is the identity over a zero row
    cells: bool = False  # NEON: raw + offset is that, over the rows of blanks that read many cells


@dataclass
class _LevelRun:
    """An open spline-by-category run: disjoint levels stacked into one term."""

    codes: NDArray  # (n,) int32 stacked-table row per observation, -1 outside the run
    tables: list[NDArray] = field(default_factory=list)
    columns: list[NDArray] = field(default_factory=list)
    next: int = 0  # first stacked-table row of the next level
    # NEON: The rows that levels share, and each level's table for them.
    shared: SharedRows | None = None
    tails: list[NDArray] = field(default_factory=list)


@dataclass(frozen=True)
class LookupPlan:
    """The design-only part of the table passes (owner: the design's layout cache)."""

    n: int
    p: int
    terms: tuple
    codes: NDArray  # (T, n) int32, one contiguous index column per term
    dense: tuple  # (column, width, values) per DenseGroupMatrix
    dense_columns: NDArray  # (n_d,) intp
    tab_pairs: NDArray  # (P1, 2) term indices of pairs read through a full table
    acc_pairs: NDArray  # (P2, 2) (row term, window term) of accumulated pairs

    @property
    def n_pairs(self) -> int:
        return int(self.tab_pairs.shape[0] + self.acc_pairs.shape[0])

    @property
    def n_sweeps(self) -> int:
        """Row sweeps of one table Gram: margins, pairs, term-by-dense blocks, dense pairs."""
        t, d = len(self.terms), len(self.dense)
        return t + self.n_pairs + t * d + d * (d + 1) // 2


def _lookup_parts(gm):
    """``(values, transform, codes, level)`` for a lookup group, else ``None``."""
    from superglm._group_matrix._group_matrix_core import ONE_HOT_CODE_TYPES
    from superglm.group_matrix import (
        DiscretizedSCOPGroupMatrix,
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
    )

    if isinstance(gm, DiscretizedSplineCategoricalGroupMatrix):
        return gm.B_unique, gm.R_inv, None, (gm.row_idx, gm.bin_idx_level)
    if isinstance(gm, DiscretizedSSPGroupMatrix):
        return gm.B_unique, gm.R_inv, gm.bin_idx, None
    if isinstance(gm, DiscretizedSCOPGroupMatrix):
        return gm.B_scop_unique, None, gm.bin_idx, None
    if type(gm) in ONE_HOT_CODE_TYPES:
        return None, None, gm.codes, None
    return None


def _windows(table: NDArray) -> tuple[NDArray, NDArray]:
    """Each table row's nonzero column span ``[lo, hi)``."""
    nonzero = table != 0.0
    any_ = nonzero.any(axis=1)
    lo = np.where(any_, nonzero.argmax(axis=1), 0)
    hi = np.where(any_, table.shape[1] - nonzero[:, ::-1].argmax(axis=1), 0)
    return lo.astype(np.int32), hi.astype(np.int32)


def _owners(dm) -> tuple:
    """Every object the plan reads, compared by identity: the group tuple, each group matrix
    and each array it reads (a dense group's ``M``; a level's rows and codes, flattened)."""
    from superglm.group_matrix import DenseGroupMatrix

    owners: list = [dm.group_matrices]
    for gm in dm.group_matrices:
        owners.append(gm)
        parts = (gm.M,) if type(gm) is DenseGroupMatrix else _lookup_parts(gm) or ()
        for part in parts:
            if isinstance(part, tuple):
                owners.extend(part)
            elif part is not None:
                owners.append(part)
    return tuple(owners)


def lookup_plan(dm) -> LookupPlan | None:
    """The design's table plan, built once and held in its layout cache; ``None`` if it has none.

    ``None`` (the callers' other routes) when a group is neither a lookup nor a
    ``DenseGroupMatrix``, when no group is a lookup, when a table does not
    read as float64, when a support's product ``B R`` is not finite, or
    when the index and tables would not fit a quarter of ``max_memory``.  A
    zero-width group (an empty categorical) reads no column and is no term.
    """
    from superglm._parallel import resolve_max_memory
    from superglm.group_matrix import DesignMatrix

    if type(dm) is not DesignMatrix:
        return None
    max_memory = resolve_max_memory()
    cache = dm._structured_layout_cache
    entry = cache.get(_CACHE_KEY)
    if entry is not None:
        owners, cached_budget, plan = entry
        if cached_budget == max_memory:
            current = _owners(dm)
            if len(owners) == len(current) and all(a is b for a, b in zip(owners, current)):
                return plan
    token = _plan_budget.set(max_memory)
    try:
        plan = _build_plan(dm)
    finally:
        _plan_budget.reset(token)
    cache[_CACHE_KEY] = (_owners(dm), max_memory, plan)
    return plan


def release_lookup_plan(layout_cache: dict | None) -> None:
    """Drop the design's plan, and its kept joint tables, once a fit has published its state.

    The plan (an ``(T, n)`` index and the raw tables, about ``4 T n`` bytes)
    serves the fit's repeated passes; a later pass on the design rebuilds it.
    """
    if layout_cache is not None:
        layout_cache.pop(_CACHE_KEY, None)
        release_kept_tables(layout_cache)


def table_gram_plan(dm) -> LookupPlan | None:
    """The plan when the centred Gram should come from the tables, else ``None``.

    The exact path's designs only: every lookup group a categorical or a
    lossless support (``is_lossless_support``).  A binned design (the
    discrete path) keeps its own tensor routes, which were measured there.
    A design with fewer than ``_TABLE_GRAM_COLUMNS_PER_SWEEP`` columns per row
    sweep (:meth:`LookupPlan.n_sweeps`) keeps the chunked rungs, cheaper there,
    and builds no plan where the group types settle that (:func:`_sweep_bounds`).
    """
    from superglm.group_matrix import CategoricalGroupMatrix, DenseGroupMatrix

    enabled = _gram_override.get()
    if enabled is False or (enabled is None and dm.n < _MIN_TABLE_GRAM_ROWS):
        return None
    if enabled is None and not all(
        type(gm) in (CategoricalGroupMatrix, DenseGroupMatrix)
        or getattr(gm, "is_lossless_support", False)
        for gm in getattr(dm, "group_matrices", ())
    ):
        return None
    if enabled is None:
        # Decided from the groups before any index is allocated where the
        # bounds settle it; only a design between them builds the plan to count.
        fewest, most = _sweep_bounds(dm)
        if dm.p < _TABLE_GRAM_COLUMNS_PER_SWEEP * fewest:
            return None
        if dm.p < _TABLE_GRAM_COLUMNS_PER_SWEEP * most:
            plan = lookup_plan(dm)
            if plan is None or dm.p < _TABLE_GRAM_COLUMNS_PER_SWEEP * plan.n_sweeps:
                return None
            return plan
    return lookup_plan(dm)


def _sweeps(terms: int, dense: int) -> int:
    """:attr:`LookupPlan.n_sweeps` for ``terms`` terms (every pair one sweep) and ``dense`` blocks."""
    return terms + terms * (terms - 1) // 2 + terms * dense + dense * (dense + 1) // 2


def _sweep_bounds(dm) -> tuple[int, int]:
    """Bounds on the plan's row sweeps from the group types alone.

    Spline-by-category levels merge into runs (:func:`_build_plan`): at least
    one run per stretch of consecutive levels, at most one per level.
    """
    from superglm.group_matrix import DenseGroupMatrix, DiscretizedSplineCategoricalGroupMatrix

    lookups = runs = levels = dense = 0
    in_run = False
    for gm in dm.group_matrices:
        if not gm.shape[1]:
            continue
        if isinstance(gm, DiscretizedSplineCategoricalGroupMatrix):
            levels += 1
            runs += not in_run
            in_run = True
            continue
        in_run = False
        if type(gm) is DenseGroupMatrix:
            dense += 1
        else:
            lookups += 1
    return _sweeps(lookups + runs, dense), _sweeps(lookups + levels, dense)


def _leads_with_cells(raw: NDArray, transform: NDArray) -> bool:
    """NEON: Whether a support is the cells of two factors, a zero row, then several blanks' rows.

    NEON: A factor alone has one blank row at most, and too few columns to gain.
    """
    rows, width = raw.shape
    each = np.eye(width + 1, width)
    return rows > width + 2 and all(
        map(np.array_equal, (raw[: width + 1], transform), (each, each[:-1]))
    )


def _build_plan(dm) -> LookupPlan | None:
    from superglm._group_matrix._group_matrix_centered import _reads_as_float64
    from superglm._parallel import resolve_max_memory
    from superglm.group_matrix import DenseGroupMatrix

    snapshotted = _plan_budget.get()
    effective_budget = resolve_max_memory() if snapshotted is None else snapshotted

    # A zero-width group reads nothing: no term, no table, no window.
    groups = [gm for gm in dm.group_matrices if gm.shape[1]]
    parts = []
    for gm in groups:
        if type(gm) is DenseGroupMatrix:
            parts.append(None)
            continue
        found = _lookup_parts(gm)
        if found is None:
            return None
        if any(
            operand is not None and not _reads_as_float64(np.asarray(operand).dtype)
            for operand in found[:2]
        ):
            return None
        parts.append(found)
    if all(part is None for part in parts):
        return None
    n = dm.n
    table_rows = sum(
        (np.asarray(part[0]).shape[0] if part[0] is not None else gm.shape[1]) + 1
        for part, gm in zip(parts, groups, strict=True)
        if part is not None
    )
    if 4 * n * len(parts) + 8 * table_rows * dm.p > effective_budget // 4:
        return None

    terms: list[_Term] = []
    term_codes: list[NDArray] = []
    dense: list[tuple[int, int, NDArray]] = []
    run: _LevelRun | None = None

    def add_term(
        columns: NDArray,
        raw: NDArray,
        raw_read: bool,
        offset: NDArray | None = None,
        identity: bool = False,
        cells: bool = False,
    ) -> None:
        if raw_read:
            lo, hi = _windows(raw)
        else:
            lo = np.zeros(raw.shape[0], dtype=np.int32)
            hi = np.full(raw.shape[0], raw.shape[1], dtype=np.int32)
        if offset is None:
            offset = np.zeros(raw.shape[1], dtype=np.float64)
        raw = np.ascontiguousarray(raw)
        terms.append(_Term(columns, raw, raw_read, lo, hi, offset, identity, cells))

    def close_run() -> None:
        nonlocal run
        if run is None:
            return
        tables, codes = run.tables, run.codes
        if run.shared is not None:
            # NEON: Below the levels, one row of all of them for each code of the shared rows.
            codes[run.shared.rows] = run.next + run.shared.codes
        m = max(map(len, run.tails))
        stacked = np.zeros(
            (sum(t.shape[0] for t in tables) + m + 1, sum(t.shape[1] for t in tables)),
            dtype=np.float64,
        )
        r = c = 0
        for table, tail in zip(tables, run.tails, strict=True):
            stacked[r : r + table.shape[0], c : c + table.shape[1]] = table
            stacked[run.next : run.next + len(tail), c : c + table.shape[1]] = tail
            r += table.shape[0]
            c += table.shape[1]
        codes[codes < 0] = stacked.shape[0] - 1
        add_term(np.concatenate(run.columns), stacked, True)
        term_codes.append(codes)
        run = None

    column = 0
    for gm, part in zip(groups, parts, strict=True):
        width = int(gm.shape[1])
        columns = np.arange(column, column + width, dtype=np.intp)
        column += width
        if part is None:
            close_run()
            dense.append((int(columns[0]), width, gm.M))
            continue
        values, transform, codes, level = part
        offset, cells = None, False
        if values is None:  # categorical: the identity, its base level the zero row
            raw = np.vstack((np.eye(width, dtype=np.float64), np.zeros((1, width))))
        else:
            raw = np.asarray(values, dtype=np.float64)
            if transform is not None and level is None:
                # Anchored before projecting (``_anchor_center_support``): a common component of
                # ``B`` that ``R`` cancels never enters a product; ``B[a] R`` is the shared row.
                transform = np.asarray(transform, dtype=np.float64)
                anchor = raw[int(np.argmax(np.bincount(codes, minlength=raw.shape[0])))]
                cells = _leads_with_cells(raw, transform)
                offset = anchor if cells else anchor @ transform
                raw = raw - anchor if cells else (raw - anchor) @ transform
            elif transform is not None:
                raw = raw @ np.asarray(transform, dtype=np.float64)
            if not (np.all(np.isfinite(raw)) and (offset is None or np.all(np.isfinite(offset)))):
                return None
            if offset is not None and np.any(
                np.abs(offset) > _SEPARATION_LIMIT * np.abs(raw).max(axis=0, initial=0.0)
            ):
                # The leverage and ``X_c' v`` read a centre ``c = fl(offset +
                # shift)`` back as ``c - offset``, within ``u |offset|`` of the
                # Gram's shift; past the limit that erases the rows' scale.
                return None
        if level is not None:
            level_rows = np.asarray(level[0], dtype=np.intp)
            tail = level_tail(gm)
            taken = 0 if run is None else np.count_nonzero(run.codes[level_rows] >= 0)
            # NEON: A run has one set of rows that its levels share, and reads it by one coding.
            shared = tail and run is not None and run.shared
            alike = shared and shared.codes is tail.codes
            if taken > (len(tail.rows) if alike else 0) or (shared and not alike):
                close_run()  # rows shared with the open run: a new term
            open_run = run if run is not None else _LevelRun(np.full(n, -1, np.int32))
            run = open_run
            open_run.codes[level_rows] = open_run.next + np.asarray(level[1], dtype=np.int32)
            open_run.next += raw.shape[0]
            open_run.tables.append(raw)
            open_run.shared = tail or open_run.shared
            open_run.tails.append(raw[tail.at] if tail else raw[:0])
            open_run.columns.append(columns)
            continue
        close_run()
        add_term(columns, raw, values is None, offset, values is None, cells)
        term_codes.append(np.asarray(codes, dtype=np.int32))
    close_run()

    index = np.empty((len(terms), n), dtype=np.int32)
    for t, term_code in enumerate(term_codes):
        index[t] = term_code
    tab_pairs, acc_pairs = _choose_pairs(terms, index, max_memory=effective_budget)
    return LookupPlan(
        n=n,
        p=dm.p,
        terms=tuple(terms),
        codes=index,
        dense=tuple(dense),
        dense_columns=np.array(
            [start + j for start, width, _ in dense for j in range(width)], dtype=np.intp
        ),
        tab_pairs=tab_pairs,
        acc_pairs=acc_pairs,
    )


def _choose_pairs(
    terms: list[_Term] | tuple,
    codes: NDArray,
    centred: bool = False,
    *,
    max_memory: int | None = None,
) -> tuple[NDArray, NDArray]:
    """Per term pair, a full table or an accumulation (Li & Wood 2020's choice, as a cost model).

    A table costs one access a row plus ``m_t p_t p_u + m_t p_u m_u`` to form;
    an accumulation the window of the other term's row a row plus ``m_t p_t
    p_u``.  Tables are taken while their cells stay under ``_CELL_CAP`` each
    and a quarter of ``max_memory`` in all.  The choice moves cost only: both
    forms are inside the module's bounds.  ``centred`` prices a raw-read term's window at
    its table's whole width, as a centred read (:func:`_read_tables`) reads it.
    """
    from superglm._parallel import resolve_max_memory

    n = codes.shape[1]
    avg_window = []
    for t, term in enumerate(terms):
        if centred and term.raw_read:
            avg_window.append(float(term.raw.shape[1]))
            continue
        counts = np.bincount(codes[t], minlength=term.raw.shape[0]).astype(np.float64)
        avg_window.append(float(counts @ (term.hi - term.lo)) / max(n, 1))
    budget = (resolve_max_memory() if max_memory is None else max_memory) // 4
    tab, acc = [], []
    for a in range(len(terms)):
        for b in range(a + 1, len(terms)):
            (ma, pa), (mb, pb) = terms[a].raw.shape, terms[b].raw.shape
            cells = ma * mb
            build = min(ma * pa * pb + ma * pb * mb, mb * pb * pa + mb * pa * ma)
            c_tab = n + _P_SPACE_WEIGHT * build
            c_ab = n * avg_window[b] + _P_SPACE_WEIGHT * ma * pa * pb
            c_ba = n * avg_window[a] + _P_SPACE_WEIGHT * mb * pa * pb
            take_table = cells <= _CELL_CAP and 8 * cells <= budget and c_tab <= min(c_ab, c_ba)
            if _FORCE_PAIR_FORM is not None:
                take_table = _FORCE_PAIR_FORM == "table"
            if take_table:
                tab.append((a, b))
                budget -= 8 * cells
            elif c_ab <= c_ba:
                acc.append((a, b))
            else:
                acc.append((b, a))
    return (
        np.array(tab, dtype=np.int64).reshape(-1, 2),
        np.array(acc, dtype=np.int64).reshape(-1, 2),
    )


def _read_tables(
    plan: LookupPlan, centre: NDArray, centred: bool = False
) -> tuple[list[NDArray], NDArray]:
    """Each term's table as the passes read it, and the centre ``z`` of the raw-read terms.

    A raw-read term keeps its raw table (its centre goes to ``z``); every other
    term is centred, ``raw - (c - offset)``.  ``centred`` centres every term,
    a raw-read one as ``raw - c`` (its zero row to ``-c``), and ``z`` is zero.
    """
    zero = np.zeros(plan.p, dtype=np.float64)
    tables = []
    for term in plan.terms:
        if term.raw_read and not centred:
            zero[term.columns] = centre[term.columns]
            tables.append(term.raw)
        else:
            tables.append(term.raw - (centre[term.columns] - term.offset))
    return tables, zero


def _pool_run(jobs: list, job_bytes: int) -> None:
    """Run ``jobs`` (callables writing disjoint outputs) on ``pool_workers`` threads, else serially.

    BLAS runs on one thread for the whole run, serial or pooled, under every
    policy, so a job's arithmetic does not depend on the worker count; each
    pooled job runs in a copy of the caller's context, which carries its
    ``np.errstate`` (as ``_parallel.pooled_map`` does).
    """
    import contextvars

    from superglm._blas_threads import pooled_blas_threads
    from superglm._parallel import pool_workers

    workers = pool_workers(len(jobs), job_bytes)
    with pooled_blas_threads():
        if workers <= 1:
            for job in jobs:
                job()
            return
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="superglm-tables") as pool:
            futures = [pool.submit(contextvars.copy_context().run, job) for job in jobs]
            for future in futures:
                future.result()


# --------------------------------------------------------------------------- Gram


@njit(cache=True, nogil=True)
def _margins_sweep(codes, W, Wz, wm, zm):  # pragma: no cover - compiled
    """``wm[k] += W_r``, ``zm[k] += W_r z_r`` over one term's index column, in row order."""
    for r in range(codes.shape[0]):
        k = codes[r]
        wm[k] += W[r]
        zm[k] += Wz[r]


@njit(cache=True, nogil=True)
def _hist_sweep(ca, cb, W, mb, out):  # pragma: no cover - compiled
    """The weighted 2-D histogram of one term pair, in row order."""
    for r in range(ca.shape[0]):
        out[ca[r] * mb + cb[r]] += W[r]


@njit(cache=True, nogil=True)
def _acc_sweep(cx, cy, W, Y, lo, hi, width, out):  # pragma: no cover - compiled
    """``out[k_x] += W_r Y[k_y]`` over the window of ``Y``'s row, in row order."""
    for r in range(cx.shape[0]):
        k = cy[r]
        source = k * width
        target = cx[r] * width
        w = W[r]
        for c in range(lo[k], hi[k]):
            out[target + c] += w * Y[source + c]


@njit(cache=True, nogil=True)
def _dense_term_sweep(ct, W, X, anchor, out):  # pragma: no cover - compiled
    """``out[k_t, j] += W_r (x_rj - a_j)`` for one term and one dense block, in row order."""
    width = X.shape[1]
    for r in range(ct.shape[0]):
        target = ct[r] * width
        w = W[r]
        for j in range(width):
            out[target + j] += w * (X[r, j] - anchor[j])


@njit(cache=True, nogil=True)
def _dense_moments_sweep(W, Wz, X1, a1, X2, a2, gram, first, rhs, own):  # pragma: no cover
    """``sum W d1 d2'`` for two dense blocks about their anchors; with ``own``, ``d1``'s moments too."""
    w1 = X1.shape[1]
    w2 = X2.shape[1]
    d2 = np.empty(w2)
    for r in range(X1.shape[0]):
        w = W[r]
        for j in range(w2):
            d2[j] = X2[r, j] - a2[j]
        for i in range(w1):
            d1 = X1[r, i] - a1[i]
            wd = w * d1
            for j in range(w2):
                gram[i, j] += wd * d2[j]
            if own:
                first[i] += wd
                rhs[i] += Wz[r] * d1


def _left(term: _Term, A: NDArray, d: NDArray, X: NDArray) -> NDArray:
    """``A' X`` for the term's centred table ``A = raw - d``.

    A categorical's raw table is the identity over a zero row, so ``A' X =
    X[:K] - d (1' X)``: ``O(m p)`` where the product is ``O(m p K)``.
    """
    if term.identity:
        return X[: term.raw.shape[1]] - np.outer(d, X.sum(axis=0))
    return A.T @ X


def _right(term: _Term, A: NDArray, d: NDArray, X: NDArray) -> NDArray:
    """``X A`` for the term's centred table ``A = raw - d`` (``_left``'s transpose)."""
    if term.identity:
        return X[:, : term.raw.shape[1]] - np.outer(X.sum(axis=1), d)
    return X @ A


def _left_cost(term: _Term, rows: int, cols: int) -> int:
    """Multiply-adds of ``_left`` (or ``_right``) on a ``rows x cols`` operand."""
    return rows * cols * (1 if term.identity else term.raw.shape[1])


def _rows_times(term: _Term, table: NDArray, M: NDArray) -> NDArray:
    """``table @ M`` for a term's table as the leverage reads it (a categorical's raw identity)."""
    if term.identity and table is term.raw:
        return np.vstack((M, np.zeros((1, M.shape[1]), dtype=M.dtype)))
    return table @ M


def _pair_block(
    ta: _Term, A: NDArray, da: NDArray, tb: _Term, B: NDArray, db: NDArray, T: NDArray
) -> NDArray:
    """``A' T B`` for two centred tables, in the cheaper association by its full cost."""
    (ma, pa), (mb, pb) = A.shape, B.shape
    if _left_cost(tb, ma, mb) + _left_cost(ta, ma, pb) <= _left_cost(ta, ma, mb) + _left_cost(
        tb, pa, mb
    ):
        return _left(ta, A, da, _right(tb, B, db, T))
    return _right(tb, B, db, _left(ta, A, da, T))


def _dominated(wm: NDArray) -> bool:
    """One bin outweighs the rest of a categorical past ``_SEPARATION_LIMIT``.

    ``_identity_gram``'s diagonal ``w_k - 2 d_k w_k + S d_k^2`` is ``w_k R_k / S``
    (``R_k`` the other bins' mass) computed with an error of ``u w_k``: past the
    limit it has lost more than ``sqrt(u)`` of the curvature, all of it as the
    rest falls under the dominant bin's spacing.
    """
    mass = np.abs(wm)
    k = int(np.argmax(mass))
    rest = float(np.sum(mass[:k]) + np.sum(mass[k + 1 :]))
    return bool(mass[k] > _SEPARATION_LIMIT * rest)


def _identity_gram(wm: NDArray, d: NDArray) -> NDArray:
    """A categorical's own block ``sum_k wm_k (e_k - d)(e_k - d)'`` (``e_K = 0``, the base level).

    ``diag(w) - d w' - w d' + (1' wm) d d'`` with ``w`` the levels' weights:
    ``O(K^2)`` where the centred table's GEMM is ``O(K^3)``, and exactly symmetric.
    It is a raw-moment subtraction that loses about ``u * S / R_k`` of level ``k``'s
    curvature to cancellation (``R_k`` the rest of the weight); ``_dominated`` keeps
    that factor below ``2**26`` and a more dominant level goes to the chunked route.
    """
    w = wm[: d.shape[0]]
    cross = np.outer(d, w)
    return np.diag(w) - cross - cross.T + float(np.sum(wm)) * np.outer(d, d)


def _rows_cost(term: _Term, table: NDArray, cols: int) -> int:
    """Multiply-adds of ``_rows_times(term, table, M)`` for an ``M`` of ``cols`` columns."""
    rows, inner = table.shape
    return rows * cols * (1 if term.identity and table is term.raw else inner)


def _pair_table(ta: _Term, A: NDArray, tb: _Term, B: NDArray, X: NDArray) -> NDArray:
    """``A X B'`` in the cheaper association by its full cost (both products)."""
    if _rows_cost(ta, A, X.shape[1]) + _rows_cost(tb, B, A.shape[0]) <= _rows_cost(
        tb, B, X.shape[0]
    ) + _rows_cost(ta, A, B.shape[0]):
        return _rows_times(tb, B, _rows_times(ta, A, X).T).T
    return _rows_times(ta, A, _rows_times(tb, B, X.T).T)


# Rows per range of the Gram's sweeps.  Ranges depend on the row count alone,
# never the worker count, so the summed tables are identical at every worker
# count; a design of at most this many rows sweeps in one range.
_SWEEP_ROWS = 1 << 17
# At most this many ranges: past 16 * _SWEEP_ROWS rows a range grows with the
# design instead, so a split sweep holds at most 16 copies of its outputs at any
# row count (still a function of the design alone).
_MAX_SWEEP_RANGES = 16
# A sweep splits only while its outputs are this small: each range then holds
# and adds one copy of them, which a table of many cells (a tensor's
# occupied cells against another's) would make cost more than the split buys.
_SPLIT_MAX_ENTRIES = 1 << 14


class _Sweeps:
    """Row sweeps over fixed row ranges, each range into its own partial outputs.

    ``add(cost, outputs, run)`` registers a sweep; ``run(lo, hi, parts)`` sweeps rows
    ``lo:hi`` into ``parts``, arrays shaped as ``outputs``.  A one-range design
    sweeps straight into ``outputs``; otherwise each range sweeps into zeroed
    partials that :meth:`run` sums in range order (at most ``_MAX_SWEEP_RANGES``
    copies), largest ``cost`` per row first.  A sweep whose outputs exceed
    ``_SPLIT_MAX_ENTRIES`` runs whole.  Whether a sweep splits depends on the design
    alone, so sums are bitwise the same at every worker count.
    """

    def __init__(self, n: int) -> None:
        self.n = n
        rows = max(_SWEEP_ROWS, -(-n // _MAX_SWEEP_RANGES))
        self.ranges = [(lo, min(lo + rows, n)) for lo in range(0, n, rows)]
        self.jobs: list[tuple[float, Callable[[], None]]] = []
        self.reductions: list[tuple[list[NDArray], list[list[NDArray]]]] = []

    def add(self, cost: float, outputs: list[NDArray], run: Callable) -> None:
        if len(self.ranges) <= 1 or sum(out.size for out in outputs) > _SPLIT_MAX_ENTRIES:
            self.jobs.append((cost * self.n, lambda: run(0, self.n, outputs)))
            return
        parts = [[np.zeros_like(out) for out in outputs] for _ in self.ranges]
        for (lo, hi), part in zip(self.ranges, parts, strict=True):
            self.jobs.append((cost * (hi - lo), lambda lo=lo, hi=hi, part=part: run(lo, hi, part)))
        self.reductions.append((outputs, parts))

    def run(self, job_bytes: int) -> None:
        order = sorted(range(len(self.jobs)), key=lambda i: (-self.jobs[i][0], i))
        _pool_run([self.jobs[i][1] for i in order], job_bytes)
        for outputs, parts in self.reductions:
            for k, out in enumerate(outputs):
                out[...] = parts[0][k]
                for part in parts[1:]:
                    out += part[k]


def table_centred_system(plan: LookupPlan, dm, W: NDArray, z_centered: NDArray, sum_w: float):
    """``(mean_x, data_gram, rhs, mean_hi, mean_lo)`` of the centred system, from the tables.

    ``None`` (the caller's chunked route) when a categorical's weights are
    dominated by one bin (``_dominated``).

    The same quantities ``centered_system.build_centered_system`` returns:
    ``data_gram = X_c' W X_c`` and ``rhs = X_c' W z_centered`` about the
    weighted column means, a dense column about the exact pair ``(hi, lo)``
    by the corrected two-pass algorithm.  Every table has one owner and is
    filled in row order (bitwise identical for any worker count).
    """
    from superglm.solvers.centered_system import dense_anchor, two_pass_centred_gram

    W = np.ascontiguousarray(W, dtype=np.float64)
    Wz = np.ascontiguousarray(W * z_centered, dtype=np.float64)
    terms, codes, p = plan.terms, plan.codes, plan.p
    margins = [(np.zeros(term.raw.shape[0]), np.zeros(term.raw.shape[0])) for term in plan.terms]
    sweeps = _Sweeps(plan.n)
    for t in range(len(terms)):
        sweeps.add(
            2.0,
            list(margins[t]),
            lambda lo, hi, out, t=t: _margins_sweep(
                codes[t][lo:hi], W[lo:hi], Wz[lo:hi], out[0], out[1]
            ),
        )
    sweeps.run(16 * max(term.raw.shape[0] for term in terms))
    for term, (wm, _) in zip(terms, margins, strict=True):
        if term.identity and _dominated(wm):
            return None

    mean_x = np.zeros(p, dtype=np.float64)
    shifts = []
    for term, (wm, _) in zip(terms, margins, strict=True):
        shifts.append((term.raw.T @ wm) / sum_w)
        mean_x[term.columns] = term.offset + shifts[-1]
    dense_mask = np.zeros(p, dtype=bool)
    dense_mask[plan.dense_columns] = True
    anchor = dense_anchor(dm, W, sum_w) if plan.dense else np.zeros(p)
    mean_hi = np.where(dense_mask, anchor, mean_x)
    centred = [term.raw - shift for term, shift in zip(terms, shifts, strict=True)]

    tab_out = [np.zeros(terms[a].raw.shape[0] * terms[b].raw.shape[0]) for a, b in plan.tab_pairs]
    acc_out = [np.zeros(terms[x].raw.shape[0] * terms[y].raw.shape[1]) for x, y in plan.acc_pairs]
    acc_read = [
        np.ascontiguousarray(terms[y].raw if terms[y].raw_read else centred[y]).ravel()
        for _, y in plan.acc_pairs
    ]
    # One operand form for the dense sweeps, whatever the design stores (frozen
    # blocks, estimate_p's writable refits, or both in one pair): a read-only
    # C-contiguous view, which copies nothing for a C-contiguous float64 block.
    dense_values = [_frozen_c(values) for (_, _, values) in plan.dense]
    dense_out = [
        [np.zeros(term.raw.shape[0] * width) for (_, width, _) in plan.dense] for term in terms
    ]
    n_blocks = len(plan.dense)
    dd_out = {
        (g, h): np.zeros((plan.dense[g][1], plan.dense[h][1]))
        for g in range(n_blocks)
        for h in range(g, n_blocks)
    }
    first = [np.zeros(width) for (_, width, _) in plan.dense]
    dense_rhs = [np.zeros(width) for (_, width, _) in plan.dense]

    sweeps = _Sweeps(plan.n)
    for q, (a, b) in enumerate(plan.tab_pairs):
        sweeps.add(
            1.0,
            [tab_out[q]],
            lambda lo, hi, out, a=a, b=b: _hist_sweep(
                codes[a][lo:hi], codes[b][lo:hi], W[lo:hi], terms[b].raw.shape[0], out[0]
            ),
        )
    for q, (x, y) in enumerate(plan.acc_pairs):
        sweeps.add(
            1.0 + float(np.mean(terms[y].hi - terms[y].lo)),
            [acc_out[q]],
            lambda lo, hi, out, x=x, y=y, q=q: _acc_sweep(
                codes[x][lo:hi],
                codes[y][lo:hi],
                W[lo:hi],
                acc_read[q],
                terms[y].lo,
                terms[y].hi,
                terms[y].raw.shape[1],
                out[0],
            ),
        )
    for t in range(len(terms)):
        for g, (column, width, _) in enumerate(plan.dense):
            sweeps.add(
                1.0 + width,
                [dense_out[t][g]],
                lambda lo, hi, out, t=t, g=g, column=column, width=width: _dense_term_sweep(
                    codes[t][lo:hi],
                    W[lo:hi],
                    dense_values[g][lo:hi],
                    anchor[column : column + width],
                    out[0],
                ),
            )
    for (g, h), out in dd_out.items():
        cg, wg, _ = plan.dense[g]
        ch, wh, _ = plan.dense[h]
        # Only the diagonal pair accumulates ``first`` and ``rhs``, so only it owns them.
        outputs = [out, first[g], dense_rhs[g]] if g == h else [out]
        sweeps.add(
            1.0 + wg * wh,
            outputs,
            lambda lo, hi, parts, g=g, h=h, cg=cg, wg=wg, ch=ch, wh=wh: _dense_moments_sweep(
                W[lo:hi],
                Wz[lo:hi],
                dense_values[g][lo:hi],
                anchor[cg : cg + wg],
                dense_values[h][lo:hi],
                anchor[ch : ch + wh],
                parts[0],
                parts[1] if g == h else np.zeros(wg),
                parts[2] if g == h else np.zeros(wg),
                g == h,
            ),
        )
    largest = max([o.size for o in tab_out] + [o.size for o in acc_out] + [1])
    sweeps.run(8 * largest)

    # Every coefficient block is one product, written once to its own part of
    # the Gram (and its transpose), so the products run on the pool too.
    gram = np.zeros((p, p), dtype=np.float64)
    rhs = np.zeros(p, dtype=np.float64)
    blocks: list[tuple[float, Callable[[], None]]] = []

    def own_block(t: int) -> None:
        term, (wm, zm) = terms[t], margins[t]
        A, d = centred[t], shifts[t]
        rows = A.shape[1] + 1
        if term.identity:
            own = _identity_gram(wm, d)
        elif term.cells and not _dominated(wm[:rows]):
            own = _identity_gram(wm[:rows], d + term.offset)
            own += (A[rows:] * wm[rows:, None]).T @ A[rows:]
        else:
            own = (A * wm[:, None]).T @ A
        gram[np.ix_(term.columns, term.columns)] = own
        rhs[term.columns] = _left(term, A, d, zm[:, None])[:, 0]

    def pair_block(q: int, a: int, b: int) -> None:
        A, B = centred[a], centred[b]
        T = tab_out[q].reshape(A.shape[0], B.shape[0])
        block = _pair_block(terms[a], A, shifts[a], terms[b], B, shifts[b], T)
        gram[np.ix_(terms[a].columns, terms[b].columns)] = block
        gram[np.ix_(terms[b].columns, terms[a].columns)] = block.T

    def acc_block(q: int, x: int, y: int) -> None:
        # A raw window's centre enters through the row side's residual alone,
        # ``A_x' (m_x c_y') = e_x c_y'`` with ``e_x = A_x' W 1`` (module docstring).
        M = acc_out[q].reshape(terms[x].raw.shape[0], terms[y].raw.shape[1])
        block = _left(terms[x], centred[x], shifts[x], M)
        gram[np.ix_(terms[x].columns, terms[y].columns)] = block
        gram[np.ix_(terms[y].columns, terms[x].columns)] = block.T

    def dense_block(t: int, g: int) -> None:
        term = terms[t]
        column, width, _ = plan.dense[g]
        block = _left(
            term, centred[t], shifts[t], dense_out[t][g].reshape(term.raw.shape[0], width)
        )
        cols = np.arange(column, column + width)
        gram[np.ix_(term.columns, cols)] = block
        gram[np.ix_(cols, term.columns)] = block.T

    for t, term in enumerate(terms):
        rows, width = term.raw.shape
        blocks.append((float(rows * width * width), lambda t=t: own_block(t)))
    for q, (a, b) in enumerate(plan.tab_pairs):
        (ma, pa), (mb, pb) = terms[a].raw.shape, terms[b].raw.shape
        blocks.append(
            (
                float(ma * mb * min(pa, pb) + pa * pb * max(ma, mb)),
                lambda q=q, a=a, b=b: pair_block(q, a, b),
            )
        )
    for q, (x, y) in enumerate(plan.acc_pairs):
        (mx, px), py = terms[x].raw.shape, terms[y].raw.shape[1]
        blocks.append((float(mx * px * py), lambda q=q, x=x, y=y: acc_block(q, x, y)))
    for t, term in enumerate(terms):
        for g, (_, width, _) in enumerate(plan.dense):
            rows, pt = term.raw.shape
            blocks.append((float(rows * pt * width), lambda t=t, g=g: dense_block(t, g)))
    blocks.sort(key=lambda entry: -entry[0])
    _pool_run([job for _, job in blocks], 8 * max(term.raw.size for term in terms))
    first_all = np.zeros(p, dtype=np.float64)
    for (g, h), out in dd_out.items():
        cg, wg, _ = plan.dense[g]
        ch, wh, _ = plan.dense[h]
        gram[cg : cg + wg, ch : ch + wh] = out
        gram[ch : ch + wh, cg : cg + wg] = out.T
    for g, (column, width, _) in enumerate(plan.dense):
        first_all[column : column + width] = first[g]
        rhs[column : column + width] = dense_rhs[g]
    if not plan.dense:
        # An own-term block is a GEMM, ``(A W)' A``, whose triangles round apart.
        return mean_x, 0.5 * (gram + gram.T), rhs, mean_x.copy(), None
    mean_lo = np.where(dense_mask, first_all / sum_w, 0.0)
    gram = two_pass_centred_gram(first_all, gram, mean_lo, sum_w)
    rhs = rhs - mean_lo * float(np.dot(W, z_centered))
    return np.where(dense_mask, mean_hi + mean_lo, mean_hi), gram, rhs, mean_hi, mean_lo


# --------------------------------------------------------------------------- leverages


@dataclass(frozen=True)
class _LeverageTables:
    """One inverse's flat tables, in the gather kernel's layout."""

    h0: float
    e: NDArray
    e_off: NDArray
    tab: NDArray  # (P1, 4): t, u, offset, m_u
    G: NDArray
    acc: NDArray  # (P2, 4): x, y, offset, p_y
    Q: NDArray
    A: NDArray
    A_off: NDArray
    lo: NDArray
    hi: NDArray
    w_off: NDArray
    F: NDArray
    f_off: NDArray
    g: NDArray
    Vdd: NDArray  # diagonal V_jj, off-diagonal 2 V_ij


def _flat(parts: list) -> NDArray:
    return np.ascontiguousarray(np.concatenate(parts)) if parts else np.zeros(1)


def _leverage_tables(
    plan: LookupPlan, V: NDArray, centre: NDArray, centred: bool = False
) -> _LeverageTables:
    """Every table of the leverage gather for the inverse ``V`` (coefficient space only).

    ``centred`` reads every table centred (:func:`_read_tables`), each row's window its
    table's whole width.
    """
    terms = plan.terms
    tables, zero = _read_tables(plan, centre, centred)
    tab_pairs, acc_pairs = plan.tab_pairs, plan.acc_pairs
    if centred and any(term.raw_read for term in terms):
        tab_pairs, acc_pairs = _choose_pairs(terms, plan.codes, centred=True)
    Vz = V @ zero
    e_parts = []
    for term, A in zip(terms, tables, strict=True):
        # Every term meets the raw terms' centres, its own or another's.
        Vtt = V[np.ix_(term.columns, term.columns)]
        if term.identity and A is term.raw:
            e = np.append(np.diag(Vtt), 0.0)
        else:
            e = np.einsum("ij,ij->i", A @ Vtt, A)
        e -= 2.0 * _rows_times(term, A, Vz[term.columns][:, None])[:, 0]
        e_parts.append(e)
    tab_rows, G_parts, offset = [], [], 0
    for a, b in tab_pairs:
        A, B = tables[a], tables[b]
        Vab = V[np.ix_(terms[a].columns, terms[b].columns)]
        G = _pair_table(terms[a], A, terms[b], B, 2.0 * Vab)
        tab_rows.append((a, b, offset, B.shape[0]))
        G_parts.append(G.ravel())
        offset += G.size
    acc_rows, Q_parts, offset = [], [], 0
    for x, y in acc_pairs:
        Q = _rows_times(terms[x], tables[x], 2.0 * V[np.ix_(terms[x].columns, terms[y].columns)])
        acc_rows.append((x, y, offset, tables[y].shape[1]))
        Q_parts.append(Q.ravel())
        offset += Q.size
    dense = plan.dense_columns
    n_d = dense.size
    F_parts = [
        np.ascontiguousarray(_rows_times(term, A, 2.0 * V[np.ix_(term.columns, dense)])).ravel()
        for term, A in zip(terms, tables, strict=True)
    ]
    Vdd = 2.0 * V[np.ix_(dense, dense)]
    if n_d:
        Vdd[np.diag_indices(n_d)] = np.diag(V)[dense]
    rows = np.array([A.shape[0] for A in tables], dtype=np.int64)
    sizes = np.array([A.size for A in tables], dtype=np.int64)
    spans = [(term.lo, term.hi) for term in terms]
    if centred:
        spans = [
            (np.zeros_like(term.lo), np.full_like(term.hi, A.shape[1]))
            for term, A in zip(terms, tables, strict=True)
        ]
    return _LeverageTables(
        h0=float(zero @ Vz),
        e=_flat(e_parts),
        e_off=np.cumsum(np.r_[0, rows])[:-1],
        tab=np.array(tab_rows, dtype=np.int64).reshape(-1, 4),
        G=_flat(G_parts),
        acc=np.array(acc_rows, dtype=np.int64).reshape(-1, 4),
        Q=_flat(Q_parts),
        A=_flat([np.ascontiguousarray(A).ravel() for A in tables]),
        A_off=np.cumsum(np.r_[0, sizes])[:-1],
        lo=_flat([lo for lo, _ in spans]).astype(np.int32),
        hi=_flat([hi for _, hi in spans]).astype(np.int32),
        w_off=np.cumsum(np.r_[0, rows])[:-1],
        F=_flat(F_parts),
        f_off=np.cumsum(np.r_[0, rows * n_d])[:-1],
        g=np.ascontiguousarray(-2.0 * Vz[dense]),
        Vdd=np.ascontiguousarray(Vdd),
    )


@njit(cache=True, nogil=True)
def _gather_leverages(
    start,
    stop,
    codes,
    active,
    h0,
    e,
    e_off,
    tab,
    G,
    acc,
    Q,
    A,
    A_off,
    lo,
    hi,
    w_off,
    dense_values,
    F,
    f_off,
    g,
    Vdd,
    out,
):  # pragma: no cover - compiled
    """``out[r] = h_r`` on ``[start, stop)``: one table at a time, each row in the fixed term order.

    A row adds ``h0``, its terms' diagonal entries, its table pairs, its
    accumulated pairs and its dense columns, in that order, whatever the
    block; rows without weight are set to zero at the end.
    """
    n_terms = codes.shape[0]
    n_dense = g.shape[0]
    for r in range(start, stop):
        out[r] = h0
    for t in range(n_terms):
        column = codes[t]
        base = e_off[t]
        for r in range(start, stop):
            out[r] += e[base + column[r]]
    for q in range(tab.shape[0]):
        ca = codes[tab[q, 0]]
        cb = codes[tab[q, 1]]
        base = tab[q, 2]
        mb = tab[q, 3]
        for r in range(start, stop):
            out[r] += G[base + ca[r] * mb + cb[r]]
    for q in range(acc.shape[0]):
        cx = codes[acc[q, 0]]
        y = acc[q, 1]
        cy = codes[y]
        width = acc[q, 3]
        base = acc[q, 2]
        a0 = A_off[y]
        w0 = w_off[y]
        for r in range(start, stop):
            k = cy[r]
            source = a0 + k * width
            target = base + cx[r] * width
            s = 0.0
            for c in range(lo[w0 + k], hi[w0 + k]):
                s += Q[target + c] * A[source + c]
            out[r] += s
    if n_dense:
        partial = np.empty(stop - start)
        for j in range(n_dense):
            for r in range(stop - start):
                partial[r] = g[j]
            for t in range(n_terms):
                column = codes[t]
                base = f_off[t]
                for r in range(start, stop):
                    partial[r - start] += F[base + column[r] * n_dense + j]
            for i in range(j):
                v = Vdd[i, j]
                for r in range(stop - start):
                    partial[r] += dense_values[r, i] * v
            v = Vdd[j, j]
            for r in range(stop - start):
                d = dense_values[r, j]
                out[start + r] += d * (partial[r] + d * v)
    for r in range(start, stop):
        if not active[r]:
            out[r] = 0.0


# Called only from the gathers below, which release the GIL for them.
@njit(cache=True, nogil=True)
def _channel_rows(out, start, stop):  # pragma: no cover - compiled
    """``out[start:stop]`` channel-major, ``(channels, rows)``: one contiguous run a channel."""
    held = np.empty((out.shape[1], stop - start))
    for channel in range(out.shape[1]):
        for i in range(stop - start):
            held[channel, i] = out[start + i, channel]
    return held


@njit(cache=True, nogil=True)
def _store_channel_rows(held, out, start):  # pragma: no cover - compiled
    for channel in range(held.shape[0]):
        for i in range(held.shape[1]):
            out[start + i, channel] = held[channel, i]


@njit(cache=True, nogil=True)
def _gather_channels(start, stop, codes, pairs, tables, out):  # pragma: no cover - compiled
    """``out[r, channel] += tables[offset + k_t(r) m_u + k_u(r)]`` on ``[start, stop)``.

    ``pairs`` holds ``(channel, t, u, offset, m_u)``: one table at a time, each
    row in the fixed pair order, whatever the block. The block's channels are
    summed channel-major, each a contiguous run, and copied back: copies are exact,
    so every entry adds the same values in the same order.
    """
    held = _channel_rows(out, start, stop)
    for q in range(pairs.shape[0]):
        column = held[pairs[q, 0]]
        ca = codes[pairs[q, 1], start:stop]
        cb = codes[pairs[q, 2], start:stop]
        base = pairs[q, 3]
        mb = pairs[q, 4]
        for i in range(stop - start):
            column[i] += tables[base + ca[i] * mb + cb[i]]
    _store_channel_rows(held, out, start)


@njit(cache=True, nogil=True)
def _gather_dots(start, stop, codes, dots, Q, A, out):  # pragma: no cover - compiled
    """``out[r, channel] += Q[k_x(r)] . A[k_y(r)]`` on ``[start, stop)``, one pair at a time.

    ``dots`` holds ``(channel, x, y, q_offset, a_offset, width)``: an accumulated
    pair's rows ``Q = T_x V_xy`` and ``A = T_y``, both ``width`` wide, each row in
    the fixed pair order, whatever the block; summed channel-major as
    :func:`_gather_channels` sums.
    """
    held = _channel_rows(out, start, stop)
    for q in range(dots.shape[0]):
        column = held[dots[q, 0]]
        cx = codes[dots[q, 1], start:stop]
        cy = codes[dots[q, 2], start:stop]
        q0 = dots[q, 3]
        a0 = dots[q, 4]
        width = dots[q, 5]
        for i in range(stop - start):
            left = q0 + cx[i] * width
            right = a0 + cy[i] * width
            total = 0.0
            for c in range(width):
                total += Q[left + c] * A[right + c]
            column[i] += total
    _store_channel_rows(held, out, start)


def gather_jobs(
    codes: NDArray,
    pairs: NDArray,
    tables: NDArray,
    dots: NDArray,
    Q: NDArray,
    A: NDArray,
    out: NDArray,
    beside: Callable[[int, int], None] | None = None,
) -> list[Callable[[], None]]:
    """Jobs writing :func:`_gather_channels`'s and then :func:`_gather_dots`'s sums to ``out``.

    One job per block of rows, writing only those rows, which it zeroes first, each row's
    pairs in the order they are given; the caller runs them on the fit's crew. Every block
    reads every pair's table, so there is one block per thread of a section
    (``section_threads``), of whole runs of ``_GATHER_ROWS`` rows. ``dots`` with no rows dots
    nothing. ``beside(start, stop)`` adds the caller's own sums to a run's rows, the same runs
    whatever the threads.
    """
    from superglm._parallel import section_threads

    n = codes.shape[1]
    rows = _GATHER_ROWS * max(1, math.ceil(n / section_threads() / _GATHER_ROWS))

    def job(start: int) -> Callable[[], None]:
        stop = min(start + rows, n)

        def run() -> None:
            out[start:stop] = 0.0
            _gather_channels(start, stop, codes, pairs, tables, out)
            if len(dots):
                _gather_dots(start, stop, codes, dots, Q, A, out)
            if beside is not None:
                for first in range(start, stop, _GATHER_ROWS):
                    beside(first, min(first + _GATHER_ROWS, stop))

        return run

    return [job(start) for start in range(0, n, rows)]


@njit(cache=True, nogil=True)
def _gather_sums(start, stop, codes, terms, offsets, values, out):  # pragma: no cover - compiled
    """Row ``r`` of ``[start, stop)``'s ``sum_t values[offsets[t] + k_t(r)]``, ``t`` in ``terms``'s
    order, in ``out``'s row ``r - start``.

    Each entry starts at zero and adds the terms in that order, as a sum of gathers
    ``out += values_t[k_t]`` does, whatever the block.
    """
    width = out.shape[1]
    for r in range(start, stop):
        for c in range(width):
            out[r - start, c] = 0.0
        for t in range(terms.shape[0]):
            row = offsets[t] + codes[terms[t], r]
            for c in range(width):
                out[r - start, c] += values[row, c]


@njit(cache=True, nogil=True)
def _row_dots(left, right, out):  # pragma: no cover - compiled
    """``out[r] = sum_c left[r, c] right[r, c]``, the columns added in order."""
    for r in range(left.shape[0]):
        total = 0.0
        for c in range(left.shape[1]):
            total += left[r, c] * right[r, c]
        out[r] = total


@njit(cache=True, nogil=True)
def _add_direction_forms(
    start, stop, eta, base, weights, absolute, out
):  # pragma: no cover - compiled
    """Add ``sum_{q, s} eta[q, r]' weights[p, r] eta[s, r]`` over rows ``r`` of ``[start, stop)``,
    or ``|eta|``'s, into ``out``, ``p`` the packed pair of ``q`` and ``s``; ``eta``'s row 0 is row ``base``.

    A block of rows is one GEMM for each ``s``, with ``sum_q weights[p] eta[q]`` on its left.
    """
    predictors, n_sets = eta.shape[0], eta.shape[2]
    most = min(CROSS_BLOCK_ROWS, stop - start)
    values = np.empty((predictors, most, n_sets))
    summed = np.empty((most, n_sets))
    for first in range(start, stop, CROSS_BLOCK_ROWS):
        rows = min(first + CROSS_BLOCK_ROWS, stop) - first
        for q in range(predictors):
            for r in range(rows):
                for j in range(n_sets):
                    value = eta[q, first - base + r, j]
                    values[q, r, j] = abs(value) if absolute else value
        for s in range(predictors):
            summed[:rows] = 0.0
            read = False
            for q in range(predictors):
                low, high = min(q, s), max(q, s)
                pair = low * predictors - low * (low - 1) // 2 + high - low
                weight = weights[pair, first : first + rows]
                if not np.any(weight):
                    continue
                read = True
                for r in range(rows):
                    for j in range(n_sets):
                        summed[r, j] += weight[r] * values[q, r, j]
            if read:
                out += np.dot(summed[:rows].T, values[s, :rows])


@njit(cache=True, nogil=True)
def _hist_columns(ca, cb, mb, W, out):  # pragma: no cover - compiled
    """``out[k_a(r) mb + k_b(r), j] += W[r, j]`` for every column of ``W``, in row order.

    ``mb`` 0 reads ``cb`` alone: the 1-D table of a pair whose two index columns agree.
    """
    columns = W.shape[1]
    for r in range(ca.shape[0]):
        cell = ca[r] * mb + cb[r]
        for j in range(columns):
            out[cell, j] += W[r, j]


@njit(cache=True, nogil=True)
def _acc_columns(cx, cy, W, Y, out):  # pragma: no cover - compiled
    """``out[k_x(r), j] += W[r, j] Y[k_y(r)]`` for every column of ``W``, in row order."""
    columns = W.shape[1]
    width = Y.shape[1]
    for r in range(cx.shape[0]):
        k = cx[r]
        y = cy[r]
        for j in range(columns):
            w = W[r, j]
            for c in range(width):
                out[k, j, c] += w * Y[y, c]


@njit(cache=True, nogil=True)
def _cross_weights(start, stop, first, eta, channel, out):  # pragma: no cover - compiled
    """Row ``r`` of ``[start, stop)``'s weights ``sum_q first[q, r, channel] eta[q, r]`` in ``out``'s
    row ``r - start``, the predictors added in order.
    """
    for r in range(start, stop):
        # The predictor loop outside the column loop leaves the column loop to vectorise.
        weight = first[0, r, channel]
        for j in range(out.shape[1]):
            out[r - start, j] = weight * eta[0, r, j]
        for q in range(1, first.shape[0]):
            weight = first[q, r, channel]
            for j in range(out.shape[1]):
                out[r - start, j] += weight * eta[q, r, j]


# A term pair's forms in the Hessian's cross-products (:func:`_pair_cross`), and a group whose
# pairs read the row weights themselves, each row a cell of its own (:func:`_add_cross_rows`).
CROSS_DIAGONAL, CROSS_TABLE, CROSS_ACCUMULATE, CROSS_ROWS = 0, 1, 2, 3
# Rows whose weights a cross-product job forms at a time, so that every set's stay in a core's
# cache through the job's tables; and table rows a diagonal pair's product weights at a time.
CROSS_BLOCK_ROWS = 1024


@njit(cache=True, nogil=True)
def _relabelled(counts, cell_map, cells):  # pragma: no cover - compiled
    """``counts``' rows moved to the cells ``cell_map`` names, ``(cells, J)``; ``-1`` rows drop.

    Each copied row keeps its bits; a cell no row of ``counts`` names stays zero.
    """
    out = np.zeros((cells, counts.shape[1]))
    for i in range(cell_map.shape[0]):
        cell = cell_map[i]
        if cell >= 0:
            for j in range(counts.shape[1]):
                out[cell, j] = counts[i, j]
    return out


@njit(cache=True, nogil=True)
def _first_appearance(codes, size):  # pragma: no cover - compiled
    """Each code's rank of first appearance in ``codes`` (``-1`` if absent), and the codes in it.

    Two index columns whose ranks agree on every row partition the rows alike: one is the
    other relabelled by a bijection.
    """
    rank = np.full(size, -1, dtype=np.int64)
    order = np.empty(size, dtype=np.int64)
    seen = 0
    for r in range(codes.shape[0]):
        code = codes[r]
        if rank[code] < 0:
            rank[code] = seen
            order[seen] = code
            seen += 1
    return rank, order[:seen].copy()


@njit(cache=True, nogil=True)
def _row_cell_map(
    lead_x, lead_y, lead_rows, member_x, member_y, member_rows, cells
):  # pragma: no cover - compiled
    """``map[lead cell] = member cell`` over every row; ``-1`` where no row reads a lead cell.

    A cell is ``x * rows + y`` (``rows`` 0: ``y`` alone, a diagonal table's). The two
    pairs' columns partition the rows alike, so each read lead cell has one member cell.
    """
    out = np.full(cells, -1, dtype=np.int64)
    for r in range(lead_x.shape[0]):
        out[lead_x[r] * lead_rows + lead_y[r]] = member_x[r] * member_rows + member_y[r]
    return out


@njit(cache=True, nogil=True)
def _joint_cells(codes_a, rank_a, size_a, codes_b, rank_b, size_b):  # pragma: no cover - compiled
    """Each row's cell of the partition two columns make together, numbered by first appearance,
    and each cell's ranks of first appearance in the two columns (``size_a``, ``size_b`` ranks).

    Scratch is proportional to the rows and ranks, never their product: the rows are sorted by
    their rank in ``a`` (a counting sort), and within one rank of ``a`` each rank of ``b`` holds
    its cell until the next rank of ``a`` stamps it again.
    """
    n = codes_a.shape[0]
    end = np.zeros(size_a + 1, dtype=np.int64)
    for r in range(n):
        end[rank_a[codes_a[r]] + 1] += 1
    for a in range(size_a):
        end[a + 1] += end[a]
    by_a = np.empty(n, dtype=np.int64)
    for r in range(n):
        a = rank_a[codes_a[r]]
        by_a[end[a]] = r
        end[a] += 1
    stamp = np.full(size_b, -1, dtype=np.int64)
    slot = np.empty(size_b, dtype=np.int64)
    found = np.empty(n, dtype=np.int64)
    cells, begin = 0, 0
    for a in range(size_a):
        for i in range(begin, end[a]):
            b = rank_b[codes_b[by_a[i]]]
            if stamp[b] != a:
                stamp[b] = a
                slot[b] = cells
                cells += 1
            found[by_a[i]] = slot[b]
        begin = end[a]
    number = np.full(cells, -1, dtype=np.int64)
    cell_of_row = np.empty(n, dtype=np.int32)
    labels = np.empty((cells, 2), dtype=np.int64)
    seen = 0
    for r in range(n):
        cell = found[r]
        if number[cell] < 0:
            number[cell] = seen
            labels[seen, 0] = rank_a[codes_a[r]]
            labels[seen, 1] = rank_b[codes_b[r]]
            seen += 1
        cell_of_row[r] = number[cell]
    return cell_of_row, labels


@njit(cache=True, nogil=True)
def _same_partition(codes_a, rank_a, codes_b, rank_b):  # pragma: no cover - compiled
    """Whether two index columns give every row the same rank of first appearance."""
    for r in range(codes_a.shape[0]):
        if rank_a[codes_a[r]] != rank_b[codes_b[r]]:
            return False
    return True


@njit(cache=True, nogil=True)
def _add_weighted(X, W, Y, out):  # pragma: no cover - compiled
    """``out[b J + j] += sum_a X[a, b] W[a, j] Y[a]`` for ``W``'s ``J`` columns, as one GEMM."""
    rows, width = X.shape
    n_sets = W.shape[1]
    weighted = np.empty((rows, width * n_sets))
    for a in range(rows):
        for b in range(width):
            for j in range(n_sets):
                weighted[a, b * n_sets + j] = X[a, b] * W[a, j]
    out += np.dot(weighted.T, Y)


@njit(cache=True, nogil=True)
def _place_accumulated(
    summed, Tx, wx, hot_x, x_left, out, left, right, mirror
):  # pragma: no cover - compiled
    """Add ``T_x' summed[:, j]`` into ``out[j]``, where :func:`_pair_cross` puts an accumulating pair's."""
    mx, n_sets, wy = summed.shape
    flat = summed.reshape((mx, n_sets * wy))
    block = flat[:wx].copy() if hot_x else np.dot(Tx.T, flat)
    for a in range(wx):
        for j in range(n_sets):
            for c in range(wy):
                value = block[a, j * wy + c]
                row, column = (left + a, right + c) if x_left else (left + c, right + a)
                out[j, row, column] += value
                if mirror:
                    out[j, column, row] += value


@njit(cache=True, nogil=True)
def _place_product(result, n_sets, out, left, right, mirror):  # pragma: no cover - compiled
    """Add ``result[a J + j]``, the row ``a`` of set ``j``'s block, into ``out[j]``."""
    for a in range(result.shape[0] // n_sets):
        for j in range(n_sets):
            for c in range(result.shape[1]):
                value = result[a * n_sets + j, c]
                out[j, left + a, right + c] += value
                if mirror:
                    out[j, right + c, left + a] += value


@njit(cache=True, nogil=True)
def _pair_cross(
    form, cx, cy, counts, Tx, Ty, mx, my, wx, wy, hot_x, hot_y, x_left, out, left, right, mirror
):  # pragma: no cover - compiled
    """Add one term pair's ``T_x' diag(W_j) T_y`` for every set ``j`` into ``out[j]``.

    ``counts`` holds the sums of ``W``'s rows over the pair's cells: ``CROSS_DIAGONAL`` reads the
    1-D table of two terms on the same rows and ``CROSS_TABLE`` the 2-D one, whose cell is
    ``k_x my + k_y``; ``CROSS_ACCUMULATE`` sums ``T_y``'s rows by ``x``'s codes over cells
    at codes ``cx``, ``cy``. A one-hot side (``hot_*``) reads its identity.
    Each product is one GEMM on operands laid out as numpy's reshapes leave them. The block
    goes to rows ``left``, columns ``right`` (``x_left`` false: ``x`` is the right term), and
    its transpose too where ``mirror``; no other pair writes there.
    """
    n_sets = counts.shape[1]
    if form == 2:
        summed = np.zeros((mx, n_sets, wy))
        # Summing each cell's row weights before the products reassociates the sum over the
        # rows reading x's code k. Both orders are within gamma_{n_k} sum_r |W_rj|
        # |T_y[k_y(r), c]| of the exact sum (Higham 2002, sec. 3.1; n_k rows read code k), so
        # they differ by at most twice that, in a fixed order whatever the workers.
        _acc_columns(cx, cy, counts, Ty, summed)
        _place_accumulated(summed, Tx, wx, hot_x, x_left, out, left, right, mirror)
        return
    if form == 0:
        if hot_x:
            for a in range(wx):
                for j in range(n_sets):
                    out[j, left + a, right + a] += counts[a, j]
                    if mirror:
                        out[j, right + a, left + a] += counts[a, j]
            return
        result = np.zeros((wx * n_sets, wy))
        for first in range(0, mx, CROSS_BLOCK_ROWS):
            last = min(first + CROSS_BLOCK_ROWS, mx)
            _add_weighted(Tx[first:last], counts[first:last], Ty[first:last], result)
    else:
        grid = counts.reshape((mx, my * n_sets))
        rows = grid[:wx].copy() if hot_x else np.dot(Tx.T, grid)
        if wx == 1:
            # numpy turns a one-row product by a view, which its GEMM reads transposed.
            turned_view = rows.reshape((my, n_sets)).T
            result = turned_view[:, :wy].copy() if hot_y else np.dot(turned_view, Ty)
        else:
            turned = np.empty((wx * n_sets, my))
            for a in range(wx):
                for b in range(my):
                    for j in range(n_sets):
                        turned[a * n_sets + j, b] = rows[a, b * n_sets + j]
            result = turned[:, :wy].copy() if hot_y else np.dot(turned, Ty)
    _place_product(result, n_sets, out, left, right, mirror)


@njit(cache=True, nogil=True)
def _codes_of(codes, cell_codes, term, offset, length):  # pragma: no cover - compiled
    """A term's index column (``term >= 0``), else ``length`` cell codes from ``offset``."""
    if term >= 0:
        return codes[term]
    return cell_codes[offset : offset + length]


@njit(cache=True, nogil=True)
def _table_of(tables, meta, term):  # pragma: no cover - compiled
    """Term ``term``'s table from the packed ``tables`` (``meta``: offset, rows, width, one-hot)."""
    if meta[term, 3]:
        return tables[0:0].reshape((0, 0))
    offset = meta[term, 0]
    return tables[offset : offset + meta[term, 1] * meta[term, 2]].reshape(
        (meta[term, 1], meta[term, 2])
    )


@njit(cache=True, nogil=True)
def _add_cross_rows(
    head, pair, start, stop, codes, cell_codes, tables, meta, weights, sums
):  # pragma: no cover - compiled
    """Rows ``[start, stop)``, whose weights are ``weights``' rows, into a group's ``sums``.

    A ``CROSS_ROWS`` group's one ``pair`` has a dense side, and its sums are that pair's own:
    its accumulated rows, or two dense terms' product.
    """
    if head[0] != CROSS_ROWS:
        cx = _codes_of(codes, cell_codes, head[1], head[2], head[5])[start:stop]
        cy = _codes_of(codes, cell_codes, head[3], head[4], head[5])[start:stop]
        _hist_columns(cx, cy, head[6], weights, sums)
        return
    n_sets, x, y = weights.shape[1], pair[7], pair[8]
    Ty = _table_of(tables, meta, y)
    if pair[0] == CROSS_ACCUMULATE:
        summed = sums.reshape((meta[x, 1], n_sets, meta[y, 2]))
        _acc_columns(codes[x, start:stop], codes[y, start:stop], weights, Ty, summed)
    else:
        Tx = _table_of(tables, meta, x)[start:stop]
        _add_weighted(Tx, weights, Ty[start:stop], sums.reshape((meta[x, 2] * n_sets, meta[y, 2])))


@njit(cache=True, nogil=True)
def _add_cross_pair(
    head, pair, codes, cell_codes, cell_maps, tables, meta, sums, out
):  # pragma: no cover - compiled
    """Add the product of one of a group's pairs, read from the group's ``sums``, into ``out``."""
    x, y, n_sets = pair[7], pair[8], sums.shape[1]
    Tx, x_left, left, right, mirror = (
        _table_of(tables, meta, x), pair[9] != 0, pair[10], pair[11], pair[12] != 0,
    )  # fmt: skip
    if head[0] == CROSS_ROWS:
        if pair[0] == CROSS_ACCUMULATE:
            summed = sums.reshape((meta[x, 1], n_sets, meta[y, 2]))
            _place_accumulated(
                summed, Tx, meta[x, 2], meta[x, 3] != 0, x_left, out, left, right, mirror
            )
        else:
            result = sums.reshape((meta[x, 2] * n_sets, meta[y, 2]))
            _place_product(result, n_sets, out, left, right, mirror)
        return
    if pair[14] > 0:
        sums = _relabelled(sums, cell_maps[pair[13] : pair[13] + pair[14]], pair[15])
    _pair_cross(
        pair[0],
        _codes_of(codes, cell_codes, pair[1], pair[2], pair[5]),
        _codes_of(codes, cell_codes, pair[3], pair[4], pair[5]),
        sums,
        Tx,
        _table_of(tables, meta, y),
        meta[x, 1], meta[y, 1], meta[x, 2], meta[y, 2], meta[x, 3] != 0, meta[y, 3] != 0,
        x_left, out, left, right, mirror,
    )  # fmt: skip


@njit(cache=True, nogil=True)
def _cross_job(
    heads, bounds, members, codes, cell_codes, cell_maps, tables, meta, first, eta, out
):  # pragma: no cover - compiled
    """Some groups of term pairs' cross-products.

    One sweep of the rows sums their weights (:func:`_cross_weights`) into every group's table,
    each in row order, and then each pair reads its group's. ``heads``' rows are ``(form, x term,
    x offset, y term, y offset, cell codes, y rows, channel, cells)`` for :func:`_hist_columns`
    (a term ``-1`` reads ``cell_codes``), or a ``CROSS_ROWS`` group's, all of one channel.
    Group ``g``'s pairs are rows ``bounds[g]..bounds[g + 1]`` of ``members``: ``(form, x term,
    x offset, y term, y offset, cell codes, channel, x table term, y table term, x left, left,
    right, mirror, map offset, map length, cells)``, a map of length zero reading the table as
    it is and any other :func:`_relabelled` by ``cell_maps``. Each pair writes its own block of ``out``.
    """
    starts = np.zeros(heads.shape[0] + 1, dtype=np.int64)
    for g in range(heads.shape[0]):
        starts[g + 1] = starts[g] + heads[g, 8]
    sums = np.zeros((starts[-1], eta.shape[2]))
    block = np.empty((min(CROSS_BLOCK_ROWS, eta.shape[1]), eta.shape[2]))
    for start in range(0, eta.shape[1], CROSS_BLOCK_ROWS):
        stop = min(start + CROSS_BLOCK_ROWS, eta.shape[1])
        weights = block[: stop - start]
        _cross_weights(start, stop, first, eta, heads[0, 7], weights)
        for g in range(heads.shape[0]):
            _add_cross_rows(
                heads[g], members[bounds[g]], start, stop, codes, cell_codes, tables, meta,
                weights, sums[starts[g] : starts[g + 1]],
            )  # fmt: skip
    for g in range(heads.shape[0]):
        own = sums[starts[g] : starts[g + 1]]
        for k in range(bounds[g], bounds[g + 1]):
            _add_cross_pair(
                heads[g], members[k], codes, cell_codes, cell_maps, tables, meta, own, out
            )


_POOLED_ROW_KERNELS = (
    _cross_job,
    _gather_channels,
    _gather_dots,
    _gather_sums,
    _row_dots,
    _add_direction_forms,
    _pair_cross,
    _hist_columns,
    _acc_columns,
    _gather_leverages,
    _margins_sweep,
    _hist_sweep,
    _acc_sweep,
    _dense_term_sweep,
    _dense_moments_sweep,
)
"""The kernels a pooled job runs on its worker: ``nogil``, never ``prange``, each writing only
the output its job owns."""


def _frozen_c(values) -> NDArray:
    view = np.ascontiguousarray(values, dtype=np.float64).view()
    view.flags.writeable = False
    return view


def _dense_block(plan: LookupPlan, start: int, stop: int, centre_hi, centre_lo) -> NDArray:
    """The block's centred dense values ``(x - c) - c_lo``, as ``_leverage_rows`` forms them."""
    out = np.empty((stop - start, plan.dense_columns.size), dtype=np.float64)
    filled = 0
    for column, width, matrix in plan.dense:
        cols = slice(column, column + width)
        values = np.asarray(matrix[start:stop], dtype=np.float64) - centre_hi[cols]
        if centre_lo is not None:
            values -= centre_lo[cols]
        out[:, filled : filled + width] = values
        filled += width
    return out


def table_leverages(
    plan: LookupPlan,
    inverse: NDArray,
    centre_hi: NDArray,
    centre_lo: NDArray | None,
    active: NDArray,
    centred: bool = False,
) -> NDArray:
    """``h_r = x_r' inverse x_r`` for the active rows (``0`` elsewhere), read back from the tables.

    ``centred`` reads every table centred before its product, a categorical as ``e_k - c``
    and its base level as ``-c`` (:func:`_read_tables`): each table entry is then a
    centred entry of the row, rounded once, and no product is formed at a column's own
    size.  Rows run in fixed blocks of ``_BLOCK_ROWS`` on ``pool_workers`` threads
    (BLAS held at one thread meanwhile); the result is bitwise the serial one.
    """
    # ``centre_lo`` is nonzero on dense columns only, which no table reads.
    centre = np.asarray(centre_hi, dtype=np.float64)
    tables = _leverage_tables(
        plan, np.ascontiguousarray(inverse, dtype=np.float64), centre, centred
    )
    active = np.ascontiguousarray(active, dtype=np.bool_)
    out = np.empty(plan.n, dtype=np.float64)

    def job(start: int):
        stop = min(start + _BLOCK_ROWS, plan.n)
        return lambda: _gather_leverages(
            start,
            stop,
            plan.codes,
            active,
            tables.h0,
            tables.e,
            tables.e_off,
            tables.tab,
            tables.G,
            tables.acc,
            tables.Q,
            tables.A,
            tables.A_off,
            tables.lo,
            tables.hi,
            tables.w_off,
            _dense_block(plan, start, stop, centre_hi, centre_lo),
            tables.F,
            tables.f_off,
            tables.g,
            tables.Vdd,
            out,
        )

    _pool_run(
        [job(start) for start in range(0, plan.n, _BLOCK_ROWS)],
        8 * _BLOCK_ROWS * (2 + int(plan.dense_columns.size)),
    )
    return out


def table_row_bound(
    plan: LookupPlan, scale: NDArray, centre_hi: NDArray, centre_lo: NDArray | None
) -> float:
    """At least the largest ``sum_j m_rj scale_j`` over the design's rows, for nonnegative ``scale``.

    ``m_rj`` bounds every value a row's entry passes through when it is centred, from its
    table or as a dense row: ``|raw| + |offset| + |c|`` on a term's columns (the design's
    entry is ``raw + offset``), and the centred value ``|(x - c) - c_lo|`` on a dense
    column, which both centre alike.  The sum of each term's and the dense columns' own
    largest rows.
    """
    centre = np.abs(np.asarray(centre_hi, dtype=np.float64))
    total = 0.0
    for term in plan.terms:
        part = scale[term.columns]
        total += float(np.max(np.abs(term.raw) @ part, initial=0.0))
        total += float((np.abs(term.offset) + centre[term.columns]) @ part)
    if plan.dense_columns.size:
        part = scale[plan.dense_columns]
        largest = 0.0
        for start in range(0, plan.n, _BLOCK_ROWS):
            block = _dense_block(
                plan, start, min(start + _BLOCK_ROWS, plan.n), centre_hi, centre_lo
            )
            largest = max(largest, float(np.max(np.abs(block) @ part, initial=0.0)))
        total += largest
    return total


@njit(cache=True, nogil=True)
def _scatter_margins(
    start, stop, codes, values, m_off, total, compensation, dense_values, dense_total, dense_comp
):  # pragma: no cover - compiled
    """Add ``values[r]`` into each term's bin and ``d_r values[r]`` into each dense sum (Neumaier)."""
    n_terms = codes.shape[0]
    n_dense = dense_total.shape[0]
    for r in range(start, stop):
        v = values[r]
        if v == 0.0:
            continue
        for t in range(n_terms):
            k = m_off[t] + codes[t, r]
            s = total[k]
            u = s + v
            if abs(s) >= abs(v):
                compensation[k] += (s - u) + v
            else:
                compensation[k] += (v - u) + s
            total[k] = u
        for j in range(n_dense):
            x = dense_values[r - start, j] * v
            s = dense_total[j]
            u = s + x
            if abs(s) >= abs(x):
                dense_comp[j] += (s - u) + x
            else:
                dense_comp[j] += (x - u) + s
            dense_total[j] = u


def table_rmatvec(
    plan: LookupPlan,
    values: NDArray,
    centre_hi: NDArray,
    centre_lo: NDArray | None,
) -> NDArray:
    """``X_c' values`` for the centred design, serially in row order.

    A term's share is ``A_t' M_t - z_t sum(values)`` with ``M_t`` its bins'
    compensated sums (a centred term's table is centred, ``z_t = 0``); a
    dense column's is the compensated sum of ``d_r values_r``.
    """
    # ``centre_lo`` is nonzero on dense columns only, which no table reads.
    centre = np.asarray(centre_hi, dtype=np.float64)
    tables, zero = _read_tables(plan, centre)
    sizes = np.array([A.shape[0] for A in tables], dtype=np.int64)
    m_off = np.cumsum(np.r_[0, sizes])[:-1]
    total = np.zeros(int(sizes.sum()), dtype=np.float64)
    compensation = np.zeros_like(total)
    n_d = int(plan.dense_columns.size)
    dense_total = np.zeros(n_d, dtype=np.float64)
    dense_comp = np.zeros(n_d, dtype=np.float64)
    values = np.ascontiguousarray(values, dtype=np.float64)
    for start in range(0, plan.n, _BLOCK_ROWS):
        stop = min(start + _BLOCK_ROWS, plan.n)
        _scatter_margins(
            start,
            stop,
            plan.codes,
            values,
            m_off,
            total,
            compensation,
            _dense_block(plan, start, stop, centre_hi, centre_lo),
            dense_total,
            dense_comp,
        )
    margins = total + compensation
    value_sum = math.fsum(values)
    out = np.zeros(plan.p, dtype=np.float64)
    for t, (term, A) in enumerate(zip(plan.terms, tables, strict=True)):
        share = A.T @ margins[m_off[t] : m_off[t] + sizes[t]]
        if term.raw_read:
            share = share - zero[term.columns] * value_sum
        out[term.columns] = share
    if n_d:
        out[plan.dense_columns] = dense_total + dense_comp
    return out


def _warmup_lookup_tables() -> None:
    """Compile the table sweeps and gathers for the operands an exact-path fit passes.

    Empty operands of the fit's dtypes, layouts and flags: the kernels compile
    without reading a row.  Term codes are int32.
    """
    i32, i64 = np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64)
    f64 = np.zeros(0, dtype=np.float64)
    codes, f64_2d = np.zeros((0, 0), dtype=np.int32), np.zeros((0, 0), dtype=np.float64)
    i64_2d = np.zeros((0, 0), dtype=np.int64)
    frozen = np.zeros((0, 0), dtype=np.float64)
    frozen.setflags(write=False)
    _gather_channels(0, 0, codes, i64_2d, f64, f64_2d)
    _gather_dots(0, 0, codes, i64_2d, f64, f64, f64_2d)
    _hist_columns(i32, i32, 0, f64_2d, f64_2d)
    _acc_columns(i32, i32, f64_2d, f64_2d, np.zeros((0, 0, 0), dtype=np.float64))
    f64_3d = np.zeros((0, 0, 0), dtype=np.float64)
    _gather_sums(0, 0, codes, i64, i64, f64_2d, f64_2d)
    # Warm _row_dots for exact-Hessian layouts: C-contiguous, broadcast read-only, and Fortran-ordered.
    strided = np.broadcast_to(np.zeros((1, 2)), (2, 2))
    for right in (np.zeros((2, 2)), strided, np.zeros((2, 2), order="F")):
        _row_dots(np.zeros((2, 2)), right, np.zeros(2))
    _add_direction_forms(0, 0, f64_3d, 0, f64_2d, False, f64_2d)
    one_set = np.zeros((0, 1), dtype=np.float64)
    _pair_cross(
        0, i32, i32, one_set, f64_2d, f64_2d, 0, 0, 0, 0, False, False, True, f64_3d, 0, 0, False,
    )  # fmt: skip
    _cross_job(
        np.zeros((1, 9), dtype=np.int64), np.zeros(2, dtype=np.int64),
        np.zeros((0, 16), dtype=np.int64), codes, i32, i64, f64,
        np.zeros((1, 4), dtype=np.int64), f64_3d, f64_3d, f64_3d,
    )  # fmt: skip
    _relabelled(f64_2d, i64, 0)
    _same_partition(i32, i64, i32, i64)
    _row_cell_map(i32, i32, 0, i32, i32, 0, 0)
    _joint_cells(i32, i64, 0, i32, i64, 0)
    _first_appearance(i32, 0)
    _first_appearance(i64, 0)
    _margins_sweep(i32, f64, f64, f64, f64)
    _hist_sweep(i32, i32, f64, 0, f64)
    _acc_sweep(i32, i32, f64, f64, i32, i32, 0, f64)
    # Dense blocks reach the sweeps as read-only C views (``_frozen_c``).
    _dense_term_sweep(i32, f64, frozen, f64, f64)
    _dense_moments_sweep(f64, f64, frozen, f64, frozen, f64, f64_2d, f64, f64, True)
    _gather_leverages(
        0, 0, codes, np.zeros(0, dtype=np.bool_), 0.0, f64, i64, i64_2d, f64, i64_2d, f64,
        f64, i64, i32, i32, i64, f64_2d, f64, i64, f64, f64_2d, f64,
    )  # fmt: skip
    _scatter_margins(0, 0, codes, f64, i64, f64, f64, f64_2d, f64, f64)
