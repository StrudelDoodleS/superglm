"""Compact sufficient-statistic assembly for structured systems."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm._blas_threads import pooled_blas_threads
from superglm._group_matrix._group_matrix_algebra import _cross_gram
from superglm._group_matrix._group_matrix_centered import _compensated_add
from superglm._group_matrix._group_matrix_kernels import _dense_small_weighted_moments
from superglm._parallel import (
    fit_pool,
    pool_workers,
    pooled_for,
    resolve_max_memory,
    section_threads,
)
from superglm.factor_smooth_geometry import adjoint_sum_to_zero_blocks
from superglm.group_matrix import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    DiscretizedSSPGroupMatrix,
    FactorSmoothGroupMatrix,
    GroupMatrix,
    RandomEffectGroupMatrix,
)
from superglm.solvers._structured.border import BorderGenerators, reduce_generators
from superglm.solvers._structured.layout import (
    FactorSmoothLeafLayout,
    _validate_structured_inputs,
    build_factor_smooth_leaf_layout,
)
from superglm.solvers._structured.leaf_kernels import (
    _absent_levels,
    _center_pairs,
    _center_rows,
    _center_rows_readonly,
    _coded_rows,
    _crossed_blocks,
    _level_rows,
    _pair_block,
    _pair_sums,
    _segment_means,
    _shifted_sums,
    _sparse_rows,
)
from superglm.solvers._structured.nested import (
    IndicatorCells,
    NestedDataOperator,
    NestedLeafStatistics,
    NestedStructuredLayout,
    _divide_rows,
    _frozen,
)
from superglm.solvers._structured.operators import (
    BlockSymmetricOperator,
    SumToZeroBlockOperator,
)
from superglm.solvers._structured.retired import module_getattr
from superglm.solvers._structured.selection import _parent_codes
from superglm.types import GroupSlice

# The nested row pass's chunk length: its default, and the length its rounding bound
# charges for any shorter chunk (``_nested_pass``).
NOMINAL_CHUNK = 8192
# Minimum dense entries per chunk (``chunk_rows * width``) to pipeline chunks across workers;
# smaller chunks stay on the serial ``syrk`` loop to avoid dispatch overhead and extra buffers.
_PIPELINE_MIN_ENTRIES = 65_536


def leaf_rounding(
    n: int, largest_leaf: int, chunk_size: int = NOMINAL_CHUNK
) -> tuple[float, float]:
    """``(gamma_weight, gamma_scatter)``: a nested row pass's relative rounding of ``n`` rows.

    ``gamma_weight = (n_leaf + 16) eps`` for the leaf sums, ``n_leaf`` the largest leaf's rows
    (16 roundings form one weight), and ``gamma_scatter = (min(n, max(chunk_size,
    NOMINAL_CHUNK)) + 21) eps`` for the within ``syrk`` (Higham 2002, Lemma 3.1 and eq. 3.4).
    The nominal chunk is charged for any shorter one, so the bound, and a rank cut read from
    it, depends on the data alone; a longer chunk is charged its own length. The border bound
    charges their sum on each column's absolute scatter (``nested._border_bound``).
    """
    eps = float(np.finfo(np.float64).eps)
    return (largest_leaf + 16) * eps, (min(n, max(chunk_size, NOMINAL_CHUNK)) + 21) * eps


@dataclass(frozen=True)
class FactorSmoothMomentSystem:
    """Raw FactorSmooth moments and working sums, never factored.

    The moment kernel an ``fs`` fit keeps for operators that only enter traces
    (the REML weight-derivative operators); its factor comes from the leaf
    system (``block_leaves.build_factor_smooth_leaf_system``).
    """

    operator: BlockSymmetricOperator
    xtw_small: NDArray
    xtw_structured: NDArray
    xtwz_small: NDArray
    xtwz_structured: NDArray
    sum_w: float
    sum_wz: float
    dominant_group_index: int
    dominant_group_name: str


@dataclass(frozen=True)
class NestedStructuredSystem:
    """Leaf-form data operator and working sufficient statistics of a nested chain.

    ``operator`` is the unaugmented data operator (``a = w``, deviation
    ``None``) that every signed operator of the fit is built about.  The
    structured vectors are in node order: parent entries are subtree sums of
    the leaf ones (§4), never a row pass.  ``dominant_group_name`` is the leaf,
    for reporting only.
    """

    operator: NestedDataOperator
    xtw_small: NDArray
    xtw_structured: NDArray
    xtwz_small: NDArray
    xtwz_structured: NDArray
    sum_w: float
    sum_wz: float
    chain_group_indices: tuple[int, ...]
    chain_group_names: tuple[str, ...]
    dominant_group_name: str
    # X_b' Wz in the factor's centred coordinates, sum_r (Wz)_r (x_r - c) with
    # c = operator.leaf.center, formed from the row pass's centred rows (None
    # without a right-hand side): the Newton solve's border right-hand side.
    xtwz_small_centred: NDArray | None = None

    def __post_init__(self) -> None:
        for name in ("xtw_small", "xtw_structured", "xtwz_small", "xtwz_structured"):
            object.__setattr__(self, name, _frozen(getattr(self, name), np.float64))
        if self.xtwz_small_centred is not None:
            centred = _frozen(self.xtwz_small_centred, np.float64)
            object.__setattr__(self, "xtwz_small_centred", centred)


@dataclass(frozen=True)
class SumToZeroMomentSystem:
    """Raw all-level ``sz`` moments with public ``K - 1`` transpose products, never factored.

    The moment kernel an ``sz`` fit keeps for operators that only enter
    traces (the REML weight-derivative operators, as ``FactorSmoothMomentSystem``
    for ``fs``); its factor comes from the leaf system and the balance tree
    (``balance_tree.SumToZeroTreeFactor``).
    """

    operator: SumToZeroBlockOperator
    xtw_small: NDArray
    xtw_structured: NDArray
    xtwz_small: NDArray
    xtwz_structured: NDArray
    raw_xtw_structured: NDArray
    sum_w: float
    sum_wz: float
    dominant_group_index: int
    dominant_group_name: str


def _group_rows(matrix: GroupMatrix, rows: NDArray) -> NDArray:
    """``matrix[rows]`` dense; a discretized spline projects only the gathered basis rows.

    Its ``toarray`` projects the whole support table, which for a lossless
    support (one bin per distinct value) costs a table per chunk.
    """
    if isinstance(matrix, DiscretizedSSPGroupMatrix):
        return matrix.B_unique[matrix.bin_idx[rows]] @ matrix.R_inv
    return np.asarray(matrix.row_subset(rows).toarray(), dtype=np.float64)


def _leaf_rows(
    layout: NestedStructuredLayout | FactorSmoothLeafLayout,
    out: NDArray,
    lo: int,
    hi: int,
    center: NDArray,
) -> None:
    """Write the dense border rows ``X_b[leaf_order[lo:hi]] - c`` into ``out`` (``layout.leaf_rows``)."""
    rows = layout.leaf_rows
    # Read-only whatever the caller holds, so the RandomEffect and FactorSmooth
    # leaf passes share one signature of each row kernel.
    center = center.view()
    center.flags.writeable = False
    _coded_rows(
        out,
        rows.codes[lo:hi],
        rows.tables,
        rows.table_start,
        rows.table_width,
        rows.table_column,
        rows.one_hot_width,
        rows.one_hot_column,
        center,
    )
    _uncoded_rows(layout, out, lo, hi, center)


def _uncoded_rows(
    layout: NestedStructuredLayout | FactorSmoothLeafLayout,
    out: NDArray,
    lo: int,
    hi: int,
    center: NDArray,
) -> None:
    """Write into ``out`` the border blocks that ``_coded_rows`` does not handle.

    Covers sparse splines, curves per level, gathered dense blocks, and any
    other block through ``row_subset`` (generic).
    """
    rows = layout.leaf_rows
    for column, matrix, basis in rows.sparse:
        _sparse_rows(out, column, matrix.indptr, matrix.indices, matrix.data, basis, lo, hi, center)
    for column, levels, count, source, basis in rows.curves:
        if isinstance(source, int):
            values = basis[rows.codes[lo:hi, source]]
        else:
            values, zero = np.empty((hi - lo, basis.shape[1])), np.zeros(basis.shape[1])
            # Match ``center``'s read-only flag so ``_sparse_rows`` compiles one signature.
            zero.flags.writeable = False
            _sparse_rows(values, 0, source.indptr, source.indices, source.data, basis, lo, hi, zero)
        _level_rows(out, column, rows.codes[lo:hi], levels, count, values, center)
    order = layout.leaf_order[lo:hi]
    for column, values in rows.gathered:
        stop = column + values.shape[1]
        out[:, column:stop] = values[order] - center[column:stop]
    for column, matrix in rows.generic:
        block = _group_rows(matrix, order)
        stop = column + block.shape[1]
        out[:, column:stop] = block - center[column:stop]


def _indicator_rmatvec(layout: NestedStructuredLayout, values: NDArray) -> NDArray:
    """``X_b' values`` ``(q,)`` on the random-effect border blocks through their own
    transposes, densifying no rows; zero on every other column."""
    out = np.zeros(len(layout.small_indices))
    for cells in layout.sparse_indicators:
        out[cells.columns] = layout.small_matrices[cells.block].rmatvec(values)
    return out


def nested_prior_statistics(
    layout: NestedStructuredLayout,
    prior_weights: NDArray | None,
    *,
    chunk_size: int = NOMINAL_CHUNK,
) -> tuple[NDArray, BorderGenerators | None]:
    """The border centre ``c0`` and the structural null generators for these prior weights.

    Every border column that is not one-hot is centred on its shifted
    prior-weighted mean ``c0_j = x_ref,j + sum_r omega_r (x_rj - x_ref,j) /
    sum_r omega_r`` (``x_ref`` the first row in leaf order with ``omega > 0``),
    from the row pass's own rows in fixed order (``_prior_center``). The rule
    is chosen by type, never by value: it is shift-equivariant to one rounding
    and a column constant on its weighted rows centres to exact zeros.
    One-hot columns keep 0. Also returns the exact null generators of the
    border's data part (``_border_generators``). ``None`` prior weights are
    unit weights.

    Cache (``NestedStructuredLayout.prior_cache``): owner and lifetime the
    layout; keyed by the prior weights (identity or exact equality with a
    read-only copy), at most two entries; nothing else invalidates an entry.
    """
    n = len(layout.leaf_order)
    weights = np.ones(n) if prior_weights is None else np.asarray(prior_weights, dtype=np.float64)
    if weights.shape != (n,):
        raise ValueError("prior_weights must match the design rows.")
    for source, held, center, generators in layout.prior_cache:
        if source is weights or np.array_equal(held, weights):
            return center, generators
    held = np.array(weights, dtype=np.float64, copy=True)
    held.setflags(write=False)
    center = _prior_center(layout, held, chunk_size)
    generators = _border_generators(layout, held)
    layout.prior_cache.insert(0, (weights, held, center, generators))
    del layout.prior_cache[2:]
    return center, generators


def _prior_center(layout: NestedStructuredLayout, weights: NDArray, chunk_size: int) -> NDArray:
    """The centre ``c0`` ``(q,)`` of the border columns (``nested_prior_statistics``).

    A coded block (a discretized spline's support table) takes the shifted sum
    on its compact form (Li & Wood 2020, Algorithm 0): ``sum_r omega_r (x_r -
    x_ref) = sum_b Omega_b (T_b - T_ref)``, ``m`` terms instead of ``n``, with
    ``Omega_b`` rounding at ``gamma_(n_b)`` (Higham 2002, Lemma 3.1), the same
    order of bound. Every other dense block takes the serial row pass in leaf
    order.
    """
    center = np.zeros(len(layout.small_indices))
    dense_columns = np.flatnonzero(~layout.indicator_columns)
    width = len(dense_columns)
    if width:
        omega = weights[layout.leaf_order]
        positive = np.flatnonzero(omega > 0.0)
        if not positive.size:
            raise ValueError("prior weights must contain a positive entry.")
        zero = np.zeros(width)
        # Match ``_leaf_rows``'s read-only centre so the kernels compile one signature.
        zero.flags.writeable = False
        reference = np.empty((1, width))
        first = int(positive[0])
        _leaf_rows(layout, reference, first, first + 1, zero)
        total = np.zeros(width)
        leaf_rows = layout.leaf_rows
        if leaf_rows.sparse or leaf_rows.curves or leaf_rows.gathered or leaf_rows.generic:
            # coded columns stay exact zeros here; their sums are replaced below
            buffer = np.zeros((min(chunk_size, len(omega)), width))
            for lo in range(0, len(omega), chunk_size):
                hi = min(lo + chunk_size, len(omega))
                rows = buffer[: hi - lo]
                _uncoded_rows(layout, rows, lo, hi, zero)
                _shifted_sums(rows, omega[lo:hi], reference[0], total)
        stops = np.append(leaf_rows.table_start, leaf_rows.tables.size)[1:]
        masses = _table_masses(layout, weights, omega, stops)
        for block, (start, stop) in enumerate(zip(leaf_rows.table_start, stops, strict=True)):
            column, block_width = leaf_rows.table_column[block], leaf_rows.table_width[block]
            table = leaf_rows.tables[start:stop].reshape(-1, block_width)
            reference_bin = leaf_rows.codes[first, block]
            shift = (table - table[reference_bin]) * masses[block][:, None]
            total[column : column + block_width] = np.sum(shift, axis=0)
        center[dense_columns] = reference[0] + total / float(np.sum(omega))
    offset = 0
    for matrix in layout.small_matrices:
        width = matrix.shape[1]
        if isinstance(matrix, CategoricalGroupMatrix):
            center[offset : offset + width] = 0.0
        offset += width
    center.setflags(write=False)
    return center


def _table_masses(
    layout: NestedStructuredLayout, weights: NDArray, omega: NDArray, stops: NDArray
) -> tuple[NDArray, ...]:
    """Each coded block's prior weight per bin, ``Omega_b = sum_{r: bin b} omega_r`` (``_prior_center``).

    Summed in leaf order (``np.bincount``, serial).  Cache contract: a slot of
    the lineage cache (``layout.lineage_cache``, shared by every lambda
    rebuild of the design, which passes the bin codes through unchanged),
    keyed by the leaf-ordered codes array itself (``LeafRows.codes``, a
    lineage entry) and the prior weights (held as a read-only copy, matched
    by identity or exact equality), at most two entries.  Bin codes and prior
    weights are fixed for a design, so nothing else invalidates an entry; no
    working weight, lambda, basis or penalty enters one.
    """
    rows = layout.leaf_rows
    slot = layout.lineage_cache.setdefault(("nested_slot", "prior_mass"), [])
    for codes, source, held, masses in slot:
        if codes is rows.codes and (source is weights or np.array_equal(held, weights)):
            return masses
    sizes = (stops - rows.table_start) // np.maximum(rows.table_width, 1)
    masses = tuple(
        np.bincount(rows.codes[:, block], weights=omega, minlength=int(size))
        for block, size in enumerate(sizes)
    )
    held = np.array(weights, dtype=np.float64, copy=True)
    held.setflags(write=False)
    slot.insert(0, (rows.codes, weights, held, masses))
    del slot[2:]
    return masses


def _border_generators(
    layout: NestedStructuredLayout | FactorSmoothLeafLayout, weights: NDArray
) -> BorderGenerators | None:
    """The exact null generators of the border's data part, by term type.

    A ``RandomEffectGroupMatrix`` border block is complete, so its block sum is
    the eliminated intercept column: an exact null for any working weights.
    Each pair of border random-effect blocks whose codes nest adds, per parent
    level, the parent indicator minus its children's. Both are restricted to
    levels with positive prior exposure; ``reduce_generators`` keeps an
    independent set. ``None`` without a random-effect border block.
    """
    blocks, offset = [], 0
    for block, matrix in enumerate(layout.small_matrices):
        width = matrix.shape[1]
        if isinstance(matrix, RandomEffectGroupMatrix):
            blocks.append(
                (layout.local_groups[block].name, np.arange(offset, offset + width), matrix)
            )
        offset += width
    if not blocks:
        return None
    exposure = np.zeros(offset)
    for _, columns, matrix in blocks:
        exposure[columns] = np.bincount(matrix.codes, weights=weights, minlength=len(columns))
    # Generators live on levels with positive prior exposure; a level without
    # any is an exactly zero column, decoupled, with an exact-zero coefficient.
    exposed = exposure > 0.0
    candidates, labels = [], []
    for name, columns, _ in blocks:
        vector = np.zeros(offset)
        vector[columns[exposed[columns]]] = 1.0
        if np.any(vector):
            candidates.append(vector)
            labels.append(f"{name}: the sum of its exposed levels")
    for child_name, child_columns, child in blocks:
        for parent_name, parent_columns, parent in blocks:
            if parent is child:
                continue
            codes = _parent_codes(child.codes, parent.codes, len(child_columns))
            if codes is None:
                continue
            for level in np.flatnonzero(exposed[parent_columns]):
                vector = np.zeros(offset)
                vector[parent_columns[level]] = 1.0
                children = child_columns[codes == level]
                vector[children[exposed[children]]] = -1.0
                candidates.append(vector)
                labels.append(f"{parent_name}[{level}] minus its {child_name} levels")
    if not candidates:
        return None
    return reduce_generators(np.column_stack(candidates), exposure, tuple(labels))


def _centered_leaf_pass(
    layout: NestedStructuredLayout,
    weights: NDArray,
    leaf_magnitude: NDArray,
    mean: NDArray | None,
    chunk_size: int,
    border_center: NDArray,
    rhs: NDArray | None = None,
    error: NDArray | None = None,
) -> tuple[NDArray, NDArray, NDArray, NDArray | None, NDArray | None, NDArray]:
    """Leaf means, centred within-leaf scatter, absolute mass and deviations in one row pass.

    Also returns ``sum_r rhs_r (x_r - c)`` (with ``rhs``) and ``sum_r a_r (x_r - c)`` on the dense
    columns, from border rows in leaf order, chunked by ``chunk_size`` about ``border_center``.
    Without ``mean`` (data pass) leaf centres use ``|a|`` weights and the carried deviation is
    ``delta_l = -2 sum_{r: a_r < 0} |a_r| (x_r - mu_l)`` (``None`` without negative rows); cut
    leaves are combined by ``_combine_leaf_pieces``. With ``mean`` it forms
    ``dev_l = sum_r a_r (x_r - m_l)``. The scatter is ``P'P - N'N`` per chunk (``_root_scatter``),
    never a raw-moment subtraction, compensated and symmetrized; the absolute mass is
    ``sum_r e_r (x_rj - m_lj)^2``, ``e_r`` from ``error`` (``|a|`` by default). Random-effect
    border blocks are summed by pair; a given ``mean`` must vanish off each leaf's levels.
    """
    n = len(weights)
    order, starts = layout.leaf_order, layout.leaf_starts
    present = np.flatnonzero(np.diff(starts))
    edges = np.append(starts[present], n)
    indicators, sparse = layout.sparse_indicators, layout.indicator_columns
    # the pass's own column order: the dense columns, then the sparse indicator blocks
    columns = np.concatenate((np.flatnonzero(~sparse), np.flatnonzero(sparse)))
    q, width, center = len(columns), int(np.count_nonzero(~sparse)), border_center[~sparse]
    data_pass = mean is None
    # A data pass centres a leaf-level border's weighted rows on their own value, to
    # exact zeros: with finite weights the dense scatter is exactly zero, not formed.
    flat = data_pass and layout.leaf_level_border and bool(np.all(np.isfinite(weights)))
    given_mean = None
    if mean is None:
        mean = np.zeros((len(leaf_magnitude), q))
        deviation = np.zeros_like(mean)
    else:
        given_mean = np.asarray(mean, dtype=np.float64)
        mean = given_mean[:, columns]
        deviation = np.zeros_like(mean)
    within = np.zeros((q, q))
    compensation = np.zeros_like(within)
    absolute = np.zeros(q)
    ordered = weights[order]
    # the caller's error scale in leaf order; without one each row is charged |a|
    error_ordered = None if error is None else np.asarray(error, np.float64)[order]
    rhs_sums = None if rhs is None else np.zeros(width)
    rhs_ordered = None if rhs is None else np.asarray(rhs, dtype=np.float64)[order]
    # X_b'a on the dense columns in the factor's centred coordinates, as rhs_sums
    weight_sums = np.zeros(width)
    no_shift = np.zeros(width)
    no_rows = np.zeros((0, width))
    pieces: list[tuple] = []
    starts_list = list(range(0, n, chunk_size))
    leaf_rows = layout.leaf_rows
    chunk_rows = min(chunk_size, n)
    max_chunk_leaves = min(len(present), chunk_rows)
    indicator_bytes = (
        max_chunk_leaves * q * 8 + (chunk_rows + 1) * (width + 3) * 8 if indicators else 0
    )
    curve_width = max((basis.shape[1] for *_, basis in leaf_rows.curves), default=0)
    item_bytes = (
        ((2 + int(q > width)) * width + curve_width) * chunk_rows * 8
        + 8 * q * q
        + max_chunk_leaves * width * 8
        + indicator_bytes
    )
    workers = 1
    if (
        len(starts_list) >= 2
        and width > 0
        and chunk_rows * width >= _PIPELINE_MIN_ENTRIES
        and not leaf_rows.generic
    ):
        admitted = min(pool_workers(len(starts_list), item_bytes), section_threads())
        budget_cap = max(1, (resolve_max_memory() // 4) // max(item_bytes, 1))
        workers = min(admitted, budget_cap)
    if workers > 1:
        _pipelined_leaf_chunks(
            layout,
            starts_list,
            chunk_size,
            n,
            present,
            edges,
            indicators,
            q,
            width,
            center,
            data_pass,
            flat,
            ordered,
            leaf_magnitude,
            error_ordered,
            rhs_ordered,
            mean,
            within,
            compensation,
            absolute,
            deviation,
            rhs_sums,
            weight_sums,
            no_shift,
            no_rows,
            pieces,
            workers,
            item_bytes,
        )
    else:
        rows_buffer = np.empty((chunk_rows, width))
        split_buffer = np.empty_like(rows_buffer)
        # a x for the indicator blocks' cross products, which only they read
        weighted_buffer = np.empty_like(rows_buffer) if q > width else np.zeros((0, width))
        for lo in starts_list:
            hi = min(lo + chunk_size, n)
            # the present leaves with rows in [lo, hi) and their segments of the chunk
            span = slice(np.searchsorted(edges, lo, side="right") - 1, np.searchsorted(edges, hi))
            leaves, begin, end = present[span], edges[span], edges[span.start + 1 : span.stop + 1]
            segment = np.maximum(begin, lo) - lo
            counts = np.minimum(end, hi) - lo - segment
            cut = (begin < lo) | (end > hi)
            bounds = np.append(segment, hi - lo)
            centered, split = rows_buffer[: hi - lo], split_buffer[: hi - lo]
            weighted = weighted_buffer[: hi - lo]
            _leaf_rows(layout, centered, lo, hi, center)
            if rhs_sums is not None and rhs_ordered is not None:
                # the border's normal-equations right-hand side in the factor's
                # centred coordinates, from these rows before any other centring
                _shifted_sums(centered, rhs_ordered[lo:hi], no_shift, rhs_sums)
            a = ordered[lo:hi]
            _shifted_sums(centered, a, no_shift, weight_sums)
            magnitude = np.abs(a)
            error_chunk = magnitude if error_ordered is None else error_ordered[lo:hi]
            # exact-zero skip: a chunk without a negative row adds nothing to delta
            signed_chunk = data_pass and bool(np.any(a < 0.0))
            if data_pass:
                # each segment's first weighted row (any row of a segment without one)
                nonzero = np.append(np.flatnonzero(a), len(a))
                first_weighted = nonzero[np.searchsorted(nonzero, segment)]
                reference = np.minimum(first_weighted, segment + counts - 1)
                # a cut leaf's piece is centred on the |a|-mean of its own rows
                total = np.where(cut, np.add.reduceat(magnitude, segment), leaf_magnitude[leaves])
                means = np.empty((len(leaves), width))
                _segment_means(centered, magnitude, bounds, reference, total, means)
                mean[leaves, :width] = means
                _indicator_means(
                    indicators,
                    mean,
                    width,
                    lo,
                    magnitude,
                    leaves,
                    segment,
                    counts,
                    reference,
                    total,
                )
            else:
                means = mean[leaves, :width]
            sums = no_rows if data_pass else np.zeros((len(leaves), width))
            negative = np.zeros((len(leaves), width)) if signed_chunk else no_rows
            positive, negatives = _center_rows(
                centered, weighted, split, a, error_chunk, bounds, means, absolute, sums, negative
            )
            dense = (
                np.zeros((width, width))
                if flat
                else _root_scatter(split[:positive], split[len(split) - negatives :])
            )
            scatter, owner, column, pair_deviation, mass = _indicator_pairs(
                indicators, mean, width, lo, leaves, bounds, a, error_chunk, weighted
            )
            if indicators and not data_pass:
                # a cut piece may miss levels of its leaf that the given mean is not zero on
                owner, column, pair_deviation, mass = _absent_pairs(
                    scatter,
                    mean,
                    width,
                    leaves,
                    bounds,
                    np.flatnonzero(cut),
                    (owner, column, pair_deviation, mass),
                    a,
                    error_chunk,
                    weighted,
                )
            _compensated_add(within, compensation, _chunk_scatter(dense, scatter))
            absolute[width:] += np.bincount(column, weights=mass, minlength=q - width)
            if not data_pass:
                deviation[leaves, :width] += sums
                deviation[leaves[owner], width + column] += pair_deviation[:, 0]
                continue
            # the carried deviation of every segment about its own centre, -2 sum
            # over its negative rows of |a| (x - mu)
            piece_deviation = np.zeros((len(leaves), q))
            negative_mass = np.zeros(len(leaves))
            if signed_chunk:
                negative_weight = np.maximum(-a, 0.0)
                piece_deviation[:, :width] = -2.0 * negative
                piece_deviation[owner, width + column] = -2.0 * pair_deviation[:, 2]
                negative_mass = np.add.reduceat(negative_weight, segment)
                deviation[leaves[~cut]] = piece_deviation[~cut]
            if not np.any(cut):
                continue
            # a cut segment (the chunk's first or last) keeps its signed and absolute
            # weights W_p, A_p, its centre mu_p, E_p = sum e, t_p = sum e (x - mu_p),
            # its deviation and negative mass for the combination
            cut_index = np.flatnonzero(cut)
            residual_cut = np.zeros((len(cut_index), q))
            for position, index in enumerate(cut_index):
                rows = slice(segment[index], segment[index] + counts[index])
                residual_cut[position, :width] = error_chunk[rows] @ centered[rows]
            in_cut = cut[owner]
            position = (np.cumsum(cut) - 1)[owner[in_cut]]
            residual_cut[position, width + column[in_cut]] = pair_deviation[in_cut, 1]
            pieces.append(
                (
                    leaves[cut],
                    np.add.reduceat(a, segment)[cut],
                    total[cut],
                    mean[leaves[cut]],
                    np.add.reduceat(error_chunk, segment)[cut],
                    residual_cut,
                    piece_deviation[cut],
                    negative_mass[cut],
                )
            )
    if pieces:
        _combine_leaf_pieces(
            pieces, leaf_magnitude, mean, within, compensation, absolute, deviation
        )
    layout_order = np.argsort(columns)
    return (
        # a signed pass only reads the means it was given, so they come back as
        # given: the operator then shares its factor's frozen means (bitwise
        # equal by construction) instead of keeping a (K, q) copy of them
        mean[:, layout_order] if given_mean is None else given_mean,
        0.5 * (within + within.T)[np.ix_(layout_order, layout_order)],
        absolute[layout_order],
        None if data_pass and not np.any(deviation) else deviation[:, layout_order],
        rhs_sums,
        weight_sums,
    )


def _pipelined_leaf_chunks(
    layout: NestedStructuredLayout,
    starts_list: list[int],
    chunk_size: int,
    n: int,
    present: NDArray,
    edges: NDArray,
    indicators: tuple[IndicatorCells, ...],
    q: int,
    width: int,
    center: NDArray,
    data_pass: bool,
    flat: bool,
    ordered: NDArray,
    leaf_magnitude: NDArray,
    error_ordered: NDArray | None,
    rhs_ordered: NDArray | None,
    mean: NDArray,
    within: NDArray,
    compensation: NDArray,
    absolute: NDArray,
    deviation: NDArray,
    rhs_sums: NDArray | None,
    weight_sums: NDArray,
    no_shift: NDArray,
    no_rows: NDArray,
    pieces: list[tuple],
    workers: int,
    item_bytes: int,
) -> None:
    """Run independent chunk gather/scatter work in bounded windows and reduce in chunk order.

    Workers write only chunk-private buffers (never shared ``mean`` or accumulators) and drop
    ``split``/``weighted`` before returning. The caller reduces each window in exact chunk order
    for continuous shifted sums, compensated scatter, leaf means, deviations and cut-leaf pieces.
    """
    kernels: list = [_coded_rows, _center_rows_readonly]
    if data_pass:
        kernels.append(_segment_means)
    exact_curves = any(not isinstance(source, int) for *_, source, _ in layout.leaf_rows.curves)
    if layout.leaf_rows.sparse or exact_curves:
        kernels.append(_sparse_rows)
    if layout.leaf_rows.curves:
        kernels.append(_level_rows)
    if indicators:
        kernels.extend((_pair_sums, _center_pairs, _pair_block))
        if len(indicators) > 1:
            kernels.append(_crossed_blocks)
    kernel_tuple = tuple(kernels)
    no_cut_pos = np.empty(0, dtype=np.int64)
    no_cut_res = np.zeros((0, width))
    chunk_rows = min(chunk_size, n)
    # Fixed per-slot scratch reused across windows so chunks never churn mmap/munmap.
    rows_slots = [np.empty((chunk_rows, width)) for _ in range(workers)]
    split_slots = [np.empty((chunk_rows, width)) for _ in range(workers)]
    weighted_slots = [
        np.empty((chunk_rows, width)) if q > width else no_rows for _ in range(workers)
    ]

    def chunk_work(slot_and_lo: tuple[int, int]) -> tuple:
        slot, lo = slot_and_lo
        hi = min(lo + chunk_size, n)
        m = hi - lo
        span = slice(np.searchsorted(edges, lo, side="right") - 1, np.searchsorted(edges, hi))
        leaves, begin, end = present[span], edges[span], edges[span.start + 1 : span.stop + 1]
        segment = np.maximum(begin, lo) - lo
        counts = np.minimum(end, hi) - lo - segment
        cut = (begin < lo) | (end > hi)
        bounds = np.append(segment, m)
        centered = rows_slots[slot][:m]
        _leaf_rows(layout, centered, lo, hi, center)
        a = ordered[lo:hi]
        magnitude = np.abs(a)
        error_chunk = magnitude if error_ordered is None else error_ordered[lo:hi]
        signed_chunk = data_pass and bool(np.any(a < 0.0))
        local_rows = np.arange(len(leaves))
        if data_pass:
            nonzero = np.append(np.flatnonzero(a), len(a))
            first_weighted = nonzero[np.searchsorted(nonzero, segment)]
            reference = np.minimum(first_weighted, segment + counts - 1)
            total = np.where(cut, np.add.reduceat(magnitude, segment), leaf_magnitude[leaves])
            means = np.empty((len(leaves), width), dtype=np.float64)
            _segment_means(centered, magnitude, bounds, reference, total, means)
            if indicators:
                chunk_mean = np.zeros((len(leaves), q), dtype=np.float64)
                chunk_mean[:, :width] = means
                _indicator_means(
                    indicators,
                    chunk_mean,
                    width,
                    lo,
                    magnitude,
                    leaves,
                    segment,
                    counts,
                    reference,
                    total,
                    target_rows=local_rows,
                )
            else:
                chunk_mean = means
        else:
            total = None
            chunk_mean = mean[leaves] if indicators else mean[leaves, :width]
            means = np.ascontiguousarray(mean[leaves, :width]) if indicators else chunk_mean
        sums = no_rows if data_pass else np.zeros((len(leaves), width))
        negative = np.zeros((len(leaves), width)) if signed_chunk else no_rows
        has_cut = data_pass and bool(np.any(cut))
        if has_cut:
            cut_pos = np.where(cut, np.cumsum(cut, dtype=np.int64) - 1, -1)
            cut_res_dense = np.zeros((int(np.count_nonzero(cut)), width))
        else:
            cut_pos = no_cut_pos
            cut_res_dense = no_cut_res
        chunk_absolute = np.zeros(width)
        split = split_slots[slot][:m]
        weighted = weighted_slots[slot][:m] if q > width else no_rows
        positive, negatives = _center_rows_readonly(
            centered,
            weighted,
            split,
            a,
            error_chunk,
            bounds,
            means,
            chunk_absolute,
            sums,
            negative,
            cut_pos,
            cut_res_dense,
        )
        dense = (
            np.zeros((width, width))
            if flat
            else _root_scatter_dot(split[:positive], split[m - negatives :])
        )
        if indicators:
            scatter, owner, column, pair_deviation, mass = _indicator_pairs(
                indicators,
                chunk_mean,
                width,
                lo,
                leaves,
                bounds,
                a,
                error_chunk,
                weighted,
                target_rows=local_rows,
            )
            if not data_pass:
                owner, column, pair_deviation, mass = _absent_pairs(
                    scatter,
                    chunk_mean,
                    width,
                    leaves,
                    bounds,
                    np.flatnonzero(cut),
                    (owner, column, pair_deviation, mass),
                    a,
                    error_chunk,
                    weighted,
                    target_rows=local_rows,
                )
        else:
            scatter = np.zeros((0, q))
            owner = np.empty(0, np.intp)
            column = np.empty(0, np.intp)
            pair_deviation = np.empty((0, 3))
            mass = np.empty(0)
        chunk_scatter = _chunk_scatter(dense, scatter)
        return (
            lo,
            hi,
            leaves,
            segment,
            cut,
            a,
            error_chunk,
            signed_chunk,
            centered,
            chunk_scatter,
            owner,
            column,
            pair_deviation,
            mass,
            chunk_mean,
            sums,
            negative,
            chunk_absolute,
            total,
            cut_res_dense,
        )

    with fit_pool(), pooled_blas_threads():
        for window_starts in itertools.batched(starts_list, workers):
            results = pooled_for(
                chunk_work,
                list(enumerate(window_starts)),
                item_bytes,
                max_workers=workers,
                kernels=kernel_tuple,
                long_items=True,
            )
            for idx in range(len(results)):
                (
                    lo,
                    hi,
                    leaves,
                    segment,
                    cut,
                    a,
                    error_chunk,
                    signed_chunk,
                    centered,
                    chunk_scatter,
                    owner,
                    column,
                    pair_deviation,
                    mass,
                    chunk_mean,
                    sums,
                    negative,
                    chunk_absolute,
                    total,
                    cut_res_dense,
                ) = results[idx]
                results[idx] = None
                if rhs_sums is not None and rhs_ordered is not None:
                    _shifted_sums(centered, rhs_ordered[lo:hi], no_shift, rhs_sums)
                _shifted_sums(centered, a, no_shift, weight_sums)
                if data_pass:
                    if indicators:
                        mean[leaves] = chunk_mean
                    else:
                        mean[leaves, :width] = chunk_mean
                _compensated_add(within, compensation, chunk_scatter)
                absolute[:width] += chunk_absolute
                if indicators:
                    absolute[width:] += np.bincount(column, weights=mass, minlength=q - width)
                if not data_pass:
                    deviation[leaves, :width] += sums
                    if indicators:
                        deviation[leaves[owner], width + column] += pair_deviation[:, 0]
                    continue
                piece_deviation = np.zeros((len(leaves), q))
                negative_mass = np.zeros(len(leaves))
                if signed_chunk:
                    negative_weight = np.maximum(-a, 0.0)
                    piece_deviation[:, :width] = -2.0 * negative
                    if indicators:
                        piece_deviation[owner, width + column] = -2.0 * pair_deviation[:, 2]
                    negative_mass = np.add.reduceat(negative_weight, segment)
                    deviation[leaves[~cut]] = piece_deviation[~cut]
                if not np.any(cut):
                    continue
                residual_cut = np.zeros((cut_res_dense.shape[0], q))
                residual_cut[:, :width] = cut_res_dense
                if indicators:
                    in_cut = cut[owner]
                    position = (np.cumsum(cut) - 1)[owner[in_cut]]
                    residual_cut[position, width + column[in_cut]] = pair_deviation[in_cut, 1]
                pieces.append(
                    (
                        leaves[cut],
                        np.add.reduceat(a, segment)[cut],
                        total[cut],
                        chunk_mean[cut] if indicators else mean[leaves[cut]],
                        np.add.reduceat(error_chunk, segment)[cut],
                        residual_cut,
                        piece_deviation[cut],
                        negative_mass[cut],
                    )
                )


def _root_scatter_dot(positive: NDArray, negative: NDArray) -> NDArray:
    """``P'P - N'N`` via GIL-releasing ``np.dot``, upper triangle mirrored, for worker threads."""
    width = positive.shape[1]
    if not width:
        return np.zeros((0, 0))
    upper = np.triu(np.dot(positive.T, positive)) if positive.shape[0] else np.zeros((width, width))
    if negative.shape[0]:
        upper = upper - np.triu(np.dot(negative.T, negative))
    return upper + np.triu(upper, 1).T


def _root_scatter(positive: NDArray, negative: NDArray) -> NDArray:
    """``P'P - N'N`` ``(q, q)`` by BLAS ``syrk``, its upper triangle mirrored.

    ``P`` and ``N`` hold ``sqrt(|a_r|) (x_r - m)`` for the rows of positive and
    negative weight. Each entry is within ``gamma_(m+5) sum_r |a_r| |x_ri|
    |x_rj|`` of the exact scatter (Higham 2002, Lemma 3.1 and eq. 3.4). A
    column zero on every weighted row keeps an exactly zero row and column.
    With no dense column no BLAS call is made (``syrk`` rejects a zero
    leading dimension); an operand without rows adds the exact zero and is
    not formed.
    """
    width = positive.shape[1]
    if not width:
        return np.zeros((0, 0))
    syrk = scipy.linalg.get_blas_funcs("syrk", (positive,))
    upper = syrk(1.0, positive.T) if positive.shape[0] else np.zeros((width, width))
    if negative.shape[0]:
        upper = upper - syrk(1.0, negative.T)
    return upper + np.triu(upper, 1).T


def _chunk_scatter(dense: NDArray, scatter: NDArray) -> NDArray:
    """A chunk's ``sum_r a_r x_r x_r'`` on ``[dense | indicator]``.

    ``dense`` is the dense columns' block (``_root_scatter``) and ``scatter``
    the indicator columns' rows (``_indicator_pairs``); without any the dense
    block is the whole product.
    """
    if not scatter.shape[0]:
        return dense
    width = len(dense)
    return np.block([[dense, scatter[:, :width].T], [scatter]])


def _indicator_means(
    indicators: tuple[IndicatorCells, ...],
    mean: NDArray,
    width: int,
    lo: int,
    a: NDArray,
    leaves: NDArray,
    segment: NDArray,
    counts: NDArray,
    reference: NDArray,
    total: NDArray,
    *,
    target_rows: NDArray | None = None,
) -> None:
    """Write a chunk's segment means of the sparse indicator columns into ``mean[:, width:]``.

    The shifted form of the dense columns, on the segment's cells: about its
    reference row, whose level carries ``1 - sum_{r off that level} a_r / W``
    and every other level ``sum_{r on it} a_r / W`` (0 where ``W == 0``), so a
    level constant on the segment's weighted rows gives exactly 1 or 0.  The
    chunk's cells are those of its consecutive leaves, one contiguous run.
    """
    dest = leaves if target_rows is None else target_rows
    offset = width
    for cells in indicators:
        own = cells.row_cell[lo : lo + len(a)]
        first, stop = cells.start[leaves[0]], cells.start[leaves[-1] + 1]
        cell = np.arange(first, stop)
        owner = np.repeat(np.arange(len(leaves)), cells.start[leaves + 1] - cells.start[leaves])
        taken = own >= 0
        level_sum = np.bincount(own[taken] - first, weights=a[taken], minlength=stop - first)
        reference_cell = own[reference]
        off_reference = np.add.reduceat(a * (own != np.repeat(reference_cell, counts)), segment)
        on_reference = cell == reference_cell[owner]
        shift = np.where(on_reference, -off_reference[owner], level_sum)
        weight = total[owner]
        ratio = np.divide(shift, weight, out=np.zeros(len(cell)), where=weight != 0.0)
        mean[dest[owner], offset + cells.level[cell]] = np.where(
            weight != 0.0, on_reference + ratio, 0.0
        )
        offset += len(cells.columns)


def _indicator_pairs(
    indicators: tuple[IndicatorCells, ...],
    mean: NDArray,
    width: int,
    lo: int,
    leaves: NDArray,
    bounds: NDArray,
    a: NDArray,
    error: NDArray,
    weighted: NDArray,
    *,
    target_rows: NDArray | None = None,
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """A chunk's statistics of the sparse indicator columns, from its (leaf, level) pair sums.

    Within a segment the rows of one pair share their centred indicator row, so each row is added
    once to its pair (``leaf_kernels._pair_sums``) and every sum over rows follows from the pairs:
    no row is written once per level its leaf meets. The pairs are those the chunk's rows take, so
    the dense scratch has at most a row per row of the chunk; a level of a cut leaf that its piece
    does not meet is the caller's (``_absent_pairs``). Returns ``scatter``
    ``(indicator columns, q)``, their rows of ``sum_r a_r (x_r - m)(x_r - m)'``, and per pair its
    segment ``owner``, its ``column`` among the indicator columns, ``deviation`` ``(pairs, 3)`` the
    segment's ``sum_r v_r (x_rj - m_j)`` for ``v = a``, ``error`` and ``max(-a, 0)``, and ``mass``
    ``sum_r error_r (x_rj - m_j)^2``.
    """
    dest = leaves if target_rows is None else target_rows
    scatter = np.zeros((mean.shape[1] - width, mean.shape[1]))
    segments = np.arange(len(leaves))
    held: list[tuple[NDArray, NDArray, NDArray, NDArray]] = []
    parts = [(np.empty(0, np.intp), np.empty(0, np.intp), np.empty((0, 3)), np.empty(0))]
    offset = 0
    for cells in indicators:
        # the chunk's pairs: the cells its rows take, sorted by leaf, then level;
        # a row with no level marks the entry after the touched leaves' cells
        first = cells.start[leaves[0]]
        span = np.append(cells.start[leaves], cells.start[leaves[-1] + 1]) - first
        cell = np.maximum(cells.row_cell[lo : lo + len(a)] - first, -1)
        taken = np.zeros(span[-1] + 1, dtype=bool)
        taken[cell] = True
        none, taken[-1] = taken[-1], False
        position = np.cumsum(taken) - 1
        position[-1] = -1
        own, pair_bounds = position[cell], position[span - 1] + 1
        owner = np.repeat(segments, np.diff(pair_bounds))
        column = offset + cells.level[first + np.flatnonzero(taken)]
        m = mean[dest[owner], width + column]
        # a spare row for each segment with rows of no level; the others share a row of zeros
        spares, spare = 0, np.full(len(leaves), len(column))
        if none:
            lacking = np.logical_or.reduceat(own < 0, bounds[:-1])
            spares = int(np.count_nonzero(lacking))
            spare = len(column) + np.where(lacking, np.cumsum(lacking) - 1, spares)
        sums = np.zeros((len(column) + spares + 1, width + 3))
        _pair_sums(own, bounds, spare, a, error, weighted, sums)
        deviation, mass = np.empty((len(column), 3)), np.empty(len(column))
        _center_pairs(sums, pair_bounds, spare, column, m, deviation, mass, scatter)
        weight = np.ascontiguousarray(sums[:, width])
        _pair_block(pair_bounds, spare, column, m, weight, width, scatter)
        for other in held:
            _crossed_blocks(bounds, a, *other, own, pair_bounds, column, m, width, scatter)
        held.append((own, pair_bounds, column, m))
        parts.append((owner, column, deviation, mass))
        offset += len(cells.columns)
    owner, column, deviation, mass = (np.concatenate(values) for values in zip(*parts, strict=True))
    return scatter, owner, column, deviation, mass


def _absent_pairs(
    scatter: NDArray,
    mean: NDArray,
    width: int,
    leaves: NDArray,
    bounds: NDArray,
    pieces: NDArray,
    pairs: tuple[NDArray, NDArray, NDArray, NDArray],
    a: NDArray,
    error: NDArray,
    weighted: NDArray,
    *,
    target_rows: NDArray | None = None,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Add to a chunk's ``pairs`` the indicator columns that none of a cut piece's rows takes.

    Such a column has ``x = 0`` on every row of the piece, so its centred
    value is the stored ``-m``: the pair's sums are ``-m`` times the piece's
    own (``sum a``, ``sum error``, ``sum max(-a, 0)``), its mass ``m^2 sum
    error``, and its row and column of the scatter ``-m`` times the piece's
    ``sum_r a_r (x_r - m)`` (``leaf_kernels._absent_levels``), each product
    weight first.  ``pieces`` are the segments a chunk edge cut, and ``pairs``
    what ``_indicator_pairs`` returned after ``scatter``, which gains the
    rows and columns.  For a signed pass about given means: a data pass
    centres a piece on its own rows, whose mean is zero on such a column.
    """
    dest = leaves if target_rows is None else target_rows
    owner, column, deviation, mass = pairs
    for index in pieces:
        mine = owner == index
        shift = -mean[dest[index], width:]
        shift[column[mine]] = 0.0
        absent = np.flatnonzero(shift)
        if not absent.size:
            continue
        rows = slice(bounds[index], bounds[index + 1])
        totals = np.array([np.sum(a[rows]), np.sum(error[rows]), np.sum(np.maximum(-a[rows], 0.0))])
        piece = np.zeros(mean.shape[1])
        piece[:width] = np.sum(weighted[rows], axis=0)
        piece[width + column[mine]] = deviation[mine, 0]
        piece[width + absent] = totals[0] * shift[absent]
        _absent_levels(absent, shift, piece, width, scatter)
        owner = np.concatenate((owner, np.full(len(absent), index)))
        column = np.concatenate((column, absent))
        deviation = np.concatenate((deviation, np.outer(shift[absent], totals)))
        mass = np.concatenate((mass, totals[1] * shift[absent] * shift[absent]))
    return owner, column, deviation, mass


def _combine_leaf_pieces(
    pieces: list[tuple],
    leaf_magnitude: NDArray,
    mean: NDArray,
    within: NDArray,
    compensation: NDArray,
    absolute: NDArray,
    deviation: NDArray,
) -> None:
    """Combine the pieces of every leaf a chunk edge cut, in place (data pass).

    Piece ``p``, centred on its own ``|a|``-centre ``mu_p``, records ``W_p``, ``A_p``, ``mu_p``,
    ``E_p``, ``t_p``, ``delta_p`` and negative mass ``N_p``. With ``d_p = mu_p - mu_l`` and
    ``mu_l = mu_h + sum_p A_p (mu_p - mu_h) / A_l`` about the heaviest piece, the exact
    identities (Chan, Golub & LeVeque 1979) update the scatter, deviation and absolute mass:

        sum_{r in l} a (x - mu_l)(x - mu_l)' = sum_p [W_p-scatter + delta_p d_p' + d_p delta_p' + W_p d_p d_p'],
        sum_{r in l} a (x - mu_l) = sum_p [delta_p + W_p d_p] = sum_p [delta_p - 2 N_p d_p],
        sum_{r in l} e (x - mu_l)^2 = sum_p [U_p + 2 d_p t_p + E_p d_p^2]
    """
    leaf, weight, total, centre, error, error_residual, piece_deviation, negative = (
        np.concatenate(values) for values in zip(*pieces, strict=True)
    )
    new_leaf = np.diff(leaf, prepend=-1) != 0
    first, owner = np.flatnonzero(new_leaf), np.cumsum(new_leaf) - 1
    reference = centre[np.lexsort((-total, leaf))[first]]
    shift = np.add.reduceat(total[:, None] * (centre - reference[owner]), first, axis=0)
    leaf_total = leaf_magnitude[leaf[first]]
    combined = np.where(
        leaf_total[:, None] != 0.0, reference + _divide_rows(shift, leaf_total), 0.0
    )
    mean[leaf[first]] = combined
    delta = centre - combined[owner]
    update = delta.T @ (weight[:, None] * delta)
    if np.any(piece_deviation) or np.any(negative):
        cross = piece_deviation.T @ delta
        update = update + cross + cross.T
        deviation[leaf[first]] = np.add.reduceat(
            piece_deviation - 2.0 * negative[:, None] * delta, first, axis=0
        )
    _compensated_add(within, compensation, update)
    absolute += np.sum(2.0 * delta * error_residual + error[:, None] * delta**2, axis=0)


def _nested_pass(
    layout: NestedStructuredLayout,
    group_matrices: list[GroupMatrix],
    weights: NDArray,
    *,
    mean: NDArray | None = None,
    chunk_size: int = NOMINAL_CHUNK,
    prior_weights: NDArray | None = None,
    center: NDArray | None = None,
    rhs: NDArray | None = None,
    error: NDArray | None = None,
) -> tuple[NestedLeafStatistics, NDArray | None, NDArray]:
    """One row pass of a nested chain: per-leaf statistics of the row weights.

    ``mean=None`` is the data pass about the centre of ``prior_weights``
    (``nested_prior_statistics``), carrying the structural null generators; a given ``mean`` is
    a signed pass about those means, needs the factor's ``center`` and has no generators.
    ``error`` ``(n,)`` is the per-row weight rounding scale (``|weights|`` by default). It returns
    ``sum_r weights_r (x_r - c)``, and with ``rhs`` also ``sum_r rhs_r (x_r - c)``, on the dense
    border columns. The bound's inputs: ``error_mass`` per leaf,
    ``gamma_weight`` for the leaf sums and ``gamma_scatter`` for the within ``syrk``
    (``leaf_rounding``).
    """
    leaf = group_matrices[layout.leaf_group_index]
    if not isinstance(leaf, RandomEffectGroupMatrix):
        raise ValueError("The nested leaf group must be a RandomEffectGroupMatrix.")
    if (mean is None) != (center is None):
        raise ValueError(
            "A signed nested pass takes its factor's leaf means and centre together; "
            "a data pass takes neither."
        )
    generators = None
    if center is None:
        center, generators = nested_prior_statistics(layout, prior_weights, chunk_size=chunk_size)
    values = np.asarray(weights, dtype=np.float64)
    leaf_weight = leaf.rmatvec(values)
    leaf_magnitude = leaf.rmatvec(np.abs(values))
    error_mass = leaf_magnitude
    if error is not None:
        error = np.asarray(error, dtype=np.float64)
        if error.shape != values.shape or not np.all(error >= np.abs(values)):
            raise ValueError("The row error scale must match the weights and bound |weights|.")
        error_mass = leaf.rmatvec(error)
    leaf_mean, within, absolute, deviation, rhs_dense, weight_dense = _centered_leaf_pass(
        layout,
        values,
        leaf_magnitude,
        mean,
        chunk_size,
        np.asarray(center, dtype=np.float64),
        rhs,
        error,
    )
    largest_leaf = int(np.max(np.diff(layout.leaf_starts), initial=0))
    statistics = NestedLeafStatistics(
        weight=leaf_weight,
        mean=leaf_mean,
        within=within,
        absolute=absolute,
        center=center,
        deviation=deviation,
        indicator=layout.indicator_columns,
        generators=generators,
        error_mass=error_mass,
        rounding=leaf_rounding(len(values), largest_leaf, chunk_size),
        indicator_pattern=layout.indicator_pattern,
    )
    return statistics, rhs_dense, weight_dense


def build_nested_structured_system(
    group_matrices: list[GroupMatrix],
    groups: list[GroupSlice],
    W: NDArray,
    Wz: NDArray | None,
    *,
    layout: NestedStructuredLayout,
    mean: NDArray | None = None,
    prior_weights: NDArray | None = None,
    center: NDArray | None = None,
    error: NDArray | None = None,
) -> NestedStructuredSystem:
    """Build the nested data operator and sufficient statistics from one set of rows.

    ``mean=None`` is a PIRLS iterate's data system, centred by
    ``prior_weights``; a signed W-derivative operator passes its factor's
    ``leaf.mean`` and ``.center`` (§6) and ``Wz=None`` (``X'Wz`` is then the
    exact zero). ``error`` is the rows' weight-error scale (``|W|`` by
    default). One centred leaf pass also gives ``X_b'w`` and ``X_b'Wz``; the
    border Gram ``X_b'WX_b`` is never formed (§12, decision 1).

    Cache (``("nested_slot", "data_system")``, one entry): reuses the last
    data system when the same rows are requested again, as a smoothing search
    does at each trial penalty before the working rows move (for a Gaussian
    identity-link fit, one pass serves the search).  Owner: the design
    lineage's nesting cache (shared with its smoothing-parameter rebuilds).
    Lifetime: until the fit publishes (``release_leaf_memo``); never pickled
    (a post-fit caller such as sandwich covariance or rebuilding an older
    saved model forms it again and leaves one entry).  Invalidation: matched
    on ``layout`` and its border centre by identity, and on ``W``, ``Wz`` and
    ``error`` by exact equality against read-only copies so caller buffer
    reuse invalidates the entry; independent of smoothing parameters.  A
    signed pass about frozen means (``mean`` given) neither reads nor
    replaces the entry.  The returned system's arrays are read-only.
    """
    weights, weighted_rhs, leaf = _validate_structured_inputs(
        group_matrices,
        groups,
        W,
        np.zeros_like(W) if Wz is None else Wz,
        layout.leaf_group_index,
    )
    if any(
        matrix is not group_matrices[index]
        for matrix, index in zip(layout.small_matrices, layout.small_group_indices, strict=True)
    ) or layout.chain_group_names != tuple(groups[i].name for i in layout.chain_group_indices):
        raise ValueError("Nested layout does not match the supplied grouped design.")
    memo, key = layout.lineage_cache.setdefault(("nested_slot", "data_system"), []), None
    if mean is None:
        prior_center, _ = nested_prior_statistics(layout, prior_weights)
        key = (weights, None if Wz is None else weighted_rhs, error)
        for held_layout, held_center, held_key, system in memo:
            if (
                held_layout is layout
                and held_center is prior_center
                and all(
                    held is now
                    or (held is not None and now is not None and np.array_equal(held, now))
                    for held, now in zip(held_key, key, strict=True)
                )
            ):
                return system
        memo.clear()
    leaf_statistics, xtwz_dense, xtw_dense = _nested_pass(
        layout,
        group_matrices,
        weights,
        mean=mean,
        prior_weights=prior_weights,
        center=center,
        rhs=None if Wz is None else weighted_rhs,
        error=error,
    )
    operator = NestedDataOperator(
        tree=layout.tree,
        leaf=leaf_statistics,
        small_indices=layout.small_indices,
        structured_indices=layout.structured_indices,
    )
    # X_b'a from the pass's centred sums, X_b'a = sum a (x - c) + c sum a on the
    # dense columns (the fs leaf system's convention, block_leaves._assemble_compact);
    # a random-effect block (c = 0) through its own transpose
    dense = ~layout.indicator_columns
    border_center = leaf_statistics.center[dense]
    sum_w, sum_wz = float(np.sum(weights)), float(np.sum(weighted_rhs))
    xtw_small = _indicator_rmatvec(layout, weights)
    xtw_small[dense] = xtw_dense + sum_w * border_center
    xtwz_small = np.zeros(len(layout.small_indices))
    xtwz_small_centred = None
    if xtwz_dense is not None:
        xtwz_small = _indicator_rmatvec(layout, weighted_rhs)
        # the factor's centred coordinates: the random-effect blocks keep c = 0
        xtwz_small_centred = xtwz_small.copy()
        xtwz_small_centred[dense] = xtwz_dense
        xtwz_small[dense] = xtwz_dense + sum_wz * border_center
    system = NestedStructuredSystem(
        operator=operator,
        xtw_small=xtw_small,
        xtw_structured=np.concatenate(layout.tree.subtree_sum(leaf_statistics.weight)),
        xtwz_small=xtwz_small,
        xtwz_small_centred=xtwz_small_centred,
        xtwz_structured=(
            np.zeros(layout.structured_indices.size)
            if Wz is None
            else np.concatenate(layout.tree.subtree_sum(leaf.rmatvec(weighted_rhs)))
        ),
        sum_w=sum_w,
        sum_wz=sum_wz,
        chain_group_indices=layout.chain_group_indices,
        chain_group_names=layout.chain_group_names,
        dominant_group_name=layout.leaf_group_name,
    )
    if key is not None:
        rows = tuple(None if values is None else _frozen(values, np.float64) for values in key)
        memo.append((layout, prior_center, rows, system))
    return system


def _optimized_discrete_factor_smooth_cross(
    dominant: FactorSmoothGroupMatrix,
    matrix: GroupMatrix,
    weights: NDArray,
    cell_weights: NDArray | None,
) -> NDArray | None:
    """Use compact cell crosses when the small matrix has eligible geometry."""
    if not dominant.is_discrete:
        return None
    if type(matrix) is DenseGroupMatrix:
        return dominant.factor_smooth_discrete_dense_cell_cross_gram(weights, matrix.M)
    if cell_weights is None:  # pragma: no cover - structured assembly invariant
        raise RuntimeError("discrete FactorSmooth cell weights are unavailable")
    return dominant.factor_smooth_discrete_shared_bin_cross_gram(cell_weights, matrix)


def build_block_structured_system(
    group_matrices: list[GroupMatrix],
    groups: list[GroupSlice],
    W: NDArray,
    Wz: NDArray,
    *,
    dominant_group_index: int,
    layout: FactorSmoothLeafLayout | None = None,
) -> FactorSmoothMomentSystem | SumToZeroMomentSystem:
    """Build exact FactorSmooth moments without a full coefficient Gram matrix.

    The moment kernel of the REML weight-derivative operators, which only
    enter traces (``FactorSmoothMomentSystem``); ``layout`` is the term's leaf
    layout (built here for ``None``).
    """
    if len(group_matrices) != len(groups):
        raise ValueError("group_matrices and groups must have the same length.")
    if not 0 <= dominant_group_index < len(group_matrices):
        raise IndexError("dominant_group_index is outside group_matrices.")
    dominant = group_matrices[dominant_group_index]
    if not isinstance(dominant, FactorSmoothGroupMatrix):
        raise ValueError("The dominant block group must be a FactorSmoothGroupMatrix.")
    weights = np.asarray(W, dtype=np.float64)
    weighted_rhs = np.asarray(Wz, dtype=np.float64)
    if weights.ndim != 1 or weighted_rhs.shape != weights.shape:
        raise ValueError("W and Wz must be one-dimensional arrays with identical shape.")
    if len(weights) != dominant.shape[0] or any(
        matrix.shape[0] != len(weights) for matrix in group_matrices
    ):
        raise ValueError("All group matrices, W, and Wz must have the same row count.")

    if layout is None:
        layout = build_factor_smooth_leaf_layout(
            group_matrices,
            groups,
            dominant_group_index=dominant_group_index,
        )
    if (
        layout.dominant_group_index != dominant_group_index
        or layout.dominant_group_name != groups[dominant_group_index].name
        or len(layout.small_matrices) != len(group_matrices) - 1
        or any(
            matrix is not group_matrices[index]
            for matrix, index in zip(
                layout.small_matrices,
                layout.small_group_indices,
                strict=True,
            )
        )
    ):
        raise ValueError("Structured block layout does not match the grouped design.")

    cell_weights = None
    if dominant.is_discrete:
        (
            cell_weights,
            D,
            raw_xtw_structured,
            raw_xtwz_structured,
        ) = dominant.factor_smooth_discrete_cell_moments(
            weights,
            weighted_rhs,
        )
    else:
        (
            D,
            raw_xtw_structured,
            raw_xtwz_structured,
        ) = dominant.factor_smooth_sufficient_stats(
            weights,
            weighted_rhs,
        )

    if len(layout.small_indices):
        if layout.dense_small_matrix is not None:
            A, xtw_small, xtwz_small = _dense_small_weighted_moments(
                layout.dense_small_matrix,
                weights,
                weighted_rhs,
            )
            if dominant.is_discrete:
                C = dominant.factor_smooth_discrete_dense_cell_cross_gram(
                    weights,
                    layout.dense_small_matrix,
                )
            else:
                C = dominant.factor_smooth_dense_cross_gram(
                    weights,
                    layout.dense_small_matrix,
                )
        else:
            if layout.small_execution_plan is None:  # pragma: no cover - layout invariant
                raise RuntimeError("Structured small block has no execution plan.")
            small_moments = layout.small_execution_plan._moments_prevalidated(
                weights,
                rhs=(weighted_rhs,),
                include_xtw=True,
                # the weight-derivative operators are signed by type: no row's
                # sign picks the path
                signed=True,
            )
            if small_moments.xtw is None:  # pragma: no cover - requested above
                raise RuntimeError("Structured small moment plan omitted X'W.")
            A = small_moments.gram
            xtw_small = small_moments.xtw
            xtwz_small = small_moments.xt_rhs[0]
            cross_blocks = []
            for matrix in layout.small_matrices:
                optimized_cross = _optimized_discrete_factor_smooth_cross(
                    dominant,
                    matrix,
                    weights,
                    cell_weights,
                )
                if optimized_cross is not None:
                    cross_blocks.append(optimized_cross)
                    continue
                if dominant.factor_basis == "sz":
                    raw_cross = np.empty(
                        (
                            dominant.n_levels,
                            dominant.block_size,
                            matrix.shape[1],
                        ),
                        dtype=np.float64,
                    )
                    unit = np.zeros(matrix.shape[1], dtype=np.float64)
                    for column in range(matrix.shape[1]):
                        unit[column] = 1.0
                        rows = matrix.matvec(unit)
                        raw_cross[:, :, column] = dominant.factor_smooth_dense_cross_gram(
                            weights,
                            rows[:, None],
                        )[:, :, 0]
                        unit[column] = 0.0
                    cross_blocks.append(raw_cross)
                else:
                    cross_blocks.append(
                        _cross_gram(dominant, matrix, weights).reshape(
                            dominant.n_levels,
                            dominant.block_size,
                            matrix.shape[1],
                        )
                    )
            C = np.concatenate(cross_blocks, axis=2)
    else:
        A = np.empty((0, 0), dtype=np.float64)
        C = np.empty(
            (dominant.n_levels, dominant.block_size, 0),
            dtype=np.float64,
        )
        xtw_small = np.empty(0, dtype=np.float64)
        xtwz_small = np.empty(0, dtype=np.float64)

    if dominant.factor_basis == "sz":
        # Block/BLAS assembly is mathematically symmetric but may leave
        # opposite triangles a few ulps apart.  Canonicalize at the moment
        # boundary before the constrained factor's strict symmetry check.
        A = 0.5 * (A + A.T)
        xtw_structured = adjoint_sum_to_zero_blocks(raw_xtw_structured)
        xtwz_structured = adjoint_sum_to_zero_blocks(raw_xtwz_structured)
        operator = SumToZeroBlockOperator(
            A=A,
            C=C,
            D=D,
            small_indices=layout.small_indices,
            structured_indices=layout.structured_indices,
        )
        return SumToZeroMomentSystem(
            operator=operator,
            xtw_small=xtw_small,
            xtw_structured=xtw_structured,
            xtwz_small=xtwz_small,
            xtwz_structured=xtwz_structured,
            raw_xtw_structured=raw_xtw_structured,
            sum_w=float(np.sum(weights)),
            sum_wz=float(np.sum(weighted_rhs)),
            dominant_group_index=dominant_group_index,
            dominant_group_name=layout.dominant_group_name,
        )
    xtw_structured = raw_xtw_structured
    xtwz_structured = raw_xtwz_structured
    operator = BlockSymmetricOperator(
        A=A,
        C=C,
        D=D,
        small_indices=layout.small_indices,
        structured_indices=layout.structured_indices,
    )
    return FactorSmoothMomentSystem(
        operator=operator,
        xtw_small=xtw_small,
        xtw_structured=xtw_structured,
        xtwz_small=xtwz_small,
        xtwz_structured=xtwz_structured,
        sum_w=float(np.sum(weights)),
        sum_wz=float(np.sum(weighted_rhs)),
        dominant_group_index=dominant_group_index,
        dominant_group_name=layout.dominant_group_name,
    )


def build_structured_system(
    group_matrices: list[GroupMatrix],
    groups: list[GroupSlice],
    W: NDArray,
    Wz: NDArray,
    *,
    dominant_group_index: int,
    layout: FactorSmoothLeafLayout | NestedStructuredLayout | None = None,
    prior_weights: NDArray | None = None,
    error: NDArray | None = None,
    signed: bool = False,
):
    """Dispatch sufficient-statistic construction by layout.

    A nested chain (a lone random effect is a chain of one) builds its leaf
    statistics; a FactorSmooth term, ``fs`` or ``sz``, builds its leaf system
    (its layout is built here for ``None``).  ``prior_weights`` (the fit's
    prior weights; ``None`` for unit weights) set the layout's border centre
    (``nested_prior_statistics``, ``block_leaves.factor_smooth_prior_statistics``),
    and ``error`` is the rows' weight-error scale. ``signed`` declares
    observed-curvature rows by type, which the leaf system factors by the
    J-orthogonal route.
    """
    if isinstance(layout, NestedStructuredLayout):
        return build_nested_structured_system(
            group_matrices, groups, W, Wz, layout=layout, prior_weights=prior_weights, error=error
        )
    if not isinstance(group_matrices[dominant_group_index], FactorSmoothGroupMatrix):
        raise TypeError(
            "A RandomEffect structured system needs its nested chain layout "
            "(get_structured_layout); a lone random effect is a chain of one."
        )
    from superglm.solvers._structured.block_leaves import build_factor_smooth_leaf_system

    if layout is None:
        layout = build_factor_smooth_leaf_layout(
            group_matrices, groups, dominant_group_index=dominant_group_index
        )
    return build_factor_smooth_leaf_system(
        layout, W, Wz, prior_weights=prior_weights, error=error, signed=signed
    )


# Inert stand-ins for the systems of retired structured factors, importable
# at their pickled path so that models saved by v0.35.0 load.
__getattr__ = module_getattr(
    __name__,
    frozenset(
        {"BlockStructuredSystem", "ScalarStructuredSystem", "SumToZeroBlockStructuredSystem"}
    ),
)
