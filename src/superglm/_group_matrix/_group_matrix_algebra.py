"""Private algebra helpers for group-matrix block operations."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING, Any, TypeGuard, cast

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ._group_matrix_kernels import (
    _cat_cat_weighted_crosstab,
    _cat_weighted_bincount,
    _cell_hist_raw_kron,
    _csr_row_chunk,
    _csr_weighted_bincount,
    _csr_weighted_bincount_channels,
    _csr_weighted_cross,
    _csr_weighted_cross_channels,
    _csr_weighted_gram,
    _csr_weighted_gram_channels,
    _disc_disc_2d_hist,
    _disc_disc_2d_hist_add,
    _disc_disc_2d_hist_channels,
    _float64_operand_exponent_bounds,
    _fused_2d_bincount_2,
    _gather_cell_order,
    _level_disc_disc_hist,
    _level_tensor_channels,
    _level_weighted_bincount_2d,
    _native,
    _rows_disc_disc_2d_hist_add,
    _rows_weighted_bincount_2d,
    _scan_form,
    _sorted_intersection,
    _support_weighted_bincount_2d,
    _tensor_operand_in_reassociation_range,
    _weighted_bincount_2d,
    _weighted_hist_channels,
)
from ._group_matrix_kernels import (
    _operand_exponent_bounds as _generic_operand_exponent_bounds,
)

if TYPE_CHECKING:
    from ..group_matrix import (
        CategoricalGroupMatrix,
        DenseGroupMatrix,
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
        DiscretizedTensorGroupMatrix,
        FactorSmoothGroupMatrix,
        GroupMatrix,
        SparseSSPGroupMatrix,
        SplineCategoricalGroupMatrix,
    )
else:
    GroupMatrix = Any

_MAX_DISC_DISC_HIST_CELLS = 5_000_000
_MAX_DISC_DISC_CHANNEL_HIST_CELLS = 5_000_000

# Transient ceiling for the row-expanded cross-gram fallback, matching the byte
# budgets used elsewhere in this package.  The histogram cap above bounds CELLS;
# this bounds the ROWS the fallback expands, which the cell cap cannot.
_MAX_CROSS_EXPANSION_BYTES = 64 << 20

# Ceiling on a CROSS-SHAPED aggregate: row count from one block, column count
# from the other.  Every other gate bounds a block against its own width, so this
# product needs its own ceiling.
_MAX_AGGREGATE_CELLS = _MAX_CROSS_EXPANSION_BYTES // 8
# A tensor-by-level block forms its channels' histograms in one pass
# (``_level_tensor_channels``); False keeps one histogram per channel, the
# route the tests compare it with bit for bit.
_FUSED_LEVEL_CHANNELS = True

# Ceiling on one multi-channel row-pass result: cells times channels. Wider
# results take the channels in groups, a group of one being the single-weight
# kernel itself, so large histograms keep their established cost.
_CHANNEL_PASS_BYTES = 1 << 20


def _aggregate_column_chunk(n_bins: int, n_cols: int) -> int:
    """Output columns per pass of a cross-shaped aggregate, sized in CELLS."""
    return max(1, min(int(n_cols), int(_MAX_AGGREGATE_CELLS // max(int(n_bins), 1))))


def _profile_add(profile: dict[str, Any] | None, key: str, value: float) -> None:
    if profile is not None:
        profile[key] = profile.get(key, 0.0) + value


def _profile_count(profile: dict[str, Any] | None, key: str, value: int = 1) -> None:
    if profile is not None:
        profile[key] = int(profile.get(key, 0)) + value


def _profile_elapsed(profile: dict[str, Any] | None, key: str, start: float) -> None:
    if profile is not None:
        _profile_add(profile, key, perf_counter() - start)


def _is_native_float64(arr: Any) -> TypeGuard[NDArray]:
    """Whether ``arr`` is a native IEEE binary64 array (excludes extended floats)."""
    return isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.dtype.type is np.float64


def _collapse_broadcast(values: NDArray) -> NDArray:
    """Slice any stride-0 broadcast axis down to length 1 so scans read unique storage."""
    if any(
        stride == 0 and dim > 1 for stride, dim in zip(values.strides, values.shape, strict=True)
    ):
        return values[
            tuple(
                slice(0, 1) if (stride == 0 and dim > 1) else slice(None)
                for stride, dim in zip(values.strides, values.shape, strict=True)
            )
        ]
    return values


def _operand_exponent_bounds(values: NDArray) -> tuple[int, int]:
    """Exponent bounds of ``values``: the float64 scan, else the generic one.

    The float64 scan reads the binary64 encodings and is closed to one
    signature (``_scan_form``); any other dtype goes to the generic kernel.
    """
    reduced = _collapse_broadcast(values)
    if reduced.dtype == np.float64:
        return _float64_operand_exponent_bounds(_scan_form(reduced))
    return _generic_operand_exponent_bounds(reduced)


def _raw_to_cross_bounds(lo: int, hi: int, shape: tuple[int, ...]) -> tuple[int, int]:
    """Convert raw entry exponent bounds into dimension-adjusted cross-operand bounds."""
    return min(0, lo), max(0, hi) + sum((max(1, size) - 1).bit_length() for size in shape)


def _raw_and_cross_bounds(operand: NDArray) -> tuple[tuple[int, int], tuple[int, int]]:
    """Scan ``operand`` once and return ``(raw_bounds, cross_bounds)``."""
    values = operand if operand.ndim == 2 else operand[:, None]
    raw = _operand_exponent_bounds(_collapse_broadcast(values))
    return raw, _raw_to_cross_bounds(raw[0], raw[1], operand.shape)


def _cross_operand_bounds(operand: NDArray) -> tuple[int, int]:
    """One factor's partial-product bounds, including its reduction lengths."""
    return _raw_and_cross_bounds(operand)[1]


def _cross_factors_in_range(
    *operands: NDArray,
    cache=None,
    support_factors=(),
    _bounds_out: dict[int, tuple[int, int]] | None = None,
    _raw_bounds_out: dict[int, tuple[int, int]] | None = None,
) -> bool:
    """Bound every partial cross product and reduction, not just its result.

    Negative and positive exponent bounds are summed separately so each partial
    product stays normal; the product of operand dimensions overbounds reduction
    lengths in either association.  Cancellation still follows ordinary rounded
    arithmetic.  ``weight_range`` is looked up optionally: centered assembly uses a
    weight-grid-only cache without it.
    """
    weight_range = getattr(cache, "weight_range", None)
    support_bounds = getattr(cache, "support_bounds", None)
    support_range = getattr(cache, "support_range", None)
    lower = upper = 0
    seen: dict[int, tuple[int, int]] = {} if _bounds_out is None else _bounds_out
    raw_seen: dict[int, tuple[int, int]] | None = _raw_bounds_out
    for operand in operands:
        if operand.dtype != np.float64:
            return False
        op_id = id(operand)
        if op_id in seen:
            lo, hi = seen[op_id]
        elif support_bounds is not None and any(operand is factor for factor in support_factors):
            raw_b, (lo, hi) = support_bounds(operand)
            if raw_seen is not None:
                raw_seen[op_id] = raw_b
        elif support_range is not None and any(operand is factor for factor in support_factors):
            lo, hi = support_range(operand)
        elif weight_range is not None and operand.ndim == 1:
            lo, hi = weight_range(operand)[1]
        else:
            raw_b, (lo, hi) = _raw_and_cross_bounds(operand)
            if raw_seen is not None:
                raw_seen[op_id] = raw_b
        seen[op_id] = (lo, hi)
        lower += lo
        upper += hi
    return lower >= -1022 and upper <= 1022


def _cross_support(
    gm: DiscretizedSSPGroupMatrix, cache, *partners: NDArray, support_factors=()
) -> tuple[NDArray, NDArray | None]:
    """Project support when the remaining cross factors retain range.

    Mixed routes pass their already-weighted aggregate. Tensor/histogram
    routes pass W and all pending factors; declined inputs keep raw association.
    """
    bounds: dict[int, tuple[int, int]] = {}
    raw_bounds: dict[int, tuple[int, int]] = {}
    if not _cross_factors_in_range(
        gm.B_unique,
        gm.R_inv,
        *partners,
        cache=cache,
        support_factors=(gm.B_unique, gm.R_inv, *support_factors),
        _bounds_out=bounds,
        _raw_bounds_out=raw_bounds,
    ):
        return gm.B_unique, gm.R_inv
    # Centered tensor assembly supplies a weight-grid-only cache.
    project = getattr(cache, "solver_support", None)
    return (
        _safe_support_projection(
            gm.B_unique,
            gm.R_inv,
            b_cross_bounds=bounds.get(id(gm.B_unique)),
            r_cross_bounds=bounds.get(id(gm.R_inv)),
            b_raw_bounds=raw_bounds.get(id(gm.B_unique)),
            r_raw_bounds=raw_bounds.get(id(gm.R_inv)),
        )
        if project is None
        else project(gm)
    ), None


class _ChannelBatch:
    """Weight vectors assembled together, so one row pass serves every channel.

    Owned by one batched moments call. A multi-channel result is keyed by its
    kernel and the identity of its fixed operands, retains those operands, and
    lives until :meth:`release`, which the caller runs after every block: no
    weighted summary outlives the block that formed it.
    """

    __slots__ = ("weights", "_block", "_results")

    def __init__(self, weights) -> None:
        self.weights = tuple(weights)
        self._block: NDArray | None = None
        self._results: dict[tuple, tuple[tuple, int, int, NDArray]] = {}

    def channel(self, key, operands, cells: int, channel: int, single, multi) -> NDArray:
        """One channel's C-order slice of a pass over a group of channels.

        ``multi(block, start, width)`` returns, along a trailing axis, the
        single-weight results for channels ``start:start + width`` of the
        C-order ``(n, m)`` block. Channels request a key in ascending order,
        so a group starts at the first channel to ask and holds as many as
        ``_CHANNEL_PASS_BYTES`` allows; a group of one calls ``single()``.
        """
        entry = self._results.get(key)
        if entry is None or not entry[1] <= channel < entry[2]:
            # The channels before this one are done with the key: release
            # their group before forming the next, so one pass is live a key.
            self._results.pop(key, None)
            entry = None
            width = self.width(cells, channel)
            if width < 2:
                return single()
            if self._block is None:
                self._block = np.stack(self.weights, axis=1)
            entry = (operands, channel, channel + width, multi(self._block, channel, width))
            self._results[key] = entry
        return np.ascontiguousarray(entry[3][..., channel - entry[1]])

    def width(self, cells: int, channel: int) -> int:
        """How many channels a pass over ``cells`` formed at ``channel`` holds: 1 is single."""
        width = min(len(self.weights) - channel, _CHANNEL_PASS_BYTES // max(8 * cells, 1))
        return width if width >= 2 else 1

    def release(self, caches) -> None:
        """Drop this block's summaries, and the weighted state its caches kept."""
        self._results.clear()
        for cache in caches:
            cache._hist2d.clear()
            cache.release_channel_buffers()


class _SharedEntries:
    """Form each shared entry of one pooled assembly once, whichever worker asks first.

    Block-queue workers share one set of entries (``_BlockWeightCache.worker_view``);
    each entry depends only on the assembly's weights and fixed factors.  The first
    asker registers the key and forms the value outside the lock; later askers wait,
    and a failed computation wakes its waiters, the next of which retries.  No
    entry's computation asks for another, so no worker waits on itself.
    Owner: one pooled assembly; lifetime: that assembly.
    """

    __slots__ = ("_lock", "_pending")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[tuple[int, Any], threading.Event] = {}

    def lookup(self, store: dict, key, alternate=None) -> tuple[Any, Any]:
        """``(key, value)`` of a formed entry under ``key`` or ``alternate``, after any in flight.

        ``(None, None)`` when neither is formed nor being formed.
        """
        keys = (key,) if alternate is None else (key, alternate)
        while True:
            with self._lock:
                for candidate in keys:
                    value = store.get(candidate)
                    if value is not None:
                        return candidate, value
                pending = next(
                    (
                        self._pending[(id(store), candidate)]
                        for candidate in keys
                        if (id(store), candidate) in self._pending
                    ),
                    None,
                )
                if pending is None:
                    return None, None
            pending.wait()

    def claim(self, store: dict, keys, alternates=()) -> threading.Event | None:
        """Register the caller as the one forming every key, or None if any key or
        alternate is formed or forming (checked under the same lock as the claim)."""
        with self._lock:
            if any(
                store.get(key) is not None or (id(store), key) in self._pending
                for key in (*keys, *alternates)
            ):
                return None
            event = threading.Event()
            for key in keys:
                self._pending[(id(store), key)] = event
            return event

    def publish(self, store: dict, event: threading.Event, keys, values) -> None:
        """Store the formed ``values`` (none if forming failed) and wake the waiters."""
        with self._lock:
            if values is not None:
                for key, value in zip(keys, values, strict=True):
                    store[key] = value
            for key in keys:
                self._pending.pop((id(store), key), None)
        event.set()

    def once(self, store: dict, key, compute: Callable[[], Any], alternate=None):
        """``(key, value, formed)``: the entry under ``key`` (or ``alternate``), formed once."""
        while True:
            found_key, value = self.lookup(store, key, alternate)
            if found_key is not None:
                return found_key, value, False
            event = self.claim(store, (key,), () if alternate is None else (alternate,))
            if event is not None:
                break
        value = None
        try:
            value = compute()
        finally:
            self.publish(store, event, (key,), None if value is None else (value,))
        return key, value, True


class PassFactors:
    """Weight-free products of fixed design factors, shared by an owner's moments calls.

    Each support projection ``B_unique @ R_inv`` and each factor's exponent
    bounds is formed once per owner instead of once per moments call, row block
    and channel. Owner: the assembly or solver session that creates it; lifetime:
    that owner's. Entries are keyed by their source arrays' identities and retain
    those arrays, so no identity is reused while its entry lives, and an assembly
    reads its design's factors without changing them.
    """

    __slots__ = ("joint_plans", "projections", "ranges", "spare_tables")

    def __init__(self) -> None:
        # The joint tables of the owner's last assembly, which its next one zeroes and fills: an
        # assembly takes them away while it uses them, so no two share an array.
        self.spare_tables: NDArray | None = None
        self.projections: dict[tuple[int, int], tuple[NDArray, NDArray, NDArray]] = {}
        self.ranges: dict[int, tuple[NDArray, tuple[int, int], tuple[int, int]]] = {}
        # Each set of designs' joint-table plan (``_joint_tables``), keyed by the identities of
        # the designs and offsets, which it retains; None for designs that keep their own group
        # routes. Beside it, one entry of compiled rows per family, response, likelihood plan,
        # joint plan and links, each retained. A session's fits share these, so nothing here
        # grows with its fits, and nothing invalidates them: none reads a coefficient or penalty.
        self.joint_plans: dict[tuple, tuple[tuple, Any]] = {}

    def projection(self, B_unique: NDArray, R_inv: NDArray) -> NDArray:
        key = (id(B_unique), id(R_inv))
        entry = self.projections.get(key)
        if entry is None:
            b_entry = self.ranges.get(id(B_unique))
            r_entry = self.ranges.get(id(R_inv))
            entry = self.projections[key] = (
                B_unique,
                R_inv,
                _safe_support_projection(
                    B_unique,
                    R_inv,
                    b_cross_bounds=None if b_entry is None else b_entry[2],
                    r_cross_bounds=None if r_entry is None else r_entry[2],
                    b_raw_bounds=None if b_entry is None else b_entry[1],
                    r_raw_bounds=None if r_entry is None else r_entry[1],
                ),
            )
        return entry[2]


class PassTables:
    """Li and Wood's Algorithm 1 tables of one assembly, summed over its row blocks.

    Li and Wood (2020, *Stat. Comput.* 30:19) form the cross block of a
    discretised group ``d`` and another group ``g`` as ``S' T``: ``S`` is
    ``d``'s support and ``T`` sums the rows' weighted columns of ``g`` by
    ``d``'s bins. When ``g`` is binned as well, ``T = H S_g`` for the joint
    weight histogram ``H`` of the two groups' bins, and the block is
    ``S' H S_g``. Each row block adds its rows into the assembly's ``T`` or
    ``H``, so the contraction runs once per assembly (:meth:`contracted`)
    instead of once per block. A pair keeps ``T`` when ``d`` is a discretised
    support or tensor and ``g`` a categorical, random-effect, dense or panel
    group, and ``H`` when both are binned supports or levels whose histogram
    route the pass's rows favour (:func:`_joint_table_kind`). Keys are
    ``(channel, left, right)``: the curvature channel and the pair's group
    indices in its two predictors.

    Owner: one chunked assembly; lifetime: until it is contracted. ``budget``
    bounds the bytes of the tables. Pairs are admitted before the first block
    in the caller's serial order (:meth:`reserve`), so a block's pairs may run
    on several threads: each key is written by its own task. A pair that does
    not fit, and every pair after the tables are contracted, contracts each
    block as it arrives.
    """

    __slots__ = ("_entries", "_remaining", "_max_factor_exp")

    def __init__(self, budget: int) -> None:
        self._entries: dict[tuple[int, ...], list] = {}
        self._remaining = int(budget)
        self._max_factor_exp = 0

    @property
    def max_factor_exp(self) -> int:
        """Largest factor exponent budget among the currently reserved tables."""
        return self._max_factor_exp

    @property
    def empty(self) -> bool:
        """Whether no kept tables remain."""
        return not self._entries

    def keeps(self, key: tuple[int, ...]) -> bool:
        """Whether ``key`` currently has a kept pass table."""
        return key in self._entries

    def reserve(self, key, gm_i, gm_j) -> None:
        """Keep a table for ``key``'s block ``X_i' W X_j`` if the pair has one that fits."""
        table = _pass_table(gm_i, gm_j, max_bytes=self._remaining)
        if table is not None and table[0] <= self._remaining:
            self._remaining -= table[0]
            self._entries[key] = [None, table[1], table[2], table[3], table[4]]
            self._max_factor_exp = max(self._max_factor_exp, table[4])

    def add(self, key, gm_i, gm_j, W, cache) -> bool:
        """Add one block's rows into ``key``'s table; False when the pair keeps none."""
        entry = self._entries.get(key)
        if entry is None:
            return False
        entry[0] = entry[1](entry[0], gm_i, gm_j, W, cache)
        return True

    def has_exceeding(self, should_release: Callable[[tuple[int, ...], int], bool]) -> bool:
        """Whether any currently kept pair satisfies ``should_release(key, factor_exp)``."""
        return any(should_release(key, entry[4]) for key, entry in self._entries.items())

    def drain(self) -> list[tuple]:
        """Release every kept pair with rows: ``(key, table, contract, width)``."""
        entries, self._entries = self._entries, {}
        self._max_factor_exp = 0
        return [
            (key, table, contract, width)
            for key, (table, _add, contract, width, _factor_exp) in entries.items()
            if table is not None
        ]

    def drain_exceeding(
        self, should_release: Callable[[tuple[int, ...], int], bool]
    ) -> list[tuple]:
        """Release kept pairs where ``should_release(key, factor_exp)`` holds."""
        drop_keys = [key for key, entry in self._entries.items() if should_release(key, entry[4])]
        if not drop_keys:
            return []
        released = []
        for key in drop_keys:
            table, _add, contract, width, _factor_exp = self._entries.pop(key)
            if table is not None:
                released.append((key, table, contract, width))
        self._max_factor_exp = max((entry[4] for entry in self._entries.values()), default=0)
        return released

    def contracted(self, factors: PassFactors | None):
        """Yield ``(key, X_left' W X_right)`` for every kept pair, releasing its table."""
        cache = _BlockWeightCache(None, factors)
        for key, table, contract, _width in self.drain():
            yield key, contract(table, cache)


def _has_nonfinite(values: NDArray, lo: int, hi: int) -> bool:
    """Whether ``values`` contains inf/NaN without allocating a full-size mask."""
    if lo != -1024 or hi != 1024:
        return False
    # Collapse broadcast axes (stride 0) so broadcast views inspect only unique storage.
    if any(
        stride == 0 and dim > 1 for stride, dim in zip(values.strides, values.shape, strict=True)
    ):
        values = values[
            tuple(
                slice(0, 1) if (stride == 0 and dim > 1) else slice(None)
                for stride, dim in zip(values.strides, values.shape, strict=True)
            )
        ]
    if values.size <= 65_536:
        return not bool(np.all(np.isfinite(values)))
    if values.ndim == 2 and values.shape[0] < values.shape[1]:
        values = values.T
    if values.ndim == 1:
        for start in range(0, values.shape[0], 65_536):
            if not bool(np.all(np.isfinite(values[start : start + 65_536]))):
                return True
        return False
    flat_cols = int(np.prod(values.shape[1:]))
    if flat_cols <= 65_536:
        chunk_rows = max(1, 65_536 // max(flat_cols, 1))
        for start in range(0, values.shape[0], chunk_rows):
            if not bool(np.all(np.isfinite(values[start : start + chunk_rows]))):
                return True
        return False
    # Extremely wide trailing axis: chunk both axes so transient mask stays <= 64 KiB.
    view_2d = values.reshape(values.shape[0], flat_cols)
    for row in range(view_2d.shape[0]):
        for col in range(0, flat_cols, 65_536):
            if not bool(np.all(np.isfinite(view_2d[row, col : col + 65_536]))):
                return True
    return False


def _row_col_nonzero_2d(arr: NDArray) -> tuple[NDArray, NDArray]:
    """``(row_nz, col_nz)`` for 2D ``arr != 0.0`` using <= 64 KiB temporary masks."""
    n_rows, n_cols = arr.shape
    row_nz = np.zeros(n_rows, dtype=bool)
    col_nz = np.zeros(n_cols, dtype=bool)
    if n_rows == 0 or n_cols == 0:
        return row_nz, col_nz
    if n_cols <= 65_536:
        chunk_rows = max(1, (64 << 10) // max(n_cols, 1))
        for r0 in range(0, n_rows, chunk_rows):
            tile = arr[r0 : r0 + chunk_rows]
            nz = tile != 0.0
            row_nz[r0 : r0 + tile.shape[0]] = np.any(nz, axis=1)
            col_nz |= np.any(nz, axis=0)
        return row_nz, col_nz
    for r0 in range(n_rows):
        for c0 in range(0, n_cols, 65_536):
            nz = arr[r0, c0 : c0 + 65_536] != 0.0
            if np.any(nz):
                row_nz[r0] = True
                col_nz[c0 : c0 + nz.size] |= nz
    return row_nz, col_nz


def _row_abs_max_2d(arr: NDArray) -> NDArray:
    """Per-row ``max(abs(arr), axis=1)`` in <= 64 KiB scratch, respecting stride-0 axes."""
    n_rows, n_cols = arr.shape
    if n_rows == 0 or n_cols == 0:
        return np.zeros(n_rows, dtype=np.float64)
    if arr.strides[0] == 0 and arr.strides[1] == 0:
        return np.broadcast_to(abs(float(arr[0, 0])), (n_rows,))
    if arr.strides[1] == 0:
        if n_rows <= 8_192:
            return np.abs(arr[:, 0])
        out = np.empty(n_rows, dtype=np.float64)
        for r0 in range(0, n_rows, 8_192):
            out[r0 : r0 + 8_192] = np.abs(arr[r0 : r0 + 8_192, 0])
        return out
    if arr.strides[0] == 0:
        row0 = arr[0]
        val = 0.0
        for c0 in range(0, n_cols, 8_192):
            val = max(val, float(np.max(np.abs(row0[c0 : c0 + 8_192]))))
        return np.broadcast_to(val, (n_rows,))
    out = np.zeros(n_rows, dtype=np.float64)
    if n_cols <= 8_192:
        chunk_rows = max(1, (64 << 10) // max(8 * n_cols, 8))
        for r0 in range(0, n_rows, chunk_rows):
            stop = min(r0 + chunk_rows, n_rows)
            out[r0:stop] = np.max(np.abs(arr[r0:stop]), axis=1)
        return out
    for r0 in range(n_rows):
        val = 0.0
        for c0 in range(0, n_cols, 8_192):
            val = max(val, float(np.max(np.abs(arr[r0, c0 : c0 + 8_192]))))
        out[r0] = val
    return out


def _active_support_rows(gm, n_bins: int) -> NDArray | slice | None:
    """Active bin selector for ``gm``: ``None`` (all), contiguous ``slice``, indices, or mask."""
    if n_bins <= 0:
        return None
    bin_idx = getattr(gm, "bin_idx", None)
    if bin_idx is None:
        bin_idx = getattr(gm, "bin_idx_level", None)
    if bin_idx is None or not isinstance(bin_idx, np.ndarray) or bin_idx.size == 0:
        return None
    first = int(bin_idx.min())
    last = int(bin_idx.max())
    if first < 0 or last >= n_bins:
        return None
    if first == last:
        return slice(first, first + 1)
    span = last - first + 1
    if bin_idx.size * 8 < span:
        uniq = np.unique(bin_idx)
        if uniq.size == n_bins:
            return None
        if uniq.size == span:
            return slice(first, last + 1)
        return uniq
    if span < n_bins:
        seen_span = np.zeros(span, dtype=bool)
        for start in range(0, bin_idx.size, 8_192):
            seg = bin_idx[start : start + 8_192]
            if first == 0:
                seen_span[seg] = True
            else:
                seen_span[seg - first] = True
        count = int(seen_span.sum())
        if count == span:
            return slice(first, last + 1)
        if count * 8 < n_bins:
            return first + np.flatnonzero(seen_span)
        seen = np.zeros(n_bins, dtype=bool)
        seen[first : last + 1] = seen_span
        return seen
    seen = np.zeros(n_bins, dtype=bool)
    for start in range(0, bin_idx.size, 8_192):
        seen[bin_idx[start : start + 8_192]] = True
    count = int(seen.sum())
    if count == n_bins:
        return None
    if count == span:
        return slice(first, last + 1)
    return seen


def _active_basis_bounds(B: NDArray, active: NDArray | slice | None) -> tuple[int, int, bool]:
    """``(lo, hi, any_nz)`` of ``B`` over ``active`` rows using at most 64 KiB scratch."""
    if active is None:
        lo, hi = _operand_exponent_bounds(B)
        return lo, hi, bool(lo != 0 or hi != 0)
    if isinstance(active, slice):
        view = B[active]
        if view.size == 0:
            return 0, 0, False
        lo, hi = _operand_exponent_bounds(view)
        return lo, hi, bool(lo != 0 or hi != 0)
    is_mask = active.dtype == np.bool_
    n_rows = int(active.size)
    if n_rows == 0:
        return 0, 0, False
    n_cols = B.shape[1]
    if n_cols == 0:
        return 0, 0, False
    col_step = min(n_cols, 8_192)
    chunk_rows = max(1, (64 << 10) // max(8 * col_step, 8))
    b_lo = 0
    b_hi = 0
    any_nz = False
    for start in range(0, n_rows, chunk_rows):
        stop = min(start + chunk_rows, n_rows)
        if is_mask:
            sub_idx = np.flatnonzero(active[start:stop])
            if sub_idx.size == 0:
                continue
            row_idx = start + sub_idx
        else:
            row_idx = active[start:stop]
        for c0 in range(0, n_cols, col_step):
            c1 = min(c0 + col_step, n_cols)
            chunk = B[row_idx] if (c0 == 0 and c1 == n_cols) else B[:, c0:c1][row_idx]
            lo, hi = _operand_exponent_bounds(chunk)
            if _has_nonfinite(chunk, lo, hi):
                return -1024, 1024, True
            if lo != 0 or hi != 0:
                if not any_nz:
                    b_lo, b_hi = lo, hi
                    any_nz = True
                else:
                    b_lo = min(b_lo, lo)
                    b_hi = max(b_hi, hi)
    return b_lo, b_hi, any_nz


def _active_column_matched_exp(
    B: NDArray, R: NDArray, active: slice | NDArray | None, k_bits: int
) -> int:
    """Per-column matched ``max_k(exp(B_active[:, k]) + exp(R[k, :])) + k_bits`` in <= 128 KiB."""
    n_cols = B.shape[1]
    if n_cols == 0 or R.shape[1] == 0:
        return 0
    is_mask = isinstance(active, np.ndarray) and active.dtype == np.bool_
    if active is None:
        n_rows = B.shape[0]
    elif isinstance(active, slice):
        n_rows = max(0, active.stop - active.start)
    else:
        n_rows = int(active.size)
    if n_rows == 0 or (is_mask and not bool(np.any(active))):
        return 0
    if B.strides[0] == 0 and B.strides[1] == 0 and R.strides[0] == 0:
        bv = abs(float(B[0, 0]))
        rv = float(_row_abs_max_2d(R[:1])[0])
        if bv == 0.0 or rv == 0.0:
            return 0
        return int(math.frexp(bv)[1]) + int(math.frexp(rv)[1]) + k_bits
    b_col0_scalar: float | None = None
    if B.strides[0] == 0 and B.strides[1] == 0:
        b_col0_scalar = abs(float(B[0, 0]))
    elif B.strides[1] == 0:
        b0 = B[:, 0]
        val = 0.0
        for start in range(0, n_rows, 8_192):
            stop = min(start + 8_192, n_rows)
            if active is None:
                chunk1 = b0[start:stop]
            elif isinstance(active, slice):
                chunk1 = b0[active.start + start : active.start + stop]
            elif is_mask:
                sub_idx = np.flatnonzero(active[start:stop])
                if sub_idx.size == 0:
                    continue
                chunk1 = b0[start + sub_idx]
            else:
                chunk1 = b0[active[start:stop]]
            val = max(val, float(np.max(np.abs(chunk1))))
        b_col0_scalar = val
    best: int | None = None
    for c0 in range(0, n_cols, 8_192):
        c1 = min(c0 + 8_192, n_cols)
        r_seg = _row_abs_max_2d(R[c0:c1])
        if not np.any(r_seg > 0.0):
            continue
        seg_w = c1 - c0
        if b_col0_scalar is not None:
            if b_col0_scalar == 0.0:
                return 0
            b_seg: NDArray = np.broadcast_to(b_col0_scalar, (seg_w,))
        elif B.strides[0] == 0:
            b_seg = np.abs(B[0, c0:c1])
        else:
            b_seg = np.zeros(seg_w, dtype=np.float64)
            chunk_rows = max(1, (64 << 10) // max(8 * seg_w, 8))
            b_col_view = B[:, c0:c1]
            for start in range(0, n_rows, chunk_rows):
                stop = min(start + chunk_rows, n_rows)
                if active is None:
                    chunk = b_col_view[start:stop]
                elif isinstance(active, slice):
                    chunk = b_col_view[active.start + start : active.start + stop]
                elif is_mask:
                    sub_idx = np.flatnonzero(active[start:stop])
                    if sub_idx.size == 0:
                        continue
                    chunk = b_col_view[start + sub_idx]
                else:
                    chunk = b_col_view[active[start:stop]]
                np.maximum(b_seg, np.max(np.abs(chunk), axis=0), out=b_seg)
        both = (b_seg > 0.0) & (r_seg > 0.0)
        if not np.any(both):
            continue
        b_e = np.frexp(b_seg[both])[1].astype(np.int32)
        r_e = np.frexp(r_seg[both])[1].astype(np.int32)
        cand = int(np.max(b_e + r_e))
        best = cand if best is None else max(best, cand)
    return 0 if best is None else best + k_bits


def _support_table_bounds(gm) -> tuple[bool, int, int, int] | None:
    """``(can_project, proj_exp, b_signed_hi, s_signed_hi)`` for ``gm.B_unique @ gm.R_inv``, or None."""
    B = getattr(gm, "B_unique", None)
    R = getattr(gm, "R_inv", None)
    if not (_is_native_float64(B) and _is_native_float64(R)):
        return None
    b_full_raw_lo, b_full_raw_hi = _operand_exponent_bounds(_collapse_broadcast(B))
    r_raw_lo, r_raw_hi = _operand_exponent_bounds(_collapse_broadcast(R))
    if _has_nonfinite(B, b_full_raw_lo, b_full_raw_hi) or _has_nonfinite(R, r_raw_lo, r_raw_hi):
        return None
    if (b_full_raw_lo == 0 and b_full_raw_hi == 0) or (r_raw_lo == 0 and r_raw_hi == 0):
        return True, 0, 0, 0
    k_bits = (max(1, B.shape[1]) - 1).bit_length()
    b_full_lo = min(0, b_full_raw_lo)
    b_full_hi = max(0, b_full_raw_hi) + (max(1, B.shape[0]) - 1).bit_length() + k_bits
    r_lo, r_hi = _raw_to_cross_bounds(r_raw_lo, r_raw_hi, R.shape)
    can_project = b_full_lo + r_lo >= -1022 and b_full_hi + r_hi <= 1022
    # Ordinary-range full factors need no active-row mask or projection scan (O(1) memory).
    if (
        can_project
        and b_full_lo >= -128
        and max(0, b_full_raw_hi) + k_bits <= 128
        and r_lo >= -128
        and r_hi <= 128
    ):
        b_signed = b_full_raw_hi
        s_signed = b_full_raw_hi + r_raw_hi + k_bits
        raw_exp = max(0, b_full_raw_hi) + max(0, r_raw_hi) + k_bits
        return True, raw_exp, b_signed, s_signed
    active = _active_support_rows(gm, B.shape[0])
    if active is None:
        b_act_lo, b_act_hi, b_nz = b_full_raw_lo, b_full_raw_hi, True
    else:
        b_act_lo, b_act_hi, b_nz = _active_basis_bounds(B, active)
    if _has_nonfinite(B, b_act_lo, b_act_hi):
        return None
    if not b_nz:
        return True, 0, 0, 0
    b_signed = b_act_hi
    if not can_project:
        s_signed = _active_column_matched_exp(B, R, active, k_bits)
        return False, max(0, b_signed, s_signed), b_signed, s_signed
    b_act_cross_lo = min(0, b_act_lo)
    b_act_cross_hi = max(0, b_act_hi) + k_bits
    if b_act_cross_lo >= -128 and b_act_cross_hi <= 128 and r_lo >= -128 and r_hi <= 128:
        raw_exp = max(0, b_act_hi) + max(0, r_raw_hi) + k_bits
        s_signed = b_act_hi + r_raw_hi + k_bits
        return True, raw_exp, b_signed, s_signed
    is_mask = isinstance(active, np.ndarray) and active.dtype == np.bool_
    n_rows = (
        B.shape[0]
        if active is None
        else (active.stop - active.start if isinstance(active, slice) else int(active.size))
    )
    p = R.shape[1]
    r_scan = R[:, :1] if (R.strides[1] == 0 and p > 1) else R
    p_scan = r_scan.shape[1]
    col_step = min(p_scan, 64)
    chunk_rows = max(1, (64 << 10) // max(8 * max(min(B.shape[1], 4_096), col_step), 8))
    s_hi = 0
    any_nz = False
    for j0 in range(0, p_scan, col_step):
        r_blk = r_scan[:, j0 : j0 + col_step]
        r_blk_bounds = (r_raw_lo, r_raw_hi) if (j0 == 0 and p_scan <= col_step) else None
        for start in range(0, n_rows, chunk_rows):
            stop = min(start + chunk_rows, n_rows)
            if active is None:
                row_sel: slice | NDArray = slice(start, stop)
            elif isinstance(active, slice):
                row_sel = slice(active.start + start, active.start + stop)
            elif is_mask:
                sub_idx = np.flatnonzero(active[start:stop])
                if sub_idx.size == 0:
                    continue
                row_sel = start + sub_idx
            else:
                row_sel = active[start:stop]
            b_blk_bounds = (b_act_lo, b_act_hi) if (start == 0 and stop == n_rows) else None
            m_sub, e_sub = _safe_support_mantissa_exp(
                B,
                r_blk,
                row_sel,
                b_raw_bounds=b_blk_bounds,
                r_raw_bounds=r_blk_bounds,
            )
            nz = m_sub != 0.0
            if np.any(nz):
                hi = int(np.max(e_sub[nz]))
                s_hi = hi if not any_nz else max(s_hi, hi)
                any_nz = True
    proj_exp = max(0, s_hi)
    raw_s_signed = _active_column_matched_exp(B, R, active, k_bits)
    return True, proj_exp, b_signed, raw_s_signed


def _raw_pair_exp(b_i: int, s_i: int, b_j: int, s_j: int) -> int:
    """Upper intermediate exponent of the raw joint chain ``R_i' (B_i' H B_j) R_j``."""
    return max(0, b_i, b_j, b_i + b_j, s_i + b_j, b_i + s_j, s_i + s_j)


def _other_column_upper(other) -> int | None:
    """Entry magnitude exponent upper bound for a by-bin partner, or None if unsafe."""
    from ..group_matrix import CategoricalGroupMatrix, DenseGroupMatrix, RandomEffectGroupMatrix
    from ._group_matrix_core import OrdinaryPanelGroupMatrix

    if type(other) in (CategoricalGroupMatrix, RandomEffectGroupMatrix):
        return 1
    if type(other) is OrdinaryPanelGroupMatrix:
        bound = other._column_upper_bound
        if bound is not None:
            return None if bound < 0 else bound
    if isinstance(other, DenseGroupMatrix):
        if not _is_native_float64(other.M):
            return None
        lo, hi = _operand_exponent_bounds(other.M)
        if _has_nonfinite(other.M, lo, hi):
            return None
        return max(0, hi)
    return None


def _pass_table(gm_i, gm_j, *, max_bytes: int | None = None):
    """``(bytes, add, contract, width, factor_exp)`` of the pair's pass table, or None.

    ``width`` is the support columns its contraction multiplies the table by, for
    the block queue's cost model only. ``factor_exp`` bounds the binary exponent
    the pair's own factors add to a summed table entry during contraction.
    """
    for disc, other, transposed in ((gm_i, gm_j, False), (gm_j, gm_i, True)):
        if _pass_table_pair(disc, other):
            if not _agg_by_bin_fits(other, disc.n_bins):
                return None
            nbytes = 8 * int(disc.n_bins) * _agg_by_bin_width(other)
            if max_bytes is not None and nbytes > max_bytes:
                return None
            disc_bounds = _support_table_bounds(disc)
            other_upper = _other_column_upper(other)
            if disc_bounds is None or other_upper is None:
                return None
            can_proj, proj_exp, b_signed, s_signed = disc_bounds
            if can_proj:
                factor_exp = proj_exp + other_upper
            else:
                factor_exp = max(0, b_signed, s_signed) + other_upper
            # Every block's aggregate has the admitted shape.
            aggregate = (
                (lambda d, o, W, cache: _level_panel_table(d, o, W))
                if hasattr(disc, "row_idx")
                else (lambda d, o, W, cache: _agg_by_bin(o, d.bin_idx, W, d.n_bins, cache))
            )
            return (
                nbytes,
                partial(_add_by_bin, transposed, aggregate),
                partial(_by_bin_block, disc, transposed),
                int(disc.shape[1]),
                factor_exp,
            )
    kind = _joint_table_kind(gm_i, gm_j)
    if kind is None:
        return None
    nbytes = 8 * int(gm_i.n_bins) * int(gm_j.n_bins)
    if max_bytes is not None and nbytes > max_bytes:
        return None
    bi = _support_table_bounds(gm_i)
    bj = _support_table_bounds(gm_j)
    if bi is None or bj is None:
        return None
    # ``supports`` projects S = B @ R when both factors can project; otherwise raw chains run.
    if kind == "supports" and bi[0] and bj[0]:
        factor_exp = bi[1] + bj[1]
    else:
        factor_exp = _raw_pair_exp(bi[2], bi[3], bj[2], bj[3])
    return (
        nbytes,
        partial(_add_joint, kind),
        partial(_joint_block, kind, gm_i, gm_j),
        int(gm_i.shape[1]),
        factor_exp,
    )


def _block_pair_factor_exp(gm_i, gm_j) -> int | None:
    """Factor exponent added to a buffered block's unsplit contraction, or None for default."""
    from ..group_matrix import (
        DiscretizedSSPGroupMatrix,
        DiscretizedTensorGroupMatrix,
        SupportCompressedSSPGroupMatrix,
    )

    hist_supports = (
        DiscretizedSSPGroupMatrix,
        SupportCompressedSSPGroupMatrix,
    )
    by_bin_supports = (
        DiscretizedSSPGroupMatrix,
        SupportCompressedSSPGroupMatrix,
        DiscretizedTensorGroupMatrix,
    )
    if (
        type(gm_i) in hist_supports
        and type(gm_j) in hist_supports
        and gm_i.n_bins * gm_j.n_bins <= _MAX_DISC_DISC_HIST_CELLS
        and _is_native_float64(gm_i.B_unique)
        and _is_native_float64(gm_i.R_inv)
        and _is_native_float64(gm_j.B_unique)
        and _is_native_float64(gm_j.R_inv)
    ):
        # Histogram contraction accumulates weights only; projected and raw
        # kernels both equilibrate arbitrary factor exponents in float64.
        return 0
    for disc, other in ((gm_i, gm_j), (gm_j, gm_i)):
        if (
            type(disc) in by_bin_supports
            and _pass_table_pair(disc, other)
            and _agg_by_bin_fits(other, disc.n_bins)
            and _is_native_float64(disc.B_unique)
            and _is_native_float64(disc.R_inv)
        ):
            other_upper = _other_column_upper(other)
            if other_upper is not None:
                return other_upper
    return None


def _pass_table_pair(disc, other) -> bool:
    """Whether the pair keeps a by-bin table: its ``T`` is a plain sum of rows."""
    from ..group_matrix import (
        CategoricalGroupMatrix,
        DenseGroupMatrix,
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
        DiscretizedTensorGroupMatrix,
        RandomEffectGroupMatrix,
        SupportCompressedSSPGroupMatrix,
    )
    from ._group_matrix_core import OrdinaryPanelGroupMatrix

    if type(disc) is DiscretizedSplineCategoricalGroupMatrix:
        return type(other) is OrdinaryPanelGroupMatrix
    return type(disc) in (
        DiscretizedSSPGroupMatrix,
        SupportCompressedSSPGroupMatrix,
        DiscretizedTensorGroupMatrix,
    ) and type(other) in (
        CategoricalGroupMatrix,
        RandomEffectGroupMatrix,
        DenseGroupMatrix,
        OrdinaryPanelGroupMatrix,
    )


def _add_by_bin(transposed: bool, aggregate, table, gm_i, gm_j, W: NDArray, cache) -> NDArray:
    disc, other = (gm_j, gm_i) if transposed else (gm_i, gm_j)
    block = aggregate(disc, other, W, cache)
    if table is None:
        return block
    table += block
    return table


def _table_projects(cache, table: NDArray, *gms) -> bool:
    """Whether a pass table contracts with its supports projected, ``S = B R``.

    Each ``S`` must form in range, bounded by its ``B`` and ``R``, and the table
    must be finite. Both :func:`_contract_projected_by_bin` and
    :func:`_contract_projected_joint` equilibrate by exact powers of two whenever
    the direct product could overflow or suffer amplified underflow, avoiding
    reassociation through uncancelled raw factors.
    """
    table_lo, table_max_exp = _operand_exponent_bounds(table)
    if _has_nonfinite(table, table_lo, table_max_exp):
        return False
    for gm in gms:
        factors = (gm.B_unique, gm.R_inv)
        if not _cross_factors_in_range(*factors, cache=cache, support_factors=factors):
            return False
    return True


_SPLIT_F64 = float((1 << 27) + 1)


def _two_product_vec(x: NDArray, y: NDArray) -> tuple[NDArray, NDArray]:
    """Dekker-Veltkamp exact product ``(p, err)`` with ``p + err == x * y`` for normalized mantissas."""
    p = x * y
    cx = _SPLIT_F64 * x
    x_hi = cx - (cx - x)
    x_lo = x - x_hi
    cy = _SPLIT_F64 * y
    y_hi = cy - (cy - y)
    y_lo = y - y_hi
    err = ((x_hi * y_hi - p) + x_hi * y_lo + x_lo * y_hi) + x_lo * y_lo
    return p, err


def _shewchuk_add(partials: list[float], x: float) -> None:
    """Insert ``x`` into non-overlapping exact float64 expansion ``partials`` (Shewchuk 1997)."""
    if x == 0.0:
        return
    i = 0
    for y in partials:
        if abs(x) < abs(y):
            x, y = y, x
        hi = x + y
        lo = y - (hi - x)
        if lo != 0.0:
            partials[i] = lo
            i += 1
        x = hi
    if x != 0.0:
        partials[i:] = [x]
    else:
        del partials[i:]


def _deflate_fsum_into(partials: list[float], vals: list[float]) -> None:
    """Extract the exact float64 expansion of ``sum(vals)`` into ``partials`` via ``math.fsum``."""
    while vals:
        s = math.fsum(vals)
        if s == 0.0:
            return
        if not math.isfinite(s):
            partials[:] = [s]
            return
        _shewchuk_add(partials, s)
        vals.append(-s)


def _retired_decided(retired: list[tuple[float, int]], max_rem_e: int) -> bool:
    """Whether ``retired`` already determines the correctly rounded sum above ``max_rem_e``."""
    if not retired:
        return False
    top_e = max(e for _, e in retired)
    if top_e - max_rem_e <= 120:
        return False
    floor_e = top_e - 900
    vals = [math.ldexp(m, e - top_e) for m, e in retired if e >= floor_e]
    s = math.fsum(vals)
    if s == 0.0:
        return False
    m_s, e_s = math.frexp(s)
    total_e = top_e + e_s
    if total_e - max_rem_e <= 120:
        return False
    vals.append(-s)
    r = math.fsum(vals)
    # In subnormal range, a half-subnormal-ULP value needs the exact residual sign
    # (sticky bit) to avoid double rounding on ties.
    if -1075 <= total_e <= -1022:
        u = math.ldexp(m_s, total_e + 1074)
        if abs(u - math.trunc(u)) == 0.5:
            if r == 0.0:
                return False
            _, e_r_sub = math.frexp(r)
            if (top_e + e_r_sub) - max_rem_e <= 60:
                return False
    if r == 0.0:
        return True
    m_r, e_r = math.frexp(r)
    return not (abs(e_s - e_r) in (53, 54) and abs(m_r) == 0.5)


def _collapse_expansion_with_sticky(comps: list[tuple[float, int]]) -> tuple[float, int, int]:
    """Return ``(m, e, sticky)`` for exact ``comps``, where ``sticky = sign(exact - m * 2**e)``."""
    if not comps:
        return 0.0, 0, 0
    comps_sorted = sorted(comps, key=lambda pair: pair[1], reverse=True)
    top_e = comps_sorted[0][1]
    floor_e = top_e - 900
    vals = [math.ldexp(m, e - top_e) for m, e in comps_sorted if e >= floor_e]
    tail = [pair for pair in comps_sorted if pair[1] < floor_e]
    tail_sign = 0
    if tail:
        head_s = math.fsum(vals)
        if head_s == 0.0:
            return _collapse_expansion_with_sticky(tail)
        _mh, de_h = math.frexp(head_s)
        tail_top_e = tail[0][1]
        if (top_e + de_h) - tail_top_e <= 120:
            head_partials: list[float] = []
            _deflate_fsum_into(head_partials, list(vals))
            merged: list[tuple[float, int]] = []
            for x in head_partials:
                if x != 0.0:
                    mx, dx = math.frexp(x)
                    merged.append((mx, top_e + dx))
            merged.extend(tail)
            return _collapse_expansion_with_sticky(merged)
        tm, _te, _ts = _collapse_expansion_with_sticky(tail)
        if tm != 0.0:
            tail_sign = 1 if tm > 0.0 else -1
            vals.append(math.copysign(math.ldexp(1.0, max(de_h - 100, -1000)), tm))
    s = math.fsum(vals)
    if s == 0.0:
        if tail:
            return _collapse_expansion_with_sticky(tail)
        return 0.0, 0, 0
    m_s, de_s = math.frexp(s)
    rem_vals = vals[:-1] if tail_sign != 0 else list(vals)
    rem_vals.append(-s)
    r = math.fsum(rem_vals)
    if r != 0.0:
        if tail_sign != 0 and (top_e + math.frexp(r)[1]) <= tail[0][1] + 10:
            rem_partials: list[float] = []
            _deflate_fsum_into(rem_partials, rem_vals)
            rem_merged: list[tuple[float, int]] = []
            for x in rem_partials:
                if x != 0.0:
                    mx, dx = math.frexp(x)
                    rem_merged.append((mx, top_e + dx))
            rem_merged.extend(tail)
            rm, _re, _rs = _collapse_expansion_with_sticky(rem_merged)
            sticky = 0 if rm == 0.0 else (1 if rm > 0.0 else -1)
        else:
            sticky = 1 if r > 0.0 else -1
    else:
        sticky = tail_sign
    return m_s, top_e + de_s, sticky


def _collapse_expansion(comps: list[tuple[float, int]]) -> tuple[float, int]:
    """Round an exact ``(mantissa, exp)`` expansion to one correctly rounded ``(m, e)``."""
    m_s, e_s, _sticky = _collapse_expansion_with_sticky(comps)
    return m_s, e_s


def _round_sticky_to_float64(m: float, e: int, sticky: int) -> float:
    """Round ``m * 2**e + sticky * eps`` to IEEE binary64 without subnormal double rounding."""
    if m == 0.0:
        return 0.0
    if e >= -1021:
        with np.errstate(over="ignore", under="ignore"):
            return float(np.ldexp(m, e))
    if e < -1075:
        return 0.0
    u = math.ldexp(m, e + 1074)
    n_int = math.trunc(u)
    frac = abs(u - n_int)
    step = 1 if u > 0.0 else -1
    if frac > 0.5:
        n_int += step
    elif frac == 0.5:
        if sticky * step > 0:
            n_int += step
        elif sticky == 0 and (n_int & 1):
            n_int += step
    return math.ldexp(float(n_int), -1074)


def _fsum_mantissa_exp_sticky(mantissas: NDArray, exps: NDArray) -> tuple[float, int, int]:
    """Exact windowed ``math.fsum`` of ``sum(mantissas * 2**exps)`` as ``(acc_m, acc_e, sticky)``."""
    n = int(mantissas.size)
    if n == 0:
        return 0.0, 0, 0
    nz = mantissas != 0.0
    if not np.any(nz):
        return 0.0, 0, 0
    m_in, de_in = np.frexp(mantissas[nz])
    e_in = exps[nz].astype(np.int32) + de_in.astype(np.int32)
    if m_in.size == 1:
        return float(m_in[0]), int(e_in[0]), 0
    order = np.argsort(e_in)[::-1]
    m_s = m_in[order]
    e_s = e_in[order]
    m_cnt = int(m_s.size)
    retired: list[tuple[float, int]] = []
    carry: list[tuple[float, int]] = []
    idx = 0
    while idx < m_cnt:
        cur_e = int(e_s[idx])
        active_carry: list[tuple[float, int]] = []
        for pair in carry:
            if pair[1] > cur_e + 700:
                retired.append(pair)
            else:
                active_carry.append(pair)
        max_rem_e = max(cur_e, max((e for _, e in active_carry), default=cur_e))
        if _retired_decided(retired, max_rem_e):
            carry = active_carry
            break
        win_e = max_rem_e
        floor_e = win_e - 800
        partials: list[float] = []
        carry_below: list[tuple[float, int]] = []
        chunk: list[float] = []
        for m_c, e_c in active_carry:
            if e_c >= floor_e:
                chunk.append(math.ldexp(m_c, e_c - win_e))
            else:
                carry_below.append((m_c, e_c))
        while idx < m_cnt and int(e_s[idx]) >= floor_e:
            chunk.append(math.ldexp(float(m_s[idx]), int(e_s[idx]) - win_e))
            idx += 1
        _deflate_fsum_into(partials, chunk)
        carry = carry_below
        for x in partials:
            if x != 0.0:
                m_x, de_x = math.frexp(x)
                carry.append((m_x, win_e + de_x))
    return _collapse_expansion_with_sticky(retired + carry)


def _fsum_mantissa_exp_split(mantissas: NDArray, exps: NDArray) -> tuple[float, int]:
    """Exact windowed ``math.fsum`` of ``sum(mantissas * 2**exps)`` as ``(acc_m, acc_e)``."""
    acc_m, acc_e, _sticky = _fsum_mantissa_exp_sticky(mantissas, exps)
    return acc_m, acc_e


def _fsum_mantissa_exp(mantissas: NDArray, exps: NDArray) -> float:
    """Exact windowed ``math.fsum`` of ``sum(mantissas * 2**exps)`` in pure IEEE binary64."""
    return _round_sticky_to_float64(*_fsum_mantissa_exp_sticky(mantissas, exps))


def _exact_dot_mantissa_exp(
    a: NDArray, b: NDArray, *, round_subnormal: bool = False
) -> tuple[float, int]:
    """Exact ``sum(a * b)`` as ``(mantissa, exp)`` via TwoProduct + windowed exact expansion."""
    k_len = int(a.size)
    if k_len == 0:
        return 0.0, 0
    if k_len <= 4_096:
        nz = (a != 0.0) & (b != 0.0)
        if not np.any(nz):
            return 0.0, 0
        m_a, e_a = np.frexp(a[nz])
        m_b, e_b = np.frexp(b[nz])
        e_p = e_a.astype(np.int32) + e_b.astype(np.int32)
        p, err = _two_product_vec(m_a, m_b)
        err_nz = err != 0.0
        if np.any(err_nz):
            m_all = np.concatenate((p, err[err_nz]))
            e_all = np.concatenate((e_p, e_p[err_nz]))
        else:
            m_all = p
            e_all = e_p
        m_res, e_res, sticky = _fsum_mantissa_exp_sticky(m_all, e_all)
        if round_subnormal and m_res != 0.0 and e_res <= -1022:
            return _round_sticky_to_float64(m_res, e_res, sticky), 0
        return m_res, e_res
    retired: list[tuple[float, int]] = []
    carry: list[tuple[float, int]] = []
    hi_cap: int | None = None
    while True:
        cur_max: int | None = None
        for c0 in range(0, k_len, 4_096):
            c1 = min(c0 + 4_096, k_len)
            a_seg = a[c0:c1]
            b_seg = b[c0:c1]
            nz = (a_seg != 0.0) & (b_seg != 0.0)
            if not np.any(nz):
                continue
            _, e_a = np.frexp(a_seg[nz])
            _, e_b = np.frexp(b_seg[nz])
            e_p = e_a.astype(np.int32) + e_b.astype(np.int32)
            if hi_cap is not None:
                e_p = e_p[e_p < hi_cap]
                if e_p.size == 0:
                    continue
            cand = int(np.max(e_p))
            cur_max = cand if cur_max is None else max(cur_max, cand)
        if cur_max is None:
            break
        active_carry: list[tuple[float, int]] = []
        for pair in carry:
            if pair[1] > cur_max + 700:
                retired.append(pair)
            else:
                active_carry.append(pair)
        max_rem_e = max(cur_max, max((e for _, e in active_carry), default=cur_max))
        if _retired_decided(retired, max_rem_e):
            carry = active_carry
            break
        win_e = max_rem_e
        floor_e = win_e - 800
        partials: list[float] = []
        carry_below: list[tuple[float, int]] = []
        init_vals: list[float] = []
        for m_c, e_c in active_carry:
            if e_c >= floor_e:
                init_vals.append(math.ldexp(m_c, e_c - win_e))
            else:
                carry_below.append((m_c, e_c))
        if init_vals:
            _deflate_fsum_into(partials, init_vals)
        for c0 in range(0, k_len, 4_096):
            c1 = min(c0 + 4_096, k_len)
            a_seg = a[c0:c1]
            b_seg = b[c0:c1]
            nz = (a_seg != 0.0) & (b_seg != 0.0)
            if not np.any(nz):
                continue
            m_a, e_a = np.frexp(a_seg[nz])
            m_b, e_b = np.frexp(b_seg[nz])
            e_p = e_a.astype(np.int32) + e_b.astype(np.int32)
            sel = e_p >= floor_e
            if hi_cap is not None:
                sel &= e_p < hi_cap
            if not np.any(sel):
                continue
            p, err = _two_product_vec(m_a[sel], m_b[sel])
            shift = e_p[sel] - win_e
            tile_vals = np.ldexp(p, shift).tolist()
            err_nz = err != 0.0
            if np.any(err_nz):
                tile_vals.extend(np.ldexp(err[err_nz], shift[err_nz]).tolist())
            _deflate_fsum_into(partials, tile_vals)
        carry = carry_below
        for x in partials:
            if x != 0.0:
                m_x, de_x = math.frexp(x)
                carry.append((m_x, win_e + de_x))
        hi_cap = floor_e
    m_res, e_res, sticky = _collapse_expansion_with_sticky(retired + carry)
    if round_subnormal and m_res != 0.0 and e_res <= -1022:
        return _round_sticky_to_float64(m_res, e_res, sticky), 0
    return m_res, e_res


def _safe_support_mantissa_exp(
    B: NDArray,
    R: NDArray,
    active_rows: slice | NDArray | None = None,
    *,
    b_raw_bounds: tuple[int, int] | None = None,
    r_raw_bounds: tuple[int, int] | None = None,
    round_subnormal: bool = False,
) -> tuple[NDArray, NDArray]:
    """Compute ``B[active_rows] @ R`` as ``(mantissa, exp)`` without overflow, underflow, or BLAS cancellation drift."""
    if active_rows is None:
        n_r = B.shape[0]
    elif isinstance(active_rows, slice):
        r_start, r_stop, _ = active_rows.indices(B.shape[0])
        n_r = max(0, r_stop - r_start)
    else:
        n_r = int(active_rows.size)
    k_len = B.shape[1]
    p = R.shape[1]
    m_out = np.zeros((n_r, p), dtype=np.float64)
    e_out = np.zeros((n_r, p), dtype=np.int32)
    if n_r == 0 or k_len == 0 or p == 0:
        return m_out, e_out
    if R.strides[1] == 0 and p > 1:
        m1, e1 = _safe_support_mantissa_exp(
            B,
            R[:, :1],
            active_rows,
            b_raw_bounds=b_raw_bounds,
            r_raw_bounds=r_raw_bounds,
            round_subnormal=round_subnormal,
        )
        m_out[:] = m1
        e_out[:] = e1
        return m_out, e_out
    if k_len == 1:
        m_r, e_r = np.frexp(R[0])
        e_r32 = e_r.astype(np.int32)
        for r0 in range(0, n_r, 8_192):
            r1 = min(r0 + 8_192, n_r)
            if active_rows is None:
                b_col = B[r0:r1, 0]
            elif isinstance(active_rows, slice):
                b_col = B[r_start + r0 : r_start + r1, 0]
            else:
                b_col = B[active_rows[r0:r1], 0]
            m_b, e_b = np.frexp(b_col)
            prod_m = m_b[:, None] * m_r[None, :]
            nz = prod_m != 0.0
            if not np.any(nz):
                continue
            m_norm, de = np.frexp(prod_m)
            e_tot = e_b[:, None].astype(np.int32) + e_r32[None, :] + de.astype(np.int32)
            m_out[r0:r1] = np.where(nz, m_norm, 0.0)
            e_out[r0:r1] = np.where(nz, e_tot, 0)
            if round_subnormal:
                sub = nz & (e_tot <= -1022)
                if np.any(sub):
                    sub_ri, sub_j = np.nonzero(sub)
                    for ri, j in zip(sub_ri.tolist(), sub_j.tolist(), strict=True):
                        p_v, err_v = _two_product_vec(
                            np.array([float(m_b[ri])]), np.array([float(m_r[j])])
                        )
                        e_raw = int(e_b[ri]) + int(e_r32[j])
                        comps = [(float(p_v[0]), e_raw)]
                        if err_v[0] != 0.0:
                            me, de_e = math.frexp(float(err_v[0]))
                            comps.append((me, e_raw + de_e))
                        m_out[r0 + ri, j] = _round_sticky_to_float64(
                            *_collapse_expansion_with_sticky(comps)
                        )
                        e_out[r0 + ri, j] = 0
        return m_out, e_out
    r_lo, r_hi = (
        _operand_exponent_bounds(_collapse_broadcast(R)) if r_raw_bounds is None else r_raw_bounds
    )
    if r_lo == 0 and r_hi == 0:
        return m_out, e_out
    k_bits = (max(1, k_len) - 1).bit_length()
    sr = int((r_lo + r_hi) // 2)
    r_shifted_lo = r_lo - sr
    r_shifted_hi = r_hi - sr
    # If full-B raw bounds already allow BLAS, reuse them across tiles without re-scanning B.
    full_b_blas = False
    if b_raw_bounds is not None:
        fb_lo, fb_hi = b_raw_bounds
        if fb_lo == 0 and fb_hi == 0:
            return m_out, e_out
        fsb = int((fb_lo + fb_hi) // 2)
        full_b_blas = (fb_lo + r_lo >= -1022 and fb_hi + r_hi + k_bits <= 1022) or (
            fb_lo - fsb >= -1022
            and fb_hi - fsb <= 1022
            and r_shifted_lo >= -1022
            and r_shifted_hi <= 1022
            and (fb_lo - fsb) + r_shifted_lo >= -1022
            and (fb_hi - fsb) + r_shifted_hi + k_bits <= 1022
        )
    col_step = min(p, 64)
    k_step = max(1, (32 << 10) // max(8 * col_step, 8))
    row_step = max(1, (32 << 10) // max(8 * k_step, 8 * col_step, 8))
    for r0 in range(0, n_r, row_step):
        r1 = min(r0 + row_step, n_r)
        if active_rows is None:
            row_idx_view: slice | NDArray = slice(r0, r1)
        elif isinstance(active_rows, slice):
            row_idx_view = slice(r_start + r0, r_start + r1)
        else:
            row_idx_view = active_rows[r0:r1]
        if b_raw_bounds is not None and (full_b_blas or (r0 == 0 and r1 == n_r)):
            b_lo, b_hi = b_raw_bounds
        elif isinstance(row_idx_view, slice):
            b_lo, b_hi = _operand_exponent_bounds(_collapse_broadcast(B[row_idx_view]))
        else:
            b_lo, b_hi, b_nz = _active_basis_bounds(B, row_idx_view)
            if not b_nz:
                continue
        if b_lo == 0 and b_hi == 0:
            continue
        sb = int((b_lo + b_hi) // 2)
        b_shifted_lo = b_lo - sb
        b_shifted_hi = b_hi - sb
        # Choose zero shift when direct unshifted BLAS is already safe.
        if b_lo + r_lo >= -1022 and b_hi + r_hi + k_bits <= 1022:
            use_sb, use_sr = 0, 0
            can_blas = True
        elif (
            b_shifted_lo >= -1022
            and b_shifted_hi <= 1022
            and r_shifted_lo >= -1022
            and r_shifted_hi <= 1022
            and b_shifted_lo + r_shifted_lo >= -1022
            and b_shifted_hi + r_shifted_hi + k_bits <= 1022
        ):
            use_sb, use_sr = sb, sr
            can_blas = True
        else:
            can_blas = False
        if can_blas:
            for j0 in range(0, p, col_step):
                j1 = min(j0 + col_step, p)
                sub = np.zeros((r1 - r0, j1 - j0), dtype=np.float64)
                sub_abs = np.zeros((r1 - r0, j1 - j0), dtype=np.float64)
                for c0 in range(0, k_len, k_step):
                    c1 = min(c0 + k_step, k_len)
                    b_seg = (
                        B[row_idx_view, c0:c1]
                        if isinstance(row_idx_view, slice)
                        else B[:, c0:c1][row_idx_view]
                    )
                    r_seg = R[c0:c1, j0:j1]
                    if use_sb:
                        b_seg = np.ldexp(b_seg, -use_sb)
                    if use_sr:
                        r_seg = np.ldexp(r_seg, -use_sr)
                    sub += b_seg @ r_seg
                    sub_abs += np.abs(b_seg) @ np.abs(r_seg)
                bad = (sub_abs > 0.0) & (~np.isfinite(sub) | (np.abs(sub) < 0.0625 * sub_abs))
                nz = (sub != 0.0) & ~bad
                if np.any(nz):
                    m_t, e_t = np.frexp(np.where(nz, sub, 0.0))
                    e_eff = e_t.astype(np.int32) + (use_sb + use_sr)
                    if round_subnormal:
                        sub_bad = nz & (e_eff <= -1021)
                        if np.any(sub_bad):
                            bad |= sub_bad
                            nz &= ~sub_bad
                    if np.any(nz):
                        m_out[r0:r1, j0:j1] = np.where(nz, m_t, 0.0)
                        e_out[r0:r1, j0:j1] = np.where(nz, e_eff, 0)
                if np.any(bad):
                    bad_ri, bad_j = np.nonzero(bad)
                    for ri, j_off in zip(bad_ri.tolist(), bad_j.tolist(), strict=True):
                        if active_rows is None:
                            orig_r = r0 + ri
                        elif isinstance(active_rows, slice):
                            orig_r = r_start + r0 + ri
                        else:
                            orig_r = int(active_rows[r0 + ri])
                        j = j0 + j_off
                        m_out[r0 + ri, j], e_out[r0 + ri, j] = _exact_dot_mantissa_exp(
                            B[orig_r], R[:, j], round_subnormal=round_subnormal
                        )
        else:
            for ri in range(r1 - r0):
                if active_rows is None:
                    orig_r = r0 + ri
                elif isinstance(active_rows, slice):
                    orig_r = r_start + r0 + ri
                else:
                    orig_r = int(active_rows[r0 + ri])
                b_row = B[orig_r]
                for j in range(p):
                    m_out[r0 + ri, j], e_out[r0 + ri, j] = _exact_dot_mantissa_exp(
                        b_row, R[:, j], round_subnormal=round_subnormal
                    )
    return m_out, e_out


def _safe_support_projection(
    B: NDArray,
    R: NDArray,
    *,
    b_cross_bounds: tuple[int, int] | None = None,
    r_cross_bounds: tuple[int, int] | None = None,
    b_raw_bounds: tuple[int, int] | None = None,
    r_raw_bounds: tuple[int, int] | None = None,
) -> NDArray:
    """Compute ``B @ R`` with portable exact cancellation recovery on extreme-range factors."""
    if not (_is_native_float64(B) and _is_native_float64(R)):
        return B @ R
    if B.size == 0 or R.size == 0:
        return np.zeros((B.shape[0], R.shape[1]), dtype=np.float64)
    if (
        b_cross_bounds is not None
        and r_cross_bounds is not None
        and b_cross_bounds[0] >= -128
        and b_cross_bounds[1] <= 128
        and r_cross_bounds[0] >= -128
        and r_cross_bounds[1] <= 128
    ):
        return B @ R
    b_lo, b_hi = (
        _operand_exponent_bounds(_collapse_broadcast(B)) if b_raw_bounds is None else b_raw_bounds
    )
    r_lo, r_hi = (
        _operand_exponent_bounds(_collapse_broadcast(R)) if r_raw_bounds is None else r_raw_bounds
    )
    if _has_nonfinite(B, b_lo, b_hi) or _has_nonfinite(R, r_lo, r_hi):
        return B @ R
    if (b_lo == 0 and b_hi == 0) or (r_lo == 0 and r_hi == 0):
        return np.zeros((B.shape[0], R.shape[1]), dtype=np.float64)
    k_bits = (max(1, B.shape[1]) - 1).bit_length()
    if b_lo >= -128 and b_hi + k_bits <= 128 and r_lo >= -128 and r_hi <= 128:
        return B @ R
    m_s, e_s = _safe_support_mantissa_exp(
        B,
        R,
        b_raw_bounds=(b_lo, b_hi),
        r_raw_bounds=(r_lo, r_hi),
        round_subnormal=True,
    )
    with np.errstate(over="ignore", under="ignore"):
        return np.ldexp(m_s, e_s)


def _abs_mat_mul(A: NDArray, B: NDArray, *, trans_a: bool = False) -> NDArray:
    """Compute ``|A|' |B|`` or ``|A| |B|`` using <= 64 KiB transient scratch."""
    m = A.shape[1] if trans_a else A.shape[0]
    k = A.shape[0] if trans_a else A.shape[1]
    n = B.shape[1]
    if m == 0 or k == 0 or n == 0:
        return np.zeros((m, n), dtype=np.float64)
    no_bcast = not any(
        s == 0 and d > 1 for arr in (A, B) for s, d in zip(arr.strides, arr.shape, strict=True)
    )
    if no_bcast and A.nbytes + B.nbytes <= (64 << 10):
        return (np.abs(A).T if trans_a else np.abs(A)) @ np.abs(B)
    out = np.zeros((m, n), dtype=np.float64)
    m_step = min(m, 4_096)
    n_step = min(n, 4_096)
    k_step = max(1, (64 << 10) // max(8 * (m_step + n_step), 8))
    for i0 in range(0, m, m_step):
        i1 = min(i0 + m_step, m)
        for j0 in range(0, n, n_step):
            j1 = min(j0 + n_step, n)
            acc = out[i0:i1, j0:j1]
            for c0 in range(0, k, k_step):
                c1 = min(c0 + k_step, k)
                a_blk = np.abs(A[c0:c1, i0:i1]).T if trans_a else np.abs(A[i0:i1, c0:c1])
                b_blk = np.abs(B[c0:c1, j0:j1])
                acc += a_blk @ b_blk
    return out


def _col_pow2_shifts(
    values: NDArray, active_rows: NDArray | None = None
) -> tuple[NDArray, int, int, NDArray]:
    """Per-column power-of-two centering shifts ``(shift, shifted_lo, shifted_hi, col_nz)`` in <= 128 KiB."""
    n_cols = values.shape[1]
    n_r = values.shape[0] if active_rows is None else int(active_rows.size)
    if n_r == 0 or n_cols == 0:
        return np.zeros(n_cols, dtype=np.int32), 0, 0, np.zeros(n_cols, dtype=bool)
    fmax = np.finfo(np.float64).max
    col_max = np.zeros(n_cols, dtype=np.float64)
    col_min = np.full(n_cols, fmax, dtype=np.float64)
    col_nz = np.zeros(n_cols, dtype=bool)
    col_step = min(n_cols, 8_192)
    t_rows = max(1, (64 << 10) // max(8 * col_step, 8))
    for c0 in range(0, n_cols, col_step):
        c1 = min(c0 + col_step, n_cols)
        c_view = values if (c0 == 0 and c1 == n_cols) else values[:, c0:c1]
        for r0 in range(0, n_r, t_rows):
            r1 = min(r0 + t_rows, n_r)
            tile = c_view[r0:r1] if active_rows is None else c_view[active_rows[r0:r1]]
            abs_t = np.abs(tile)
            nz_t = abs_t > 0.0
            col_nz[c0:c1] |= np.any(nz_t, axis=0)
            np.maximum(col_max[c0:c1], np.max(abs_t, axis=0), out=col_max[c0:c1])
            np.minimum(
                col_min[c0:c1],
                np.min(np.where(nz_t, abs_t, fmax), axis=0),
                out=col_min[c0:c1],
            )
    if not np.any(col_nz):
        return np.zeros(n_cols, dtype=np.int32), 0, 0, col_nz
    hi = np.frexp(col_max)[1].astype(np.int32)
    lo = np.frexp(np.where(col_nz, col_min, 1.0))[1].astype(np.int32)
    target = (lo + hi) // 2
    s_min = hi - 1024
    s_max = np.maximum(0, lo + 1021)
    shift = np.where(col_nz, np.clip(target, s_min, s_max), 0).astype(np.int32)
    shifted_lo = int(np.min(lo[col_nz] - shift[col_nz]))
    shifted_hi = int(np.max(hi[col_nz] - shift[col_nz]))
    return shift, shifted_lo, shifted_hi, col_nz


def _mat_dot_mantissa_exp(
    A: NDArray, B: NDArray, *, round_subnormal: bool = False
) -> tuple[NDArray, NDArray]:
    """Compute ``A' B`` as ``(val, exp)`` in bounded tiled scratch without overflow/underflow."""
    p_a, p_b = A.shape[1], B.shape[1]
    if A.size == 0 or B.size == 0:
        return np.zeros((p_a, p_b), dtype=np.float64), np.zeros((p_a, p_b), dtype=np.int32)
    a_row_nz, _ = _row_col_nonzero_2d(A)
    b_row_nz, _ = _row_col_nonzero_2d(B)
    row_nz = a_row_nz & b_row_nz
    if not np.any(row_nz):
        return np.zeros((p_a, p_b), dtype=np.float64), np.zeros((p_a, p_b), dtype=np.int32)
    active_rows = None if bool(np.all(row_nz)) else np.flatnonzero(row_nz)
    n_r = A.shape[0] if active_rows is None else int(active_rows.size)
    n_bits = (max(1, n_r) - 1).bit_length()
    c_a, ac_lo, ac_hi, a_col_nz = _col_pow2_shifts(A, active_rows)
    c_b, bc_lo, bc_hi, b_col_nz = _col_pow2_shifts(B, active_rows)
    if not (np.any(a_col_nz) and np.any(b_col_nz)):
        return np.zeros((p_a, p_b), dtype=np.float64), np.zeros((p_a, p_b), dtype=np.int32)
    sub_pairs: list[tuple[int, int]] | None = None
    if ac_hi + bc_hi + n_bits <= 1022 and ac_lo + bc_lo >= -1022:
        has_ca = bool(np.any(c_a))
        has_cb = bool(np.any(c_b))
        t_rows = max(1, (64 << 10) // max(8 * (p_a + p_b), 8))
        val_out = np.zeros((p_a, p_b), dtype=np.float64)
        for r0 in range(0, n_r, t_rows):
            r1 = min(r0 + t_rows, n_r)
            a_tile = A[r0:r1] if active_rows is None else A[active_rows[r0:r1]]
            b_tile = B[r0:r1] if active_rows is None else B[active_rows[r0:r1]]
            if has_ca:
                a_tile = np.ldexp(a_tile, -c_a[None, :])
            if has_cb:
                b_tile = np.ldexp(b_tile, -c_b[None, :])
            val_out += a_tile.T @ b_tile
        exp_out = (c_a[:, None] + c_b[None, :]).astype(np.int32)
        if not round_subnormal:
            return val_out, exp_out
        sub_pairs = []
        for u in range(p_a):
            if not a_col_nz[u]:
                continue
            for v in range(p_b):
                if not b_col_nz[v]:
                    continue
                e_uv = int(exp_out[u, v])
                v_uv = float(val_out[u, v])
                if (v_uv != 0.0 and math.frexp(v_uv)[1] + e_uv <= -1021) or (
                    v_uv == 0.0 and e_uv <= -1021
                ):
                    sub_pairs.append((u, v))
        if not sub_pairs:
            return val_out, exp_out
    else:
        val_out = np.zeros((p_a, p_b), dtype=np.float64)
        exp_out = np.zeros((p_a, p_b), dtype=np.int32)
    target_pairs = (
        sub_pairs
        if sub_pairs is not None
        else [(u, v) for u in range(p_a) if a_col_nz[u] for v in range(p_b) if b_col_nz[v]]
    )
    for u, v in target_pairs:
        retired: list[tuple[float, int]] = []
        carry: list[tuple[float, int]] = []
        hi_cap: int | None = None
        while True:
            cur_max: int | None = None
            for r0 in range(0, n_r, 4_096):
                r1 = min(r0 + 4_096, n_r)
                r_sel = slice(r0, r1) if active_rows is None else active_rows[r0:r1]
                au = A[r_sel, u]
                bv = B[r_sel, v]
                nz = (au != 0.0) & (bv != 0.0)
                if not np.any(nz):
                    continue
                _, e_au = np.frexp(au[nz])
                _, e_bv = np.frexp(bv[nz])
                e_p = e_au.astype(np.int32) + e_bv.astype(np.int32)
                if hi_cap is not None:
                    e_p = e_p[e_p < hi_cap]
                    if e_p.size == 0:
                        continue
                cand = int(np.max(e_p))
                cur_max = cand if cur_max is None else max(cur_max, cand)
            if cur_max is None:
                break
            active_carry: list[tuple[float, int]] = []
            for pair in carry:
                if pair[1] > cur_max + 800:
                    retired.append(pair)
                else:
                    active_carry.append(pair)
            max_rem_e = max(cur_max, max((e for _, e in active_carry), default=cur_max))
            if _retired_decided(retired, max_rem_e):
                carry = active_carry
                break
            win_e = max_rem_e
            floor_e = win_e - 800
            partials: list[float] = []
            carry_below: list[tuple[float, int]] = []
            init_vals: list[float] = []
            for m_c, e_c in active_carry:
                if e_c >= floor_e:
                    init_vals.append(math.ldexp(m_c, e_c - win_e))
                else:
                    carry_below.append((m_c, e_c))
            if init_vals:
                _deflate_fsum_into(partials, init_vals)
            for r0 in range(0, n_r, 4_096):
                r1 = min(r0 + 4_096, n_r)
                r_sel = slice(r0, r1) if active_rows is None else active_rows[r0:r1]
                au = A[r_sel, u]
                bv = B[r_sel, v]
                nz = (au != 0.0) & (bv != 0.0)
                if not np.any(nz):
                    continue
                m_au, e_au = np.frexp(au[nz])
                m_bv, e_bv = np.frexp(bv[nz])
                e_p = e_au.astype(np.int32) + e_bv.astype(np.int32)
                sel = e_p >= floor_e
                if hi_cap is not None:
                    sel &= e_p < hi_cap
                if not np.any(sel):
                    continue
                p_v, err_v = _two_product_vec(m_au[sel], m_bv[sel])
                shift = e_p[sel] - win_e
                tile_vals = np.ldexp(p_v, shift).tolist()
                err_nz = err_v != 0.0
                if np.any(err_nz):
                    tile_vals.extend(np.ldexp(err_v[err_nz], shift[err_nz]).tolist())
                _deflate_fsum_into(partials, tile_vals)
            carry = carry_below
            for x in partials:
                if x != 0.0:
                    m_x, de_x = math.frexp(x)
                    carry.append((m_x, win_e + de_x))
            hi_cap = floor_e
        m_uv, e_uv, sticky = _collapse_expansion_with_sticky(retired + carry)
        if round_subnormal and (sub_pairs is not None or (m_uv != 0.0 and e_uv <= -1022)):
            val_out[u, v] = _round_sticky_to_float64(m_uv, e_uv, sticky)
            exp_out[u, v] = 0
        else:
            val_out[u, v] = m_uv
            exp_out[u, v] = e_uv
    return val_out, exp_out


def _contract_projected_by_bin(
    S: NDArray,
    table: NDArray,
    s_range: tuple[int, int],
    *,
    table_raw_bounds: tuple[int, int] | None = None,
) -> NDArray:
    """Compute ``S' table`` without intermediate overflow or amplified underflow."""
    s_lo, s_hi = s_range
    t_lo, t_hi = (
        _operand_exponent_bounds(_collapse_broadcast(table))
        if table_raw_bounds is None
        else table_raw_bounds
    )
    if (t_lo == 0 and t_hi == 0) or S.size == 0 or table.size == 0:
        return np.zeros((S.shape[1], table.shape[1]), dtype=np.float64)
    if _has_nonfinite(table, t_lo, t_hi):
        return S.T @ table
    n_bits = (max(1, S.shape[0]) - 1).bit_length()
    if s_hi + t_hi + n_bits <= 1022 and s_lo + t_lo >= -1022:
        return S.T @ table
    val, exp = _mat_dot_mantissa_exp(S, table, round_subnormal=True)
    with np.errstate(over="ignore", under="ignore"):
        return np.ldexp(val, exp)


def _contract_raw_by_bin(
    B: NDArray,
    R: NDArray,
    table: NDArray,
    *,
    b_raw_bounds: tuple[int, int] | None = None,
    r_raw_bounds: tuple[int, int] | None = None,
    table_raw_bounds: tuple[int, int] | None = None,
) -> NDArray:
    """Compute ``(B R)' table`` preserving representable products across raw exponent cliffs in bounded scratch."""
    b_lo, b_hi = (
        _operand_exponent_bounds(_collapse_broadcast(B)) if b_raw_bounds is None else b_raw_bounds
    )
    r_lo, r_hi = (
        _operand_exponent_bounds(_collapse_broadcast(R)) if r_raw_bounds is None else r_raw_bounds
    )
    t_lo, t_hi = (
        _operand_exponent_bounds(_collapse_broadcast(table))
        if table_raw_bounds is None
        else table_raw_bounds
    )
    if (
        _has_nonfinite(B, b_lo, b_hi)
        or _has_nonfinite(R, r_lo, r_hi)
        or _has_nonfinite(table, t_lo, t_hi)
    ):
        return R.T @ (B.T @ table)
    if (
        (b_lo == 0 and b_hi == 0)
        or (r_lo == 0 and r_hi == 0)
        or (t_lo == 0 and t_hi == 0)
        or B.size == 0
        or R.size == 0
        or table.size == 0
    ):
        return np.zeros((R.shape[1], table.shape[1]), dtype=np.float64)
    n_bits = (max(1, B.shape[0]) - 1).bit_length()
    k_bits = (max(1, B.shape[1]) - 1).bit_length()
    overflow_safe = b_hi + t_hi + n_bits <= 1022 and b_hi + t_hi + r_hi + n_bits + k_bits <= 1022
    normal_inputs = b_lo >= -1022 and r_lo >= -1022 and t_lo >= -1022
    underflow_safe = normal_inputs and b_lo + t_lo >= -1022 and b_lo + t_lo + r_lo >= -1022
    raw_scratch_small = B.shape[1] * table.shape[1] <= max(4_096, 2 * R.shape[1] * table.shape[1])
    if overflow_safe and underflow_safe and raw_scratch_small:
        raw = R.T @ (B.T @ table)
        raw_abs = _abs_mat_mul(R, _abs_mat_mul(B, table, trans_a=True), trans_a=True)
        if not np.any((raw_abs > 0.0) & (~np.isfinite(raw) | (np.abs(raw) < 0.0625 * raw_abs))):
            return raw
    b_row_nz, _ = _row_col_nonzero_2d(B)
    t_row_nz, _ = _row_col_nonzero_2d(table)
    row_nz = b_row_nz & t_row_nz
    p_u, p_v = R.shape[1], table.shape[1]
    if not np.any(row_nz):
        return np.zeros((p_u, p_v), dtype=np.float64)
    active_rows = None if bool(np.all(row_nz)) else np.flatnonzero(row_nz)
    n_r = B.shape[0] if active_rows is None else int(active_rows.size)
    c_t, tc_lo, tc_hi, t_col_nz = _col_pow2_shifts(table, active_rows)
    if not np.any(t_col_nz):
        return np.zeros((p_u, p_v), dtype=np.float64)
    k_len = B.shape[1]
    t_rows = max(1, (32 << 10) // max(8 * (min(k_len, 4_096) + p_u + p_v), 8))
    i32_min = np.iinfo(np.int32).min
    i32_max = np.iinfo(np.int32).max
    s_col_lo = np.full(p_u, i32_max, dtype=np.int32)
    s_col_hi = np.full(p_u, i32_min, dtype=np.int32)
    s_col_nz = np.zeros(p_u, dtype=bool)
    cached_small: tuple[NDArray, NDArray] | None = None
    b_pass_bounds = (b_lo, b_hi) if active_rows is None else None
    r_pass_bounds = (r_lo, r_hi)
    for r0 in range(0, n_r, t_rows):
        r1 = min(r0 + t_rows, n_r)
        r_sel: slice | NDArray = slice(r0, r1) if active_rows is None else active_rows[r0:r1]
        m_s, e_s = _safe_support_mantissa_exp(
            B,
            R,
            r_sel,
            b_raw_bounds=b_pass_bounds,
            r_raw_bounds=r_pass_bounds,
        )
        if r0 == 0 and r1 == n_r:
            cached_small = (m_s, e_s)
        for u in range(p_u):
            nz_u = m_s[:, u] != 0.0
            if np.any(nz_u):
                s_col_nz[u] = True
                eu = e_s[nz_u, u]
                s_col_lo[u] = min(int(s_col_lo[u]), int(np.min(eu)))
                s_col_hi[u] = max(int(s_col_hi[u]), int(np.max(eu)))
    if not np.any(s_col_nz):
        return np.zeros((p_u, p_v), dtype=np.float64)
    c_s = np.where(s_col_nz, (s_col_lo + s_col_hi) // 2, 0).astype(np.int32)
    sc_lo = int(np.min(s_col_lo[s_col_nz] - c_s[s_col_nz]))
    sc_hi = int(np.max(s_col_hi[s_col_nz] - c_s[s_col_nz]))
    n_r_bits = (max(1, n_r) - 1).bit_length()
    sub_pairs: list[tuple[int, int]] | None = None
    if (
        sc_hi <= 1022
        and sc_lo >= -1021
        and sc_hi + tc_hi + n_r_bits <= 1022
        and sc_lo + tc_lo >= -1022
    ):
        has_ct = bool(np.any(c_t))
        prod = np.zeros((p_u, p_v), dtype=np.float64)
        for r0 in range(0, n_r, t_rows):
            r1 = min(r0 + t_rows, n_r)
            r_sel = slice(r0, r1) if active_rows is None else active_rows[r0:r1]
            m_s, e_s = (
                cached_small
                if cached_small is not None
                else _safe_support_mantissa_exp(
                    B,
                    R,
                    r_sel,
                    b_raw_bounds=b_pass_bounds,
                    r_raw_bounds=r_pass_bounds,
                )
            )
            S_tile = np.where(m_s != 0.0, np.ldexp(m_s, e_s - c_s[None, :]), 0.0)
            T_tile = table[r_sel]
            if has_ct:
                T_tile = np.ldexp(T_tile, -c_t[None, :])
            prod += S_tile.T @ T_tile
        exp_mat = (c_s[:, None] + c_t[None, :]).astype(np.int32)
        with np.errstate(over="ignore", under="ignore"):
            out = np.ldexp(prod, exp_mat)
        sub_pairs = []
        for u in range(p_u):
            if not s_col_nz[u]:
                continue
            for v in range(p_v):
                if not t_col_nz[v]:
                    continue
                e_uv = int(exp_mat[u, v])
                v_uv = float(prod[u, v])
                if (v_uv != 0.0 and math.frexp(v_uv)[1] + e_uv <= -1021) or (
                    v_uv == 0.0 and e_uv <= -1021
                ):
                    sub_pairs.append((u, v))
        if not sub_pairs:
            return out
    else:
        out = np.zeros((p_u, p_v), dtype=np.float64)
    target_pairs = (
        sub_pairs
        if sub_pairs is not None
        else [(u, v) for u in range(p_u) if s_col_nz[u] for v in range(p_v) if t_col_nz[v]]
    )
    for u, v in target_pairs:
        retired: list[tuple[float, int]] = []
        carry: list[tuple[float, int]] = []
        hi_cap: int | None = None
        while True:
            cur_max: int | None = None
            for r0 in range(0, n_r, t_rows):
                r1 = min(r0 + t_rows, n_r)
                r_sel = slice(r0, r1) if active_rows is None else active_rows[r0:r1]
                m_s, e_s = (
                    cached_small
                    if cached_small is not None
                    else _safe_support_mantissa_exp(
                        B,
                        R,
                        r_sel,
                        b_raw_bounds=b_pass_bounds,
                        r_raw_bounds=r_pass_bounds,
                    )
                )
                t_v = table[r_sel, v]
                nz = (m_s[:, u] != 0.0) & (t_v != 0.0)
                if not np.any(nz):
                    continue
                _, e_tv = np.frexp(t_v[nz])
                e_p = e_s[nz, u] + e_tv.astype(np.int32)
                if hi_cap is not None:
                    e_p = e_p[e_p < hi_cap]
                    if e_p.size == 0:
                        continue
                cand = int(np.max(e_p))
                cur_max = cand if cur_max is None else max(cur_max, cand)
            if cur_max is None:
                break
            active_carry: list[tuple[float, int]] = []
            for pair in carry:
                if pair[1] > cur_max + 800:
                    retired.append(pair)
                else:
                    active_carry.append(pair)
            max_rem_e = max(cur_max, max((e for _, e in active_carry), default=cur_max))
            if _retired_decided(retired, max_rem_e):
                carry = active_carry
                break
            win_e = max_rem_e
            floor_e = win_e - 800
            partials: list[float] = []
            carry_below: list[tuple[float, int]] = []
            init_vals: list[float] = []
            for m_c, e_c in active_carry:
                if e_c >= floor_e:
                    init_vals.append(math.ldexp(m_c, e_c - win_e))
                else:
                    carry_below.append((m_c, e_c))
            if init_vals:
                _deflate_fsum_into(partials, init_vals)
            for r0 in range(0, n_r, t_rows):
                r1 = min(r0 + t_rows, n_r)
                r_sel = slice(r0, r1) if active_rows is None else active_rows[r0:r1]
                m_s, e_s = (
                    cached_small
                    if cached_small is not None
                    else _safe_support_mantissa_exp(
                        B,
                        R,
                        r_sel,
                        b_raw_bounds=b_pass_bounds,
                        r_raw_bounds=r_pass_bounds,
                    )
                )
                t_v = table[r_sel, v]
                nz = (m_s[:, u] != 0.0) & (t_v != 0.0)
                if not np.any(nz):
                    continue
                m_tv, e_tv = np.frexp(t_v[nz])
                e_p = e_s[nz, u] + e_tv.astype(np.int32)
                sel = e_p >= floor_e
                if hi_cap is not None:
                    sel &= e_p < hi_cap
                if not np.any(sel):
                    continue
                p_v, err_v = _two_product_vec(m_s[nz, u][sel], m_tv[sel])
                shift = e_p[sel] - win_e
                tile_vals = np.ldexp(p_v, shift).tolist()
                err_nz = err_v != 0.0
                if np.any(err_nz):
                    tile_vals.extend(np.ldexp(err_v[err_nz], shift[err_nz]).tolist())
                _deflate_fsum_into(partials, tile_vals)
            carry = carry_below
            for x in partials:
                if x != 0.0:
                    m_x, de_x = math.frexp(x)
                    carry.append((m_x, win_e + de_x))
            hi_cap = floor_e
        out[u, v] = _round_sticky_to_float64(*_collapse_expansion_with_sticky(retired + carry))
    return out


def _by_bin_block(disc, transposed: bool, table: NDArray, cache) -> NDArray:
    result = _by_bin_contraction(disc, cache, table, projects=_table_projects(cache, table, disc))
    return result.T if transposed else result


def _joint_table_kind(gm_i, gm_j) -> str | None:
    """``"supports"``, ``"level"``/``"level_t"`` or None: the pair's joint-histogram table.

    Two binned supports keep ``H`` where their histogram route would run
    over the pass's rows: the cells fit and the row route's estimated work
    is not the smaller (the rule of ``_cross_gram``'s support pair, for the
    whole pass rather than one block). A support and a binned spline-by-
    category level always form ``H`` (``_cross_gram_discrete_spline_categorical``).
    """
    from ..group_matrix import (
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
        SupportCompressedSSPGroupMatrix,
    )

    supports = (DiscretizedSSPGroupMatrix, SupportCompressedSSPGroupMatrix)
    level = DiscretizedSplineCategoricalGroupMatrix
    kinds = (type(gm_i), type(gm_j))
    if (
        not all(kind in (*supports, level) for kind in kinds)
        or gm_i.n_bins * gm_j.n_bins > _MAX_DISC_DISC_HIST_CELLS
    ):
        return None
    if all(kind in supports for kind in kinds):
        factors = (gm_i.B_unique, gm_i.R_inv, gm_j.B_unique, gm_j.R_inv)
        if not all(type(f) is np.ndarray and f.dtype == np.float64 for f in factors):
            return None
        p_i, p_j = gm_i.B_unique.shape[1], gm_j.B_unique.shape[1]
        hist_work = gm_i.n_bins * gm_j.n_bins * (1 + p_i) + gm_j.n_bins * p_i * p_j
        row_work = 128_000 + gm_i.shape[0] * (512 + p_i + p_j + p_i * p_j)
        return None if 4 * row_work < 3 * hist_work else "supports"
    if kinds == (DiscretizedSSPGroupMatrix, level) and hasattr(gm_j, "B_unique"):
        return "level"
    if kinds == (level, DiscretizedSSPGroupMatrix) and hasattr(gm_i, "B_unique"):
        return "level_t"
    return None


def _add_joint(kind: str, table, gm_i, gm_j, W: NDArray, cache) -> NDArray:
    """Add one block's rows into a joint histogram ``H``: the support's bins by the other's."""
    if kind == "supports":
        if table is None:
            table = np.zeros((gm_i.n_bins, gm_j.n_bins))
        _disc_disc_2d_hist_add(table, _native(gm_i.bin_idx), _native(gm_j.bin_idx), _native(W))
        return table
    disc, level = (gm_i, gm_j) if kind == "level" else (gm_j, gm_i)
    if table is None:
        table = np.zeros((disc.n_bins, level.n_bins))
    _rows_disc_disc_2d_hist_add(
        table,
        _native(level.row_idx),
        _native(disc.bin_idx),
        _native(level.bin_idx_level),
        _native(W),
    )
    return table


def _take_2d_tile(
    H: NDArray,
    active_rows: NDArray | None,
    r0: int,
    r1: int,
    active_cols: NDArray | None,
    c0: int,
    c1: int,
) -> NDArray:
    """Slice ``H`` on active tile ``(r0:r1, c0:c1)`` without copying outside the tile."""
    if active_rows is None:
        if active_cols is None:
            return H[r0:r1, c0:c1]
        return H[r0:r1][:, active_cols[c0:c1]]
    if active_cols is None:
        return H[:, c0:c1][active_rows[r0:r1]]
    return H[active_rows[r0:r1, None], active_cols[None, c0:c1]]


def _active_2d_exp_bounds(
    H: NDArray, active_rows: NDArray | None, active_cols: NDArray | None
) -> tuple[int, int]:
    """``(lo, hi)`` of ``H`` over ``(active_rows, active_cols)`` in <= 64 KiB scratch."""
    if active_rows is None and active_cols is None:
        return _operand_exponent_bounds(H)
    n_r = H.shape[0] if active_rows is None else int(active_rows.size)
    n_c = H.shape[1] if active_cols is None else int(active_cols.size)
    if n_r == 0 or n_c == 0:
        return 0, 0
    col_step = min(n_c, 8_192)
    t_rows = max(1, (64 << 10) // max(8 * col_step, 8))
    h_lo = 0
    h_hi = 0
    any_nz = False
    for r0 in range(0, n_r, t_rows):
        r1 = min(r0 + t_rows, n_r)
        for c0 in range(0, n_c, col_step):
            c1 = min(c0 + col_step, n_c)
            tile = _take_2d_tile(H, active_rows, r0, r1, active_cols, c0, c1)
            lo, hi = _operand_exponent_bounds(tile)
            if _has_nonfinite(tile, lo, hi):
                return -1024, 1024
            if lo != 0 or hi != 0:
                if not any_nz:
                    h_lo, h_hi = lo, hi
                    any_nz = True
                else:
                    h_lo = min(h_lo, lo)
                    h_hi = max(h_hi, hi)
    return h_lo, h_hi


def _bilinear_mantissa_exp_split(
    m_a: NDArray,
    e_a: NDArray,
    H: NDArray,
    m_b: NDArray,
    e_b: NDArray,
    active_rows: NDArray | None = None,
    active_cols: NDArray | None = None,
    *,
    round_subnormal: bool = False,
) -> tuple[NDArray, NDArray]:
    """Compute ``(m_a * 2**e_a)' H_active (m_b * 2**e_b)`` in zero-copy tiled scratch."""
    p_a, p_b = m_a.shape[1], m_b.shape[1]
    n_r = H.shape[0] if active_rows is None else int(active_rows.size)
    n_c = H.shape[1] if active_cols is None else int(active_cols.size)
    if n_r == 0 or n_c == 0 or p_a == 0 or p_b == 0:
        return np.zeros((p_a, p_b), dtype=np.float64), np.zeros((p_a, p_b), dtype=np.int32)
    h_sub_lo, h_sub_hi = _active_2d_exp_bounds(H, active_rows, active_cols)
    if h_sub_lo == 0 and h_sub_hi == 0:
        return np.zeros((p_a, p_b), dtype=np.float64), np.zeros((p_a, p_b), dtype=np.int32)
    bi_bits = (max(1, n_r) - 1).bit_length()
    bj_bits = (max(1, n_c) - 1).bit_length()
    h_dim = bi_bits + bj_bits
    c_a = np.zeros(p_a, dtype=np.int32)
    a_nz_cols = np.zeros(p_a, dtype=bool)
    a_c_lo = 0
    a_c_hi = 0
    any_a = False
    for u in range(p_a):
        nz = m_a[:, u] != 0.0
        if not np.any(nz):
            continue
        a_nz_cols[u] = True
        lo_u = int(np.min(e_a[nz, u]))
        hi_u = int(np.max(e_a[nz, u]))
        cu = (lo_u + hi_u) // 2
        c_a[u] = cu
        if not any_a:
            a_c_lo, a_c_hi = lo_u - cu, hi_u - cu
            any_a = True
        else:
            a_c_lo = min(a_c_lo, lo_u - cu)
            a_c_hi = max(a_c_hi, hi_u - cu)
    c_b = np.zeros(p_b, dtype=np.int32)
    b_nz_cols = np.zeros(p_b, dtype=bool)
    b_c_lo = 0
    b_c_hi = 0
    any_b = False
    for v in range(p_b):
        nz = m_b[:, v] != 0.0
        if not np.any(nz):
            continue
        b_nz_cols[v] = True
        lo_v = int(np.min(e_b[nz, v]))
        hi_v = int(np.max(e_b[nz, v]))
        cv = (lo_v + hi_v) // 2
        c_b[v] = cv
        if not any_b:
            b_c_lo, b_c_hi = lo_v - cv, hi_v - cv
            any_b = True
        else:
            b_c_lo = min(b_c_lo, lo_v - cv)
            b_c_hi = max(b_c_hi, hi_v - cv)
    if not (any_a and any_b):
        return np.zeros((p_a, p_b), dtype=np.float64), np.zeros((p_a, p_b), dtype=np.int32)
    e_h_shift = int(
        np.clip(-((h_sub_lo + h_sub_hi) // 2), min(0, -1021 - h_sub_lo), 1024 - h_sub_hi)
    )
    hs_lo, hs_hi = h_sub_lo + e_h_shift, h_sub_hi + e_h_shift
    # Tier 2: zero-copy tiled column-centered matmul.
    sub_pairs: dict[int, list[int]] | None = None
    if (
        a_c_lo >= -1021
        and a_c_hi <= 1022
        and b_c_lo >= -1021
        and b_c_hi <= 1022
        and a_c_hi + hs_hi + bi_bits <= 1022
        and a_c_hi + hs_hi + b_c_hi + h_dim <= 1022
        and a_c_lo + hs_lo >= -1022
        and a_c_lo + hs_lo + b_c_lo >= -1022
    ):
        A_c = np.where(m_a != 0.0, np.ldexp(m_a, e_a - c_a[None, :]), 0.0)
        B_c = np.where(m_b != 0.0, np.ldexp(m_b, e_b - c_b[None, :]), 0.0)
        if (
            active_rows is None
            and active_cols is None
            and (e_h_shift == 0 or H.nbytes <= (64 << 10))
        ):
            H_s = np.ldexp(H, e_h_shift) if e_h_shift else H
            val_out = np.dot(np.dot(A_c.T, H_s), B_c)
        else:
            col_step = min(n_c, 8_192)
            t_rows = max(1, (64 << 10) // max(8 * col_step, 8))
            val_out = np.zeros((p_a, p_b), dtype=np.float64)
            for c0 in range(0, n_c, col_step):
                c1 = min(c0 + col_step, n_c)
                left = np.zeros((p_a, c1 - c0), dtype=np.float64)
                for r0 in range(0, n_r, t_rows):
                    r1 = min(r0 + t_rows, n_r)
                    h_tile = _take_2d_tile(H, active_rows, r0, r1, active_cols, c0, c1)
                    if e_h_shift:
                        h_tile = np.ldexp(h_tile, e_h_shift)
                    left += np.dot(A_c[r0:r1].T, h_tile)
                val_out += np.dot(left, B_c[c0:c1])
        exp_out = (c_a[:, None] + c_b[None, :] - e_h_shift).astype(np.int32)
        if not round_subnormal:
            return val_out, exp_out
        sub_pairs = {}
        for u in range(p_a):
            if not a_nz_cols[u]:
                continue
            for v in range(p_b):
                if not b_nz_cols[v]:
                    continue
                e_uv = int(exp_out[u, v])
                v_uv = float(val_out[u, v])
                if (v_uv != 0.0 and math.frexp(v_uv)[1] + e_uv <= -1021) or (
                    v_uv == 0.0 and e_uv <= -1021
                ):
                    sub_pairs.setdefault(u, []).append(v)
        if not sub_pairs:
            return val_out, exp_out
    else:
        val_out = np.zeros((p_a, p_b), dtype=np.float64)
        exp_out = np.zeros((p_a, p_b), dtype=np.int32)
    # Tier 3: 2-pass zero-copy row/col-tiled exponent-equilibrated bilinear form (<= ~256 KiB scratch).
    u_iter = (
        list(sub_pairs.keys()) if sub_pairs is not None else [u for u in range(p_a) if a_nz_cols[u]]
    )
    for u in u_iter:
        nz_a = np.flatnonzero(m_a[:, u] != 0.0)
        all_a = nz_a.size == n_r
        ma_u = m_a[:, u] if all_a else m_a[nz_a, u]
        ea_u = e_a[:, u] if all_a else e_a[nz_a, u]
        row_idx_u = active_rows if all_a else (nz_a if active_rows is None else active_rows[nz_a])
        n_u = int(nz_a.size)
        v_iter = sub_pairs[u] if sub_pairs is not None else [v for v in range(p_b) if b_nz_cols[v]]
        for v in v_iter:
            nz_b = np.flatnonzero(m_b[:, v] != 0.0)
            all_b = nz_b.size == n_c
            mb_v = m_b[:, v] if all_b else m_b[nz_b, v]
            eb_v = e_b[:, v] if all_b else e_b[nz_b, v]
            col_idx_v = (
                active_cols if all_b else (nz_b if active_cols is None else active_cols[nz_b])
            )
            n_v = int(nz_b.size)
            col_step = 4_096 if n_v > 4_096 else n_v
            t_rows = max(1, (32 << 10) // max(8 * col_step, 8))
            retired: list[tuple[float, int]] = []
            carry: list[tuple[float, int]] = []
            hi_cap: int | None = None
            while True:
                cur_max: int | None = None
                for r0 in range(0, n_u, t_rows):
                    r1 = min(r0 + t_rows, n_u)
                    ea_seg = ea_u[r0:r1]
                    for c0 in range(0, n_v, col_step):
                        c1 = min(c0 + col_step, n_v)
                        h_tile = _take_2d_tile(H, row_idx_u, r0, r1, col_idx_v, c0, c1)
                        act = h_tile != 0.0
                        if not np.any(act):
                            continue
                        _, e_ht = np.frexp(h_tile)
                        tot = e_ht.astype(np.int32) + ea_seg[:, None] + eb_v[None, c0:c1]
                        if hi_cap is not None:
                            act = act & (tot < hi_cap)
                            if not np.any(act):
                                continue
                        cand_e = int(np.max(tot[act]))
                        cur_max = cand_e if cur_max is None else max(cur_max, cand_e)
                if cur_max is None:
                    break
                active_carry: list[tuple[float, int]] = []
                for pair in carry:
                    if pair[1] > cur_max + 800:
                        retired.append(pair)
                    else:
                        active_carry.append(pair)
                max_rem_e = max(cur_max, max((e for _, e in active_carry), default=cur_max))
                if _retired_decided(retired, max_rem_e):
                    carry = active_carry
                    break
                win_e = max_rem_e
                floor_e = win_e - 800
                carry_below: list[tuple[float, int]] = []
                in_win_carry: list[float] = []
                for m_c, e_c in active_carry:
                    if e_c >= floor_e:
                        in_win_carry.append(math.ldexp(m_c, e_c - win_e))
                    else:
                        carry_below.append((m_c, e_c))
                force_exact = sub_pairs is not None or (round_subnormal and win_e <= -1010)
                partials: list[float] = []
                use_fast = False
                if not force_exact:
                    tile_vals: list[float] = []
                    tile_abs_vals: list[float] = []
                    tile_cancelled = False
                    for r0 in range(0, n_u, t_rows):
                        r1 = min(r0 + t_rows, n_u)
                        ma_seg = ma_u[r0:r1]
                        ea_seg = ea_u[r0:r1]
                        for c0 in range(0, n_v, col_step):
                            c1 = min(c0 + col_step, n_v)
                            h_tile = _take_2d_tile(H, row_idx_u, r0, r1, col_idx_v, c0, c1)
                            act = h_tile != 0.0
                            if not np.any(act):
                                continue
                            m_ht, e_ht = np.frexp(h_tile)
                            tot = e_ht.astype(np.int32) + ea_seg[:, None] + eb_v[None, c0:c1]
                            if hi_cap is not None:
                                act = act & (tot < hi_cap)
                                if not np.any(act):
                                    continue
                            shift = tot - win_e
                            keep = act & (shift >= -800)
                            if not np.any(keep):
                                continue
                            H_uv = np.where(keep, np.ldexp(m_ht, np.where(keep, shift, 0)), 0.0)
                            mb_seg = mb_v[c0:c1]
                            tv = float(np.dot(np.dot(ma_seg, H_uv), mb_seg))
                            ta = float(np.dot(np.dot(np.abs(ma_seg), np.abs(H_uv)), np.abs(mb_seg)))
                            if ta > 0.0 and (not math.isfinite(tv) or abs(tv) < 0.0625 * ta):
                                tile_cancelled = True
                            tile_vals.append(tv)
                            tile_abs_vals.append(ta)
                    all_fast = [*in_win_carry, *tile_vals]
                    fast_sum = math.fsum(all_fast)
                    tot_abs = math.fsum(tile_abs_vals) + math.fsum(abs(x) for x in in_win_carry)
                    if (
                        not tile_cancelled
                        and math.isfinite(fast_sum)
                        and (tot_abs == 0.0 or abs(fast_sum) >= 0.0625 * tot_abs)
                    ):
                        _deflate_fsum_into(partials, all_fast)
                        use_fast = True
                if not use_fast:
                    if in_win_carry:
                        _deflate_fsum_into(partials, list(in_win_carry))
                    for r0 in range(0, n_u, t_rows):
                        r1 = min(r0 + t_rows, n_u)
                        ma_seg = ma_u[r0:r1]
                        ea_seg = ea_u[r0:r1]
                        for c0 in range(0, n_v, col_step):
                            c1 = min(c0 + col_step, n_v)
                            h_tile = _take_2d_tile(H, row_idx_u, r0, r1, col_idx_v, c0, c1)
                            act = h_tile != 0.0
                            if not np.any(act):
                                continue
                            m_ht, e_ht = np.frexp(h_tile)
                            tot = e_ht.astype(np.int32) + ea_seg[:, None] + eb_v[None, c0:c1]
                            if hi_cap is not None:
                                act = act & (tot < hi_cap)
                                if not np.any(act):
                                    continue
                            shift = tot - win_e
                            keep = act & (shift >= -800)
                            if not np.any(keep):
                                continue
                            ii, jj = np.nonzero(keep)
                            ma_k = ma_seg[ii]
                            mb_k = mb_v[c0 + jj]
                            mh_k = m_ht[ii, jj]
                            sh_k = shift[ii, jj]
                            p1, e1 = _two_product_vec(mh_k, ma_k)
                            p11, e11 = _two_product_vec(p1, mb_k)
                            exact_terms = np.ldexp(p11, sh_k).tolist()
                            nz_e11 = e11 != 0.0
                            if np.any(nz_e11):
                                exact_terms.extend(np.ldexp(e11[nz_e11], sh_k[nz_e11]).tolist())
                            nz_e1 = e1 != 0.0
                            if np.any(nz_e1):
                                p12, e12 = _two_product_vec(e1[nz_e1], mb_k[nz_e1])
                                sh_e1 = sh_k[nz_e1]
                                exact_terms.extend(np.ldexp(p12, sh_e1).tolist())
                                nz_e12 = e12 != 0.0
                                if np.any(nz_e12):
                                    exact_terms.extend(
                                        np.ldexp(e12[nz_e12], sh_e1[nz_e12]).tolist()
                                    )
                            _deflate_fsum_into(partials, exact_terms)
                carry = carry_below
                for x in partials:
                    if x != 0.0:
                        m_x, de_x = math.frexp(x)
                        carry.append((m_x, win_e + de_x))
                hi_cap = floor_e
            m_uv, e_uv, sticky = _collapse_expansion_with_sticky(retired + carry)
            if round_subnormal and (sub_pairs is not None or (m_uv != 0.0 and e_uv <= -1022)):
                val_out[u, v] = _round_sticky_to_float64(m_uv, e_uv, sticky)
                exp_out[u, v] = 0
            else:
                val_out[u, v] = m_uv
                exp_out[u, v] = e_uv
    return val_out, exp_out


def _bilinear_mantissa_exp(
    A: NDArray, H: NDArray, B: NDArray, *, round_subnormal: bool = False
) -> tuple[NDArray, NDArray]:
    """Compute ``A' H B`` as ``(val, exp)`` in bounded zero-copy tiled scratch."""
    p_a, p_b = A.shape[1], B.shape[1]
    if A.size == 0 or B.size == 0 or H.size == 0:
        return np.zeros((p_a, p_b), dtype=np.float64), np.zeros((p_a, p_b), dtype=np.int32)
    a_row_nz, _ = _row_col_nonzero_2d(A)
    b_row_nz, _ = _row_col_nonzero_2d(B)
    if not (np.any(a_row_nz) and np.any(b_row_nz)):
        return np.zeros((p_a, p_b), dtype=np.float64), np.zeros((p_a, p_b), dtype=np.int32)
    h_row_nz, h_col_nz = _row_col_nonzero_2d(H)
    row_nz = h_row_nz & a_row_nz
    col_nz = h_col_nz & b_row_nz
    if not (np.any(row_nz) and np.any(col_nz)):
        return np.zeros((p_a, p_b), dtype=np.float64), np.zeros((p_a, p_b), dtype=np.int32)
    active_rows = None if bool(np.all(row_nz)) else np.flatnonzero(row_nz)
    active_cols = None if bool(np.all(col_nz)) else np.flatnonzero(col_nz)
    A_sub = A if active_rows is None else A[active_rows]
    B_sub = B if active_cols is None else B[active_cols]
    m_a, e_a = np.frexp(A_sub)
    m_b, e_b = np.frexp(B_sub)
    return _bilinear_mantissa_exp_split(
        m_a,
        e_a.astype(np.int32),
        H,
        m_b,
        e_b.astype(np.int32),
        active_rows,
        active_cols,
        round_subnormal=round_subnormal,
    )


def _contract_projected_joint(
    S_i: NDArray,
    H: NDArray,
    S_j: NDArray,
    s_i_range: tuple[int, int],
    s_j_range: tuple[int, int],
    *,
    h_raw_bounds: tuple[int, int] | None = None,
) -> NDArray:
    """Compute ``S_i' H S_j`` without intermediate overflow or amplified underflow."""
    s_i_lo, s_i_hi = s_i_range
    s_j_lo, s_j_hi = s_j_range
    h_lo, h_hi = (
        _operand_exponent_bounds(_collapse_broadcast(H)) if h_raw_bounds is None else h_raw_bounds
    )
    if (h_lo == 0 and h_hi == 0) or S_i.size == 0 or S_j.size == 0:
        return np.zeros((S_i.shape[1], S_j.shape[1]), dtype=np.float64)
    if _has_nonfinite(H, h_lo, h_hi):
        return np.dot(np.dot(S_i.T, H), S_j)
    bi_bits = (max(1, H.shape[0]) - 1).bit_length()
    bj_bits = (max(1, H.shape[1]) - 1).bit_length()
    h_dim = bi_bits + bj_bits
    if (
        s_i_hi + h_hi + bi_bits <= 1022
        and s_i_hi + h_hi + s_j_hi + h_dim <= 1022
        and s_i_lo + h_lo >= -1022
        and s_i_lo + h_lo + s_j_lo >= -1022
    ):
        return np.dot(np.dot(S_i.T, H), S_j)
    val, exp = _bilinear_mantissa_exp(S_i, H, S_j, round_subnormal=True)
    with np.errstate(over="ignore", under="ignore"):
        return np.ldexp(val, exp)


def _contract_raw_joint(
    B_i: NDArray,
    R_i: NDArray | None,
    H: NDArray,
    B_j: NDArray,
    R_j: NDArray | None,
    *,
    bi_raw_bounds: tuple[int, int] | None = None,
    ri_raw_bounds: tuple[int, int] | None = None,
    bj_raw_bounds: tuple[int, int] | None = None,
    rj_raw_bounds: tuple[int, int] | None = None,
    h_raw_bounds: tuple[int, int] | None = None,
) -> NDArray:
    """Compute ``(B_i R_i)' H (B_j R_j)`` without raw-chain overflow, underflow, or cancellation loss."""
    bi_lo, bi_hi = (
        _operand_exponent_bounds(_collapse_broadcast(B_i))
        if bi_raw_bounds is None
        else bi_raw_bounds
    )
    bj_lo, bj_hi = (
        _operand_exponent_bounds(_collapse_broadcast(B_j))
        if bj_raw_bounds is None
        else bj_raw_bounds
    )
    h_lo, h_hi = (
        _operand_exponent_bounds(_collapse_broadcast(H)) if h_raw_bounds is None else h_raw_bounds
    )
    ri_lo, ri_hi = (
        (0, 0)
        if R_i is None
        else (
            _operand_exponent_bounds(_collapse_broadcast(R_i))
            if ri_raw_bounds is None
            else ri_raw_bounds
        )
    )
    rj_lo, rj_hi = (
        (0, 0)
        if R_j is None
        else (
            _operand_exponent_bounds(_collapse_broadcast(R_j))
            if rj_raw_bounds is None
            else rj_raw_bounds
        )
    )
    nonfinite = (
        _has_nonfinite(B_i, bi_lo, bi_hi)
        or _has_nonfinite(B_j, bj_lo, bj_hi)
        or _has_nonfinite(H, h_lo, h_hi)
        or (R_i is not None and _has_nonfinite(R_i, ri_lo, ri_hi))
        or (R_j is not None and _has_nonfinite(R_j, rj_lo, rj_hi))
    )
    if nonfinite:
        raw = np.dot(np.dot(B_i.T, H), B_j)
        if R_i is not None:
            raw = np.dot(R_i.T, raw)
        if R_j is not None:
            raw = np.dot(raw, R_j)
        return raw
    p_i = B_i.shape[1] if R_i is None else R_i.shape[1]
    p_j = B_j.shape[1] if R_j is None else R_j.shape[1]
    if (
        (bi_lo == 0 and bi_hi == 0)
        or (bj_lo == 0 and bj_hi == 0)
        or (h_lo == 0 and h_hi == 0)
        or (R_i is not None and ri_lo == 0 and ri_hi == 0)
        or (R_j is not None and rj_lo == 0 and rj_hi == 0)
        or p_i == 0
        or p_j == 0
    ):
        return np.zeros((p_i, p_j), dtype=np.float64)
    bi_bits = (max(1, H.shape[0]) - 1).bit_length()
    bj_bits = (max(1, H.shape[1]) - 1).bit_length()
    ki_bits = (max(1, B_i.shape[1]) - 1).bit_length()
    kj_bits = (max(1, B_j.shape[1]) - 1).bit_length()
    raw_hi = bi_hi + h_hi + bj_hi + bi_bits + bj_bits
    raw_lo = bi_lo + h_lo + bj_lo
    ri_top = ri_hi + ki_bits if R_i is not None else 0
    ri_bot = ri_lo if R_i is not None else 0
    overflow_safe = (
        bi_hi + h_hi + bi_bits <= 1022
        and raw_hi <= 1022
        and (R_i is None or raw_hi + ri_hi + ki_bits <= 1022)
        and (R_j is None or raw_hi + ri_top + rj_hi + kj_bits <= 1022)
    )
    normal_inputs = (
        bi_lo >= -1022
        and bj_lo >= -1022
        and h_lo >= -1022
        and (R_i is None or ri_lo >= -1022)
        and (R_j is None or rj_lo >= -1022)
    )
    underflow_safe = (
        normal_inputs
        and bi_lo + h_lo >= -1022
        and raw_lo >= -1022
        and (R_i is None or raw_lo + ri_lo >= -1022)
        and (R_j is None or raw_lo + ri_bot + rj_lo >= -1022)
    )
    k_i, k_j = B_i.shape[1], B_j.shape[1]
    n_j = H.shape[1]
    raw_scratch_small = (R_i is None and R_j is None) or (
        max(k_i * n_j, k_i * k_j, p_i * k_j) <= max(4_096, 2 * p_i * p_j)
    )
    if overflow_safe and underflow_safe and raw_scratch_small:
        raw = np.dot(np.dot(B_i.T, H), B_j)
        if R_i is not None:
            raw = np.dot(R_i.T, raw)
        if R_j is not None:
            raw = np.dot(raw, R_j)
        if R_i is None and R_j is None:
            return raw
        raw_abs = _abs_mat_mul(_abs_mat_mul(B_i, H, trans_a=True), B_j)
        if R_i is not None:
            raw_abs = _abs_mat_mul(R_i, raw_abs, trans_a=True)
        if R_j is not None:
            raw_abs = _abs_mat_mul(raw_abs, R_j)
        if not np.any((raw_abs > 0.0) & (~np.isfinite(raw) | (np.abs(raw) < 0.0625 * raw_abs))):
            return raw
    if R_i is None and R_j is None:
        raw_val, raw_exp = _bilinear_mantissa_exp(B_i, H, B_j, round_subnormal=True)
        with np.errstate(over="ignore", under="ignore"):
            return np.ldexp(raw_val, raw_exp)
    bi_row_nz, _ = _row_col_nonzero_2d(B_i)
    bj_row_nz, _ = _row_col_nonzero_2d(B_j)
    h_row_nz, h_col_nz = _row_col_nonzero_2d(H)
    row_nz = h_row_nz & bi_row_nz
    col_nz = h_col_nz & bj_row_nz
    if not (np.any(row_nz) and np.any(col_nz)):
        return np.zeros((p_i, p_j), dtype=np.float64)
    active_rows = None if bool(np.all(row_nz)) else np.flatnonzero(row_nz)
    active_cols = None if bool(np.all(col_nz)) else np.flatnonzero(col_nz)
    if R_i is None:
        bi_sub = B_i if active_rows is None else B_i[active_rows]
        m_si, e_si_raw = np.frexp(bi_sub)
        e_si = e_si_raw.astype(np.int32)
    else:
        m_si, e_si = _safe_support_mantissa_exp(
            B_i,
            R_i,
            active_rows,
            b_raw_bounds=(bi_lo, bi_hi) if active_rows is None else None,
            r_raw_bounds=(ri_lo, ri_hi),
        )
    if R_j is None:
        bj_sub = B_j if active_cols is None else B_j[active_cols]
        m_sj, e_sj_raw = np.frexp(bj_sub)
        e_sj = e_sj_raw.astype(np.int32)
    else:
        m_sj, e_sj = _safe_support_mantissa_exp(
            B_j,
            R_j,
            active_cols,
            b_raw_bounds=(bj_lo, bj_hi) if active_cols is None else None,
            r_raw_bounds=(rj_lo, rj_hi),
        )
    val, exp = _bilinear_mantissa_exp_split(
        m_si, e_si, H, m_sj, e_sj, active_rows, active_cols, round_subnormal=True
    )
    with np.errstate(over="ignore", under="ignore"):
        return np.ldexp(val, exp)


# The most binary orders a level cross's five operands may span together, each counted from 1, for
# its cancelled entries to be recovered on their own scale. Every bit of the chain's exact terms
# then lies above ``2**-(750 + 5 * 53)``, which float64 holds, and every sum below ``2**1022``, so
# powers of two taken out of the operands, as the general route takes them, change no rounding.
_RECOVERED_SPAN = 750


def _recovered_support(B: NDArray, R: NDArray) -> tuple[NDArray, NDArray]:
    """``(B @ R, |B| @ |R|)``, an entry that cancels rounded once from its exact sum.

    The values of ``_safe_support_mantissa_exp``: ``math.fsum`` of an entry's products and their
    errors is the sum its exponent-windowed expansion rounds, all of a support's entries at once.
    """
    support, sizes = B @ R, np.abs(B) @ np.abs(R)
    row, column = np.nonzero(np.abs(support) < 0.0625 * sizes)
    batch = max(1, (64 << 10) // (8 * B.shape[1]))
    for at in range(0, row.size, batch):
        part = slice(at, at + batch)
        terms = np.concatenate(_two_product_vec(B[row[part]], R[:, column[part]].T), axis=1)
        support[row[part], column[part]] = [math.fsum(entry) for entry in terms.tolist()]
    support += 0.0  # no negative zero
    return support, sizes


def _support_tile(R: NDArray) -> int:
    """The rows of ``B @ R`` that ``_safe_support_mantissa_exp`` forms at a time, 0 where it also
    cuts the columns."""
    k, p = R.shape
    across = (32 << 10) // (8 * p) if p else 0
    return (32 << 10) // (8 * across) if 1 < p <= 64 and 1 < k <= across else 0


def _recovered_rows(gm, active: NDArray, cache) -> NDArray:
    """The rows ``active`` of ``gm``'s recovered support, as the general route rounds them.

    BLAS rounds a row multiplied alone unlike the same row among others, and that route's last
    tile of rows may hold one.
    """
    basis = gm.B_unique
    rows = cache.recovered_support(gm)[0][active]
    if active.size % _support_tile(gm.R_inv) == 1:
        alone = basis[-1:] if active.size == len(basis) else basis[active[-1:]]
        rows[-1] = _recovered_support(alone, gm.R_inv)[0][0]
    return rows


def _recovered_level_joint(disc, level, H: NDArray, bounds, cache) -> NDArray | None:
    """``_contract_raw_joint``'s block where it cancels, from supports formed once an assembly.

    ``None`` leaves the block to that route: its operands span too much, or no entry is seen to
    cancel. An entry under ``0.062`` of its absolute terms is under that route's ``0.0625``
    however either rounds, so its raw chain need not be formed to know that it would be dropped.
    """
    h_bounds = _operand_exponent_bounds(H)
    if (
        h_bounds == (0, 0)
        or sum(max(0, hi) - min(0, lo) for lo, hi in (*bounds, h_bounds)) > _RECOVERED_SPAN
        or min(_support_tile(disc.R_inv), _support_tile(level.R_inv)) < 2
        or H.shape[1] > 8_192
    ):
        return None
    h_rows, h_cols = _row_col_nonzero_2d(H)
    rows = np.flatnonzero(h_rows & _row_col_nonzero_2d(disc.B_unique)[0])
    cols = np.flatnonzero(h_cols & _row_col_nonzero_2d(level.B_unique)[0])
    if not (rows.size and cols.size):
        return None
    S_i, S_j = _recovered_rows(disc, rows, cache), _recovered_rows(level, cols, cache)
    # The tiles of the joint table that ``_bilinear_mantissa_exp_split`` sums.
    whole = rows.size == H.shape[0] and cols.size == H.shape[1]
    if whole and (H.nbytes <= (64 << 10) or sum(h_bounds) // 2 == 0):
        block = S_i.T @ H @ S_j
    else:
        step = max(1, (64 << 10) // (8 * cols.size))
        table = H if whole else H[rows[:, None], cols]
        left = np.zeros((S_i.shape[1], cols.size))
        for at in range(0, rows.size, step):
            left += S_i[at : at + step].T @ table[at : at + step]
        block = np.zeros((S_i.shape[1], S_j.shape[1])) + left @ S_j
    sizes_i, sizes_j = (cache.recovered_support(gm)[1] for gm in (disc, level))
    cancels = np.abs(block) < 0.062 * (sizes_i.T @ np.abs(H) @ sizes_j)
    return block if cancels.any() else None


def _contract_level_joint(disc, level, H: NDArray, cache) -> NDArray:
    """``S_disc' H S_level`` by the raw chain, a block that cancels recovered."""
    factors = (disc.B_unique, disc.R_inv, level.B_unique, level.R_inv)
    if not all(_is_native_float64(operand) for operand in (*factors, H)):
        raw = np.dot(np.dot(disc.B_unique.T, H), level.B_unique)
        return disc.R_inv.T @ raw @ level.R_inv
    bounds = [cache.support_bounds(factor)[0] for factor in factors]
    block = _recovered_level_joint(disc, level, H, bounds, cache)
    if block is not None:
        return block
    return _contract_raw_joint(
        disc.B_unique,
        disc.R_inv,
        H,
        level.B_unique,
        level.R_inv,
        bi_raw_bounds=bounds[0],
        ri_raw_bounds=bounds[1],
        bj_raw_bounds=bounds[2],
        rj_raw_bounds=bounds[3],
    )


def _joint_block(kind: str, gm_i, gm_j, H: NDArray, cache) -> NDArray:
    """``S_i' H S_j``, associated as ``_cross_gram``'s histogram routes contract a block."""
    if kind == "supports":
        if _table_projects(cache, H, gm_i, gm_j):
            S_i = cache.solver_support(gm_i)
            S_j = cache.solver_support(gm_j)
            return _contract_projected_joint(
                S_i, H, S_j, cache.support_range(S_i), cache.support_range(S_j)
            )
        if (
            _is_native_float64(gm_i.B_unique)
            and _is_native_float64(gm_i.R_inv)
            and _is_native_float64(gm_j.B_unique)
            and _is_native_float64(gm_j.R_inv)
            and _is_native_float64(H)
        ):
            sb = getattr(cache, "support_bounds", None)
            return _contract_raw_joint(
                gm_i.B_unique,
                gm_i.R_inv,
                H,
                gm_j.B_unique,
                gm_j.R_inv,
                bi_raw_bounds=None if sb is None else sb(gm_i.B_unique)[0],
                ri_raw_bounds=None if sb is None else sb(gm_i.R_inv)[0],
                bj_raw_bounds=None if sb is None else sb(gm_j.B_unique)[0],
                rj_raw_bounds=None if sb is None else sb(gm_j.R_inv)[0],
            )
        raw = np.dot(np.dot(gm_i.B_unique.T, H), gm_j.B_unique)
        return gm_i.R_inv.T @ raw @ gm_j.R_inv
    disc, level = (gm_i, gm_j) if kind == "level" else (gm_j, gm_i)
    result = _contract_level_joint(disc, level, H, cache)
    return result if kind == "level" else result.T


def _hist_pair_key(
    idx_a: NDArray, idx_b: NDArray, n_a: int, n_b: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Order-independent index/size key matching :meth:`_BlockWeightCache.disc_disc_hist`."""
    a = (id(idx_a), int(n_a))
    b = (id(idx_b), int(n_b))
    return (a, b) if a <= b else (b, a)


class _HistRetention:
    """Which 2D scalar weight histograms an assembly may request more than once.

    Owner: one assembly's :class:`_BlockWeightCache`; lifetime: that assembly.
    Computed from the live group matrices right before tasks run, so a mutated
    group attribute is observed and every referenced index array remains alive
    through the assembly.  When any group is not a known built-in type (a
    subclass could request histograms dynamically) or its ``n_bins`` disagrees
    with its basis row count, construction returns ``None`` and the cache keeps
    every histogram.
    """

    __slots__ = ("_symmetric", "_left_counts", "_right_counts", "_tensor_pairs")

    def __init__(
        self,
        *,
        symmetric: bool,
        left_counts: dict[tuple[int, int], int],
        right_counts: dict[tuple[int, int], int],
        tensor_pairs: frozenset[tuple[tuple[int, int], tuple[int, int]]],
    ) -> None:
        self._symmetric = symmetric
        self._left_counts = left_counts
        self._right_counts = right_counts
        self._tensor_pairs = tensor_pairs

    @staticmethod
    def _collect(
        groups: Sequence[Any],
    ) -> tuple[dict[tuple[int, int], int], set[tuple[tuple[int, int], tuple[int, int]]]] | None:
        from ..group_matrix import (
            CategoricalGroupMatrix,
            DenseGroupMatrix,
            DiscretizedSCOPGroupMatrix,
            DiscretizedSplineCategoricalGroupMatrix,
            DiscretizedSSPGroupMatrix,
            DiscretizedTensorGroupMatrix,
            FactorSmoothGroupMatrix,
            RandomEffectGroupMatrix,
            SparseGroupMatrix,
            SparseSSPGroupMatrix,
            SplineCategoricalGroupMatrix,
            SupportCompressedSplineCategoricalGroupMatrix,
            SupportCompressedSSPGroupMatrix,
        )
        from ._group_matrix_core import OrdinaryPanelGroupMatrix

        non_hist_types = (
            DenseGroupMatrix,
            OrdinaryPanelGroupMatrix,
            SparseGroupMatrix,
            CategoricalGroupMatrix,
            RandomEffectGroupMatrix,
            FactorSmoothGroupMatrix,
            SparseSSPGroupMatrix,
            SplineCategoricalGroupMatrix,
            DiscretizedSplineCategoricalGroupMatrix,
            SupportCompressedSplineCategoricalGroupMatrix,
        )
        counts: dict[tuple[int, int], int] = {}
        tensor_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for gm in groups:
            gm_type = type(gm)
            if gm_type in (DiscretizedSSPGroupMatrix, SupportCompressedSSPGroupMatrix):
                n_rows = int(gm.B_unique.shape[0])
                if int(gm.n_bins) != n_rows:
                    return None
                token = (id(gm.bin_idx), n_rows)
                counts[token] = counts.get(token, 0) + 1
            elif gm_type is DiscretizedSCOPGroupMatrix:
                n_rows = int(gm.B_scop_unique.shape[0])
                if int(gm.n_bins) != n_rows:
                    return None
                token = (id(gm.bin_idx), n_rows)
                counts[token] = counts.get(token, 0) + 1
            elif gm_type is DiscretizedTensorGroupMatrix:
                n_rows = int(gm.B_unique.shape[0])
                if (
                    int(gm.n_bins) != n_rows
                    or int(gm.n_bins1) != int(gm.B1_unique_t.shape[0])
                    or int(gm.n_bins2) != int(gm.B2_unique_t.shape[0])
                ):
                    return None
                token = (id(gm.bin_idx), n_rows)
                counts[token] = counts.get(token, 0) + 1
                tensor_pairs.add(_hist_pair_key(gm.idx1, gm.idx2, gm.n_bins1, gm.n_bins2))
            elif gm_type not in non_hist_types:
                return None
        return counts, tensor_pairs

    @classmethod
    def for_symmetric(cls, groups: Sequence[Any]) -> _HistRetention | None:
        collected = cls._collect(groups)
        if collected is None:
            return None
        counts, tensor_pairs = collected
        return cls(
            symmetric=True,
            left_counts=counts,
            right_counts=counts,
            tensor_pairs=frozenset(tensor_pairs),
        )

    @classmethod
    def for_cross(
        cls, left_groups: Sequence[Any], right_groups: Sequence[Any]
    ) -> _HistRetention | None:
        left_collected = cls._collect(left_groups)
        if left_collected is None:
            return None
        right_collected = cls._collect(right_groups)
        if right_collected is None:
            return None
        left_counts, left_tensors = left_collected
        right_counts, right_tensors = right_collected
        return cls(
            symmetric=False,
            left_counts=left_counts,
            right_counts=right_counts,
            tensor_pairs=frozenset(left_tensors | right_tensors),
        )

    def retains(self, idx_a: NDArray, idx_b: NDArray, n_a: int, n_b: int) -> bool:
        a = (id(idx_a), int(n_a))
        b = (id(idx_b), int(n_b))
        pair = (a, b) if a <= b else (b, a)
        if pair in self._tensor_pairs:
            return True
        if self._symmetric:
            ca = self._left_counts.get(a, 0)
            if ca == 0:
                return True
            if a == b:
                return ca >= 3
            cb = self._left_counts.get(b, 0)
            if cb == 0:
                return True
            return ca > 1 or cb > 1
        if a == b:
            consumers = self._left_counts.get(a, 0) * self._right_counts.get(a, 0)
        else:
            consumers = self._left_counts.get(a, 0) * self._right_counts.get(
                b, 0
            ) + self._left_counts.get(b, 0) * self._right_counts.get(a, 0)
        return consumers == 0 or consumers > 1


class _BlockWeightCache:
    """Per-block-assembly cache for weighted discrete summaries.

    A pooled assembly gives each worker a view (:meth:`worker_view`) that shares
    entries via :class:`_SharedEntries` and owns its scratch, so no array is
    written by two workers. Weighted entries key on their weights' identity.
    ``factors`` shares fixed-factor products (:class:`PassFactors`), ``tables``
    (:meth:`PassTables.add`) keeps reserved pair tables, each written by its own
    task, and ``hist_retention`` (:class:`_HistRetention`) skips storing
    single-consumer 2D histograms; views for new weights keep no tables.
    """

    __slots__ = (
        "_batch",
        "_channel",
        "_hist2d",
        "_hist_orientation",
        "_hist_retention",
        "_profile",
        "_channel_scratch",
        "_cell_weights",
        "_supports",
        "_recovered",
        "_sparse_grams",
        "_weight_ranges",
        "_nonnegative_weights",
        "_support_ranges",
        "_cell_orders",
        "_shared",
        "_parts",
        "_queue",
        "_factors",
        "_tables",
    )

    def __init__(
        self,
        profile: dict[str, Any] | None = None,
        factors: PassFactors | None = None,
        tables: Callable[..., bool] | None = None,
        *,
        hist_retention: _HistRetention | None = None,
    ) -> None:
        self._batch: _ChannelBatch | None = None
        self._channel = 0
        self._hist2d: dict[tuple[int, int, int, int, int], NDArray] = {}
        self._hist_orientation: dict[tuple[int, int, int, int, int], bool] = {}
        self._hist_retention = hist_retention
        self._profile = profile
        self._channel_scratch = np.empty(0)
        self._cell_weights: dict[tuple[int, int], NDArray] = {}
        self._supports: dict[DiscretizedSSPGroupMatrix, NDArray] = {}
        self._recovered: dict[DiscretizedSSPGroupMatrix, tuple[NDArray, NDArray]] = {}
        self._sparse_grams: dict[tuple[SparseSSPGroupMatrix, int], tuple] = {}
        self._weight_ranges: dict[int, tuple[NDArray, bool, tuple[int, int]]] = {}
        self._nonnegative_weights: dict[int, tuple[NDArray, bool]] = {}
        self._support_ranges: dict[int, tuple[NDArray, tuple[int, int], tuple[int, int]]] = (
            {} if factors is None else factors.ranges
        )
        self._cell_orders: dict[DiscretizedTensorGroupMatrix, tuple[NDArray, NDArray]] = {}
        self._shared: _SharedEntries | None = None
        self._parts = 1
        self._queue = None
        self._factors = factors
        self._tables = tables

    def worker_view(
        self, shared: _SharedEntries, profile: dict[str, Any] | None, queue
    ) -> _BlockWeightCache:
        """One pool worker's cache: this assembly's entries, its own scratch and profile.

        ``queue`` runs a split block's parts (:meth:`run_parts`).  The view
        never holds a batch: batched assemblies are not pooled.
        """
        view = _BlockWeightCache(profile)
        for name in (
            "_hist2d",
            "_hist_orientation",
            "_hist_retention",
            "_cell_weights",
            "_supports",
            "_recovered",
            "_sparse_grams",
            "_weight_ranges",
            "_nonnegative_weights",
            "_support_ranges",
            "_cell_orders",
            "_factors",
            "_tables",
        ):
            setattr(view, name, getattr(self, name))
        view._shared = shared
        view._queue = queue
        return view

    def _once(self, store: dict, key, compute: Callable[[], Any]) -> tuple[Any, bool]:
        """``(store[key], formed)``, forming the entry with ``compute()`` if it is missing."""
        value = store.get(key)
        if value is not None:
            return value, False
        if self._shared is not None:
            _key, value, formed = self._shared.once(store, key, compute)
            return value, formed
        value = compute()
        store[key] = value
        return value, True

    def stage_parts(self) -> int:
        """How many parts the current block's row stage may be split into (1: whole)."""
        return self._parts

    def run_parts(self, count: int, part: Callable[[int], Any]) -> list:
        """``[part(0), ..., part(count - 1)]``, on idle pool workers too when pooled."""
        if self._queue is None or count < 2:
            return [part(index) for index in range(count)]
        return self._queue.run_parts(count, part)

    def for_new_weights(
        self,
        batch: _ChannelBatch | None = None,
        channel: int = 0,
        *,
        hist_retention: _HistRetention | None = None,
    ) -> _BlockWeightCache:
        """Share only fixed factors within one synchronous derivative call.

        The caller owns unchanged built-in groups for the whole call. Weighted
        products, range checks and scratch are fresh for every direction.
        A batched call also names the direction's channel in ``batch``.
        """
        child = _BlockWeightCache(self._profile, hist_retention=hist_retention)
        child._supports = self._supports
        child._recovered = self._recovered
        child._support_ranges = self._support_ranges
        child._factors = self._factors
        child._batch = batch
        child._channel = channel
        return child

    def channel_pass(self, W: NDArray, key, operands, cells: int, single, multi) -> NDArray:
        """``single()``, or W's slice of one row pass over the batch's channels.

        ``multi`` must give, along a trailing channel axis, exactly what
        ``single`` gives for each channel: the multi-channel kernels add each
        channel's rows in the single-weight order. Weights that are not this
        cache's channel, such as row subsets, take ``single`` unchanged.
        """
        batch = self._batch
        if batch is None or W is not batch.weights[self._channel]:
            return single()
        return batch.channel(key, operands, cells, self._channel, single, multi)

    def channel_width(self, W: NDArray, cells: int) -> int:
        """How many channels a :meth:`channel_pass` for W would form: 1 when unbatched."""
        batch = self._batch
        if batch is None or W is not batch.weights[self._channel]:
            return 1
        return batch.width(cells, self._channel)

    def weight_range(self, W: NDArray) -> tuple[bool, tuple[int, int]]:
        """Reuse the legacy guard and cross-bound contributions for row weights.

        Retain the array, so an identity key cannot outlive its owner. The
        legacy boolean is separate: exponent bounds round powers of two up.
        """
        entry, _formed = self._once(
            self._weight_ranges,
            id(W),
            lambda: (
                W,
                _tensor_operand_in_reassociation_range(_scan_form(W[:, None])),
                _cross_operand_bounds(W[:, None]),
            ),
        )
        return entry[1], entry[2]

    def nonnegative_weights(self, W: NDArray) -> bool:
        """One sign check per assembly; the retained operand prevents identity reuse."""
        entry, _ = self._once(self._nonnegative_weights, id(W), lambda: (W, bool(np.all(W >= 0))))
        return entry[1]

    def support_bounds(self, factor: NDArray) -> tuple[tuple[int, int], tuple[int, int]]:
        """Cache a fixed factor's raw and cross-bound contributions from one scan.

        Weighted partners may be reused scratch and must not enter this cache.
        An entry lasts as long as the :class:`PassFactors` holding it, whose owner
        reads its design's factors without changing them.
        """
        entry, _formed = self._once(
            self._support_ranges,
            id(factor),
            lambda: (factor, *_raw_and_cross_bounds(factor)),
        )
        return entry[1], entry[2]

    def support_range(self, factor: NDArray) -> tuple[int, int]:
        """Cache a fixed factor's complete cross-bound contributions."""
        return self.support_bounds(factor)[1]

    def cell_csr(self, gm: DiscretizedTensorGroupMatrix) -> tuple[NDArray, NDArray]:
        """Validate each grid once within an assembly with unchanged inputs.

        Keys own the grids. A fresh assembly and every uncached call validate
        live indices again; no cross-fit validation result is retained.
        """
        return self._once(self._cell_orders, gm, gm.cell_csr)[0]

    def release_channel_buffers(self) -> None:
        """Drop derived channel workspace before another route spends its budget.

        A pool worker drops only its own scratch: the permuted weights are
        the assembly's, shared with the other workers, which may be reading
        them (``_tensor_channel_workspace_bytes`` does not charge them).
        """
        self._channel_scratch = np.empty(0)
        if self._shared is None:
            self._cell_weights.clear()

    def sparse_gram(self, gm: SparseSSPGroupMatrix, weights: NDArray) -> tuple[NDArray, bool]:
        """Share a sparse diagonal's cancellation decision with its crosses.

        A cross may request the right diagonal early; the diagonal loop then
        reuses that same result. Keys retain the weights.
        """
        return self._once(
            self._sparse_grams,
            (gm, id(weights)),
            lambda: (
                weights,
                *(
                    gm._gram_with_projection(weights)
                    if self._batch is None
                    else gm._gram_with_projection(weights, _csr_gram=self._csr_gram)
                ),
            ),
        )[0][1:]

    def _csr_gram(self, data, indices, indptr, W, p, absolute_weights=False) -> NDArray:
        """``_csr_weighted_gram``, one pass shared by batched channels."""
        absolute = bool(absolute_weights)
        return self.channel_pass(
            W,
            ("csr_gram", id(data), id(indices), id(indptr), int(p), absolute),
            (data, indices, indptr),
            int(p) * int(p),
            lambda: _csr_weighted_gram(data, indices, indptr, _native(W), p, absolute_weights),
            lambda block, start, width: _csr_weighted_gram_channels(
                data, indices, indptr, block, start, width, p, absolute
            ),
        )

    def batch_bin_sums(self, idx: NDArray, W: NDArray, n_bins: int) -> NDArray | None:
        """``np.bincount(idx, W, minlength=n_bins)`` for a batched channel, else None."""
        batch = self._batch
        if batch is None or W is not batch.weights[self._channel]:
            return None
        return batch.channel(
            ("bins", id(idx), int(n_bins)),
            (idx,),
            int(n_bins),
            self._channel,
            lambda: np.bincount(idx, weights=W, minlength=n_bins),
            lambda block, start, width: _weighted_hist_channels(
                idx, None, block, start, width, n_bins, 1
            )[:, 0],
        )

    def solver_support(self, gm: DiscretizedSSPGroupMatrix) -> NDArray:
        """Project each live support once within this synchronous assembly.

        Keys retain the owning blocks. A new moments call creates a new cache, so
        changed weights and subsets cannot reuse a previous call's support, and a
        reparameterization has new factor arrays, which key their own projection.
        The :class:`PassFactors` serves every row block whose groups share the
        factors, for its owner's lifetime.
        """
        factors = self._factors

        def _build() -> NDArray:
            b_raw, b_bounds = self.support_bounds(gm.B_unique)
            r_raw, r_bounds = self.support_bounds(gm.R_inv)
            if factors is None:
                return _safe_support_projection(
                    gm.B_unique,
                    gm.R_inv,
                    b_cross_bounds=b_bounds,
                    r_cross_bounds=r_bounds,
                    b_raw_bounds=b_raw,
                    r_raw_bounds=r_raw,
                )
            return factors.projection(gm.B_unique, gm.R_inv)

        support, formed = self._once(self._supports, gm, _build)
        if formed:
            _profile_count(self._profile, "block_solver_support_builds")
        else:
            _profile_count(self._profile, "block_solver_support_reuses")
        return support

    def recovered_support(self, gm: DiscretizedSSPGroupMatrix) -> tuple[NDArray, NDArray]:
        """``_recovered_support`` of ``gm``'s factors, formed once in this assembly."""
        return self._once(self._recovered, gm, lambda: _recovered_support(gm.B_unique, gm.R_inv))[0]

    @property
    def supports(self) -> dict[DiscretizedSSPGroupMatrix, NDArray]:
        """Every projection ``solver_support`` formed in this assembly, keyed by its group."""
        return self._supports

    def cell_weights(self, order: NDArray, W: NDArray) -> NDArray:
        """``W`` in a grid tensor's cell order, permuted once per grid per build.

        Every partner of a grid tensor reads the same permutation -- ``order``
        is the grid's cached cell-CSR and ``W`` the build's weights -- so the
        entry is keyed on their identity, as ``disc_disc_hist``'s is.
        """
        permuted, formed = self._once(self._cell_weights, (id(order), id(W)), lambda: W[order])
        if not formed:
            _profile_count(self._profile, "block_cell_weight_reuses")
        return permuted

    def channel_accumulator(self, n_cells: int, width: int) -> NDArray:
        """One ``(n_cells, width)`` scratch per Gram build, grown to the largest request.

        The raw-band kernel writes every row, so the scratch is never zeroed
        and its pages are faulted in once per build rather than once per
        block.  Blocks are assembled one after another, so one buffer serves
        them all.
        """
        cells = n_cells * width
        if self._channel_scratch.size < cells:
            # No consumer keeps the borrowed scratch between cross blocks.
            # Release it before growth so old and new capacities do not overlap.
            self._channel_scratch = np.empty(0)
            self._channel_scratch = np.empty(cells)
        return self._channel_scratch[:cells].reshape(n_cells, width)

    @staticmethod
    def _key(idx_a: NDArray, idx_b: NDArray, W: NDArray, n_a: int, n_b: int):
        return (id(idx_a), id(idx_b), id(W), int(n_a), int(n_b))

    def disc_disc_hist(
        self,
        idx_a: NDArray,
        idx_b: NDArray,
        W: NDArray,
        n_a: int,
        n_b: int,
    ) -> NDArray:
        """``_disc_disc_2d_hist`` of one index pair, formed once per assembly.

        A grid formed for the reversed pair serves as its transpose, copied to
        C order: every cell sums the same weights in the same row order either
        way, so the copy is the value AND the layout a fresh grid has, and
        what reaches the contractions does not depend on which block formed
        the grid first, in a serial assembly or a pooled one.
        """

        def form() -> NDArray:
            t0 = perf_counter() if self._profile is not None else 0.0
            hist = _disc_disc_2d_hist(_native(idx_a), _native(idx_b), _native(W), n_a, n_b)
            _profile_elapsed(self._profile, "block_hist2d_s", t0)
            _profile_count(self._profile, "block_hist2d_builds")
            return hist

        if (
            self._batch is None
            and self._hist_retention is not None
            and not self._hist_retention.retains(idx_a, idx_b, n_a, n_b)
        ):
            return form()

        key = self._key(idx_a, idx_b, W, n_a, n_b)
        rev_key = self._key(idx_b, idx_a, W, n_b, n_a)

        if self._shared is not None:
            found, hist, formed = self._shared.once(self._hist2d, key, form, alternate=rev_key)
            if not formed:
                _profile_count(self._profile, "block_hist2d_reuses")
            return hist if found == key else np.ascontiguousarray(hist.T)

        cached = self._hist2d.get(key)
        if cached is not None:
            _profile_count(self._profile, "block_hist2d_reuses")
            return cached

        rev_cached = self._hist2d.get(rev_key)
        if rev_cached is not None:
            _profile_count(self._profile, "block_hist2d_reuses")
            return np.ascontiguousarray(rev_cached.T)

        if self._batch is not None:
            return self._batched_hist(key, rev_key, idx_a, idx_b, W, n_a, n_b)

        hist = form()
        self._hist2d[key] = hist
        return hist

    def _batched_hist(self, key, rev_key, idx_a, idx_b, W, n_a, n_b) -> NDArray:
        """Form a batched channel's grid, again wherever one assembly would reuse it.

        Batched channels retain no grids: one copy per channel would multiply
        the assembly's footprint by the channels. ``_hist_orientation`` records
        whether each key's retained grid would have been a transpose, so a
        repeated request returns the values and array layout reuse would.
        """
        formed = self._hist_orientation
        transposed = formed.get(key, rev_key in formed and not formed[rev_key])
        formed[key] = transposed
        if transposed:
            idx_a, idx_b, n_a, n_b = idx_b, idx_a, n_b, n_a
        hist = _weighted_hist(
            self,
            idx_a,
            idx_b,
            W,
            n_a,
            n_b,
            lambda: _disc_disc_2d_hist(_native(idx_a), _native(idx_b), _native(W), n_a, n_b),
        )
        return np.ascontiguousarray(hist.T) if transposed else hist

    def tensor_w_grid(self, gm: DiscretizedTensorGroupMatrix, W: NDArray) -> NDArray:
        return self.disc_disc_hist(gm.idx1, gm.idx2, W, gm.n_bins1, gm.n_bins2)

    def tensor_w_wz_grid(
        self, gm: DiscretizedTensorGroupMatrix, W: NDArray, Wz: NDArray
    ) -> tuple[NDArray, NDArray]:
        """Both weight grids of a tensor, in one fused pass when neither is formed yet.

        The fused kernel adds each grid's rows in the order
        ``_disc_disc_2d_hist`` does, so either route forms the same grids.
        In a pooled assembly the fused pass runs only if this worker claims
        both keys before any other worker forms or claims one of them.
        """
        w_key = self._key(gm.idx1, gm.idx2, W, gm.n_bins1, gm.n_bins2)
        wz_key = self._key(gm.idx1, gm.idx2, Wz, gm.n_bins1, gm.n_bins2)
        keys = (w_key,) if wz_key == w_key else (w_key, wz_key)
        claim = None if self._shared is None else self._shared.claim(self._hist2d, keys)
        w_grid = self._hist2d.get(w_key)
        wz_grid = self._hist2d.get(wz_key)
        if claim is not None or (self._shared is None and w_grid is None and wz_grid is None):
            grids = None
            try:
                t0 = perf_counter() if self._profile is not None else 0.0
                grids = _fused_2d_bincount_2(gm.idx1, gm.idx2, W, Wz, gm.n_bins1, gm.n_bins2)
                _profile_elapsed(self._profile, "block_hist2d_s", t0)
                _profile_count(self._profile, "block_hist2d_builds")
            finally:
                if claim is not None:
                    # One key stores the second grid, as the serial path's
                    # second assignment leaves it.
                    self._shared.publish(
                        self._hist2d, claim, keys, None if grids is None else grids[-len(keys) :]
                    )
            w_grid, wz_grid = grids
            if claim is None:
                self._hist2d[w_key] = w_grid
                self._hist2d[wz_key] = wz_grid
                if self._batch is not None:
                    self._hist_orientation[w_key] = self._hist_orientation[wz_key] = False
            return w_grid, wz_grid

        if w_grid is None:
            w_grid = self.tensor_w_grid(gm, W)
        if wz_grid is None:
            wz_grid = self.disc_disc_hist(gm.idx1, gm.idx2, Wz, gm.n_bins1, gm.n_bins2)
        return w_grid, wz_grid


def _channel_pass(cache, W: NDArray, key, operands, cells: int, single, multi) -> NDArray:
    """:meth:`_BlockWeightCache.channel_pass`, or ``single()`` without a cache."""
    if cache is None:
        return single()
    return cache.channel_pass(W, key, operands, cells, single, multi)


def _weighted_hist(cache, idx_a, idx_b, W, n_a: int, n_b: int, single) -> NDArray:
    """``single()``, a weighted index-pair histogram, shared by batched channels."""
    return _channel_pass(
        cache,
        W,
        ("hist", id(idx_a), id(idx_b), int(n_a), int(n_b)),
        (idx_a, idx_b),
        int(n_a) * int(n_b),
        single,
        lambda block, start, width: _weighted_hist_channels(
            idx_a, idx_b, block, start, width, n_a, n_b
        ),
    )


def _runtime_group_matrix_types():
    """Import group-matrix runtime classes lazily to avoid circular imports."""
    from ..group_matrix import (
        CategoricalGroupMatrix,
        DiscretizedSCOPGroupMatrix,
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
        DiscretizedTensorGroupMatrix,
        SparseGroupMatrix,
        SparseSSPGroupMatrix,
        SplineCategoricalGroupMatrix,
    )

    return (
        CategoricalGroupMatrix,
        DiscretizedSCOPGroupMatrix,
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
        DiscretizedTensorGroupMatrix,
        SparseGroupMatrix,
        SparseSSPGroupMatrix,
        SplineCategoricalGroupMatrix,
    )


def _agg_by_bin_fits(gm: GroupMatrix, n_bins: int, *, extra_width: int = 0) -> bool:
    """Whether ``_agg_by_bin``'s output is small enough to materialise.

    Its result is ``(n_bins, gm.shape[1])``, with rows from the block supplying the
    bins and width from the block aggregated: the cross shape, bounded by no
    support gate.  ``extra_width`` charges any same-bin mapped output that must
    coexist with the raw aggregate.
    """
    return int(n_bins) * (_agg_by_bin_width(gm) + extra_width) <= _MAX_AGGREGATE_CELLS


def _agg_by_bin_width(gm: GroupMatrix) -> int:
    """The width ``_agg_by_bin`` actually ALLOCATES at, not the width it returns.

    The SSP branches aggregate in basis space and only then apply ``R_inv``, so
    the intermediate is ``_p_b`` wide while ``shape[1]`` is the post-transform
    width -- 600 against 4 on the pairing that exposed this.  Budgeting against
    the returned width silently permits the allocation it is meant to stop.
    """
    width = getattr(gm, "_p_b", None)
    if width is not None:
        return int(width)
    matrix = getattr(gm, "M", None)
    if matrix is not None:
        return int(matrix.shape[1])
    unique = getattr(gm, "B_unique", None)
    if unique is not None:
        return max(int(unique.shape[1]), int(gm.shape[1]))
    return int(gm.shape[1])


def _agg_by_bin(
    gm: GroupMatrix,
    bin_idx: NDArray,
    W: NDArray,
    n_bins: int,
    cache: _BlockWeightCache | None = None,
) -> NDArray:
    """Aggregate W * gm's columns by bin index → (n_bins, p_g) dense array.

    Dispatches to the most efficient kernel for each GroupMatrix type:
    - SparseGroupMatrix: CSR-aware kernel (avoids toarray, O(nnz) not O(n*p))
    - SparseSSPGroupMatrix: CSR kernel in B-spline space + R_inv transform
    - DenseGroupMatrix / other: fused dense kernel (avoids W-broadcast alloc)
    """
    (
        CategoricalGroupMatrix,
        DiscretizedSCOPGroupMatrix,
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
        _DiscretizedTensorGroupMatrix,
        SparseGroupMatrix,
        SparseSSPGroupMatrix,
        SplineCategoricalGroupMatrix,
    ) = _runtime_group_matrix_types()
    from ..group_matrix import FactorSmoothGroupMatrix

    if isinstance(gm, CategoricalGroupMatrix):
        return _weighted_hist(
            cache,
            bin_idx,
            gm.codes,
            W,
            n_bins,
            gm.n_levels,
            lambda: _cat_weighted_bincount(
                _native(gm.codes), _native(bin_idx), _native(W), n_bins, gm.n_levels
            ),
        )
    if isinstance(gm, SparseGroupMatrix):
        return _csr_weighted_bincount(
            np.asarray(gm.M.data, dtype=np.float64),
            gm.M.indices,
            gm.M.indptr,
            gm.M.shape[1],
            _native(bin_idx),
            W,
            n_bins,
        )
    if isinstance(gm, SparseSSPGroupMatrix):
        if type(gm) is SparseSSPGroupMatrix:
            local_cache = _BlockWeightCache() if cache is None else cache
            if local_cache.sparse_gram(gm, W)[1]:
                return _aggregate_group_matrix_columns(gm, bin_idx, W, n_bins)
        data, indices, indptr = gm._data, gm._indices, gm._indptr
        B_agg = _channel_pass(
            cache,
            W,
            ("csr_bins", id(data), id(indices), id(indptr), id(bin_idx), int(n_bins)),
            (data, indices, indptr, bin_idx),
            int(n_bins) * gm._p_b,
            lambda: _csr_weighted_bincount(
                data, indices, indptr, gm._p_b, _native(bin_idx), W, n_bins
            ),
            lambda block, start, width: _csr_weighted_bincount_channels(
                data, indices, indptr, gm._p_b, _native(bin_idx), block, start, width, n_bins
            ),
        )
        return B_agg @ gm.R_inv
    if isinstance(gm, DiscretizedSplineCategoricalGroupMatrix):
        rows = gm.row_idx
        # Chunked: the other branches decline into ``_aggregate_group_matrix_columns``
        # (column-at-a-time, bounded), whereas this one expands the level per row.
        # Reached when ``_cross_gram_discrete_spline_categorical`` declines at its cell
        # cap.  ``B_unique @ R_inv`` is bounded by the support gate; the gather off it is
        # not.
        return _chunked_support_bincount_2d(
            bin_idx[rows], W[rows], gm.B_unique @ gm.R_inv, gm.bin_idx_level, n_bins
        )
    if isinstance(gm, SplineCategoricalGroupMatrix):
        rows = gm.row_idx
        B_agg = _csr_weighted_bincount(
            gm._data,
            gm._indices,
            gm._indptr,
            gm._p_b,
            _native(bin_idx[rows]),
            W[rows],
            n_bins,
        )
        return B_agg @ gm.R_inv
    if isinstance(gm, DiscretizedSCOPGroupMatrix):
        n_cells = n_bins * gm.n_bins
        if n_cells <= _MAX_DISC_DISC_HIST_CELLS:
            weight_grid = _disc_disc_2d_hist(
                _native(bin_idx),
                _native(gm.bin_idx),
                _native(W),
                n_bins,
                gm.n_bins,
            )
            return weight_grid @ gm.B_scop_unique
        return _aggregate_group_matrix_columns(gm, bin_idx, W, n_bins)
    if isinstance(gm, DiscretizedSSPGroupMatrix):
        n_cells = n_bins * gm.n_bins
        if n_cells <= _MAX_DISC_DISC_HIST_CELLS:
            weight_grid = _disc_disc_2d_hist(
                _native(bin_idx),
                _native(gm.bin_idx),
                _native(W),
                n_bins,
                gm.n_bins,
            )
            return (weight_grid @ gm.B_unique) @ gm.R_inv
        return _aggregate_group_matrix_columns(gm, bin_idx, W, n_bins)
    if isinstance(gm, FactorSmoothGroupMatrix):
        return _aggregate_group_matrix_columns(gm, bin_idx, W, n_bins)
    X = gm.toarray()
    return _weighted_bincount_2d(_native(bin_idx), _native(W), _native(X), n_bins)


def _aggregate_group_matrix_columns(
    gm: GroupMatrix,
    bin_idx: NDArray,
    W: NDArray,
    n_bins: int,
) -> NDArray:
    """Aggregate a compact matrix by bins without an observation-by-column temporary."""
    result = np.empty((n_bins, gm.shape[1]), dtype=np.float64)
    unit = np.zeros(gm.shape[1], dtype=np.float64)
    for column in range(gm.shape[1]):
        unit[column] = 1.0
        values = gm.matvec(unit)
        result[:, column] = np.bincount(
            bin_idx,
            weights=W * values,
            minlength=n_bins,
        )
        unit[column] = 0.0
    return result


def _cross_gram_tensor_tensor(
    gm_i: DiscretizedTensorGroupMatrix,
    gm_j: DiscretizedTensorGroupMatrix,
    W: NDArray,
    cache: _BlockWeightCache | None = None,
) -> NDArray:
    """Cross-gram between two tensor groups sharing the same marginals.

    Used for decomposed tensor subgroups (bilinear × wiggly) that share
    the same B1_unique, B2_unique, idx1, idx2 but have different R_inv.
    """
    if cache is None:
        w_grid = _disc_disc_2d_hist(
            _native(gm_i.idx1), _native(gm_i.idx2), _native(W), gm_i.n_bins1, gm_i.n_bins2
        )
    else:
        cache.release_channel_buffers()
        w_grid = cache.tensor_w_grid(gm_i, W)
    G_raw = gm_i._factored_gram_raw(w_grid)
    return gm_i.R_inv.T @ G_raw @ gm_j.R_inv


def _tensor_margin_parts(
    gm: DiscretizedTensorGroupMatrix,
    margin: int,
) -> tuple[NDArray, NDArray, int, NDArray, NDArray, int, bool]:
    if margin == 1:
        return (
            gm.B1_unique_t,
            gm.idx1,
            gm.n_bins1,
            gm.B2_unique_t,
            gm.idx2,
            gm.n_bins2,
            True,
        )
    return (
        gm.B2_unique_t,
        gm.idx2,
        gm.n_bins2,
        gm.B1_unique_t,
        gm.idx1,
        gm.n_bins1,
        False,
    )


def _margin_bins(gm: DiscretizedTensorGroupMatrix, margin: int) -> tuple[int, int]:
    """Bin counts of ``margin`` and of the other margin."""
    return (gm.n_bins1, gm.n_bins2) if margin == 1 else (gm.n_bins2, gm.n_bins1)


def _shared_margin_fits(
    gm_i: DiscretizedTensorGroupMatrix,
    margin_i: int,
    gm_j: DiscretizedTensorGroupMatrix,
    margin_j: int,
) -> bool:
    """O(1) admission of one pairing: equal bin counts and the three-way cell cap.

    Checked BEFORE the O(n) index comparison of ``_same_discrete_margin``: at
    the default 256 bins every pairing is over the cap, so comparing first
    would cost four full row passes per tensor pair per Gram build for a
    route the pair can never take.
    """
    n_shared, n_other_i = _margin_bins(gm_i, margin_i)
    n_shared_j, n_other_j = _margin_bins(gm_j, margin_j)
    return n_shared == n_shared_j and n_shared * n_other_i * n_other_j <= _MAX_DISC_DISC_HIST_CELLS


def _same_discrete_margin(
    gm_i: DiscretizedTensorGroupMatrix,
    margin_i: int,
    gm_j: DiscretizedTensorGroupMatrix,
    margin_j: int,
) -> bool:
    """The O(n) row-index comparison, for a pairing ``_shared_margin_fits`` admitted."""
    _B_i, idx_i, *_ = _tensor_margin_parts(gm_i, margin_i)
    _B_j, idx_j, *_ = _tensor_margin_parts(gm_j, margin_j)
    return np.array_equal(idx_i, idx_j)


def _cross_gram_tensor_tensor_shared_margin(
    gm_i: DiscretizedTensorGroupMatrix,
    gm_j: DiscretizedTensorGroupMatrix,
    W: NDArray,
    cache: _BlockWeightCache | None = None,
) -> NDArray | None:
    """Cross-Gram for two tensor terms sharing one marginal index under the cell cap.

    A pair sharing both margins takes this route when exactly one pairing is
    under the cap and declines (to the channel route) when both are.
    """
    matches = [
        (margin_i, margin_j)
        for margin_i in (1, 2)
        for margin_j in (1, 2)
        if _shared_margin_fits(gm_i, margin_i, gm_j, margin_j)
        and _same_discrete_margin(gm_i, margin_i, gm_j, margin_j)
    ]
    if len(matches) != 1:
        return None
    if cache is not None:
        cache.release_channel_buffers()

    margin_i, margin_j = matches[0]
    (
        B_shared_i,
        idx_shared,
        n_shared,
        B_other_i,
        idx_other_i,
        n_other_i,
        i_shared_first,
    ) = _tensor_margin_parts(gm_i, margin_i)
    (
        B_shared_j,
        _idx_shared_j,
        _n_shared_j,
        B_other_j,
        idx_other_j,
        n_other_j,
        j_shared_first,
    ) = _tensor_margin_parts(gm_j, margin_j)

    n_cells = n_shared * n_other_i * n_other_j
    flat = (idx_shared * n_other_i + idx_other_i) * n_other_j + idx_other_j
    joint = np.bincount(flat, weights=W, minlength=n_cells).reshape(
        n_shared,
        n_other_i,
        n_other_j,
    )

    K_shared_i = B_shared_i.shape[1]
    K_other_i = B_other_i.shape[1]
    K_shared_j = B_shared_j.shape[1]
    K_other_j = B_other_j.shape[1]
    raw4 = np.zeros(
        (K_shared_i, K_other_i, K_shared_j, K_other_j),
        dtype=np.float64,
    )
    for idx in range(n_shared):
        other_cross = B_other_i.T @ joint[idx] @ B_other_j
        raw4 += np.einsum(
            "p,q,rs->prqs",
            B_shared_i[idx],
            B_shared_j[idx],
            other_cross,
            optimize=True,
        )

    axes = (
        (0, 1) if i_shared_first else (1, 0),
        (2, 3) if j_shared_first else (3, 2),
    )
    raw = raw4.transpose(*axes[0], *axes[1]).reshape(
        gm_i.R_inv.shape[0],
        gm_j.R_inv.shape[0],
    )
    return gm_i.R_inv.T @ raw @ gm_j.R_inv


def _tensor_channel_workspace_bytes(
    grid: DiscretizedTensorGroupMatrix,
    chan: DiscretizedTensorGroupMatrix,
    width: int,
    cache: _BlockWeightCache | None,
    *,
    raw: bool,
    retain_buffers: bool = True,
) -> int:
    """Bound one block's per-operation workspace: its histogram and stage buffers.

    Not a whole-model RSS limit.  The grid's cell order (``grid.cell_csr()``) and
    the build cache's permuted weights are fit-owned and outlive the call, so they
    are not charged.  The O(n) stage-one gathers (``_gather_cell_order``, ``16 n``
    bytes), the permuted weights of a call without a cache, the histogram, any
    retained scratch and the stage-two contraction are charged, so admission still
    depends on ``n``.
    """
    n, cells = len(grid.idx1), grid.n_bins1 * grid.n_bins2
    index_bytes = np.dtype(np.intp).itemsize
    scratch = 0 if cache is None or not retain_buffers else cache._channel_scratch.nbytes
    histogram = 8 * cells * width
    base = max(scratch, histogram) if raw else scratch + histogram
    stage1 = (2 * index_bytes + (8 if cache is None else 0)) * n + 8 * width if raw else 0
    k1, k2 = grid.B1_unique_t.shape[1], grid.B2_unique_t.shape[1]
    p_grid, p_chan = grid.shape[1], chan.shape[1]
    stage2 = 8 * (
        k1 * grid.n_bins2 * width  # tmp
        + k1 * k2 * width  # raw
        + k2 * width  # one contraction result while assigning into raw
        + p_grid * width
        + p_grid * p_chan  # the two final products
        + (width * p_chan if raw else 0)  # projected channel map
    )
    # Marginal snapshots are model storage. Their array_equal comparison uses
    # one byte per entry before allocating H, alongside any retained scratch.
    validation = scratch + max(chan.B1_unique_t.size, chan.B2_unique_t.size) if raw else 0
    return max(validation, base + max(stage1, stage2))


def _tensor_channel_histogram(
    grid: DiscretizedTensorGroupMatrix,
    chan: DiscretizedTensorGroupMatrix,
    W: NDArray,
    cache: _BlockWeightCache | None,
    profile: dict[str, Any] | None,
) -> tuple[NDArray, NDArray] | None:
    """Stage 1 of the channel route: ``H`` over the cells of ``grid``, and the map
    carrying its channels onto ``chan``'s solver columns.

    Raw bands accumulate in cell order and project after contraction; the dense
    stage gathers stored joint rows.  Both must fit the per-operation byte budget
    (``_tensor_channel_workspace_bytes``).  Clears derived build-cache buffers
    under memory pressure and declines to the row route only if neither stage fits.
    """
    n1, n2 = grid.n_bins1, grid.n_bins2
    band = chan.raw_channels
    for raw in (True, False):
        if raw:
            if band is None or not _cross_factors_in_range(
                W,
                grid.B1_unique_t,
                grid.B2_unique_t,
                grid.R_inv,
                band.values1,
                band.values2,
                band.projection,
                chan.R_inv,
                cache=cache,
            ):
                continue
            width = band.projection.shape[0]
        else:
            width = chan.B_unique.shape[1]
        if n1 * n2 * width > _MAX_AGGREGATE_CELLS:
            continue
        workspace = _tensor_channel_workspace_bytes(grid, chan, width, cache, raw=raw)
        if cache is not None and workspace > _MAX_CROSS_EXPANSION_BYTES:
            workspace = _tensor_channel_workspace_bytes(
                grid, chan, width, cache, raw=raw, retain_buffers=False
            )
            if workspace <= _MAX_CROSS_EXPANSION_BYTES:
                cache.release_channel_buffers()
        if workspace > _MAX_CROSS_EXPANSION_BYTES:
            continue
        if raw and chan._current_raw_channels() is None:
            continue
        if not raw:
            H = _disc_disc_2d_hist_channels(
                grid.idx1, grid.idx2, chan.bin_idx, W, chan.B_unique, n1, n2
            )
            return H, chan.R_inv
        assert band is not None
        ptr, order = grid.cell_csr() if cache is None else cache.cell_csr(grid)
        H = (
            np.empty((n1 * n2, width))
            if cache is None
            else cache.channel_accumulator(n1 * n2, width)
        )
        parts = 1 if cache is None else cache.stage_parts()
        if parts > 1:
            w = cache.cell_weights(order, W)
            _cell_hist_raw_kron_parts(cache, parts, ptr, order, chan, w, band, H)
            _profile_count(profile, "block_cross_tensor_tensor_channel_split")
        else:
            bin1, bin2 = _gather_cell_order(order, chan.idx1, chan.idx2)
            w = W[order] if cache is None else cache.cell_weights(order, W)
            _cell_hist_raw_kron(
                ptr,
                bin1,
                bin2,
                w,
                band.offsets1,
                band.values1,
                band.offsets2,
                band.values2,
                band.k2_raw,
                H,
            )
            del bin1, bin2
        del w
        _profile_count(profile, "block_cross_tensor_tensor_channel_raw")
        return H, band.projection @ chan.R_inv
    return None


def _cell_ranges(ptr: NDArray, parts: int) -> list[tuple[int, int]]:
    """Split a grid's cells into at most ``parts`` contiguous runs of about equal rows.

    A function of the cell pointer and ``parts`` alone.  Every run is
    non-empty; a cell is never split, since its rows sum into one row of H.
    """
    n_cells, n_rows = ptr.shape[0] - 1, int(ptr[-1])
    targets = (np.arange(1, parts, dtype=np.int64) * n_rows) // parts
    bounds = np.unique(np.concatenate(([0], np.searchsorted(ptr, targets, side="left"), [n_cells])))
    return [(int(lo), int(hi)) for lo, hi in zip(bounds[:-1], bounds[1:], strict=True) if hi > lo]


def _cell_hist_raw_kron_parts(cache, parts, ptr, order, chan, w, band, H) -> None:
    """``_cell_hist_raw_kron`` over runs of cells, each run one part of the block.

    The rows of cell ``c`` are ``order[ptr[c]:ptr[c + 1]]`` and the kernel sums them
    into ``H[c]`` alone, from zero and in that order, so a run of cells reads and
    writes only its own slice.  Each part fills its own buffer, which the calling
    worker copies into ``H``: bitwise the unsplit ``H``.  The parts' buffers hold one
    more ``H``, charged by ``_block_queue.block_bytes``.
    """
    ranges = _cell_ranges(ptr, parts)
    width = H.shape[1]

    def part(index: int) -> NDArray:
        lo, hi = ranges[index]
        first, last = int(ptr[lo]), int(ptr[hi])
        bin1, bin2 = _gather_cell_order(order[first:last], chan.idx1, chan.idx2)
        out = np.empty((hi - lo, width))
        _cell_hist_raw_kron(
            ptr[lo : hi + 1] - first,
            bin1,
            bin2,
            w[first:last],
            band.offsets1,
            band.values1,
            band.offsets2,
            band.values2,
            band.k2_raw,
            out,
        )
        return out

    for (lo, hi), block in zip(ranges, cache.run_parts(len(ranges), part), strict=True):
        H[lo:hi] = block


def _cross_gram_tensor_tensor_channels(
    gm_i: DiscretizedTensorGroupMatrix,
    gm_j: DiscretizedTensorGroupMatrix,
    W: NDArray,
    cache: _BlockWeightCache | None = None,
    profile: dict[str, Any] | None = None,
) -> NDArray | None:
    """Cross-Gram ``X_i.T @ diag(W) @ X_j`` of two tensor terms with distinct ids, on one grid.

    The product factors through the cell index of ``i`` (column order ``a * K2 + b``)::

        H[i1 * n2 + i2, cd] = sum_{r in cell (i1, i2)} W_r * B_joint_j[bin_idx_r, cd]
        raw[a * K2 + b, cd] = sum_{i1, i2} B1_i[i1, a] * B2_i[i2, b] * H[i1 * n2 + i2, cd]

    The smaller stored-width histogram is chosen (ties use the left grid). Both stages need
    float64, a histogram below the cell cap, the five-factor range guard and byte admission;
    otherwise returns None for the bounded row fallback. Reassociation is not bit-identical.
    """
    if gm_i.tensor_id == gm_j.tensor_id:
        return None
    cells_i = gm_i.n_bins1 * gm_i.n_bins2 * int(gm_j.B_unique.shape[1])
    cells_j = gm_j.n_bins1 * gm_j.n_bins2 * int(gm_i.B_unique.shape[1])
    if min(cells_i, cells_j) > _MAX_AGGREGATE_CELLS:
        return None
    grid, chan, transposed = (gm_i, gm_j, False) if cells_i <= cells_j else (gm_j, gm_i, True)
    margins = (grid.B1_unique_t, grid.B2_unique_t, chan.B1_unique_t, chan.B2_unique_t)
    if any(operand.dtype != np.float64 for operand in (*margins, chan.B_unique, W)):
        return None
    if not all(_tensor_operand_in_reassociation_range(_scan_form(v)) for v in margins):
        return None
    weights_in_range = (
        _tensor_operand_in_reassociation_range(_scan_form(W[:, None]))
        if cache is None
        else cache.weight_range(W)[0]
    )
    if not weights_in_range:
        return None

    B1, B2 = grid.B1_unique_t, grid.B2_unique_t
    K1, K2 = B1.shape[1], B2.shape[1]
    n1, n2 = grid.n_bins1, grid.n_bins2
    histogram = _tensor_channel_histogram(grid, chan, W, cache, profile)
    if histogram is None:
        return None
    H, chan_map = histogram
    width = H.shape[1]
    tmp = (B1.T @ H.reshape(n1, n2 * width)).reshape(K1, n2, width)
    raw = np.empty((K1 * K2, width))
    for a in range(K1):
        raw[a * K2 : (a + 1) * K2, :] = B2.T @ tmp[a]
    result = grid.R_inv.T @ raw @ chan_map
    if transposed:
        _profile_count(profile, "block_cross_tensor_tensor_channel_transposed")
        return result.T
    return result


def _cross_gram_tensor_main(
    gm_tensor: DiscretizedTensorGroupMatrix,
    gm_main: DiscretizedSSPGroupMatrix,
    W: NDArray,
    cache: _BlockWeightCache | None = None,
) -> NDArray:
    """Blocked cross-gram between a tensor and a main-effect discretized group.

    Returns X_main.T @ diag(W) @ X_tensor in SSP space, shape (p_main, p_tensor);
    column ordering j1 * K2 + j2 as in _row_kron_dense().  Aggregates channels over
    the narrower tensor margin and contracts with the other.
    """
    B1 = gm_tensor.B1_unique_t
    B2 = gm_tensor.B2_unique_t
    # The tensor margins are already projected. Project the main support
    # before the channel contraction so its small columns do not cancel raw moments.
    factors = (B1, B2, gm_tensor.R_inv)
    B_main, R_main = _cross_support(gm_main, cache, W, *factors, support_factors=factors)
    K1, K2 = B1.shape[1], B2.shape[1]
    K_main_raw = B_main.shape[1]

    n_cells_b2 = gm_main.n_bins * gm_tensor.n_bins1 * K2
    n_cells_b1 = gm_main.n_bins * gm_tensor.n_bins2 * K1
    channel_over_b2 = n_cells_b2 <= n_cells_b1
    n_cells = n_cells_b2 if channel_over_b2 else n_cells_b1
    if n_cells <= _MAX_DISC_DISC_CHANNEL_HIST_CELLS:
        if not channel_over_b2:
            H_flat = _disc_disc_2d_hist_channels(
                gm_main.bin_idx,
                gm_tensor.idx2,
                gm_tensor.idx1,
                W,
                B1,
                gm_main.n_bins,
                gm_tensor.n_bins2,
            )
            tmp = B_main.T @ H_flat.reshape(gm_main.n_bins, gm_tensor.n_bins2 * K1)
            tmp_3d = tmp.reshape(K_main_raw, gm_tensor.n_bins2, K1)

            result_raw = np.empty((K_main_raw, K1 * K2))
            for j1 in range(K1):
                result_raw[:, j1 * K2 : (j1 + 1) * K2] = tmp_3d[:, :, j1] @ B2
            return (result_raw if R_main is None else R_main.T @ result_raw) @ gm_tensor.R_inv

        H_flat = _disc_disc_2d_hist_channels(
            gm_main.bin_idx,
            gm_tensor.idx1,
            gm_tensor.idx2,
            W,
            B2,
            gm_main.n_bins,
            gm_tensor.n_bins1,
        )
        tmp = B_main.T @ H_flat.reshape(gm_main.n_bins, gm_tensor.n_bins1 * K2)
        tmp_3d = tmp.reshape(K_main_raw, gm_tensor.n_bins1, K2)

        result_raw = np.empty((K_main_raw, K1 * K2))
        for j2 in range(K2):
            result_raw[:, j2::K2] = tmp_3d[:, :, j2] @ B1
        return (result_raw if R_main is None else R_main.T @ result_raw) @ gm_tensor.R_inv

    result_raw = np.zeros((K_main_raw, K1 * K2))
    if not channel_over_b2:
        for j1 in range(K1):
            w_col = W * B1[gm_tensor.idx1, j1]
            H = _disc_disc_2d_hist(
                _native(gm_main.bin_idx),
                _native(gm_tensor.idx2),
                _native(w_col),
                gm_main.n_bins,
                gm_tensor.n_bins2,
            )
            result_raw[:, j1 * K2 : (j1 + 1) * K2] = B_main.T @ H @ B2
        return (result_raw if R_main is None else R_main.T @ result_raw) @ gm_tensor.R_inv

    for j2 in range(K2):
        # Weight observations by B2[idx2[obs], j2]
        w_col = W * B2[gm_tensor.idx2, j2]
        # 2D histogram: (n_bins_main, n_bins1)
        H = _disc_disc_2d_hist(
            _native(gm_main.bin_idx),
            _native(gm_tensor.idx1),
            _native(w_col),
            gm_main.n_bins,
            gm_tensor.n_bins1,
        )
        # Contract: (K_main, n_bins_main) × (n_bins_main, n_bins1) × (n_bins1, K1)
        result_raw[:, j2::K2] = B_main.T @ H @ B1

    return (result_raw if R_main is None else R_main.T @ result_raw) @ gm_tensor.R_inv


def _cross_gram_tensor_own_margin(
    gm_tensor: DiscretizedTensorGroupMatrix,
    gm_main: DiscretizedSSPGroupMatrix,
    W: NDArray,
    cache: _BlockWeightCache | None = None,
) -> NDArray | None:
    """Cross-Gram for tensor × one of its own discretized marginal smooths.

    Reuses the tensor's 2D W-grid instead of rescanning observations through the
    generic tensor-main channel histogram.  Returns X_main.T @ diag(W) @ X_tensor in
    SSP space, or None if the main group is not exactly one unambiguous tensor
    margin.
    """
    cache_key = (id(gm_main), id(gm_main.bin_idx), gm_main.n_bins)
    margin = gm_tensor._own_margin_cache.get(cache_key, -1)
    if margin == -1:
        same_margin1 = gm_main.n_bins == gm_tensor.n_bins1 and np.array_equal(
            gm_main.bin_idx, gm_tensor.idx1
        )
        same_margin2 = gm_main.n_bins == gm_tensor.n_bins2 and np.array_equal(
            gm_main.bin_idx, gm_tensor.idx2
        )
        margin = None if same_margin1 == same_margin2 else (1 if same_margin1 else 2)
        gm_tensor._own_margin_cache[cache_key] = margin
    if margin is None:
        return None

    B1 = gm_tensor.B1_unique_t
    B2 = gm_tensor.B2_unique_t
    factors = (B1, B2, gm_tensor.R_inv)
    B_main, R_main = _cross_support(gm_main, cache, W, *factors, support_factors=factors)
    K1, K2 = B1.shape[1], B2.shape[1]
    K_main_raw = B_main.shape[1]
    result_raw = np.empty((K_main_raw, K1 * K2), dtype=np.float64)
    if cache is None:
        w_grid = _disc_disc_2d_hist(
            _native(gm_tensor.idx1),
            _native(gm_tensor.idx2),
            _native(W),
            gm_tensor.n_bins1,
            gm_tensor.n_bins2,
        )
    else:
        w_grid = cache.tensor_w_grid(gm_tensor, W)

    if margin == 1:
        weighted_margin2 = w_grid @ B2  # (n_bins1, K2)
        for j2 in range(K2):
            result_raw[:, j2::K2] = B_main.T @ (B1 * weighted_margin2[:, j2][:, None])
    else:
        weighted_margin1 = w_grid.T @ B1  # (n_bins2, K1)
        for j1 in range(K1):
            result_raw[:, j1 * K2 : (j1 + 1) * K2] = B_main.T @ (
                B2 * weighted_margin1[:, j1][:, None]
            )

    return (result_raw if R_main is None else R_main.T @ result_raw) @ gm_tensor.R_inv


def _cross_gram_tensor_shared_level(gm_tensor, gm_spline_cat, W, cache, profile):
    """Contract a certified shared margin after one scalar level histogram.

    For margin 2, G[(i,j),k] = sum_ab H[a,b] A[a,i] B[b,j] C[b,k];
    for margin 1 replace C[b,k] by C[a,k]. H sums W in each cell's row
    order. No N-by-p products or channel histograms are formed or retained.
    """
    # With u=2**-53, each scalar cell has error <= gamma_(m-1) sum_cell W.
    # A subsequent marginal dot contributes gamma_b: m_max+b_occupied-1
    # <= number of level rows in that marginal bin. Thus grouping and the
    # basis multiply retain the usual gamma_(N+support widths+transform widths)
    # absolute-product envelope of the raw channel route (Higham, sec. 3.1),
    # including signed bases/cancellation. This is not bit-identical arithmetic.
    # Centering, rank and publication checks consume the raw moments normally.
    # Signed weights keep the existing route.
    #
    # Six original factors: W,A,B,C,R_tensor,R_level. Each nonzero input has
    # exponent >= -96, hence is an integer multiple of 2**-148. Every partial
    # product/sum (including cancellation) lies on a lattice no finer than
    # 2**-888. Upper exponents include all operand dimension/reduction factors
    # and total at most 6*128=768. Intermediates therefore stay normal or zero;
    # exceptional factors keep the original association, before any histogram.
    from ._binned_codes import shared_level_margin

    margin = shared_level_margin(gm_tensor, gm_spline_cat)
    if margin is None:
        return None
    B1, B2, C = gm_tensor.B1_unique_t, gm_tensor.B2_unique_t, gm_spline_cat.B_unique
    factors = (B1, B2, C, gm_tensor.R_inv, gm_spline_cat.R_inv)
    if any(
        type(a) is not np.ndarray or a.dtype.type is not np.float64 or not a.dtype.isnative
        for a in (W, *factors)
    ):
        return None
    n1, n2 = gm_tensor.n_bins1, gm_tensor.n_bins2
    k1, k2, kc = B1.shape[1], B2.shape[1], C.shape[1]
    # Include the scalar grid, marginal contraction and the largest weighted
    # support. The inevitable output block is governed by the block queue.
    scratch = n1 * n2 + max(n1 * k2, n2 * k1) + max(n1, n2) * kc
    if n1 * n2 > _MAX_DISC_DISC_HIST_CELLS or 8 * scratch > _MAX_CROSS_EXPANSION_BYTES:
        return None
    cache = _BlockWeightCache() if cache is None else cache
    ordinary_weights, weight_bounds = cache.weight_range(W)
    if not ordinary_weights or not cache.nonnegative_weights(W):
        return None
    bounds = (weight_bounds, *(cache.support_range(factor) for factor in factors))
    if any(lo < -96 or hi > 128 for lo, hi in bounds):
        return None
    H = _level_disc_disc_hist(gm_spline_cat.row_idx, gm_tensor.idx1, gm_tensor.idx2, W, n1, n2)
    raw = np.empty((k1 * k2, kc))
    if margin == 1:
        weighted = H @ B2
        for j in range(k2):
            raw[j::k2] = B1.T @ (C * weighted[:, j, None])
    else:
        weighted = H.T @ B1
        for i in range(k1):
            raw[i * k2 : (i + 1) * k2] = B2.T @ (C * weighted[:, i, None])
    _profile_count(profile, "block_cross_tensor_shared_level_calls")
    _profile_count(profile, "block_cross_tensor_shared_level_rows", len(gm_spline_cat.row_idx))
    return gm_tensor.R_inv.T @ raw @ gm_spline_cat.R_inv


def _cross_gram_tensor_spline_categorical(
    gm_tensor: DiscretizedTensorGroupMatrix,
    gm_spline_cat: GroupMatrix,
    W: NDArray,
    cache: _BlockWeightCache | None = None,
    profile: dict | None = None,
) -> NDArray:
    """Cross-gram X_tensor.T W X_spline_cat without materialising joint support."""
    shared = _cross_gram_tensor_shared_level(gm_tensor, gm_spline_cat, W, cache, profile)
    if shared is not None:
        return shared
    B1 = gm_tensor.B1_unique_t
    B2 = gm_tensor.B2_unique_t
    K1, K2 = B1.shape[1], B2.shape[1]
    K_cat = gm_spline_cat._p_b
    result_raw = np.empty((K1 * K2, K_cat), dtype=np.float64)
    rows = gm_spline_cat.row_idx
    W_rows = W[rows]
    idx1 = gm_tensor.idx1[rows]
    idx2 = gm_tensor.idx2[rows]

    if hasattr(gm_spline_cat, "B_unique"):
        bin_cat = gm_spline_cat.bin_idx_level
        # A lossless spline_cat support is bounded by its row count, not by a
        # bin count, so the joint histogram is not automatically small; expand
        # the level's rows once and aggregate on them when it is not.
        n_cat = gm_spline_cat.n_bins
        if gm_tensor.n_bins1 * n_cat <= _MAX_DISC_DISC_HIST_CELLS:
            if _FUSED_LEVEL_CHANNELS and K2 * gm_tensor.n_bins1 * n_cat <= _MAX_AGGREGATE_CELLS:
                # Every channel's histogram in one compiled pass over the
                # level's rows, without the GIL: each is the per-channel
                # histogram below, bit for bit (``_level_tensor_channels``).
                channels = _level_tensor_channels(
                    np.asarray(rows, dtype=np.intp),
                    gm_tensor.idx1,
                    gm_tensor.idx2,
                    bin_cat,
                    W,
                    np.ascontiguousarray(B2, dtype=np.float64),
                    gm_tensor.n_bins1,
                    n_cat,
                )
            else:
                channels = None
            for j2 in range(K2):
                if channels is None:
                    w_col = W_rows * B2[idx2, j2]
                    H = _disc_disc_2d_hist(
                        _native(idx1), _native(bin_cat), _native(w_col), gm_tensor.n_bins1, n_cat
                    )
                else:
                    H = channels[j2]
                result_raw[j2::K2, :] = B1.T @ H @ gm_spline_cat.B_unique
            return gm_tensor.R_inv.T @ result_raw @ gm_spline_cat.R_inv

        # Over the cell cap: chunk the row expansion, since a lossless support leaves
        # the row count unbounded.  The chunk loop is outermost so each row is expanded
        # once across all K2 passes.
        n_level = int(W_rows.shape[0])
        chunk = min(
            max(n_level, 1),
            _cross_expansion_chunk_rows(K_cat, 0, _MAX_CROSS_EXPANSION_BYTES),
        )
        # Holding every channel at once expands each row once, but the accumulator
        # (K2, n_bins1, K_cat) is cross-shaped and uncapped.  So that nesting is used
        # only while the buffer fits; otherwise one channel at a time, re-expanding rows
        # per channel (memory bought with time).
        if K2 * gm_tensor.n_bins1 * K_cat <= _MAX_AGGREGATE_CELLS:
            agg = np.zeros((K2, gm_tensor.n_bins1, K_cat), dtype=np.float64)
            for start in range(0, n_level, chunk):
                stop = min(start + chunk, n_level)
                block = _expand_support_rows(gm_spline_cat.B_unique, bin_cat[start:stop])
                idx1_chunk = idx1[start:stop]
                for j2 in range(K2):
                    w_col = W_rows[start:stop] * B2[idx2[start:stop], j2]
                    agg[j2] += _weighted_bincount_2d(
                        _native(idx1_chunk), _native(w_col), _native(block), gm_tensor.n_bins1
                    )
                del block  # next expansion is evaluated before the rebind
            for j2 in range(K2):
                result_raw[j2::K2, :] = B1.T @ agg[j2]
            return gm_tensor.R_inv.T @ result_raw @ gm_spline_cat.R_inv

        # A single (n_bins1, K_cat) channel is itself cross-shaped, so the basis
        # dimension is tiled inside the channel as well, down to (n_bins1, 1).
        tile = _aggregate_column_chunk(gm_tensor.n_bins1, K_cat)
        for j2 in range(K2):
            for first in range(0, K_cat, tile):
                last = min(first + tile, K_cat)
                columns = gm_spline_cat.B_unique[:, first:last]
                channel = np.zeros((gm_tensor.n_bins1, last - first), dtype=np.float64)
                for start in range(0, n_level, chunk):
                    stop = min(start + chunk, n_level)
                    block = _expand_support_rows(columns, bin_cat[start:stop])
                    w_col = W_rows[start:stop] * B2[idx2[start:stop], j2]
                    channel += _weighted_bincount_2d(
                        _native(idx1[start:stop]),
                        _native(w_col),
                        _native(block),
                        gm_tensor.n_bins1,
                    )
                    del block
                result_raw[j2::K2, first:last] = B1.T @ channel
        return gm_tensor.R_inv.T @ result_raw @ gm_spline_cat.R_inv

    for j2 in range(K2):
        w_col = W_rows * B2[idx2, j2]
        B_cat_agg = _csr_weighted_bincount(
            gm_spline_cat._data,
            gm_spline_cat._indices,
            gm_spline_cat._indptr,
            K_cat,
            _native(idx1),
            w_col,
            gm_tensor.n_bins1,
        )
        result_raw[j2::K2, :] = B1.T @ B_cat_agg

    return gm_tensor.R_inv.T @ result_raw @ gm_spline_cat.R_inv


def _expand_support_rows(B_unique: NDArray, bin_idx: NDArray) -> NDArray:
    """Materialise a support block on its observation rows.

    Named so the chunking above it can be pinned by row count in a test rather
    than asserted about.
    """
    # take avoids fancy-index row overhead for contiguous supports. On a
    # strided support it first copies the entire input, violating panel bounds.
    if B_unique.flags.c_contiguous:
        return np.take(B_unique, bin_idx, axis=0)
    return B_unique[bin_idx]


def _cross_expansion_chunk_rows(p_i: int, p_j: int, max_bytes: int) -> int:
    """Rows per chunk of the expanded cross-gram, sized in BYTES.

    Two expanded blocks are live at once and the right one is scaled in place,
    so a chunk costs ``rows * (p_i + p_j) * 8``.  Pass ``p_j=0`` where only one
    block is expanded.
    """
    return max(1, int(max_bytes // max((p_i + p_j) * 8, 1)))


def _chunked_support_bincount_2d(
    bin_idx: NDArray,
    weights: NDArray,
    B_unique: NDArray,
    support_idx: NDArray,
    n_bins: int,
    max_bytes: int | None = None,
) -> NDArray:
    """``_weighted_bincount_2d`` over support-indexed rows, expanded in chunks.

    A lossless support bounds the number of distinct rows, not the observation rows
    the level owns, so expanding the level at once is unbounded in ``n``.  Below the
    threshold the loop runs once and is bit-identical to the unchunked form.
    """
    # Resolved at call time, not bound as a default: the budget is a module
    # global so that it can be lowered in a test, and a default argument would
    # freeze it at import.
    budget = _MAX_CROSS_EXPANSION_BYTES if max_bytes is None else max_bytes
    p_b = int(B_unique.shape[1])
    out = np.zeros((int(n_bins), p_b), dtype=np.float64)
    n_rows = int(np.size(support_idx))
    if n_rows == 0:
        return out
    chunk = min(n_rows, _cross_expansion_chunk_rows(p_b, 0, budget))
    for start in range(0, n_rows, chunk):
        stop = min(start + chunk, n_rows)
        block = _expand_support_rows(B_unique, support_idx[start:stop])
        out += _weighted_bincount_2d(
            _native(bin_idx[start:stop]),
            _native(weights[start:stop]),
            _native(block),
            int(n_bins),
        )
        # The next expansion is evaluated before the name is rebound, so
        # without this the ceiling is 2x the budget.
        del block
    return out


def _mixed_chunk_stop(
    indptr: NDArray, start_row: int, n_rows: int, dense_rows: int, max_nnz: int
) -> int:
    """End of a mixed-pair row chunk, budgeting the SPARSE payload as well.

    Sizing by the dense expansion alone budgets only ``rows * p_b * 8``, but the
    weighted CSR slice costs ``nnz-in-range * 12`` (float64 plus 32-bit index) and
    ``nnz`` per row belongs to the other block.  Boundaries come off ``indptr`` so
    the bound is the range's actual nonzeros.
    """
    stop_row = min(start_row + dense_rows, n_rows)
    limit = int(indptr[start_row]) + max_nnz
    # Largest row boundary whose cumulative nnz is still inside the budget.
    by_payload = int(np.searchsorted(indptr, limit, side="right")) - 1
    stop_row = min(stop_row, by_payload)
    # One row can never be split, so always make progress.
    return max(stop_row, start_row + 1)


def _weighted_row_chunk(csr, W_rows: NDArray, start_row: int, stop_row: int):
    """Weight CSR rows using one owned value buffer and shared column indices."""
    lo = int(csr.indptr[start_row])
    hi = int(csr.indptr[stop_row])
    row_ptr = csr.indptr[start_row : stop_row + 1]
    data = np.repeat(W_rows[start_row:stop_row], np.diff(row_ptr))
    data *= csr.data[lo:hi]
    return _csr_row_chunk(csr, start_row, stop_row, data=data)


def _support_csr_raw_cross(
    B_unique: NDArray,
    support_idx: NDArray,
    B_csr,
    W_rows: NDArray,
) -> NDArray:
    """``B_support.T @ diag(W) @ B_csr`` with NO observation-level temporary.

    The mixed pairing (one ``spline_cat`` block compressed, the other CSR) is
    created by the compression gate itself.  Aggregating the CSR side onto the
    support bins first avoids both expanding the compressed side and densifying
    the CSR side; the only dense array is ``(n_support, p_csr)``, bounded by the
    support gate.
    """
    # Row-chunked in ONE pass: contracting over row chunks touches each nonzero
    # once and keeps the CSR side sparse, so the cross-shaped (n_support, p_csr)
    # aggregate is never formed.  Column chunking re-walked all n row pointers on
    # every pass.
    csr = B_csr.tocsr()
    p_b = int(B_unique.shape[1])
    p_csr = int(csr.shape[1])
    support_idx = np.asarray(support_idx, dtype=np.intp)
    W_rows = np.asarray(W_rows, dtype=np.float64)
    out = np.zeros((p_b, p_csr), dtype=np.float64)
    n_rows = int(W_rows.shape[0])
    if n_rows == 0:
        return out
    dense_rows = min(n_rows, _cross_expansion_chunk_rows(p_b, 0, _MAX_CROSS_EXPANSION_BYTES))
    # float64 payload plus a 32-bit column index per stored entry.
    max_nnz = max(1, _MAX_CROSS_EXPANSION_BYTES // 12)
    start_row = 0
    while start_row < n_rows:
        stop_row = _mixed_chunk_stop(csr.indptr, start_row, n_rows, dense_rows, max_nnz)
        left = _expand_support_rows(B_unique, support_idx[start_row:stop_row])
        right = _weighted_row_chunk(csr, W_rows, start_row, stop_row)
        # sparse.T @ dense keeps the CSR side sparse; the product is (p_csr, p_b).
        out += np.asarray(right.T @ left, dtype=np.float64).T
        del left, right
        start_row = stop_row
    return out


def _support_support_raw_cross(
    B_unique_i: NDArray,
    bin_idx_i: NDArray,
    B_unique_j: NDArray,
    bin_idx_j: NDArray,
    W_rows: NDArray,
    max_bytes: int | None = None,
) -> NDArray:
    """``B_i.T @ diag(W) @ B_j`` for two support-indexed blocks over shared rows.

    Adds one block's weighted rows onto the other's support index and contracts the compact
    arrays (Li and Wood 2020, Algorithms 2 and 3) on the side their operation count favours;
    a larger target support is first compacted to the rows a row subset reaches. Work is
    ``n * p_a + n_b * p_i * p_j``, accumulated at most ``max_bytes`` (default 64 MiB, at least
    one column) at a time. When every operand lies in the range of
    ``_tensor_operand_in_reassociation_range`` each entry is within ``gamma(n + n_b)`` of the
    exact product relative to ``sum_r |B_i| |W| |B_j|`` (Higham 2002, eq. 3.5); otherwise
    :func:`_support_support_raw_cross_expanded` runs, so reassociation cannot turn a
    representable product into zero or infinity.
    """
    n_rows = int(W_rows.shape[0])
    n_i, p_i = B_unique_i.shape
    n_j, p_j = B_unique_j.shape
    if (
        n_rows == 0
        or any(value.dtype != np.float64 for value in (B_unique_i, B_unique_j, W_rows))
        or not all(
            _tensor_operand_in_reassociation_range(_scan_form(value))
            for value in (B_unique_i, B_unique_j, W_rows[:, None])
        )
    ):
        return _support_support_raw_cross_expanded(
            B_unique_i, bin_idx_i, B_unique_j, bin_idx_j, W_rows, max_bytes
        )
    # Either target holds at most min(its support, n) rows once compacted.
    target_i, target_j = min(n_i, n_rows), min(n_j, n_rows)
    aggregate_i = n_rows * p_i + target_j * p_i * p_j <= n_rows * p_j + target_i * p_i * p_j
    B_a, idx_a, B_b, idx_b = (
        (B_unique_i, bin_idx_i, B_unique_j, bin_idx_j)
        if aggregate_i
        else (B_unique_j, bin_idx_j, B_unique_i, bin_idx_i)
    )
    if B_b.shape[0] > n_rows:
        held = np.flatnonzero(np.bincount(idx_b, minlength=B_b.shape[0]))
        position = np.zeros(B_b.shape[0], dtype=np.intp)
        position[held] = np.arange(len(held), dtype=np.intp)
        idx_b, B_b = position[idx_b], B_b[held]
    n_b, p_a = int(B_b.shape[0]), int(B_a.shape[1])
    budget = _MAX_CROSS_EXPANSION_BYTES if max_bytes is None else max_bytes
    step = max(1, min(p_a, int(budget // (8 * n_b))))
    rows_b, weights = _frozen_operand(idx_b, np.intp), _frozen_operand(W_rows, np.float64)
    rows_a, support_a = _frozen_operand(idx_a, np.intp), _frozen_operand(B_a, np.float64)
    raw = np.zeros((p_a, int(B_b.shape[1])), dtype=np.float64)
    for start in range(0, p_a, step):
        stop = min(p_a, start + step)
        aggregate = np.zeros((n_b, stop - start), dtype=np.float64)
        _support_weighted_bincount_2d(aggregate, rows_b, weights, support_a, rows_a, start)
        raw[start:stop] = aggregate.T @ B_b
        del aggregate
    return raw if aggregate_i else raw.T


def _frozen_operand(values: NDArray, dtype) -> NDArray:
    """``values`` as the read-only C-contiguous array a support kernel compiles for.

    Numba compiles one specialisation per layout and write flag; contiguous
    input is viewed, not copied.
    """
    array = np.ascontiguousarray(values, dtype=dtype).view()
    array.flags.writeable = False
    return array


def _support_support_raw_cross_expanded(
    B_unique_i: NDArray,
    bin_idx_i: NDArray,
    B_unique_j: NDArray,
    bin_idx_j: NDArray,
    W_rows: NDArray,
    max_bytes: int | None = None,
) -> NDArray:
    """``B_i.T @ (W * B_j)`` with both blocks expanded to their rows, in chunks.

    The association for operands outside the reassociation interval.  Chunked
    over rows, because a lossless support does not bound the row count:
    expanding both sides at once costs ``n_rows * (p_i + p_j) * 8`` bytes, so
    each chunk is sized to ``max_bytes`` instead.  The contraction is a sum
    over rows, so partitioning it changes only the summation order.
    """
    budget = _MAX_CROSS_EXPANSION_BYTES if max_bytes is None else max_bytes
    p_i = int(B_unique_i.shape[1])
    p_j = int(B_unique_j.shape[1])
    out = np.zeros((p_i, p_j), dtype=np.float64)
    n_rows = int(W_rows.shape[0])
    if n_rows == 0:
        return out
    chunk = min(n_rows, _cross_expansion_chunk_rows(p_i, p_j, budget))
    for start in range(0, n_rows, chunk):
        stop = min(start + chunk, n_rows)
        left = _expand_support_rows(B_unique_i, bin_idx_i[start:stop])
        right = _expand_support_rows(B_unique_j, bin_idx_j[start:stop])
        # Fancy indexing already returned a fresh array, so scaling it in place
        # keeps the live count at two blocks rather than three.
        right *= W_rows[start:stop, None]
        out += left.T @ right
        # Released explicitly: the next iteration's expansion is evaluated
        # BEFORE its name is rebound, so without this the previous pair is
        # still referenced at the allocation instant.
        del left, right
    return out


def _cross_gram_categorical_spline_categorical(
    gm_cat: GroupMatrix,
    gm_spline_cat: GroupMatrix,
    W: NDArray,
) -> NDArray:
    """Cross-gram X_cat.T W X_spline_cat via one categorical aggregation."""
    if hasattr(gm_spline_cat, "B_unique"):
        spline = cast("DiscretizedSplineCategoricalGroupMatrix", gm_spline_cat)
        factor = cast("CategoricalGroupMatrix", gm_cat)
        rows = spline.row_idx
        codes = factor.codes[rows]
        if codes.size and codes.min() == codes.max() and codes[0] < factor.n_levels:
            # The spline's own factor: every row is one level.  Its weight is summed per
            # support bin, as the spline's own Gram and X'W sum it (``gram_rmatvec``), then
            # times the support.  Summing each row's ``W_r B_k`` rounds apart from that
            # weight sum and can leave an exact alias between a dummy and its smooth above
            # the eigensolver's bar.
            binned = np.bincount(spline.bin_idx_level, weights=W[rows], minlength=spline.n_bins)
            B_agg = np.zeros((factor.n_levels, spline.B_unique.shape[1]))
            B_agg[int(codes[0])] = binned @ spline.B_unique
            return B_agg @ spline.R_inv
        # Chunked: this expands the level to observation rows, which no cap above it
        # bounds, and support compression puts it on the hot path of every model pairing
        # a Categorical main effect with a spline_cat term.
        B_agg = _chunked_support_bincount_2d(
            codes,
            W[rows],
            spline.B_unique,
            spline.bin_idx_level,
            factor.n_levels + 1,
        )
        return B_agg[: factor.n_levels] @ spline.R_inv

    B_agg = _csr_weighted_bincount(
        gm_spline_cat._data,
        gm_spline_cat._indices,
        gm_spline_cat._indptr,
        gm_spline_cat._p_b,
        _native(gm_cat.codes[gm_spline_cat.row_idx]),
        W[gm_spline_cat.row_idx],
        gm_cat.n_levels + 1,
    )
    return B_agg[: gm_cat.n_levels] @ gm_spline_cat.R_inv


def _level_intersection(rows_i: NDArray, rows_j: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Two levels' common rows and their positions in each, as ``np.intersect1d`` gives them.

    A level's rows are increasing, so one compiled merge finds them without
    the sort (``_sorted_intersection``); rows that are not take ``intersect1d``.
    """
    common, pos_i, pos_j, ok = _sorted_intersection(rows_i, rows_j)
    if ok:
        return common, pos_i, pos_j
    return np.intersect1d(rows_i, rows_j, assume_unique=True, return_indices=True)


def _cross_gram_spline_categorical_spline_categorical(
    gm_i: SplineCategoricalGroupMatrix | DiscretizedSplineCategoricalGroupMatrix,
    gm_j: SplineCategoricalGroupMatrix | DiscretizedSplineCategoricalGroupMatrix,
    W: NDArray,
) -> NDArray:
    """Cross-gram between compact spline-category level groups."""
    from ._level_partition import certified_disjoint

    if certified_disjoint(gm_i, gm_j):
        return np.zeros((gm_i.shape[1], gm_j.shape[1]))
    same_cat_parent = getattr(gm_i, "spline_cat_feature", None) is not None and getattr(
        gm_i, "spline_cat_feature", None
    ) == getattr(gm_j, "spline_cat_feature", None)
    if same_cat_parent and np.array_equal(gm_i.row_idx, gm_j.row_idx):
        rows = gm_i.row_idx
        i_discrete = hasattr(gm_i, "B_unique")
        j_discrete = hasattr(gm_j, "B_unique")
        if i_discrete and j_discrete:
            if gm_i.n_bins * gm_j.n_bins <= _MAX_DISC_DISC_HIST_CELLS:
                H = _disc_disc_2d_hist(
                    _native(gm_i.bin_idx_level),
                    _native(gm_j.bin_idx_level),
                    _native(W[rows]),
                    gm_i.n_bins,
                    gm_j.n_bins,
                )
                raw = gm_i.B_unique.T @ H @ gm_j.B_unique
            else:
                raw = _support_support_raw_cross(
                    gm_i.B_unique,
                    gm_i.bin_idx_level,
                    gm_j.B_unique,
                    gm_j.bin_idx_level,
                    W[rows],
                )
            return gm_i.R_inv.T @ raw @ gm_j.R_inv
        if i_discrete:
            raw = _support_csr_raw_cross(gm_i.B_unique, gm_i.bin_idx_level, gm_j.B_level, W[rows])
            return gm_i.R_inv.T @ raw @ gm_j.R_inv
        if j_discrete:
            raw = _support_csr_raw_cross(gm_j.B_unique, gm_j.bin_idx_level, gm_i.B_level, W[rows]).T
            return gm_i.R_inv.T @ raw @ gm_j.R_inv

        raw = gm_i.B_level.T @ gm_j.B_level.multiply(W[rows][:, None])
        if hasattr(raw, "toarray"):
            raw = raw.toarray()
        return gm_i.R_inv.T @ np.asarray(raw, dtype=np.float64) @ gm_j.R_inv

    common_rows, pos_i, pos_j = _level_intersection(gm_i.row_idx, gm_j.row_idx)
    if common_rows.size == 0:
        return np.zeros((gm_i.shape[1], gm_j.shape[1]))

    i_discrete = hasattr(gm_i, "B_unique")
    j_discrete = hasattr(gm_j, "B_unique")
    if i_discrete and j_discrete:
        if gm_i.n_bins * gm_j.n_bins <= _MAX_DISC_DISC_HIST_CELLS:
            H = _disc_disc_2d_hist(
                _native(gm_i.bin_idx_level[pos_i]),
                _native(gm_j.bin_idx_level[pos_j]),
                _native(W[common_rows]),
                gm_i.n_bins,
                gm_j.n_bins,
            )
            raw = gm_i.B_unique.T @ H @ gm_j.B_unique
        else:
            raw = _support_support_raw_cross(
                gm_i.B_unique,
                gm_i.bin_idx_level[pos_i],
                gm_j.B_unique,
                gm_j.bin_idx_level[pos_j],
                W[common_rows],
            )
        return gm_i.R_inv.T @ raw @ gm_j.R_inv

    if i_discrete:
        raw = _support_csr_raw_cross(
            gm_i.B_unique, gm_i.bin_idx_level[pos_i], gm_j.B_level[pos_j], W[common_rows]
        )
        return gm_i.R_inv.T @ raw @ gm_j.R_inv

    if j_discrete:
        raw = _support_csr_raw_cross(
            gm_j.B_unique, gm_j.bin_idx_level[pos_j], gm_i.B_level[pos_i], W[common_rows]
        ).T
        return gm_i.R_inv.T @ raw @ gm_j.R_inv

    B_i = gm_i.B_level[pos_i]
    B_j = gm_j.B_level[pos_j]
    raw = B_i.T @ B_j.multiply(W[common_rows][:, None])
    if hasattr(raw, "toarray"):
        raw = raw.toarray()
    return gm_i.R_inv.T @ np.asarray(raw, dtype=np.float64) @ gm_j.R_inv


def _cross_gram_discrete_spline_categorical(
    gm_disc: DiscretizedSSPGroupMatrix,
    gm_spline_cat: DiscretizedSplineCategoricalGroupMatrix,
    W: NDArray,
    cache: _BlockWeightCache | None = None,
) -> NDArray | None:
    """Cross-gram X_disc.T W X_spline_cat from compressed support bins."""
    if not hasattr(gm_spline_cat, "B_unique"):
        return None
    rows = gm_spline_cat.row_idx
    n_joint = gm_disc.n_bins * gm_spline_cat.n_bins
    if n_joint > _MAX_DISC_DISC_HIST_CELLS:
        return None
    H = _disc_disc_2d_hist(
        _native(gm_disc.bin_idx[rows]),
        _native(gm_spline_cat.bin_idx_level),
        _native(W[rows]),
        gm_disc.n_bins,
        gm_spline_cat.n_bins,
    )
    return _contract_level_joint(
        gm_disc, gm_spline_cat, H, _BlockWeightCache() if cache is None else cache
    )


def _support_support_cross_gram(
    gm_disc: DiscretizedSSPGroupMatrix,
    gm_spline_cat: DiscretizedSplineCategoricalGroupMatrix,
    W: NDArray,
) -> NDArray:
    """The same product as :func:`_cross_gram_discrete_spline_categorical`, for the
    case that one declines.

    Two lossless supports can make the joint histogram exceed the cell cap, and
    ``_agg_by_bin`` would then be cross-shaped.  Contracting over the shared rows
    reuses the row-chunked path, whose transient is the byte budget.
    """
    rows = gm_spline_cat.row_idx
    raw = _support_support_raw_cross(
        gm_disc.B_unique,
        gm_disc.bin_idx[rows],
        gm_spline_cat.B_unique,
        gm_spline_cat.bin_idx_level,
        W[rows],
    )
    return gm_disc.R_inv.T @ raw @ gm_spline_cat.R_inv


def _cross_gram_factor_smooth_dense(
    factor: FactorSmoothGroupMatrix, dense: DenseGroupMatrix, W: NDArray
) -> NDArray | None:
    """Batch a narrow dense partner, retaining the legacy route outside its envelope."""
    from ..factor_smooth_geometry import adjoint_sum_to_zero_blocks

    q = dense.shape[1]
    # A singleton already scans the factor once; a wider partner should keep
    # the fallback's smaller-width loop. No observation design is expanded.
    if not 2 <= q < factor.shape[1]:
        return None
    raw_cells = factor.n_levels * factor.raw_width * q
    mapped_cells = factor.n_levels * factor.block_size * q
    # Include einsum's possible raw-layout copy and public-coordinate/reshape
    # copies, in addition to its raw and mapped outputs. Decline before any of
    # those cross-shaped allocations; a level-by-support grid is never needed.
    if 8 * (2 * raw_cells + 3 * mapped_cells) > _MAX_CROSS_EXPANSION_BYTES:
        return None
    basis = factor.B_unique if factor.is_discrete else factor._data
    if (
        type(W) is not np.ndarray
        or W.shape != (factor.shape[0],)
        or dense.shape[0] != factor.shape[0]
        or any(
            type(value) is not np.ndarray or value.dtype != np.float64
            for value in (W, dense.M, basis, factor.natural_map)
        )
    ):
        return None
    # Check the raw source before indexing: an ndarray subclass can override
    # view creation and return an ordinary array with changed values.
    basis = cast(NDArray, basis)
    if not factor.is_discrete:
        basis = basis[:, None]
    # The native scan computes (W*basis)*dense, the legacy transpose product
    # basis*(W*dense); four factors and two reductions fit float64's exponent range
    # under this guard.  Recheck mutable operands each time, including the raw
    # natural map.
    if not all(
        _tensor_operand_in_reassociation_range(_scan_form(value))
        for value in (W[:, None], dense.M, basis, factor.natural_map)
    ):
        return None
    blocks = factor.factor_smooth_dense_cross_gram(W, dense.M)
    if factor.factor_basis == "sz":
        blocks = adjoint_sum_to_zero_blocks(blocks)
    return blocks.reshape(factor.shape[1], q)


def _full_csr_values(basis) -> NDArray | None:
    """View canonical, fully stored live CSR values as the raw dense basis."""
    rows, cols = basis.shape
    if (
        basis.data.size == rows * cols
        and basis.data.flags.c_contiguous
        and np.all(np.diff(basis.indptr) == cols)
        and np.all(basis.indices[basis.indptr[:-1]] == 0)
        and np.all(basis.indices[basis.indptr[1:] - 1] == cols - 1)
    ):
        return basis.data.reshape(rows, cols)
    return None


def _cross_gram_sparse_categorical(
    spline: SparseSSPGroupMatrix,
    category: CategoricalGroupMatrix,
    W: NDArray,
    cache: _BlockWeightCache | None,
) -> NDArray | None:
    """Group the raw sparse basis once, then map the small categorical cross."""
    B, R, codes = spline.B, spline.R_inv, category.codes
    n, p = spline.shape
    bins = category.n_levels + 1  # Include the discarded reference-level sink.
    if (
        type(B) is not sp.csr_matrix
        or any(
            type(value) is not np.ndarray or value.dtype != np.float64 for value in (W, B.data, R)
        )
        or any(
            type(value) is not np.ndarray
            or value.dtype not in (np.dtype(np.int32), np.dtype(np.int64))
            for value in (B.indices, B.indptr, codes)
        )
        or W.shape != (n,)
        or codes.shape != (n,)
        or B.shape[0] != n
        or R.shape != (B.shape[1], p)
        or category.shape != (n, bins - 1)
        or min(n, p, B.shape[1], bins - 1) <= 0
        or not _agg_by_bin_fits(spline, bins, extra_width=p)
        or codes.min() < 0
        or codes.max() >= bins
    ):
        return None
    local_cache = _BlockWeightCache() if cache is None else cache
    if not _cross_factors_in_range(W, B.data, R, cache=local_cache, support_factors=(R,)):
        return None
    # Check the live indices, not a canonical flag cached before mutation.
    if not sp.csr_matrix(B, copy=False).has_canonical_format:
        return None
    if local_cache.sparse_gram(spline, W)[1]:
        return None
    return _agg_by_bin(spline, codes, W, bins, local_cache)[:-1].T


def _cross_gram_sparse_ssp(
    gm_i: SparseSSPGroupMatrix,
    gm_j: SparseSSPGroupMatrix,
    W: NDArray,
    cache: _BlockWeightCache | None = None,
) -> NDArray | None:
    """Contract live raw SSP bases before mapping the small cross product."""
    B_i, B_j = gm_i.B, gm_j.B
    R_i, R_j = gm_i.R_inv, gm_j.R_inv
    n = gm_i.shape[0]
    if (
        type(B_i) is not sp.csr_matrix
        or type(B_j) is not sp.csr_matrix
        or any(
            type(value) is not np.ndarray or value.dtype != np.float64
            for value in (W, B_i.data, B_j.data, R_i, R_j)
        )
        or any(
            type(value) is not np.ndarray
            or value.dtype not in (np.dtype(np.int32), np.dtype(np.int64))
            for basis in (B_i, B_j)
            for value in (basis.indices, basis.indptr)
        )
        or W.shape != (n,)
        or B_i.shape[0] != n
        or B_j.shape[0] != n
        or gm_j.shape[0] != n
        or R_i.shape != (B_i.shape[1], gm_i.shape[1])
        or R_j.shape != (B_j.shape[1], gm_j.shape[1])
        or min(n, B_i.shape[1], B_j.shape[1], gm_i.shape[1], gm_j.shape[1]) == 0
    ):
        return None
    k_i, k_j = B_i.shape[1], B_j.shape[1]
    p_i, p_j = gm_i.shape[1], gm_j.shape[1]
    # For the fully stored routes' SciPy/NumPy products, allow two weighted
    # payloads and an index copy, four row-pointer/work arrays, three raw buffers
    # including dense conversion, and both mapped outputs.
    transient_bytes = (
        24 * max(B_i.data.size, B_j.data.size)
        + 32 * (n + 1)
        + 48 * k_i * k_j
        + 8 * (p_i * k_j + p_i * p_j)
    )
    # Reassociation has five factors and three reductions. This existing
    # interval keeps their products and sums in binary64's exponent range.
    if not all(
        _tensor_operand_in_reassociation_range(_scan_form(value))
        for value in (W[:, None], B_i.data[:, None], B_j.data[:, None], R_i, R_j)
    ):
        return None
    # Every SSP operation reads the same live B buffers; fresh views avoid cached
    # canonical flags after index mutations.  The sparse-object constructor keeps
    # int64 buffers, whereas the tuple constructor may downcast and copy.
    left = sp.csr_matrix(B_i, copy=False)
    right = sp.csr_matrix(B_j, copy=False)
    if not left.has_canonical_format or not right.has_canonical_format:
        return None
    cache = _BlockWeightCache() if cache is None else cache
    if cache.sparse_gram(gm_i, W)[1] or cache.sparse_gram(gm_j, W)[1]:
        # Retain bounded row products only for cancellation-sensitive blocks.
        # The ordinary sparse raw cross and tensor channel routes stay intact.
        pointer_bytes = max(left.indptr.dtype.itemsize, right.indptr.dtype.itemsize)
        chunk = max(
            1,
            (_MAX_CROSS_EXPANSION_BYTES - 8 * np.getbufsize() - 2 * pointer_bytes)
            // (8 * (p_i + p_j) + 2 * pointer_bytes),
        )
        result = np.zeros((p_i, p_j))
        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            first = _csr_row_chunk(left, start, stop) @ R_i
            second = _csr_row_chunk(right, start, stop) @ R_j
            second *= W[start:stop, None]
            result += first.T @ second
            del first, second
        return result
    dense_i, dense_j = _full_csr_values(left), _full_csr_values(right)
    fully_stored = dense_i is not None or dense_j is not None
    if fully_stored and transient_bytes > _MAX_CROSS_EXPANSION_BYTES:
        return None
    if dense_j is not None and (dense_i is None or left.nnz <= right.nnz):
        weighted = _weighted_row_chunk(left, W, 0, n)
        raw = np.asarray(weighted.T @ dense_j)
    elif dense_i is not None:
        weighted = _weighted_row_chunk(right, W, 0, n)
        raw = np.asarray(weighted.T @ dense_i).T
    else:
        # One serial pass replaces the weighted copy, transposes and SpGEMM passes.
        # Its allocation is the p-by-q result times the channels of a batched pass; a
        # pass that does not fit leaves this channel on the single-weight kernel.
        weight_left = left.nnz <= right.nnz
        first, second = (left, right) if weight_left else (right, left)
        a, b = (
            (first.data, first.indices, first.indptr),
            (second.data, second.indices, second.indptr),
        )
        p, q = first.shape[1], second.shape[1]
        if 8 * p * q > _MAX_CROSS_EXPANSION_BYTES:
            return None

        def single() -> NDArray:
            return _csr_weighted_cross(a[0], a[1], a[2], b[0], b[1], b[2], W, p, q)

        # A batched pass holds at most _CHANNEL_PASS_BYTES (1 MiB), so this guard fires
        # only if that cap is raised above _MAX_CROSS_EXPANSION_BYTES (64 MiB).
        if 8 * p * q * cache.channel_width(W, p * q) > _MAX_CROSS_EXPANSION_BYTES:
            raw = single()
        else:
            # Every call's CSR views are new objects: key on the live bases.
            bases = (B_i, B_j) if weight_left else (B_j, B_i)
            raw = cache.channel_pass(
                W,
                ("csr_cross", id(bases[0]), id(bases[1])),
                bases,
                p * q,
                single,
                lambda block, start, width: _csr_weighted_cross_channels(
                    a[0], a[1], a[2], b[0], b[1], b[2], block, start, width, p, q
                ),
            )
        if not weight_left:
            raw = raw.T
    return R_i.T @ raw @ R_j


def _cross_gram_by_columns(
    gm_i: GroupMatrix, gm_j: GroupMatrix, W: NDArray, *, project_i=False, project_j=False
) -> NDArray:
    """Form a cross-product one generated column at a time.

    This is the bounded-memory fallback for factored support-space groups.
    It preserves the same smaller-width loop count as the generic fallback
    without materializing either effective observation-level design block.
    """
    p_i = gm_i.shape[1]
    p_j = gm_j.shape[1]
    if project_j and not project_i:
        return _cross_gram_by_columns(gm_j, gm_i, W, project_i=True).T
    if project_i:
        # Match the sensitive diagonal's represented solver columns. Sending
        # a partner column through R'@(B'@v) would reintroduce cancellation.
        result = np.empty((p_i, p_j))
        unit_i, unit_j = np.zeros(p_i), np.zeros(p_j)
        for column in range(p_i):
            unit_i[column] = 1.0
            weighted = W * gm_i.matvec(unit_i)
            unit_i[column] = 0.0
            if not project_j:
                result[column] = gm_j.rmatvec(weighted)
            else:
                for partner in range(p_j):
                    unit_j[partner] = 1.0
                    result[column, partner] = weighted @ gm_j.matvec(unit_j)
                    unit_j[partner] = 0.0
        return result
    if p_i <= p_j:
        result = np.empty((p_i, p_j), dtype=np.float64)
        unit = np.zeros(p_i, dtype=np.float64)
        for column in range(p_i):
            unit[column] = 1.0
            result[column] = gm_j.rmatvec(W * gm_i.matvec(unit))
            unit[column] = 0.0
        return result

    result = np.empty((p_i, p_j), dtype=np.float64)
    unit = np.zeros(p_j, dtype=np.float64)
    for column in range(p_j):
        unit[column] = 1.0
        result[:, column] = gm_i.rmatvec(W * gm_j.matvec(unit))
        unit[column] = 0.0
    return result


def _by_bin_contraction(
    gm: DiscretizedSSPGroupMatrix, cache, WX_agg: NDArray, *, projects: bool | None = None
) -> NDArray:
    """``X_gm' W X_other`` from ``WX_agg``, the other group's weighted columns summed by gm's bins.

    ``projects`` is a pass table's decision (``_table_projects``); otherwise a
    block's own aggregate decides on its raw chain's range (``_cross_support``).
    """
    from ..group_matrix import (
        DiscretizedSSPGroupMatrix,
        DiscretizedTensorGroupMatrix,
        SupportCompressedSSPGroupMatrix,
    )

    raw_bounds_cross: dict[int, tuple[int, int]] = {}
    if projects is None:
        bounds_cross: dict[int, tuple[int, int]] = {}
        ok_cross = _cross_factors_in_range(
            gm.B_unique,
            gm.R_inv,
            WX_agg,
            cache=cache,
            support_factors=(gm.B_unique, gm.R_inv),
            _bounds_out=bounds_cross,
            _raw_bounds_out=raw_bounds_cross,
        )
        if ok_cross:
            project = getattr(cache, "solver_support", None)
            support = (
                _safe_support_projection(
                    gm.B_unique,
                    gm.R_inv,
                    b_cross_bounds=bounds_cross.get(id(gm.B_unique)),
                    r_cross_bounds=bounds_cross.get(id(gm.R_inv)),
                    b_raw_bounds=raw_bounds_cross.get(id(gm.B_unique)),
                    r_raw_bounds=raw_bounds_cross.get(id(gm.R_inv)),
                )
                if project is None
                else project(gm)
            )
            transform = None
        else:
            support, transform = gm.B_unique, gm.R_inv
            if (
                type(gm)
                in (
                    DiscretizedSSPGroupMatrix,
                    SupportCompressedSSPGroupMatrix,
                    DiscretizedTensorGroupMatrix,
                )
                and _is_native_float64(gm.B_unique)
                and _is_native_float64(gm.R_inv)
                and _is_native_float64(WX_agg)
            ):
                b_b = bounds_cross.get(id(gm.B_unique))
                r_b = bounds_cross.get(id(gm.R_inv))
                w_b = bounds_cross.get(id(WX_agg))
                w_raw = raw_bounds_cross.get(id(WX_agg))
                gm_projects = (
                    b_b is not None
                    and r_b is not None
                    and b_b[0] + r_b[0] >= -1022
                    and b_b[1] + r_b[1] <= 1022
                )
                wx_finite = w_b is not None and (
                    w_b[0] != -1024
                    or not _has_nonfinite(
                        WX_agg,
                        *(
                            _operand_exponent_bounds(_collapse_broadcast(WX_agg))
                            if w_raw is None
                            else w_raw
                        ),
                    )
                )
                if gm_projects and wx_finite:
                    project = getattr(cache, "solver_support", None)
                    support = (
                        _safe_support_projection(
                            gm.B_unique,
                            gm.R_inv,
                            b_cross_bounds=b_b,
                            r_cross_bounds=r_b,
                            b_raw_bounds=raw_bounds_cross.get(id(gm.B_unique)),
                            r_raw_bounds=raw_bounds_cross.get(id(gm.R_inv)),
                        )
                        if project is None
                        else project(gm)
                    )
                    s_range = (
                        _cross_operand_bounds(support)
                        if cache is None
                        else cache.support_range(support)
                    )
                    return _contract_projected_by_bin(
                        support, WX_agg, s_range, table_raw_bounds=w_raw
                    )
    elif projects:
        support = cache.solver_support(gm)
        return _contract_projected_by_bin(support, WX_agg, cache.support_range(support))
    else:
        support, transform = gm.B_unique, gm.R_inv
    if (
        transform is not None
        and _is_native_float64(support)
        and _is_native_float64(transform)
        and _is_native_float64(WX_agg)
    ):
        sb = getattr(cache, "support_bounds", None)
        b_raw = raw_bounds_cross.get(id(support))
        r_raw = raw_bounds_cross.get(id(transform))
        if b_raw is None and sb is not None:
            b_raw = sb(support)[0]
        if r_raw is None and sb is not None:
            r_raw = sb(transform)[0]
        return _contract_raw_by_bin(
            support,
            transform,
            WX_agg,
            b_raw_bounds=b_raw,
            r_raw_bounds=r_raw,
            table_raw_bounds=raw_bounds_cross.get(id(WX_agg)),
        )
    if transform is None and _is_native_float64(support) and _is_native_float64(WX_agg):
        s_range = _cross_operand_bounds(support) if cache is None else cache.support_range(support)
        return _contract_projected_by_bin(
            support, WX_agg, s_range, table_raw_bounds=raw_bounds_cross.get(id(WX_agg))
        )
    result = support.T @ WX_agg
    return result if transform is None else transform.T @ result


def _level_panel_table(level, panel, W: NDArray) -> NDArray:
    """A binned spline-by-category level's rows of ``W * panel`` summed by the level's bins."""
    return _rows_weighted_bincount_2d(
        _native(level.row_idx),
        _native(level.bin_idx_level),
        _native(W),
        _native(panel.M),
        level.n_bins,
    )


def _cross_gram_panel(gm_i, gm_j, W: NDArray, cache) -> NDArray | None:
    """``X_i' W X_j`` with an ``OrdinaryPanelGroupMatrix`` side, or None for the general routes.

    A panel or dense partner is one weighted product, associated as a dense
    diagonal is (``_gram_any_sign``). A binned spline-by-category level sums
    the panel's level rows by bin and contracts them with its support, as Li
    and Wood (2020, Algorithm 1) form a discretised block. A categorical sums
    the panel's rows by level. Supports and tensors take the general by-bin
    route.
    """
    from ._group_matrix_core import (
        CategoricalGroupMatrix,
        DenseGroupMatrix,
        OrdinaryPanelGroupMatrix,
        RandomEffectGroupMatrix,
    )
    from ._group_matrix_discretized import DiscretizedSplineCategoricalGroupMatrix

    dense = (DenseGroupMatrix, OrdinaryPanelGroupMatrix)
    if type(gm_i) in dense and type(gm_j) in dense:
        return np.dot((W[:, None] * gm_i.M).T, gm_j.M)
    panel_left = type(gm_i) is OrdinaryPanelGroupMatrix
    panel, other = (gm_i, gm_j) if panel_left else (gm_j, gm_i)
    kind = type(other)
    if kind in (CategoricalGroupMatrix, RandomEffectGroupMatrix):
        result = _level_weighted_bincount_2d(
            _native(other.codes), _native(W), _native(panel.M), other.n_levels
        )
    elif kind is DiscretizedSplineCategoricalGroupMatrix and _agg_by_bin_fits(panel, other.n_bins):
        result = _by_bin_contraction(other, cache, _level_panel_table(other, panel, W))
    else:
        return None
    return result.T if panel_left else result


def _cross_gram(
    gm_i: GroupMatrix,
    gm_j: GroupMatrix,
    W: NDArray,
    cache: _BlockWeightCache | None = None,
    profile: dict[str, Any] | None = None,
    table_key: tuple[int, ...] | None = None,
) -> NDArray:
    """Compute X_i.T @ diag(W) @ X_j efficiently.

    For two DiscretizedSSPGroupMatrix, uses a 2D weight histogram to avoid
    materializing either (n, p) matrix. For disc × non-disc, aggregates by
    disc bins in a single compiled pass (fused W-weighting, no toarray for
    sparse groups). Otherwise falls back to materializing the smaller group
    and using rmatvec on the larger. ``table_key`` is the pair's key in the
    cache's pass tables (:class:`PassTables`): a pair they keep adds its rows
    to its table and returns a zero block, and the table is contracted when
    the assembly ends.
    """
    if gm_i.shape[1] == 0 or gm_j.shape[1] == 0:
        return np.zeros((gm_i.shape[1], gm_j.shape[1]), dtype=np.float64)

    from ._group_matrix_core import OrdinaryPanelGroupMatrix

    add_table = getattr(cache, "_tables", None)
    if (
        table_key is not None
        and add_table is not None
        and add_table(table_key, gm_i, gm_j, W, cache)
    ):
        return np.zeros((gm_i.shape[1], gm_j.shape[1]))
    if type(gm_i) is OrdinaryPanelGroupMatrix or type(gm_j) is OrdinaryPanelGroupMatrix:
        panel_result = _cross_gram_panel(gm_i, gm_j, W, cache)
        if panel_result is not None:
            return panel_result
    (
        CategoricalGroupMatrix,
        DiscretizedSCOPGroupMatrix,
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
        DiscretizedTensorGroupMatrix,
        _SparseGroupMatrix,
        _SparseSSPGroupMatrix,
        SplineCategoricalGroupMatrix,
    ) = _runtime_group_matrix_types()
    from ..group_matrix import (
        DenseGroupMatrix,
        FactorSmoothGroupMatrix,
        SupportCompressedSSPGroupMatrix,
    )

    SplineCatTypes = (SplineCategoricalGroupMatrix, DiscretizedSplineCategoricalGroupMatrix)

    if isinstance(gm_i, SplineCatTypes) and isinstance(gm_j, SplineCatTypes):
        t0 = perf_counter() if profile is not None else 0.0
        result = _cross_gram_spline_categorical_spline_categorical(gm_i, gm_j, W)
        _profile_elapsed(profile, "block_cross_spline_cat_spline_cat_s", t0)
        return result
    # Tensor × tensor (same marginals, e.g. decomposed bilinear/wiggly)
    if (
        isinstance(gm_i, DiscretizedTensorGroupMatrix)
        and isinstance(gm_j, DiscretizedTensorGroupMatrix)
        and gm_i.tensor_id == gm_j.tensor_id
    ):
        t0 = perf_counter() if profile is not None else 0.0
        result = _cross_gram_tensor_tensor(gm_i, gm_j, W, cache)
        _profile_elapsed(profile, "block_cross_tensor_tensor_s", t0)
        return result
    if isinstance(gm_i, DiscretizedTensorGroupMatrix) and isinstance(
        gm_j, DiscretizedTensorGroupMatrix
    ):
        t0 = perf_counter() if profile is not None else 0.0
        result = _cross_gram_tensor_tensor_shared_margin(gm_i, gm_j, W, cache)
        if result is not None:
            _profile_elapsed(profile, "block_cross_tensor_tensor_s", t0)
            return result
        # Distinct margins, or a shared margin above the compact helper's cap: stage
        # through the channel histogram.  A decline is counted so the profile shows the
        # fit backed off to the quadratic row route.
        t0 = perf_counter() if profile is not None else 0.0
        result = _cross_gram_tensor_tensor_channels(gm_i, gm_j, W, cache, profile)
        if result is not None:
            _profile_elapsed(profile, "block_cross_tensor_tensor_channel_s", t0)
            _profile_count(profile, "block_cross_tensor_tensor_channel_calls")
            return result
        _profile_count(profile, "block_cross_tensor_tensor_channel_declines")
        if cache is not None:
            # Every channel decline, including its early gates, reaches here.
            # The following routes budget their own workspace independently.
            cache.release_channel_buffers()

    if isinstance(gm_i, DiscretizedTensorGroupMatrix) and isinstance(gm_j, SplineCatTypes):
        t0 = perf_counter() if profile is not None else 0.0
        result = _cross_gram_tensor_spline_categorical(gm_i, gm_j, W, cache, profile)
        _profile_elapsed(profile, "block_cross_tensor_spline_cat_s", t0)
        return result
    if isinstance(gm_j, DiscretizedTensorGroupMatrix) and isinstance(gm_i, SplineCatTypes):
        t0 = perf_counter() if profile is not None else 0.0
        result = _cross_gram_tensor_spline_categorical(gm_j, gm_i, W, cache, profile).T
        _profile_elapsed(profile, "block_cross_tensor_spline_cat_s", t0)
        return result

    if isinstance(gm_i, CategoricalGroupMatrix) and isinstance(gm_j, SplineCatTypes):
        t0 = perf_counter() if profile is not None else 0.0
        result = _cross_gram_categorical_spline_categorical(gm_i, gm_j, W)
        _profile_elapsed(profile, "block_cross_cat_spline_cat_s", t0)
        return result
    if isinstance(gm_j, CategoricalGroupMatrix) and isinstance(gm_i, SplineCatTypes):
        t0 = perf_counter() if profile is not None else 0.0
        result = _cross_gram_categorical_spline_categorical(gm_j, gm_i, W).T
        _profile_elapsed(profile, "block_cross_cat_spline_cat_s", t0)
        return result

    if (
        isinstance(gm_i, DiscretizedSSPGroupMatrix)
        and not isinstance(gm_i, DiscretizedTensorGroupMatrix)
        and isinstance(gm_j, DiscretizedSplineCategoricalGroupMatrix)
    ):
        t0 = perf_counter() if profile is not None else 0.0
        result = _cross_gram_discrete_spline_categorical(gm_i, gm_j, W, cache)
        if result is None:
            # Declined at the cell cap.  Contract over rows rather than reach
            # ``_agg_by_bin``, whose (gm_i.n_bins, p_j) output no support gate bounds.
            result = _support_support_cross_gram(gm_i, gm_j, W)
        _profile_elapsed(profile, "block_cross_disc_other_s", t0)
        return result
    if (
        isinstance(gm_j, DiscretizedSSPGroupMatrix)
        and not isinstance(gm_j, DiscretizedTensorGroupMatrix)
        and isinstance(gm_i, DiscretizedSplineCategoricalGroupMatrix)
    ):
        t0 = perf_counter() if profile is not None else 0.0
        result = _cross_gram_discrete_spline_categorical(gm_j, gm_i, W, cache)
        if result is None:
            result = _support_support_cross_gram(gm_j, gm_i, W)
        _profile_elapsed(profile, "block_cross_disc_other_s", t0)
        return result.T

    # Tensor × discretized main-effect (not tensor × tensor with different ids)
    if (
        isinstance(gm_i, DiscretizedTensorGroupMatrix)
        and isinstance(gm_j, DiscretizedSSPGroupMatrix)
        and not isinstance(gm_j, DiscretizedTensorGroupMatrix)
    ):
        t0 = perf_counter() if profile is not None else 0.0
        own_margin = _cross_gram_tensor_own_margin(gm_i, gm_j, W, cache)
        if own_margin is not None:
            _profile_elapsed(profile, "block_cross_tensor_own_margin_s", t0)
            return own_margin.T
        result = _cross_gram_tensor_main(gm_i, gm_j, W, cache).T
        _profile_elapsed(profile, "block_cross_tensor_main_s", t0)
        return result
    if (
        isinstance(gm_j, DiscretizedTensorGroupMatrix)
        and isinstance(gm_i, DiscretizedSSPGroupMatrix)
        and not isinstance(gm_i, DiscretizedTensorGroupMatrix)
    ):
        t0 = perf_counter() if profile is not None else 0.0
        own_margin = _cross_gram_tensor_own_margin(gm_j, gm_i, W, cache)
        if own_margin is not None:
            _profile_elapsed(profile, "block_cross_tensor_own_margin_s", t0)
            return own_margin
        result = _cross_gram_tensor_main(gm_j, gm_i, W, cache)
        _profile_elapsed(profile, "block_cross_tensor_main_s", t0)
        return result

    DiscTypes = (DiscretizedSSPGroupMatrix, DiscretizedSCOPGroupMatrix)
    if isinstance(gm_i, DiscTypes) and isinstance(gm_j, DiscTypes):
        t0 = perf_counter() if profile is not None else 0.0
        # Preserve the established histogram association if projecting a
        # factor first could overflow/underflow. Ordinary support products use
        # solver coordinates; this gate changes arithmetic, not rank policy.
        pair_in_range: bool | None = None
        pair_bounds: dict[int, tuple[int, int]] = {}
        pair_raw_bounds: dict[int, tuple[int, int]] = {}
        builtin_ssp = (
            DiscretizedSSPGroupMatrix,
            SupportCompressedSSPGroupMatrix,
            DiscretizedTensorGroupMatrix,
        )
        if type(gm_i) in builtin_ssp and type(gm_j) in builtin_ssp:
            factors = (gm_i.B_unique, gm_i.R_inv, gm_j.B_unique, gm_j.R_inv)
            if all(
                type(value) is np.ndarray and value.dtype == np.float64 for value in (*factors, W)
            ):
                # Both orders sum the same integer exponent bounds. Decide
                # once, preserving each projection and the raw fallback.
                pair_in_range = _cross_factors_in_range(
                    *factors,
                    W,
                    cache=cache,
                    support_factors=factors,
                    _bounds_out=pair_bounds,
                    _raw_bounds_out=pair_raw_bounds,
                )
        parts = []
        for gm, partner in ((gm_i, gm_j), (gm_j, gm_i)):
            if pair_in_range is not None:
                project = getattr(cache, "solver_support", None)
                parts.append(
                    (
                        (
                            _safe_support_projection(
                                gm.B_unique,
                                gm.R_inv,
                                b_cross_bounds=pair_bounds.get(id(gm.B_unique)),
                                r_cross_bounds=pair_bounds.get(id(gm.R_inv)),
                                b_raw_bounds=pair_raw_bounds.get(id(gm.B_unique)),
                                r_raw_bounds=pair_raw_bounds.get(id(gm.R_inv)),
                            )
                            if project is None
                            else project(gm)
                        ),
                        None,
                    )
                    if pair_in_range
                    else (gm.B_unique, gm.R_inv)
                )
            elif not isinstance(gm, DiscretizedSSPGroupMatrix):
                parts.append((gm.B_scop_unique, None))
            else:
                factors = (
                    (partner.B_unique, partner.R_inv)
                    if isinstance(partner, DiscretizedSSPGroupMatrix)
                    else (partner.B_scop_unique,)
                )
                # These partners are live support-owned factors, unlike the
                # transient weighted aggregates used by the mixed routes.
                parts.append(_cross_support(gm, cache, W, *factors, support_factors=factors))
        (B_i, R_i), (B_j, R_j) = parts
        n_i, p_i = B_i.shape
        n_j, p_j = B_j.shape
        n_joint = n_i * n_j
        # Histogram contraction is BLAS on the bin grid; row panels also pay NumPy
        # setup, gathering and weighting (about 128k fixed and 512 per-row multiply-add
        # equivalents).  Require a 25% estimated advantage to change routes.  The cell
        # ceiling remains a hard limit.
        hist_work = n_joint * (1 + p_i) + n_j * p_i * p_j
        row_work = 128_000 + len(W) * (512 + p_i + p_j + p_i * p_j)
        # The row helper weights a panel in place with a float64 byte budget.
        # Keep other support dtypes on their established histogram/fallback
        # routes so integer casting and float32 accumulation do not change.
        use_rows = (
            B_i.dtype == np.float64
            and B_j.dtype == np.float64
            and (n_joint > _MAX_DISC_DISC_HIST_CELLS or 4 * row_work < 3 * hist_work)
        )
        # Speculative rows change (B_i.T @ histogram(W)) @ B_j into
        # B_i.T @ (W * B_j). Preserve the histogram's exponent and cancellation
        # behavior when its allocation fits; keep unprojected pairs on the
        # equilibrated histogram path instead of raw row reassociation.
        if use_rows and n_joint <= _MAX_DISC_DISC_HIST_CELLS:
            use_rows = (
                R_i is None
                and R_j is None
                and all(
                    _tensor_operand_in_reassociation_range(_scan_form(value))
                    for value in (B_i, B_j, W[:, None])
                )
            )
        if use_rows or n_joint <= _MAX_DISC_DISC_HIST_CELLS:
            if use_rows:
                raw = _support_support_raw_cross(B_i, gm_i.bin_idx, B_j, gm_j.bin_idx, W)
                _profile_count(profile, "block_cross_disc_disc_rows_calls")
            else:
                W_2d = (
                    _disc_disc_2d_hist(
                        _native(gm_i.bin_idx), _native(gm_j.bin_idx), _native(W), n_i, n_j
                    )
                    if cache is None
                    else cache.disc_disc_hist(gm_i.bin_idx, gm_j.bin_idx, W, n_i, n_j)
                )
                _profile_count(profile, "block_cross_disc_disc_hist_calls")
                if (
                    (R_i is not None or R_j is not None)
                    and _is_native_float64(B_i)
                    and _is_native_float64(B_j)
                    and _is_native_float64(W_2d)
                    and (R_i is None or _is_native_float64(R_i))
                    and (R_j is None or _is_native_float64(R_j))
                ):
                    w2_bounds: tuple[int, int] | None = None
                    if pair_in_range is False:
                        bi_b = pair_bounds.get(id(gm_i.B_unique))
                        ri_b = pair_bounds.get(id(gm_i.R_inv))
                        bj_b = pair_bounds.get(id(gm_j.B_unique))
                        rj_b = pair_bounds.get(id(gm_j.R_inv))
                        both_indiv_project = (
                            bi_b is not None
                            and ri_b is not None
                            and bj_b is not None
                            and rj_b is not None
                            and bi_b[0] + ri_b[0] >= -1022
                            and bi_b[1] + ri_b[1] <= 1022
                            and bj_b[0] + rj_b[0] >= -1022
                            and bj_b[1] + rj_b[1] <= 1022
                        )
                        if both_indiv_project:
                            w2_lo, w2_hi = _operand_exponent_bounds(W_2d)
                            w2_bounds = (w2_lo, w2_hi)
                            if not _has_nonfinite(W_2d, w2_lo, w2_hi):
                                project = getattr(cache, "solver_support", None)
                                S_i = (
                                    _safe_support_projection(
                                        gm_i.B_unique,
                                        gm_i.R_inv,
                                        b_cross_bounds=bi_b,
                                        r_cross_bounds=ri_b,
                                        b_raw_bounds=pair_raw_bounds.get(id(gm_i.B_unique)),
                                        r_raw_bounds=pair_raw_bounds.get(id(gm_i.R_inv)),
                                    )
                                    if project is None
                                    else project(gm_i)
                                )
                                S_j = (
                                    _safe_support_projection(
                                        gm_j.B_unique,
                                        gm_j.R_inv,
                                        b_cross_bounds=bj_b,
                                        r_cross_bounds=rj_b,
                                        b_raw_bounds=pair_raw_bounds.get(id(gm_j.B_unique)),
                                        r_raw_bounds=pair_raw_bounds.get(id(gm_j.R_inv)),
                                    )
                                    if project is None
                                    else project(gm_j)
                                )
                                si_range = (
                                    _cross_operand_bounds(S_i)
                                    if cache is None
                                    else cache.support_range(S_i)
                                )
                                sj_range = (
                                    _cross_operand_bounds(S_j)
                                    if cache is None
                                    else cache.support_range(S_j)
                                )
                                raw = _contract_projected_joint(
                                    S_i, W_2d, S_j, si_range, sj_range, h_raw_bounds=w2_bounds
                                )
                                _profile_elapsed(profile, "block_cross_disc_disc_s", t0)
                                return raw
                    raw = _contract_raw_joint(
                        B_i,
                        R_i,
                        W_2d,
                        B_j,
                        R_j,
                        bi_raw_bounds=pair_raw_bounds.get(id(B_i)),
                        ri_raw_bounds=None if R_i is None else pair_raw_bounds.get(id(R_i)),
                        bj_raw_bounds=pair_raw_bounds.get(id(B_j)),
                        rj_raw_bounds=None if R_j is None else pair_raw_bounds.get(id(R_j)),
                        h_raw_bounds=w2_bounds,
                    )
                    _profile_elapsed(profile, "block_cross_disc_disc_s", t0)
                    return raw
                if (
                    R_i is None
                    and R_j is None
                    and _is_native_float64(B_i)
                    and _is_native_float64(B_j)
                    and _is_native_float64(W_2d)
                ):
                    si_range = (
                        _cross_operand_bounds(B_i) if cache is None else cache.support_range(B_i)
                    )
                    sj_range = (
                        _cross_operand_bounds(B_j) if cache is None else cache.support_range(B_j)
                    )
                    raw = _contract_projected_joint(B_i, W_2d, B_j, si_range, sj_range)
                    _profile_elapsed(profile, "block_cross_disc_disc_s", t0)
                    return raw
                raw = np.dot(np.dot(B_i.T, W_2d), B_j)
            if R_i is not None:
                raw = R_i.T @ raw
            if R_j is not None:
                raw = raw @ R_j
            _profile_elapsed(profile, "block_cross_disc_disc_s", t0)
            return raw

    if isinstance(gm_i, DiscretizedSCOPGroupMatrix):
        t0 = perf_counter() if profile is not None else 0.0
        if not _agg_by_bin_fits(gm_j, gm_i.n_bins):
            result = _cross_gram_by_columns(gm_i, gm_j, W)
            _profile_elapsed(profile, "block_cross_fallback_s", t0)
            return result
        WX_agg = _agg_by_bin(gm_j, gm_i.bin_idx, W, gm_i.n_bins, cache)
        result = gm_i.B_scop_unique.T @ WX_agg
        _profile_elapsed(profile, "block_cross_disc_other_s", t0)
        return result

    if isinstance(gm_j, DiscretizedSCOPGroupMatrix):
        t0 = perf_counter() if profile is not None else 0.0
        if not _agg_by_bin_fits(gm_i, gm_j.n_bins):
            result = _cross_gram_by_columns(gm_i, gm_j, W)
            _profile_elapsed(profile, "block_cross_fallback_s", t0)
            return result
        WX_agg = _agg_by_bin(gm_i, gm_j.bin_idx, W, gm_j.n_bins, cache)
        result = (gm_j.B_scop_unique.T @ WX_agg).T
        _profile_elapsed(profile, "block_cross_disc_other_s", t0)
        return result

    # Disc × non-disc: batch aggregate by disc bins, then dense matmuls.
    # Avoids per-column rmatvec loop, toarray() for sparse groups, and
    # the (n, p) W-broadcast allocation.
    disc_left = isinstance(gm_i, DiscretizedSSPGroupMatrix)
    if disc_left != isinstance(gm_j, DiscretizedSSPGroupMatrix):
        t0 = perf_counter() if profile is not None else 0.0
        disc, other = (gm_i, gm_j) if disc_left else (gm_j, gm_i)
        if not _agg_by_bin_fits(other, disc.n_bins):
            result = _cross_gram_by_columns(gm_i, gm_j, W)
            _profile_elapsed(profile, "block_cross_fallback_s", t0)
            return result
        WX_agg = _agg_by_bin(other, disc.bin_idx, W, disc.n_bins, cache)
        result = _by_bin_contraction(disc, cache, WX_agg)
        if not disc_left:
            result = result.T
        _profile_elapsed(profile, "block_cross_disc_other_s", t0)
        return result

    # Cat × cat: weighted crosstab — O(n) with no dense allocation.
    if isinstance(gm_i, CategoricalGroupMatrix) and isinstance(gm_j, CategoricalGroupMatrix):
        t0 = perf_counter() if profile is not None else 0.0
        result = _weighted_hist(
            cache,
            gm_i.codes,
            gm_j.codes,
            W,
            gm_i.n_levels,
            gm_j.n_levels,
            lambda: _cat_cat_weighted_crosstab(
                _native(gm_i.codes), _native(gm_j.codes), _native(W), gm_i.n_levels, gm_j.n_levels
            ),
        )
        _profile_elapsed(profile, "block_cross_cat_cat_s", t0)
        return result

    # Restrict to the concrete built-ins: subclasses may override their public
    # matvec/rmatvec semantics independently of the stored matrix arrays.
    factor_dense = type(gm_i) is FactorSmoothGroupMatrix and type(gm_j) is DenseGroupMatrix
    dense_factor = type(gm_j) is FactorSmoothGroupMatrix and type(gm_i) is DenseGroupMatrix
    if factor_dense or dense_factor:
        t0 = perf_counter() if profile is not None else 0.0
        factor, dense = (gm_i, gm_j) if factor_dense else (gm_j, gm_i)
        result = _cross_gram_factor_smooth_dense(factor, dense, W)
        if result is not None:
            _profile_count(profile, "block_cross_factor_smooth_dense_calls")
            _profile_elapsed(profile, "block_cross_factor_smooth_dense_s", t0)
            return result if factor_dense else result.T

    if type(gm_i) is _SparseSSPGroupMatrix and type(gm_j) is _SparseSSPGroupMatrix:
        t0 = perf_counter() if profile is not None else 0.0
        result = _cross_gram_sparse_ssp(gm_i, gm_j, W, cache)
        if result is not None:
            _profile_count(profile, "block_cross_ssp_ssp_calls")
            _profile_elapsed(profile, "block_cross_ssp_ssp_s", t0)
            return result

    sparse_cat = type(gm_i) is _SparseSSPGroupMatrix and type(gm_j) is CategoricalGroupMatrix
    cat_sparse = type(gm_j) is _SparseSSPGroupMatrix and type(gm_i) is CategoricalGroupMatrix
    if sparse_cat or cat_sparse:
        t0 = perf_counter() if profile is not None else 0.0
        spline, category = (gm_i, gm_j) if sparse_cat else (gm_j, gm_i)
        result = _cross_gram_sparse_categorical(spline, category, W, cache)
        if result is not None:
            _profile_count(profile, "block_cross_ssp_categorical_calls")
            _profile_elapsed(profile, "block_cross_ssp_categorical_s", t0)
            return result if sparse_cat else result.T

    # Factored support-space groups must never be selected for the generic
    # observation-matrix materialization below. Generate the narrower side a
    # column at a time and retain O(n) working memory instead.
    support_space_types = (_SparseSSPGroupMatrix, FactorSmoothGroupMatrix, *SplineCatTypes)
    if isinstance(gm_i, support_space_types) or isinstance(gm_j, support_space_types):
        t0 = perf_counter() if profile is not None else 0.0
        local_cache = _BlockWeightCache() if cache is None else cache
        project_i, project_j = (
            type(gm) is _SparseSSPGroupMatrix
            and type(W) is np.ndarray
            and W.shape == (gm.shape[0],)
            and local_cache.sparse_gram(gm, W)[1]
            for gm in (gm_i, gm_j)
        )
        if project_i or project_j:
            result = _cross_gram_by_columns(gm_i, gm_j, W, project_i=project_i, project_j=project_j)
        else:
            result = _cross_gram_by_columns(gm_i, gm_j, W)
        _profile_elapsed(profile, "block_cross_fallback_s", t0)
        return result

    # Non-disc × non-disc: materialize smaller side, rmatvec larger side.
    t0 = perf_counter() if profile is not None else 0.0
    if gm_i.shape[1] <= gm_j.shape[1]:
        X_i = gm_i.toarray()
        WX_i = W[:, None] * X_i
        result = np.vstack([gm_j.rmatvec(WX_i[:, k]) for k in range(WX_i.shape[1])])
        _profile_elapsed(profile, "block_cross_fallback_s", t0)
        return result

    X_j = gm_j.toarray()
    WX_j = W[:, None] * X_j
    result = np.column_stack([gm_i.rmatvec(WX_j[:, k]) for k in range(WX_j.shape[1])])
    _profile_elapsed(profile, "block_cross_fallback_s", t0)
    return result


def _gram_any_sign(gm: GroupMatrix, W: NDArray) -> NDArray:
    """Compute X'diag(W)X for arbitrary-sign weights.

    SSP and Discretized groups handle any-sign W natively (they never use
    sqrt(W)).  Dense and Sparse groups use sqrt(W) internally, which fails
    for negative W, so we fall back to explicit W[:, None] * X for those.
    """
    (
        CategoricalGroupMatrix,
        DiscretizedSCOPGroupMatrix,
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
        _DiscretizedTensorGroupMatrix,
        _SparseGroupMatrix,
        SparseSSPGroupMatrix,
        SplineCategoricalGroupMatrix,
    ) = _runtime_group_matrix_types()
    from ..group_matrix import FactorSmoothGroupMatrix

    if isinstance(
        gm,
        SparseSSPGroupMatrix
        | SplineCategoricalGroupMatrix
        | DiscretizedSplineCategoricalGroupMatrix
        | DiscretizedSSPGroupMatrix
        | DiscretizedSCOPGroupMatrix,
    ):
        return gm.gram(W)
    if isinstance(gm, FactorSmoothGroupMatrix):
        return gm.gram(W)
    if isinstance(gm, CategoricalGroupMatrix):
        return gm.gram(W)  # bincount-based diagonal, handles any-sign W
    X = gm.toarray()
    # ``np.dot`` releases the GIL where ``@`` holds it, so pooled blocks run
    # side by side; both make the same BLAS call.
    return np.dot((W[:, None] * X).T, X)
