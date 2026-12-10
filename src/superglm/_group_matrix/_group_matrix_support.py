"""Lossless row-support detection for factored SSP group matrices.

Exact-path spline and tensor bases repeat rows whenever the covariate is
integer-valued or low-cardinality (the common case for rating variables).
Storing one copy per distinct row turns an O(n) weighted gram into an O(n)
bincount plus an O(n_support) dense gram.  This is deduplication, not binning:
no discretisation error, unrelated to ``discrete=True``.

``detect_row_support``
    The production path (``dm_builder._build_ssp_group``).  Derives the
    grouping from the basis itself, chunk by chunk, so only bit-identical rows
    merge; transients are bounded chunks plus one dense ``(n_support, p_b)``
    representative block.
``plan_row_support``
    Gate + materialisation for callers that already know the grouping (a
    single-covariate spline basis repeats rows where the covariate repeats),
    skipping the detection scan.
``plan_verified_row_support``
    The same caller-supplied grouping, checked against the basis before use.
    It gates on a one-dimensional scan, so a declined block never touches the
    basis, and densifies once on accept to verify.
``detect_cell_support``
    What ``detect_row_support`` would return for a basis whose rows repeat by
    cell, scanning one row per cell so the basis need never be formed.
"""

from __future__ import annotations

from typing import Final, Literal, cast

import numpy as np
import numpy.random
import scipy.sparse as sp
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray

from superglm._group_matrix._group_matrix_kernels import _native
from superglm._row_arrays import row_array, row_blocks

# Require a real win before paying the bookkeeping and the (n_support, p_b)
# dense buffer that the compressed gram allocates each iteration.
DEFAULT_MIN_SPEEDUP = 1.5

# Ratio of realised speedup to the flop-count ratio below.  The flop count alone
# under-predicts because the compressed side is a BLAS dense gram while the
# current side is a numba scalar loop over rows.  Measured implied factors at
# n=200_000 range from 5.4 to 11.7 (notes/audit/2026-07-28/); the low end is used
# so the gate stays conservative.
_BLAS_ADVANTAGE = 6.0

# Cap on the dense unique-row buffer, matching the byte budgets used elsewhere
# in this package.
DEFAULT_MAX_SUPPORT_BYTES = 64 << 20

# Support-sized arrays live during a compressed Gram: the stored block, the
# projected support ``B_unique @ R_inv`` and its weighted copy.
_COMPRESSED_GRAM_BLOCKS = 3

# Floor below which the speedup model is not applied: the calibration was
# measured on large blocks, and a gram over fewer rows than this is negligible
# whichever path it takes.
_MIN_CALIBRATED_ROWS = 1_000


# Most distinct values :func:`unique_inverse` numbers by their hash rather than by sorting the rows.
_HASHED_VALUES = 1 << 14


@njit(cache=True, nogil=True)
def _numbered_values(x, bits, index, values):  # pragma: no cover - compiled
    """Number ``x``'s distinct values as they first appear: each row's number in ``index``, and
    the values in ``values``; how many, or -1 at a NaN, at a negative zero, past ``values``, or
    past a collision a row, which a column of evenly spaced values may meet.

    ``bits`` is ``x``'s bit patterns, which find a value's number by linear probing from its
    multiplicative hash's top 16 bits (Knuth, *TAOCP* 3, sec. 6.4).
    """
    slots = np.full(1 << 16, -1, dtype=np.int32)
    found = collisions = 0
    for r in range(x.shape[0]):
        value = x[r]
        if value != value or bits[r] == np.uint64(0x8000000000000000):
            return -1
        slot = np.int64((bits[r] * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(48))
        number = slots[slot]
        while number >= 0 and values[number] != value:
            slot = (slot + 1) & 0xFFFF
            number = slots[slot]
            collisions += 1
            if collisions > x.shape[0]:
                return -1
        if number < 0:
            if found == values.shape[0]:
                return -1
            number = slots[slot] = found
            values[found] = value
            found += 1
        index[r] = number
    return found


def unique_inverse(x: NDArray) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """``np.unique(x, return_inverse=True)`` of a float64 vector, without sorting its rows.

    A column of few values holds no array as long as the rows but the index it returns;
    any other is NumPy's.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    index = row_array(x.size, dtype=np.intp)
    values = np.empty(min(x.size, _HASHED_VALUES))
    rows = _native(x)
    found = _numbered_values(rows, rows.view(np.uint64), index, values)
    if found < 0:
        values, inverse = np.unique(x, return_inverse=True)
        return values, np.asarray(inverse, dtype=np.intp).ravel()
    order = np.argsort(values[:found])
    number = np.empty(found, dtype=np.intp)
    number[order] = np.arange(found)
    for block in row_blocks(x.size):
        index[block] = number[index[block]]
    return values[order], index


def distinct_values(x: NDArray) -> tuple[NDArray, NDArray] | None:
    """The distinct values of ``x`` in increasing order and each row's index into them.

    ``values[index]`` is ``x`` bit for bit, so a basis evaluated pointwise at
    ``values`` (row ``r`` depends on ``x[r]`` alone) and gathered by ``index``
    is, row for row, the basis evaluated at ``x``.  ``None`` when the values
    cannot be grouped so: a NaN, or a signed zero beside an unsigned one,
    which compare equal and would merge; and when more than half the rows
    hold distinct values, where evaluating every row costs no more.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    values, index = unique_inverse(x)
    if 2 * values.size > x.size or (values.size and np.isnan(values[-1])):
        return None
    zero_signs = np.signbit(x[x == 0.0])
    if zero_signs.any() and not zero_signs.all():
        return None
    return values, index


def gather_index_dtype(n_rows: int, max_row_entries: int) -> type:
    """The index dtype a CSR gather of ``n_rows`` rows must count its entries in.

    int64 once they may outnumber int32's range: SciPy counts the gathered
    entries in the source's index dtype, and int32 wraps past ``2**31 - 1``.
    """
    return np.int64 if n_rows * max_row_entries > np.iinfo(np.int32).max else np.int32


def gather_rows(rows: sp.csr_matrix | sp.csr_array, index: NDArray):
    """``rows[index]``: the CSR basis of the rows ``index`` selects from ``rows``.

    A source whose gather would outgrow int32 (``gather_index_dtype``) is
    widened to int64 first.  The gathered matrix keeps int64 only when its
    entries need it, as SciPy sizes a basis built on every row.
    """
    widest = int(np.diff(rows.indptr).max()) if rows.shape[0] else 0
    if gather_index_dtype(index.size, widest) is np.int64:
        rows = rows.copy()
        rows.indptr = rows.indptr.astype(np.int64)
        rows.indices = rows.indices.astype(np.int64)
    return rows[index]


def stored_csr_bytes(B_csr) -> int:
    """Bytes of the arrays a CSR basis keeps; zero for any other storage."""
    if getattr(B_csr, "format", None) != "csr":
        return 0
    return int(B_csr.data.nbytes + B_csr.indices.nbytes + B_csr.indptr.nbytes)


def _estimated_speedup(
    n_rows: int, n_support: int, p_b: int, nnz: int, gram_repeats: int = 1
) -> float:
    """Estimated gram speedup from deduplicating rows.

    The current path (``_csr_weighted_gram``) costs about ``n * r(r+1)/2`` for ``r``
    nonzeros per row; the compressed path costs one bincount over ``n`` plus a dense
    ``(n_support, p_b)`` gram.  ``gram_repeats`` is how many separate grams run over
    the one shared support (a ``spline_cat`` term runs one per level while the
    levels partition the rows), so the ``n_rows`` term counts once and the dense
    term once per level.  The flop ratio is scaled by ``_BLAS_ADVANTAGE`` because
    the raw ratio under-predicts by 5-12x.
    """
    if n_rows <= 0 or n_support <= 0 or gram_repeats <= 0:
        return 0.0
    nnz_per_row = nnz / n_rows
    current = n_rows * nnz_per_row * (nnz_per_row + 1.0) / 2.0
    compressed = n_rows + gram_repeats * n_support * float(p_b) ** 2
    return _BLAS_ADVANTAGE * current / compressed


def _row_index_chunked(B_csr: sp.spmatrix, chunk_rows: int = 65_536) -> NDArray:
    """Exact row grouping with bounded transient memory.

    Densifying the whole basis and sorting it peaks at several times the dense
    size.  Working a chunk at a time keeps the transient at
    ``chunk_rows * p_b`` while remaining exact: rows are keyed by their raw
    bytes, so only bit-identical rows are merged.
    """
    n_rows = B_csr.shape[0]
    row_index = np.empty(n_rows, dtype=np.intp)
    seen: dict[bytes, int] = {}
    for start in range(0, n_rows, chunk_rows):
        stop = min(start + chunk_rows, n_rows)
        block = np.ascontiguousarray(B_csr[start:stop].toarray(), dtype=np.float64)
        # Deduplicate within the chunk first, so the Python-level dictionary
        # lookups below run once per distinct row rather than once per row.
        block_unique, block_inverse = np.unique(block, axis=0, return_inverse=True)
        mapped = np.empty(block_unique.shape[0], dtype=np.intp)
        for position, row in enumerate(block_unique):
            key = row.tobytes()
            group = seen.get(key)
            if group is None:
                group = len(seen)
                seen[key] = group
            mapped[position] = group
        row_index[start:stop] = mapped[block_inverse.ravel()]
    return row_index


# Fixed odd multipliers for the row-hash mix, one per basis column.  A fixed
# seed keeps grouping deterministic across runs and machines; correctness never
# depends on hash quality because every grouping is verified bitwise below.
_ROW_HASH_SEED = 0x5EED_0001


def _row_hash_multipliers(p_b: int) -> NDArray:
    mults = np.random.default_rng(_ROW_HASH_SEED).integers(
        1, np.iinfo(np.uint64).max, size=max(p_b, 1), dtype=np.uint64
    )
    return mults | np.uint64(1)


@njit(cache=True, nogil=True)
def _csr_row_hashes(indptr, indices, data, mults, hashes):  # pragma: no cover - compiled
    """``_row_hashes`` on a canonical CSR matrix's stored entries, without densifying.

    A densified row holds ``0.0 + v`` at a stored entry (SciPy adds the
    entries into zeros, so a stored ``-0.0`` reads ``+0.0``) and ``+0.0``,
    whose bits are zero, everywhere else; the uint64 mix is a wrapping sum,
    so summing the stored entries' terms in any order gives its value.
    """
    value = np.empty(1, dtype=np.float64)
    for r in range(hashes.shape[0]):
        h = np.uint64(0)
        for k in range(indptr[r], indptr[r + 1]):
            value[0] = 0.0 + data[k]
            h += value.view(np.uint64)[0] * mults[indices[k]]
        hashes[r] = h


@njit(cache=True, nogil=True)
def _csr_rows_match(indptr, indices, data, row_index, rep_bits):  # pragma: no cover - compiled
    """Whether every densified row's bits equal its representative's, read from the stored entries.

    A row matches when each stored entry's ``0.0 + v`` has the representative's
    bits in its column and the representative's other columns are all ``+0.0``
    (zero bits): the same test as comparing the densified rows.
    """
    rep_nonzero = np.zeros(rep_bits.shape[0], dtype=np.int64)
    for g in range(rep_bits.shape[0]):
        for j in range(rep_bits.shape[1]):
            if rep_bits[g, j] != 0:
                rep_nonzero[g] += 1
    value = np.empty(1, dtype=np.float64)
    for r in range(row_index.shape[0]):
        g = row_index[r]
        nonzero = 0
        for k in range(indptr[r], indptr[r + 1]):
            value[0] = 0.0 + data[k]
            bits = value.view(np.uint64)[0]
            if bits != rep_bits[g, indices[k]]:
                return False
            if bits != 0:
                nonzero += 1
        if nonzero != rep_nonzero[g]:
            return False
    return True


_POOLED_SUPPORT_KERNELS = (_csr_row_hashes, _csr_rows_match, _numbered_values)
"""The kernels a support scan runs on an interaction build's pool worker: ``nogil``, never
``prange``, writing only the arrays the call allocates."""


def _warmup_support_scans() -> None:
    """Compile the support scans for a canonical int32 CSR basis (empty)."""
    indptr = np.zeros(1, dtype=np.int32)
    indices, data = np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)
    hashes = np.zeros(0, dtype=np.uint64)
    unique_inverse(data)
    _csr_row_hashes(indptr, indices, data, hashes, hashes)
    _csr_rows_match(indptr, indices, data, np.zeros(0, dtype=np.int64), np.zeros((0, 0), np.uint64))


def _canonical_csr(B_csr: sp.spmatrix) -> sp.csr_matrix | None:
    """The matrix as a CSR matrix whose rows hold each column at most once, or ``None``."""
    if not sp.isspmatrix_csr(B_csr) and not isinstance(B_csr, sp.csr_array):
        return None
    csr = cast("sp.csr_matrix", B_csr)
    if not csr.has_canonical_format:
        return None
    return csr


def _row_hashes(B_csr: sp.spmatrix, chunk_rows: int) -> NDArray:
    """Mix each dense row's raw float bits column-wise into one uint64."""
    n_rows, p_b = B_csr.shape
    mults = _row_hash_multipliers(p_b)
    hashes = np.empty(n_rows, dtype=np.uint64)
    csr = _canonical_csr(B_csr)
    if csr is not None:
        _csr_row_hashes(
            csr.indptr, csr.indices, np.asarray(csr.data, dtype=np.float64), mults, hashes
        )
        return hashes
    for start in range(0, n_rows, chunk_rows):
        stop = min(start + chunk_rows, n_rows)
        block = np.ascontiguousarray(B_csr[start:stop].toarray(), dtype=np.float64)
        # Per-column multipliers make the mix position-dependent; uint64
        # arithmetic wraps, which is what a mix wants.
        hashes[start:stop] = (block.view(np.uint64) * mults).sum(axis=1, dtype=np.uint64)
    return hashes


def _verified_representatives(
    B_csr: sp.spmatrix,
    first_occurrence: NDArray,
    row_index: NDArray,
    chunk_rows: int,
) -> NDArray | None:
    """Densify the representative rows and verify the grouping bitwise.

    Returns the float64 representative block on success, or None on a true
    64-bit hash collision (caller falls back to byte keying).  Comparing raw
    bits keeps NaN rows mergeable only when bit-identical and keeps ``-0.0``
    distinct from ``0.0``, matching the byte-keyed semantics.
    """
    n_rows = B_csr.shape[0]
    representatives = np.ascontiguousarray(
        B_csr[np.asarray(first_occurrence, dtype=np.intp)].toarray(), dtype=np.float64
    )
    rep_bits = representatives.view(np.uint64)
    csr = _canonical_csr(B_csr)
    if csr is not None:
        matches = _csr_rows_match(
            csr.indptr,
            csr.indices,
            np.asarray(csr.data, dtype=np.float64),
            np.asarray(row_index, dtype=np.intp),
            rep_bits,
        )
        return representatives if matches else None
    for start in range(0, n_rows, chunk_rows):
        stop = min(start + chunk_rows, n_rows)
        block = np.ascontiguousarray(B_csr[start:stop].toarray(), dtype=np.float64)
        if not np.array_equal(rep_bits[row_index[start:stop]], block.view(np.uint64)):
            return None
    return representatives


def _chunk_rows(p_b: int, max_support_bytes: int) -> int:
    """Rows per densified chunk, sized in BYTES rather than rows.

    A fixed 65,536-row chunk of a wide tensor basis (p_b ~ 10k) would densify
    gigabytes before any gate runs, so scan transients honor the same ceiling
    as the support block itself.
    """
    return int(min(65_536, max(1, max_support_bytes // (max(p_b, 1) * 8))))


def _first_occurrence(row_index: NDArray, n_rows: int, n_support: int) -> NDArray | None:
    """First row of each group, taken without densifying the basis.

    Returns None when the grouping leaves a group empty, which would make the
    representative block undefined.
    """
    first_occurrence = np.full(n_support, -1, dtype=np.intp)
    first_occurrence[row_index[::-1]] = np.arange(n_rows - 1, -1, -1, dtype=np.intp)
    if np.any(first_occurrence < 0):
        return None
    return first_occurrence


def _passes_support_gates(
    n_rows: int,
    n_support: int,
    p_b: int,
    nnz: int,
    min_speedup: float,
    max_support_bytes: int,
    gram_repeats: int = 1,
    replaced_bytes: int = 0,
) -> bool:
    """Cheap accept/decline gates, evaluated before anything is densified.

    ``replaced_bytes`` is what the caller stores instead when this declines:
    the CSR basis a factored SSP group would keep. A support block above
    ``max_support_bytes`` is still accepted when the compressed group's
    memory fits in those bytes: declining it would keep the larger basis.
    """
    # Strict inequality: equal counts mean no row actually repeats, so there is
    # nothing to deduplicate and the compressed form is pure overhead.
    if n_support <= 0 or n_support >= n_rows:
        return False
    # The speedup model is calibrated on large blocks; below this the gram is
    # negligible either way and the calibration does not apply.
    if n_rows < _MIN_CALIBRATED_ROWS:
        return False
    # One shared support block is stored however many grams read it, so the byte
    # budget is not scaled by ``gram_repeats``.  It bounds what compression adds, not
    # a basis larger than the compressed group (a saturated tensor basis stores 12
    # bytes per entry on every row against 8 per distinct row).  That group holds the
    # block and a row index, and its Gram forms two more products no wider than the
    # block.
    support_bytes = n_support * p_b * 8
    if support_bytes > max_support_bytes and (
        _COMPRESSED_GRAM_BLOCKS * support_bytes + n_rows * np.dtype(np.intp).itemsize
        > replaced_bytes
    ):
        return False
    return _estimated_speedup(n_rows, n_support, p_b, nnz, gram_repeats) >= min_speedup


def plan_row_support(
    B_csr: sp.spmatrix,
    row_index: NDArray,
    *,
    min_speedup: float | None = None,
    max_support_bytes: int | None = None,
    gram_repeats: int = 1,
    replaced_bytes: int = 0,
) -> tuple[NDArray, NDArray] | None:
    """Return ``(B_unique, row_index)`` when compression pays, else ``None``.

    ``row_index`` maps each observation to its distinct-row group and must
    satisfy ``B_unique[row_index] == B``; callers derive it from the covariate
    that generated the basis, which is an O(n log n) sort of one column rather
    than a pass over the basis.
    Only the first occurrence of each group is materialised, so the full basis
    is never densified.
    """
    # Resolved at call time, never as a default argument: these module globals can
    # be lowered by a test, and a default would freeze them at import and split two
    # gates documented as agreeing.
    min_speedup = DEFAULT_MIN_SPEEDUP if min_speedup is None else min_speedup
    max_support_bytes = (
        DEFAULT_MAX_SUPPORT_BYTES if max_support_bytes is None else max_support_bytes
    )
    n_rows, p_b = B_csr.shape
    row_index = np.asarray(row_index, dtype=np.intp).ravel()
    if n_rows == 0 or row_index.shape[0] != n_rows:
        return None
    n_support = int(row_index.max()) + 1
    if not _passes_support_gates(
        n_rows,
        n_support,
        p_b,
        int(B_csr.nnz),
        min_speedup,
        max_support_bytes,
        gram_repeats,
        replaced_bytes,
    ):
        return None

    first_occurrence = _first_occurrence(row_index, n_rows, n_support)
    if first_occurrence is None:
        return None
    b_unique = np.asarray(B_csr[first_occurrence].todense(), dtype=np.float64)
    return b_unique, row_index


def plan_verified_row_support(
    B_csr: sp.spmatrix,
    row_index: NDArray,
    *,
    min_speedup: float | None = None,
    max_support_bytes: int | None = None,
    gram_repeats: int = 1,
) -> tuple[NDArray, NDArray] | None:
    """``plan_row_support`` with the caller's grouping checked against the basis.

    The gates run on ``row_index`` alone, so a declined block costs one scan of
    one column -- a sort, not a linear scan -- and never densifies anything.
    On accept the basis
    is densified once, in bounded chunks, and every row is compared bitwise
    against its group representative -- the same check ``detect_row_support``
    makes, so this is exact for non-finite values on the same terms.

    A grouping the basis contradicts is not an error: it means equal covariate
    values did not produce identical rows, and the fallback derives the
    grouping from the basis instead.
    """
    # Resolved at call time, never as a default argument: these module globals can
    # be lowered by a test, and a default would freeze them at import and split two
    # gates documented as agreeing.
    min_speedup = DEFAULT_MIN_SPEEDUP if min_speedup is None else min_speedup
    max_support_bytes = (
        DEFAULT_MAX_SUPPORT_BYTES if max_support_bytes is None else max_support_bytes
    )
    n_rows, p_b = B_csr.shape
    row_index = np.asarray(row_index, dtype=np.intp).ravel()
    if n_rows == 0 or row_index.shape[0] != n_rows:
        return None
    n_support = int(row_index.max()) + 1
    if not _passes_support_gates(
        n_rows, n_support, p_b, int(B_csr.nnz), min_speedup, max_support_bytes, gram_repeats
    ):
        return None
    first_occurrence = _first_occurrence(row_index, n_rows, n_support)
    if first_occurrence is None:
        return None

    representatives = _verified_representatives(
        B_csr, first_occurrence, row_index, _chunk_rows(p_b, max_support_bytes)
    )
    if representatives is None:
        return detect_row_support(
            B_csr,
            min_speedup=min_speedup,
            max_support_bytes=max_support_bytes,
            gram_repeats=gram_repeats,
        )
    return representatives, row_index


def detect_row_support(
    B_csr: sp.spmatrix,
    *,
    min_speedup: float | None = None,
    max_support_bytes: int | None = None,
    gram_repeats: int = 1,
    replaced_bytes: int = 0,
) -> tuple[NDArray, NDArray] | None:
    """Derive the row grouping from the basis itself, then plan compression.

    Rows are grouped by a vectorized 64-bit mix of their raw float bits, verified
    bitwise (byte keying on a collision).  The scan is O(n * p_b) in bounded chunks;
    the accept/decline gates run on the hash grouping alone, so a declined block
    never materialises the dense ``(n_support, p_b)`` block.  On accept the verified
    block is returned directly.  Callers that know the grouping can use
    :func:`plan_row_support`, or :func:`plan_verified_row_support` to keep the
    bitwise check and skip the hash pass.

    Only bit-identical densified rows merge, so reconstruction is exact even for
    non-finite values (NaN rows merge only on matching bit patterns; stored ``-0.0``
    densifies to ``+0.0`` before grouping and reconstruction alike).
    """
    # Resolved at call time, never as a default argument: these module globals can
    # be lowered by a test, and a default would freeze them at import and split two
    # gates documented as agreeing.
    min_speedup = DEFAULT_MIN_SPEEDUP if min_speedup is None else min_speedup
    max_support_bytes = (
        DEFAULT_MAX_SUPPORT_BYTES if max_support_bytes is None else max_support_bytes
    )
    n_rows, p_b = B_csr.shape
    if n_rows == 0:
        return None
    chunk_rows = _chunk_rows(p_b, max_support_bytes)
    hashes = _row_hashes(B_csr, chunk_rows)
    _, first_occurrence, row_index = np.unique(hashes, return_index=True, return_inverse=True)
    row_index = np.asarray(row_index, dtype=np.intp).ravel()
    if not _passes_support_gates(
        n_rows,
        len(first_occurrence),
        p_b,
        int(B_csr.nnz),
        min_speedup,
        max_support_bytes,
        gram_repeats,
        replaced_bytes,
    ):
        return None
    representatives = _verified_representatives(B_csr, first_occurrence, row_index, chunk_rows)
    if representatives is None:
        # A true 64-bit collision: regroup byte-keyed and re-plan on the
        # correct grouping (the hash-based gates may have undercounted).
        return plan_row_support(
            B_csr,
            _row_index_chunked(B_csr, chunk_rows=chunk_rows),
            min_speedup=min_speedup,
            max_support_bytes=max_support_bytes,
            gram_repeats=gram_repeats,
            replaced_bytes=replaced_bytes,
        )
    return representatives, row_index


DECLINED: Final = "declined"
"""``detect_cell_support``'s answer when the gates decline, as they would on every row."""


def detect_cell_support(
    cell_rows: sp.spmatrix, cell_index: NDArray, *, nnz: int, replaced_bytes: int
) -> tuple[NDArray, NDArray] | Literal["declined"] | None:
    """What ``detect_row_support`` returns for ``cell_rows[cell_index]``, from one row per cell.

    That basis is never formed: its rows repeat by cell (a covariate value,
    or an occupied pair of them), and ``nnz`` and ``replaced_bytes`` are its
    stored entries and CSR bytes, so the gates see what they see on every
    row.  The cells' rows hash and group as their rows there do, so the
    support, its order and the row index are the ones that scan returns,
    and cells with bit-identical rows merge.  ``DECLINED`` when the gates
    decline, which the scan of every row repeats; ``None`` on a hash
    collision, which only that scan resolves (it keys rows by their bytes).
    """
    max_support_bytes = DEFAULT_MAX_SUPPORT_BYTES
    p_b = cell_rows.shape[1]
    chunk_rows = _chunk_rows(p_b, max_support_bytes)
    hashes = _row_hashes(cell_rows, chunk_rows)
    _, first_occurrence, row_index = np.unique(hashes, return_index=True, return_inverse=True)
    row_index = np.asarray(row_index, dtype=np.intp).ravel()
    if not _passes_support_gates(
        len(cell_index),
        len(first_occurrence),
        p_b,
        nnz,
        DEFAULT_MIN_SPEEDUP,
        max_support_bytes,
        replaced_bytes=replaced_bytes,
    ):
        return DECLINED
    representatives = _verified_representatives(cell_rows, first_occurrence, row_index, chunk_rows)
    return None if representatives is None else (representatives, row_index[cell_index])
