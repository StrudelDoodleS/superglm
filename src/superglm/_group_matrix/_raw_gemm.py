"""Fit-owned bounded raw GEMM for eligible lossless designs."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._blas_threads import pooled_blas_threads
from superglm._parallel import (
    pooled_for,
    resolve_max_memory,
    resolve_n_jobs,
    retained_bytes,
    section_threads,
)

from ._group_matrix_kernels import _ssp_gram_needs_exact

# Maximum retained raw (n, p) design matrix size (64 MiB). Admits wide exact
# spline designs like Energy (25 MiB) and News (52 MiB) while refusing massive
# designs that belong on binned or streaming routes.
_MAX_RAW_GEMM_BYTES = 64 << 20
# Fixed per-chunk panel budget (4 MiB). Chunk boundaries depend only on (n, p),
# never on worker count, so serial and pooled reductions match bit for bit.
_RAW_GEMM_CHUNK_BYTES = 4 << 20
# Measured crossover where O(G^2) pairwise block assembly loses to one GEMM.
_MIN_RAW_GEMM_GROUPS = 4
_MIN_RAW_GEMM_WIDTH = 32


def _raw_gemm_chunk_rows(n: int, p: int) -> int:
    """Deterministic row chunk size depending only on ``(n, p)``."""
    return min(n, max(256, _RAW_GEMM_CHUNK_BYTES // max(8 * p, 1)))


def _hash_array(digest, tag: bytes, array: NDArray) -> None:
    """Hash ``array``'s dtype, shape, layout tag and raw element bytes in bounded chunks."""
    order = "F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C"
    digest.update(tag)
    digest.update(f":{array.dtype.str}:{array.shape}:{order}:".encode())
    if array.size == 0:
        return
    if array.flags.c_contiguous:
        digest.update(memoryview(array).cast("B"))
        return
    if array.flags.f_contiguous:
        digest.update(memoryview(array.T).cast("B"))
        return
    # Stream non-contiguous views in <= 256 KiB C-contiguous slices instead of
    # copying the entire array at once.
    itemsize = max(array.dtype.itemsize, 1)
    if array.ndim == 1:
        step = max(1, (256 << 10) // itemsize)
        for start in range(0, array.shape[0], step):
            digest.update(memoryview(np.ascontiguousarray(array[start : start + step])).cast("B"))
    else:
        row_bytes = max(itemsize * (array.size // max(array.shape[0], 1)), 1)
        step = max(1, (256 << 10) // row_bytes)
        for start in range(0, array.shape[0], step):
            digest.update(memoryview(np.ascontiguousarray(array[start : start + step])).cast("B"))


def _group_digest(item: tuple[int, Any]) -> bytes:
    """Content digest of one eligible group matrix's current underlying buffers."""
    from superglm.group_matrix import (
        CategoricalGroupMatrix,
        SparseGroupMatrix,
        SparseSSPGroupMatrix,
        SupportCompressedSSPGroupMatrix,
    )

    index, gm = item
    digest = hashlib.sha256()
    kind = type(gm)
    digest.update(f"{index}:{kind.__name__}:{gm.shape}".encode())
    if kind is SparseSSPGroupMatrix:
        digest.update(f":{gm.B.format}:{gm.B.shape}".encode())
        _hash_array(digest, b"Bd", gm.B.data)
        _hash_array(digest, b"Bi", gm.B.indices)
        _hash_array(digest, b"Bp", gm.B.indptr)
        _hash_array(digest, b"R", gm.R_inv)
    elif kind is SupportCompressedSSPGroupMatrix:
        digest.update(f":{gm.n_bins}".encode())
        _hash_array(digest, b"Bu", gm.B_unique)
        _hash_array(digest, b"R", gm.R_inv)
        _hash_array(digest, b"idx", gm.bin_idx)
    elif kind is CategoricalGroupMatrix:
        digest.update(f":{gm.n_levels}".encode())
        _hash_array(digest, b"c", gm.codes)
    elif kind is SparseGroupMatrix:
        digest.update(f":{gm.M.format}:{gm.M.shape}".encode())
        _hash_array(digest, b"Md", gm.M.data)
        _hash_array(digest, b"Mi", gm.M.indices)
        _hash_array(digest, b"Mp", gm.M.indptr)
    else:  # pragma: no cover - guarded by _eligible_active_groups
        raise TypeError(f"unsupported group matrix type {kind.__name__}")
    return digest.digest()


def _design_raw_digest(active: list[tuple[int, Any]], n: int, p: int) -> bytes:
    """Content digest over ``(n, p)`` and every active group's live buffers."""
    parts = (
        pooled_for(_group_digest, active, 256 << 10)
        if len(active) > 1
        else [_group_digest(active[0])]
    )
    master = hashlib.sha256(f"{n}:{p}:{len(active)}:".encode())
    for part in parts:
        master.update(part)
    return master.digest()


def _eligible_active_groups(
    dm, *, min_groups: int = _MIN_RAW_GEMM_GROUPS, min_width: int = _MIN_RAW_GEMM_WIDTH
) -> list[tuple[int, Any]] | None:
    """Return ``[(offset, gm), ...]`` for eligible lossless designs, else ``None``."""
    from superglm.group_matrix import (
        CategoricalGroupMatrix,
        SparseGroupMatrix,
        SparseSSPGroupMatrix,
        SupportCompressedSSPGroupMatrix,
    )

    n, p = dm.shape
    if n <= 0 or p <= 0 or p < min_width:
        return None
    active: list[tuple[int, Any]] = []
    has_ssp = False
    offset = 0
    for gm in dm.group_matrices:
        if gm.shape[0] != n:
            return None
        width = int(gm.shape[1])
        if width == 0:
            continue
        kind = type(gm)
        if kind is SparseSSPGroupMatrix:
            if (
                not sp.issparse(gm.B)
                or gm.B.format not in ("csr", "csc")
                or gm.R_inv.ndim != 2
                or gm.B.shape != (n, gm.R_inv.shape[0])
                or width != gm.R_inv.shape[1]
                or gm.B.data.dtype != np.float64
                or gm.R_inv.dtype != np.float64
            ):
                return None
            has_ssp = True
        elif kind is SupportCompressedSSPGroupMatrix:
            if (
                gm.B_unique.ndim != 2
                or gm.R_inv.ndim != 2
                or gm.B_unique.shape[1] != gm.R_inv.shape[0]
                or width != gm.R_inv.shape[1]
                or gm.B_unique.dtype != np.float64
                or gm.R_inv.dtype != np.float64
                or gm.bin_idx is None
                or gm.bin_idx.ndim != 1
                or len(gm.bin_idx) != n
                or gm.bin_idx.dtype.kind not in "iu"
                or gm.n_bins != gm.B_unique.shape[0]
                or gm.n_bins <= 0
            ):
                return None
            has_ssp = True
        elif kind is CategoricalGroupMatrix:
            if (
                gm.codes.ndim != 1
                or len(gm.codes) != n
                or gm.codes.dtype.kind not in "iu"
                or width != gm.n_levels
            ):
                return None
        elif kind is SparseGroupMatrix:
            if (
                not sp.issparse(gm.M)
                or gm.M.format not in ("csr", "csc")
                or gm.M.shape != (n, width)
                or gm.M.data.dtype != np.float64
            ):
                return None
        else:
            return None
        active.append((offset, gm))
        offset += width
    if offset != p or not has_ssp or len(active) < min_groups:
        return None
    return active


def _group_construct_bytes(gm, n: int) -> int:
    """Peak temporary bytes allocated while materializing one group into ``X``."""
    from superglm.group_matrix import (
        CategoricalGroupMatrix,
        SupportCompressedSSPGroupMatrix,
    )

    kind = type(gm)
    width = int(gm.shape[1])
    if kind is SupportCompressedSSPGroupMatrix:
        # B_unique @ R_inv plus the gathered (n, width) slice written into X.
        return 8 * (int(gm.n_bins) + n) * width
    if kind is CategoricalGroupMatrix:
        # mask (n bytes) + flatnonzero(mask) (8*n bytes) + codes[mask] (8*n bytes).
        return 17 * n
    return 8 * n * width


def _materialize_raw_matrix(active: list[tuple[int, Any]], n: int, p: int) -> NDArray | None:
    """Materialize the exact raw ``(n, p)`` float64 matrix if every factor stays in range."""
    from superglm.group_matrix import (
        CategoricalGroupMatrix,
        SparseGroupMatrix,
        SparseSSPGroupMatrix,
        SupportCompressedSSPGroupMatrix,
    )

    for _, gm in active:
        kind = type(gm)
        if kind is SparseSSPGroupMatrix:
            if _ssp_gram_needs_exact(gm.B.data, gm.R_inv):
                return None
        elif kind is SupportCompressedSSPGroupMatrix:
            if int(gm.bin_idx.min()) < 0 or int(gm.bin_idx.max()) >= gm.n_bins:
                return None
            if _ssp_gram_needs_exact(gm.B_unique, gm.R_inv):
                return None
        elif kind is CategoricalGroupMatrix:
            if int(gm.codes.min()) < 0 or int(gm.codes.max()) > gm.n_levels:
                return None
        elif kind is SparseGroupMatrix:
            if _ssp_gram_needs_exact(gm.M.data):
                return None

    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            X = np.empty((n, p), dtype=np.float64)
            for offset, gm in active:
                width = int(gm.shape[1])
                stop = offset + width
                kind = type(gm)
                if kind is SparseSSPGroupMatrix:
                    X[:, offset:stop] = gm.B @ gm.R_inv
                elif kind is SupportCompressedSSPGroupMatrix:
                    support = gm.B_unique @ gm.R_inv
                    X[:, offset:stop] = support[gm.bin_idx]
                    del support
                elif kind is CategoricalGroupMatrix:
                    block = X[:, offset:stop]
                    block.fill(0.0)
                    mask = gm.codes < gm.n_levels
                    block[np.flatnonzero(mask), gm.codes[mask]] = 1.0
                    del mask
                elif kind is SparseGroupMatrix:
                    X[:, offset:stop] = gm.M.toarray()
            if _ssp_gram_needs_exact(X):
                return None
    except FloatingPointError:
        return None
    X.setflags(write=False)
    return X


class _RawGemmCache:
    """Single-slot, fit-owned cache for one validated raw ``(n, p)`` design matrix."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._digest: bytes | None = None
        self._declined_digest: bytes | None = None
        self._shape: tuple[int, int] | None = None
        self._matrix: NDArray | None = None

    def retained_bytes(self) -> int:
        """Bytes currently retained by this single-slot cache."""
        matrix = self._matrix
        return 0 if matrix is None else int(matrix.nbytes)

    def clear(self) -> None:
        """Release any retained raw matrix immediately."""
        with self._lock:
            self._digest = None
            self._declined_digest = None
            self._shape = None
            self._matrix = None

    def get_or_build(
        self,
        dm,
        *,
        profile: dict | None = None,
        min_groups: int = _MIN_RAW_GEMM_GROUPS,
        min_width: int = _MIN_RAW_GEMM_WIDTH,
    ) -> NDArray | None:
        """Return the content-verified raw ``X`` for ``dm``, building into the single slot on miss."""
        active = _eligible_active_groups(dm, min_groups=min_groups, min_width=min_width)
        if active is None:
            return None
        n, p = dm.shape
        x_bytes = 8 * n * p
        if x_bytes > _MAX_RAW_GEMM_BYTES:
            return None
        gram_bytes = 8 * p * p
        chunk_rows = _raw_gemm_chunk_rows(n, p)
        panel_bytes = 8 * chunk_rows * p + 8 * chunk_rows
        construct_scratch = max(_group_construct_bytes(gm, n) for _, gm in active)
        other_retained = max(0, retained_bytes() - self.retained_bytes())
        # Serial minimum working set: retained X, output Gram, and the larger of
        # construction scratch vs one chunk panel + one partial Gram + partial vectors.
        serial_needed = (
            other_retained
            + x_bytes
            + gram_bytes
            + max(construct_scratch, panel_bytes + gram_bytes + 32 * p)
        )
        if serial_needed > resolve_max_memory():
            return None

        t0 = time.perf_counter()
        digest = _design_raw_digest(active, n, p)
        if profile is not None:
            profile["centered_raw_gemm_digest_s"] = profile.get(
                "centered_raw_gemm_digest_s", 0.0
            ) + (time.perf_counter() - t0)
        with self._lock:
            if self._matrix is not None and self._shape == (n, p) and self._digest == digest:
                return self._matrix
            if self._declined_digest == digest and self._shape == (n, p):
                return None
            # Release any previous design's raw matrix BEFORE allocating the new
            # one so peak retained memory stays bounded to a single copy.
            self._digest = None
            self._declined_digest = None
            self._shape = None
            self._matrix = None

        matrix = _materialize_raw_matrix(active, n, p)
        if matrix is None:
            with self._lock:
                self._declined_digest = digest
                self._shape = (n, p)
            return None
        with self._lock:
            self._digest = digest
            self._declined_digest = None
            self._shape = (n, p)
            self._matrix = matrix
        if profile is not None:
            profile["centered_raw_gemm_builds"] = profile.get("centered_raw_gemm_builds", 0) + 1
            profile["centered_raw_gemm_retained_bytes"] = max(
                profile.get("centered_raw_gemm_retained_bytes", 0),
                int(matrix.nbytes),
            )
        return matrix


_RAW_GEMM_CACHE: ContextVar[_RawGemmCache | None] = ContextVar(
    "superglm_raw_gemm_cache", default=None
)


@contextmanager
def raw_gemm_cache_scope() -> Iterator[_RawGemmCache]:
    """Bind a fit-owned single-slot raw-GEMM cache, charging its bytes to ``_parallel._retained``."""
    existing = _RAW_GEMM_CACHE.get()
    if existing is not None:
        yield existing
        return
    from superglm import _parallel

    cache = _RawGemmCache()
    prev_retained = _parallel._retained.get()
    if prev_retained is None:
        retained_fn = cache.retained_bytes
    else:

        def retained_fn() -> int:
            return int(prev_retained()) + cache.retained_bytes()

    token = _RAW_GEMM_CACHE.set(cache)
    retained_token = _parallel._retained.set(retained_fn)
    try:
        yield cache
    finally:
        cache.clear()
        _parallel._retained.reset(retained_token)
        _RAW_GEMM_CACHE.reset(token)


def _weights_in_raw_gemm_range(W: NDArray, weighted_z: NDArray, n: int) -> bool:
    """Return whether ``W`` (nonnegative) and ``weighted_z`` stay in float64 GEMM range."""
    if (
        W.ndim != 1
        or W.shape[0] != n
        or W.dtype != np.float64
        or weighted_z.ndim != 1
        or weighted_z.shape[0] != n
        or weighted_z.dtype != np.float64
    ):
        return False
    if not bool(np.all(W >= 0.0)):
        return False
    return not _ssp_gram_needs_exact(W, weighted_z)


def _compute_raw_gemm_moments(
    X: NDArray, W: NDArray, weighted_z: NDArray
) -> tuple[NDArray, NDArray, NDArray] | None:
    """Compute ``(X'WX, X'W, X'weighted_z)`` by fixed-chunk symmetric GEMM on nonnegative ``W``."""
    n, p = X.shape
    if not _weights_in_raw_gemm_range(W, weighted_z, n):
        return None

    unit_weights = bool(np.all(W == 1.0))
    chunk_rows = _raw_gemm_chunk_rows(n, p)
    starts = list(range(0, n, chunk_rows))
    gram_bytes = 8 * p * p
    panel_bytes = 0 if unit_weights else (8 * chunk_rows * p + 8 * chunk_rows)
    per_worker_bytes = panel_bytes + gram_bytes + 16 * p

    def _chunk(start: int) -> tuple[NDArray, NDArray, NDArray]:
        stop = min(start + chunk_rows, n)
        Xc = X[start:stop]
        wc = W[start:stop]
        wzc = weighted_z[start:stop]
        xtw_c = np.dot(Xc.T, wc)
        rhs_c = np.dot(Xc.T, wzc)
        if unit_weights:
            gram_c = np.dot(Xc.T, Xc)
        else:
            # Canonicalize signed -0.0 to +0.0 before taking square roots.
            sqrt_w = np.sqrt(np.where(wc > 0.0, wc, 0.0))
            panel = Xc * sqrt_w[:, None]
            gram_c = np.dot(panel.T, panel)
        return gram_c, xtw_c, rhs_c

    # Account for retained X (even if caller passed a private cache outside the
    # scope), final output Gram + vectors, and live chunk partials/panels.
    base_held = max(retained_bytes(), int(X.nbytes)) + gram_bytes + 16 * p
    all_partials_bytes = len(starts) * (gram_bytes + 16 * p)
    budget = resolve_max_memory()
    max_pooled_workers = min(resolve_n_jobs(), section_threads(), len(starts))
    if max_pooled_workers > 1 and base_held + all_partials_bytes + 2 * panel_bytes <= budget:
        by_mem = (
            (budget - base_held - all_partials_bytes) // max(panel_bytes, 1)
            if panel_bytes
            else max_pooled_workers
        )
        allowed_workers = min(max_pooled_workers, max(1, int(by_mem)))
    else:
        allowed_workers = 1

    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            gram = np.zeros((p, p), dtype=np.float64)
            xtw = np.zeros(p, dtype=np.float64)
            rhs = np.zeros(p, dtype=np.float64)
            if allowed_workers > 1:
                parts = pooled_for(
                    _chunk,
                    starts,
                    per_worker_bytes,
                    max_workers=allowed_workers,
                    long_items=True,
                )
                for idx in range(len(parts)):
                    gram_c, xtw_c, rhs_c = parts[idx]
                    parts[idx] = None  # type: ignore[call-overload]
                    gram += gram_c
                    xtw += xtw_c
                    rhs += rhs_c
                    del gram_c, xtw_c, rhs_c
                del parts
            else:
                with pooled_blas_threads():
                    for start in starts:
                        gram_c, xtw_c, rhs_c = _chunk(start)
                        gram += gram_c
                        xtw += xtw_c
                        rhs += rhs_c
                        del gram_c, xtw_c, rhs_c
            # Exact symmetry from the lower triangle in place (no extra (p, p) copies).
            for i in range(1, p):
                gram[:i, i] = gram[i, :i]
    except FloatingPointError:
        return None

    if not (np.all(np.isfinite(gram)) and np.all(np.isfinite(xtw)) and np.all(np.isfinite(rhs))):
        return None
    return gram, xtw, rhs


def try_raw_gemm_moments(
    *,
    dm,
    W: NDArray,
    weighted_z: NDArray,
    profile: dict | None = None,
    cache: _RawGemmCache | None = None,
    min_groups: int = _MIN_RAW_GEMM_GROUPS,
    min_width: int = _MIN_RAW_GEMM_WIDTH,
) -> tuple[NDArray, NDArray, NDArray] | None:
    """Return raw ``(gram, xtw, raw_rhs)`` from the fit-owned bounded raw GEMM cache, else ``None``."""
    active_cache = _RAW_GEMM_CACHE.get() if cache is None else cache
    if active_cache is None or not _weights_in_raw_gemm_range(W, weighted_z, dm.n):
        return None
    X = active_cache.get_or_build(dm, profile=profile, min_groups=min_groups, min_width=min_width)
    if X is None:
        return None
    result = _compute_raw_gemm_moments(X, W, weighted_z)
    if result is not None and profile is not None:
        profile["centered_raw_gemm_hits"] = profile.get("centered_raw_gemm_hits", 0) + 1
    return result
