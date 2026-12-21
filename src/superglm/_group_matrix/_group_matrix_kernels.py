"""Private numba kernels shared by group-matrix helpers.

The kernels a Gram block can reach (``_POOLED_BLOCK_KERNELS``) and those that
write a TSQR leaf's rows on its worker (``_POOLED_LEAF_KERNELS``) — along with
all other ``@njit`` kernels here — are compiled ``nogil=True`` with no
``prange``, writing only arrays they allocate or scratch their caller owns,
never shared between workers.

The histogram passes of a discrete Gram (``_disc_disc_2d_hist``,
``_fused_bincount_2``, ``_pattern_support_summaries``) read each code as
unsigned: their codes lie in ``[0, size)``, so this addresses the same cell and
skips numba's negative-index wrap in the row loop.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import repeat
from math import frexp
from operator import add, mul

import numpy as np
import numpy.random
from numba import njit, types  # type: ignore[import-untyped]
from numpy.typing import NDArray

from superglm._numba_compile import compile_closed


def _native(values: np.ndarray) -> np.ndarray:
    """``values`` as the read-only C-contiguous array a kernel compiles one signature for.

    A view of C-contiguous input, a C copy of anything else; the kernels read each
    value as it is, so the copy gives the same bits.  Callers convert at the kernel
    call alone, never where a BLAS product reads the operand.
    """
    view = np.ascontiguousarray(values).view()
    view.flags.writeable = False
    return view


@njit(cache=True, nogil=True)
def _uninitialised(size):  # pragma: no cover - compiled
    return np.empty(size)


@njit(cache=True, nogil=True)
def _tensor_operand_in_reassociation_range(values):
    """Check the exponent interval without allocating absolute-value/mask arrays."""
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            if value != 0.0 and not 2.0**-128 <= abs(value) <= 2.0**128:
                return False
    return True


@njit(cache=True, nogil=True)
def _float64_operand_exponent_bounds(values):
    """Scan IEEE binary64 magnitudes with integer extrema and no array scratch."""
    bits = values.view(np.uint64)
    if values.flags.f_contiguous and not values.flags.c_contiguous:
        bits = bits.T
    smallest = np.uint64(0x7FF0000000000000)
    largest = np.uint64(0)
    for row in range(bits.shape[0]):
        for col in range(bits.shape[1]):
            # Positive binary64 encodings sort by magnitude, including
            # subnormals. Exclude both signed zeros from the minimum.
            magnitude = bits[row, col] & np.uint64(0x7FFFFFFFFFFFFFFF)
            smallest = min(smallest, magnitude if magnitude else np.uint64(0x7FF0000000000000))
            largest = max(largest, magnitude)
    # Every infinity and NaN encoding sorts at or above positive infinity.
    if largest >= np.uint64(0x7FF0000000000000):
        return -1024, 1024
    if largest == 0:
        return 0, 0
    return (
        frexp(np.uint64(smallest).view(np.float64))[1] - 1,
        frexp(np.uint64(largest).view(np.float64))[1],
    )


# The range scans serve every operand form through one read-only 'A' signature:
# closed to it (``compile_closed``), numba hands a C, Fortran or strided array
# to it as it is, so a scan copies nothing and allocates nothing.
_SCAN_OPERAND = types.Array(types.float64, 2, "A", readonly=True)
_SCANS = (
    (_tensor_operand_in_reassociation_range, (_SCAN_OPERAND,)),
    (_float64_operand_exponent_bounds, (_SCAN_OPERAND,)),
)


def _scan_form(values: np.ndarray) -> np.ndarray:
    """``values`` for a range scan: closes both scans to their one signature first.

    A float64 operand is returned as it is; any other real dtype is promoted to
    float64, which is exact for floats of at most 64 bits and keeps an integer's
    magnitude on its side of [2**-128, 2**128], so the range decision is unchanged.
    """
    compile_closed(*_SCANS)
    return values if values.dtype == np.float64 else values.astype(np.float64)


@njit(cache=True, nogil=True)
def _operand_exponent_bounds(values):
    """Enclose nonzero magnitudes by powers of two, without array scratch.

    The generic scan, for operands that are not float64. A float64 operand
    goes to ``_float64_operand_exponent_bounds`` at the Python boundary
    (``_group_matrix_algebra._operand_exponent_bounds``): that scan is closed to
    one float64 signature, so a call to it here would not type for any other
    dtype.
    """
    smallest, largest = np.inf, 0.0
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = abs(values[row, col])
            if not np.isfinite(value):
                return -1024, 1024
            if value:
                smallest = min(smallest, value)
                largest = max(largest, value)
    if largest == 0:
        return 0, 0
    return frexp(smallest)[1] - 1, frexp(largest)[1]


def _ssp_gram_needs_exact(*operands) -> bool:
    """Select exceptional binary64 arithmetic before raw moments lose range.

    The Gram sandwich has five input factors and at most four reductions,
    including bin aggregation. With operands in [2**-128, 2**128] and 63-bit
    addressable reductions, non-cancelling magnitudes stay below 2**892 and
    individual products stay above the underflow range. This selects
    arithmetic, not rank. Complex and wider dtypes keep their NumPy route.
    """
    arrays = [np.asarray(operand) for operand in operands]
    if any(array.dtype.kind not in "bifu" or array.dtype.itemsize > 8 for array in arrays):
        return False
    for array in arrays:
        # The scan reads float64 (its one signature).  Promotion is exact for floats
        # and keeps an integer on its side of the scanned range (``_scan_form``); it
        # affects only classification, and the native moment path keeps its operands.
        if array.dtype != np.float64:
            array = array.astype(np.float64)
        values = array if array.ndim == 2 else array.reshape(-1, 1)
        if not _tensor_operand_in_reassociation_range(_scan_form(values)):
            return True
    return False


# Every bin sum below adds 53-bit significands split into a signed high part
# |h| <= 2**27 (floor division) and a low part below 2**26 (``_exact_bin_sums``);
# fewer than 2**36 such terms sum within 2**63 - 2**27, inside int64.
_EXACT_SPLIT_BITS = 26
_EXACT_MAX_TERMS = 1 << 36
#: Trailing-zero classes of the exact bin masses (``_exact_gram_moments``).
_EXACT_CLASS_BITS = 64


def _dyadic_parts(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(m, e)`` with ``values == m * 2**e`` exactly, ``|m| < 2**53``, for finite float64.

    ``frexp`` returns ``f`` in ``[0.5, 1)`` and ``2**53 f`` is an integer
    below ``2**53`` (subnormals included), so both conversions are exact.
    """
    fraction, exponent = np.frexp(values)
    return np.ldexp(fraction, 53).astype(np.int64), exponent.astype(np.int64) - 53


def _exact_integers(values: np.ndarray, scale: int) -> np.ndarray:
    """Python integers ``values * 2**-scale`` (an object array), exact for every finite entry.

    ``scale`` is at most every nonzero entry's ``frexp`` exponent minus 53
    (``binary_scale`` in ``_exact_ssp_moments``), so every shift is a left shift.
    """
    mantissa, exponent = _dyadic_parts(values)
    # A zero's exponent says nothing about the scale: give it no shift.
    shift = np.where(mantissa != 0, exponent - scale, 0)
    return mantissa.astype(object) << shift.astype(object)


def _exact_bin_sums(values: np.ndarray, bins: np.ndarray, n_bins: int, scale: int) -> np.ndarray:
    """Exact ``sum(values[bins == b]) * 2**-scale`` for every bin, as Python integers.

    One accumulator per (bin, binary exponent), as in Malcolm's summation (CACM
    14(11), 1971) and Neal's superaccumulators (arXiv 1505.05571): rows sharing an
    exponent add their significands as fixed-width integers.  Each significand
    ``m = h 2**26 + l`` splits into ``|h| <= 2**27`` and ``0 <= l < 2**26``, and
    fewer than ``2**36`` of either sum within int64 in any order.  Only per-group
    totals become Python integers, shifted to the common scale and added per bin.
    """
    if values.size >= _EXACT_MAX_TERMS:  # pragma: no cover - beyond addressable memory
        raise ValueError("exact SSP bin sums take fewer than 2**36 rows")
    out = np.zeros(n_bins, dtype=object)
    mantissa, exponent = _dyadic_parts(values)
    nonzero = mantissa != 0
    if not np.any(nonzero):
        return out
    mantissa, exponent = mantissa[nonzero], exponent[nonzero]
    bins = np.asarray(bins, dtype=np.int64)[nonzero]
    lowest = int(exponent.min())
    span = int(exponent.max()) - lowest + 1
    key = bins * span + (exponent - lowest)
    order = np.argsort(key)
    key = key[order]
    mantissa = mantissa[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    high = np.add.reduceat(mantissa >> _EXACT_SPLIT_BITS, starts)
    low = np.add.reduceat(mantissa & ((1 << _EXACT_SPLIT_BITS) - 1), starts)
    group = key[starts]
    group_bins = group // span
    shift = (group % span + lowest - scale).astype(object)
    totals = ((high.astype(object) << _EXACT_SPLIT_BITS) + low.astype(object)) << shift
    first = np.flatnonzero(np.r_[True, group_bins[1:] != group_bins[:-1]])
    out[group_bins[first]] = np.add.reduceat(totals, first)
    return out


def _exact_gram_moments(indptr, columns, entries, masses, rhs_masses, width):
    """Exact ``B'MB``, ``B'm`` and ``B'r`` of a CSR row set, as lists of Python integers.

    ``entries`` are the rows' stored values as exact integers.  Duplicate columns
    within a row are summed exactly first.  Each row adds ``m b_i b_j`` to the upper
    triangle in place; a row with contiguous columns does so a slice at a time
    through ``map`` so the per-pair work runs in C.
    """
    # Masses share the weights' scale, so each row adds into the accumulator of its
    # trailing-zero class at that class's shift, keeping products narrow; the
    # classes are shifted back and summed once.
    grams: dict[int, list[list[int]]] = {}
    xtws: dict[int, list[int]] = {}
    xtw = [0] * width
    xtr = [0] * width
    pointers = indptr.tolist()
    all_columns = columns.tolist()
    all_entries = entries.tolist()
    rhs = None if rhs_masses is None else rhs_masses.tolist()
    for row, mass in enumerate(masses.tolist()):
        lo, hi = pointers[row], pointers[row + 1]
        cols, vals = all_columns[lo:hi], all_entries[lo:hi]
        if len(set(cols)) != len(cols) or cols != sorted(cols):
            summed: dict[int, int] = {}
            for column, value in zip(cols, vals, strict=True):
                summed[column] = summed.get(column, 0) + value
            cols = sorted(summed)
            vals = [summed[column] for column in cols]
        if rhs is not None and rhs[row]:
            for column, value in zip(cols, vals, strict=True):
                xtr[column] += rhs[row] * value
        if not mass or not cols:
            continue
        shift = ((mass & -mass).bit_length() - 1) // _EXACT_CLASS_BITS * _EXACT_CLASS_BITS
        if shift not in grams:
            grams[shift] = [[0] * width for _ in range(width)]
            xtws[shift] = [0] * width
        gram, class_xtw = grams[shift], xtws[shift]
        mass >>= shift
        weighted = [mass * value for value in vals]
        for column, value in zip(cols, weighted, strict=True):
            class_xtw[column] += value
        if cols[-1] - cols[0] + 1 == len(cols):
            for offset, value in enumerate(weighted):
                i = cols[0] + offset
                stop = cols[0] + len(cols)
                target = gram[i]
                target[i:stop] = map(add, target[i:stop], map(mul, repeat(value), vals[offset:]))
        else:
            for offset, (i, value) in enumerate(zip(cols, weighted, strict=True)):
                target = gram[i]
                for j, other in zip(cols[offset:], vals[offset:], strict=True):
                    target[j] += value * other
    gram = [[0] * width for _ in range(width)]
    for shift, partial in grams.items():
        for i in range(width):
            row = gram[i]
            row[i:] = map(add, row[i:], (value << shift for value in partial[i][i:]))
        xtw = [total + (value << shift) for total, value in zip(xtw, xtws[shift], strict=True)]
    for i in range(width):
        for j in range(i):
            gram[i][j] = gram[j][i]
    return gram, xtw, xtr


def _exact_congruence(gram, xtw, xtr, coefficients):
    """``C' G C``, ``C' x`` and ``C' r`` in Python integers, visiting only nonzero ``C`` entries.

    A transform with few nonzeros per column (a permutation-like ``R``)
    costs ``(k + width)`` times its nonzeros instead of a dense triple product.
    """
    k, width = coefficients.shape
    table = coefficients.tolist()
    support = [[(m, table[m][c]) for m in range(k) if table[m][c]] for c in range(width)]
    gram_c = [
        [sum(row[m] * value for m, value in support[c]) for c in range(width)] for row in gram
    ]
    out = [[0] * width for _ in range(width)]
    for left in range(width):
        for right in range(left, width):
            out[left][right] = out[right][left] = sum(
                value * gram_c[m][right] for m, value in support[left]
            )
    return (
        out,
        [sum(value * xtw[m] for m, value in support[c]) for c in range(width)],
        [sum(value * xtr[m] for m, value in support[c]) for c in range(width)],
    )


def _exact_projects_first(row_counts, columns, transform) -> bool:
    """Whether forming each row's ``b R`` first costs fewer integer products than ``R'(B'MB)R``.

    Raw Gram: ``sum(nnz_r**2) / 2`` pair products, then the congruence's
    ``(k + width / 2) nnz(R)``. Projected: each stored entry times its row
    of ``R`` (``sum`` of ``nnz(R[i])``), then at most ``width**2 / 2`` pairs
    per row. Both give the same exact integers; this chooses by work only.
    """
    k, width = transform.shape
    nonzero = transform != 0
    row_nonzeros = nonzero.sum(axis=1).astype(np.float64)
    counts = np.asarray(row_counts, dtype=np.float64)
    raw = 0.5 * float(counts @ counts) + (k + 0.5 * width) * float(row_nonzeros.sum())
    rows = np.repeat(np.arange(counts.size), np.asarray(row_counts, dtype=np.int64))
    per_row = np.bincount(rows, weights=row_nonzeros[columns], minlength=counts.size)
    projected = float(per_row.sum()) + 0.5 * float(np.sum(np.minimum(per_row, width) ** 2))
    return projected < raw


def _exact_projected_rows(indptr, columns, entries, coefficients):
    """Each CSR row's exact ``b R`` as a CSR row of Python integers (zeros dropped)."""
    k, width = coefficients.shape
    table = coefficients.tolist()
    support = [[(c, value) for c, value in enumerate(row) if value] for row in table]
    pointers = indptr.tolist()
    all_columns = columns.tolist()
    all_entries = entries.tolist()
    out_pointers, out_columns, out_entries = [0], [], []
    for row in range(len(pointers) - 1):
        effective = [0] * width
        for i, value in zip(
            all_columns[pointers[row] : pointers[row + 1]],
            all_entries[pointers[row] : pointers[row + 1]],
            strict=True,
        ):
            for c, coefficient in support[i]:
                effective[c] += value * coefficient
        for c, value in enumerate(effective):
            if value:
                out_columns.append(c)
                out_entries.append(value)
        out_pointers.append(len(out_columns))
    entries_out = np.empty(len(out_entries), dtype=object)
    entries_out[:] = out_entries
    return (
        np.asarray(out_pointers, dtype=np.int64),
        np.asarray(out_columns, dtype=np.int64),
        entries_out,
    )


def _exact_ssp_moments(basis, transform, weights, weighted_rhs=None, *, bin_indices=None):
    """Round the requested source-factor moments once on exceptional inputs.

    Accumulates ``X' W X = R'(B' M B)R`` and optional ``X' W = R'(B' m)`` / ``X' Wz`` (``M`` the
    bin or row masses) as exact dot products rounded once (Kulisch's long accumulator), so no
    raw Gram, reciprocal basis or bin mass overflows; the target is the represented product
    ``B R`` before rounding. A shared binary scale per operand makes every inner operation an
    integer one, and only final outputs use Fraction rounding. Error-free transformations
    (Ogita, Rump & Oishi 2005) need products clear of underflow, the range that sends operands
    here. No rank or regularization decision is made here; ordinary operands never use it.
    """
    weights = np.asarray(weights)
    if bin_indices is None:
        n_observations = basis.shape[0]
    else:
        bin_indices = np.asarray(bin_indices)
        if (
            bin_indices.ndim != 1
            or bin_indices.dtype.kind not in "iu"
            or np.any(bin_indices < 0)
            or np.any(bin_indices >= basis.shape[0])
        ):
            raise ValueError("SSP bins must be one-dimensional support-row indices.")
        n_observations = bin_indices.size
    if weights.shape != (n_observations,):
        raise ValueError("SSP moments require one weight per observation.")
    if weighted_rhs is not None:
        weighted_rhs = np.asarray(weighted_rhs)
        if weighted_rhs.shape != weights.shape:
            raise ValueError("SSP moments require one weighted RHS per observation.")

    def binary_scale(values):
        values = np.asarray(values, dtype=np.float64)
        _, exponents = np.frexp(values)
        # A binary64 value with frexp exponent e is an integer times 2**(e-53).
        # Including nonfinite values in this scan is harmless: conversion
        # below validates all weights/transforms, but only active basis rows.
        return int(np.min(exponents, where=values != 0, initial=1024)) - 53

    def finite(values):
        values = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise np.linalg.LinAlgError("SSP moments require finite source factors.")
        return values

    def rounded(value, scale):
        return float(value << scale) if scale >= 0 else float(Fraction(value, 1 << -scale))

    sparse = getattr(basis, "format", None) == "csr"
    basis_scale = binary_scale(basis.data if sparse else basis)
    transform_scale = binary_scale(transform)
    weight_scale = binary_scale(weights)
    rhs_scale = 0 if weighted_rhs is None else binary_scale(weighted_rhs)
    transform = finite(transform)
    weights = finite(weights)
    if weighted_rhs is not None:
        weighted_rhs = finite(weighted_rhs)
    coefficients = _exact_integers(transform, transform_scale)
    width = transform.shape[1]
    n_rows = basis.shape[0]
    bins = np.arange(n_rows) if bin_indices is None else bin_indices
    masses = _exact_bin_sums(weights, bins, n_rows, weight_scale)
    rhs_masses = (
        None if weighted_rhs is None else _exact_bin_sums(weighted_rhs, bins, n_rows, rhs_scale)
    )
    active = masses != 0
    if rhs_masses is not None:
        active |= rhs_masses != 0
    active_rows = np.flatnonzero(active)

    # The active rows' stored nonzeros, row by row. Sparse duplicates stay
    # separate entries: densifying or canonicalizing first can lose their
    # exact sum. Inactive rows are neither converted nor validated.
    if sparse:
        counts = np.diff(basis.indptr)
        owner = np.repeat(np.arange(n_rows), counts)
        data = np.asarray(basis.data, dtype=np.float64)
        keep = active[owner] & (data != 0)
        columns = np.asarray(basis.indices)[keep]
        values = data[keep]
        row_counts = np.bincount(owner[keep], minlength=n_rows)[active_rows]
    else:
        dense = np.asarray(basis, dtype=np.float64)[active_rows]
        local_rows, columns = np.nonzero(dense)
        values = dense[local_rows, columns]
        row_counts = np.bincount(local_rows, minlength=active_rows.size)
    indptr = np.concatenate(([0], np.cumsum(row_counts))).astype(np.int64)
    entries = _exact_integers(finite(values), basis_scale)
    columns = np.asarray(columns, dtype=np.int64)
    active_masses = masses[active_rows]
    active_rhs = None if rhs_masses is None else rhs_masses[active_rows]
    if _exact_projects_first(row_counts, columns, transform):
        # A narrow transform (a decomposed tensor's bilinear subgroup, R
        # k x 1): forming each row's B R first keeps the Gram r x r, as the
        # row-at-a-time version did, instead of a k x k raw Gram per class.
        indptr, columns, entries = _exact_projected_rows(indptr, columns, entries, coefficients)
        gram, xtw, xtrhs = _exact_gram_moments(
            indptr, columns, entries, active_masses, active_rhs, width
        )
    else:
        raw_gram, raw_xtw, raw_xtr = _exact_gram_moments(
            indptr, columns, entries, active_masses, active_rhs, coefficients.shape[0]
        )
        gram, xtw, xtrhs = _exact_congruence(raw_gram, raw_xtw, raw_xtr, coefficients)
    effective_scale = basis_scale + transform_scale
    try:
        rounded_gram = np.array(
            [[rounded(value, weight_scale + 2 * effective_scale) for value in row] for row in gram]
        ).reshape(width, width)
        rounded_xtw = (
            None
            if weighted_rhs is None
            else np.array([rounded(value, weight_scale + effective_scale) for value in xtw])
        )
        rounded_rhs = (
            None
            if weighted_rhs is None
            else np.array([rounded(value, rhs_scale + effective_scale) for value in xtrhs])
        )
    except OverflowError as error:
        raise np.linalg.LinAlgError("Requested SSP moment is not representable.") from error
    return rounded_gram, rounded_xtw, rounded_rhs


@njit(cache=True, nogil=True)
def _indexed_row_dot(left, right, left_idx, right_idx):
    """Row dot products gathered from two support tables, without row panels."""
    result = np.empty(len(left_idx), dtype=np.float64)
    for row in range(len(left_idx)):
        value = 0.0
        for col in range(left.shape[1]):
            value += left[left_idx[row], col] * right[right_idx[row], col]
        result[row] = value
    return result


@njit(cache=True, nogil=True)
def _csr_weighted_gram(data, indices, indptr, W, p, absolute_weights=False):
    """B.T @ diag(W) @ B exploiting CSR sparsity (symmetric accumulation)."""
    result = np.zeros((p, p))
    n = len(W)
    for i in range(n):
        w = W[i]
        if absolute_weights:
            w = abs(w)
        start = indptr[i]
        end = indptr[i + 1]
        for a in range(start, end):
            ja = indices[a]
            va = data[a] * w
            for b in range(a, end):
                jb = indices[b]
                prod = va * data[b]
                result[ja, jb] += prod
                if a != b:
                    result[jb, ja] += prod
    return result


@njit(cache=True, nogil=True)
def _csr_weighted_gram_channels(data, indices, indptr, W, start, width, p, absolute_weights):
    """``_csr_weighted_gram`` of ``W[:, start + c]`` in ``result[:, :, c]``.

    One row pass serves ``width`` channels. Each channel's entries receive
    the same products in the same row and pair order as the single kernel.
    """
    result = np.zeros((p, p, width))
    w = np.empty(width)
    va = np.empty(width)
    for i in range(W.shape[0]):
        for c in range(width):
            w[c] = abs(W[i, start + c]) if absolute_weights else W[i, start + c]
        end = indptr[i + 1]
        for a in range(indptr[i], end):
            data_a = data[a]
            for c in range(width):
                va[c] = data_a * w[c]
            for b in range(a, end):
                data_b = data[b]
                upper = result[indices[a], indices[b]]
                if a == b:
                    for c in range(width):
                        upper[c] += va[c] * data_b
                else:
                    lower = result[indices[b], indices[a]]
                    for c in range(width):
                        prod = va[c] * data_b
                        upper[c] += prod
                        lower[c] += prod
    return result


@njit(cache=True, nogil=True)
def _csr_weighted_cross(data, indices, indptr, other_data, other_indices, other_indptr, W, p, q):
    """B.T @ diag(W) @ C for two CSR blocks over shared rows, weighting B.

    Each entry adds fl(fl(W[i] * B[i, a]) * C[i, b]) over rows in ascending
    order, as SciPy's Gustavson product of the weighted transpose does.
    """
    result = np.zeros((p, q))
    for i in range(len(W)):
        w = W[i]
        for a in range(indptr[i], indptr[i + 1]):
            ja = indices[a]
            va = w * data[a]
            for b in range(other_indptr[i], other_indptr[i + 1]):
                result[ja, other_indices[b]] += va * other_data[b]
    return result


@njit(cache=True, nogil=True)
def _csr_weighted_cross_channels(
    data, indices, indptr, other_data, other_indices, other_indptr, W, start, width, p, q
):
    """``_csr_weighted_cross`` of ``W[:, start + c]`` in ``result[:, :, c]``."""
    result = np.zeros((p, q, width))
    va = np.empty(width)
    for i in range(W.shape[0]):
        w = W[i, start : start + width]
        for a in range(indptr[i], indptr[i + 1]):
            data_a = data[a]
            for c in range(width):
                va[c] = w[c] * data_a
            row = result[indices[a]]
            for b in range(other_indptr[i], other_indptr[i + 1]):
                cell = row[other_indices[b]]
                data_b = other_data[b]
                for c in range(width):
                    cell[c] += va[c] * data_b
    return result


def _csr_row_chunk(csr, start: int, stop: int, *, data=None):
    """CSR rows with shared entries and owned, rebased row pointers.

    SciPy's array constructor prunes small slices by copying their backing
    arrays, even with copy=False. Attach the buffers after constructing an
    empty CSR to preserve genuine views and the source index dtype. Weighted
    callers can supply their one owned value buffer without a second CSR.
    """
    lo, hi = int(csr.indptr[start]), int(csr.indptr[stop])
    result = csr.__class__((stop - start, csr.shape[1]), dtype=csr.dtype)
    result.data = csr.data[lo:hi] if data is None else data
    result.indices = csr.indices[lo:hi]
    result.indptr = csr.indptr[start : stop + 1] - lo
    return result


@njit(cache=True, nogil=True)
def _weighted_bincount_2d(bin_idx, W, M, n_bins):
    """Fused W-weighted multi-column bincount for dense M."""
    n = len(bin_idx)
    n_cols = M.shape[1]
    result = np.zeros((n_bins, n_cols))
    for i in range(n):
        b = bin_idx[i]
        w = W[i]
        for c in range(n_cols):
            result[b, c] += w * M[i, c]
    return result


@njit(cache=True, nogil=True)
def _rows_weighted_bincount_2d(rows, bin_idx, W, M, n_bins):
    """``_weighted_bincount_2d`` of the rows ``rows``: row ``rows[k]`` adds into ``bin_idx[k]``."""
    n_cols = M.shape[1]
    result = np.zeros((n_bins, n_cols))
    for k in range(len(rows)):
        r = rows[k]
        b = bin_idx[k]
        w = W[r]
        for c in range(n_cols):
            result[b, c] += w * M[r, c]
    return result


@njit(cache=True, nogil=True)
def _level_weighted_bincount_2d(codes, W, M, n_levels):
    """``_weighted_bincount_2d`` by category codes; a code outside ``[0, n_levels)`` adds nothing."""
    n_cols = M.shape[1]
    result = np.zeros((n_levels, n_cols))
    for i in range(len(codes)):
        code = codes[i]
        if 0 <= code < n_levels:
            w = W[i]
            for c in range(n_cols):
                result[code, c] += w * M[i, c]
    return result


@njit(cache=True, nogil=True)
def _support_weighted_bincount_2d(out, bin_idx, W, B_unique, support_idx, col_start):
    """Add ``W[i] * B_unique[support_idx[i], col_start + c]`` into ``out[bin_idx[i], c]``.

    ``_weighted_bincount_2d`` of the gathered support rows, accumulated in
    place: the same products added in the same row order, with neither the
    gathered rows nor a separate result allocated.
    """
    n_cols = out.shape[1]
    for i in range(len(bin_idx)):
        b = bin_idx[i]
        w = W[i]
        row = support_idx[i]
        for c in range(n_cols):
            out[b, c] += w * B_unique[row, col_start + c]


@njit(cache=True, nogil=True)
def _csr_weighted_bincount(data, indices, indptr, n_cols, bin_idx, W, n_bins):
    """Fused CSR-aware W-weighted bincount."""
    n = len(bin_idx)
    result = np.zeros((n_bins, n_cols))
    for row in range(n):
        b = bin_idx[row]
        w = W[row]
        for ptr in range(indptr[row], indptr[row + 1]):
            col = indices[ptr]
            result[b, col] += w * data[ptr]
    return result


@njit(cache=True, nogil=True)
def _csr_weighted_bincount_channels(
    data, indices, indptr, n_cols, bin_idx, W, start, width, n_bins
):
    """``_csr_weighted_bincount`` of ``W[:, start + c]`` in ``result[:, :, c]``."""
    result = np.zeros((n_bins, n_cols, width))
    for row in range(W.shape[0]):
        w = W[row, start : start + width]
        cells = result[bin_idx[row]]
        for ptr in range(indptr[row], indptr[row + 1]):
            cell = cells[indices[ptr]]
            value = data[ptr]
            for c in range(width):
                cell[c] += w[c] * value
    return result


@njit(cache=True, nogil=True)
def _sorted_intersection(a, b):  # pragma: no cover - compiled
    """``np.intersect1d(a, b, assume_unique=True, return_indices=True)`` by one merge.

    For strictly increasing ``a`` and ``b`` (a level's rows): the common
    entries in increasing order and their positions in each, the integers
    ``intersect1d`` returns, in ``O(len(a) + len(b))`` without its sort.
    ``ok`` is False, and nothing else is meaningful, when either input is not
    strictly increasing; the caller then takes ``intersect1d``.
    """
    n = min(a.shape[0], b.shape[0])
    common = np.empty(n, dtype=a.dtype)
    pos_a = np.empty(n, dtype=np.intp)
    pos_b = np.empty(n, dtype=np.intp)
    for t in range(1, a.shape[0]):
        if a[t] <= a[t - 1]:
            return common[:0], pos_a[:0], pos_b[:0], False
    for t in range(1, b.shape[0]):
        if b[t] <= b[t - 1]:
            return common[:0], pos_a[:0], pos_b[:0], False
    i = 0
    j = 0
    k = 0
    while i < a.shape[0] and j < b.shape[0]:
        if a[i] < b[j]:
            i += 1
        elif a[i] > b[j]:
            j += 1
        else:
            common[k] = a[i]
            pos_a[k] = i
            pos_b[k] = j
            k += 1
            i += 1
            j += 1
    return common[:k], pos_a[:k], pos_b[:k], True


@njit(cache=True, nogil=True)
def _level_disc_disc_hist(rows, idx1, idx2, W, n1, n2):  # pragma: no cover - compiled
    """One scalar weight per level row, in its original summation order."""
    result = np.zeros((n1, n2))
    for k in range(len(rows)):
        r = rows[k]
        result[idx1[r], idx2[r]] += W[r]
    return result


@njit(cache=True, nogil=True)
def _level_tensor_channels(rows, idx1, idx2, bin_cat, W, B2, n_bins1, n_cat):  # pragma: no cover
    """``H[c][idx1_r, bin_k] += W_r B2[idx2_r, c]`` over one level's rows ``r = rows[k]``.

    Every channel ``c`` of the tensor's second margin in one pass, in row
    order: each entry is the sum ``_disc_disc_2d_hist`` forms from the
    channel's weights ``W_r B2[idx2_r, c]`` (one rounding each), added in the
    same order, so it is that histogram bit for bit.
    """
    width = B2.shape[1]
    result = np.zeros((width, n_bins1, n_cat))
    for k in range(rows.shape[0]):
        r = rows[k]
        w = W[r]
        a = idx1[r]
        b = bin_cat[k]
        s = idx2[r]
        for c in range(width):
            result[c, a, b] += w * B2[s, c]
    return result


@njit(cache=True, nogil=True)
def _disc_disc_2d_hist(bin_idx_i, bin_idx_j, W, n_bins_i, n_bins_j):
    """Fused 2D histogram for disc-disc cross-gram; codes lie in ``[0, n_bins)``."""
    n = len(W)
    result = np.zeros((n_bins_i, n_bins_j))
    for obs in range(n):
        result[np.uint64(bin_idx_i[obs]), np.uint64(bin_idx_j[obs])] += W[obs]
    return result


@njit(cache=True, nogil=True)
def _disc_disc_2d_hist_add(out, bin_idx_i, bin_idx_j, W):
    """Add ``_disc_disc_2d_hist``'s sums into ``out``, in the same row order."""
    for obs in range(len(W)):
        out[np.uint64(bin_idx_i[obs]), np.uint64(bin_idx_j[obs])] += W[obs]


@njit(cache=True, nogil=True)
def _rows_disc_disc_2d_hist_add(out, rows, bin_idx_i, bin_idx_j, W):
    """Add the rows ``rows`` into ``out``: row ``rows[k]`` at ``(bin_idx_i[rows[k]], bin_idx_j[k])``."""
    for k in range(len(rows)):
        r = rows[k]
        out[np.uint64(bin_idx_i[r]), np.uint64(bin_idx_j[k])] += W[r]


@njit(cache=True, nogil=True)
def _weighted_hist_channels(idx_a, idx_b, W, start, width, n_a, n_b):
    """Weighted 2-D histograms of ``W[:, start + c]`` in ``result[:, :, c]``.

    One row pass serves ``width`` channels, each summing its weights over the rows
    with an index pair in ascending row order (the additions of
    ``_disc_disc_2d_hist``, ``_cat_weighted_bincount``, ``_cat_cat_weighted_crosstab``
    and ``np.bincount``).  Rows whose index reaches ``n_a`` or ``n_b`` are skipped
    as categorical sink codes.  ``idx_b=None`` compiles the one-index bincount.
    """
    result = np.zeros((n_a, n_b, width))
    for row in range(W.shape[0]):
        a = idx_a[row]
        if idx_b is None:
            b = 0
        else:
            b = idx_b[row]
        if a < n_a and b < n_b:
            cell = result[a, b]
            w = W[row, start : start + width]
            for c in range(width):
                cell[c] += w[c]
    return result


@njit(cache=True, nogil=True)
def _disc_disc_2d_hist_channels(bin_idx_i, bin_idx_j, chan_idx, W, chan_vals, n_bins_i, n_bins_j):
    """Fused multi-channel 2D histogram: tensor-main cross-grams and the dense
    stage of the tensor-tensor channel route."""
    n = len(W)
    n_channels = chan_vals.shape[1]
    result = np.zeros((n_bins_i * n_bins_j, n_channels))
    for obs in range(n):
        row = bin_idx_i[obs] * n_bins_j + bin_idx_j[obs]
        w = W[obs]
        c_src = chan_idx[obs]
        for c in range(n_channels):
            result[row, c] += w * chan_vals[c_src, c]
    return result


@njit(inline="always", nogil=True)
def _add_raw_row(acc, w, bin1, bin2, offsets1, values1, offsets2, values2, k2_raw):
    """Add ``w * kron(raw1[bin1], raw2[bin2])`` to one accumulator row, band by band."""
    origin = offsets1[bin1] * k2_raw + offsets2[bin2]
    # The row's width1 x width2 raw non-zeros: the algorithm is this nested loop.
    for a in range(values1.shape[1]):
        weighted = w * values1[bin1, a]
        base = origin + a * k2_raw
        for b in range(values2.shape[1]):
            acc[base + b] += weighted * values2[bin2, b]


@njit(cache=True, nogil=True)
def _gather_cell_order(order, bin1, bin2):
    """Permute a partner's channel bins into a grid's cell order.

    Two sequential passes so that the cell loop streams every input;
    gathering through ``order`` inside the cell loop costs as much as the
    dense kernel it replaces, the kernel being latency-bound on dependent
    random reads.  The weights take the same
    permutation once per grid tensor per build (``_BlockWeightCache``).
    """
    n = order.shape[0]
    bin1_sorted = np.empty(n, dtype=np.intp)
    bin2_sorted = np.empty(n, dtype=np.intp)
    for t in range(n):
        bin1_sorted[t] = bin1[order[t]]
    for t in range(n):
        bin2_sorted[t] = bin2[order[t]]
    return bin1_sorted, bin2_sorted


@njit(cache=True, nogil=True)
def _cell_hist_raw_kron(ptr, bin1, bin2, w, offsets1, values1, offsets2, values2, k2_raw, out):
    """Raw-band channel histogram over a cell-CSR: ``out[c] = sum over the rows
    ``t`` of cell ``c`` of ``w[t] * kron(raw1[bin1[t]], raw2[bin2[t]])``.

    ``bin1``, ``bin2`` and ``w`` are in cell order (``_gather_cell_order``), so
    every input streams, each cell sums into one L1-resident row, and ``out``
    is written once, sequentially.  Every row of ``out`` is written -- the
    empty cells with zeros -- so the caller passes scratch without zeroing it.
    """
    width = out.shape[1]
    acc = np.zeros(width)
    # Explicit loops for the zeroing and the copy: numba's slice assignment
    # makes the whole kernel more than twice as slow.
    for cell in range(ptr.shape[0] - 1):
        for column in range(width):
            acc[column] = 0.0
        for t in range(ptr[cell], ptr[cell + 1]):
            _add_raw_row(acc, w[t], bin1[t], bin2[t], offsets1, values1, offsets2, values2, k2_raw)
        for column in range(width):
            out[cell, column] = acc[column]


@njit(cache=True, nogil=True)
def _cell_csr_matches(ptr, order, idx1, idx2, n_bins1, n_bins2):
    """Validate live cell membership without retaining another index copy."""
    n = len(idx1)
    if len(idx2) != n or len(order) != n or len(ptr) != n_bins1 * n_bins2 + 1:
        return False
    if ptr[0] != 0 or ptr[-1] != n:
        return False
    for cell in range(len(ptr) - 1):
        if not 0 <= ptr[cell] <= ptr[cell + 1] <= n:
            return False
        previous = -1
        for position in range(ptr[cell], ptr[cell + 1]):
            row = order[position]
            if not previous < row < n or idx1[row] * n_bins2 + idx2[row] != cell:
                return False
            previous = row
    return True


@njit(cache=True, nogil=True)
def _cell_csr(idx1, idx2, n_bins1, n_bins2):
    """Stable counting sort of the rows by grid cell ``idx1 * n_bins2 + idx2``.

    Returns ``(ptr, order)``: ``order[ptr[c]:ptr[c + 1]]`` are the rows of cell
    ``c`` in ascending row order, so a sum over a cell runs in one fixed order
    whatever visits it.  O(n + cells), against O(n log n) for
    ``np.argsort(kind="stable")``.
    """
    n_cells = n_bins1 * n_bins2
    ptr = np.zeros(n_cells + 1, dtype=np.int64)
    for row in range(idx1.shape[0]):
        ptr[idx1[row] * n_bins2 + idx2[row] + 1] += 1
    for cell in range(n_cells):
        ptr[cell + 1] += ptr[cell]
    fill = ptr[:n_cells].copy()
    order = np.empty(idx1.shape[0], dtype=np.intp)
    for row in range(idx1.shape[0]):
        cell = idx1[row] * n_bins2 + idx2[row]
        order[fill[cell]] = row
        fill[cell] += 1
    return ptr, order


@njit(cache=True, nogil=True)
def _fused_bincount_2(bin_idx, W, Wz, n_bins):
    """Fused dual bincount: aggregate W and Wz by bin in one O(n) pass; codes lie in ``[0, n_bins)``."""
    n = len(bin_idx)
    W_agg = np.zeros(n_bins)
    Wz_agg = np.zeros(n_bins)
    for i in range(n):
        b = np.uint64(bin_idx[i])
        W_agg[b] += W[i]
        Wz_agg[b] += Wz[i]
    return W_agg, Wz_agg


@njit(cache=True, nogil=True)
def _factor_smooth_csr_matvec(data, indices, indptr, codes, raw_coefficients):
    """Apply a level-specific raw spline coefficient block to CSR rows."""
    result = np.zeros(len(codes))
    for row in range(len(codes)):
        level = codes[row]
        value = 0.0
        for ptr in range(indptr[row], indptr[row + 1]):
            value += data[ptr] * raw_coefficients[level, indices[ptr]]
        result[row] = value
    return result


@njit(cache=True, nogil=True)
def _factor_smooth_support_matvec(basis, bin_idx, codes, raw_coefficients):
    """Apply level-specific coefficients through a shared discrete support basis."""
    result = np.zeros(len(codes))
    width = basis.shape[1]
    for row in range(len(codes)):
        support_row = bin_idx[row]
        level = codes[row]
        value = 0.0
        for column in range(width):
            value += basis[support_row, column] * raw_coefficients[level, column]
        result[row] = value
    return result


@njit(cache=True, nogil=True)
def _factor_smooth_csr_rmatvec(data, indices, indptr, codes, values, n_levels, width):
    """Aggregate an observation vector into level-by-raw-basis coordinates."""
    result = np.zeros((n_levels, width))
    for row in range(len(codes)):
        level = codes[row]
        value = values[row]
        for ptr in range(indptr[row], indptr[row + 1]):
            result[level, indices[ptr]] += data[ptr] * value
    return result


@njit(cache=True, nogil=True)
def _factor_smooth_support_rmatvec(basis, bin_idx, codes, values, n_levels):
    """Aggregate an observation vector through a shared discrete support basis."""
    width = basis.shape[1]
    result = np.zeros((n_levels, width))
    for row in range(len(codes)):
        support_row = bin_idx[row]
        level = codes[row]
        value = values[row]
        for column in range(width):
            result[level, column] += basis[support_row, column] * value
    return result


@njit(cache=True, nogil=True)
def _factor_smooth_csr_sufficient_stats(
    data,
    indices,
    indptr,
    codes,
    weights,
    rhs,
    n_levels,
    width,
):
    """Fuse exact factor-smooth local Grams and two transpose products."""
    gram = np.zeros((n_levels, width, width))
    xtw = np.zeros((n_levels, width))
    xt_rhs = np.zeros((n_levels, width))
    for row in range(len(codes)):
        level = codes[row]
        weight = weights[row]
        rhs_value = rhs[row]
        start = indptr[row]
        end = indptr[row + 1]
        for left_ptr in range(start, end):
            left = indices[left_ptr]
            left_value = data[left_ptr]
            xtw[level, left] += left_value * weight
            xt_rhs[level, left] += left_value * rhs_value
            weighted_left = left_value * weight
            for right_ptr in range(left_ptr, end):
                right = indices[right_ptr]
                product = weighted_left * data[right_ptr]
                gram[level, left, right] += product
                if left != right:
                    gram[level, right, left] += product
    return gram, xtw, xt_rhs


@njit(cache=True, nogil=True)
def _factor_smooth_support_cell_aggregates(
    bin_idx,
    codes,
    weights,
    rhs,
    n_levels,
    n_bins,
):
    """Aggregate changing FactorSmooth values by level/support cell."""
    cell_weights = np.zeros((n_levels, n_bins))
    cell_rhs = np.zeros((n_levels, n_bins))
    for row in range(len(codes)):
        level = codes[row]
        support = bin_idx[row]
        cell_weights[level, support] += weights[row]
        cell_rhs[level, support] += rhs[row]
    return cell_weights, cell_rhs


@njit(cache=True, nogil=True)
def _factor_smooth_csr_dense_cross(
    data,
    indices,
    indptr,
    codes,
    weights,
    dense_small,
    n_levels,
    width,
):
    """Aggregate exact factor-smooth by dense-small weighted cross-products."""
    small_width = dense_small.shape[1]
    result = np.zeros((n_levels, width, small_width))
    for row in range(len(codes)):
        level = codes[row]
        weight = weights[row]
        for ptr in range(indptr[row], indptr[row + 1]):
            basis_column = indices[ptr]
            weighted_basis = weight * data[ptr]
            for small_column in range(small_width):
                result[level, basis_column, small_column] += (
                    weighted_basis * dense_small[row, small_column]
                )
    return result


@njit(cache=True, nogil=True)
def _factor_smooth_support_dense_cross(
    basis,
    bin_idx,
    codes,
    weights,
    dense_small,
    n_levels,
):
    """Aggregate discrete factor-smooth by dense-small weighted cross-products."""
    width = basis.shape[1]
    small_width = dense_small.shape[1]
    result = np.zeros((n_levels, width, small_width))
    for row in range(len(codes)):
        level = codes[row]
        support_row = bin_idx[row]
        weight = weights[row]
        for basis_column in range(width):
            weighted_basis = weight * basis[support_row, basis_column]
            for small_column in range(small_width):
                result[level, basis_column, small_column] += (
                    weighted_basis * dense_small[row, small_column]
                )
    return result


@njit(cache=True, nogil=True)
def _factor_smooth_support_dense_cell_aggregates(
    bin_idx,
    codes,
    weights,
    dense_small,
    n_levels,
    n_bins,
):
    """Aggregate weighted dense values once by level/support cell."""
    small_width = dense_small.shape[1]
    cells = np.zeros((n_levels, n_bins, small_width), dtype=np.float64)
    for row in range(len(codes)):
        level = codes[row]
        support = bin_idx[row]
        weight = weights[row]
        for small_column in range(small_width):
            cells[level, support, small_column] += weight * dense_small[row, small_column]
    return cells


@njit(cache=True, nogil=True)
def _dense_small_weighted_moments(X, W, Wz):
    """Fuse ``X'WX``, ``X'W``, and ``X'Wz`` for a narrow dense Schur block."""
    n, width = X.shape
    gram = np.zeros((width, width))
    xtw = np.zeros(width)
    xtwz = np.zeros(width)
    for row in range(n):
        weight = W[row]
        weighted_rhs = Wz[row]
        for left in range(width):
            value = X[row, left]
            xtw[left] += weight * value
            xtwz[left] += weighted_rhs * value
            weighted_value = weight * value
            for right in range(left, width):
                product = weighted_value * X[row, right]
                gram[left, right] += product
                if left != right:
                    gram[right, left] += product
    return gram, xtw, xtwz


@njit(cache=True, nogil=True)
def _fused_2d_bincount_2(idx1, idx2, W, Wz, n_bins1, n_bins2):
    """Fused dual 2D bincount for tensor gram_rmatvec."""
    n = len(idx1)
    W_grid = np.zeros((n_bins1, n_bins2))
    Wz_grid = np.zeros((n_bins1, n_bins2))
    for i in range(n):
        a = idx1[i]
        b = idx2[i]
        W_grid[a, b] += W[i]
        Wz_grid[a, b] += Wz[i]
    return W_grid, Wz_grid


@njit(cache=True, nogil=True)
def _pattern_support_summaries(
    row_patterns,
    unique_codes,
    W,
    Wz,
    marginal_offsets,
    pair_left,
    pair_right,
    pair_offsets,
    pair_right_sizes,
):
    """Aggregate all indexed-support marginals and pairs via unique row patterns."""
    pattern_w = np.zeros(unique_codes.shape[0], dtype=np.float64)
    pattern_wz = np.zeros(unique_codes.shape[0], dtype=np.float64)
    for obs in range(row_patterns.size):
        pattern = np.uint64(row_patterns[obs])
        pattern_w[pattern] += W[obs]
        pattern_wz[pattern] += Wz[obs]

    marginal_w = np.zeros(marginal_offsets[-1], dtype=np.float64)
    marginal_wz = np.zeros(marginal_offsets[-1], dtype=np.float64)
    joint_w = np.zeros(pair_offsets[-1], dtype=np.float64)
    for pattern in range(unique_codes.shape[0]):
        w = pattern_w[pattern]
        wz = pattern_wz[pattern]
        for group in range(unique_codes.shape[1]):
            cell = np.uint64(marginal_offsets[group] + unique_codes[pattern, group])
            marginal_w[cell] += w
            marginal_wz[cell] += wz
        for pair in range(pair_left.size):
            left = pair_left[pair]
            right = pair_right[pair]
            cell = np.uint64(
                pair_offsets[pair]
                + unique_codes[pattern, left] * pair_right_sizes[pair]
                + unique_codes[pattern, right]
            )
            joint_w[cell] += w
    return marginal_w, marginal_wz, joint_w


@njit(cache=True, nogil=True)
def _cat_weighted_bincount(codes, bin_idx, W, n_bins, n_levels):
    """Scatter W into (n_bins, n_levels) by (bin_idx, codes) simultaneously."""
    result = np.zeros((n_bins, n_levels))
    for i in range(len(codes)):
        c = codes[i]
        if c < n_levels:
            result[bin_idx[i], c] += W[i]
    return result


@njit(cache=True, nogil=True)
def _level_sums(codes, weights, length):
    """``np.bincount(codes, weights, minlength=length)``, row by row in the same order.

    Bitwise ``np.bincount``'s sums (one ``+=`` per row, in row order), without
    the GIL ``np.bincount`` holds.  ``ok`` is False where a code falls
    outside ``[0, length)`` or the lengths differ; the caller then takes
    ``np.bincount`` itself.
    """
    out = np.zeros(length)
    if weights.shape[0] != codes.shape[0]:
        return out, False
    for i in range(codes.shape[0]):
        code = codes[i]
        if code < 0 or code >= length:
            return out, False
        out[code] += weights[i]
    return out, True


def _bincount_levels(codes: NDArray, weights: NDArray, length: int) -> NDArray:
    """``np.bincount(codes, weights, minlength=length)`` without holding the GIL.

    Gram blocks run on worker threads (``_block_queue``); ``_level_sums`` adds the
    same rows in the same order, so the sums are bitwise ``np.bincount``'s.  Any
    input it does not take (a code outside ``[0, length)``, a length mismatch,
    non-integer codes) goes to ``np.bincount`` itself.
    """
    codes = np.asarray(codes)
    weights = np.asarray(weights, dtype=np.float64)
    if codes.dtype == np.intp and codes.ndim == 1 and weights.ndim == 1:
        sums, ok = _level_sums(_native(codes), _native(weights), int(length))
        if ok:
            return sums
    return np.bincount(codes, weights=weights, minlength=length)


@njit(cache=True, nogil=True)
def _cat_cat_weighted_crosstab(codes_i, codes_j, W, n_levels_i, n_levels_j):
    """Weighted crosstab: X_i.T @ diag(W) @ X_j for two categoricals."""
    result = np.zeros((n_levels_i, n_levels_j))
    for k in range(len(W)):
        ci = codes_i[k]
        cj = codes_j[k]
        if ci < n_levels_i and cj < n_levels_j:
            result[ci, cj] += W[k]
    return result


@njit(cache=True, nogil=True)
def _weighted_centred_rows(out, column, table, index, first, center, center_lo, sqrt_weights):
    """``out[i, column + j] = ((table[index[first + i], j] - c) - c_lo) * sqrt_weights[i]``.

    ``c`` and ``c_lo`` are ``center[column + j]`` and ``center_lo[column +
    j]``; an empty one is left out.  The operations and their order are a
    TSQR leaf's (``rank._tsqr_leaf``), so its entries are bitwise the same.
    """
    centred = center.shape[0] > 0
    split = center_lo.shape[0] > 0
    for i in range(out.shape[0]):
        row = index[first + i]
        scale = sqrt_weights[i]
        for j in range(table.shape[1]):
            value = table[row, j]
            if centred:
                value = value - center[column + j]
            if split:
                value = value - center_lo[column + j]
            out[i, column + j] = value * scale


@njit(cache=True, nogil=True)
def _weighted_centred_one_hot(out, column, codes, n_levels, first, center, center_lo, sqrt_weights):
    """:func:`_weighted_centred_rows` of the one-hot rows of ``codes`` (code ``n_levels``: none)."""
    centred = center.shape[0] > 0
    split = center_lo.shape[0] > 0
    for i in range(out.shape[0]):
        code = codes[first + i]
        scale = sqrt_weights[i]
        for j in range(n_levels):
            value = 1.0 if code == j else 0.0
            if centred:
                value = value - center[column + j]
            if split:
                value = value - center_lo[column + j]
            out[i, column + j] = value * scale


@njit(cache=True, nogil=True)
def _add_levels(rows, levels, codes, first):
    """``rows[i] += levels[codes[first + i]]``; False, part done, at a code outside ``levels``."""
    for i in range(len(rows)):
        code = np.uint64(codes[first + i])
        if code >= np.uint64(len(levels)):
            return False
        rows[i] += levels[code]
    return True


@njit(cache=True, nogil=True)
def _add_level_rows(rows, levels, other, level_rows, codes, start):
    """``rows[i] += levels[codes[k]]`` where row ``start + i`` is ``level_rows[k]``, ``+= other`` elsewhere.

    ``level_rows`` ascend. The level's sums are set aside while ``other`` goes to every row, a
    loop without a branch. False, nothing done, at a code outside ``levels``.
    """
    first = np.searchsorted(level_rows, start)
    last = np.searchsorted(level_rows, start + len(rows))
    sums = np.empty(last - first)
    for k in range(first, last):
        code = np.uint64(codes[k])
        if code >= np.uint64(len(levels)):
            return False
        sums[k - first] = rows[level_rows[k] - start] + levels[code]
    for i in range(len(rows)):
        rows[i] += other
    for k in range(first, last):
        rows[level_rows[k] - start] = sums[k - first]
    return True


@njit(cache=True, nogil=True)
def _add_centred_column(rows, column, centre, slope, first):
    """``rows[i] += (column[first + i] - centre) * slope``."""
    for i in range(len(rows)):
        rows[i] += (column[first + i] - centre) * slope


@njit(cache=True, nogil=True)
def _gather_table_rows(out, table, codes, first):
    """``out[i, :] += table[codes[first + i], :]``: one support's projected rows into a block."""
    for i in range(out.shape[0]):
        source = table[codes[first + i]]
        for j in range(out.shape[1]):
            out[i, j] += source[j]


@njit(cache=True, nogil=True)
def _scatter_table_rows(accumulator, block, codes, first):
    """``accumulator[codes[first + i], :] += block[i, :]``: a block's rows summed per support row."""
    for i in range(block.shape[0]):
        target = accumulator[codes[first + i]]
        for j in range(block.shape[1]):
            target[j] += block[i, j]


@njit(cache=True, nogil=True)
def _gather_table_rows_at(out, table, rows, codes, first, last, offset):
    """``out[rows[i] - offset, :] += table[codes[i], :]`` for ``i`` in ``[first, last)``."""
    for i in range(first, last):
        source = table[codes[i]]
        target = out[rows[i] - offset]
        for j in range(out.shape[1]):
            target[j] += source[j]


@njit(cache=True, nogil=True)
def _scatter_table_rows_at(accumulator, block, rows, codes, first, last, offset):
    """``accumulator[codes[i], :] += block[rows[i] - offset, :]`` for ``i`` in ``[first, last)``."""
    for i in range(first, last):
        source = block[rows[i] - offset]
        target = accumulator[codes[i]]
        for j in range(block.shape[1]):
            target[j] += source[j]


_POOLED_ROW_KERNELS = (_add_levels, _add_level_rows, _add_centred_column)
"""The kernels that add a group's product to a block of rows on a pool worker (``_row_products``)."""

_POOLED_LEAF_KERNELS = (_weighted_centred_rows, _weighted_centred_one_hot)
"""The kernels a TSQR leaf (``rank._tsqr_leaf``) runs on its pool worker: ``nogil`` too."""

_POOLED_BLOCK_KERNELS = (
    _sorted_intersection,
    _level_tensor_channels,
    _level_disc_disc_hist,
    _tensor_operand_in_reassociation_range,
    _float64_operand_exponent_bounds,
    _operand_exponent_bounds,
    _indexed_row_dot,
    _csr_weighted_gram,
    _csr_weighted_gram_channels,
    _csr_weighted_cross,
    _csr_weighted_cross_channels,
    _weighted_bincount_2d,
    _rows_weighted_bincount_2d,
    _level_weighted_bincount_2d,
    _support_weighted_bincount_2d,
    _csr_weighted_bincount,
    _csr_weighted_bincount_channels,
    _disc_disc_2d_hist,
    _disc_disc_2d_hist_add,
    _rows_disc_disc_2d_hist_add,
    _weighted_hist_channels,
    _disc_disc_2d_hist_channels,
    _gather_cell_order,
    _cell_hist_raw_kron,
    _cell_csr_matches,
    _cell_csr,
    _fused_bincount_2,
    _factor_smooth_csr_matvec,
    _factor_smooth_support_matvec,
    _factor_smooth_csr_rmatvec,
    _factor_smooth_support_rmatvec,
    _factor_smooth_csr_sufficient_stats,
    _factor_smooth_support_cell_aggregates,
    _factor_smooth_csr_dense_cross,
    _factor_smooth_support_dense_cross,
    _fused_2d_bincount_2,
    _cat_weighted_bincount,
    _cat_cat_weighted_crosstab,
    _level_sums,
)
"""The kernels a diagonal or cross Gram block can reach: exactly the ``nogil`` ones."""


def _warmup_group_matrix_kernels() -> None:
    values = np.array([1.0, 2.0], dtype=np.float64)
    codes = np.array([0, 1], dtype=np.intp)
    csr_indices = np.array([0, 1], dtype=np.int32)
    csr_indptr = np.array([0, 1, 2], dtype=np.int32)
    matrix = np.eye(2, dtype=np.float64)
    frozen_matrix = matrix.copy()
    frozen_matrix.setflags(write=False)
    frozen_codes = codes.copy()
    frozen_codes.setflags(write=False)
    # Range scans take every operand form through one closed signature
    # (``_scan_form``); weight kernels take float operands as read-only C arrays
    # (``_native``).  Fits call the float64 scan directly, never through
    # ``_operand_exponent_bounds``, which only a non-float64 operand reaches.
    frozen_values = values.copy()
    frozen_values.setflags(write=False)
    compile_closed(*_SCANS)
    _indexed_row_dot(matrix, matrix, codes, codes)
    # A TSQR leaf writes its block whole (no response) or less its last column.
    for block in (np.empty((2, 2)), np.empty((2, 3))[:, :2]):
        for centre in (values, values[:0]):
            _weighted_centred_rows(block, 0, matrix, frozen_codes, 0, centre, values[:0], values)
            _weighted_centred_one_hot(block, 0, frozen_codes, 2, 0, centre, values[:0], values)
    # The data rank's grey-subspace projection (``grouped_projected_factor``).
    projected = np.zeros((2, 2))
    _gather_table_rows(projected, matrix, frozen_codes, 0)
    _add_levels(np.zeros(2), frozen_values, frozen_codes, 0)
    _add_level_rows(np.zeros(2), frozen_values, 0.0, frozen_codes, frozen_codes, 0)
    _add_centred_column(np.zeros(2), frozen_values, 0.0, 1.0, 0)
    _scatter_table_rows(projected, matrix, frozen_codes, 0)
    _gather_table_rows_at(projected, matrix, frozen_codes, frozen_codes, 0, 2, 0)
    _scatter_table_rows_at(projected, matrix, frozen_codes, frozen_codes, 0, 2, 0)
    row_patterns = np.array([0, 1], dtype=np.int32)
    unique_codes = np.array([[0, 0], [1, 1]], dtype=np.int32)
    marginal_offsets = np.array([0, 2, 4], dtype=np.intp)
    pair_left = codes[:1]
    pair_right = codes[1:]
    pair_offsets = np.array([0, 4], dtype=np.intp)
    pair_right_sizes = np.array([2], dtype=np.intp)
    for array in (
        row_patterns,
        unique_codes,
        marginal_offsets,
        pair_left,
        pair_right,
        pair_offsets,
        pair_right_sizes,
    ):
        array.setflags(write=False)

    # Two spline-by-category levels' rows, and a level's rows into a tensor's
    # channels: every group freezes its level rows (``row_idx``) when built.
    _sorted_intersection(frozen_codes, frozen_codes)
    _level_tensor_channels(frozen_codes, codes, codes, codes, values, matrix, 2, 2)
    _level_disc_disc_hist(frozen_codes, codes, codes, values, 2, 2)
    _csr_weighted_gram(values, csr_indices, csr_indptr, frozen_values, 2, False)
    # Joint curvature also reads a readonly, strided packed-Hessian column.
    for weights in (values, frozen_matrix[:, 0]):
        _csr_weighted_cross(
            values, csr_indices, csr_indptr, values, csr_indices, csr_indptr, weights, 2, 2
        )
    # Batched W-derivative moments pass an (n, m) C-order block of directions.
    for absolute in (False, True):
        _csr_weighted_gram_channels(values, csr_indices, csr_indptr, matrix, 0, 2, 2, absolute)
    _csr_weighted_cross_channels(
        values, csr_indices, csr_indptr, values, csr_indices, csr_indptr, matrix, 0, 2, 2, 2
    )
    _csr_weighted_bincount_channels(
        values, csr_indices, csr_indptr, 2, frozen_codes, matrix, 0, 2, 2
    )
    for hist_codes in (codes, frozen_codes):
        _weighted_hist_channels(hist_codes, None, matrix, 0, 2, 2, 1)
        _weighted_hist_channels(hist_codes, hist_codes, matrix, 0, 2, 2, 2)
    _weighted_bincount_2d(frozen_codes, frozen_values, frozen_matrix, 2)
    # Panel crosses pass every operand read-only (``_native``).
    _rows_weighted_bincount_2d(frozen_codes, frozen_codes, frozen_values, frozen_matrix, 2)
    _level_weighted_bincount_2d(frozen_codes, frozen_values, frozen_matrix, 2)
    # Support crosses pass read-only C-contiguous operands and a fresh output.
    _support_weighted_bincount_2d(
        np.zeros((2, 2)), frozen_codes, frozen_values, frozen_matrix, frozen_codes, 0
    )
    _csr_weighted_bincount(values, csr_indices, csr_indptr, 2, frozen_codes, values, 2)
    _disc_disc_2d_hist(frozen_codes, frozen_codes, frozen_values, 2, 2)
    # Pass tables add a block's read-only rows into the table they own.
    _disc_disc_2d_hist_add(np.zeros((2, 2)), frozen_codes, frozen_codes, frozen_values)
    _rows_disc_disc_2d_hist_add(
        np.zeros((2, 2)), frozen_codes, frozen_codes, frozen_codes, frozen_values
    )
    _disc_disc_2d_hist_channels(codes, codes, codes, values, matrix, 2, 2)
    cell_ptr, cell_order = _cell_csr(codes, codes, 2, 2)
    _cell_csr_matches(cell_ptr, cell_order, codes, codes, 2, 2)
    bin1, bin2 = _gather_cell_order(cell_order, codes, codes)
    w = values[cell_order]
    # Two raw columns per margin at band width two: every window starts at 0.
    starts = np.zeros(2, dtype=np.intp)
    _cell_hist_raw_kron(
        cell_ptr, bin1, bin2, w, starts, matrix, starts, matrix, 2, np.empty((4, 4))
    )
    _fused_bincount_2(frozen_codes, frozen_values, frozen_values, 2)
    _factor_smooth_csr_matvec(values, csr_indices, csr_indptr, codes, matrix)
    _factor_smooth_support_matvec(matrix, codes, codes, matrix)
    _factor_smooth_csr_rmatvec(values, csr_indices, csr_indptr, codes, values, 2, 2)
    _factor_smooth_support_rmatvec(matrix, codes, codes, values, 2)
    _factor_smooth_csr_sufficient_stats(
        values, csr_indices, csr_indptr, codes, values, values, 2, 2
    )
    _factor_smooth_support_cell_aggregates(codes, codes, values, values, 2, 2)
    _pattern_support_summaries(
        row_patterns,
        unique_codes,
        values,
        values,
        marginal_offsets,
        pair_left,
        pair_right,
        pair_offsets,
        pair_right_sizes,
    )
    _cat_weighted_bincount(frozen_codes, frozen_codes, frozen_values, 2, 2)
    _cat_cat_weighted_crosstab(frozen_codes, frozen_codes, frozen_values, 2, 2)
    _level_sums(frozen_codes, frozen_values, 3)
