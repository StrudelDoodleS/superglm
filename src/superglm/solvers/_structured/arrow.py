"""A symmetric matrix that is diagonal on the levels of one large factor: an arrow.

No row has two levels of a factor, so a random effect's block of a penalized curvature is
diagonal. With the levels first,

    H = [[D, C], [C', A]],

``C`` the strip that ties each level to the other coefficients and ``A`` those coefficients'
border. Eliminating the levels first leaves the border's Schur complement ``A - C' D^-1 C``,
which is all a Cholesky fills in: ``L q^2`` operations for ``L`` levels beside ``q`` other
coefficients, where the whole matrix takes ``(L + q)^3 / 3`` (Bates, Alday and Kokandakar, arXiv
2505.11674, sec. 3.3). Its inverse is read by blocks, from the Schur complement's (Melsen et al.,
arXiv 2610.16671, sec. 3.6).

A factor with an effect in each of ``k`` parameters has ``k`` coefficients a level, and ``D`` a
``k`` by ``k`` block for each level (the same paper's sec. 3.1). An array with a row for each of
those coefficients is indexed by effect, then by level: ``C`` is ``(k, L, q)``, and ``D`` is kept
as ``d``, ``(k, L, k)``, where ``d[a, l, b]`` ties level ``l`` of effect ``a`` to that of effect
``b``.

:class:`Arrow` is the matrix, :class:`ArrowSum` the blocks of one as they are formed,
:class:`ArrowRank` its decomposition, :class:`ArrowInverse` its inverse and :class:`ArrowBasis` a
subspace that holds all of an effect's levels or none. They answer what their readers ask of an array:
products, slices, the diagonal. A reader that asks for anything else has the full array formed
(``np.asarray``), which ``conversions`` counts. The functions at the end serve an array and an
arrow alike.

What a fit publishes is an array to whoever reads it. A class :func:`reads_in_full` the fields that
may hold an arrow, whose array is formed at the first read; :func:`kept` is the arrow itself, for
a reader that asks for a solve, a diagonal, a block or a quadratic form.

A decomposition is the shared rank policy's full-rank Cholesky shortcut (``rank.decompose_gram``), and
a refusal its proof that a matrix is indefinite: each of their tests is a fact of the matrix that
the order of elimination does not change. Anywhere else the caller decides on the full matrix.
"""

from __future__ import annotations

import itertools
import math
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields, replace
from functools import cached_property
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.random
import scipy.linalg
import scipy.sparse
from numba import njit
from numpy.typing import NDArray

from superglm._group_matrix._group_matrix_kernels import _native
from superglm._parallel import pooled_for
from superglm._row_arrays import frozen
from superglm.solvers.rank import (
    SHARED_RANK_POLICY,
    RankDecomposition,
    _certified_past_formation,
    _eigensolver_relative_bar,
    _freeze,
    _indefinite_lift,
    _lowered_diagonal,
    _materially_negative_diagonal,
    decompose_gram,
)

# An array, or an ``Arrow`` that reads as one.
type Matrix = Any


_FORMING = threading.RLock()


class _Kept:
    """Something kept by its blocks: ``full`` is what they stand for, formed when first read.

    One thread forms it, once, and a pickle or a copy holds the blocks alone.
    """

    def _form(self) -> Any:
        raise NotImplementedError

    @property
    def full(self) -> Any:
        with _FORMING:
            held = vars(self)
            if "_full" not in held:
                held["_full"] = self._form()
            return held["_full"]

    def __getstate__(self) -> dict[str, Any]:
        return {name: value for name, value in vars(self).items() if name != "_full"}


def in_full(value: Any) -> Any:
    """What ``value`` stands for, where it is kept by its blocks."""
    return value.full if isinstance(value, _Kept) else value


class _FieldInFull:
    """A field that reads in full where what it holds is kept by its blocks."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        return in_full(kept(instance, self._name))

    def __set__(self, instance: Any, value: Any) -> None:
        vars(instance)[self._name] = value


def reads_in_full[C: type](*names: str) -> Callable[[C], C]:
    """A class whose fields ``names`` read in full, whether they hold arrays or the blocks of them."""

    def decorate(cls: C) -> C:
        for name in names:
            setattr(cls, name, _FieldInFull(name))
        return cls

    return decorate


def kept(owner: Any, name: str) -> Any:
    """What ``owner`` holds in a field: for one that reads in full, perhaps its blocks."""
    try:
        return vars(owner)[name]
    except KeyError:
        raise AttributeError(name) from None


# Rows of the levels, ``(k, L, ...)``, and their blocks, ``(k, L, k)``.


@njit(cache=True, nogil=True)
def _times_2d(d, rows):
    """Serial ``einsum('alb,bl->al', d, rows)`` for binary64 ``(m, L, k)`` and ``(k, L)``."""
    m, n_levels, k = d.shape
    out = np.zeros((m, n_levels), dtype=np.float64)
    if m == 1 and k == 1:
        for level in range(n_levels):
            out[0, level] = d[0, level, 0] * rows[0, level]
    elif m == 2 and k == 2:
        for level in range(n_levels):
            r0, r1 = rows[0, level], rows[1, level]
            out[0, level] = d[0, level, 0] * r0 + d[0, level, 1] * r1
            out[1, level] = d[1, level, 0] * r0 + d[1, level, 1] * r1
    else:
        for a in range(m):
            for level in range(n_levels):
                total = 0.0
                for b in range(k):
                    total += d[a, level, b] * rows[b, level]
                out[a, level] = total
    return out


@njit(cache=True, nogil=True)
def _times_3d(d, rows):
    """Serial ``einsum('alb,blj->alj', d, rows)`` for binary64 ``(m, L, k)`` and ``(k, L, q)``."""
    m, n_levels, k = d.shape
    q = rows.shape[2]
    out = np.zeros((m, n_levels, q), dtype=np.float64)
    if m == 1 and k == 1:
        for level in range(n_levels):
            v = d[0, level, 0]
            for j in range(q):
                out[0, level, j] = v * rows[0, level, j]
    elif m == 2 and k == 2:
        for level in range(n_levels):
            d00, d01 = d[0, level, 0], d[0, level, 1]
            d10, d11 = d[1, level, 0], d[1, level, 1]
            for j in range(q):
                r0, r1 = rows[0, level, j], rows[1, level, j]
                out[0, level, j] = d00 * r0 + d01 * r1
                out[1, level, j] = d10 * r0 + d11 * r1
    else:
        for a in range(m):
            for level in range(n_levels):
                for b in range(k):
                    v = d[a, level, b]
                    for j in range(q):
                        out[a, level, j] += v * rows[b, level, j]
    return out


@njit(cache=True, nogil=True)
def _strip_row_counts(strip):
    """Nonzero entry counts per border column and per level row of ``strip``."""
    k, n_levels, q = strip.shape
    large_counts = np.empty((k, n_levels), dtype=np.int64)
    small_counts = np.zeros(q, dtype=np.int64)
    for a in range(k):
        for level in range(n_levels):
            count = 0
            for j in range(q):
                if strip[a, level, j] != 0.0:
                    count += 1
                    small_counts[j] += 1
            large_counts[a, level] = count
    return small_counts, large_counts


@njit(cache=True, nogil=True)
def _strip_row_maxima(strip):
    """Maximum ``|entry|`` per border column and per level row of ``strip``, propagating NaN."""
    k, n_levels, q = strip.shape
    large_max = np.zeros((k, n_levels), dtype=np.float64)
    small_max = np.zeros(q, dtype=np.float64)
    for a in range(k):
        for level in range(n_levels):
            row_max = 0.0
            for j in range(q):
                val = abs(strip[a, level, j])
                if val > row_max or math.isnan(val):
                    row_max = val
                if val > small_max[j] or math.isnan(val):
                    small_max[j] = val
            large_max[a, level] = row_max
    return small_max, large_max


@njit(cache=True, nogil=True)
def _strip_column_totals(strip):
    """Column and row sums of ``strip`` in a single pass."""
    k, n_levels, q = strip.shape
    large_sums = np.empty((k, n_levels), dtype=np.float64)
    small_sums = np.zeros(q, dtype=np.float64)
    for a in range(k):
        for level in range(n_levels):
            row_sum = 0.0
            for j in range(q):
                val = strip[a, level, j]
                row_sum += val
                small_sums[j] += val
            large_sums[a, level] = row_sum
    return small_sums, large_sums


@njit(cache=True, error_model="numpy", nogil=True)
def _scale_strip_and_abs_totals(strip, large, small):
    """``strip[a, l, j] / (large[a, l] * small[j])`` and its ``|.|`` column and row totals."""
    k, n_levels, q = strip.shape
    out = np.empty((k, n_levels, q), dtype=np.float64)
    large_sums = np.empty((k, n_levels), dtype=np.float64)
    small_sums = np.zeros(q, dtype=np.float64)
    for a in range(k):
        for level in range(n_levels):
            unit = large[a, level]
            row_sum = 0.0
            for j in range(q):
                val = strip[a, level, j] / (unit * small[j])
                out[a, level, j] = val
                mag = abs(val)
                row_sum += mag
                small_sums[j] += mag
            large_sums[a, level] = row_sum
    return out, small_sums, large_sums


def _warmup_arrow() -> None:
    """Compile the arrow strip kernels for their read-only C-contiguous binary64 operands."""
    d = _native(np.ones((2, 2, 2), dtype=np.float64))
    rows_2d = _native(np.ones((2, 2), dtype=np.float64))
    rows_3d = _native(np.ones((2, 2, 2), dtype=np.float64))
    small = _native(np.ones(2, dtype=np.float64))
    _times_2d(d, rows_2d)
    _times_3d(d, rows_3d)
    _strip_row_counts(rows_3d)
    _strip_row_maxima(rows_3d)
    _strip_column_totals(rows_3d)
    _scale_strip_and_abs_totals(rows_3d, rows_2d, small)


def _times(d: NDArray, rows: NDArray) -> NDArray:
    """Each level's block times its own rows; ``d.T`` holds the blocks' transposes."""
    if (
        d.dtype == np.float64
        and rows.dtype == np.float64
        and d.ndim == 3
        and rows.ndim in (2, 3)
        and d.shape[1] == rows.shape[1]
        and d.shape[2] == rows.shape[0]
    ):
        if rows.ndim == 2:
            return _times_2d(_native(d), _native(rows))
        return _times_3d(_native(d), _native(rows))
    return np.einsum("alb,bl...->al...", d, rows)


def _squared(rows: NDArray) -> NDArray:
    """Each level's block of ``rows rows'``."""
    return np.einsum("alj,blj->alb", rows, rows)


def _diagonals(d: NDArray) -> NDArray:
    """The blocks' diagonals, a view of them."""
    return np.einsum("ala->al", d)


def _whitening(d: NDArray) -> NDArray | None:
    """The lower triangular blocks ``T`` with ``T D T' = I``; None where a pivot is not positive.

    Gram and Schmidt's, a row at a time, in the inner product of each level's block.
    """
    whitening = np.zeros(d.shape)
    for a, row in enumerate(whitening):
        tied = np.einsum("blc,cl->bl", whitening[:a], d[:, :, a])
        pivots = d[a, :, a] - np.sum(tied * tied, axis=0)
        if not np.all(pivots > 0.0):
            return None
        row[:, a] = 1.0
        row -= np.einsum("bl,blc->lc", tied, whitening[:a])
        row /= np.sqrt(pivots)[:, None]
    return whitening


def _add_ties(block: NDArray, d: NDArray, rows: NDArray, columns: NDArray) -> None:
    """Add ``D``'s entries to a block between two lists of levels, numbered through the effects."""
    (a, row), (b, column) = (np.divmod(places, d.shape[1]) for places in (rows, columns))
    at, to = np.nonzero(row[:, None] == column)
    block[at, to] += d[a[at], row[at], b[to]]


class _Blocks(_Kept):
    """Reading a matrix kept as border, strip and levels (``A``, ``C``, ``d``) as an array is read."""

    A: NDArray
    C: NDArray
    d: NDArray
    small_indices: NDArray  # the border's coefficients
    structured_indices: NDArray  # each effect's levels, ``(k, L)``
    ndim = 2
    # Arrays formed of levels by levels, of any arrow or inverse: a fit that keeps one forms none.
    conversions = 0

    def _level_block(self, rows: NDArray, columns: NDArray) -> NDArray:
        """The entries between two lists of levels."""
        raise NotImplementedError

    @property
    def levels(self) -> tuple[slice, ...]:
        """Each effect's."""
        return _runs(self.structured_indices)

    @property
    def shape(self) -> tuple[int, int]:
        width = len(self.small_indices) + self.structured_indices.size
        return width, width

    def __len__(self) -> int:
        return self.shape[0]

    def diagonal(self) -> NDArray:
        values = np.empty(len(self))
        values[self.small_indices] = np.diag(self.A)
        values[self.structured_indices] = _diagonals(self.d)
        return values

    def _places(self, part: slice | NDArray) -> tuple[NDArray, NDArray]:
        """Whether each of some coefficients is a level, and its number among those or the others."""
        own, place = np.zeros(len(self), dtype=bool), np.empty(len(self), dtype=np.intp)
        own[self.structured_indices] = True
        for indices in (self.small_indices, self.structured_indices):
            place[indices] = np.arange(indices.size).reshape(indices.shape)
        at = part if isinstance(part, slice) else np.ravel(part)
        return own[at], place[at]

    def __getitem__(self, key: tuple[slice | NDArray, slice | NDArray]) -> NDArray:
        """The entries at two slices or lists (``np.ix_``) of coefficients, or single ones."""
        (row_is, row_at), (column_is, column_at) = map(self._places, key)
        strip = self.C.reshape(self.structured_indices.size, len(self.A))
        block = np.empty((len(row_at), len(column_at)))
        block[np.ix_(~row_is, ~column_is)] = self.A[np.ix_(row_at[~row_is], column_at[~column_is])]
        block[np.ix_(row_is, ~column_is)] = strip[np.ix_(row_at[row_is], column_at[~column_is])]
        block[np.ix_(~row_is, column_is)] = strip[np.ix_(column_at[column_is], row_at[~row_is])].T
        if row_is.any() and column_is.any():
            _Blocks.conversions += 1
            levels = self._level_block(row_at[row_is], column_at[column_is])
            block[np.ix_(row_is, column_is)] = levels
        single = (0 if isinstance(part, int | np.integer) else slice(None) for part in key)
        return block[tuple(single)]

    def toarray(self) -> NDArray:
        return self[:, :]

    def _form(self) -> NDArray:
        return frozen(self.toarray())

    def __array__(self, dtype=None, copy=None) -> NDArray:
        return self.toarray() if dtype is None else self.toarray().astype(dtype, copy=False)


def _runs(structured_indices: NDArray) -> tuple[slice, ...]:
    return tuple(slice(int(at[0]), int(at[-1]) + 1) for at in structured_indices)


def _read_only(values: NDArray) -> NDArray:
    values.setflags(write=False)
    return values


@dataclass(frozen=True, eq=False)
class Arrow(_Blocks):
    """A symmetric matrix by its border ``A``, strip ``C`` and level blocks ``d``, its own to keep."""

    A: NDArray
    C: NDArray
    d: NDArray
    small_indices: NDArray
    structured_indices: NDArray

    @classmethod
    def at(cls, border: NDArray, strip: NDArray, d: NDArray, starts: Sequence[int]) -> Arrow:
        """The arrow whose effects' levels are the coefficients from each of ``starts`` on."""
        levels = np.add.outer(starts, np.arange(d.shape[1]))
        others = np.delete(np.arange(len(border) + levels.size), levels.ravel())
        return cls(border, strip, d, others, levels)

    def __post_init__(self) -> None:
        for field in fields(self):
            _read_only(getattr(self, field.name))

    def _with(self, border: NDArray, strip: NDArray, d: NDArray) -> Arrow:
        """The arrow of these blocks at the same coefficients."""
        return replace(self, A=border, C=strip, d=d)

    def _level_block(self, rows: NDArray, columns: NDArray) -> NDArray:
        block = np.zeros((len(rows), len(columns)))
        _add_ties(block, self.d, rows, columns)
        return block

    def __matmul__(self, values: NDArray) -> NDArray:
        small, large = values[self.small_indices], values[self.structured_indices]
        if values.ndim in (1, 2) and values.dtype == np.float64 and self.C.flags.c_contiguous:
            n_large, q = self.structured_indices.size, len(self.A)
            strip_2d = self.C.reshape(n_large, q)
            large_2d = (
                large.reshape(n_large)
                if values.ndim == 1
                else large.reshape(n_large, values.shape[1])
            )
            product = np.empty(values.shape, dtype=np.float64)
            product[self.small_indices] = np.dot(self.A, small) + np.dot(strip_2d.T, large_2d)
            projected = np.dot(strip_2d, small).reshape(large.shape)
            product[self.structured_indices] = projected + _times(self.d, large)
            return product
        product = np.empty(values.shape)
        product[self.small_indices] = self.A @ small + np.tensordot(self.C, large, ((0, 1), (0, 1)))
        product[self.structured_indices] = self.C @ small + _times(self.d, large)
        return product

    def __add__(self, other: Arrow) -> Arrow:
        return self._with(self.A + other.A, self.C + other.C, self.d + other.d)

    def __abs__(self) -> Arrow:
        return self._with(np.abs(self.A), np.abs(self.C), np.abs(self.d))

    def with_diagonal(self, diagonal: NDArray) -> Arrow:
        """This matrix with ``diagonal`` for its own."""
        border, d = self.A.copy(), self.d.copy()
        np.fill_diagonal(border, diagonal[self.small_indices])
        _diagonals(d)[...] = diagonal[self.structured_indices]
        return self._with(border, self.C, d)

    def raised(self, diagonal: NDArray) -> Arrow:
        """This matrix with ``diagonal`` added to its own."""
        return self.with_diagonal(self.diagonal() + diagonal)

    def scaled(self, units: NDArray) -> Arrow:
        """Entry ``(i, j)`` over ``units[i] units[j]``."""
        small, large = units[self.small_indices], units[self.structured_indices]
        return self._with(
            self.A / np.outer(small, small),
            self.C / (large[..., None] * small),
            self.d / (large[..., None] * large.T),
        )

    def column_totals(self) -> NDArray:
        """The sum of each column."""
        if self.C.dtype == np.float64 and self.C.ndim == 3:
            small_c, large_c = _strip_column_totals(_native(self.C))
            if np.all(np.isfinite(small_c)) and np.all(np.isfinite(large_c)):
                totals = np.empty(len(self), dtype=np.float64)
                totals[self.small_indices] = np.sum(self.A, axis=0) + small_c
                totals[self.structured_indices] = np.sum(self.d, axis=2) + large_c
                return totals
        totals = np.empty(len(self))
        totals[self.small_indices] = np.sum(self.A, axis=0) + np.sum(self.C, axis=(0, 1))
        totals[self.structured_indices] = np.sum(self.d, axis=2) + np.sum(self.C, axis=2)
        return totals

    def row_maxima(self) -> NDArray:
        """The largest magnitude in each row."""
        if (
            self.C.dtype == np.float64
            and self.C.ndim == 3
            and self.C.shape[0] > 0
            and self.C.shape[1] > 0
        ):
            rows = np.empty(len(self), dtype=np.float64)
            small_max, large_max = _strip_row_maxima(_native(self.C))
            rows[self.small_indices] = np.maximum(
                np.max(np.abs(self.A), axis=1, initial=0.0), small_max
            )
            rows[self.structured_indices] = np.maximum(np.max(np.abs(self.d), axis=2), large_max)
            return rows
        rows, strip = np.empty(len(self)), np.abs(self.C)
        rows[self.small_indices] = np.maximum(
            np.max(np.abs(self.A), axis=1, initial=0.0), np.max(strip, axis=(0, 1))
        )
        rows[self.structured_indices] = np.maximum(
            np.max(np.abs(self.d), axis=2), np.max(strip, axis=2, initial=0.0)
        )
        return rows

    def entries(self) -> tuple[NDArray, ...]:
        """The nonzero rows, columns and values in row-major order (``_compensated._nonzero_entries``)."""
        small, large = self.small_indices, self.structured_indices
        (row, column), strip, own = map(np.nonzero, (self.A, self.C, self.d))
        level, other, (a, at, b) = large[strip[:2]], small[strip[2]], own
        rows = np.concatenate((small[row], level, other, large[a, at]))
        columns = np.concatenate((small[column], other, level, large[b, at]))
        values = np.concatenate((self.A[row, column], self.C[strip], self.C[strip], self.d[own]))
        order = np.lexsort((columns, rows))
        return tuple(_read_only(part[order]) for part in (rows, columns, values))

    def profiled(self, inverse: ArrowInverse, effect: int) -> tuple[NDArray, NDArray]:
        """``v`` and ``Y``: at an effect's levels ``M - M G M`` is ``diag(v) - Y Y'``, ``G`` an inverse."""
        own = _times(self.d[[effect]], inverse.P)
        spare = self.d[effect, :, effect] - np.sum(own * own, axis=(0, 2))
        return spare, (self @ inverse.W)[self.levels[effect]]


class ArrowSum:
    """The blocks of an arrow of ``width`` coefficients, as an assembly adds them."""

    def __init__(self, width: int, levels: tuple[slice, ...]) -> None:
        self.levels = levels
        self.shape = (width, width)
        effects, count = len(levels), levels[0].stop - levels[0].start
        small = width - effects * count
        self._border = np.zeros((small, small))
        self._strip = np.zeros((effects, count, small))
        self._d = np.zeros((effects, count, effects))
        # Each run of coefficients: the effect whose levels they are or None, where it starts and
        # stops, and how many coefficients before it are not in its block.
        beside = zip([0, *(at.stop for at in levels)], [*(at.start for at in levels), width])
        self._runs = [
            *((a, at.start, at.stop, at.start) for a, at in enumerate(levels)),
            *((None, *run, a * count) for a, run in enumerate(beside)),
        ]
        self._level_index = {at: a for a, at in enumerate(levels)}

    def _single_run(self, columns: slice) -> tuple[int | None, slice] | None:
        """``(effect or None, slice within its block)`` if ``columns`` lies in one run, else None."""
        if columns.step is not None:
            return None
        start, stop = columns.start, columns.stop
        if start is None or stop is None or start >= stop:
            return None
        for effect, low, high, before in self._runs:
            if low <= start and stop <= high:
                return effect, slice(start - before, stop - before)
        return None

    def _parts(self, columns: slice) -> Iterator[tuple[int | None, slice, slice]]:
        """``columns`` split at the levels: ``(effect or None, within columns, within its levels or the border)``."""
        for effect, low, high, before in self._runs:
            start, end = max(low, columns.start), min(high, columns.stop)
            if start < end:
                within = slice(start - columns.start, end - columns.start)
                yield effect, within, slice(start - before, end - before)

    def add(self, rows: slice, columns: slice, value: NDArray) -> None:
        """``value`` at ``rows`` by ``columns``; its mirror too, unless that block is its own."""
        own = rows == columns
        matched_levels = rows in self._level_index and columns in self._level_index
        if value.ndim == 1 and not matched_levels:
            value = np.diag(value)
        if matched_levels:
            a, b = self._level_index[rows], self._level_index[columns]
            tied = value if value.ndim == 1 else np.diagonal(value)
            self._d[a, :, b] += tied
            if not own:
                self._d[b, :, a] += tied
            return
        row_run = self._single_run(rows)
        col_run = self._single_run(columns) if row_run is not None else None
        if row_run is not None and col_run is not None:
            a, at = row_run
            b, to = col_run
            if a is not None and b is not None:
                if at == to:
                    tied = np.diagonal(value)
                    self._d[a, at, b] += tied
                    if not own:
                        self._d[b, at, a] += tied
                    return
            elif a is not None:
                self._strip[a, at, to] += value
                return
            elif b is not None:
                if not own:
                    self._strip[b, to, at] += value.T
                return
            else:
                self._border[at, to] += value
                if not own:
                    self._border[to, at] += value.T
                return
        for a, row, at in self._parts(rows):
            for b, column, to in self._parts(columns):
                if a is not None and b is not None:
                    tied = value if value.ndim == 1 else np.diagonal(value[row, column])
                    self._d[a, at, b] += tied
                    if not own:
                        self._d[b, at, a] += tied
                elif a is not None:
                    self._strip[a, at, to] += value[row, column]
                elif b is not None:
                    if not own:
                        self._strip[b, to, at] += value[row, column].T
                else:
                    self._border[at, to] += value[row, column]
                    if not own:
                        self._border[to, at] += value[row, column].T

    def arrow(self) -> Arrow:
        if not np.array_equal(self._border, self._border.T):
            raise RuntimeError("an arrow's border lost exact symmetry")
        return Arrow.at(self._border, self._strip, self._d, [at.start for at in self.levels])


@dataclass(frozen=True, eq=False)
class ArrowInverse(_Blocks):
    """An arrow's inverse: its border, strip and level blocks; a block of levels when asked.

    It is ``W W'``, and at the levels ``P P'`` beside it. ``W`` has a row for each coefficient and
    few columns, and ``P`` is a block for each level, kept as ``d`` is.
    """

    A: NDArray
    C: NDArray
    small_indices: NDArray
    structured_indices: NDArray
    W: NDArray
    P: NDArray

    @cached_property
    def pivots(self) -> NDArray:
        """``P P'``."""
        return _squared(self.P)

    @cached_property
    def d(self) -> NDArray:
        return self.pivots + _squared(self.W[self.structured_indices])

    def _level_block(self, rows: NDArray, columns: NDArray) -> NDArray:
        levels = self.structured_indices.ravel()
        block = self.W[levels[rows]] @ self.W[levels[columns]].T
        _add_ties(block, self.pivots, rows, columns)
        return block

    def __matmul__(self, values: NDArray) -> NDArray:
        product = self.W @ (self.W.T @ values)
        own = _times(self.P.T, values[self.structured_indices])
        product[self.structured_indices] += _times(self.P, own)
        return product

    def level_squares(self, a: int, b: int) -> float:
        """The sum of the squares of the block between two effects' levels."""
        one, other = (self.W[self.levels[effect]] for effect in (a, b))
        tied, beside = self.pivots[a, :, b], np.sum(one * other, axis=1)
        crossed = (one.T @ one) * (other.T @ other)
        return float(np.sum(tied * (tied + 2.0 * beside)) + np.sum(crossed))

    def levels_within(self, effect: int, bound: float) -> bool:
        """Whether no eigenvalue of an effect's levels' block reaches ``bound``.

        ``bound I - diag(p) - U U'``, ``p`` its pivots and ``U`` its rows of ``W``, is definite
        where an arrow is whose Schur complement it is: ``bound - p`` beside an identity, tied by
        ``U``.
        """
        rows = self.W[self.levels[effect]]
        spare = bound - self.pivots[effect, :, effect]
        width = rows.shape[1]
        return is_positive_definite(
            Arrow.at(np.eye(width), rows[None], spare[None, :, None], [width])
        )

    def level_trace(self, matrix: Arrow, effect: int) -> tuple[float, float]:
        """``tr((M A)_LL)`` at an effect's levels, ``M`` this inverse, and the size of its terms."""
        terms = (self.C[effect] * matrix.C[effect], self.d[effect] * matrix.d[effect])
        return (
            float(sum(np.sum(part) for part in terms)),
            float(sum(np.sum(np.abs(part)) for part in terms)),
        )

    def product_traces(self, matrices: Sequence[Arrow]) -> NDArray:
        """``tr(M A_k M A_l)`` for every two of the matrices, ``M`` this inverse.

        With ``M = P P' + W W'`` it is ``tr(P' A_k P P' A_l P) + 2 tr(W' A_k P P' A_l W)
        + tr(W' A_k W W' A_l W)``, each an inner product of something of ``A_k``'s and the same
        of ``A_l``'s.
        """
        count = len(matrices)
        if not count:
            return np.zeros((0, 0), dtype=np.float64)
        k_p = self.P.shape[2]
        n_own = k_p * self.P.shape[1] * k_p
        n_beside = k_p * self.P.shape[1] * self.W.shape[1]
        n_inner = self.W.shape[1] * self.W.shape[1]
        held = np.empty((count, n_own + n_beside + n_inner), dtype=np.float64)
        sqrt2 = np.sqrt(2.0)

        def fill(index: int) -> None:
            matrix = matrices[index]
            small = self.W[matrix.small_indices]
            large = self.W[matrix.structured_indices]
            n_large, q = matrix.structured_indices.size, len(matrix.A)
            c_2d = (
                matrix.C.reshape(n_large, q)
                if matrix.C.flags.c_contiguous and matrix.C.dtype == np.float64
                else np.ascontiguousarray(matrix.C, dtype=np.float64).reshape(n_large, q)
            )
            large_2d = large.reshape(n_large, self.W.shape[1])
            image = np.empty(self.W.shape, dtype=np.float64)
            image[matrix.small_indices] = np.dot(matrix.A, small) + np.dot(c_2d.T, large_2d)
            image[matrix.structured_indices] = np.dot(c_2d, small).reshape(large.shape) + _times(
                matrix.d, large
            )
            own = _times(self.P.T, _times(matrix.d, self.P))
            beside = sqrt2 * _times(self.P.T, image[self.structured_indices])
            inner = np.dot(self.W.T, image)
            row = held[index]
            row[:n_own] = own.ravel()
            row[n_own : n_own + n_beside] = beside.ravel()
            row[n_own + n_beside :] = inner.ravel()

        item_bytes = 8 * (4 * self.W.size + 2 * n_own + 2 * n_beside + 2 * n_inner)
        pooled_for(fill, list(range(count)), item_bytes, long_items=True)
        return held @ held.T

    def relative_norm(self, matrix: Arrow) -> float:
        """The largest size of an eigenvalue of ``M A``, ``M`` this inverse, to a part in a thousand.

        Those of ``F' A F`` for ``F F' = M``, by Lanczos; no more than the Frobenius norm's bound.
        """
        from scipy.sparse.linalg import ArpackError, eigsh

        levels, across = self.structured_indices, self.P.T
        own = across[..., 0].size

        def times(values: NDArray) -> NDArray:
            moved = self.W @ values[own:]
            moved[levels] += _times(self.P, values[:own].reshape(across.shape[:2]))
            image = matrix @ moved
            return np.concatenate((_times(across, image[levels]).ravel(), self.W.T @ image))

        width = own + self.W.shape[1]
        operator = SimpleNamespace(shape=(width, width), matvec=times, dtype=np.float64)
        start = np.random.default_rng(0).standard_normal(width)
        try:
            largest = eigsh(operator, k=1, v0=start, tol=5e-4, return_eigenvectors=False)
        except ArpackError:
            return float(np.sqrt(self.product_traces([matrix])[0, 0]))
        return 1.001 * float(np.abs(largest[0]))

    def principal(self, columns: slice) -> Matrix:
        """The block of a run of coefficients: an inverse's again where it has whole effects' levels."""
        small, large = (
            (columns.start <= at) & (at < columns.stop)
            for at in (self.small_indices, self.structured_indices)
        )
        whole = large.all(axis=1)
        if not whole.any() or large[~whole].any():
            return self[columns, columns]
        return ArrowInverse(
            self.A[np.ix_(small, small)],
            self.C[whole][..., small],
            self.small_indices[small] - columns.start,
            self.structured_indices[whole] - columns.start,
            W=self.W[columns],
            P=self.P[whole],
        )

    def plus(self, root: NDArray) -> ArrowInverse:
        """This matrix and ``root root'``: ``root``'s columns beside ``W``'s."""
        small, large = root[self.small_indices], root[self.structured_indices]
        return replace(
            self,
            A=self.A + small @ small.T,
            C=self.C + large @ small.T,
            W=np.hstack((self.W, root)),
        )

    @property
    def draw_width(self) -> int:
        """The standard normals that a draw reads: no fewer than the coefficients."""
        return max(len(self), self.structured_indices.size + self.W.shape[1])

    def draws(self, normals: NDArray) -> NDArray:
        """A draw of ``N(0, M)`` from each row of ``draw_width`` standard normals.

        ``W`` times those in the others' places and past the coefficients, and ``P`` times the
        levels'. For the whole inverse: a block of it keeps columns of ``P`` for the other effects.
        """
        beside = np.concatenate((self.small_indices, np.arange(len(self), normals.shape[1])))
        drawn = normals[:, beside[: self.W.shape[1]]] @ self.W.T
        for (a, own), (b, at) in itertools.product(enumerate(self.levels), repeat=2):
            drawn[:, own] += normals[:, at] * self.P[a, :, b]
        return drawn

    def definite_form(self, values: NDArray, tolerance: float) -> float | None:
        """``values' B^-1 values`` for the levels' block ``B = diag(p) + U U'`` of one effect.

        None unless every eigenvalue of ``B`` is past ``tolerance`` of the largest: they are
        at least ``min p``, and at most ``max p`` more than the largest of ``U U'`` (Weyl).
        The form is ``min_z sum((values - U z)^2 / p) + z'z``, a sum of squares.
        """
        if len(self.A):
            return None
        pivots, rows = self.pivots.squeeze((0, 2)), self.W
        crossed = rows.T @ rows
        largest = np.max(pivots) + np.max(np.linalg.eigvalsh(crossed), initial=0.0)
        if not np.min(pivots) > tolerance * largest:
            return None
        scaled = rows / pivots[:, None]
        nearest = scipy.linalg.solve(
            np.eye(len(crossed)) + scaled.T @ rows, scaled.T @ values, assume_a="pos"
        )
        beside = values - rows @ nearest
        return float(np.sum(beside * beside / pivots) + nearest @ nearest)

    def overlap(self, other: Arrow) -> float:
        """``sum |inverse| |other|`` over the arrow's entries, the only ones ``other`` has."""
        border, strip, levels = (
            float(np.sum(np.abs(mine) * np.abs(theirs)))
            for mine, theirs in ((self.A, other.A), (self.C, other.C), (self.d, other.d))
        )
        return border + 2.0 * strip + levels


@dataclass(frozen=True, eq=False)
class ArrowProduct(_Kept):
    """An arrow's inverse times another arrow of the same levels."""

    inverse: ArrowInverse
    matrix: Arrow

    @property
    def shape(self) -> tuple[int, int]:
        return self.matrix.shape

    def diagonal(self) -> NDArray:
        ours, theirs = self.inverse, self.matrix
        entries = theirs._with(ours.A * theirs.A, ours.C * theirs.C, ours.d * theirs.d)
        return entries.column_totals()

    def trace(self) -> float:
        return float(np.sum(self.diagonal()))

    def square_trace(self, columns: slice) -> float:
        """``tr((M M)_JJ)`` for this ``M`` at the coefficients ``columns``, ``J``."""
        every = slice(None)
        down = self.inverse @ self.matrix[every, columns]
        across = self.matrix @ self.inverse[every, columns]
        return float(np.sum(down * across))

    def _form(self) -> NDArray:
        return frozen(self.inverse @ self.matrix.toarray())


@dataclass(frozen=True)
class _Transpose:
    basis: ArrowBasis

    def __matmul__(self, values: NDArray) -> NDArray:
        return self.basis._onto(values)


@dataclass(frozen=True, eq=False)
class ArrowBasis(_Kept):
    """A basis ``N`` of some directions of an arrow's border beside every level of some effects.

    Its columns are ``border``'s, then the unit vectors of the levels of each effect in ``effects``.
    An arrow in its coordinates, ``N' M N``, is an arrow again, or where it holds no level an array.
    """

    border: NDArray
    small_indices: NDArray
    structured_indices: NDArray
    effects: tuple[int, ...]

    @property
    def _held(self) -> NDArray:
        """The coefficients of the levels it holds."""
        return self.structured_indices[list(self.effects)].ravel()

    @property
    def shape(self) -> tuple[int, int]:
        rows, columns = self.border.shape
        return rows + self.structured_indices.size, columns + self._held.size

    @property
    def levels(self) -> tuple[slice, ...]:
        """Each effect's, held or not."""
        return _runs(self.structured_indices)

    @property
    def T(self) -> _Transpose:
        return _Transpose(self)

    def __abs__(self) -> ArrowBasis:
        return replace(self, border=np.abs(self.border))

    def __matmul__(self, values: NDArray) -> NDArray:
        if len(values) != self.shape[1]:
            raise ValueError("values do not match the basis")
        count = self.border.shape[1]
        product = np.zeros((self.shape[0], *values.shape[1:]))
        product[self.small_indices] = self.border @ values[:count]
        product[self._held] = values[count:]
        return product

    def _onto(self, values: NDArray) -> NDArray:
        """``N' values``."""
        if len(values) != self.shape[0]:
            raise ValueError("values do not match the basis")
        return np.concatenate((self.border.T @ values[self.small_indices], values[self._held]))

    def congruence(self, matrix: Arrow) -> Matrix:
        """``N' M N``."""
        border = self.border.T @ matrix.A @ self.border
        border = _read_only(0.5 * (border + border.T))
        if not self.effects:
            return border
        held, count = list(self.effects), matrix.d.shape[1]
        starts = len(border) + count * np.arange(len(held))
        return Arrow.at(border, matrix.C[held] @ self.border, matrix.d[held][..., held], starts)

    def lifted(self, inverse: Matrix) -> ArrowInverse:
        """``N G N'`` for an inverse ``G`` in these coordinates: an arrow's where they hold a level."""
        effects, count = self.structured_indices.shape
        strip = np.zeros((effects, count, len(self.border)))
        own = np.zeros((effects, count, effects))
        if self.effects:
            held = list(self.effects)
            small, columns = inverse.A, inverse.W
            strip[held] = inverse.C @ self.border.T
            own[np.ix_(held, range(count), held)] = inverse.P
        else:
            small = inverse  # of any rank, its root's rounding each coefficient's own
            size = np.sqrt(np.diagonal(small))
            size = np.where(size > 0.0, size, 1.0)
            values, vectors = np.linalg.eigh(small / np.outer(size, size))
            columns = size[:, None] * vectors * np.sqrt(np.maximum(values, 0.0))
        border = self.border @ small @ self.border.T
        return ArrowInverse(
            0.5 * (border + border.T),
            strip,
            self.small_indices,
            self.structured_indices,
            W=self @ columns,
            P=own,
        )

    def images(self, transform: Callable[[NDArray], NDArray]) -> ArrowBasis:
        """An orthonormal basis of the columns' images under ``transform``.

        It scales a level by itself and takes the border's columns to others of the border.
        """
        columns = np.zeros((self.shape[0], self.border.shape[1]))
        columns[self.small_indices] = self.border
        return replace(self, border=np.linalg.qr(transform(columns)[self.small_indices])[0])

    def _form(self) -> NDArray:
        _Blocks.conversions += bool(self.effects)
        return frozen(self @ np.eye(self.shape[1]))


@dataclass(frozen=True, eq=False)
class _Factor:
    """The Cholesky factor of ``matrix``, its levels eliminated before its border.

    ``whitening`` changes each level's coordinates to ones where its block is the identity and the
    strip is ``strip``, so the border's Schur complement is ``A - strip' strip``.
    """

    matrix: Arrow
    whitening: NDArray
    strip: NDArray
    border: NDArray  # the Schur complement's lower factor

    @classmethod
    def of(cls, matrix: Arrow) -> _Factor | None:
        """The factor, None where a pivot is not positive: the border's own are the quicker to try."""
        whitening = _whitening(matrix.d)
        if whitening is None:
            return None
        q = len(matrix.A)
        if q == 0:
            return cls(matrix, whitening, _times(whitening, matrix.C), np.empty((0, 0), order="F"))
        potrf = scipy.linalg.get_lapack_funcs("potrf", (matrix.A,))
        if potrf(matrix.A, lower=1)[1]:
            return None
        strip = _times(whitening, matrix.C)
        syrk = scipy.linalg.get_blas_funcs("syrk", (matrix.A,))
        rows = strip.reshape(matrix.structured_indices.size, q)
        schur = syrk(-1.0, rows.T, beta=1.0, c=np.asfortranarray(matrix.A), lower=1)
        border, info = potrf(schur, lower=1, clean=1)
        return None if info else cls(matrix, whitening, strip, np.asfortranarray(border))

    @property
    def log_determinant(self) -> float:
        levels, border = _diagonals(self.whitening), np.diag(self.border)
        return 2.0 * float(np.sum(np.log(border)) - np.sum(np.log(levels)))

    def inverse_bound(self) -> float:
        """A bound on the inverse's norm, where the matrix's diagonal is ones: its trace, for one effect.

        The inverse is ``T' M^-1 T``, ``T`` the whitening and ``M`` the whitened matrix, whose
        ``strip' strip`` is ``A`` less the border's Schur complement. Its norm is within
        ``M^-1``'s trace times the largest of ``T``'s blocks squared.
        """
        levels, small = self.matrix.structured_indices.size, len(self.border)
        border = self.matrix.A + np.eye(small)
        solved = scipy.linalg.cho_solve((self.border, True), border, check_finite=False)
        largest = np.max(np.sum(self.whitening**2, axis=(0, 2)))
        return float((levels - small + np.trace(solved)) * largest)

    @cached_property
    def _whitening_t(self) -> NDArray:
        return _native(self.whitening.T)

    def solve(self, rhs: NDArray) -> NDArray:
        small, large = self.matrix.small_indices, self.matrix.structured_indices
        forward = _times(self.whitening, rhs[large])
        solved = np.empty(rhs.shape, dtype=np.float64)
        if rhs.ndim in (1, 2) and rhs.dtype == np.float64 and self.strip.flags.c_contiguous:
            n_large, q = large.size, len(self.border)
            strip_2d = self.strip.reshape(n_large, q)
            fwd_2d = (
                forward.reshape(n_large)
                if rhs.ndim == 1
                else forward.reshape(n_large, rhs.shape[1])
            )
            rhs_small = rhs[small] - np.dot(strip_2d.T, fwd_2d)
            solved[small] = (
                rhs_small
                if q == 0
                else scipy.linalg.cho_solve((self.border, True), rhs_small, check_finite=False)
            )
            projected = np.dot(strip_2d, solved[small]).reshape(forward.shape)
        else:
            solved[small] = scipy.linalg.cho_solve(
                (self.border, True),
                rhs[small] - np.tensordot(self.strip, forward, ((0, 1), (0, 1))),
                check_finite=False,
            )
            projected = self.strip @ solved[small]
        solved[large] = _times(self._whitening_t, forward - projected)
        return solved

    @cached_property
    def inverse(self) -> ArrowInverse:
        small, large = self.matrix.small_indices, self.matrix.structured_indices
        q = len(self.border)
        if q == 0:
            return ArrowInverse(
                np.empty((0, 0), dtype=np.float64),
                np.empty(self.strip.shape, dtype=np.float64),
                small,
                large,
                W=np.empty((len(self.matrix), 0), dtype=np.float64),
                P=self.whitening.T,
            )
        triangle, info = scipy.linalg.get_lapack_funcs("potri", (self.border,))(
            self.border, lower=1
        )
        if info:
            raise np.linalg.LinAlgError("inverse of a singular Cholesky factor")
        border = np.tril(triangle) + np.tril(triangle, -1).T
        n_large = large.size
        columns = np.empty((len(self.matrix), q))
        root = scipy.linalg.get_lapack_funcs("trtri", (self.border,))(self.border, lower=1)[0].T
        whitened_strip = _times(self._whitening_t, self.strip)
        spread = (-np.dot(whitened_strip.reshape(n_large, q), root)).reshape(self.strip.shape)
        columns[small], columns[large] = root, spread
        inverse_strip = np.dot(spread.reshape(n_large, q), root.T).reshape(self.strip.shape)
        return ArrowInverse(border, inverse_strip, small, large, W=columns, P=self.whitening.T)


class ArrowRank(RankDecomposition, _Kept):
    """An arrow's decomposition, full-rank except for zero border columns; ``cholesky_factor`` is its :class:`_Factor`.

    Zero columns carry a ``1`` on the factor's diagonal and ``0`` in ``column_scale``.
    """

    cholesky_factor: Any

    @property
    def _units(self) -> NDArray:
        """Return ``column_scale``, with ``inf`` on zero columns so solves map them to zero."""
        return np.where(self.column_scale > 0.0, self.column_scale, np.inf)

    def equilibrated(self, matrix: Arrow) -> Arrow:
        """Return ``matrix`` in the decomposition's equilibrated units, with ``1`` on zero-column diagonals."""
        out = np.asarray(self.structural_aliases)
        return matrix.raised(1.0 * out).scaled(np.where(out, 1.0, self.column_scale))

    def solve(self, rhs: Matrix) -> Any:
        """``M^-1 rhs``, an :class:`ArrowProduct` for an arrow."""
        if isinstance(rhs, Arrow):
            return ArrowProduct(self.pseudo_inverse(), rhs)
        rhs = np.asarray(rhs, dtype=np.float64)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.width:
            raise ValueError("rhs width does not match decomposition")
        scale = self._units.reshape((-1,) + (1,) * (rhs.ndim - 1))
        return self.cholesky_factor.solve(rhs / scale) / scale

    def pseudo_inverse(self) -> Any:
        """The inverse, an :class:`ArrowInverse`."""
        inverse, units = self.cholesky_factor.inverse, self._units
        small = units[inverse.small_indices]
        large = units[inverse.structured_indices][..., None]
        return replace(
            inverse,
            A=inverse.A / np.outer(small, small),
            C=inverse.C / (large * small),
            W=inverse.W / units[:, None],
            P=inverse.P / large,
        )

    def _clears(self, floor: float) -> bool:
        """Whether the equilibrated matrix's smallest eigenvalue is proved past ``floor``.

        By ``rank._shifted_cholesky_clears``'s completed Cholesky, in the arrow's order.
        """
        matrix = self.cholesky_factor.matrix
        lowered = _lowered_diagonal(matrix.diagonal(), floor)
        return lowered is not None and _Factor.of(matrix.with_diagonal(lowered)) is not None

    def certified(self, formation_bound: float) -> RankDecomposition | None:
        """This rank, certified against the forming of its matrix; None where that is unproved."""
        matrix = self.cholesky_factor.matrix
        norm = float(np.max(abs(matrix).column_totals()))
        return _certified_past_formation(
            self, norm, self._clears, formation_bound, SHARED_RANK_POLICY
        )

    def inverse_norm_bound(self) -> float | None:
        """A proved bound on the equilibrated inverse's spectral norm; None where there is none.

        The Frobenius norm of the inverse, its levels' blocks included, is no smaller. A Cholesky
        proves the smallest eigenvalue past 0.99 of that norm's reciprocal.
        """
        inverse = self.cholesky_factor.inverse
        squares = np.sum(inverse.A**2) + 2.0 * np.sum(inverse.C**2)
        effects = range(len(inverse.levels))
        squares += sum(inverse.level_squares(a, b) for a in effects for b in effects)
        floor = 0.99 / float(np.sqrt(squares))
        return float(np.nextafter(1.0 / floor, np.inf)) if self._clears(floor) else None

    def estimability_only(self) -> RankDecomposition:
        held: dict[str, Any] = {field.name: getattr(self, field.name) for field in fields(self)}
        held["cholesky_factor"] = None
        return RankDecomposition(**held)

    def condition_estimate(self) -> float:
        """``rank.decompose_gram``'s estimate of the condition number: Hager and Higham's.

        The inverse's 1-norm, by solves (Higham, ACM Trans. Math. Softw. 14(4), 1988).
        """
        from scipy.sparse.linalg import aslinearoperator, onenormest

        factor = self.cholesky_factor
        inverse = SimpleNamespace(
            shape=factor.matrix.shape, dtype=np.float64, matvec=factor.solve, rmatvec=factor.solve
        )
        norm = float(np.max(abs(factor.matrix).column_totals()))
        return float(np.sqrt(norm * onenormest(aslinearoperator(inverse), t=1)))

    def _form(self) -> RankDecomposition:
        """The decomposition of the same matrix as a full array, with this one's certificate."""
        out = np.asarray(self.structural_aliases)
        matrix = self.cholesky_factor.matrix.raised(-1.0 * out)
        matrix = matrix.scaled(1.0 / np.where(out, 1.0, self.column_scale))
        rank = decompose_gram(matrix.toarray(), validated=True)
        return replace(rank, grey_subspace=self.grey_subspace)


def _equilibrated(matrix: Arrow) -> tuple[NDArray, Arrow, float]:
    """``(scale, matrix scaled to a unit diagonal, its 1-norm)`` for a positive diagonal."""
    scale = np.sqrt(matrix.diagonal())
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if matrix.C.dtype == np.float64 and matrix.C.ndim == 3 and scale.dtype == np.float64:
            small, large = scale[matrix.small_indices], scale[matrix.structured_indices]
            if matrix.C.shape != (*large.shape, small.size):
                raise ValueError(
                    f"arrow strip shape {matrix.C.shape} does not match ({large.shape}, {small.size})"
                )
            border = matrix.A / np.outer(small, small)
            d = matrix.d / (large[..., None] * large.T)
            strip, small_c, large_c = _scale_strip_and_abs_totals(
                _native(matrix.C), _native(large), _native(small)
            )
            equilibrated = matrix._with(border, strip, d)
            tot_small = np.sum(np.abs(border), axis=0) + small_c
            tot_large = np.sum(np.abs(d), axis=2) + large_c
            norm = float(np.maximum(np.max(tot_small, initial=0.0), np.max(tot_large, initial=0.0)))
            return scale, equilibrated, norm
        equilibrated = matrix.scaled(scale)
        return scale, equilibrated, float(np.max(abs(equilibrated).column_totals()))


def proved_indefinite(matrix: Arrow) -> bool:
    """Whether ``rank.decompose_gram`` refuses ``matrix`` as materially indefinite, by a proof.

    Its diagonal's (``rank._diagonal_refusal``), or the breakdown of a lifted Cholesky
    (``rank._cholesky_proves_indefinite``).
    """
    diagonal = matrix.diagonal()
    if _materially_negative_diagonal(diagonal):
        return True
    if not np.all(diagonal > 0.0):
        beside = matrix.raised(-diagonal).row_maxima()
        return bool(np.any(beside[diagonal <= 0.0] > 0.0))
    _scale, equilibrated, norm = _equilibrated(matrix)
    lift = _indefinite_lift(norm, len(matrix))
    return lift < 1.0 and _Factor.of(equilibrated.raised(np.full(len(matrix), lift))) is None


def decompose_arrow(matrix: Arrow, *, residual_tol: float = 1e-6) -> ArrowRank | None:
    """``matrix``'s decomposition where it is safely positive definite; None where the dense code decides.

    ``rank.decompose_gram``'s Cholesky shortcut: equilibrated, the matrix must factor, its
    smallest eigenvalue, at least ``1 / inverse_bound()``, must clear the full-rank floor, and a
    probe must solve to ``residual_tol``. Zero border columns (such as a separated level) are
    excluded as structural aliases via a unit diagonal placeholder.
    """
    policy = SHARED_RANK_POLICY
    out = matrix.diagonal() == 0.0
    if np.any(out):
        if np.any(out[matrix.structured_indices]) or np.any(matrix.row_maxima()[out]):
            return None
        matrix = matrix.raised(1.0 * out)
    if not np.all(matrix.diagonal() > 0.0):
        return None
    scale, equilibrated, norm = _equilibrated(matrix)
    width = len(scale)
    factor: Any = _Factor.of(equilibrated)
    if factor is None:
        return None
    bar = _eigensolver_relative_bar(width)
    smallest = 1.0 / factor.inverse_bound()
    if not smallest > max(policy.certification_band * policy.gram_rcond, bar) * norm:
        return None
    probe = np.arange(1.0, width + 1.0)
    residual = np.linalg.norm(equilibrated @ factor.solve(probe) - probe)
    if not residual <= residual_tol * np.linalg.norm(probe):
        return None
    dropped = np.flatnonzero(out)
    null = np.zeros((width, len(dropped)))
    null[dropped, np.arange(len(dropped))] = 1.0
    return ArrowRank(
        policy_version=policy.version,
        method="cholesky",
        column_scale=_freeze(np.where(out, 0.0, scale)),
        active_columns=_freeze(np.flatnonzero(~out), dtype=int),
        rank=width - len(dropped),
        pre_truncation_condition=float(np.sqrt(norm / smallest)),
        cutoff=max(policy.gram_rcond, bar) * norm,
        rank_truncated=len(dropped) > 0,
        used_svd_fallback=False,
        resolution_limited=False,
        log_pdet=factor.log_determinant + 2.0 * float(np.sum(np.log(scale))),
        cholesky_factor=factor,
        parameter_null_basis=_freeze(null),
        structural_aliases=_freeze(out, dtype=bool),
    )


def is_positive_definite(matrix: Arrow) -> bool:
    """Whether a Cholesky factor of ``matrix`` completes."""
    return is_finite(matrix) and _Factor.of(matrix) is not None


# Questions asked of an array or of an arrow.


def by_blocks(value: Any) -> bool:
    """Whether something is kept by its blocks, and reads in full only when asked to."""
    return isinstance(value, _Kept)


def levels_of(matrix: Matrix) -> tuple[slice, ...]:
    """The levels of an arrow or of its inverse, each effect's; none for an array."""
    return matrix.levels if isinstance(matrix, _Blocks) else ()


def tied_entries(matrix: Matrix, rows: slice, columns: slice) -> NDArray:
    """The entry that ties each of some coefficients to the one in its place among others."""
    levels = levels_of(matrix)
    if rows in levels and columns in levels:
        return matrix.d[levels.index(rows), :, levels.index(columns)]
    return np.diagonal(matrix[rows, columns])


def is_finite(matrix: Matrix) -> bool:
    if isinstance(matrix, ArrowProduct):
        return is_finite(matrix.inverse) and is_finite(matrix.matrix)
    parts = (matrix.A, matrix.C, matrix.d) if isinstance(matrix, _Blocks) else (matrix,)
    return all(bool(np.all(np.isfinite(part))) for part in parts)


def same_matrix(left: Matrix, right: Matrix) -> bool:
    """Whether two matrices, kept the same way, are equal to the bit."""
    if isinstance(left, _Blocks) and isinstance(right, _Blocks):
        return left.levels == right.levels and all(
            np.array_equal(getattr(left, part), getattr(right, part)) for part in "ACd"
        )
    return np.array_equal(left, right)


def add_block(target: NDArray | ArrowSum, rows: slice, columns: slice, value: NDArray) -> None:
    """Add ``value`` at ``rows`` by ``columns`` of a symmetric sum, and its mirror if off its diagonal.

    A vector is a diagonal: an entry for each pair of the rows and columns in turn.
    """
    if isinstance(target, ArrowSum):
        target.add(rows, columns, value)
        return
    at, to = (np.r_[rows], np.r_[columns]) if value.ndim == 1 else (rows, columns)
    target[at, to] += value
    if rows != columns:
        target[to, at] += value.T


def row_maxima(matrix: Matrix) -> NDArray:
    """The largest magnitude in each row."""
    if isinstance(matrix, Arrow):
        return matrix.row_maxima()
    return np.max(np.abs(matrix), axis=1, initial=0.0)


def row_counts(matrix: Matrix) -> NDArray:
    """The nonzeros in each row."""
    if isinstance(matrix, Arrow):
        if matrix.C.dtype == np.float64 and matrix.C.ndim == 3:
            totals = np.empty(len(matrix), dtype=np.float64)
            small_c, large_c = _strip_row_counts(_native(matrix.C))
            totals[matrix.small_indices] = np.count_nonzero(matrix.A, axis=0) + small_c
            totals[matrix.structured_indices] = np.count_nonzero(matrix.d, axis=2) + large_c
            return totals
        present = matrix._with(matrix.A != 0.0, matrix.C != 0.0, matrix.d != 0.0)
        return present.column_totals()
    return np.count_nonzero(matrix, axis=1)


def raised(matrix: Matrix, diagonal: NDArray) -> Matrix:
    """``matrix`` with ``diagonal`` added to its own."""
    if isinstance(matrix, Arrow):
        return matrix.raised(diagonal)
    system = matrix.copy()
    system[np.diag_indices_from(system)] += diagonal
    return system


def scaled(matrix: Matrix, units: NDArray) -> Matrix:
    """Entry ``(i, j)`` over ``units[i] units[j]``."""
    return matrix.scaled(units) if isinstance(matrix, Arrow) else matrix / np.outer(units, units)


def block_at(columns: NDArray) -> tuple[Any, ...]:
    """Return a 2D index for the principal block on ``columns``: slices when contiguous, else ``np.ix_``."""
    if len(columns) and np.all(np.diff(columns) == 1):
        run = slice(int(columns[0]), int(columns[-1]) + 1)
        return run, run
    return np.ix_(columns, columns)


def with_block(matrix: Matrix, columns: NDArray, block: NDArray) -> Matrix:
    """Return ``matrix`` with ``block`` added on ``columns`` (none in an arrow's structured levels)."""
    arrow = isinstance(matrix, Arrow)
    at = np.searchsorted(matrix.small_indices, columns) if arrow else columns
    raised = np.array(matrix.A if arrow else matrix)
    raised[block_at(at)] += block
    return matrix._with(raised, matrix.C, matrix.d) if arrow else raised


def turned(matrix: Matrix, columns: NDArray, turn: NDArray, added: NDArray | float = 0.0) -> Matrix:
    """Return ``T' (matrix + B) T`` for a block change of basis on ``columns``.

    ``T`` is the identity except for ``turn`` on ``columns`` (none of which may
    lie in an arrow's structured block), and ``B`` is zero except for ``added``
    on ``columns`` (ignored when ``matrix`` is an ``ArrowInverse``).
    """
    if isinstance(matrix, ArrowInverse):
        root = np.array(matrix.W)
        root[columns] = turn.T @ matrix.W[columns]
        return _of_root(matrix, root)
    arrow = isinstance(matrix, Arrow)
    at = np.searchsorted(matrix.small_indices, columns) if arrow else columns

    def right(part: NDArray) -> NDArray:
        found = np.array(part)
        found[..., at] = part[..., at] @ turn
        return found

    small = np.array(matrix.A if arrow else matrix)
    small[np.ix_(at, at)] += added
    small = right(right(small).T).T
    small = 0.5 * (small + small.T)
    return matrix._with(small, right(matrix.C), matrix.d) if arrow else small


def frobenius_norm(matrix: Matrix) -> float:
    if isinstance(matrix, Arrow):
        parts = (np.linalg.norm(part) for part in (matrix.A, matrix.C, matrix.C, matrix.d))
        return float(np.linalg.norm(np.fromiter(parts, dtype=np.float64)))
    return float(np.linalg.norm(matrix, ord="fro"))


def principal_block(matrix: Matrix, columns: slice) -> Matrix:
    """The block of a run of coefficients, its rows contiguous."""
    if isinstance(matrix, ArrowInverse):
        return matrix.principal(columns)
    if isinstance(matrix, ArrowProduct):
        return (matrix.inverse @ matrix.matrix[:, columns])[columns]
    return np.ascontiguousarray(matrix[columns, columns])


def _of_root(inverse: ArrowInverse, root: NDArray) -> ArrowInverse:
    """Return ``inverse`` rebuilt from the square-root factor ``root``."""
    small, large = root[inverse.small_indices], root[inverse.structured_indices]
    return replace(inverse, A=small @ small.T, C=large @ small.T, W=root)


def without(inverse: Matrix, columns: NDArray) -> Matrix:
    """Return the inverse of ``H`` with ``columns`` removed, zeroed at those entries.

    Computes ``C - C_T' C_TT^+ C_T`` from ``C = H^-1``, skipping columns already
    dropped from ``H`` (zero diagonal) and handling dependent columns once.
    ``columns`` must not include any structured level column of an ``ArrowInverse``.
    """
    columns = columns[inverse.diagonal()[columns] > 0.0]
    scale = np.sqrt(inverse.diagonal()[columns])
    if isinstance(inverse, ArrowInverse):  # Project W off its scaled rows at columns.
        across = scipy.linalg.orth((inverse.W[columns] / scale[:, None]).T)
        root = inverse.W - (inverse.W @ across) @ across.T
        root[columns] = 0.0
        return _of_root(inverse, root)
    rows = inverse[columns] / scale[:, None]
    left = inverse - rows.T @ np.linalg.pinv(rows[:, columns] / scale, hermitian=True) @ rows
    left[columns], left[:, columns] = 0.0, 0.0
    return left


def quadratic_form(matrix: Matrix, values: NDArray) -> float:
    """``values' M values``."""
    if isinstance(matrix, Arrow):
        return float(values @ (matrix @ values))
    return float(values @ matrix @ values)


def row_forms(matrix: Matrix) -> Callable[[Any], NDArray]:
    """``x' M x`` of each row ``x`` of some ``DesignRows``.

    An arrow's inverse of one effect is ``W W' + D``, ``D`` its pivots: ``|x' W|^2 + sum(D x^2)``.
    """
    if not isinstance(matrix, ArrowInverse):
        return lambda rows: rows.quadratic_forms(matrix)
    own = np.zeros(len(matrix))
    own[matrix.structured_indices] = matrix.pivots.squeeze(2)

    def forms(rows: Any) -> NDArray:
        product = rows @ matrix.W
        return rows.squares() @ own + np.einsum("ij,ij->i", product, product)

    return forms


def retained_form(matrix: Matrix, values: NDArray, tolerance: float) -> tuple[float, int]:
    """``values' M^+ values`` and the rank of ``M^+``: the eigenvalues past ``tolerance`` of the largest."""
    if isinstance(matrix, ArrowInverse):
        if not np.any(matrix.diagonal()):  # a semidefinite matrix of zeros
            return 0.0, 0
        form = matrix.definite_form(values, tolerance)
        if form is not None:
            return form, len(values)
        matrix = matrix.toarray()
    eigenvalues, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    cutoff = tolerance * max(float(np.max(eigenvalues, initial=0.0)), 0.0)
    keep = eigenvalues > cutoff
    projected = vectors[:, keep].T @ values
    return float(np.sum(projected**2 / eigenvalues[keep])), int(np.count_nonzero(keep))


def square_trace(matrix: Matrix, columns: slice) -> float:
    """``tr((M M)_JJ)`` at the coefficients ``columns``, ``J``."""
    if isinstance(matrix, ArrowProduct):
        return matrix.square_trace(columns)
    return float(np.einsum("ij,ji->", matrix[columns, :], matrix[:, columns]))


def largest_column_norm(matrix: Matrix) -> float:
    if isinstance(matrix, Arrow):
        squares = matrix._with(matrix.A**2, matrix.C**2, matrix.d**2)
        return float(np.sqrt(np.max(squares.column_totals())))
    return float(np.max(np.linalg.norm(matrix, axis=0), initial=0.0))


__all__ = [
    "Arrow",
    "ArrowBasis",
    "ArrowInverse",
    "ArrowProduct",
    "ArrowRank",
    "ArrowSum",
    "Matrix",
    "add_block",
    "by_blocks",
    "decompose_arrow",
    "frobenius_norm",
    "in_full",
    "is_finite",
    "is_positive_definite",
    "kept",
    "largest_column_norm",
    "levels_of",
    "principal_block",
    "proved_indefinite",
    "quadratic_form",
    "row_forms",
    "raised",
    "reads_in_full",
    "retained_form",
    "row_counts",
    "row_maxima",
    "same_matrix",
    "scaled",
    "square_trace",
    "tied_entries",
]
