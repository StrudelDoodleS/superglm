"""A symmetric matrix that is diagonal on the levels of one large factor: an arrow.

No row has two levels of a factor, so a random effect's block of a penalized curvature is
diagonal. With the levels first,

    H = [[diag(d), C], [C', A]],

``C`` the strip that ties each level to the other coefficients and ``A`` those coefficients'
border. Eliminating the levels first leaves the border's Schur complement ``A - C' diag(d)^-1 C``,
which is all a Cholesky fills in: ``L q^2`` operations for ``L`` levels beside ``q`` other
coefficients, where the whole matrix takes ``(L + q)^3 / 3`` (Bates, Alday and Kokandakar, arXiv
2505.11674, sec. 3.3). Its inverse is read by blocks, from the Schur complement's (Melsen et al.,
arXiv 2610.16671, sec. 3.6).

:class:`Arrow` is the matrix, :class:`ArrowSum` the blocks of one as they are formed,
:class:`ArrowRank` its decomposition, :class:`ArrowInverse` its inverse and :class:`ArrowBasis` a
subspace that holds all of the levels or none. They answer what their readers ask of an array:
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

import threading
from collections.abc import Callable, Iterator, Sequence
from copy import copy
from dataclasses import dataclass, fields, replace
from functools import cached_property
from types import SimpleNamespace
from typing import Any

import numpy as np
import scipy.linalg
import scipy.sparse
from numpy.typing import NDArray

from superglm._row_arrays import frozen
from superglm.solvers._structured.operators import SymmetricBlockOperator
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


class _Blocks(_Kept):
    """Reading a matrix kept as border, strip and levels (``A``, ``C``, ``d``) as an array is read."""

    A: NDArray
    C: NDArray
    d: NDArray
    small_indices: NDArray
    structured_indices: NDArray
    shape: tuple[int, int]
    ndim = 2
    # Arrays formed of levels by levels, of any arrow or inverse: a fit that keeps one forms none.
    conversions = 0

    def _level_block(self, rows: NDArray, columns: NDArray) -> NDArray:
        """The entries between two lists of levels."""
        raise NotImplementedError

    @property
    def levels(self) -> slice:
        first = int(self.structured_indices[0])
        return slice(first, first + len(self.d))

    def __len__(self) -> int:
        return self.shape[0]

    def diagonal(self) -> NDArray:
        values = np.empty(len(self))
        values[self.small_indices] = np.diag(self.A)
        values[self.structured_indices] = self.d
        return values

    def _places(self, part: slice | NDArray) -> tuple[NDArray, NDArray]:
        """Whether each of some coefficients is a level, and its place among the levels or the others."""
        at = np.arange(len(self))[part if isinstance(part, slice) else np.ravel(part)]
        levels = self.levels
        own = (levels.start <= at) & (at < levels.stop)
        return own, np.where(own, at - levels.start, at - len(self.d) * (at >= levels.stop))

    def __getitem__(self, key: tuple[slice | NDArray, slice | NDArray]) -> NDArray:
        """The entries at two slices or lists (``np.ix_``) of coefficients, or single ones."""
        (row_is, row_at), (column_is, column_at) = map(self._places, key)
        block = np.empty((len(row_at), len(column_at)))
        block[np.ix_(~row_is, ~column_is)] = self.A[np.ix_(row_at[~row_is], column_at[~column_is])]
        block[np.ix_(row_is, ~column_is)] = self.C[np.ix_(row_at[row_is], column_at[~column_is])]
        block[np.ix_(~row_is, column_is)] = self.C[np.ix_(column_at[column_is], row_at[~row_is])].T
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


class Arrow(_Blocks, SymmetricBlockOperator):
    """A symmetric matrix by its border ``A``, strip ``C`` and level diagonal ``d``."""

    @classmethod
    def at(cls, border: NDArray, strip: NDArray, diagonal: NDArray, first: int) -> Arrow:
        """The arrow whose levels are the coefficients from ``first`` on: the blocks are its own to keep."""
        stop = first + len(diagonal)
        width = len(border) + len(diagonal)
        arrow = object.__new__(cls)
        others = np.concatenate((np.arange(first), np.arange(stop, width)))
        for name, value in (
            ("small_indices", _read_only(others)),
            ("structured_indices", _read_only(np.arange(first, stop))),
            ("shape", (width, width)),
        ):
            object.__setattr__(arrow, name, value)
        return arrow._with(border, strip, diagonal)

    def _with(self, border: NDArray, strip: NDArray, diagonal: NDArray) -> Arrow:
        """The arrow of these blocks at the same coefficients: the blocks are its own to keep."""
        arrow = copy(self)
        for name, block in (("A", border), ("C", strip), ("d", diagonal)):
            object.__setattr__(arrow, name, _read_only(np.asarray(block, dtype=np.float64)))
        return arrow

    def _level_block(self, rows: NDArray, columns: NDArray) -> NDArray:
        block = np.zeros((len(rows), len(columns)))
        shared, row, column = np.intersect1d(rows, columns, return_indices=True)
        block[row, column] = self.d[shared]
        return block

    def toarray(self) -> NDArray:
        _Blocks.conversions += 1
        small, large = self.small_indices, self.structured_indices
        full = np.zeros(self.shape)
        full[np.ix_(small, small)] = self.A
        full[np.ix_(large, small)] = self.C
        full[np.ix_(small, large)] = self.C.T
        full[large, large] = self.d
        return full

    def __matmul__(self, values: NDArray) -> NDArray:
        return self.matvec(values)

    def __add__(self, other: Arrow) -> Arrow:
        return self._with(self.A + other.A, self.C + other.C, self.d + other.d)

    def __abs__(self) -> Arrow:
        return self._with(np.abs(self.A), np.abs(self.C), np.abs(self.d))

    def raised(self, diagonal: NDArray) -> Arrow:
        """This matrix with ``diagonal`` added to its own."""
        border = self.A.copy()
        border[np.diag_indices_from(border)] += diagonal[self.small_indices]
        return self._with(border, self.C, self.d + diagonal[self.structured_indices])

    def scaled(self, units: NDArray) -> Arrow:
        """Entry ``(i, j)`` over ``units[i] units[j]``."""
        small, large = units[self.small_indices], units[self.structured_indices]
        return self._with(
            self.A / np.outer(small, small),
            self.C / np.outer(large, small),
            self.d / (large * large),
        )

    def column_totals(self) -> NDArray:
        """The sum of each column."""
        totals = np.empty(len(self))
        totals[self.small_indices] = np.sum(self.A, axis=0) + np.sum(self.C, axis=0)
        totals[self.structured_indices] = self.d + np.sum(self.C, axis=1)
        return totals

    def row_maxima(self) -> NDArray:
        """The largest magnitude in each row."""
        rows, strip = np.empty(len(self)), np.abs(self.C)
        rows[self.small_indices] = np.maximum(
            np.max(np.abs(self.A), axis=1, initial=0.0), np.max(strip, axis=0)
        )
        rows[self.structured_indices] = np.maximum(
            np.abs(self.d), np.max(strip, axis=1, initial=0.0)
        )
        return rows

    def entries(self) -> tuple[NDArray, ...]:
        """The nonzero rows, columns and values in row-major order (``_compensated._nonzero_entries``)."""
        small, large = self.small_indices, self.structured_indices
        row, column = np.nonzero(self.A)
        level, other = np.nonzero(self.C)
        own = np.flatnonzero(self.d)
        rows = np.concatenate((small[row], large[level], small[other], large[own]))
        columns = np.concatenate((small[column], small[other], large[level], large[own]))
        strip = self.C[level, other]
        values = np.concatenate((self.A[row, column], strip, strip, self.d[own]))
        order = np.lexsort((columns, rows))
        return tuple(_read_only(part[order]) for part in (rows, columns, values))


def _read_only(values: NDArray) -> NDArray:
    values.setflags(write=False)
    return values


class ArrowSum:
    """The blocks of an arrow of ``width`` coefficients, as an assembly adds them."""

    def __init__(self, width: int, levels: slice) -> None:
        self.levels = levels
        self.shape = (width, width)
        count = levels.stop - levels.start
        self._border = np.zeros((width - count, width - count))
        self._strip = np.zeros((count, width - count))
        self._diagonal = np.zeros(count)

    def _parts(self, columns: slice) -> Iterator[tuple[bool, slice, slice]]:
        """``columns`` split at the levels: ``(are levels, within columns, within the levels or border)``."""
        first, stop = self.levels.start, self.levels.stop
        bounds = ((0, first, 0), (first, stop, first), (stop, columns.stop, stop - first))
        for number, (low, high, shift) in enumerate(bounds):
            start, end = max(low, columns.start), min(high, columns.stop)
            if start < end:
                within = slice(start - columns.start, end - columns.start)
                yield number == 1, within, slice(start - shift, end - shift)

    def add(self, rows: slice, columns: slice, value: NDArray) -> None:
        """``value`` at ``rows`` by ``columns``; its mirror too, unless that block is its own."""
        own = rows == columns
        if value.ndim == 1:
            value = value if own and rows == self.levels else np.diag(value)
        for row_levels, row, at in self._parts(rows):
            for column_levels, column, to in self._parts(columns):
                if row_levels and column_levels:
                    self._diagonal[at] += value if value.ndim == 1 else np.diag(value[row, column])
                elif row_levels:
                    self._strip[at, to] += value[row, column]
                elif column_levels:
                    if not own:
                        self._strip[to, at] += value[row, column].T
                else:
                    self._border[at, to] += value[row, column]
                    if not own:
                        self._border[to, at] += value[row, column].T

    def arrow(self) -> Arrow:
        if not np.array_equal(self._border, self._border.T):
            raise RuntimeError("an arrow's border lost exact symmetry")
        return Arrow.at(self._border, self._strip, self._diagonal, self.levels.start)


@dataclass(frozen=True, eq=False)
class ArrowInverse(_Blocks):
    """An arrow's inverse: its border, strip and level diagonal; a block of levels when asked.

    The levels' block is ``diag(pivots) + spread spread'``, whose diagonal is ``d``, and the
    border ``root root'``; an arrow's own root is its triangular one, formed when asked.
    """

    A: NDArray
    C: NDArray
    d: NDArray
    small_indices: NDArray
    structured_indices: NDArray
    pivots: NDArray
    spread: NDArray
    root: NDArray | None = None

    @property
    def shape(self) -> tuple[int, int]:
        width = len(self.A) + len(self.d)
        return width, width

    def _level_block(self, rows: NDArray, columns: NDArray) -> NDArray:
        block = self.spread[rows] @ self.spread[columns].T
        shared, row, column = np.intersect1d(rows, columns, return_indices=True)
        block[row, column] += self.pivots[shared]
        return block

    def __matmul__(self, values: NDArray) -> NDArray:
        small, large = values[self.small_indices], values[self.structured_indices]
        product = np.empty(values.shape)
        product[self.small_indices] = self.A @ small + self.C.T @ large
        pivots = self.pivots.reshape((-1,) + (1,) * (values.ndim - 1))
        own = pivots * large + self.spread @ (self.spread.T @ large)
        product[self.structured_indices] = self.C @ small + own
        return product

    def level_squares(self) -> float:
        """The sum of the squares of the levels' block."""
        rows = np.sum(self.spread * self.spread, axis=1)
        crossed = self.spread.T @ self.spread
        return float(np.sum(self.pivots * (self.pivots + 2.0 * rows)) + np.sum(crossed * crossed))

    def levels_within(self, bound: float) -> bool:
        """Whether no eigenvalue of the levels' block reaches ``bound``.

        ``bound I - diag(pivots) - spread spread'`` is definite where an arrow is whose Schur
        complement it is: the levels' ``bound - pivots`` beside an identity, tied by ``spread``.
        """
        count = self.spread.shape[1]
        return is_positive_definite(
            Arrow.at(np.eye(count), self.spread, bound - self.pivots, count)
        )

    def level_trace(self, matrix: Arrow) -> tuple[float, float]:
        """``tr((M A)_LL)`` at the levels, ``M`` this inverse, and the size of its terms."""
        terms = (self.C * matrix.C, self.d * matrix.d)
        return (
            float(sum(np.sum(part) for part in terms)),
            float(sum(np.sum(np.abs(part)) for part in terms)),
        )

    def _border_columns(self) -> NDArray:
        """``W``, where the inverse is ``diag(pivots)`` at the levels and ``W W'``."""
        root = self.border_root()
        columns = np.empty((len(self), root.shape[1]))
        columns[self.small_indices] = root
        columns[self.structured_indices] = -self.spread
        return columns

    def product_traces(self, matrices: Sequence[Arrow]) -> NDArray:
        """``tr(M A_k M A_l)`` for every two of the matrices, ``M`` this inverse.

        With ``M = D + W W'`` it is ``tr(D A_k D A_l) + 2 tr(W' A_k D A_l W) + tr(W' A_k W W' A_l W)``,
        each an inner product of something of ``A_k``'s and the same of ``A_l``'s.
        """
        columns = self._border_columns()
        roots = np.sqrt(2.0 * self.pivots)[:, None]
        parts = []
        for matrix in matrices:
            image = matrix @ columns
            inner = columns.T @ image
            beside = roots * image[self.structured_indices]
            parts.append(np.concatenate((self.pivots * matrix.d, beside.ravel(), inner.ravel())))
        held = np.array(parts)
        return held @ held.T

    def relative_norm(self, matrix: Arrow) -> float:
        """The largest size of an eigenvalue of ``M A``, ``M`` this inverse, to a part in a thousand.

        Those of ``F' A F`` for ``F F' = M``, by Lanczos; no more than the Frobenius norm's bound.
        """
        from scipy.sparse.linalg import ArpackError, eigsh

        columns, roots = self._border_columns(), np.sqrt(self.pivots)
        count, levels = len(roots), self.structured_indices

        def times(values: NDArray) -> NDArray:
            moved = columns @ values[count:]
            moved[levels] += roots * values[:count]
            image = matrix @ moved
            return np.concatenate((roots * image[levels], columns.T @ image))

        width = count + columns.shape[1]
        operator = SimpleNamespace(shape=(width, width), matvec=times, dtype=np.float64)
        start = np.random.default_rng(0).standard_normal(width)
        try:
            largest = eigsh(operator, k=1, v0=start, tol=5e-4, return_eigenvectors=False)
        except ArpackError:
            return float(np.sqrt(self.product_traces([matrix])[0, 0]))
        return 1.001 * float(np.abs(largest[0]))

    def border_root(self) -> NDArray:
        if self.root is not None:
            return self.root
        return scipy.linalg.cholesky(self.A[::-1, ::-1], lower=True)[::-1, ::-1]

    def principal(self, columns: slice) -> Matrix:
        """The block of a run of coefficients: an inverse's again where the levels are in it."""
        within = (self.small_indices >= columns.start) & (self.small_indices < columns.stop)
        levels = self.levels
        if not columns.start <= levels.start <= levels.stop <= columns.stop:
            return self[columns, columns]
        return replace(
            self,
            A=self.A[np.ix_(within, within)],
            C=self.C[:, within],
            root=self.border_root()[within],
            small_indices=self.small_indices[within] - columns.start,
            structured_indices=self.structured_indices - columns.start,
        )

    def plus(self, root: NDArray) -> ArrowInverse:
        """This matrix and ``root root'``: ``root``'s columns beside the border's own."""
        small, large = root[self.small_indices], root[self.structured_indices]
        return replace(
            self,
            A=self.A + small @ small.T,
            C=self.C + large @ small.T,
            d=self.d + np.einsum("ij,ij->i", large, large),
            spread=np.hstack((self.spread, -large)),
            root=np.hstack((self.border_root(), small)),
        )

    @property
    def draw_width(self) -> int:
        """The standard normals that a draw reads: no fewer than the coefficients."""
        return max(len(self), len(self.d) + self.border_root().shape[1])

    def draws(self, normals: NDArray) -> NDArray:
        """A draw of ``N(0, M)`` from each row of ``draw_width`` standard normals.

        The others' from their own block ``A = R R'``, then each level's given theirs, whose
        covariance is ``diag(pivots)``.
        """
        root = self.border_root()
        beside = np.concatenate((self.small_indices, np.arange(len(self), normals.shape[1])))
        small = normals[:, beside[: root.shape[1]]]
        large = normals[:, self.levels]
        drawn = np.empty((len(normals), len(self)))
        drawn[:, self.small_indices] = small @ root.T
        drawn[:, self.levels] = large * np.sqrt(self.pivots) - small @ self.spread.T
        return drawn

    def definite_form(self, values: NDArray, tolerance: float) -> float | None:
        """``values' B^-1 values`` for the levels' block ``B = diag(p) + U U'``.

        None unless every eigenvalue of ``B`` is past ``tolerance`` of the largest: they are
        at least ``min p``, and at most ``max p`` more than the largest of ``U U'`` (Weyl).
        The form is ``min_z sum((values - U z)^2 / p) + z'z``, a sum of squares.
        """
        crossed = self.spread.T @ self.spread
        largest = np.max(self.pivots) + np.max(np.linalg.eigvalsh(crossed), initial=0.0)
        if len(self.A) or not np.min(self.pivots) > tolerance * largest:
            return None
        scaled = self.spread / self.pivots[:, None]
        nearest = scipy.linalg.solve(
            np.eye(len(crossed)) + scaled.T @ self.spread, scaled.T @ values, assume_a="pos"
        )
        beside = values - self.spread @ nearest
        return float(np.sum(beside * beside / self.pivots) + nearest @ nearest)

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
    """A basis ``N`` of some directions of an arrow's border beside every one of its levels, or none.

    Its columns are ``border``'s, then the levels' own unit vectors where ``whole``. An arrow in
    its coordinates, ``N' M N``, is an arrow again, or where it holds no level an array.
    """

    border: NDArray
    small_indices: NDArray
    structured_indices: NDArray
    whole: bool

    @property
    def shape(self) -> tuple[int, int]:
        count = len(self.structured_indices)
        rows, columns = self.border.shape
        return rows + count, columns + count * self.whole

    @property
    def levels(self) -> slice:
        first = int(self.structured_indices[0])
        return slice(first, first + len(self.structured_indices))

    @property
    def T(self) -> _Transpose:
        return _Transpose(self)

    def __abs__(self) -> ArrowBasis:
        return replace(self, border=np.abs(self.border))

    def __matmul__(self, values: NDArray) -> NDArray:
        if len(values) != self.shape[1]:
            raise ValueError("values do not match the basis")
        held = self.border.shape[1]
        product = np.zeros((self.shape[0], *values.shape[1:]))
        product[self.small_indices] = self.border @ values[:held]
        if self.whole:
            product[self.structured_indices] = values[held:]
        return product

    def _onto(self, values: NDArray) -> NDArray:
        """``N' values``."""
        if len(values) != self.shape[0]:
            raise ValueError("values do not match the basis")
        parts = [self.border.T @ values[self.small_indices]]
        if self.whole:
            parts.append(values[self.structured_indices])
        return np.concatenate(parts)

    def congruence(self, matrix: Arrow) -> Matrix:
        """``N' M N``."""
        border = self.border.T @ matrix.A @ self.border
        border = _read_only(0.5 * (border + border.T))
        if not self.whole:
            return border
        return Arrow.at(border, matrix.C @ self.border, matrix.d, len(border))

    def cross(self, matrix: Arrow, other: ArrowBasis) -> NDArray:
        """``N' M O`` for another basis ``O``, the levels in one of the two at most."""
        block = self.border.T @ matrix.A @ other.border
        if self.whole:
            block = np.vstack((block, matrix.C @ other.border))
        if other.whole:
            block = np.hstack((block, self.border.T @ matrix.C.T))
        return block

    def lifted(self, inverse: Matrix) -> ArrowInverse:
        """``N G N'`` for an inverse ``G`` in these coordinates: an arrow's where they hold the levels."""
        rows, held = self.border.shape
        count = len(self.structured_indices)
        if self.whole:
            small, root = inverse.A, inverse.border_root()
            strip, diagonal = inverse.C @ self.border.T, inverse.d
            pivots, spread = inverse.pivots, inverse.spread
        else:
            small = inverse  # of any rank, its root's rounding each coefficient's own
            size = np.sqrt(np.diagonal(small))
            size = np.where(size > 0.0, size, 1.0)
            values, vectors = np.linalg.eigh(small / np.outer(size, size))
            root = size[:, None] * vectors * np.sqrt(np.maximum(values, 0.0))
            strip, diagonal = np.zeros((count, rows)), np.zeros(count)
            pivots, spread = diagonal, np.zeros((count, held))
        border = self.border @ small @ self.border.T
        return ArrowInverse(
            0.5 * (border + border.T),
            strip,
            diagonal,
            self.small_indices,
            self.structured_indices,
            pivots,
            spread,
            self.border @ root,
        )

    def images(self, transform: Callable[[NDArray], NDArray]) -> ArrowBasis:
        """An orthonormal basis of the columns' images under ``transform``.

        It scales a level by itself and takes the border's columns to others of the border.
        """
        columns = np.zeros((self.shape[0], self.border.shape[1]))
        columns[self.small_indices] = self.border
        return replace(self, border=np.linalg.qr(transform(columns)[self.small_indices])[0])

    def _form(self) -> NDArray:
        _Blocks.conversions += self.whole
        return frozen(self @ np.eye(self.shape[1]))


@dataclass(frozen=True, eq=False)
class _Factor:
    """The Cholesky factor of ``matrix``, its levels eliminated before its border."""

    matrix: Arrow
    roots: NDArray  # of the level pivots
    strip: NDArray  # C / roots
    border: NDArray  # the lower factor of A - strip' strip

    @classmethod
    def of(cls, matrix: Arrow) -> _Factor | None:
        """The factor, None where a pivot is not positive: the border's own are the quicker to try."""
        potrf = scipy.linalg.get_lapack_funcs("potrf", (matrix.A,))
        if not np.all(matrix.d > 0.0) or potrf(matrix.A, lower=1)[1]:
            return None
        roots = np.sqrt(matrix.d)
        strip = matrix.C / roots[:, None]
        syrk = scipy.linalg.get_blas_funcs("syrk", (matrix.A,))
        schur = syrk(-1.0, strip.T, beta=1.0, c=np.asfortranarray(matrix.A), lower=1)
        border, info = potrf(schur, lower=1, clean=1)
        return None if info else cls(matrix, roots, strip, np.asfortranarray(border))

    @property
    def log_determinant(self) -> float:
        pivots = np.concatenate((self.roots, np.diag(self.border)))
        return 2.0 * float(np.sum(np.log(pivots)))

    def inverse_trace_at_unit_levels(self) -> float:
        """The inverse's trace, where every entry of ``d`` is one: ``C'C`` is then ``A`` less the
        border's Schur complement."""
        levels, small = self.strip.shape
        border = self.matrix.A + np.eye(small)
        solved = scipy.linalg.cho_solve((self.border, True), border, check_finite=False)
        return levels - small + float(np.trace(solved))

    def solve(self, rhs: NDArray) -> NDArray:
        small, large = self.matrix.small_indices, self.matrix.structured_indices
        roots = self.roots.reshape((-1,) + (1,) * (rhs.ndim - 1))
        forward = rhs[large] / roots
        solved = np.empty(rhs.shape)
        solved[small] = scipy.linalg.cho_solve(
            (self.border, True), rhs[small] - self.strip.T @ forward, check_finite=False
        )
        solved[large] = (forward - self.strip @ solved[small]) / roots
        return solved

    @cached_property
    def inverse(self) -> ArrowInverse:
        triangle, info = scipy.linalg.get_lapack_funcs("potri", (self.border,))(
            self.border, lower=1
        )
        if info:
            raise np.linalg.LinAlgError("inverse of a singular Cholesky factor")
        border = np.tril(triangle) + np.tril(triangle, -1).T
        root = scipy.linalg.get_lapack_funcs("trtri", (self.border,))(self.border, lower=1)[0].T
        spread = (self.strip / self.roots[:, None]) @ root
        pivots = 1.0 / self.matrix.d
        return ArrowInverse(
            border,
            -spread @ root.T,
            pivots + np.einsum("ij,ij->i", spread, spread),
            self.matrix.small_indices,
            self.matrix.structured_indices,
            pivots,
            spread,
        )


class ArrowRank(RankDecomposition, _Kept):
    """An arrow's full-rank decomposition, ``cholesky_factor`` its :class:`_Factor`."""

    cholesky_factor: Any

    def solve(self, rhs: Matrix) -> Any:
        """``M^-1 rhs``, an :class:`ArrowProduct` for an arrow."""
        if isinstance(rhs, Arrow):
            return ArrowProduct(self.pseudo_inverse(), rhs)
        rhs = np.asarray(rhs, dtype=np.float64)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.width:
            raise ValueError("rhs width does not match decomposition")
        scale = self.column_scale.reshape((-1,) + (1,) * (rhs.ndim - 1))
        return self.cholesky_factor.solve(rhs / scale) / scale

    def pseudo_inverse(self) -> Any:
        """The inverse, an :class:`ArrowInverse`."""
        inverse = self.cholesky_factor.inverse
        small = self.column_scale[inverse.small_indices]
        large = self.column_scale[inverse.structured_indices]
        return replace(
            inverse,
            A=inverse.A / np.outer(small, small),
            C=inverse.C / np.outer(large, small),
            d=inverse.d / (large * large),
            pivots=inverse.pivots / (large * large),
            spread=inverse.spread / large[:, None],
        )

    def _clears(self, floor: float) -> bool:
        """Whether the equilibrated matrix's smallest eigenvalue is proved past ``floor``.

        By ``rank._shifted_cholesky_clears``'s completed Cholesky, in the arrow's order.
        """
        matrix = self.cholesky_factor.matrix
        lowered = _lowered_diagonal(matrix.diagonal(), floor)
        if lowered is None:
            return False
        border = matrix.A.copy()
        np.fill_diagonal(border, lowered[matrix.small_indices])
        shifted = matrix._with(border, matrix.C, lowered[matrix.structured_indices])
        return _Factor.of(shifted) is not None

    def certified(self, formation_bound: float) -> RankDecomposition | None:
        """This rank, certified against the forming of its matrix; None where that is unproved."""
        matrix = self.cholesky_factor.matrix
        norm = float(np.max(abs(matrix).column_totals()))
        return _certified_past_formation(
            self, norm, self._clears, formation_bound, SHARED_RANK_POLICY
        )

    def inverse_norm_bound(self) -> float | None:
        """A proved bound on the equilibrated inverse's spectral norm; None where there is none.

        The Frobenius norm of the inverse, its levels' block ``diag(pivots) + spread spread'``
        included, is no smaller. A Cholesky proves the smallest eigenvalue past 0.99 of that
        norm's reciprocal.
        """
        inverse = self.cholesky_factor.inverse
        squares = np.sum(inverse.A**2) + 2.0 * np.sum(inverse.C**2) + inverse.level_squares()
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
        matrix = self.cholesky_factor.matrix.scaled(1.0 / self.column_scale)
        rank = decompose_gram(matrix.toarray(), validated=True)
        return replace(rank, grey_subspace=self.grey_subspace)


def _equilibrated(matrix: Arrow) -> tuple[NDArray, Arrow, float]:
    """``(scale, matrix scaled to a unit diagonal, its 1-norm)`` for a positive diagonal."""
    scale = np.sqrt(matrix.diagonal())
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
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
    smallest eigenvalue, at least ``1 / tr(E^-1)``, must clear the full-rank floor, and a
    probe must solve to ``residual_tol``.
    """
    policy = SHARED_RANK_POLICY
    if not np.all(matrix.diagonal() > 0.0):
        return None
    scale, equilibrated, norm = _equilibrated(matrix)
    width = len(scale)
    factor: Any = _Factor.of(equilibrated)
    if factor is None:
        return None
    bar = _eigensolver_relative_bar(width)
    smallest = 1.0 / factor.inverse_trace_at_unit_levels()
    if not smallest > max(policy.certification_band * policy.gram_rcond, bar) * norm:
        return None
    probe = np.arange(1.0, width + 1.0)
    residual = np.linalg.norm(equilibrated @ factor.solve(probe) - probe)
    if not residual <= residual_tol * np.linalg.norm(probe):
        return None
    return ArrowRank(
        policy_version=policy.version,
        method="cholesky",
        column_scale=_freeze(scale),
        active_columns=_freeze(np.arange(width), dtype=int),
        rank=width,
        pre_truncation_condition=float(np.sqrt(norm / smallest)),
        cutoff=max(policy.gram_rcond, bar) * norm,
        rank_truncated=False,
        used_svd_fallback=False,
        resolution_limited=False,
        log_pdet=factor.log_determinant + 2.0 * float(np.sum(np.log(scale))),
        cholesky_factor=factor,
        parameter_null_basis=_freeze(np.zeros((width, 0))),
        structural_aliases=_freeze(np.zeros(width, dtype=bool), dtype=bool),
    )


def is_positive_definite(matrix: Arrow) -> bool:
    """Whether a Cholesky factor of ``matrix`` completes."""
    return is_finite(matrix) and _Factor.of(matrix) is not None


# Questions asked of an array or of an arrow.


def by_blocks(value: Any) -> bool:
    """Whether something is kept by its blocks, and reads in full only when asked to."""
    return isinstance(value, _Kept)


def levels_of(matrix: Matrix) -> slice | None:
    """The levels of an arrow or of its inverse; None for an array."""
    return matrix.levels if isinstance(matrix, _Blocks) else None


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


def frobenius_norm(matrix: Matrix) -> float:
    if isinstance(matrix, Arrow):
        parts = (np.linalg.norm(part) for part in (matrix.A, matrix.C, matrix.C, matrix.d))
        return float(np.linalg.norm(np.fromiter(parts, dtype=np.float64)))
    return float(np.linalg.norm(matrix, ord="fro"))


def principal_block(matrix: Matrix, columns: slice) -> Matrix:
    """The block of a run of coefficients, its rows contiguous."""
    if isinstance(matrix, ArrowInverse):
        return matrix.principal(columns)
    return np.ascontiguousarray(matrix[columns, columns])


def quadratic_form(matrix: Matrix, values: NDArray) -> float:
    """``values' M values``."""
    if isinstance(matrix, Arrow):
        return float(values @ (matrix @ values))
    return float(values @ matrix @ values)


def row_forms(matrix: Matrix) -> Callable[[Any], NDArray]:
    """``x' M x`` of each row ``x`` of some ``DesignRows``.

    An arrow's inverse is ``D + W W'``, ``D`` its pivots at the levels: ``sum(D x^2) + |x' W|^2``.
    """
    if not isinstance(matrix, ArrowInverse):
        return lambda rows: rows.quadratic_forms(matrix)
    columns, own = matrix._border_columns(), np.zeros(len(matrix))
    own[matrix.structured_indices] = matrix.pivots

    def forms(rows: Any) -> NDArray:
        product = rows @ columns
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
]
