"""The named terms beside the pairs: their products, their penalties and the solve they need.

``NamedDesign`` is all the package asks of a design matrix ``X``. ``Smoothing`` holds the penalties
``S = sum_j lambda_j S_j`` with what does not change while the weights do not: ``X'WX``, the
penalties' ranks and the unpenalised directions. ``Smoothing.at`` factors ``A = X'WX + S`` for one
set of smoothing values.

Method: NEON: two penalties on the same columns are diagonalised together once (Newcomb 1961, *Quart.
Appl. Math.* 19, 144-146), so that ``S`` is a sum of two diagonal matrices at every pair of
smoothing values, however far apart. Three or more have no such basis and are factored each time.

Directions of the coefficients that no penalty touches and that change no fitted value
(aliased columns, such as an intercept beside a full set of indicators) make ``A`` singular. They
get a ridge of their own: ``X'W`` and every ``S_j`` vanish on them, so the ridge changes no fitted
value and no number that REML reads.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve, cholesky, get_blas_funcs, get_lapack_funcs

_EPS = float(np.finfo(np.float64).eps)
(dtrsm,) = get_blas_funcs(("trsm",), dtype=np.float64)
(dtrtri,) = get_lapack_funcs(("trtri",), dtype=np.float64)
#: Smoothing values stay within this factor of ``tr(X'WX) / tr(S_j)`` over the penalty's block.
#: At the top a unit-spread penalty leaves 1e-8 of an effective coefficient per direction, and
#: ``A`` still carries eight digits of ``X'WX`` on the directions the penalty leaves alone.
SMOOTHING_RANGE = 1e8


class NamedDesign(Protocol):
    """NEON: the named terms' design matrix ``X``, reached only through three products.

    Facts: ``designs`` has one for columns' level effects, one for dense columns and a stack of them.
    NEON: the solver sees the columns through ``X'WX`` only, whose rounding hides what two unpenalised
    columns differ by when it is less than about 1e-7 of their size. Decide their rank on the rows
    first, and leave out what depends on the others.
    """

    size: int

    def gram(self, weights: NDArray) -> NDArray:
        """NEON: ``X' W X``, (size, size)."""
        ...

    def multiply(self, coefficients: NDArray) -> NDArray:
        """NEON: ``X B``, (size, k) to (rows, k)."""
        ...

    def gather(self, rows: NDArray) -> NDArray:
        """NEON: ``X' R``, (rows, k) to (size, k)."""
        ...


@dataclass(frozen=True)
class Penalty:
    """NEON: one quadratic penalty ``lambda b[where]' matrix b[where]`` and the matrix's rank.

    Facts: positive semidefinite; two penalties may share columns (a tensor product's margins); a
    vector ``matrix`` is the diagonal of a diagonal one, and ``np.ones(k)`` a ridge.
    """

    where: slice
    matrix: NDArray
    rank: int


@dataclass(frozen=True)
class SmoothingPoint:
    """``S`` and the factor of ``A = X'WX + S`` at one set of smoothing values."""

    lambdas: NDArray
    parts: tuple[
        tuple[slice, NDArray], ...
    ]  # each penalty's columns and lambda_j S_j or its diagonal
    factor: NDArray  # L, lower triangular with A = L L'
    rank_terms: NDArray  # tr(S^+ lambda_j S_j), the rank of an isolated penalty
    log_det: float  # log|A| - log|S|_+, up to a constant

    def half(self, right: NDArray) -> NDArray:
        """``L^-1 right``, so that ``half(B)' half(C) = B'A^-1 C``."""
        return against(self.factor, right)

    def back(self, half: NDArray) -> NDArray:
        """``A^-1 right`` from ``half(right)``."""
        return against(self.factor, half, transposed=True)

    def solve(self, right: NDArray) -> NDArray:
        return self.back(self.half(right))

    @cached_property
    def traces(self) -> NDArray:
        """``tr(A^-1 lambda_j S_j)`` for each penalty."""
        return self.traces_against(self.factor)

    def traces_against(self, factor: NDArray) -> NDArray:
        """``tr(M^-1 lambda_j S_j)`` for each penalty, ``M`` with the lower Cholesky ``factor``.

        They need only the blocks of ``M^-1 = L^-T L^-1`` on the diagonal, which are products of
        the columns of ``L^-1``: a third of the work of solving against the identity.
        """
        if not self.parts:
            return np.zeros(0)
        inverse, _ = dtrtri(factor, lower=1)
        out = np.empty(len(self.parts))
        for j, (at, part) in enumerate(self.parts):
            block = inverse[at.start :, at]
            if part.ndim == 1:
                out[j] = np.einsum("ij,ij->j", block, block) @ part
            else:
                out[j] = np.sum((block.T @ block) * part)
        return out

    def apply(self, coefficients: NDArray) -> NDArray:
        """``lambda_j S_j b`` for each penalty, one column each, for one vector ``b``."""
        out = np.zeros((len(coefficients), len(self.parts)))
        for j, (at, part) in enumerate(self.parts):
            out[at, j] = times(part, coefficients[at])
        return out


def times(part: NDArray, right: NDArray) -> NDArray:
    """A penalty's matrix, or its diagonal, times a vector or a matrix."""
    if part.ndim == 2:
        return part @ right
    return part * right if right.ndim == 1 else part[:, None] * right


def lower_factor(matrix: NDArray) -> NDArray:
    """The lower Cholesky factor of a symmetric matrix, which it overwrites."""
    symmetric = matrix if matrix.flags.f_contiguous else matrix.T
    return cholesky(symmetric, lower=True, overwrite_a=True, check_finite=False)


def against(factor: NDArray, right: NDArray, *, transposed: bool = False) -> NDArray:
    """``L^-1 right``, or ``L^-T right``."""
    if not right.size:
        return right.copy()
    out = dtrsm(1.0, factor, right.reshape(len(right), -1), lower=1, trans_a=int(transposed))
    return out.reshape(right.shape)


class _Group:
    """Penalties whose columns overlap, over the span of columns they cover."""

    def __init__(self, members: list[tuple[int, Penalty]]):
        self.members = [j for j, _ in members]
        self.span = slice(
            min(p.where.start for _, p in members), max(p.where.stop for _, p in members)
        )
        width, alone = self.span.stop - self.span.start, members[0][1]
        if len(members) == 1 and alone.matrix.ndim == 1:  # a ridge needs no eigensolve
            self.rank = alone.rank
            order = np.argsort(alone.matrix, kind="stable")[: width - self.rank]
            self.null = np.zeros((width, width - self.rank))
            self.null[order, np.arange(width - self.rank)] = 1.0
            return
        blocks = []
        for _, penalty in members:
            block = np.zeros((width, width))
            at = slice(penalty.where.start - self.span.start, penalty.where.stop - self.span.start)
            matrix = penalty.matrix
            block[at, at] = np.diag(matrix) if matrix.ndim == 1 else matrix
            blocks.append(block)
        sizes = [max(float(np.trace(block)), np.finfo(float).tiny) for block in blocks]
        balanced = sum(block / size for block, size in zip(blocks, sizes, strict=True))
        values, vectors = np.linalg.eigh(balanced)
        # The balanced sum's null space is that of S at every positive smoothing value.
        self.rank = (
            alone.rank
            if len(members) == 1
            else int(np.sum(values > width * _EPS * max(values[-1], 0.0)))
        )
        self.null, inside = vectors[:, : width - self.rank], vectors[:, width - self.rank :]
        self._shares = None
        if len(members) == 2:
            # NEON: in the coordinates ``turn`` the balanced sum is the identity, of which the first
            # penalty holds a share in each direction. The ranks say how many shares are exactly 0 and 1.
            turn = inside / np.sqrt(values[width - self.rank :])
            share = np.clip(np.linalg.eigvalsh(turn.T @ blocks[0] @ turn / sizes[0]), 0.0, 1.0)
            first, second = (penalty.rank for _, penalty in members)
            share[: max(self.rank - first, 0)], share[second:] = 0.0, 1.0
            self._shares = np.column_stack([share, 1.0 - share]) * sizes
        elif len(members) > 2:
            self._blocks = [inside.T @ block @ inside for block in blocks]

    def derivatives(self, lambdas: NDArray) -> tuple[NDArray, float]:
        """``tr(S^+ lambda_j S_j)`` for the members, and ``log|S|_+`` up to a constant."""
        if len(self.members) == 1:
            return np.array([float(self.rank)]), self.rank * float(np.log(lambdas[0]))
        if self._shares is not None:
            parts = self._shares * lambdas
            whole = parts.sum(axis=1)
            return np.sum(parts / whole[:, None], axis=0), float(np.sum(np.log(whole)))
        total = sum(value * block for value, block in zip(lambdas, self._blocks, strict=True))
        root = 1.0 / np.sqrt(np.diag(total))
        factor = cho_factor(total * root * root[:, None], lower=True)
        inverse = cho_solve(factor, np.eye(self.rank)) * root * root[:, None]
        terms = [v * np.sum(inverse * b) for v, b in zip(lambdas, self._blocks, strict=True)]
        return np.array(terms), 2.0 * float(np.sum(np.log(np.diag(factor[0]) / root)))


class Smoothing:
    """The named terms' penalties and ``X'WX``; ``at`` factors them for given smoothing values."""

    def __init__(self, penalties: Sequence[Penalty], gram: NDArray, rows: int):
        self.penalties = tuple(_plainest(penalty) for penalty in penalties)
        self.gram = gram
        self.size = len(gram)
        self._groups = [_Group(members) for members in _overlapping(self.penalties)]
        self.unit = np.array([self._unit(penalty) for penalty in self.penalties])
        self.fixed_rank, alias, self._free = self._unpenalised(rows)
        self._fixed = gram + alias @ alias.T if alias.shape[1] else gram
        self._last: SmoothingPoint | None = None

    def _unit(self, penalty: Penalty) -> float:
        data = float(np.trace(self.gram[penalty.where, penalty.where]))
        matrix = penalty.matrix
        size = float(matrix.sum() if matrix.ndim == 1 else np.trace(matrix))
        return data / size if data > 0.0 and size > 0.0 else 1.0

    def _unpenalised(self, rows: int) -> tuple[int, NDArray, NDArray]:
        """The unpenalised columns' rank, a ridge for aliased directions, and a whitened basis."""
        covered = np.zeros(self.size, bool)
        parts = []
        for group in self._groups:
            covered[group.span] = True
            wide = np.zeros((self.size, group.null.shape[1]))
            wide[group.span] = group.null
            parts.append(wide)
        bare = np.zeros((self.size, np.count_nonzero(~covered)))
        bare[np.flatnonzero(~covered), np.arange(bare.shape[1])] = 1.0
        null = np.column_stack([bare, *parts])
        inner = null.T @ self.gram @ null
        root = np.sqrt(np.maximum(np.diag(inner), 0.0))
        seen = root > 0.0
        root[~seen] = 1.0
        values, vectors = np.linalg.eigh(inner / root / root[:, None])
        # numpy.linalg.matrix_rank's default rule, on the Gram scaled to a unit diagonal.
        zero = values <= max(rows, len(values)) * _EPS * max(values.max(initial=0.0), 1.0)
        turned = null @ (vectors / root[:, None])
        free = turned[:, ~zero] / np.sqrt(values[~zero])
        alias = np.linalg.qr(turned[:, zero])[0]
        level = float(np.trace(self.gram)) / max(self.size, 1)
        return free.shape[1], alias * np.sqrt(level if level > 0.0 else 1.0), free

    def unpenalised_fit(self, right: NDArray) -> NDArray:
        """The least-squares coefficients on the unpenalised columns, from ``X'Wy``."""
        return self._free @ (self._free.T @ right)

    @property
    def lowest(self) -> NDArray:
        return self.unit / SMOOTHING_RANGE

    def clip(self, lambdas: NDArray) -> NDArray:
        return np.clip(lambdas, self.lowest, self.unit * SMOOTHING_RANGE)

    def matrix(self, lambdas: NDArray) -> NDArray:
        """``A = X'WX + S``."""
        total = self._fixed.copy()
        for value, penalty in zip(lambdas, self.penalties, strict=True):
            block = total[penalty.where, penalty.where]
            if penalty.matrix.ndim == 1:
                np.einsum("ii->i", block)[:] += value * penalty.matrix
            else:
                block += value * penalty.matrix
        return total

    def at(self, lambdas: NDArray) -> SmoothingPoint:
        """The factor at these smoothing values; the last one is kept, since ``X'WX`` never changes."""
        lambdas = np.asarray(lambdas, float)
        if self._last is not None and np.array_equal(lambdas, self._last.lambdas):
            return self._last
        self._last = None  # its memory goes before the next is formed
        factor = lower_factor(self.matrix(lambdas))
        pairs = zip(lambdas, self.penalties, strict=True)
        parts = tuple((penalty.where, value * penalty.matrix) for value, penalty in pairs)
        terms, log_det = np.empty(len(lambdas)), 2.0 * float(np.sum(np.log(np.diag(factor))))
        for group in self._groups:
            terms[group.members], logs = group.derivatives(lambdas[group.members])
            log_det -= logs
        self._last = SmoothingPoint(lambdas, parts, factor, terms, log_det)
        return self._last


def _plainest(penalty: Penalty) -> Penalty:
    """The penalty with a diagonal matrix as its diagonal."""
    matrix = np.asarray(penalty.matrix, dtype=np.float64)
    if matrix.ndim == 2 and np.count_nonzero(matrix) == np.count_nonzero(np.diag(matrix)):
        matrix = np.diag(matrix).copy()
    return replace(penalty, matrix=matrix)


def _overlapping(penalties: Sequence[Penalty]) -> list[list[tuple[int, Penalty]]]:
    """The penalties in groups that share no column."""
    groups: list[list[tuple[int, Penalty]]] = []
    end = -1
    for j, penalty in sorted(enumerate(penalties), key=lambda item: item[1].where.start):
        if penalty.where.start >= end:
            groups.append([])
        groups[-1].append((j, penalty))
        end = max(end, penalty.where.stop)
    return groups
