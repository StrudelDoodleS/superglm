"""The named terms beside the pairs: their products, their penalties and the solve they need.

``NamedDesign`` is all the package asks of a design matrix ``X``. ``Smoothing`` holds the penalties
``S = sum_j lambda_j S_j`` with what does not change while the weights do not: ``X'WX``, the
penalties' ranks and the unpenalised directions. ``Smoothing.at`` factors ``A = X'WX + S`` for one
set of smoothing values.

Method: directions of the coefficients that no penalty touches and that change no fitted value
(aliased columns, such as an intercept beside a full set of indicators) make ``A`` singular. They
get a ridge of their own: ``X'W`` and every ``S_j`` vanish on them, so the ridge changes no fitted
value and no number that REML reads.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve

_EPS = float(np.finfo(np.float64).eps)
#: Smoothing values stay within this factor of ``tr(X'WX) / tr(S_j)`` over the penalty's block.
#: At the top a unit-spread penalty leaves 1e-8 of an effective coefficient per direction, and
#: ``A`` still carries eight digits of ``X'WX`` on the directions the penalty leaves alone.
SMOOTHING_RANGE = 1e8


class NamedDesign(Protocol):
    """NEON: the named terms' design matrix ``X``, reached only through three products."""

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

    Facts: positive semidefinite; two penalties may share columns (a tensor product's margins).
    """

    where: slice
    matrix: NDArray
    rank: int


@dataclass(frozen=True)
class SmoothingPoint:
    """``S`` and the factor of ``A = X'WX + S`` at one set of smoothing values."""

    lambdas: NDArray
    parts: tuple[tuple[slice, NDArray], ...]  # each penalty's columns and lambda_j S_j
    matrix: NDArray  # A
    factor: tuple
    rank_terms: NDArray  # tr(S^+ lambda_j S_j), the rank of an isolated penalty
    log_det: float  # log|A| - log|S|_+, up to a constant

    def solve(self, right: NDArray) -> NDArray:
        return cho_solve(self.factor, right, check_finite=False)

    @cached_property
    def inverse(self) -> NDArray:
        return self.solve(np.eye(len(self.factor[0])))

    def traces(self, covariance: NDArray) -> NDArray:
        """``tr(V lambda_j S_j)`` for each penalty, ``V`` over all named coefficients."""
        return np.array([np.sum(covariance[at, at] * part) for at, part in self.parts])

    def apply(self, coefficients: NDArray) -> NDArray:
        """``lambda_j S_j b`` for each penalty, one column each, for one vector ``b``."""
        out = np.zeros((len(coefficients), len(self.parts)))
        for j, (at, part) in enumerate(self.parts):
            out[at, j] = part @ coefficients[at]
        return out


class _Group:
    """Penalties whose columns overlap, over the span of columns they cover."""

    def __init__(self, members: list[tuple[int, Penalty]]):
        self.members = [j for j, _ in members]
        self.span = slice(
            min(p.where.start for _, p in members), max(p.where.stop for _, p in members)
        )
        width = self.span.stop - self.span.start
        self.blocks = []
        balanced = np.zeros((width, width))
        for _, penalty in members:
            block = np.zeros((width, width))
            at = slice(penalty.where.start - self.span.start, penalty.where.stop - self.span.start)
            block[at, at] = penalty.matrix
            self.blocks.append(block)
            balanced += block / max(np.trace(block), np.finfo(float).tiny)
        diagonal = np.diag(balanced)
        if np.count_nonzero(balanced) == np.count_nonzero(diagonal):  # a ridge needs no eigensolve
            order = np.argsort(diagonal, kind="stable")
            values, vectors = diagonal[order], np.eye(width)[:, order]
        else:
            values, vectors = np.linalg.eigh(balanced)
        # The balanced sum's null space is that of S at every positive smoothing value.
        self.rank = (
            members[0][1].rank
            if len(members) == 1
            else int(np.sum(values > width * _EPS * max(values[-1], 0.0)))
        )
        self.null = vectors[:, : width - self.rank]
        self.range = vectors[:, width - self.rank :]
        if len(members) > 1:
            self.blocks = [self.range.T @ block @ self.range for block in self.blocks]

    def derivatives(self, lambdas: NDArray) -> tuple[NDArray, float]:
        """``tr(S^+ lambda_j S_j)`` for the members, and ``log|S|_+``."""
        if len(self.members) == 1:
            return np.array([float(self.rank)]), self.rank * float(np.log(lambdas[0]))
        total = sum(value * block for value, block in zip(lambdas, self.blocks, strict=True))
        root = 1.0 / np.sqrt(np.diag(total))
        factor = cho_factor(total * root * root[:, None], lower=True)
        inverse = cho_solve(factor, np.eye(self.rank)) * root * root[:, None]
        terms = [v * np.sum(inverse * b) for v, b in zip(lambdas, self.blocks, strict=True)]
        return np.array(terms), 2.0 * float(np.sum(np.log(np.diag(factor[0]) / root)))


class Smoothing:
    """The named terms' penalties and ``X'WX``; ``at`` factors them for given smoothing values."""

    def __init__(self, penalties: Sequence[Penalty], gram: NDArray, rows: int):
        self.penalties = tuple(penalties)
        self.gram = gram
        self.size = len(gram)
        self._groups = [_Group(members) for members in _overlapping(self.penalties)]
        self.unit = np.array([self._unit(penalty) for penalty in self.penalties])
        self.fixed_rank, self._alias, self._free = self._unpenalised(rows)

    def _unit(self, penalty: Penalty) -> float:
        data = float(np.trace(self.gram[penalty.where, penalty.where]))
        size = float(np.trace(penalty.matrix))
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
        null = np.column_stack([np.eye(self.size)[:, ~covered], *parts])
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

    def clip(self, lambdas: NDArray) -> NDArray:
        return np.clip(lambdas, self.unit / SMOOTHING_RANGE, self.unit * SMOOTHING_RANGE)

    def at(self, lambdas: NDArray) -> SmoothingPoint:
        total = self.gram + self._alias @ self._alias.T
        parts = []
        for value, penalty in zip(lambdas, self.penalties, strict=True):
            part = value * penalty.matrix
            total[penalty.where, penalty.where] += part
            parts.append((penalty.where, part))
        factor = cho_factor(total, lower=True, check_finite=False)
        terms, log_det = np.empty(len(lambdas)), 2.0 * float(np.sum(np.log(np.diag(factor[0]))))
        for group in self._groups:
            terms[group.members], logs = group.derivatives(lambdas[group.members])
            log_det -= logs
        return SmoothingPoint(
            np.asarray(lambdas, float), tuple(parts), total, factor, terms, log_det
        )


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
