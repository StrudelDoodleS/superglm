"""The exact route: the pairs' own Gram matrix, formed once and diagonalised once.

``pair_gram`` counts the rows into ``Z'WZ``, ``Z'WX`` and ``Z'Wy``. ``DirectPairs`` holds the
eigenvectors of ``Z'WZ``; every smoothing and shrinkage after that costs one factorisation of the
named terms' size, because the pairs are then eliminated first. Nothing is random.
``direct_is_cheaper`` compares the work with the iterative route's.

Method: a centred indicator of ``k`` levels lies in the ``k - 1`` directions orthogonal to the
constant, so a pair needs ``(k_a - 1)(k_b - 1)`` coordinates, not ``k_a k_b``. With ``x`` a centred
indicator without its commonest level, ``|indicator|^2 = x'(I + 11')x``; the Cholesky factor of
``I + 11'`` gives orthonormal coordinates, so ``ZZ'`` and the penalty ``|u|^2`` are unchanged. A row
adds only to the cells of levels that are not the commonest; the rest follows from the base row.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.random
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray
from scipy.linalg import cho_solve, eigh

from superglm.all_pairs.block_ops import BLOCK
from superglm.all_pairs.named import NamedDesign, Smoothing, against, lower_factor
from superglm.all_pairs.profile import Point

_EPS = float(np.finfo(np.float64).eps)

# Predicted seconds on one core, set on whole fits of made-up tables on 31 December 2026 and 1
# January 2027 (a busy server, so good to about a third). Exact against iterative, by rows and pair
# coordinates, with interactions from weak to strong: 20,000 rows: 0.12 to 0.21 and 0.15 to 0.43 s
# near 800, 0.59 and 0.44 at 1,516. 60,000: 0.24 to 0.30 and 0.38 to 2.7 near 800, 0.73 and 0.63 to
# 1.7 at 1,516, 8.6 and 2.8 at 3,499. 200,000: 0.86 to 1.3 and 2.9 to 24 at 1,516, 9.6 and 3.9 at
# 3,356. So the exact route stops being the cheaper one near 1,000, 1,800 and 2,500 coordinates.
_EIGEN = 1.5e-10  # a coordinate cubed, for the eigenvectors
_SOLVE = 2e-8  # a coordinate times the named coefficients squared, for the smoothing steps
_ADD = 5e-9  # one addition to the pairs' Gram matrix
_VECTORS = 200  # kernel products in one iterative fit: 80 to 600, more the stronger the pairs
_ROW, _ENTRY = 6e-8, 1.5e-10  # a row and a partner entry it reads, for each vector
_START = 0.08  # the iterative route's work that does not grow with the rows
#: Beyond this many coordinates the exact route's matrices pass half a gigabyte.
_MOST_COORDINATES = 4000


def coordinates(columns) -> int:
    """The pairs' coordinates on the exact route, the size of its matrices."""
    contrasts = np.asarray(columns.levels) - 1
    return int(np.sum(np.outer(contrasts, contrasts)[np.asarray(columns.scale) > 0.0]))


def direct_is_cheaper(kernel, named: int, counted: NDArray) -> bool:
    """Whether the exact route is predicted to take less time beside ``named`` coefficients.

    NEON: only the rows that ``counted`` flags go into it: rows of no weight must not change the route,
    as the routes' answers differ by the random probes.
    """
    size = coordinates(kernel.columns)
    if size > _MOST_COORDINATES:
        return False
    rows, (entries, visited) = int(np.count_nonzero(counted)), kernel.work(counted)
    share = entries / rows  # uncommon pairs a row, beside its constant and main marks
    marks = 1.0 + np.sqrt(2.0 * share) + share
    exact = _EIGEN * size**3 + _SOLVE * size * named**2 + _ADD * rows * marks**2 / 2.0
    return exact <= _START + _VECTORS * (_ROW * rows + _ENTRY * visited)


@njit(cache=True, nogil=True)
def _add_rows(codes, used, slots, slot_starts, mains, cells, widths, weights, values, gram, cross):
    """Add every row's ``weight * f f'`` (upper triangle) and ``f values'`` to ``gram`` and ``cross``.

    ``f`` marks the constant, the row's uncommon levels and the cells of its uncommon pairs, for
    the columns ``used``. ``gram`` is skipped when it is empty.
    """
    n, columns = len(codes), len(used)
    at = np.empty(columns, np.int64)
    slot = np.empty(columns, np.int64)
    marks = np.empty(1 + columns + columns * (columns - 1) // 2, np.int64)
    for i in range(n):
        if weights[i] == 0.0:
            continue
        found = 0
        for c in range(columns):
            s = slots[slot_starts[c] + codes[i, used[c]] + 1]
            if s >= 0:
                at[found], slot[found] = c, s
                found += 1
        marks[0] = 0
        count = 1
        for p in range(found):
            marks[count] = mains[at[p]] + slot[p]
            count += 1
        for p in range(found):
            for q in range(p + 1, found):
                start = cells[at[p], at[q]]
                if start >= 0:
                    marks[count] = start + slot[p] * widths[at[q]] + slot[q]
                    count += 1
        if len(gram):
            for p in range(count):
                row = gram[marks[p]]
                for q in range(p, count):
                    row[marks[q]] += weights[i]
        for p in range(count):
            row = cross[marks[p]]
            for q in range(values.shape[1]):
                row[q] += values[i, q]


class PairContrasts:
    """Orthonormal coordinates for every pair's centred cells.

    NEON: ``used`` are the columns of some pair; every other list goes by their places in it,
    ``pairs`` too. ``tables[c]`` holds a column's coordinates by level, with a last row of zeros that code -1
    (an unseen level) reaches.
    """

    def __init__(self, columns):
        self.codes, scale = np.asarray(columns.codes), np.asarray(columns.scale)
        self.used = np.flatnonzero((scale > 0.0).any(axis=0) | (scale > 0.0).any(axis=1))
        levels = np.asarray(columns.levels)[self.used]
        self._scale = np.triu(scale[np.ix_(self.used, self.used)], 1)
        self.pairs = [(int(a), int(b)) for a, b in np.argwhere(self._scale > 0.0)]
        self.tables, self.moved, slots = [], [], []
        for c, count in zip(self.used, levels, strict=True):
            common = int(columns.commonest[c])
            shares = columns.shares[columns.offsets[c] : columns.offsets[c + 1]]
            rest = np.delete(np.arange(count), common)
            centred = np.vstack([np.eye(count) - shares, np.zeros(count)])[:, rest]
            root = np.linalg.cholesky(np.eye(len(rest)) + 1.0)
            table = centred @ root
            moved = np.append(rest, count) if np.any(self.codes[:, c] < 0) else rest
            self.tables.append(table)
            self.moved.append((table[common], table[moved] - table[common]))
            slot = np.full(count + 1, -1)  # entry 0 is code -1
            slot[(moved + 1) % (count + 1)] = np.arange(len(moved))
            slots.append(slot)
        widths = np.array([len(step) for _, step in self.moved], dtype=np.int64)
        self.widths = widths
        self.mains = 1 + np.r_[0, np.cumsum(widths)].astype(np.int64)
        self.cells = np.full((len(levels),) * 2, -1, dtype=np.int64)
        self.raw = int(self.mains[-1])
        self.starts = [0]
        for a, b in self.pairs:
            self.cells[a, b] = self.raw
            self.raw += int(widths[a] * widths[b])
            self.starts.append(self.starts[-1] + self._size(a) * self._size(b))
        self.size = self.starts[-1]
        self._slots = np.concatenate(slots).astype(np.int64)
        self._slot_starts = np.r_[0, np.cumsum(levels + 1)][:-1].astype(np.int64)

    def _size(self, column: int) -> int:
        return self.tables[column].shape[1]

    def add_rows(self, weights: NDArray, values: NDArray, gram: NDArray) -> NDArray:
        """Count the rows; returns the raw cross-products with ``weights * values``."""
        cross = np.zeros((self.raw, values.shape[1]))
        _add_rows(
            self.codes, self.used, self._slots, self._slot_starts, self.mains, self.cells,
            self.widths, weights, weights[:, None] * values, gram, cross,
        )  # fmt: skip
        return cross

    def contrast(self, raw: NDArray) -> NDArray:
        """Turn raw counts, one row per mark, into the pairs' orthonormal coordinates."""
        out = np.empty((self.size, raw.shape[1]))
        for (a, b), start in zip(self.pairs, self.starts, strict=False):
            (base_a, step_a), (base_b, step_b) = self.moved[a], self.moved[b]
            cell = raw[self.cells[a, b] :][: len(step_a) * len(step_b)]
            cell = cell.reshape(len(step_a), len(step_b), raw.shape[1])
            main_a, main_b = (raw[self.mains[c] :][: self.widths[c]] for c in (a, b))
            over_b = np.tensordot(step_a.T, cell, 1) + base_a[:, None, None] * main_b
            plain = step_a.T @ main_a + base_a[:, None] * raw[0]
            block = np.einsum("ibm,bj->ijm", over_b, step_b, optimize=True)
            block += plain[:, None] * base_b[:, None]
            block *= np.sqrt(self._scale[a, b])
            stop = start + block.shape[0] * block.shape[1]
            out[start:stop] = block.reshape(stop - start, raw.shape[1])
        return out

    def fitted(self, coordinates: NDArray) -> NDArray:
        """``Z u`` on the training rows, for ``u`` in the orthonormal coordinates."""
        out = np.zeros(len(self.codes))
        for (a, b), start in zip(self.pairs, self.starts, strict=False):
            shape = self._size(a), self._size(b)
            inner = coordinates[start : start + shape[0] * shape[1]].reshape(shape)
            table = np.sqrt(self._scale[a, b]) * self.tables[a] @ inner @ self.tables[b].T
            out += table[self.codes[:, self.used[a]], self.codes[:, self.used[b]]]
        return out


class DirectPairs:
    """The regression on the named terms and every pair, in the eigenvectors of ``Z'WZ``."""

    def __init__(self, columns, named: NamedDesign, weights: NDArray, response: NDArray):
        self.contrasts, self.weights = PairContrasts(columns), weights
        contrasts = self.contrasts
        gram = np.zeros((contrasts.raw, contrasts.raw))
        right = contrasts.contrast(contrasts.add_rows(weights, response[:, None], gram))[:, 0]
        gram += np.triu(gram, 1).T
        outer = contrasts.contrast(contrasts.contrast(gram).T)
        del gram
        cross = np.empty((contrasts.size, named.size))
        nothing = np.empty((0, 0))
        for start in range(0, named.size, BLOCK):
            block = np.eye(named.size)[:, start : start + BLOCK]
            raw = contrasts.add_rows(weights, named.multiply(block), nothing)
            cross[:, start : start + BLOCK] = contrasts.contrast(raw)
        values, vectors = eigh(outer, overwrite_a=True, check_finite=False, driver="evd")
        # NEON: levels that never meet leave directions that ``Z'WZ`` holds only by rounding.
        empty = np.searchsorted(values, len(values) * _EPS * values.max(initial=0.0), side="right")
        self.values, self.vectors = values[empty:], vectors[:, empty:]
        self.named = cross.T @ self.vectors  # X'WZ
        self.right = self.vectors.T @ right
        self.named_right = named.gather((weights * response)[:, None])[:, 0]
        self.square = float(weights @ response**2)

    def spread(self, gram: NDArray, named: NDArray, pairs: NDArray) -> float:
        """Weighted sum of squares of the fitted values of named and pair coefficients."""
        cross = 2.0 * named @ (self.named @ pairs)
        return max(float(named @ gram @ named + cross + self.values @ pairs**2), 0.0)

    def fitted(self, pairs: NDArray) -> NDArray:
        return self.contrasts.fitted(self.vectors @ pairs)

    def gather(self, rows: NDArray) -> NDArray:
        """NEON: ``Z' rows``."""
        raw = self.contrasts.add_rows(np.ones(len(rows)), rows[:, None], np.empty((0, 0)))
        return self.vectors.T @ self.contrasts.contrast(raw)[:, 0]

    def row_vector(self, pairs: NDArray) -> NDArray:
        """NEON: the shortest ``a`` with ``Z' a = pairs``: ``W Z (Z'WZ)^-1 pairs``, refined once.

        At the solution the residuals over the shrinkage are another, but so long at a small one
        that their last digits outweigh ``pairs``.
        """
        rows = self.weights * self.fitted(pairs / self.values)
        return rows + self.weights * self.fitted((pairs - self.gather(rows)) / self.values)


@dataclass(frozen=True)
class _Solve:
    """The pairs eliminated at one shrinkage: what is left on the named coefficients."""

    shrunk: NDArray
    factor: NDArray
    named: NDArray
    pairs: NDArray
    loss: float


class DirectProfile:
    """``profile.Profile`` with exact traces."""

    def __init__(self, direct: DirectPairs, smoothing: Smoothing, lambdas: NDArray, freedom: int):
        self.direct, self.freedom = direct, freedom
        self.fixed, self._matrix = smoothing.at(lambdas), smoothing.matrix(lambdas)
        # C = Z'WZ - Z'WX A^-1 X'WZ. When the named terms span the pairs, only rounding is left.
        whole, rounding = float(direct.values.sum()), np.count_nonzero(direct.weights) * _EPS
        left = whole - float(np.sum(self.fixed.half(direct.named) ** 2))
        flat = left <= rounding * whole
        self.least = rounding * direct.square
        self.largest = 0.0 if flat else float(direct.values.max(initial=0.0))

    def _solve(self, shrinkage: float) -> _Solve:
        direct = self.direct
        shrunk = 1.0 / (direct.values + shrinkage)
        scaled = direct.named * shrunk
        factor = lower_factor(self._matrix - scaled @ direct.named.T)
        right = direct.named_right - scaled @ direct.right
        named = cho_solve((factor, True), right, check_finite=False)
        pairs = shrunk * (direct.right - direct.named.T @ named)
        loss = direct.square - named @ direct.named_right - pairs @ direct.right
        return _Solve(shrunk, factor, named, pairs, max(float(loss), self.least))

    def _pairs_edf(self, solve: _Solve, shrinkage: float) -> float:
        if not np.isfinite(shrinkage):
            return 0.0
        scaled = self.direct.named * solve.shrunk
        named = np.sum(against(solve.factor, scaled) ** 2)
        return float(self.direct.values @ solve.shrunk - shrinkage * named)

    def criterion(self, shrinkages: NDArray) -> NDArray:
        out = []
        plain = np.sum(np.log(np.diag(self.fixed.factor)))
        for shrinkage in shrinkages:
            solve = self._solve(shrinkage)
            logs = np.log1p(self.direct.values / shrinkage).sum()
            logs += 2.0 * (np.sum(np.log(np.diag(solve.factor))) - plain)
            out.append(self.freedom * np.log(solve.loss) + logs + self.fixed.log_det)
        return np.array(out)

    def slope(self, shrinkages: NDArray) -> NDArray:
        out = []
        for shrinkage in shrinkages:
            solve = self._solve(shrinkage)
            energy = shrinkage * (solve.pairs @ solve.pairs)
            out.append(self._pairs_edf(solve, shrinkage) - energy * self.freedom / solve.loss)
        return np.array(out)

    def at(self, shrinkage: float) -> Point:
        solve, fixed = self._solve(shrinkage), self.fixed
        b, u, count = solve.named, solve.pairs, len(fixed.parts)
        pull = fixed.apply(b)
        finite = np.isfinite(shrinkage)
        energy = np.append(np.maximum(b @ pull, 0.0), shrinkage * (u @ u) if finite else 0.0)
        taken = fixed.traces_against(solve.factor)
        edf = np.append(fixed.rank_terms - taken, self._pairs_edf(solve, shrinkage))
        rest = np.column_stack([pull, np.zeros(len(b))])
        coupling = np.zeros((count + 1,) * 2)
        if finite:
            rest[:, -1] = -shrinkage * (self.direct.named @ (solve.shrunk * u))
            coupling[-1, -1] = shrinkage**2 * float(solve.shrunk @ u**2)
        half = against(solve.factor, rest)
        coupling += half.T @ half
        return Point(
            lambdas=fixed.lambdas,
            shrinkage=shrinkage,
            scale=solve.loss / self.freedom,
            freedom=self.freedom,
            named=b,
            pairs=u,
            edf=edf,
            energy=energy,
            coupling=coupling,
            probe_scores=np.zeros((0, count + 1)),
        )
