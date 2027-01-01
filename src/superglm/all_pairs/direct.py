"""Direct route: forms and diagonalises the pairs' Gram matrix once for exact REML traces.

:class:`DirectPairs` builds ``Z' W Z``, ``Z' W X`` and ``Z' W y`` and eigendecomposes ``Z' W Z``.
Each subsequent smoothing and shrinkage evaluation eliminates the pairs analytically and factors
only the named-term block, with no random probes. :func:`solve_direct` runs this route and
:func:`direct_is_cheaper` predicts whether it beats the iterative route.

Method: a centred ``k``-level indicator lies in the ``k - 1`` subspace orthogonal to ``1``, so
each pair needs ``(k_a - 1)(k_b - 1)`` orthonormal coordinates. Dropping the commonest level gives
``|indicator|^2 = x'(I + 11')x``; right-multiplying by the Cholesky factor of ``I + 11'`` preserves
``Z Z'`` and the penalty ``|u|^2``. Rows only touch uncommon-level marks; the rest follows from the
base mark.
"""

from __future__ import annotations

import numpy as np
import numpy.random
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray
from scipy.linalg import cho_solve, eigh

from superglm.all_pairs.block_ops import BLOCK
from superglm.all_pairs.climb import Climb
from superglm.all_pairs.columns import used_columns
from superglm.all_pairs.level_table import level_table
from superglm.all_pairs.named import NamedDesign, Smoothing, against, lower_factor
from superglm.all_pairs.profile import Point
from superglm.all_pairs.regression import FINER, Data, PairsFit, result, true_fit

_EPS = float(np.finfo(np.float64).eps)

# Single-core wall-time model (seconds) calibrated on whole synthetic fits across 20k-200k rows
# and 800-3,500 pair coordinates (crossover near 1,000-2,500 coordinates).
_EIGEN = 1.5e-10  # per coordinate^3, for eigendecomposition of Z' W Z
_SOLVE = 2e-8  # per coordinate * named^2, across smoothing steps
_ADD = 5e-9  # per upper-triangle addition into the mark Gram
_VECTORS = 200  # typical kernel-product vectors in one iterative fit
_ROW, _ENTRY = 6e-8, 1.5e-10  # per row and per partner entry per iterative vector
_START = 0.08  # fixed iterative overhead independent of row count
#: Coordinate cap above which direct-route dense matrices exceed ~0.5 GB.
_MOST_COORDINATES = 4000


def direct_is_cheaper(kernel, named: int, counted: NDArray) -> bool:
    """Return whether the direct route is predicted to be faster beside ``named`` coefficients.

    Uses only the positive-weight rows flagged by ``counted`` so zero-weight rows cannot switch
    routes (whose answers differ by probe sampling error).
    """
    contrasts = np.asarray(kernel.columns.levels) - 1
    size = int(np.sum(np.outer(contrasts, contrasts)[np.asarray(kernel.columns.scale) > 0.0]))
    if size > _MOST_COORDINATES:
        return False
    rows, (entries, visited) = int(np.count_nonzero(counted)), kernel.work(counted)
    share = entries / rows  # uncommon pairs a row, beside its constant and main marks
    marks = 1.0 + np.sqrt(2.0 * share) + share
    exact = _EIGEN * size**3 + _SOLVE * size * named**2 + _ADD * rows * marks**2 / 2.0
    return exact <= _START + _VECTORS * (_ROW * rows + _ENTRY * visited)


@njit(cache=True, nogil=True)
def _add_rows(codes, levels, values, cross, weights, gram):
    """Add every row's ``f values'`` to ``cross`` and, unless it is empty, ``weight f f'`` to ``gram``.

    ``f`` marks the constant, the row's uncommon levels and the entries of their pairs, numbered as
    in the level table. Only the upper triangle of ``gram`` is filled.
    """
    columns, column, pairs, lead = levels.columns, levels.column, levels.pairs, levels.lead
    held = np.empty(len(columns), np.int64)
    marks = np.zeros(1 + len(columns) * (len(columns) + 1) // 2, np.int64)
    for i in range(len(codes)):
        found = 0
        for c in range(len(columns)):
            number = levels.numbers[levels.code_start[c] + codes[i, columns[c]] + 1]
            if number >= 0:
                held[found] = number
                found += 1
                marks[found] = 1 + number
        count = 1 + found
        for p in range(found):
            a = column[held[p]]
            for q in range(p + 1, found):
                if pairs[a, column[held[q]]] > 0.0:
                    entry = lead[held[p]] + levels.shift[a, column[held[q]]] + held[q]
                    marks[count] = 1 + len(lead) + entry
                    count += 1
        for p in range(count):
            row = cross[marks[p]]
            for k in range(values.shape[1]):
                row[k] += values[i, k]
        if len(gram):
            for p in range(count):
                row = gram[marks[p]]
                for q in range(p, count):
                    row[marks[q]] += weights[i]


class PairContrasts:
    """Orthonormal contrast coordinates for every kept pair's centred cells.

    ``tables[c]`` holds the coordinates of used column ``c`` by level, with a trailing row of zeros
    reached by code ``-1`` (unseen). ``steps[c]`` holds the commonest level's coordinates followed
    by the increments added by each uncommon (or unseen) mark. ``pairs`` lists
    ``(a, c, coordinate_slice, mark_indices)`` for every kept pair.
    """

    def __init__(self, columns):
        self.codes, self.used = np.asarray(columns.codes), used_columns(columns)
        unseen = (self.codes < 0).any(axis=0)
        self.levels = levels = level_table(columns, [self.used.tolist()], unseen)
        first, top = levels.first, 1 + len(levels.lead)
        self.tables, self.steps, self.pairs, self.size = [], [], [], 0
        for c in self.used:
            shares = columns.shares[columns.offsets[c] : columns.offsets[c + 1]]
            others = np.delete(np.arange(len(shares)), columns.commonest[c])
            centred = np.vstack([np.eye(len(shares)) - shares, np.zeros(len(shares))])[:, others]
            table = centred @ np.linalg.cholesky(np.eye(len(others)) + 1.0)
            marked = np.append(others, len(shares)) if unseen[c] else others
            common = table[columns.commonest[c]]
            self.tables.append(table)
            self.steps.append(np.vstack([common, table[marked] - common]))
        for a, c in np.argwhere(levels.pairs > 0.0):
            rows, cells = (np.arange(first[x], first[x + 1]) for x in (a, c))
            marks = np.zeros((1 + len(rows), 1 + len(cells)), np.int64)
            marks[1:, 0], marks[0, 1:] = 1 + rows, 1 + cells
            marks[1:, 1:] = top + levels.lead[rows][:, None] + levels.shift[a, c] + cells
            size = self.tables[a].shape[1] * self.tables[c].shape[1]
            self.pairs.append((a, c, slice(self.size, self.size + size), marks))
            self.size += size
        self.marks = top + int(levels.tables[-1])

    def count(self, values: NDArray, weights=np.zeros(0), gram=np.zeros((0, 0))) -> NDArray:
        """The rows' cross-products with ``values``, in the pairs' coordinates; ``gram`` is added to by mark."""
        cross = np.zeros((self.marks, values.shape[1]))
        _add_rows(self.codes, self.levels, values, cross, weights, gram)
        return self.contrast(cross)

    def contrast(self, raw: NDArray) -> NDArray:
        """Turn sums, one row per mark, into the pairs' orthonormal coordinates."""
        out = np.empty((self.size, raw.shape[1]))
        for a, c, at, marks in self.pairs:
            half = np.tensordot(self.steps[a], raw[marks], (0, 0))
            block = np.tensordot(half, self.steps[c], (1, 0)).swapaxes(1, 2)
            out[at] = np.sqrt(self.levels.pairs[a, c]) * block.reshape(out[at].shape)
        return out

    def fitted(self, coordinates: NDArray) -> NDArray:
        """``Z u`` on the training rows, for ``u`` in the orthonormal coordinates."""
        out = np.zeros(len(self.codes))
        for a, c, at, _ in self.pairs:
            left, right = self.tables[a], self.tables[c].T
            inner = np.sqrt(self.levels.pairs[a, c]) * coordinates[at]
            table = left @ inner.reshape(left.shape[1], right.shape[0]) @ right
            out += table[self.codes[:, self.used[a]], self.codes[:, self.used[c]]]
        return out


class DirectPairs:
    """The regression on the named terms and every pair, in the eigenvectors of ``Z'WZ``."""

    def __init__(self, columns, named: NamedDesign, weights: NDArray, response: NDArray):
        self.contrasts, self.weights = PairContrasts(columns), weights
        contrasts, weight = self.contrasts, weights[:, None]
        gram = np.zeros((contrasts.marks, contrasts.marks))
        right = contrasts.count(weight * response[:, None], weights, gram)[:, 0]
        gram += np.triu(gram, 1).T
        outer = contrasts.contrast(contrasts.contrast(gram).T)
        del gram
        cross = np.empty((contrasts.size, named.size))
        for start in range(0, named.size, BLOCK):
            block = np.eye(named.size)[:, start : start + BLOCK]
            cross[:, start : start + BLOCK] = contrasts.count(weight * named.multiply(block))
        values, vectors = eigh(outer, overwrite_a=True, check_finite=False, driver="evd")
        # Drop directions where levels never co-occur and Z' W Z has only rounding noise.
        empty = np.searchsorted(values, len(values) * _EPS * values.max(initial=0.0), side="right")
        self.values, self.vectors = values[empty:], vectors[:, empty:]
        self.named = cross.T @ self.vectors  # X'WZ
        self.right = self.vectors.T @ right
        self.named_right = named.gather((weights * response)[:, None])[:, 0]
        self.square = float(weights @ response**2)

    def fitted(self, pairs: NDArray) -> NDArray:
        return self.contrasts.fitted(self.vectors @ pairs)

    def gather(self, rows: NDArray) -> NDArray:
        """Return ``Z' rows`` in the retained eigenvector basis of ``Z' W Z``."""
        return self.vectors.T @ self.contrasts.count(rows[:, None])[:, 0]

    def row_vector(self, pairs: NDArray) -> NDArray:
        """Return minimum ``W^-1``-norm ``a`` solving ``Z' a = pairs``: ``W Z (Z' W Z)^-1 pairs``, refined once.

        Using ``residuals / shrinkage`` instead loses precision when ``shrinkage`` is small.
        """
        rows = self.weights * self.fitted(pairs / self.values)
        return rows + self.weights * self.fitted((pairs - self.gather(rows)) / self.values)


class DirectProfile:
    """``profile.Profile`` with exact traces."""

    def __init__(self, direct: DirectPairs, smoothing: Smoothing, lambdas: NDArray, freedom: int):
        self.direct, self.freedom = direct, freedom
        self.fixed, self._matrix = smoothing.at(lambdas), smoothing.matrix(lambdas)
        # C = Z'WZ - Z'WX A^-1 X'WZ. When the named terms span the pairs, only rounding is left.
        whole, rounding = float(direct.values.sum()), np.count_nonzero(direct.weights) * _EPS
        left = whole - float(np.sum(self.fixed.half(direct.named) ** 2))
        self.least = rounding * direct.square
        self.largest = float(direct.values[-1]) if left > rounding * whole else 0.0

    def _solve(self, shrinkage: float) -> tuple[NDArray, NDArray, NDArray, NDArray, float, float]:
        """Eliminate pairs at ``shrinkage``: returns kept shares, named factor, ``b``, ``shrinkage * u``, loss and pairs edf."""
        direct = self.direct
        kept = 1.0 / (1.0 + direct.values / shrinkage)  # 1 without pairs
        scaled = direct.named * (kept / shrinkage)
        factor = lower_factor(self._matrix - scaled @ direct.named.T)
        right = direct.named_right - scaled @ direct.right
        named = cho_solve((factor, True), right, check_finite=False)
        force = kept * (direct.right - direct.named.T @ named)
        loss = direct.square - named @ direct.named_right - force / shrinkage @ direct.right
        taken = np.sum(against(factor, direct.named * (kept / np.sqrt(shrinkage))) ** 2)
        edf = float(direct.values @ kept / shrinkage - taken)
        return kept, factor, named, force, max(float(loss), self.least), edf

    def criterion(self, shrinkages: NDArray) -> NDArray:
        out = []
        for shrinkage in shrinkages:
            _, factor, _, _, loss, _ = self._solve(shrinkage)
            logs = np.log(np.diag(factor)) - np.log(np.diag(self.fixed.factor))
            logs = np.log1p(self.direct.values / shrinkage).sum() + 2.0 * logs.sum()
            out.append(self.freedom * np.log(loss) + logs + self.fixed.log_det)
        return np.array(out)

    def slope(self, shrinkages: NDArray) -> NDArray:
        out = []
        for shrinkage in shrinkages:
            _, _, _, force, loss, edf = self._solve(shrinkage)
            out.append(edf - force @ force / shrinkage * self.freedom / loss)
        return np.array(out)

    def at(self, shrinkage: float) -> Point:
        fixed, (kept, factor, b, force, loss, edf) = self.fixed, self._solve(shrinkage)
        pull, u = fixed.apply(b), force / shrinkage
        half = against(factor, np.column_stack([pull, -self.direct.named @ (kept * u)]))
        coupling = half.T @ half
        coupling[-1, -1] += u @ (kept * force)
        return Point(
            lambdas=fixed.lambdas,
            shrinkage=shrinkage,
            scale=loss / self.freedom,
            freedom=self.freedom,
            named=b,
            pairs=u,
            edf=np.append(fixed.rank_terms - fixed.traces_against(factor), edf),
            energy=np.append(np.maximum(b @ pull, 0.0), force @ u),
            coupling=coupling,
            probe_scores=np.zeros((0, len(half.T))),
        )


class _Whole:
    """The regression with every pair coefficient, as ``climb`` steps in it."""

    def __init__(self, data: Data, direct: DirectPairs):
        self.data, self.direct = data, direct
        self._last: DirectProfile | None = None

    def profile(self, lambdas: NDArray) -> DirectProfile:
        """The profile at these smoothing values; the last one is kept."""
        if self._last is None or not np.array_equal(self._last.fixed.lambdas, lambdas):
            self._last = DirectProfile(self.direct, self.data.smoothing, lambdas, self.data.freedom)
        return self._last

    def distance(self, one: Point, two: Point) -> float:
        """The weighted sum of squares between two fits."""
        named, pairs = one.named - two.named, one.pairs - two.pairs
        cross = named @ self.data.smoothing.gram @ named + 2.0 * named @ (self.direct.named @ pairs)
        return max(float(cross + self.direct.values @ pairs**2), 0.0)


def solve_direct(
    data: Data,
    kernel,
    lambdas: NDArray,
    shrinkage: float,
    *,
    tolerance: float,
    max_rounds: int,
) -> PairsFit | None:
    """Run the direct route, returning ``None`` when the named terms span all pair directions."""
    direct = DirectPairs(kernel.columns, data.named, data.weights, data.response)
    problem = _Whole(data, direct)
    if not problem.profile(lambdas).largest > 0.0:
        return None
    if max_rounds:
        point, converged = Climb(problem).top(lambdas, FINER * tolerance)
    else:
        point, converged = problem.profile(lambdas).at(shrinkage), True
    true = None
    if np.isfinite(point.shrinkage):
        rows = direct.row_vector(point.pairs)
        pairs = kernel.product(rows[:, None])[:, 0]
        core = np.divide(rows, data.root, where=data.root > 0.0, out=np.zeros(len(rows)))
        true = true_fit(
            data, data.smoothing.at(point.lambdas), point.shrinkage, core, pairs,
            lambda rest: float(np.linalg.norm(direct.gather(data.root * rest))),
        )  # fmt: skip
        converged = converged and true.error <= tolerance * data.typical_error(point)
    return result(
        data, point, true, route="direct", rounds=min(max_rounds, 1),
        products=0 if true is None else 1, converged=converged,
    )  # fmt: skip
