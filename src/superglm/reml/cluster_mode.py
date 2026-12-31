"""Fitted coefficient mode in the form cluster noise needs, and compact row sums over clusters.

``Mode`` holds a penalised coefficient mode in centred coordinates with the widest random effect
solved out; ``Part`` names a curve or coefficient to measure; ``Spread`` accumulates outer
products of coefficient changes; ``has_levels`` checks whether ``Mode`` solves out a random
effect; ``summed_rows`` sums design rows over cluster ranges without forming a dense matrix.

Not here: cluster noise and jackknife covariances (``reml.cluster_noise``), errors of
single-cluster levels (``reml.cluster_inside``), smoothing uncertainty
(``reml.cluster_allowance``), the rows of several link predictors (``reml.stacked_rows``), and the
fits that produce a mode (``model.cluster_rows``).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import cast

import numpy as np
import scipy.linalg
import scipy.sparse
from numpy.typing import NDArray

from superglm._parallel import resolve_max_memory
from superglm.group_matrix import DesignMatrix, RandomEffectGroupMatrix, SparseSSPGroupMatrix

# Memory limit in bytes per cluster batch, or a quarter of max_memory when smaller. NEON: small enough
# to stay in a core's cache: measuring 3,000 clusters of 20 rows took 162 ms at 32 MB, 93 at 8, 79 at
# 4, 89 at 2 and 114 at 1; with 300 clusters the size hardly matters.
_BATCH_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class Part:
    """Curve or coefficient whose shared noise is measured.

    ``root`` is ``D`` on columns ``at`` of ``(intercept, slopes)``, with ``D'D`` the unscaled
    smoothing penalty, or one row of weights for a coefficient or a sum of several.
    """

    at: slice | NDArray[np.intp]
    root: NDArray[np.float64]


@dataclass(frozen=True)
class Levels:
    """Levels of the widest random effect, held apart from the remaining columns in a ``Mode``.

    ``at`` gives their slice in ``(intercept, slopes)`` and ``code`` maps each row to its random
    effect level. Per level, ``information`` is the curvature sum ``h_k``, ``penalty`` is the
    diagonal smoothing penalty, and ``met`` is ``H_ko``, the curvature-weighted sum of its rows
    over the other columns. When no random effect is present, ``at`` is empty and every row has
    code ``0`` (one past the last level).
    """

    at: slice
    code: NDArray[np.intp]
    information: NDArray[np.float64]
    penalty: NDArray[np.float64]
    met: NDArray[np.float64]

    @property
    def count(self) -> int:
        return self.at.stop - self.at.start


@dataclass(frozen=True)
class _Sums:
    """Per-cluster weighted row sums over the core columns and met random effect levels.

    First axis indexes clusters: ``products`` is ``J``, ``score`` is ``t``, and for each ``level``
    met, ``met`` is the row sum ``R``, ``curvature`` is ``h``, and ``own`` is the level score ``s``.
    """

    products: NDArray[np.float64]
    score: NDArray[np.float64]
    level: NDArray[np.intp]
    met: NDArray[np.float64]
    curvature: NDArray[np.float64]
    own: NDArray[np.float64]


@dataclass
class Spread:
    """Running sum of ``v v'`` over core columns, core-to-level cross-terms, and level blocks."""

    core: NDArray[np.float64]
    across: NDArray[np.float64]
    own: NDArray[np.float64]

    @classmethod
    def empty(cls, mode: Mode) -> Spread:
        width, levels = len(mode.data), mode.levels.count
        return cls(np.zeros((width,) * 2), np.zeros((width, levels)), np.zeros((levels,) * 2))

    def add(self, change: NDArray, level: NDArray, own: NDArray) -> None:
        """Accumulate ``change`` (cluster, core) and ``own`` (cluster, levels) at ``level``."""
        self.core += change.T @ change
        if self.own.size:
            start = np.arange(0, level.size + 1, level.shape[1])
            shape = (len(change), len(self.own) + 1)
            each = scipy.sparse.csr_array((own.ravel(), level.ravel(), start), shape=shape)
            each.sum_duplicates()
            each = each[:, :-1]
            each.eliminate_zeros()
            # When clusters encounter many levels, a dense product is faster than sparse.
            if 8 * each.nnz > len(change) * len(self.own):
                each = each.toarray()
            self.across += (each.T @ change).T
            own = each.T @ each
            self.own += own if isinstance(own, np.ndarray) else own.toarray()


@dataclass(frozen=True)
class Mode:
    """Penalised coefficient mode at fixed smoothing with the widest random effect solved out.

    Let ``o`` denote the intercept and slopes of the remaining terms, and ``l_k = h_k + penalty_k``.
    Solving out random effect level ``k`` maps its row ``z`` to ``z_o + F_k`` with
    ``F_k = -H_ko / l_k``, replaces ``A`` by ``C = A_oo - H_ok H_ko / l``, and adds ``1 / l_k``
    to ``z' A^+ z`` for two rows sharing level ``k``. Cluster sums then operate on ``o`` alone.
    ``design``, ``centre``, ``data`` (``H_oo``), ``penalty`` (``S_oo``) and ``inverse`` (``C^+``)
    are over ``o`` with the intercept centred at no level; ``beta`` holds all slopes; ``score``
    and ``curvature`` are per row in solver units; ``phi`` is the row dispersion in the same units.
    NEON: ``tilt`` is what the fit's criterion adds to the score of each column of ``o`` beside the
    rows and the penalty, or ``None``.
    """

    design: DesignMatrix
    centre: tuple[NDArray[np.float64], NDArray[np.float64] | None]
    score: NDArray[np.float64]
    curvature: NDArray[np.float64]
    beta: NDArray[np.float64]
    inverse: NDArray[np.float64]
    data: NDArray[np.float64]
    penalty: NDArray[np.float64]
    phi: float
    levels: Levels
    tilt: NDArray[np.float64] | None = None

    @classmethod
    def solved(cls, design, centre, score, curvature, beta, inverse, data, penalty, phi) -> Mode:
        """Build a ``Mode`` with no random effect from solver matrices.

        Matrices are indexed over ``(centred intercept, slopes)``.
        """
        none = np.zeros(0)
        code = np.zeros(design.n, dtype=np.intp)
        levels = Levels(slice(0, 0), code, none, none, np.zeros((0, len(data))))
        return cls(design, centre, score, curvature, beta, inverse, data, penalty, phi, levels)

    @classmethod
    def beside_levels(cls, design, score, curvature, beta, penalty, phi, kept: dict) -> Mode:
        """Build a ``Mode`` with the widest random effect solved out in one row pass.

        ``penalty`` is indexed over ``(intercept, slopes)``. ``kept`` caches the row-pass sums and
        reuses them across calls while ``curvature`` is bit-for-bit identical.
        """
        from superglm.solvers.centered_system import _design_leaf_parts, build_centered_system

        at, code, others = _widest(design)
        if "curvature" not in kept or not np.array_equal(kept["curvature"], curvature):
            data = np.zeros((1 + others.p,) * 2)
            centre: tuple[NDArray, NDArray | None] = np.zeros(0), None
            data[0, 0] = np.sum(curvature)
            if others.p:
                system = build_centered_system(
                    dm=others,
                    W=curvature,
                    z_off=np.zeros(design.n),
                    penalty=np.zeros((others.p,) * 2),
                )
                centre, data[1:, 1:] = system.centre_pair(), system.data_gram
            order = np.argsort(code, kind="stable")
            sizes = np.bincount(code, minlength=at.stop - at.start)
            start = np.concatenate(([0], np.cumsum(sizes)))
            middle = centre[0] if centre[1] is None else centre[0] + centre[1]
            leaves = _design_leaf_parts(others).parts
            met = summed_rows(others, leaves, middle, curvature[order], order, start)
            kept.update(curvature=curvature, data=data, centre=centre, met=met)
        data, met = kept["data"], kept["met"]
        others_at = np.delete(np.arange(len(penalty)), at)
        levels = Levels(at, code, met[:, 0], np.diag(penalty)[at], met)
        own = levels.information + levels.penalty
        beside = penalty[np.ix_(others_at, others_at)]
        whole = data + beside - met.T @ _over(met, np.broadcast_to(own[:, None], met.shape))
        inverse = _inverse(whole)
        centre = kept["centre"]
        return cls(others, centre, score, curvature, beta, inverse, data, beside, phi, levels)

    @cached_property
    def others(self) -> NDArray[np.intp]:
        """Indices of the non-level columns ``o`` in ``(intercept, slopes)``."""
        return np.delete(np.arange(len(self.data) + self.levels.count), self.levels.at)

    @cached_property
    def leaves(self) -> tuple:
        from superglm.solvers.centered_system import _design_leaf_parts

        return _design_leaf_parts(self.design).parts

    @cached_property
    def middle(self) -> NDArray[np.float64]:
        """Curvature-weighted mean of every slope column."""
        high, low = self.centre
        return self._every(high if low is None else high + low, self.mean)[1:]

    @cached_property
    def mean(self) -> NDArray[np.float64]:
        """Each random effect level's share of total curvature (its column mean)."""
        return self.levels.information / self.data[0, 0]

    @cached_property
    def spread(self) -> NDArray[np.float64]:
        """Total curvature, followed by each slope's curvature-weighted sum of squares.

        Sums are centred on each column's mean, except for the solved-out random-effect levels.
        """
        size = self._every(np.diag(self.data)[1:], self.levels.information)
        size[0] = self.data[0, 0]
        return size

    @cached_property
    def empty(self) -> NDArray[np.bool_]:
        """Flag slopes of ``(intercept, all slopes)`` with no curvature on positive-weight rows."""
        return np.append(False, self.spread[1:] <= 0.0)

    def without(self, columns: NDArray[np.bool_]) -> Mode:
        """Return a copy with ``columns`` of ``(intercept, slopes)`` zeroed out of the design."""
        gone = columns[self.others]
        if not np.any(gone):
            return self
        data, penalty, met = (np.array(x) for x in (self.data, self.penalty, self.levels.met))
        for each in (data, penalty):
            each[gone], each[:, gone] = 0.0, 0.0
        met[:, gone] = 0.0
        found = replace(self, data=data, penalty=penalty, levels=replace(self.levels, met=met))
        return replace(found, inverse=_inverse(found.told + penalty))

    @cached_property
    def precision(self) -> NDArray[np.float64]:
        """Total precision ``l_k`` per level, with a trailing zero for rows at no level."""
        return np.append(self.levels.information + self.levels.penalty, 0.0)

    @cached_property
    def pull(self) -> NDArray[np.float64]:
        """Inverse precision ``1 / l_k`` per level, with a trailing zero for rows at no level."""
        return _over(np.ones(len(self.precision)), self.precision)

    @cached_property
    def scale(self) -> NDArray[np.float64]:
        """Curvature-weighted standard deviation per column of ``(centred intercept, all slopes)``.

        Zero-variance columns (including the intercept) return ``1.0``.
        """
        size = self._every(np.diag(self.data)[1:] / self.data[0, 0], self.mean * (1.0 - self.mean))
        return np.where(size > 0.0, np.sqrt(np.maximum(size, 0.0)), 1.0)

    @cached_property
    def carry(self) -> NDArray[np.float64]:
        """Row shift ``F`` added per solved-out level, with a trailing zero row for no level."""
        met = self.levels.met
        return np.vstack([-self.pull[:-1, None] * met, np.zeros((1, met.shape[1]))])

    @cached_property
    def told(self) -> NDArray[np.float64]:
        """Information on ``o`` with the levels' penalty folded into the data: ``C - S_oo``."""
        return self.data + self.levels.met.T @ self.carry[:-1]

    @cached_property
    def sums(self) -> _Sums:
        """Full-dataset row sums formatted as a single cluster."""
        levels, carry = self.levels, self.carry[:-1]
        met = levels.met + levels.information[:, None] * carry
        products = self.data + carry.T @ levels.met + met.T @ carry
        return _Sums(
            products[None],
            np.zeros((1, len(products))),
            np.arange(levels.count)[None],
            met[None],
            levels.information[None],
            np.zeros((1, levels.count)),
        )

    @cached_property
    def right(self) -> NDArray[np.float64]:
        """Right-hand side ``C @ beta_o`` formed from data products and summed scores.

        Avoids multiplying by ``S_oo``, which would introduce rounding error at large smoothing
        parameters.
        """
        high, low = self.centre
        total = float(np.sum(self.score))
        slopes = self.design.rmatvec(self.score) - (high if low is None else high + low) * total
        found = self.told @ self._fitted + np.concatenate([[total], slopes])
        return found if self.tilt is None else found + self.tilt

    @cached_property
    def _fitted(self) -> NDArray[np.float64]:
        """Coefficients on ``o`` for a zero-mean response, intercept shifted by the levels' mean."""
        levels = self.beta[self.levels.at.start - 1 : self.levels.at.stop - 1]
        shift = self.mean @ levels if self.levels.count else 0.0
        return np.concatenate([[-shift], self.beta[self.others[1:] - 1]])

    def _every(self, others: NDArray, levels: NDArray) -> NDArray[np.float64]:
        """Combine ``others`` and ``levels`` into ``(intercept, slopes)`` with a zero intercept."""
        found = np.zeros(len(self.data) + self.levels.count)
        found[self.others[1:]], found[self.levels.at] = others, levels
        return found

    def dense(self) -> tuple[NDArray, NDArray, NDArray]:
        """Return dense ``(H, S, A @ beta)`` over ``(centred intercept, slopes)`` with levels."""
        levels, o = self.levels, self.others
        k = np.arange(levels.at.start, levels.at.stop)
        data, penalty = np.zeros((2, len(o) + len(k), len(o) + len(k)))
        data[np.ix_(o, o)], penalty[np.ix_(o, o)] = self.data, self.penalty
        across = np.array(levels.met)
        across[:, 0] = 0.0
        data[np.ix_(k, o)], data[np.ix_(o, k)] = across, across.T
        data[np.ix_(k, k)] = np.diag(levels.information) - self.data[0, 0] * np.outer(
            self.mean, self.mean
        )
        penalty[k, k] = levels.penalty
        effects = self.beta[levels.at.start - 1 : levels.at.stop - 1] if levels.count else k
        score = np.bincount(levels.code, self.score, len(k) + 1)[:-1]
        own = levels.met @ self._fitted + levels.information * effects + score
        right = self._every(self.right[1:] - own @ self.carry[:-1, 1:], own)
        return data, penalty, right

    def parts(self, parts: Sequence[Part]) -> tuple[list[Part], int | None]:
        """Map ``parts`` onto ``o`` and return the index of any part on the solved-out levels.

        Replaces a solved-out level part with an empty ``Part``; returns ``None`` if none matches.
        """
        found, mine, at = [], None, self.levels.at
        for i, part in enumerate(parts):
            own, root = part.at, part.root
            if isinstance(own, np.ndarray):
                found.append(Part(own - self.levels.count * (own >= at.stop), root))
                continue
            shift = self.levels.count if own.start >= at.stop else 0
            if self.levels.count and own == at:
                mine, own, root, shift = i, slice(0, 0), np.zeros((0, 0)), 0
            found.append(Part(slice(own.start - shift, own.stop - shift), root))
        return found, mine

    def rows(self, at: NDArray[np.intp], scale: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate rows ``at`` on ``o`` with levels solved out, each row scaled by ``scale``."""
        from superglm.inference.sandwich import _fill_centred
        from superglm.reml.stacked_rows import StackedRows

        found = np.empty((len(at), len(self.data)))
        found[:, 0] = scale
        if isinstance(self.design, StackedRows):
            self.design.fill(at, scale, found[:, 1:])
            return found
        high, low = self.centre
        about = {"center": high, "center_lo": low, "row_scale": scale}
        _fill_centred(self.leaves, at, self.design.p, **about, out=found[:, 1:])
        if self.levels.count:
            found += scale[:, None] * self.carry[self.levels.code[at]]
        return found

    def taken(self, at: slice, penalty: NDArray[np.float64]) -> float:
        """Compute ``tr(A^+ P)`` for a penalty matrix ``P`` on columns ``at``."""
        (part,), mine = self.parts([Part(at, penalty)])
        if mine is None:
            return float(np.sum(self.inverse[part.at, part.at] * penalty))
        lifted = self.carry[:-1]
        own = self.pull[:-1] + np.sum(lifted @ self.inverse * lifted, axis=1)
        return float(np.sum(np.diag(penalty) * own))

    def against_data(self, at: slice, penalty: NDArray, rank: int) -> NDArray[np.float64]:
        """Return generalised eigenvalues of ``penalty`` against the data block on ``at`` alone.

        Returns one value for each of the penalty's ``rank`` directions. A tiny ridge keeps the
        data block invertible; directions where the ridge supplies at least half the denominator
        carry no data information (such as the penalised part of a curve on a two-valued column)
        and are returned as ``inf``.
        """
        (part,), mine = self.parts([Part(at, penalty)])
        if mine is not None:
            data = self.levels.information
            least = 1e-12 * max(float(np.mean(data)), 1e-300)
            values, own = np.diag(penalty) / (data + least), data / (data + least)
        else:
            data = np.array(self.data[part.at, part.at])
            least = 1e-12 * max(float(np.trace(data)) / len(data), 1e-300)
            data[np.diag_indices_from(data)] += least
            values, axes = scipy.linalg.eigh(penalty, data, check_finite=False)
            own = 1.0 - least * np.sum(axes**2, axis=0)
        found = np.argsort(values)[len(values) - rank :]
        return np.where(own[found] > 0.5, values[found], np.inf)

    @cached_property
    def freedom(self) -> NDArray[np.float64]:
        """Per-column effective degrees of freedom over ``(intercept, slopes)``.

        Computed on the core columns ``o`` via ``diag(C^+ told)``; returns ``0`` on the intercept
        and on solved-out ``levels``.
        """
        own = np.sum(self.inverse * self.told, axis=1)
        return self._every(own[1:], np.zeros(self.levels.count))

    @cached_property
    def half(self) -> NDArray[np.float64]:
        """Factor ``R`` of the core inverse satisfying ``R R' = C^+``.

        Found on columns scaled to unit variance, so no column's units decide which directions
        are kept.
        """
        size = np.sqrt(np.maximum(np.diag(self.inverse), 0.0))
        size = np.where(size > 0.0, size, 1.0)
        values, axes = np.linalg.eigh(self.inverse / size / size[:, None])
        seen = values > 1e-14 * max(float(values[-1]), 0.0)
        return size[:, None] * axes[:, seen] * np.sqrt(values[seen])

    def every(self, change: NDArray, level: NDArray, own: NDArray) -> NDArray[np.float64]:
        """Expand core ``change`` and level ``own`` over ``(centred intercept, all slopes)``.

        One row per change; ``own`` adds into the solved-out levels indexed by ``level``.
        """
        at, found = self.levels.at, np.empty((len(change), len(self.data) + self.levels.count))
        each = np.zeros((len(change), self.levels.count + 1))
        np.add.at(each, (np.arange(len(change))[:, None], level), own)
        levels = each[:, :-1] + change @ self.carry[:-1].T
        found[:, self.others], found[:, at] = change, levels
        found[:, 0] += levels @ self.mean
        return found

    def whole(self, spread: Spread) -> NDArray[np.float64]:
        """Expand ``spread`` into a sum of ``v v'`` over ``(centred intercept, all slopes)``."""
        o, k = self.others, np.arange(self.levels.at.start, self.levels.at.stop)
        lifted, found = self.carry[:-1], np.empty((len(self.data) + len(k),) * 2)
        found[np.ix_(o, o)] = spread.core
        if len(k):
            across = lifted @ spread.core + spread.across.T
            found[np.ix_(k, o)], found[np.ix_(o, k)] = across, across.T
            beside = lifted @ spread.across
            found[np.ix_(k, k)] = lifted @ spread.core @ lifted.T + beside + beside.T + spread.own
            found[0] += self.mean @ found[k]
            found[:, 0] += found[:, k] @ self.mean
        return found


def has_levels(design: DesignMatrix) -> bool:
    """Return whether ``design`` contains a random effect whose levels ``Mode`` solves out."""
    return any(type(matrix) is RandomEffectGroupMatrix for matrix in design.group_matrices)


def _widest(design: DesignMatrix) -> tuple[slice, NDArray[np.intp], DesignMatrix]:
    """Return the widest random effect's slice, row level codes and remaining ``DesignMatrix``.

    The column slice indexes ``(intercept, slopes)``.
    """
    matrices = design.group_matrices
    wide = [i for i, matrix in enumerate(matrices) if type(matrix) is RandomEffectGroupMatrix]
    widest = max(wide, key=lambda i: matrices[i].shape[1])
    levels = matrices[widest].shape[1]
    first = 1 + sum(matrix.shape[1] for matrix in matrices[:widest])
    codes = cast(RandomEffectGroupMatrix, matrices[widest]).codes
    others = [matrix for i, matrix in enumerate(matrices) if i != widest]
    left = DesignMatrix(others, design.n, design.p - levels)
    return slice(first, first + levels), codes, left


def summed_rows(design, leaves, centre, values, rows, start) -> NDArray[np.float64]:
    """Sum ``values``-weighted rows of ``(1, centred design)`` over ranges marked by ``start``.

    Accumulates directly from each term's compact representation in ``leaves`` without forming a
    dense design matrix. NEON: ``StackedRows`` sums its own, about its own centre.
    """
    from superglm.reml.stacked_rows import StackedRows

    if isinstance(design, StackedRows):
        return design.summed(values, rows, start)
    count, width = len(start) - 1, 1 + design.p

    def by_stretch(columns, size):
        """Sparse matrix mapping each range in ``start`` to ``values`` at ``columns``."""
        return scipy.sparse.csr_array((values, columns, start), shape=(count, size))

    total = np.zeros((count, width))
    total[:, 0] = by_stretch(np.zeros(len(rows), dtype=np.intp), 1) @ np.ones(1)
    for at, kind, first, second in leaves:
        at += 1
        if kind == "one_hot":
            total[:, at : at + second] = by_stretch(first[rows], second + 1).toarray()[:, :-1]
        elif kind == "gather":
            total[:, at : at + first.shape[1]] = by_stretch(second[rows], len(first)) @ first
        elif type(first) is SparseSSPGroupMatrix:
            summed = (by_stretch(rows, design.n) @ first.B).toarray()
            total[:, at : at + first.shape[1]] = summed @ first.R_inv
        else:
            for piece in _pieces(0, len(rows), width):
                each = values[piece, None] * first.row_subset(rows[piece]).toarray()
                code = np.repeat(np.arange(count), np.diff(start))[piece]
                begin = np.flatnonzero(np.diff(code, prepend=-1))
                total[code[begin], at : at + first.shape[1]] += np.add.reduceat(each, begin)
    total[:, 1:] -= total[:, :1] * centre
    return total


def _batches(sizes: NDArray[np.intp], each: NDArray[np.int64]) -> Iterator[slice]:
    """Yield slices of consecutive clusters whose byte sizes ``each`` fit the batch budget.

    Always yields at least one cluster per batch.
    """
    budget = min(_BATCH_BYTES, resolve_max_memory() // 4)
    first = 0
    while first < len(sizes):
        within = np.cumsum(each[first:]) <= budget
        last = first + max(int(np.argmin(within)) if not within[-1] else len(within), 1)
        yield slice(first, last)
        first = last


def _pieces(first: int, last: int, width: int) -> Iterator[slice]:
    """Yield index slices from ``first`` to ``last`` fitting one dense row batch."""
    size = max(1, min(_BATCH_BYTES, resolve_max_memory() // 4) // (16 * width))
    return (slice(at, min(at + size, last)) for at in range(int(first), int(last), size))


def _inverse(whole: NDArray[np.float64]) -> NDArray[np.float64]:
    """Equilibrated pseudoinverse of a symmetric matrix.

    Directions unobserved by both data rows and penalties are dropped.
    """
    scale = _over(np.ones(len(whole)), np.sqrt(np.maximum(np.diag(whole), 0.0)))
    values, axes = np.linalg.eigh(scale[:, None] * whole * scale)
    seen = values > 1e-12 * max(float(values[-1]), 0.0)
    half = scale[:, None] * axes[:, seen] / np.sqrt(values[seen])
    return half @ half.T


def _over(top: NDArray[np.float64], bottom: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0.0)
