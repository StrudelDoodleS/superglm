"""Cluster-level shared-noise measurement and leave-one-cluster-out covariance.

``Clusters`` identifies which rows share noise, ``Mode`` represents a penalised coefficient mode
in centred coordinates with the widest random effect solved out, and ``Part`` specifies a curve
or coefficient whose noise is measured. ``measure`` computes noise factors, equal clusters and,
when requested, the leave-one-cluster-out covariance; ``noise_factors`` updates the factors alone
in one row pass; ``prior_errors`` forms the smoothing penalties' contribution to the covariance.

Not here: extra variance from estimating smoothing parameters (``reml.cluster_allowance``), and
validation, smoothing search and fit publication (``model.cluster_ops``).

Method: rows ``z_i`` are centred with the intercept first, with score ``s_i``, Fisher curvature
``h_i``, ``H = sum h z z'``, ``A = H + S``, and cluster ``g`` contributing ``H_g`` and ``s_g``.
REML assumes ``Var(s_i) = phi h_i`` with independent rows. For a part with unscaled smoothing
penalty ``D'D`` and ``U = A^-1 D'``:
    E = tr(U'HU)     L = sum_g tr(U'H_g A^-1 H_g U)     c = sum_g |U's_g|^2 / (phi (E - L))
Here ``L`` is the portion of cluster noise absorbed by the fit. The equal-cluster count
``n = (sum a_g)^2 / sum a_g^2`` is the smaller of its values for ``a_g = tr(U'H_g U)`` and for
``a_g`` minus cluster ``g``'s share of ``L``. REML's independence assumption counts as one extra
cluster: ``c <- (1 + n c) / (1 + n)``.

Leave-one-cluster-out changes ``v_g = (A - H_g)^+ s_g`` give the covariance
``(G - 1) / G sum_g v_g v_g'`` (the cluster jackknife CV3; MacKinnon, Nielsen and Webb,
*J. Appl. Econometrics* 38, 2023) with smoothing penalties held fixed. When a single cluster alone
settles a direction, its score there is zero and leaving it out would falsely suggest certainty:
the pseudoinverse drops the direction and records it in ``LeftOut.alone`` so downstream readers
withhold its standard error. For overlapping responses covering ``horizon`` consecutive labels,
every run of ``r`` consecutive labels (twice ``horizon``, up to half the labels) is left out in
turn (the block jackknife; Künsch, *Annals of Statistics* 17, 1989), with ``1 - r / G`` for
``(G - 1) / G``, divided by ``r`` and by the share of long-run variance those runs retain. Each
cluster enters only through ``H_g`` and ``s_g``; clusters with at most as many rows as core
columns are evaluated row by row, and larger clusters via cross-products, giving the same values
up to rounding.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import cast

import numpy as np
import scipy.linalg
import scipy.sparse
from numpy.typing import NDArray

from superglm._parallel import resolve_max_memory
from superglm.group_matrix import DesignMatrix, RandomEffectGroupMatrix, SparseSSPGroupMatrix

# Maximum absorbed share of a part's noise corrected for in the denominator.
_ABSORBED = 0.999
# Memory limit in bytes per cluster batch, or a quarter of max_memory when smaller.
_BATCH_BYTES = 32 * 1024 * 1024
# Equal clusters from which a noise factor counts in full; smaller counts clamp here (1 df).
MIN_CLUSTERS = 2.0
# Minimum fraction of a direction's information remaining without a cluster; below this, that
# cluster alone settles the direction and leaving it out gives no valid error estimate.
_LOST = 1e-8


@dataclass(frozen=True)
class Clusters:
    """Cluster membership for rows that share noise.

    ``codes`` indexes distinct labels in sorted order (``-1`` for zero-weight rows). ``horizon``
    is the number of consecutive labels each response covers (1 without overlap).
    """

    codes: NDArray[np.intp]
    count: int
    horizon: int = 1

    @property
    def run(self) -> int:
        """Labels summed per run: 1 without overlap, or ``2 * horizon`` up to half the labels."""
        return 1 if self.horizon == 1 else min(2 * self.horizon, max(self.count // 2, 1))

    @property
    def kept(self) -> float:
        """Share of long-run variance retained by runs of length ``run`` (1 without overlap)."""
        lag = np.arange(1, self.horizon) / self.horizon
        inside = np.maximum(1.0 - lag * self.horizon / self.run, 0.0)
        return float((1.0 + 2.0 * np.sum((1.0 - lag) * inside)) / (1.0 + 2.0 * np.sum(1.0 - lag)))

    @cached_property
    def order(self) -> NDArray[np.intp]:
        """Row indices of positive-weight rows, ordered cluster by cluster."""
        order = np.argsort(self.codes, kind="stable")
        return order[int(np.count_nonzero(self.codes < 0)) :]

    @cached_property
    def start(self) -> NDArray[np.intp]:
        """Start offsets of each cluster in ``order`` (length ``count + 1``)."""
        sizes = np.bincount(self.codes[self.codes >= 0], minlength=self.count)
        return np.concatenate(([0], np.cumsum(sizes))).astype(np.intp)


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
class Mode:
    """Penalised coefficient mode at fixed smoothing with the widest random effect solved out.

    Let ``o`` denote the intercept and slopes of the remaining terms, and ``l_k = h_k + penalty_k``.
    Solving out random effect level ``k`` maps its row ``z`` to ``z_o + F_k`` with
    ``F_k = -H_ko / l_k``, replaces ``A`` by ``C = A_oo - H_ok H_ko / l``, and adds ``1 / l_k``
    to ``z' A^+ z`` for two rows sharing level ``k``. Cluster sums then operate on ``o`` alone.
    ``design``, ``centre``, ``data`` (``H_oo``), ``penalty`` (``S_oo``) and ``inverse`` (``C^+``)
    are over ``o`` with the intercept centred at no level; ``beta`` holds all slopes; ``score``
    and ``curvature`` are per row in solver units; ``phi`` is the row dispersion in the same units.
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
        return self.told @ self._fitted + np.concatenate([[total], slopes])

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
            shift = self.levels.count if part.at.start >= at.stop else 0
            if self.levels.count and part.at == at:
                mine, part, shift = i, Part(slice(0, 0), np.zeros((0, 0))), 0
            found.append(Part(slice(part.at.start - shift, part.at.stop - shift), part.root))
        return found, mine

    def rows(self, at: NDArray[np.intp], scale: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate rows ``at`` on ``o`` with levels solved out, each row scaled by ``scale``."""
        from superglm.inference.sandwich import _fill_centred

        found = np.empty((len(at), len(self.data)))
        found[:, 0] = scale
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

    def against_data(self, at: slice, penalty: NDArray[np.float64]) -> NDArray[np.float64]:
        """Eigenvalues of ``penalty`` relative to the data information on columns ``at`` alone."""
        (part,), mine = self.parts([Part(at, penalty)])
        if mine is not None:
            least = 1e-12 * max(float(np.mean(self.levels.information)), 1e-300)
            return np.sort(np.diag(penalty) / (self.levels.information + least))
        data = np.array(self.data[part.at, part.at])
        data[np.diag_indices_from(data)] += 1e-12 * max(float(np.trace(data)) / len(data), 1e-300)
        return scipy.linalg.eigh(penalty, data, eigvals_only=True, check_finite=False)

    @cached_property
    def half(self) -> NDArray[np.float64]:
        """Factor ``R`` of the core inverse satisfying ``R R' = C^+``."""
        values, axes = np.linalg.eigh(self.inverse)
        seen = values > 1e-14 * max(float(values[-1]), 0.0)
        return axes[:, seen] * np.sqrt(values[seen])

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


def has_levels(design: DesignMatrix) -> bool:
    """Return whether ``design`` contains a random effect whose levels ``Mode`` solves out."""
    return any(type(matrix) is RandomEffectGroupMatrix for matrix in design.group_matrices)


def _inverse(whole: NDArray[np.float64]) -> NDArray[np.float64]:
    """Equilibrated pseudoinverse of a symmetric matrix.

    Directions unobserved by both data rows and penalties are dropped.
    """
    scale = _over(np.ones(len(whole)), np.sqrt(np.maximum(np.diag(whole), 0.0)))
    values, axes = np.linalg.eigh(scale[:, None] * whole * scale)
    seen = values > 1e-12 * max(float(values[-1]), 0.0)
    half = scale[:, None] * axes[:, seen] / np.sqrt(values[seen])
    return half @ half.T


@dataclass(frozen=True)
class Part:
    """Curve or coefficient whose shared noise is measured.

    ``root`` is ``D`` on columns ``at`` of ``(intercept, slopes)``, with ``D'D`` the unscaled
    smoothing penalty (or ``[[1.0]]`` for a single coefficient).
    """

    at: slice
    root: NDArray[np.float64]


@dataclass(frozen=True)
class Noise:
    """Measured shared noise per part.

    ``factor`` is the noise factor ``c`` relative to independent rows, ``clusters`` is the number
    of equal clusters ``n``, and ``absorbed`` is ``L / E``.
    """

    factor: NDArray[np.float64]
    clusters: NDArray[np.float64]
    absorbed: NDArray[np.float64]


@dataclass(frozen=True)
class LeftOut:
    """Leave-one-cluster-out (or leave-one-run-out) jackknife output.

    ``covariance`` is the jackknife covariance over ``(centred intercept, slopes)``. Rows of
    ``alone`` span directions settled by a single cluster or run, scaled by ``Mode.scale``
    (coefficient times column standard deviation); their variance is omitted from ``covariance``.
    """

    covariance: NDArray[np.float64]
    alone: NDArray[np.float64]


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
            # When clusters encounter many levels, a dense product is faster than sparse.
            if 8 * each.nnz > len(change) * len(self.own):
                each = each.toarray()
            self.across += (each.T @ change).T
            own = each.T @ each
            self.own += own if isinstance(own, np.ndarray) else own.toarray()


@dataclass(frozen=True)
class _Batch:
    """Batch statistics for a set of clusters or label runs (one row per cluster or run).

    Per part: ``shown`` is ``|U' s_g|^2``, ``carried`` is ``tr(U' H_g U)``, and ``absorbed`` is
    ``tr(U' H_g A^+ H_g U)``. When ``leave_out=True``, also holds core ``change``, further change
    ``own`` at ``level``, and in ``alone`` the directions one member of the batch settles, over
    ``(centred intercept, slopes)``.
    """

    shown: NDArray[np.float64]
    carried: NDArray[np.float64]
    absorbed: NDArray[np.float64]
    change: NDArray[np.float64] | None = None
    level: NDArray[np.intp] | None = None
    own: NDArray[np.float64] | None = None
    alone: NDArray[np.float64] | None = None


class Directions:
    """Stacked part directions ``U = A^+ D'`` and reductions over each part's slice.

    A part targeting the solved-out random effect levels is evaluated level by level using its
    index ``mine`` and per-level penalty ``weight``.
    """

    def __init__(self, mode: Mode, parts: Sequence[Part]) -> None:
        width = len(mode.data)
        self.parts, self.mine = mode.parts(parts)
        self.weight = np.zeros(mode.levels.count + 1)
        if self.mine is not None:
            self.weight[:-1] = np.sum(parts[self.mine].root ** 2, axis=0)
        whole = np.hstack([np.zeros((width, 0)), *(self._across(width, p) for p in self.parts)])
        self.each = mode.inverse @ whole
        self.first = np.cumsum([0] + [len(part.root) for part in self.parts])[:-1]
        self.empty = np.array([len(part.root) == 0 for part in self.parts], dtype=bool)
        #: Shifted-level quadratic ``F' m F`` and its sandwich ``C^+ F' m F C^+`` on ``o``.
        self.seen = mode.carry.T @ (self.weight[:, None] * mode.carry)
        self.within = mode.inverse @ self.seen @ mode.inverse

    @staticmethod
    def _across(width: int, part: Part) -> NDArray[np.float64]:
        full = np.zeros((width, len(part.root)))
        full[part.at] = part.root.T
        return full

    def along(self, through: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute rows times ``U`` from rows times ``C^+`` (last axis), per part's own columns."""
        flat = through.reshape(-1, through.shape[-1])
        found = [flat[:, part.at] @ part.root.T for part in self.parts]
        return np.hstack([flat[:, :0], *found]).reshape(*through.shape[:-1], -1)

    def total(self, columns: NDArray) -> NDArray[np.float64]:
        """Sum ``columns`` (one per direction, on the last axis) within each part."""
        padded = np.concatenate([columns, np.zeros((*columns.shape[:-1], 1))], axis=-1)
        summed = (
            np.add.reduceat(padded, self.first, axis=-1) if len(self.first) else padded[..., :0]
        )
        return np.where(self.empty, 0.0, summed)


def noise_factors(
    mode: Mode, clusters: Clusters, parts: Sequence[Part], known: Noise
) -> NDArray[np.float64]:
    """Compute each part's noise factor at ``mode`` in one row pass.

    Equal-cluster counts and absorbed shares are reused from ``known``.
    """
    directions, width = Directions(mode, parts), len(mode.data)
    shown, level = np.zeros(len(parts)), np.arange(mode.levels.count)
    for sums in _runs(_score_sums(mode, clusters), clusters.run):
        own = sums[:, width:]
        score = sums[:, :width] + own @ mode.carry[:-1]
        shown += np.sum(_shown(mode, directions, score, level, own), axis=0)
    expected = _from_sums(mode, directions, mode.sums).carried[0] * (1.0 - known.absorbed)
    return _counted(mode, clusters, shown, expected, known.clusters)


def measure(
    mode: Mode, clusters: Clusters, parts: Sequence[Part], *, leave_out: bool = False
) -> tuple[Noise, LeftOut | None]:
    """Measure shared noise per part and, if ``leave_out=True``, return a ``LeftOut`` result.

    Without overlap, the jackknife covariance is ``(G - 1) / G sum_g v_g v_g'``, where ``v_g`` is
    the change on leaving out cluster ``g`` of ``G``. With overlapping responses, each run of
    ``r`` labels is left out in turn, scaled by ``(1 - r / G) / (r * kept)``.
    """
    directions, count, run = Directions(mode, parts), len(parts), clusters.run
    shown, expected, lost = np.zeros(count), np.zeros(count), np.zeros(count)
    before, after = np.zeros(count), np.zeros(count)
    spread, alone = Spread.empty(mode) if leave_out else None, np.zeros((0, len(mode.scale)))
    for batch in (_by_run if run > 1 else _by_cluster)(mode, clusters, directions, leave_out):
        its, gone = batch.carried / run, batch.absorbed / run
        shown += np.sum(batch.shown, axis=0)
        expected += np.sum(its, axis=0)
        lost += np.sum(gone, axis=0)
        before += np.sum(its**2, axis=0)
        after += np.sum(np.maximum(its - gone, 0.0) ** 2, axis=0)
        if spread is not None:
            assert batch.change is not None and batch.level is not None and batch.own is not None
            spread.add(batch.change, batch.level, batch.own)
        if batch.alone is not None:
            alone = _spanned(np.vstack([alone, batch.alone * mode.scale]))
    left = np.maximum(expected - lost, 0.0)
    equal = np.minimum(_equal(expected, before), _equal(left, after))
    if run > 1:
        equal = equal / (run * 2.0 / 3.0)
    share = np.divide(lost, expected, out=np.zeros(count), where=expected > 0.0)
    share = np.minimum(share, _ABSORBED)
    noise = Noise(_counted(mode, clusters, shown, expected * (1.0 - share), equal), equal, share)
    if spread is None:
        return noise, None
    # Without overlap, (1 - 1 / G) matches a t-interval on cluster means of equal clusters.
    size = (1.0 - run / clusters.count) / (run * clusters.kept)
    return noise, LeftOut(size * mode.whole(spread), alone)


def _spanned(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return an orthonormal row basis spanning ``rows`` after normalising each non-zero row."""
    size = np.linalg.norm(rows, axis=1, keepdims=True)
    _, values, axes = np.linalg.svd(rows / np.where(size > 0.0, size, 1.0), full_matrices=False)
    return axes[values > 1e-8 * max(float(np.max(values, initial=0.0)), 1e-300)]


def prior_errors(mode: Mode, parts: Sequence[Part], scales: Sequence[float]) -> NDArray[np.float64]:
    """Return ``A^+ (sum_j w_j D_j' D_j) A^+`` over ``(centred intercept, slopes)``.

    ``scales`` supplies the multipliers ``w_j``.
    """
    directions, spread = Directions(mode, parts), Spread.empty(mode)
    each = np.repeat(np.asarray(scales, dtype=np.float64), [len(p.root) for p in directions.parts])
    spread.core += (directions.each * each) @ directions.each.T
    if directions.mine is not None:
        scale = float(scales[directions.mine])
        own = directions.weight[:-1] * mode.pull[:-1]
        spread.core += scale * directions.within
        spread.across += scale * (mode.inverse @ mode.carry[:-1].T) * own
        spread.own += np.diag(scale * own * mode.pull[:-1])
    return mode.whole(spread)


def _equal(total, squares) -> NDArray[np.float64]:
    """Return the number of equal clusters giving ``total`` and sum of squares ``squares``."""
    return np.divide(total**2, squares, out=np.zeros(len(total)), where=squares > 0.0)


def _counted(mode, clusters, shown, expected, equal) -> NDArray[np.float64]:
    """Shrink raw noise ratios toward 1, counting REML's independence assumption as one cluster.

    Clusters count for nothing at one equal cluster and in full from ``MIN_CLUSTERS``, avoiding
    discontinuities during smoothing search.
    """
    scale = mode.phi * clusters.run * clusters.kept
    raw = np.divide(shown, scale * expected, out=np.ones(len(shown)), where=expected > 0.0)
    told = equal * np.clip(equal - 1.0, 0.0, MIN_CLUSTERS - 1.0)
    return (1.0 + told * raw) / (1.0 + told)


def _runs(sums: Iterator[NDArray[np.float64]], run: int) -> Iterator[NDArray[np.float64]]:
    """Sum ordered per-label arrays over runs of length ``run``, including partial end runs."""
    if run == 1:
        yield from sums
        return
    each = np.concatenate(list(sums))
    ahead = np.concatenate([each, np.zeros((run - 1, *each.shape[1:]))])
    behind = np.concatenate([np.zeros((run, *each.shape[1:])), each])[: len(ahead)]
    yield np.cumsum(ahead - behind, axis=0)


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


def _score_sums(mode: Mode, clusters: Clusters) -> Iterator[NDArray[np.float64]]:
    """Yield per-cluster score sums in label order over ``(intercept, centred slopes, levels)``."""
    high, low = mode.centre
    middle = high if low is None else high + low
    levels, score = mode.levels, mode.score
    each = 8 * (len(mode.data) + levels.count)
    for some in _batches(clusters.start[1:], np.full(clusters.count, each, dtype=np.int64)):
        start = clusters.start[some.start : some.stop + 1]
        rows, start = clusters.order[start[0] : start[-1]], start - start[0]
        total = summed_rows(mode.design, mode.leaves, middle, score[rows], rows, start)
        if levels.count:
            shape = (len(total), levels.count)
            own = scipy.sparse.csr_array((score[rows], levels.code[rows], start), shape=shape)
            total = np.hstack([total, own.toarray()])
        yield total


def summed_rows(design, leaves, centre, values, rows, start) -> NDArray[np.float64]:
    """Sum ``values``-weighted rows of ``(1, centred design)`` over ranges marked by ``start``.

    Accumulates directly from each term's compact representation in ``leaves`` without forming a
    dense design matrix.
    """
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
    total[:, 1:] -= np.outer(total[:, 0], centre)
    return total


def _pieces(first: int, last: int, width: int) -> Iterator[slice]:
    """Yield index slices from ``first`` to ``last`` fitting one dense row batch."""
    size = max(1, min(_BATCH_BYTES, resolve_max_memory() // 4) // (16 * width))
    return (slice(at, min(at + size, last)) for at in range(int(first), int(last), size))


def _by_cluster(mode: Mode, clusters: Clusters, directions, leave_out) -> Iterator[_Batch]:
    """Yield cluster batches within budget, small clusters row by row and large ones as sums.

    Clusters with at most as many rows as core columns are evaluated row by row.
    """
    width, each_way = len(mode.data), directions.each.shape[1]
    sizes = np.diff(clusters.start)
    few = sizes <= width
    # Sort row-by-row clusters by size to minimise zero-padding within each batch.
    small = np.flatnonzero(few)[np.argsort(sizes[few], kind="stable")]
    padded = sizes[small].astype(np.int64)
    order = _by_level(mode, clusters)
    for some in _batches(padded, 8 * padded * (3 * width + each_way + 3 * padded)):
        if padded[some.stop - 1]:
            yield _from_rows(mode, clusters, order, small[some], directions, leave_out)
    large = np.flatnonzero(~few)
    met = _levels_met(mode, clusters, order)[large]
    each = 8 * (width * (4 * width + 3 * each_way) + met * (4 * width + 2 * each_way))
    for some in _batches(large, each):
        sums = _sum_rows(mode, clusters, order, large[some])
        yield _from_sums(mode, directions, sums, leave_out)


def _by_run(mode: Mode, clusters: Clusters, directions, leave_out) -> Iterator[_Batch]:
    """Yield run batches for overlapping responses by differencing running sums.

    Running sums of per-label cross-products and scores are maintained over all levels.
    """
    width, run = len(mode.data), clusters.run
    # Extend past the final label so trailing partial runs are included.
    labels = np.arange(clusters.count + run - 1)
    size = 8 * 4 * (width * (width + directions.each.shape[1]) + mode.levels.count * (width + 3))
    totals, order = None, _by_level(mode, clusters)
    for some in _batches(labels, np.full(len(labels), size, dtype=np.int64)):
        real = labels[some][labels[some] < clusters.count]
        sums = _sum_rows(mode, clusters, order, real, every=True)
        each = [sums.products, sums.score, sums.met, sums.curvature, sums.own]
        more = some.stop - some.start - len(real)
        each = [np.concatenate([a, np.zeros((more, *a.shape[1:]))]) for a in each]
        if totals is None:
            totals = [np.zeros((run, *a.shape[1:])) for a in each]
        totals = [np.concatenate([b, b[-1] + np.cumsum(a, axis=0)]) for a, b in zip(each, totals)]
        products, score, met, curvature, own = (a[run:] - a[:-run] for a in totals)
        level = np.broadcast_to(np.arange(mode.levels.count), own.shape)
        window = _Sums(products, score, level, met, curvature, own)
        yield _from_sums(mode, directions, window, leave_out)
        totals = [a[-run:] for a in totals]


def _by_level(mode: Mode, clusters: Clusters) -> NDArray[np.intp]:
    """Return ``clusters.order`` with each cluster's rows sorted by solved-out level."""
    order = clusters.order
    if not mode.levels.count:
        return order
    return order[np.lexsort((mode.levels.code[order], clusters.codes[order]))]


def _levels_met(mode: Mode, clusters: Clusters, order) -> NDArray[np.int64]:
    """Return how many solved-out random effect levels each cluster encounters."""
    if not mode.levels.count:
        return np.zeros(clusters.count, dtype=np.int64)
    code, cluster = mode.levels.code[order], clusters.codes[order]
    new = np.diff(code, prepend=-1) != 0
    new |= np.diff(cluster, prepend=-1) != 0
    return np.bincount(cluster[new], minlength=clusters.count)


def _shown(mode: Mode, directions, score, level, own) -> NDArray[np.float64]:
    """Compute ``|U' s_g|^2`` per part from core scores ``score`` and level scores ``own``."""
    shown = directions.total((score @ directions.each) ** 2)
    if directions.mine is not None:
        through, pulled = score @ mode.inverse, mode.pull[level] * own
        weight = directions.weight[level]
        across = np.matmul((weight * pulled)[:, None], mode.carry[level])[:, 0]
        shown[:, directions.mine] = np.sum(
            through @ directions.seen * through + 2.0 * through * across, axis=1
        ) + np.sum(weight * pulled**2, axis=1)
    return shown


def _from_rows(mode: Mode, clusters: Clusters, order, members, directions, leave_out) -> _Batch:
    """Evaluate small clusters from zero-padded weighted rows and residuals.

    Rows have shape ``(cluster, row, column)`` and residuals ``(cluster, row)``, padded to the
    largest cluster in the batch.
    """
    part = directions.mine
    sizes = np.diff(clusters.start)[members]
    inside = np.arange(int(sizes.max(initial=0))) < sizes[:, None]
    at = order[(clusters.start[members, None] + np.arange(inside.shape[1]))[inside]]
    rows = np.zeros((*inside.shape, len(mode.data)))
    root, r = np.zeros(inside.shape), np.zeros(inside.shape)
    level = np.full(inside.shape, mode.levels.count, dtype=np.intp)
    root[inside] = np.sqrt(mode.curvature[at])
    r[inside] = _over(mode.score[at], root[inside])
    rows[inside], level[inside] = mode.rows(at, root[inside]), mode.levels.code[at]
    through = (rows.reshape(-1, rows.shape[-1]) @ mode.inverse).reshape(rows.shape)
    along = directions.along(through)
    own = through @ rows.transpose(0, 2, 1)
    pull = mode.pull[level]
    if mode.levels.count:
        same = (level[:, :, None] == level[:, None]) * (root[:, :, None] * root[:, None])
        own += same * pull[:, :, None]
    shown = directions.total(np.einsum("gm,gmd->gd", r, along) ** 2)
    carried = directions.total(np.sum(along**2, axis=1))
    absorbed = directions.total(np.sum(along * (own @ along), axis=1))
    if part is not None:
        weight = directions.weight[level]
        across = through @ ((root * pull * weight)[..., None] * mode.carry[level]).transpose(
            0, 2, 1
        )
        square = through @ directions.seen @ through.transpose(0, 2, 1)
        square += across + across.transpose(0, 2, 1) + same * (weight * pull**2)[:, :, None]
        shown[:, part] = np.einsum("gm,gmk,gk->g", r, square, r)
        carried[:, part] = np.trace(square, axis1=1, axis2=2)
        absorbed[:, part] = np.sum(own * square, axis=(1, 2))
    if not leave_out:
        return _Batch(shown, carried, absorbed)
    system, alone = np.eye(own.shape[-1]) - own, None
    sole = _may_settle(system, np.trace(own, axis1=1, axis2=2))
    kept = np.empty(r.shape)
    kept[~sole] = np.linalg.solve(system[~sole], r[~sole, :, None])[..., 0]
    if np.any(sole):
        kept[sole], which, rest = _without(own[sole], r[sole])
        at = np.flatnonzero(sole)[which]
        change = np.einsum("gm,gmp->gp", rest, through[at])
        alone = mode.every(change, level[at], root[at] * rest * pull[at])
    change = np.einsum("gm,gmp->gp", kept, through)
    return _Batch(shown, carried, absorbed, change, level, root * kept * pull, alone)


def _may_settle(system: NDArray[np.float64], trace: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Flag clusters that may alone settle a direction, using ``system = I - share``.

    A cluster is checked only if ``trace`` exceeds ``1 - 1e-6``; its determinant falls below
    ``_LOST`` whenever any eigenvalue does.
    """
    sole = trace > 1.0 - 1e-6
    sole[sole] = ~(np.linalg.slogdet(system[sole])[1] > np.log(_LOST))
    return sole


def _without(share: NDArray, right: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Solve ``(I - share) x = right`` per cluster by pseudoinverse for symmetric ``share``.

    Drops eigenvalues with ``1 - value < _LOST`` and returns ``(x, cluster_index, unit_rows)``
    for the dropped directions.
    """
    values, axes = np.linalg.eigh(share)
    left = 1.0 - values
    settled = left < _LOST
    each = np.divide(1.0, left, out=np.zeros_like(left), where=~settled)
    found = np.einsum("gik,gk,gjk,gj->gi", axes, each, axes, right, optimize=True)
    which, at = np.nonzero(settled)
    return found, which, axes[which, :, at]


def _over(top: NDArray[np.float64], bottom: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0.0)


def _sum_rows(mode: Mode, clusters: Clusters, order, members, *, every: bool = False) -> _Sums:
    """Aggregate row cross-products and scores for whole clusters in ``members``.

    Reads rows in multi-cluster chunks and multiplies cluster by cluster. Set ``every=True`` to
    include all random effect levels rather than only those each cluster meets.
    """
    width, count = len(mode.data), len(members)
    first = np.concatenate(([0], np.cumsum(np.diff(clusters.start)[members])))
    cluster = np.repeat(np.arange(count), np.diff(first))
    where = np.arange(first[-1]) + np.repeat(clusters.start[members] - first[:-1], np.diff(first))
    at = order[where]
    code = place = mode.levels.code[at]
    level = np.broadcast_to(np.arange(mode.levels.count), (count, mode.levels.count))
    if mode.levels.count and not every:
        new = (np.diff(code, prepend=-1) != 0) | (np.diff(cluster, prepend=-1) != 0)
        begins = np.flatnonzero(new)
        found = np.bincount(cluster[begins], minlength=count)
        place = np.cumsum(new) - 1 - np.repeat(np.cumsum(found) - found, np.diff(first))
        level = np.full((count, int(found.max(initial=0))), mode.levels.count, dtype=np.intp)
        level[cluster[begins], place[begins]] = code[begins]
    products, score = np.zeros((count, width, width)), np.zeros((count, width))
    met, curvature, own = (
        np.zeros((*level.shape, width)),
        np.zeros(level.shape),
        np.zeros(level.shape),
    )
    for piece in _pieces(0, first[-1], width):
        rows, g, k = at[piece], cluster[piece], place[piece]
        root = np.sqrt(mode.curvature[rows])
        r = _over(mode.score[rows], root)
        each = mode.rows(rows, root)
        cut = np.clip(first[g[0] : g[-1] + 2] - piece.start, 0, len(rows))
        for i, (a, b) in enumerate(zip(cut[:-1], cut[1:]), start=g[0]):
            products[i] += each[a:b].T @ each[a:b]
            score[i] += r[a:b] @ each[a:b]
        if mode.levels.count:
            begin = np.flatnonzero((np.diff(k, prepend=-1) != 0) | (np.diff(g, prepend=-1) != 0))
            met[g[begin], k[begin]] += np.add.reduceat(root[:, None] * each, begin)
            curvature[g[begin], k[begin]] += np.add.reduceat(root**2, begin)
            own[g[begin], k[begin]] += np.add.reduceat(root * r, begin)
    return _Sums(products, score, level, met, curvature, own)


def _from_sums(
    mode: Mode,
    directions: Directions,
    sums: _Sums,
    leave_out: bool = False,
) -> _Batch:
    """Evaluate a batch from per-cluster cross-products and scores."""
    each_way, inverse, part = directions.each, mode.inverse, directions.mine
    products, score, level, met = sums.products, sums.score, sums.level, sums.met
    pull, turned = mode.pull[level], np.swapaxes(met, 1, 2)
    through, beside = products @ each_way, met @ each_way
    shown = _shown(mode, directions, score, level, sums.own)
    carried = directions.total(np.sum(each_way * through, axis=1))
    absorbed = np.sum(through * (inverse @ through), axis=1)
    absorbed = directions.total(absorbed + np.sum(pull[..., None] * beside**2, axis=1))
    if part is not None:
        weight, lifted = directions.weight[level] * pull, np.swapaxes(mode.carry[level], 1, 2)
        once = lifted @ (weight[..., None] * met)
        twice = lifted @ ((weight * pull * sums.curvature)[..., None] * met)
        whole = products @ inverse @ products + turned @ (pull[..., None] * met)
        carried[:, part] = np.sum(
            products * directions.within + 2.0 * inverse * once, axis=(1, 2)
        ) + np.sum(weight * pull * sums.curvature, axis=1)
        absorbed[:, part] = np.sum(
            directions.within * whole + 2.0 * inverse * (once @ inverse @ products + twice),
            axis=(1, 2),
        ) + np.sum(
            weight * pull * (np.sum(met @ inverse * met, axis=2) + sums.curvature**2 * pull), axis=1
        )
    if not leave_out:
        return _Batch(shown, carried, absorbed)
    # Re-eliminate random effect levels without the cluster, then remove the cluster from core.
    rest = mode.precision[level] - sums.curvature
    left = _over(np.ones(rest.shape), rest)
    now = products + turned @ (left[..., None] * met)
    moved = score + np.matmul((left * sums.own)[:, None], met)[:, 0]
    system, alone = np.eye(len(inverse)) - now @ inverse, None
    sole = _may_settle(system, np.sum(now * inverse, axis=(1, 2)))
    change = np.empty(moved.shape)
    change[~sole] = np.linalg.solve(system[~sole], moved[~sole, :, None])[..., 0] @ inverse
    if np.any(sole):
        half = mode.half
        found, which, gone = _without(half.T @ now[sole] @ half, moved[sole] @ half)
        change[sole], gone = found @ half.T, gone @ half.T
        at = np.flatnonzero(sole)[which]
        alone = mode.every(gone, level[at], left[at] * np.matmul(met[at], gone[..., None])[..., 0])
    own = left * (sums.own + np.matmul(met, change[..., None])[..., 0])
    return _Batch(shown, carried, absorbed, change, level, own, alone)
