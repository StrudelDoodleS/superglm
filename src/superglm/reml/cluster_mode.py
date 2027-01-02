"""Fitted coefficient mode in the form cluster noise needs, and compact row sums over clusters.

``Mode`` holds a penalised coefficient mode in centred coordinates with the levels of the widest
factor or random effect solved out. ``Part`` names a curve or coefficient to measure, ``Spread``
accumulates outer products of coefficient changes, ``half_of`` factors a symmetric covariance on
unit-variance columns, and ``summed_rows`` sums design rows over cluster ranges without forming a
dense matrix.

Not here: the eliminated levels and term selection (``reml.cluster_levels``), measured directions
(``reml.cluster_directions``), cluster noise and jackknife covariances (``reml.cluster_noise``),
errors of single-cluster levels (``reml.cluster_inside``), smoothing uncertainty
(``reml.cluster_allowance``), the rows of several link predictors (``reml.stacked_rows``), and the
fits that produce a mode (``model.cluster_rows``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import scipy.linalg
import scipy.sparse
from numpy.typing import NDArray

from superglm._parallel import resolve_max_memory
from superglm.group_matrix import DesignMatrix, RandomEffectGroupMatrix, SparseSSPGroupMatrix
from superglm.reml.cluster_levels import (
    _REPEATED,
    Levels,
    over,
    repeated,
    term_taken_out,
    wide_terms,
)

# Memory limit in bytes per cluster batch (capped at a quarter of max_memory), sized to stay within
# a core's cache: measuring 3,000 clusters of 20 rows took 162 ms at 32 MB, 79 at 4 and 114 at 1.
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
class _Sums:
    """Per-cluster weighted row sums over the core columns and the solved-out levels met.

    First axis indexes clusters: ``products`` is ``J``, ``score`` is ``t``, and for each ``level``
    met, ``met`` is the row sum ``R``, ``curvature`` is the level block ``h`` and ``own`` is the
    level score ``s``. Those three carry ``Levels.size`` axes for the level's coefficients
    (``(size, width)``, ``(size, size)`` and ``(size,)``).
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
        width, levels = len(mode.data), len(mode.levels.columns)
        return cls(np.zeros((width,) * 2), np.zeros((width, levels)), np.zeros((levels,) * 2))

    def add(self, change: NDArray, level: NDArray, own: NDArray) -> None:
        """Accumulate ``change`` (cluster, core) and ``own`` (cluster, level, its coefficients) at
        ``level``."""
        self.core += change.T @ change
        if self.own.size:
            size = own.shape[2]
            level = level[..., None] * size + np.arange(size)
            start = np.arange(0, level.size + 1, level.shape[1] * size)
            shape = (len(change), len(self.own) + size)
            each = scipy.sparse.csr_array((own.ravel(), level.ravel(), start), shape=shape)
            each.sum_duplicates()
            each = each[:, :-size]
            each.eliminate_zeros()
            # When clusters encounter many levels, a dense product is faster than sparse.
            if 8 * each.nnz > len(change) * len(self.own):
                each = each.toarray()
            self.across += (each.T @ change).T
            own = each.T @ each
            self.own += own if isinstance(own, np.ndarray) else own.toarray()


@dataclass(frozen=True)
class Mode:
    """Penalised coefficient mode at fixed smoothing with the levels of the widest term solved out.

    Let ``o`` denote the intercept and slopes of the remaining terms, and ``l_k = h_k + penalty_k``.
    Solving out level ``k`` maps its row ``z`` to ``z_o + F_k`` with
    ``F_k = -H_ko / l_k``, replaces ``A`` by ``C = A_oo - H_ok H_ko / l``, and adds ``1 / l_k``
    to ``z' A^+ z`` for two rows sharing level ``k``. Cluster sums then operate on ``o`` alone.
    ``design``, ``centre``, ``data`` (``H_oo``), ``penalty`` (``S_oo``) and ``inverse`` (``C^+``)
    are over ``o`` with the intercept centred at no level; ``beta`` holds all slopes; ``score``
    and ``curvature`` are per row in solver units; ``phi`` is the row dispersion in the same units.
    ``tilt``, when present, adds an outer-criterion score contribution to each column of
    ``(centred intercept, all slopes)`` alongside the row scores and smoothing penalty. ``effect``
    marks the widest random effect of a ``SuperGLM``, whether solved out or not: its straight-curve
    bound uses uncentred level curvature, it is never measured as one block, and its smoothing
    allowance is omitted above ``cluster_allowance._KNOWN`` levels. When set, ``bread`` maps a
    first-order change in ``(centred intercept, all slopes)`` from this mode's curvature into the
    fit's terminal curvature. ``turn``, set by ``apart``, maps coefficients back to those of the
    given ``o``, which ``design``, ``centre``, ``beta`` and ``tilt`` stay on.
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
    effect: slice | None = None
    tilt: NDArray[np.float64] | None = None
    bread: NDArray[np.float64] | None = None
    turn: NDArray[np.float64] | None = None

    @classmethod
    def solved(cls, design, centre, score, curvature, beta, inverse, data, penalty, phi) -> Mode:
        """Build a ``Mode`` with no levels solved out from solver matrices.

        Matrices are indexed over ``(centred intercept, slopes)``.
        """
        code, met = np.zeros(design.n, dtype=np.intp), np.zeros((0, 1, len(data)))
        levels = Levels((slice(0, 0),), code, met[:, :, :1], met[:, 0, :1], met, met[:, 0])
        return cls(design, centre, score, curvature, beta, inverse, data, penalty, phi, levels)

    @classmethod
    def beside_levels(
        cls, design, i, score, curvature, beta, penalty, phi, kept: dict, slopes: Callable
    ) -> Mode | None:
        """Build a ``Mode`` with the levels of term ``i`` solved out in one row pass.

        ``penalty`` is indexed over ``(intercept, slopes)``. ``kept`` caches the row-pass sums and
        reuses them across calls while ``curvature`` is bit-for-bit identical. ``slopes(at)``
        returns the principal block of the solver's slope inverse at 0-based slope indices ``at``
        when ``_inverse`` drops a direction. Returns ``None`` when term ``i`` is a factor and
        ``repeated`` detects collinearity in the reduced system.
        """
        from superglm.solvers.centered_system import _design_leaf_parts, build_centered_system

        at, code, others = term_taken_out(design, i)
        at = slice(1 + at.start, 1 + at.stop)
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
            count = at.stop - at.start
            start = np.concatenate(([0], np.cumsum(np.bincount(code, minlength=count)[:count])))
            order = np.argsort(code, kind="stable")[: start[-1]]  # rows at no level come last
            middle = centre[0] if centre[1] is None else centre[0] + centre[1]
            leaves = _design_leaf_parts(others).parts
            met = summed_rows(others, leaves, middle, curvature[order], order, start)
            kept.update(curvature=curvature, data=data, centre=centre, met=met)
        data, met = kept["data"], kept["met"]
        others_at = np.delete(np.arange(len(penalty)), at)
        centring = np.zeros_like(met)
        centring[:, 0] = met[:, 0] / data[0, 0]
        own = met[:, :1, None], np.diag(penalty)[at][:, None], met[:, None], centring
        effects = [type(matrix) is RandomEffectGroupMatrix for matrix in design.group_matrices]
        levels = Levels((at,), code, *own, effect=effects[i])
        beside, centre = penalty[np.ix_(others_at, others_at)], kept["centre"]
        found = cls(others, centre, score, curvature, beta, data, data, beside, phi, levels)
        whole = found.told + beside
        if not effects[i] and repeated(whole, np.diag(data) + np.diag(beside)):
            return None
        if any(effects):
            own = term_taken_out(design, wide_terms(design)[-1])[0]
            found = replace(found, effect=slice(1 + own.start, 1 + own.stop))
        return replace(found, inverse=_inverse(whole, lambda: slopes(others_at[1:] - 1)))

    @property  # Not cached: a mode that held itself would outlive its use.
    def apart(self) -> Mode:
        """Return this mode with near-copies swapped for what tells them apart, or ``self``."""
        return self._swapped or self

    @cached_property
    def _swapped(self) -> Mode | None:
        """Return ``apart`` when near-copies are present, else ``None``.

        A near-copy's variance is inflated by the others more than ``1 / _REPEATED`` times. Pivoted
        Cholesky of the scaled inverse (Higham, *Accuracy and Stability of Numerical Algorithms*,
        2nd ed., 2002, sec. 10.3) finds what they do not explain of it at unit scale; its sums are
        rebuilt from the rows so the cluster jackknife runs in well-scaled columns (MacKinnon,
        Nielsen and Webb, *J. Appl. Econometrics* 38, 2023, arXiv:2301.04527, eqs 13--14).
        """
        if np.max(np.diag(self.told) * np.diag(self.inverse)) * _REPEATED <= 1.0:
            return None
        size = np.sqrt(np.maximum(np.diag(self.told), 1e-300))
        unit, turn = size[:, None] * self.inverse * size, np.eye(len(size))
        lead, order, rank, _ = scipy.linalg.lapack.dpstrf(unit, lower=1)
        near = order[:rank][np.diag(lead)[:rank] ** 2 * _REPEATED > 1.0] - 1
        lead, at = np.tril(lead)[:, : len(near)], order[:, None] - 1
        # Drop loadings at or below unit scale so uninvolved columns keep their own basis.
        turn[at, near] = np.where(np.abs(lead) > 1.0, lead, 0.0) / size[at]
        middle, its = self.middle[self.others[1:] - 1], turn[:, near]
        along = np.column_stack([self.design.matvec(own) for own in its[1:].T])
        along += its[0] - middle @ its[1:]
        each = self.curvature[:, None] * along
        slopes = np.column_stack([self.design.rmatvec(own) for own in each.T])
        slopes -= np.outer(middle, np.sum(each, axis=0))
        sums = np.vstack([its[0] * self.data[0, 0], slopes])  # No centred slope meets it.
        sums[near] = along.T @ each
        data, levels = np.array(self.data), replace(self.levels, met=self.levels.met @ turn)
        data[:, near], data[near] = sums, sums.T
        penalty = turn.T @ self.penalty @ turn
        found = replace(self, turn=turn, levels=levels, data=data, penalty=penalty)
        return replace(found, inverse=_inverse(found.told + found.penalty))

    def swapped(self, rows: NDArray[np.float64]) -> NDArray[np.float64]:
        """Put ``rows`` over the given core columns ``o`` in this mode's columns, in place."""
        if self.turn is not None:
            near = np.any(self.turn != np.eye(len(self.turn)), axis=0)
            rows[..., near] = rows @ self.turn[:, near]
        return rows

    def given(self, rows: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map 2D coefficient ``rows`` over ``(intercept, slopes)`` back to the given columns."""
        if self.turn is None:
            return rows
        found = np.array(rows)
        found[:, self.others] = rows[:, self.others] @ self.turn.T
        return found

    def spread_out(self, covariance: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map ``covariance`` over ``(intercept, slopes)`` back to the given columns."""
        return self.given(self.given(covariance).T).T

    @cached_property
    def others(self) -> NDArray[np.intp]:
        """Indices of the non-level columns ``o`` in ``(intercept, slopes)``."""
        columns = self.levels.columns
        return np.delete(np.arange(len(self.data) + len(columns)), columns)

    @cached_property
    def leaves(self) -> tuple:
        from superglm.solvers.centered_system import _design_leaf_parts

        return _design_leaf_parts(self.design).parts

    @cached_property
    def middle(self) -> NDArray[np.float64]:
        """Curvature-weighted mean of every slope column relative to the mode's intercept.

        Entries are ``0`` where columns are centred on a predictor's own intercept rather than
        column 0 (as recorded in ``Levels.centring``).
        """
        high, low = self.centre
        return self._every(high if low is None else high + low, self.levels.centring[:, 0])[1:]

    @cached_property
    def spread(self) -> NDArray[np.float64]:
        """Total curvature, followed by each slope's curvature-weighted sum of squares.

        Sums are centred on each column's mean, except for the levels of ``effect``.
        """
        own = np.diagonal(self.levels.information, axis1=1, axis2=2).ravel()
        own = own * (1.0 - np.sum(self.levels.centring, axis=1))
        size, total = self._every(np.diag(self.data)[1:], own), self.data[0, 0]
        size[0] = total
        if self.effect is not None:
            size[self.effect] += np.append(0.0, self.middle)[self.effect] ** 2 * total
        return size

    @cached_property
    def empty(self) -> NDArray[np.bool_]:
        """Flag slopes of ``(intercept, all slopes)`` with no curvature on positive-weight rows."""
        return np.append(False, self.spread[1:] <= 0.0)

    def without(self, columns: NDArray[np.bool_]) -> Mode:
        """Return a copy with ``columns`` of ``(intercept, slopes)`` zeroed out of the design.

        Beside near-copies, assumes ``columns`` carry no data coupling to the rest (unseen curves).
        """
        gone = columns[self.others]
        if not np.any(gone):
            return self
        data, penalty, met = (np.array(x) for x in (self.data, self.penalty, self.levels.met))
        for each in (data, penalty):
            each[gone], each[:, gone] = 0.0, 0.0
        met[..., gone] = 0.0
        found = replace(self, data=data, penalty=penalty, levels=replace(self.levels, met=met))
        if self.apart is not self:  # Keep the solver inverse where re-inverting loses near-copies.
            return replace(found, inverse=np.where(gone | gone[:, None], 0.0, self.inverse))
        return replace(found, inverse=_inverse(found.told + penalty))

    @cached_property
    def pull(self) -> NDArray[np.float64]:
        """Inverse precision ``(H_kk + S_kk)^+`` per level, with a trailing zero block.

        Holds a ``size x size`` block per level (scalar ``1 / l_k`` for one predictor). The
        trailing zero block serves rows at no level.
        """
        return self.levels.half @ self.levels.half.transpose(0, 2, 1)

    @cached_property
    def scale(self) -> NDArray[np.float64]:
        """Curvature-weighted standard deviation per column of ``(centred intercept, all slopes)``.

        The levels of ``effect`` are not centred (as in ``spread``). Zero-variance columns and the
        leading intercept return ``1.0``.
        """
        size = self.spread / self.data[0, 0]
        return np.where(size > 0.0, np.sqrt(np.maximum(size, 0.0)), 1.0)

    @cached_property
    def carry(self) -> NDArray[np.float64]:
        """Row shift ``F`` added per solved-out level, with a trailing zero row for no level."""
        met = self.levels.met
        return np.concatenate([-self.pull[:-1] @ met, np.zeros((1, *met.shape[1:]))])

    @property
    def lifts(self) -> NDArray[np.float64]:
        """Flattened level shifts ``F`` of shape ``(len(Levels.columns), len(data))``."""
        return self.carry[:-1].reshape(-1, len(self.data))

    @cached_property
    def onto(self) -> NDArray[np.float64]:
        """Linear map from core ``o`` to the given ``(centred intercept, slopes)``."""
        found = np.zeros((len(self.data) + len(self.lifts), len(self.data)))
        found[self.others] = np.eye(len(self.data)) + self.levels.centring.T @ self.lifts
        found[self.levels.columns] = self.lifts
        return self.given(found.T).T

    @cached_property
    def told(self) -> NDArray[np.float64]:
        """Information on ``o`` with the levels' penalty folded into the data: ``C - S_oo``."""
        return self.data + self.levels.met.reshape(self.lifts.shape).T @ self.lifts

    @cached_property
    def sums(self) -> _Sums:
        """Full-dataset row sums formatted as a single cluster."""
        levels, lifts = self.levels, self.lifts
        met = levels.met + levels.information @ self.carry[:-1]
        products = self.told + met.reshape(lifts.shape).T @ lifts
        return _Sums(
            products[None],
            np.zeros((1, len(products))),
            np.arange(levels.count)[None],
            met[None],
            levels.information[None],
            np.zeros((1, levels.count, levels.size)),
        )

    @cached_property
    def right(self) -> NDArray[np.float64]:
        """Right-hand side ``C @ beta_o`` formed from data products and summed scores.

        Avoids multiplying by ``S_oo``, which would introduce rounding error at large smoothing
        parameters.
        """
        core, own = self._target
        return core + own @ self.lifts

    @cached_property
    def _target(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``A @ beta`` split into ``o`` and uncentred solved-out levels.

        Formed from data products, summed row scores and ``tilt`` rather than multiplying by ``S``,
        preserving outer-criterion terms on columns not balanced by a smoothing penalty.
        """
        high, low = self.centre
        total, levels = float(np.sum(self.score)), self.levels
        slopes = self.design.rmatvec(self.score) - (high if low is None else high + low) * total
        met, effects = levels.met.reshape(self.lifts.shape), self._effects
        core = self.data @ self._fitted + met.T @ effects + self.swapped(np.append(total, slopes))
        own = levels.information @ effects.reshape(levels.count, levels.size, 1)
        for a, each in enumerate(levels.times(self.score, np.arange(len(self.score))).T):
            own[:, a, 0] += np.bincount(levels.code, each, levels.count + 1)[: levels.count]
        whole = own.ravel() + met @ self._fitted
        if self.tilt is None:
            return core, whole
        beside = self.swapped(self.tilt[self.others])
        return core + beside, whole + self.tilt[levels.columns] + levels.centring @ beside

    @cached_property
    def _fitted(self) -> NDArray[np.float64]:
        """Coefficients on ``o`` for a zero-mean response, intercept shifted by the levels' mean."""
        own = np.append(0.0, self.beta[self.others[1:] - 1])
        own = own if self.turn is None else np.linalg.solve(self.turn, own)
        return own - self._effects @ self.levels.centring

    @property
    def _effects(self) -> NDArray[np.float64]:
        """Fitted coefficients of the solved-out levels, ordered by ``Levels.columns``."""
        return np.append(0.0, self.beta)[self.levels.columns]

    def _every(self, others: NDArray, levels: NDArray) -> NDArray[np.float64]:
        """Combine ``others`` and ``levels`` into ``(intercept, slopes)`` with a zero intercept."""
        found = np.zeros(len(self.data) + len(levels))
        found[self.others[1:]], found[self.levels.columns] = others, levels
        return found

    def dense(self) -> tuple[NDArray, NDArray, NDArray]:
        """Return dense ``(H, S, A @ beta)`` over ``(centred intercept, slopes)`` with levels."""
        levels, o, k = self.levels, self.others, self.levels.columns
        data, penalty = np.zeros((2, len(o) + len(k), len(o) + len(k)))
        data[np.ix_(o, o)], penalty[np.ix_(o, o)] = self.data, self.penalty
        met, moved = levels.met.reshape(self.lifts.shape), levels.centring @ self.data
        data[np.ix_(k, o)], data[np.ix_(o, k)] = met - moved, (met - moved).T
        among = (met - 0.5 * moved) @ levels.centring.T
        data[np.ix_(k, k)], penalty[k, k] = -among - among.T, levels.penalty.ravel()
        each = k.reshape(-1, levels.size)
        data[each[:, :, None], each[:, None]] += levels.information
        right, (core, own) = np.zeros(len(data)), self._target
        right[o], right[k] = np.append(0.0, core[1:]), own
        right[k] -= levels.centring @ right[o]
        return data, penalty, right

    def parts(self, parts: Sequence[Part]) -> tuple[list[Part], dict[int, int]]:
        """Map ``parts`` onto ``o``, with ``{index: predictor}`` of those on the solved-out levels.

        Replaces a solved-out level part with an empty ``Part``.
        """
        found, mine, levels = [], {}, self.levels
        for i, part in enumerate(parts):
            own, root = part.at, part.root
            if isinstance(own, slice) and own in levels.at:
                mine[i] = levels.at.index(own)
                found.append(Part(slice(0, 0), np.zeros((0, 0))))
            elif self.turn is not None:  # Swapped columns may carry part of ``own`` via ``onto``.
                on = np.flatnonzero(np.any(self.onto[own], axis=0))
                found.append(Part(on, root @ self.onto[own][:, on]))
            elif isinstance(own, np.ndarray):
                every = slice(0, len(self.data))
                found.append(Part(every, root @ self.onto[own]) if levels.count else part)
            else:
                first = int(np.searchsorted(self.others, own.start))
                found.append(Part(slice(first, first + own.stop - own.start), root))
        return found, mine

    def rows(self, at: NDArray[np.intp], scale: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate rows ``at`` on ``o`` with levels solved out, each row scaled by ``scale``."""
        from superglm.inference.sandwich import _fill_centred
        from superglm.reml.stacked_rows import StackedRows

        found = np.empty((len(at), len(self.data)))
        if isinstance(self.design, StackedRows):
            found[:, 0] = 0.0
            self.design.fill(at, scale, found[:, 1:])
        else:
            found[:, 0] = scale
            high, low = self.centre
            about = {"center": high, "center_lo": low, "row_scale": scale}
            _fill_centred(self.leaves, at, self.design.p, **about, out=found[:, 1:])
        found = self.swapped(found)
        if self.levels.count:
            lever, carry = self.levels.times(scale, at), self.carry[self.levels.code[at]]
            found += np.einsum("ma,mad->md", lever, carry)
        return found

    def taken(self, at: slice, penalty: NDArray[np.float64]) -> float:
        """Compute ``tr(A^+ P)`` for a penalty matrix ``P`` on ``at`` (unswapped modes only)."""
        (part,), mine = self.parts([Part(at, penalty)])
        if not mine:
            return float(np.sum(self.inverse[part.at, part.at] * penalty))
        return float(np.sum(np.diag(penalty) * self._own_inverse[:, mine[0]]))

    @cached_property
    def _own_inverse(self) -> NDArray[np.float64]:
        """Diagonal entries of ``A^+`` on the solved-out levels, shaped ``(count, size)``."""
        lifted = np.sum(self.lifts @ self.inverse * self.lifts, axis=1)
        own = np.diagonal(self.pull[:-1], axis1=1, axis2=2)
        return own + lifted.reshape(own.shape)

    def against_data(self, at: slice, penalty: NDArray, rank: int) -> NDArray[np.float64]:
        """Return generalised eigenvalues of ``penalty`` against the data block on ``at`` alone.

        Requires an unswapped mode (``turn is None``). Returns one value for each of the penalty's
        ``rank`` directions. A tiny ridge keeps the
        data block invertible; directions where the ridge supplies at least half the denominator
        carry no data information (such as the penalised part of a curve on a two-valued column)
        and are returned as ``inf``.
        """
        if at == self.effect:
            data = self.spread[at]
            least = 1e-12 * max(float(np.mean(data)), 1e-300)
            values, own = np.diag(penalty) / (data + least), data / (data + least)
        else:
            (part,), mine = self.parts([Part(at, penalty)])
            data = self.dense()[0][at, at] if mine else np.array(self.data[part.at, part.at])
            least = 1e-12 * max(float(np.trace(data)) / len(data), 1e-300)
            data[np.diag_indices_from(data)] += least
            values, axes = scipy.linalg.eigh(penalty, data, check_finite=False)
            own = 1.0 - least * np.sum(axes**2, axis=0)
        found = np.argsort(values)[len(values) - rank :]
        return np.where(own[found] > 0.5, values[found], np.inf)

    @cached_property
    def freedom(self) -> NDArray[np.float64]:
        """Per-column effective degrees of freedom over ``(intercept, slopes)``.

        Computed on the core columns ``o`` via ``diag(C^+ told)`` and on the levels by what their
        penalty leaves; returns ``0`` on the intercept and on ``effect``.
        """
        own, levels = np.sum(self.inverse * self.told, axis=1), self.levels
        left = (self._own_inverse > 0.0) - levels.penalty * self._own_inverse
        found = self._every(own[1:], left.ravel())
        if self.effect is not None:
            found[self.effect] = 0.0
        return found

    @cached_property
    def half(self) -> NDArray[np.float64]:
        """Factor ``R`` of the core inverse satisfying ``R R' = C^+``."""
        return half_of(self.inverse)

    def every(self, change: NDArray, level: NDArray, own: NDArray) -> NDArray[np.float64]:
        """Expand core ``change`` and level ``own`` over ``(centred intercept, all slopes)``.

        One row per change; ``own`` adds into the solved-out levels indexed by ``level``.
        """
        found = np.empty((len(change), len(self.data) + len(self.lifts)))
        each = np.zeros((len(change), self.levels.count + 1, self.levels.size))
        np.add.at(each, (np.arange(len(change))[:, None], level), own)
        levels = each[:, :-1].reshape(len(change), len(self.lifts)) + change @ self.lifts.T
        found[:, self.others] = change + levels @ self.levels.centring
        found[:, self.levels.columns] = levels
        return found

    def whole(self, spread: Spread) -> NDArray[np.float64]:
        """Expand ``spread`` into a sum of ``v v'`` over ``(centred intercept, all slopes)``."""
        o, k, lifted, turn = self.others, self.levels.columns, self.lifts, self.levels.centring
        found = np.empty((len(o) + len(k),) * 2)
        across, beside = lifted @ spread.core + spread.across.T, lifted @ spread.across
        among = lifted @ spread.core @ lifted.T + beside + beside.T + spread.own
        # The levels centred: their effects at their means go to the intercept.
        moved = turn.T @ (across + 0.5 * among @ turn)
        found[np.ix_(o, o)] = spread.core + moved + moved.T
        across = across + among @ turn
        found[np.ix_(k, o)], found[np.ix_(o, k)], found[np.ix_(k, k)] = across, across.T, among
        return found


def summed_rows(design, leaves, centre, values, rows, start) -> NDArray[np.float64]:
    """Sum ``values``-weighted rows of ``(1, centred design)`` over ranges marked by ``start``.

    Accumulates directly from each term's compact representation in ``leaves`` without forming a
    dense design matrix. Delegates to ``StackedRows.summed`` when ``design`` is a ``StackedRows``.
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
    """Yield slices of consecutive clusters that fit the batch budget once padded to their widest.

    ``each`` gives the bytes of each cluster alone. Always yields at least one cluster per batch.
    """
    budget = min(_BATCH_BYTES, resolve_max_memory() // 4)
    first = 0
    while first < len(sizes):
        widest = np.maximum.accumulate(each[first:])
        within = widest * np.arange(1, len(widest) + 1) <= budget
        last = first + max(int(np.argmin(within)) if not within[-1] else len(within), 1)
        yield slice(first, last)
        first = last


def _pieces(first: int, last: int, width: int) -> Iterator[slice]:
    """Yield index slices from ``first`` to ``last`` fitting one dense row batch."""
    size = max(1, min(_BATCH_BYTES, resolve_max_memory() // 4) // (16 * width))
    return (slice(at, min(at + size, last)) for at in range(int(first), int(last), size))


def half_of(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``R`` with ``R R' = covariance``, its rank decided on columns of unit variance."""
    size = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    size = np.where(size > 0.0, size, 1.0)
    values, axes = np.linalg.eigh(covariance / size / size[:, None])
    seen = values > 1e-14 * max(float(values[-1]), 0.0)
    return size[:, None] * axes[:, seen] * np.sqrt(values[seen])


def _inverse(whole: NDArray[np.float64], fitted: Callable | None = None) -> NDArray[np.float64]:
    """Equilibrated pseudoinverse of a symmetric matrix over ``(centred intercept, slopes)``.

    Directions unobserved by both data rows and penalties are dropped. Rounding can hide a
    near-copy's among them: where ``fitted()``, the fit's own inverse over the slopes, still tells
    one apart, the dropped part is taken from there.
    """
    scale = over(np.ones(len(whole)), np.sqrt(np.maximum(np.diag(whole), 0.0)))
    values, axes = np.linalg.eigh(scale[:, None] * whole * scale)
    seen = values > 1e-12 * np.max(values, initial=0.0)
    half = scale[:, None] * axes[:, seen] / np.sqrt(values[seen])
    found = half @ half.T
    if fitted is not None and not np.all(seen):
        own, lost = scipy.linalg.block_diag(0.0, fitted()), axes[:, ~seen]
        if np.max(np.diag(whole) * np.diag(own)) * _REPEATED > 1.0:
            onto = scale[:, None] * (lost @ lost.T) * over(np.ones(len(scale)), scale)
            found += onto @ own @ onto.T
    return found
