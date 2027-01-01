"""Coefficient directions for measuring cluster noise beside solved-out levels.

``Directions`` builds ``U = A^+ D'`` for each ``Part`` and evaluates cluster quantities over every
part's slice: ``along`` for rows times ``U``, ``shown`` for ``|U' s|^2``, ``quadratic`` for
``tr(U' M U)`` and ``total`` for summing direction columns within parts. ``pulled`` applies each
level's inverse-precision block to its coefficient entries.

Not here: the fitted mode (``reml.cluster_mode``), the eliminated levels
(``reml.cluster_levels``), and the cluster sums and jackknife covariances
(``reml.cluster_noise``).

Method: in Schur-complement coordinates where rows carry ``z_o + F_k' z_k``, a solved-out level
``k`` has direction ``F_k C^+`` on the core columns ``o`` and inverse precision ``l_k^+`` on its
own block. A random effect's levels form one part of many directions summed level by level, a
factor's levels form one part each, and any intercept centred over the levels combines all of them.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from superglm.reml.cluster_levels import times
from superglm.reml.cluster_mode import Mode, Part


class Directions:
    """Stacked part directions ``U = A^+ D'`` and reductions over each part's slice.

    ``each`` has a column a direction, over ``o``. Per coefficient of a solved-out level (level,
    link predictor), ``part`` is the part it is measured in and ``column`` its own direction (one
    past the last for none), ``weight`` its weight in the part and ``lifted`` its direction over
    ``o``. ``mine`` maps the part of a random effect's levels, which has no columns in ``each``, to
    its predictor; ``overall`` holds the intercepts' parts with their entries on the levels.
    """

    def __init__(self, mode: Mode, parts: Sequence[Part]) -> None:
        width, levels = len(mode.data), mode.levels
        self.parts, self.mine = mode.parts(parts)
        self.roots = np.hstack([np.zeros((width, 0)), *(_across(width, p) for p in self.parts)])
        self.each, self.pull = mode.inverse @ self.roots, mode.pull
        self.first = np.cumsum([0] + [len(part.root) for part in self.parts])[:-1]
        self.empty = np.array([len(part.root) == 0 for part in self.parts], dtype=bool)
        shape = levels.count + 1, levels.size
        self.part, self.weight = np.full(shape, len(parts)), np.zeros(shape)
        self.column = np.full(shape, self.each.shape[1])
        self.lifted = mode.carry @ mode.inverse
        single = {int(p.at[0]): i for i, p in enumerate(parts) if isinstance(p.at, np.ndarray)}
        for at, column in enumerate(levels.columns.tolist()):
            if (i := single.get(column)) is not None:
                own = divmod(at, levels.size)
                self.part[own], self.column[own], self.weight[own] = i, self.first[i], 1.0
                self.lifted[own] = self.each[:, self.first[i]]
        #: ``C^+ F' m F C^+`` with ``m`` the weights of a random effect's levels.
        self.within = {}
        for i, a in self.mine.items():
            self.part[:-1, a], self.weight[:-1, a] = i, np.sum(parts[i].root ** 2, axis=0)
            its = self.lifted[:, a]
            self.within[i] = its.T @ (self.weight[:, a, None] * its)
        self.overall = []
        for at in np.flatnonzero(np.any(levels.centring != 0.0, axis=0)):
            if (i := single.get(int(mode.others[at]))) is not None:
                entries = levels.centring[:, at].reshape(-1, levels.size, 1)
                self.overall.append(
                    (i, np.vstack([(mode.pull[:-1] @ entries)[..., 0], np.zeros(levels.size)]))
                )

    def along(self, through: NDArray, level: NDArray, lever: NDArray) -> NDArray[np.float64]:
        """Compute rows times ``U`` from rows times ``C^+`` (last axis), per part's own columns.

        ``level`` gives each row's solved-out level code (``levels.count`` for none) and ``lever``
        gives its entries in that level's columns.
        """
        flat = through.reshape(-1, through.shape[-1])
        found = np.zeros((len(flat), self.each.shape[1] + 1))
        for first, part in zip(self.first, self.parts, strict=True):
            found[:, first : first + len(part.root)] = flat[:, part.at] @ part.root.T
        level, lever = level.ravel(), lever.reshape(len(flat), -1)
        found[np.arange(len(flat))[:, None], self.column[level]] += pulled(self.pull[level], lever)
        for i, evenly in self.overall:
            found[:, self.first[i]] += np.sum(lever * evenly[level], axis=1)
        return found[:, :-1].reshape(*through.shape[:-1], -1)

    def total(self, columns: NDArray) -> NDArray[np.float64]:
        """Sum ``columns`` (one per direction, on the last axis) within each part."""
        padded = np.concatenate([columns, np.zeros((*columns.shape[:-1], 1))], axis=-1)
        summed = (
            np.add.reduceat(padded, self.first, axis=-1) if len(self.first) else padded[..., :0]
        )
        return np.where(self.empty, 0.0, summed)

    def shown(self, score: NDArray, level: NDArray, own: NDArray) -> NDArray[np.float64]:
        """Compute ``|U' s_g|^2`` per part from core scores ``score`` and level scores ``own``."""
        moved, weight = pulled(self.pull[level], own), self.weight[level]
        columns = score @ self.each + _placed(moved, self.column[level], self.each.shape[1])
        for i, evenly in self.overall:
            columns[:, self.first[i]] += np.sum(evenly[level] * own, axis=(1, 2))
        shown = self.total(columns**2)
        for i, a in self.mine.items():
            its = weight[..., a] * moved[..., a]
            across = np.matmul(its[:, None], self.lifted[level][..., a, :])[:, 0]
            shown[:, i] = np.sum((score @ self.within[i] + 2.0 * across) * score, axis=1)
            shown[:, i] += np.sum(its * moved[..., a], axis=1)
        return shown

    def quadratic(self, core: NDArray, across: NDArray, own: NDArray, level) -> NDArray[np.float64]:
        """Compute ``tr(U' M U)`` per part for a per-cluster symmetric ``M``, excluding ``overall``.

        ``core`` is the ``o`` block, ``across`` gives the rows at ``level`` over ``o``, and ``own``
        holds the diagonal level blocks there. Parts in ``overall`` omit their level terms here.
        """
        found = self.total(np.sum(self.each * (core @ self.each), axis=1))
        for i, within in self.within.items():
            found[:, i] = np.sum(core * within, axis=(1, 2))
        pull = self.pull[level]
        beside = 2.0 * np.einsum("...d,...d->...", times(pull, across), self.lifted[level])
        beside += np.sum(times(pull, own) * pull, axis=3)
        return found + _placed(self.weight[level] * beside, self.part[level], len(self.parts))


def pulled(pull: NDArray[np.float64], own: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply each level's inverse-precision block in ``pull`` to its vector entries in ``own``."""
    return times(pull, own[..., None])[..., 0]


def _across(width: int, part: Part) -> NDArray[np.float64]:
    full = np.zeros((width, len(part.root)))
    full[part.at] = part.root.T
    return full


def _placed(values: NDArray, at: NDArray[np.intp], count: int) -> NDArray[np.float64]:
    """Sum each cluster's ``values`` into ``count`` output columns indexed by ``at``.

    Entries with index ``count`` (one past the last column) are discarded.
    """
    each = values.reshape(len(values), -1)
    place = at.reshape(*at.shape[:-2], -1) + (count + 1) * np.arange(len(each))[:, None]
    found = np.bincount(place.ravel(), each.ravel(), len(each) * (count + 1))
    return found.reshape(len(each), count + 1)[:, :-1]
