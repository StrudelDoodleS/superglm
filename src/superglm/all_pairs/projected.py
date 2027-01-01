"""The REML profile of a fit whose pair coefficients are kept to a few stored directions.

``Stored`` takes the named terms off a space's small matrices (``krylov``) at one set of smoothing
values, and does only the new block's share of that when the space has grown. ``ProjectedProfile``
is the exact fit with the pairs kept to the space: small matrices only, so it is available at any
shrinkage without a kernel product.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.krylov import SPACE_FLOOR, SmallSpace, bordered
from superglm.all_pairs.named import SmoothingPoint, times
from superglm.all_pairs.profile import Point
from superglm.all_pairs.regression import Data

_EPS = float(np.finfo(np.float64).eps)


class Stored:
    """The regression with the pairs kept to a growing space, as ``climb`` steps in it.

    It keeps the last smoothing it was read at, so that a turn at the same smoothing factors
    nothing and eliminates the named terms from the new block only. ``P = I - W^(1/2) X A^-1 X'
    W^(1/2)`` takes the named terms off: ``plain`` is ``A^-1 X'W^(1/2)`` times the targets,
    ``squares`` each target's sum of squares under ``P``, ``outer`` is ``(M B)' P (M B)`` and
    ``right`` is ``(M B)' P`` times the targets.
    """

    def __init__(self, data: Data, space: SmallSpace):
        self.data, self.space = data, space
        self.fixed: SmoothingPoint | None = None
        self._whiten = np.zeros((0, 0))

    def _eliminate(self, fixed: SmoothingPoint) -> None:
        """Start again at other smoothing values, or after the space was compressed."""
        half = fixed.half(self.space.named_targets)
        self.fixed, self.plain = fixed, fixed.back(half)
        self.squares = np.maximum(self.space.target_squares - np.sum(half**2, axis=0), 0.0)
        self._solved, self._taken = np.zeros((len(half), 0)), np.zeros((0, 0))
        self._profile: ProjectedProfile | None = None

    def profile(self, lambdas: NDArray) -> ProjectedProfile:
        space = self.space
        if self.fixed is None or not np.array_equal(lambdas, self.fixed.lambdas):
            self._eliminate(self.data.smoothing.at(lambdas))
        held = len(self._taken)
        if held == space.size and self._profile is not None:
            return self._profile
        fresh = self.fixed.solve(space.cross[:, held:])
        self._solved = np.hstack([self._solved, fresh])
        self._taken = bordered(self._taken, space.cross.T @ fresh)
        self.outer = space.outer - self._taken
        self.right = space.right - self._solved.T @ space.named_targets
        if len(self._whiten) != space.size:
            self._whiten = space.whiten()
        self._profile = ProjectedProfile(self, self._whiten, self._solved)
        return self._profile

    def compress(self, keep: NDArray) -> float:
        """Compress the space to the directions ``keep`` of the last profile; returns their scale."""
        scale = self.space.compress(self._profile.directions @ keep)
        self._eliminate(self.fixed)
        return scale

    def distance(self, one: Point, two: Point) -> float:
        """The weighted sum of squares between two fits of the last profile."""
        pairs = self._profile.directions @ (one.pairs - two.pairs)
        return self.space.spread(one.named - two.named, pairs)


class ProjectedProfile:
    """``profile.Profile`` for the pairs kept to the stored space, with traces from the probes.

    Pair coordinates are along ``directions``, the eigenvectors of ``Z'QZ`` within the space, as
    combinations of the stored vectors. The effective coefficients come from the probes as the
    penalised residual sum of squares of the regression on ``Z z``, over ``lam``:
    ``z'C(C + lam I)^-1 z = (z'Cz - z'C(C + lam I)^-1 Cz) / lam``. Its error is second order in
    the residual of that regression.
    """

    def __init__(self, stored: Stored, whiten: NDArray, solved: NDArray):
        self.fixed, self.freedom = stored.fixed, stored.data.freedom
        self.plain, self.squares = stored.plain, stored.squares
        values, vectors = np.linalg.eigh(whiten.T @ stored.outer @ whiten)
        self._values, self.directions = np.maximum(values, 0.0), whiten @ vectors
        self._loads = self.directions.T @ stored.right
        self._solved = solved @ self.directions  # A^-1 X'WZ
        self.largest = float(self._values.max(initial=0.0))
        # NEON: the named terms come off in double precision, the pairs in single
        rounding = stored.data.rows * _EPS * stored.space.target_squares[0]
        self.least = max(rounding, SPACE_FLOOR * self.squares[0])
        self._last: Point | None = None

    @cached_property
    def _log_weights(self) -> tuple[NDArray, float]:
        """Weights ``w`` with ``z' log(I + C/lam) z = sum w log(1 + e/lam)``, and what ``e = 0`` holds."""
        squares = np.mean(self._loads[:, 1:] ** 2, axis=1)
        clear = self._values > 1e-12 * self.largest
        first = np.divide(squares, self._values, where=clear, out=np.zeros_like(squares))
        weights = np.divide(first, self._values, where=clear, out=np.zeros_like(squares))
        return weights, max(float(np.mean(self.squares[1:]) - first.sum()), 0.0)

    def _losses(self, shrinkages: NDArray) -> NDArray:
        """Each target's penalised residual sum of squares, (targets, shrinkages)."""
        shrunk = 1.0 / (self._values[:, None] + shrinkages)
        losses = self.squares[:, None] - (self._loads.T**2) @ shrunk
        losses[0] = np.maximum(losses[0], self.least)
        return np.maximum(losses, 0.0)  # NEON: rounding can take a probe's below zero

    def criterion(self, shrinkages: NDArray) -> NDArray:
        shrinkages = np.asarray(shrinkages, dtype=float)
        weights, rest = self._log_weights
        ratio = np.log1p(self._values[:, None] / shrinkages)
        logs = weights @ ratio + rest / shrinkages
        return self.freedom * np.log(self._losses(shrinkages)[0]) + logs + self.fixed.log_det

    def slope(self, shrinkages: NDArray) -> NDArray:
        shrinkages = np.asarray(shrinkages, dtype=float)
        losses = self._losses(shrinkages)
        shrunk = 1.0 / (self._values[:, None] + shrinkages)
        energy = shrinkages * (self._loads[:, 0] ** 2 @ shrunk**2)
        return losses[1:].mean(axis=0) / shrinkages - energy / losses[0] * self.freedom

    def solutions(self, shrinkage: float) -> tuple[NDArray, NDArray]:
        """Named coefficients and pair coordinates of every target's regression."""
        pairs = self._loads / (self._values[:, None] + shrinkage)
        return self.plain - self._solved @ pairs, pairs

    def correction(self, right: NDArray, shrinkage: float) -> NDArray:
        """Coordinates of the change in ``u`` that takes off a pair residual with ``(M B)' rest = right``."""
        return self.directions @ (self.directions.T @ right / (self._values + shrinkage))

    def at(self, shrinkage: float) -> Point:
        """The fit at one shrinkage; the last one is kept, since a turn asks for it again."""
        if self._last is None or self._last.shrinkage != shrinkage:
            self._last = self._point(shrinkage)
        return self._last

    def _point(self, shrinkage: float) -> Point:
        named, pairs = self.solutions(shrinkage)
        fixed, b, u = self.fixed, named[:, 0], pairs[:, 0]
        force = self._loads[:, 0] / (
            1.0 + self._values / shrinkage
        )  # lam u, and finite without pairs
        losses = self._losses(np.array([shrinkage]))[:, 0]
        columns = [
            -np.sum(self.plain[at, 1:] * times(part, named[at, 1:]), axis=0)
            for at, part in fixed.parts
        ]
        shares = np.column_stack([*columns, losses[1:]]) / shrinkage
        pull = fixed.apply(b)
        half = fixed.half(pull)
        coupling = np.zeros((pull.shape[1] + 1,) * 2)
        coupling[:-1, :-1] = half.T @ half
        rest = np.column_stack([-self._solved.T @ pull, force])
        coupling += rest.T @ (rest / (self._values[:, None] + shrinkage))
        return Point(
            lambdas=fixed.lambdas,
            shrinkage=shrinkage,
            scale=float(losses[0]) / self.freedom,
            freedom=self.freedom,
            named=b,
            pairs=u,
            edf=self._with_probes(fixed.rank_terms - fixed.traces, shares, shrinkage),
            energy=np.append(np.maximum(b @ pull, 0.0), force @ u),
            coupling=coupling,
            probe_scores=shares,
        )

    def _with_probes(self, most: NDArray, shares: NDArray, shrinkage: float) -> NDArray:
        """The named terms' own ``most`` less what the pairs take from it, and the pairs' own.

        What they take lies between its value in the stored space and the whole. The probes' mean
        counts by its precision against that range, so noise larger than the range leaves the
        space's value. NEON: a term with no range left is not corrected.
        """
        if not len(shares):
            return np.append(most, 0.0)
        least = np.empty(len(most))
        for j, (at, part) in enumerate(self.fixed.parts):
            held = np.sum(self._solved[at] * times(part, self._solved[at]), axis=0)
            least[j] = np.sum(held / (self._values + shrinkage))
        means, noise = shares.mean(axis=0), np.var(shares[:, :-1], axis=0, ddof=1) / len(shares)
        room = np.maximum(most - least, 0.0) ** 2
        trust = np.divide(room, room + noise, where=room > 0.0, out=np.zeros_like(room))
        taken = least + (-means[:-1] - least) * trust
        return np.append(most - np.clip(taken, least, most), means[-1])
