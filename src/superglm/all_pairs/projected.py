"""The REML profile of a fit whose pair coefficients are kept to a few stored directions.

``Eliminated`` takes the named terms off a ``krylov.PairSpace``'s small matrices at one set of
smoothing values, and does only the new block's share of that when the space has grown.
``Projection`` is the result in orthonormal pair directions, and ``ProjectedProfile`` the exact fit
with the pairs kept to them: small matrices only, so it is available at any shrinkage without a
kernel product.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.krylov import PairSpace
from superglm.all_pairs.named import SmoothingPoint, times
from superglm.all_pairs.profile import Point


@dataclass(frozen=True)
class Projection:
    """The regressions with pair coefficients kept to an orthonormal set of ``k`` directions.

    ``P = I - W^(1/2) X A^-1 X' W^(1/2)`` takes the named terms off, and ``Q = W^(1/2) P W^(1/2)``.
    """

    whiten: NDArray  # basis coordinates of the k directions
    outer: NDArray  # Z'QZ
    solved: NDArray  # A^-1 X'WZ
    right: NDArray  # Z'Q targets
    plain: NDArray  # A^-1 X'W targets
    squares: NDArray  # each target's sum of squares under Q


class Eliminated:
    """A growing space's small matrices with the named terms taken off at one smoothing.

    Owner: the solve that reads them. ``extend`` follows the space as it grows; a compressed space
    or another smoothing needs a new one.
    """

    def __init__(self, space: PairSpace, fixed: SmoothingPoint):
        self.space, self.fixed, self.size = space, fixed, 0
        half = fixed.half(space.named_targets)
        self.plain = fixed.back(half)
        self.squares = np.maximum(space.target_squares - np.sum(half**2, axis=0), 0.0)
        self._solved = np.zeros((space.named.size, space.capacity), order="F")
        self._taken = np.zeros((space.capacity, space.capacity))  # (X'W^(1/2) M B)' A^-1 of itself

    def extend(self) -> None:
        """Take in the blocks added to the space since the last call."""
        old, new, named = self.size, self.space.size, self.space.cross
        if old == new:
            return
        half = self.fixed.half(named[:, old:new])
        self._solved[:, old:new] = self.fixed.back(half)
        self._taken[old:new, old:new] = half.T @ half
        cross = named[:, :old].T @ self._solved[:, old:new]
        self._taken[:old, old:new], self._taken[old:new, :old] = cross, cross.T
        self.size = new

    @property
    def outer(self) -> NDArray:
        """``(M B)' P (M B)``."""
        return self.space.outer - self._taken[: self.size, : self.size]

    @property
    def right(self) -> NDArray:
        """``(M B)' P targets``."""
        return self.space.right - self._solved[:, : self.size].T @ self.space.named_targets

    def project(self, whiten: NDArray) -> Projection:
        return Projection(
            whiten=whiten,
            outer=whiten.T @ self.outer @ whiten,
            solved=self._solved[:, : self.size] @ whiten,
            right=whiten.T @ self.right,
            plain=self.plain,
            squares=self.squares,
        )


class ProjectedProfile:
    """``profile.Profile`` for the pairs kept to a ``Projection``, with traces from the probes.

    The effective coefficients come from the probes as the penalised residual sum of squares of
    the regression on ``Z z``, over ``lam``: ``z'C(C + lam I)^-1 z = (z'Cz - z'C(C + lam I)^-1 Cz)
    / lam``. Its error is second order in the residual of that regression.
    """

    def __init__(self, small: Projection, fixed: SmoothingPoint, freedom: int, least: float):
        self.small, self.fixed, self.freedom, self.least = small, fixed, freedom, least
        values, self.vectors = np.linalg.eigh(small.outer)
        self._values = np.maximum(values, 0.0)
        self._loads = self.vectors.T @ small.right
        self.largest = float(self._values.max(initial=0.0))
        self._last: Point | None = None

    @cached_property
    def _log_weights(self) -> tuple[NDArray, float]:
        """Weights ``w`` with ``z' log(I + C/lam) z = sum w log(1 + e/lam)``, and what ``e = 0`` holds."""
        squares = np.mean(self._loads[:, 1:] ** 2, axis=1)
        clear = self._values > 1e-12 * self.largest
        first = np.divide(squares, self._values, where=clear, out=np.zeros_like(squares))
        weights = np.divide(first, self._values, where=clear, out=np.zeros_like(squares))
        return weights, max(float(np.mean(self.small.squares[1:]) - first.sum()), 0.0)

    def _losses(self, shrinkages: NDArray) -> NDArray:
        """Each target's penalised residual sum of squares, (targets, shrinkages)."""
        shrunk = 1.0 / (self._values[:, None] + shrinkages)
        losses = self.small.squares[:, None] - (self._loads.T**2) @ shrunk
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
        """Named coefficients and pair directions of every target's regression."""
        shrunk = self._loads / (self._values[:, None] + shrinkage)
        pairs = self.vectors @ shrunk
        return self.small.plain - self.small.solved @ pairs, pairs

    def correction(self, right: NDArray, shrinkage: float) -> NDArray:
        """Coordinates of the change in ``u`` that takes off a pair residual with ``(M B)' rest = right``."""
        loads = self.vectors.T @ (self.small.whiten.T @ right)
        return self.small.whiten @ (self.vectors @ (loads / (self._values + shrinkage)))

    def at(self, shrinkage: float) -> Point:
        """The fit at one shrinkage; the last one is kept, since a turn asks for it again."""
        if self._last is None or self._last.shrinkage != shrinkage:
            self._last = self._point(shrinkage)
        return self._last

    def _point(self, shrinkage: float) -> Point:
        named, pairs = self.solutions(shrinkage)
        fixed, b, c = self.fixed, named[:, 0], pairs[:, 0]
        losses = self._losses(np.array([shrinkage]))[:, 0]
        probes = named.shape[1] - 1
        shares = np.zeros((probes, len(fixed.parts) + 1))
        energy = np.empty(len(fixed.parts) + 1)
        if np.isfinite(shrinkage):
            for j, (at, part) in enumerate(fixed.parts):
                shares[:, j] = -np.sum(
                    self.small.plain[at, 1:] * times(part, named[at, 1:]), axis=0
                )
            shares[:, -1] = losses[1:]
            shares /= shrinkage
        pull = fixed.apply(b)
        energy[:-1] = np.maximum(b @ pull, 0.0)
        energy[-1] = shrinkage * (c @ c) if np.isfinite(shrinkage) else 0.0
        edf = np.append(fixed.rank_terms - fixed.traces, 0.0)
        edf = self._with_probes(edf, shares, shrinkage) if probes else edf
        return Point(
            lambdas=fixed.lambdas,
            shrinkage=shrinkage,
            scale=float(losses[0]) / self.freedom,
            freedom=self.freedom,
            named=b,
            pairs=c,
            edf=edf,
            energy=energy,
            coupling=self._coupling(pull, c, shrinkage),
            probe_scores=shares,
        )

    def _with_probes(self, edf: NDArray, shares: NDArray, shrinkage: float) -> NDArray:
        """The named terms' own ``edf`` less what the pairs take from it, and the pairs' own.

        What they take lies between its value in the stored space and the whole. The probes' mean
        counts by its precision against that range, so noise larger than the range leaves the
        space's value. NEON: a term with no range left is not corrected.
        """
        least, turned = np.empty(len(edf) - 1), self.small.solved @ self.vectors
        for j, (at, part) in enumerate(self.fixed.parts):
            held = np.sum(turned[at] * times(part, turned[at]), axis=0)
            least[j] = np.sum(held / (self._values + shrinkage))
        means, most = shares.mean(axis=0), edf[:-1]
        noise = np.var(shares[:, :-1], axis=0, ddof=1) / len(shares)
        room = np.maximum(most - least, 0.0) ** 2
        trust = np.divide(room, room + noise, where=room > 0.0, out=np.zeros_like(room))
        taken = least + (-means[:-1] - least) * trust
        return np.append(most - np.clip(taken, least, most), means[-1])

    def _coupling(self, pull: NDArray, pairs: NDArray, shrinkage: float) -> NDArray:
        """``F' H^-1 F`` by eliminating the named coefficients; ``F``'s last column is ``lam u``."""
        out = np.zeros((pull.shape[1] + 1,) * 2)
        half = self.fixed.half(pull)
        out[:-1, :-1] = half.T @ half
        if np.isfinite(shrinkage):
            rest = np.column_stack([-self.small.solved.T @ pull, shrinkage * pairs])
            turned = self.vectors.T @ rest
            out += turned.T @ (turned / (self._values[:, None] + shrinkage))
        return out
