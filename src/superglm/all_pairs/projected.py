"""REML profile of a fit whose pair coefficients are restricted to the stored space.

:class:`Stored` eliminates the named terms from a space's small matrices (``krylov``) at one set
of smoothing values, updating only the new block when the space grows. :class:`ProjectedProfile`
evaluates the exact-algebra fit restricted to that space using small matrices only, so any
shrinkage can be evaluated without a kernel product.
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
    """Projected regression on a growing pair space, supplying profiles to :class:`climb.Climb`.

    Caches the last smoothing evaluation so a turn at unchanged smoothing factors nothing and
    eliminates the named terms only from newly appended columns. With
    ``P = I - W^(1/2) X A^-1 X' W^(1/2)``: ``plain`` is ``A^-1 X' W^(1/2) targets``, ``squares``
    holds each target's ``P``-projected squared norm, ``outer`` is ``(M B)' P (M B)`` and
    ``right`` is ``(M B)' P targets``.
    """

    fixed: SmoothingPoint

    def __init__(self, data: Data, space: SmallSpace):
        self.data, self.space = data, space
        self.forget()

    def forget(self) -> None:
        """Begin again at the next profile, as it must when the space was compressed."""
        self._whiten = np.zeros((0, 0))
        self._profile: ProjectedProfile | None = None

    def profile(self, lambdas: NDArray) -> ProjectedProfile:
        space = self.space
        if self._profile is None or not np.array_equal(lambdas, self.fixed.lambdas):
            self.fixed = self.data.smoothing.at(lambdas)
            half = self.fixed.half(space.named_targets)
            self.plain = self.fixed.back(half)
            self.squares = np.maximum(space.target_squares - np.sum(half**2, axis=0), 0.0)
            self._solved, self._taken = np.zeros((len(half), 0)), np.zeros((0, 0))
        elif len(self._taken) == space.size:
            return self._profile
        fresh = self.fixed.solve(space.cross[:, len(self._taken) :])
        self._solved = np.hstack([self._solved, fresh])
        self._taken = bordered(self._taken, space.cross.T @ fresh)
        self.outer = space.outer - self._taken
        self.right = space.right - self._solved.T @ space.named_targets
        if len(self._whiten) != space.size:
            self._whiten = space.whiten()
        self._profile = ProjectedProfile(self, self._whiten, self._solved)
        self._directions = self._profile.directions
        return self._profile

    def distance(self, one: Point, two: Point) -> float:
        """The weighted sum of squares between two fits of the last profile."""
        pairs = self._directions @ (one.pairs - two.pairs)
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
        # Named terms are projected in float64, pair directions in float32.
        rounding = stored.data.rows * _EPS * stored.space.target_squares[0]
        self.least = max(rounding, SPACE_FLOOR * self.squares[0])
        self._last: Point | None = None

    @cached_property
    def _log_weights(self) -> tuple[NDArray, float]:
        """Return mode weights ``w`` for ``sum w log(1 + e/lam)`` and the unresolved trace of ``C`` (entering as ``rest / lam``)."""
        squares = np.mean(self._loads[:, 1:] ** 2, axis=1)
        clear = self._values > 1e-12 * self.largest
        first = np.divide(squares, self._values, where=clear, out=np.zeros_like(squares))
        weights = np.divide(first, self._values, where=clear, out=np.zeros_like(squares))
        return weights, max(float(np.mean(self.squares[1:]) - first.sum()), 0.0)

    def _losses(self, shrinkages: NDArray) -> NDArray:
        """Each target's penalised residual sum of squares, shape ``(targets, shrinkages)``."""
        shrunk = 1.0 / (self._values[:, None] + shrinkages)
        losses = self.squares[:, None] - (self._loads.T**2) @ shrunk
        losses[0] = np.maximum(losses[0], self.least)
        return np.maximum(losses, 0.0)  # rounding can push a probe loss below zero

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
        """Adjust named-term ``most`` for what the pairs absorb, and append the pairs' edf.

        The amount absorbed lies between the space's lower bound ``least`` and ``most``. The probe
        mean is shrunk towards ``least`` by its precision relative to that interval; a term with
        no remaining interval keeps ``least`` unchanged.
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
