"""The iterative route: a growing space, every parameter re-chosen inside it, and a true residual.

``solve_space`` is one iterative solve. Its settings (probes, tolerance, start) are its arguments,
so that a cheap solve on fewer rows or probes can hand its smoothing to a full one. The space
itself and the REML profile inside it are in ``krylov``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.krylov import SPACE_FLOOR, PairSpace, ProjectedProfile
from superglm.all_pairs.profile import Point
from superglm.all_pairs.regression import FINER, Data, PairsFit, TrueFit, climb, result, true_fit

#: A direction is left out of the next block when it holds less than this share of what the targets
#: are allowed together. It stays in the residual and returns if it matters later. Against 0.1 it
#: saves up to 20% of the products; 3 saves more and doubles the largest error.
_LEFT_OUT = 1.0
#: Blocks of the space held before it is compressed to half: 3 kB a row with 15 probes. The
#: tables behind ``_LEFT_OUT`` (see ``regression``) took 3 to 8 blocks; pairs that explain nearly everything take more.
_BLOCKS = 24
# Limits that only a fit in trouble meets; ``PairsFit.converged`` then says so.
_MOST_BLOCKS = 200  # blocks in one solve
_RESTARTS, _MOST_CORRECTIONS = 3, 50  # of the final conjugate gradients
_EPS = float(np.finfo(np.float64).eps)


class _Stored:
    """The regression with the pairs kept to a ``PairSpace``."""

    def __init__(self, data: Data, space: PairSpace):
        self.data, self.space, self.small = data, space, space.project()

    def profile(self, lambdas: NDArray) -> ProjectedProfile:
        return ProjectedProfile(self.small, self.data.smoothing, lambdas, self.data.freedom)

    def distance(self, one: Point, two: Point) -> float:
        pairs = self.small.whiten @ (one.pairs - two.pairs)
        return self.space.spread(one.named - two.named, pairs)


def _shrinkage_error(point: Point) -> float:
    """The standard error of log shrinkage that the random probes leave.

    The probes disturb every score; the information carries that to all parameters together.
    """
    probes = len(point.probe_scores)
    if probes < 2 or not np.isfinite(point.shrinkage):
        return np.nan
    ratio = point.energy / point.scale
    on = ratio > 0.0
    root = np.sqrt(ratio[on])
    weights = np.zeros(int(on.sum()))
    weights[-1] = 1.0 / root[-1]
    scaled = point.information[np.ix_(on, on)] / root / root[:, None]
    row = np.linalg.solve(scaled, weights) / root
    return float(np.std(point.probe_scores[:, on] @ row, ddof=1) / np.sqrt(probes))


@dataclass(frozen=True)
class _Turn:
    """The fit inside the space after one turn."""

    point: Point  # what REML chose, without pairs when it wants none
    at: Point  # the fit at the working shrinkage, finite always
    profile: ProjectedProfile
    named: NDArray  # every target's named coefficients
    pairs: NDArray  # and its coordinates in the stored vectors
    moved: float  # change of the fit since the last turn, weighted root sum of squares
    settled: bool


class _Search:
    """The iterative route's state: the growing space and the parameters chosen inside it."""

    def __init__(self, data: Data, kernel, lambdas, shrinkage, probes: int, seed: int):
        signs = np.asarray(kernel.signs(probes, seed), dtype=np.float64)
        targets = data.root[:, None] * np.column_stack([data.response, signs])
        capacity = _BLOCKS * (probes + 1)
        self.data, self.lambdas, self.rounds = data, lambdas, 0
        self.space = PairSpace(
            kernel, data.named, data.smoothing.gram, data.root, targets, capacity
        )
        plain = data.smoothing.at(lambdas).solve(self.space.named_targets)
        left = self.space.target_squares - np.sum(self.space.named_targets * plain, axis=0)
        reach = float(np.mean(left[1:]))  # the trace of C, from the probes
        whole = float(np.mean(self.space.target_squares[1:]))
        self.empty = reach <= data.rows * _EPS * whole
        # Pairs that explain a fifth of the variance: used only while REML wants no pairs.
        self.working = 4.0 * reach / data.rows if shrinkage is None else shrinkage
        self.named, self.pairs = plain, np.zeros((0, probes + 1))
        self.off = False  # whether REML wanted no pairs at the last turn

    def choose(self, tolerance: float, max_rounds: int) -> _Turn:
        """Re-choose the parameters inside the space, up to ``max_rounds`` times in all."""
        problem, off = _Stored(self.data, self.space), self.off
        settled = max_rounds == 0  # past the limit the parameters are held, not settled
        if self.rounds < max_rounds:
            chosen, settled = climb(problem, self.lambdas, FINER * tolerance)
            self.lambdas, self.rounds = chosen.lambdas, self.rounds + 1
            off = not np.isfinite(chosen.shrinkage)
            self.working = self.working if off else chosen.shrinkage
        profile = problem.profile(self.lambdas)
        at = profile.at(self.working)
        named, pairs = profile.solutions(self.working)
        pairs = problem.small.whiten @ pairs
        moved = 0.0
        if not (off and self.off):  # without pairs twice, the fit has not moved
            change = pairs[:, 0].copy()
            change[: len(self.pairs)] -= self.pairs[:, 0]
            moved = float(np.sqrt(self.space.spread(named[:, 0] - self.named[:, 0], change)))
        self.named, self.pairs, self.off = named, pairs, off
        point = profile.at(np.inf) if off else at
        return _Turn(point, at, profile, named, pairs, moved, settled)

    def shortfall(self, turn: _Turn, tolerance: float) -> NDArray:
        """Each target's predicted loss still to gain, over what it is allowed.

        The next gains are predicted to fall geometrically at the last ratio. For the response the
        gain bounds the fit's weighted squared error; for a probe, over the shrinkage, it is the
        error of its share of the effective coefficients. While REML wants no pairs, the two
        together may take off half of what the working shrinkage's criterion lies above that:
        larger shrinkages, closer to it, are resolved much sooner.
        """
        gains = self.space.gains(turn.profile.fixed, self.working)
        if len(gains) < 2:
            return np.full(self.named.shape[1], np.inf)
        tiny = np.finfo(float).tiny
        ratio = np.clip(gains[-1] / np.maximum(gains[-2], tiny), 0.0, 0.9)
        left = gains[-1] * ratio / (1.0 - ratio)
        allowed = np.empty(len(left))
        if self.off:
            here, off = turn.profile.criterion(np.array([self.working, np.inf]))
            allowed[:] = 0.25 * max(here - off, 0.0) * self.working
            allowed[0] *= turn.at.scale / self.working
        else:
            shares = turn.at.probe_scores[:, -1]
            error = max(np.std(shares, ddof=1) / np.sqrt(len(shares)), 0.01 * turn.at.edf[-1])
            allowed[1:] = self.working * FINER * error
            allowed[0] = self.data.rows * (tolerance * self.data.typical_error(turn.at)) ** 2
        return left / np.maximum(allowed, tiny)

    def grow(self, turn: _Turn | None, shortfall: NDArray) -> None:
        """Extend the space by the residual directions that some target still needs."""
        rest = self.space.residual(self.named, self.pairs, self.working)
        sizes = np.sqrt(np.einsum("ij,ij->j", rest, rest))
        rest *= np.sqrt(np.minimum(shortfall, 1.0 / _EPS)) / np.maximum(sizes, _EPS)
        values, vectors = np.linalg.eigh(rest.T @ rest)
        kept = values > max(_LEFT_OUT, SPACE_FLOOR * values[-1])
        kept[-1] = True
        block = rest @ (vectors[:, kept] / np.sqrt(values[kept]))
        if turn is not None and self.space.size + block.shape[1] > self.space.capacity:
            self._compress(turn)
        self.space.grow(block)

    def _compress(self, turn: _Turn) -> None:
        """Keep every solution and the leading Ritz vectors in half of a full space."""
        solutions = turn.profile.solutions(self.working)[1]
        joined = np.column_stack([solutions, turn.profile.vectors[:, ::-1]])
        basis = np.linalg.qr(joined)[0][:, : self.space.capacity // 2]
        scale = self.space.compress(turn.profile.small.whiten @ basis)
        self.pairs = basis.T @ solutions / scale

    def polish(self, turn: _Turn, allowed: float) -> TrueFit:
        """The chosen fit in double precision, with its true residual, improved until it is allowed.

        One product for the fit and one for its residual, and usually no more. Otherwise conjugate
        gradients on the pair coefficients take over from that residual, one product a step, with
        the stored space and ``1 / lam`` outside it as preconditioner. Row vectors stand for pair
        coefficients throughout: ``<x, y>`` is ``x' M y``.
        """
        data, space, shrinkage = self.data, self.space, turn.point.shrinkage
        core = space.combine(turn.pairs[:, 0])[0]
        true = true_fit(data, space.product, turn.point, core)
        for _ in range(_RESTARTS):
            if true.error <= allowed:
                break
            core, rest, image = core.copy(), true.rest, true.image
            step, step_image, old = np.zeros_like(rest), np.zeros_like(rest), np.inf
            for _ in range(_MOST_CORRECTIONS):
                near, near_image = space.combine(
                    turn.profile.correction(space.against(rest), shrinkage)
                )
                near, near_image = near + rest / shrinkage, near_image + image / shrinkage
                gain = rest @ near_image
                step = near + (gain / old) * step
                step_image = near_image + (gain / old) * step_image
                slope = data.eliminate(turn.profile.fixed, step_image) + shrinkage * step
                length, old = gain / (step_image @ slope), gain
                core += length * step
                rest = rest - length * slope
                image = data.root * space.product((data.root * rest)[:, None])[:, 0]
                if data.error_bound(rest, image, shrinkage) <= 0.5 * allowed:
                    break
            better = true_fit(data, space.product, turn.point, core)
            if better.error >= true.error:
                break
            true = better
        return true


def solve_space(
    data: Data,
    kernel,
    lambdas: NDArray,
    shrinkage: float | None,
    *,
    probes: int,
    seed: int,
    tolerance: float,
    max_rounds: int,
) -> PairsFit | None:
    """The iterative route; ``None`` when the named terms leave nothing for the pairs.

    Each turn grows the space by the residuals and re-chooses every parameter inside it. When the
    gains predict that no more is needed, the fit is recomputed from its row vector, and it is
    accepted if its true residual bounds the error by ``tolerance`` statistical errors. The
    settings are arguments so that a cheap solve can start a full one.
    """
    search = _Search(data, kernel, lambdas, shrinkage, probes, seed)
    if search.empty:
        return None
    search.grow(None, np.full(probes + 1, np.inf))
    for left in reversed(range(_MOST_BLOCKS)):
        turn = search.choose(tolerance, max_rounds)
        shortfall = search.shortfall(turn, tolerance)
        error = tolerance * data.typical_error(turn.at)
        still = max_rounds == 0 or turn.moved <= error * np.sqrt(data.rows)
        if (still and np.all(shortfall <= 1.0)) or not left:
            break
        search.grow(turn, shortfall)
    true = None if search.off else search.polish(turn, error)
    return result(
        data, turn.point, true, route="krylov", rounds=search.rounds,
        products=search.space.products, shrinkage_error=_shrinkage_error(turn.point),
        converged=turn.settled and left > 0 and (true is None or true.error <= error),
    )  # fmt: skip
