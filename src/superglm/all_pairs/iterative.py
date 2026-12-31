"""The iterative route: a growing space, every parameter re-chosen inside it, and a true residual.

``solve_space`` is one iterative solve. Its settings (probes, tolerance, start) are its arguments,
so that a cheap solve on fewer rows or probes can hand its smoothing to a full one. The space
itself and the REML profile inside it are in ``krylov``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.krylov import SPACE_FLOOR, PairSpace, ProjectedProfile
from superglm.all_pairs.profile import Point
from superglm.all_pairs.regression import FINER, Data, PairsFit, TrueFit, climb, result, true_fit

#: A direction is not needed in the next block when it holds less than this share of what the targets
#: are allowed together. It stays in the residual and returns if it matters later. Against 0.1 it
#: saves up to 20% of the products; 3 saves more and doubles the largest error.
_LEFT_OUT = 1.0
#: Vectors the kernel takes at a time: fewer cost it as much (``kernel.PairKernel``).
_AT_A_TIME = 16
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

    The probes disturb every score; the information carries that to all parameters together. Over
    1,100 fits of random books the error against the exact route had an rms of 1.1 of these.
    """
    if not np.isfinite(point.shrinkage):
        return np.nan
    ratio = point.energy / point.scale
    on = ratio > 0.0
    root = np.sqrt(ratio[on])
    weights = np.zeros(int(on.sum()))
    weights[-1] = 1.0 / root[-1]
    scaled = point.information[np.ix_(on, on)] / root / root[:, None]
    row = np.linalg.solve(scaled, weights) / root
    probes = len(point.probe_scores)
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
        self.trace = whole  # of M, from the probes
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

    def grow(self, turn: _Turn | None, shortfall: NDArray, check: bool = False) -> TrueFit | None:
        """Extend the space by the residual directions that some target still needs.

        The block is filled up to what the kernel takes at a time. With ``check`` it also carries
        the turn's fit and that fit's residual, and the fit comes back recomputed from the
        kernel's own values, with its error.
        """
        data, space = self.data, self.space
        rest = space.residual(self.named, self.pairs, self.working)
        sizes = np.sqrt(np.einsum("ij,ij->j", rest, rest))
        scaled = rest * (np.sqrt(np.minimum(shortfall, 1.0 / _EPS)) / np.maximum(sizes, _EPS))
        parts = []
        if check:
            parts = [space.combine(self.pairs[:, 0])[0][:, None], rest[:, :1] / max(sizes[0], _EPS)]
            scaled = scaled[:, 1:] - parts[1] @ (parts[1].T @ scaled[:, 1:])
        values, vectors = np.linalg.eigh(scaled.T @ scaled)
        clear = int(np.sum(values > SPACE_FLOOR * values[-1]))
        needed = len(parts) + max(int(np.sum(values > _LEFT_OUT)), 1)
        room = _AT_A_TIME * -(-needed // _AT_A_TIME) - len(parts)
        kept = slice(len(values) - min(room, clear), None)
        parts.append(scaled @ (vectors[:, kept] / np.sqrt(values[kept])))
        block = np.hstack(parts)
        values = space.product(data.root[:, None] * block)
        images, first = data.root[:, None] * values, int(check)
        if turn is not None and space.size + block.shape[1] - first > space.capacity:
            self._compress(turn)
        space.grow(block[:, first:], images[:, first:])
        if turn is None or not check:
            return None
        true = true_fit(data, turn.point, block[:, 0], values[:, 0])
        # The residual sent to the kernel came from single precision. What it lacks of the true
        # one is measured by the trace of M, which is more than M's norm.
        size = sizes[0] * np.sqrt(max(float(block[:, 1] @ images[:, 1]), 0.0))
        size += np.sqrt(self.trace) * np.linalg.norm(true.rest - rest[:, 0])
        return replace(true, error=data.error_bound(size, self.working))

    def recompute(self, turn: _Turn) -> TrueFit:
        """The turn's fit from the kernel's own values, on its own: two products."""
        core = self.space.combine(turn.pairs[:, 0])[0]
        pairs = self.space.product((self.data.root * core)[:, None])[:, 0]
        true = true_fit(self.data, turn.point, core, pairs)
        error = self._bound(true.rest, self._image(true.rest), turn.point.shrinkage)
        return replace(true, error=error)

    def finish(self, turn: _Turn, true: TrueFit | None, good: bool) -> PairsFit:
        return result(
            self.data, turn.point, true, route="krylov", rounds=self.rounds,
            products=self.space.products, shrinkage_error=_shrinkage_error(turn.point),
            converged=good and turn.settled,
        )  # fmt: skip

    def _compress(self, turn: _Turn) -> None:
        """Keep every solution and the leading Ritz vectors in half of a full space."""
        solutions = turn.profile.solutions(self.working)[1]
        joined = np.column_stack([solutions, turn.profile.vectors[:, ::-1]])
        basis = np.linalg.qr(joined)[0][:, : self.space.capacity // 2]
        scale = self.space.compress(turn.profile.small.whiten @ basis)
        self.pairs = basis.T @ solutions / scale

    def polish(self, turn: _Turn, true: TrueFit, allowed: float) -> TrueFit:
        """``true`` improved in double precision until its error is allowed or stops falling.

        For tolerances near single precision. Conjugate gradients on the pair coefficients, one
        product a step, with the stored space and ``1 / lam`` outside it as preconditioner. Row
        vectors stand for pair coefficients throughout: ``<x, y>`` is ``x' M y``.
        """
        data, space, shrinkage = self.data, self.space, turn.point.shrinkage
        if true.error <= allowed:
            return true
        profile = _Stored(data, space).profile(turn.point.lambdas)  # the space has grown since
        core = np.divide(true.rows, data.root, where=data.root > 0.0, out=np.zeros(len(data.root)))
        for _ in range(_RESTARTS):
            rest, image = true.rest, self._image(true.rest)
            step, step_image, old = np.zeros_like(rest), np.zeros_like(rest), np.inf
            for _ in range(_MOST_CORRECTIONS):
                near, near_image = space.combine(profile.correction(space.against(rest), shrinkage))
                near, near_image = near + rest / shrinkage, near_image + image / shrinkage
                gain = rest @ near_image
                step = near + (gain / old) * step
                step_image = near_image + (gain / old) * step_image
                slope = data.eliminate(profile.fixed, step_image) + shrinkage * step
                length, old = gain / (step_image @ slope), gain
                core = core + length * step
                rest = rest - length * slope
                image = self._image(rest)
                if self._bound(rest, image, shrinkage) <= 0.5 * allowed:
                    break
            pairs = space.product((data.root * core)[:, None])[:, 0]
            better = true_fit(data, turn.point, core, pairs)
            better = replace(
                better, error=self._bound(better.rest, self._image(better.rest), shrinkage)
            )
            if better.error >= true.error:
                break
            true = better
            if true.error <= allowed:
                break
        return true

    def _image(self, rows: NDArray) -> NDArray:
        return self.data.root * self.space.product((self.data.root * rows)[:, None])[:, 0]

    def _bound(self, rest: NDArray, image: NDArray, shrinkage: float) -> float:
        """The error bound of a fit from its residual and the residual's image."""
        return self.data.error_bound(np.sqrt(max(float(rest @ image), 0.0)), shrinkage)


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

    Each turn re-chooses every parameter inside the space and grows it by the residuals. When the
    gains predict that no more is needed, that block also checks the fit against the kernel. The
    fit is accepted if its true residual bounds its error by ``tolerance`` statistical errors and
    the parameters chosen with the block added move it by no more than that.
    """
    search = _Search(data, kernel, lambdas, shrinkage, probes, seed)
    if search.empty:
        return None
    search.grow(None, np.full(probes + 1, np.inf))
    checked: tuple[_Turn, TrueFit] | None = None
    best = np.inf
    for left in reversed(range(_MOST_BLOCKS)):
        turn = search.choose(tolerance, max_rounds)
        error = tolerance * data.typical_error(turn.at)
        still = max_rounds == 0 or turn.moved <= error * np.sqrt(data.rows)
        if checked is not None and still and checked[1].error <= error:
            return search.finish(*checked, turn.settled)
        shortfall = search.shortfall(turn, tolerance)
        ready = bool(np.all(shortfall <= 1.0))
        if search.off and (ready and still or not left):
            return search.finish(turn, None, turn.settled and left > 0)
        if checked is not None and checked[1].error > max(error, 0.5 * best) or not left:
            break  # blocks no longer help, or there are no more
        best = np.inf if checked is None else checked[1].error
        true = search.grow(turn, shortfall, check=ready and not search.off)
        checked = None if true is None else (turn, true)
    if checked is None:
        checked = turn, search.recompute(turn)
    turn, true = checked[0], search.polish(*checked, error)
    return search.finish(turn, true, left > 0 and true.error <= error)
