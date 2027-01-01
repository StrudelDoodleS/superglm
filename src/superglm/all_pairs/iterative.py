"""The iterative route: a growing space, every parameter re-chosen inside it, and a true residual.

``solve_space`` is one iterative solve. The space is in ``krylov``, the REML profile inside it in
``projected`` and the smoothing steps in ``climb``. Nearly all of its time is in the rows: the kernel's
products and the passes over the stored vectors. A start at the answer's own smoothing and shrinkage
saved no kernel call on three made-up wide tables, so rounds on a sample of the rows, which give no
more than a start, would save nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.block_ops import BLOCK
from superglm.all_pairs.climb import MOST_STEPS, Climb
from superglm.all_pairs.krylov import SPACE_FLOOR, PairSpace
from superglm.all_pairs.profile import Point
from superglm.all_pairs.projected import ProjectedProfile, Stored
from superglm.all_pairs.regression import FINER, Data, PairsFit, TrueFit, result, true_fit

# Set on five made-up tables (12, 30 and 60 columns, 20,000 to 60,000 rows, one smoothing value a
# column) against a tight solve with the same probes. At these values the fit lies within 0.6% of its
# statistical error of the tight one.
#: A direction is not needed in the next block when it holds less than this share of what the targets
#: are allowed together. It stays in the residual and returns if it matters later. Against 0.1 it
#: saves up to 20% of the products; 3 saves more and doubles the largest error.
_LEFT_OUT = 1.0
#: One that holds less than this is left out even of a call with room for it, as each stored vector
#: is read again in every later turn. On three made-up wide tables it saved 8 to 13% of the vectors at
#: the same kernel calls and shrinkage. 0.1 saved 25% and moved the shrinkage by 0.1%, and 1 saved 40%
#: and moved it by up to 2%.
_MET = 0.01
#: Blocks of the space held before it is compressed to half: 3 kB a row with 15 probes. The tables
#: above took 3 to 8 blocks, wide ones of 100,000 rows 15; pairs that explain nearly everything more.
_BLOCKS = 24
#: A smoothing step is worth its factorisation when it moves the fit by this share of what the space
#: is still short of. On those tables 1 saved a factorisation at most and left a log smoothing value
#: 0.2 short; 0.03 took up to 5 more.
_WORTH_A_STEP = 0.1
# Limits that only a fit in trouble meets; ``PairsFit.converged`` then says so.
#: NEON: the space is asked for no finer a fit than this share of its statistical error; ``polish``
#: does the rest. Single precision has little more to give, and blocks filled with the response's
#: last digits starve the probes: at a tolerance of 1e-7 they gave 297 effective coefficients for 254.
_FINEST = 1e-5
_MOST_BLOCKS = 200  # blocks in one solve
_RESTARTS, _MOST_CORRECTIONS = 3, 50  # of the final conjugate gradients
_EPS = float(np.finfo(np.float64).eps)


def _shrinkage_error(point: Point) -> float:
    """The standard error of log shrinkage that the random probes leave.

    The probes disturb every score; the information carries that to all parameters together. Over
    1,100 fits of random books the error against the exact route had an rms of 1.1 of these.
    """
    if not np.isfinite(point.shrinkage) or not point.energy[-1] > 0.0:
        return np.nan  # NEON: the scores then say nothing of the shrinkage
    on, root, values, vectors = point.curvature()
    if values[0] <= len(values) * _EPS * values[-1]:
        return np.nan  # NEON: another parameter does the same as the shrinkage
    row = vectors @ (vectors[-1] / root[-1] / values) / root
    shares = point.probe_scores[:, on] @ row
    return float(np.std(shares, ddof=1) / np.sqrt(len(shares)))


@dataclass(frozen=True)
class _Turn:
    """The fit inside the space after one turn."""

    point: Point  # what REML chose, without pairs when it wants none
    at: Point  # the fit at the working shrinkage, finite always
    profile: ProjectedProfile
    pairs: NDArray  # the fit's coordinates in the stored vectors
    moved: float  # change of the fit since the last turn, weighted root sum of squares
    settled: bool


class _Search:
    """The iterative route's state: the growing space and the parameters chosen inside it."""

    def __init__(self, data: Data, kernel, lambdas, shrinkage, probes: int, seed: int):
        signs = np.asarray(kernel.signs(probes, seed), dtype=np.float64)
        targets = data.root[:, None] * np.column_stack([data.response, signs])
        self.data, self.lambdas, self.rounds = data, lambdas, 0
        self.space = PairSpace(data, kernel, targets, _BLOCKS * (probes + 1))
        self.stored = Stored(data, self.space)
        self.stored.profile(lambdas)
        self.climb, self.ready = Climb(self.stored), False  # whether the space was good enough last
        reach = float(np.mean(self.stored.squares[1:]))  # the trace of C, from the probes
        self.trace = float(np.mean(self.space.target_squares[1:]))  # of M
        self.empty = reach <= data.rows * _EPS * self.trace
        # Pairs that explain a fifth of the variance: used only while REML wants no pairs.
        self.working = shrinkage if np.isfinite(shrinkage) else 4.0 * reach / data.rows
        self.named, self.pairs = self.stored.plain, np.zeros((0, probes + 1))
        self.off = False  # whether REML wanted no pairs at the last turn

    def choose(self, tolerance: float, max_rounds: int) -> _Turn:
        """Re-choose the parameters inside the space, up to ``max_rounds`` times in all.

        One smoothing step a turn until the space is good enough, and none that would
        change the fit by much less than the space still does; then as many as it takes to settle.
        """
        stored, off = self.stored, self.off
        settled = max_rounds == 0  # past the limit the parameters are held, not settled
        if self.rounds < max_rounds:
            stored.profile(self.lambdas)
            left = float(self._still_to_gain()[0])
            lacking = 0.0 if off or not np.isfinite(left) else _WORTH_A_STEP * np.sqrt(left)
            chosen, settled = self.climb.top(
                self.lambdas, FINER * tolerance, lacking=lacking,
                most=MOST_STEPS if off or self.ready else 1,
            )  # fmt: skip
            self.lambdas, self.rounds = chosen.lambdas, self.rounds + 1
            off = not np.isfinite(chosen.shrinkage)
            self.working = self.working if off else chosen.shrinkage
        profile = stored.profile(self.lambdas)
        at = profile.at(self.working)
        named, pairs = profile.solutions(self.working)
        pairs = profile.directions @ pairs
        moved = 0.0
        if not (off and self.off):  # without pairs twice, the fit has not moved
            change = pairs[:, 0].copy()
            change[: len(self.pairs)] -= self.pairs[:, 0]
            moved = float(np.sqrt(self.space.spread(named[:, 0] - self.named[:, 0], change)))
        self.named, self.pairs, self.off = named, pairs, off
        point = profile.at(np.inf) if off else at
        return _Turn(point, at, profile, pairs[:, 0], moved, settled)

    def _still_to_gain(self) -> NDArray:
        """What each target's penalised loss is predicted to fall by if the space goes on growing.

        The next gains are predicted to fall geometrically at the last ratio.
        """
        gains = self.space.gains(self.stored.outer, self.stored.right, self.working)
        if len(gains) < 2:
            return np.full(self.named.shape[1], np.inf)
        ratio = np.clip(gains[-1] / np.maximum(gains[-2], np.finfo(float).tiny), 0.0, 0.9)
        return gains[-1] * ratio / (1.0 - ratio)

    def shortfall(self, turn: _Turn, tolerance: float) -> NDArray:
        """Each target's predicted loss still to gain, over what it is allowed.

        For the response the gain bounds the fit's weighted squared error; for a probe, over the
        shrinkage, it is the error of its share of the effective coefficients. While REML wants no
        pairs, the two together may take off half of what the working shrinkage's criterion lies
        above that: larger shrinkages, closer to it, are resolved much sooner.
        """
        left = self._still_to_gain()
        allowed = np.empty(len(left))
        if self.off:
            here, off = turn.profile.criterion(np.array([self.working, np.inf]))
            allowed[:] = 0.25 * max(here - off, 0.0) * self.working
            allowed[0] *= turn.at.scale / self.working
        else:
            shares = turn.at.probe_scores[:, -1]
            error = max(np.std(shares, ddof=1) / np.sqrt(len(shares)), 0.01 * turn.at.edf[-1])
            allowed[1:] = self.working * FINER * error
            finest = max(tolerance, _FINEST)
            allowed[0] = self.data.rows * (finest * self.data.typical_error(turn.at)) ** 2
        shortfall = left / np.maximum(allowed, np.finfo(float).tiny)
        self.ready = bool(np.all(shortfall <= 1.0))
        return shortfall

    def grow(self, turn: _Turn | None, shortfall: NDArray, check: bool = False) -> TrueFit | None:
        """Extend the space by the residual directions that some target still needs.

        The block is filled up to what the kernel takes at a time. With ``check`` it also carries
        the turn's fit and that fit's residual, and the fit comes back recomputed from the
        kernel's own values, with its error.
        """
        space, first = self.space, int(check)
        rest, squares = space.residual(self.named, self.pairs, self.working)
        sizes = np.maximum(np.sqrt(np.diag(squares)), _EPS)
        scale = np.diag(np.sqrt(np.minimum(shortfall, 1.0 / _EPS)) / sizes)
        own = np.eye(len(sizes), 1) / sizes[0]  # the residual of the fit itself, at unit size
        if check:
            scale = scale[:, 1:] - own @ (own.T @ squares @ scale[:, 1:])
        values, vectors = np.linalg.eigh(scale.T @ squares @ scale)
        if not (check or values[-1] > 0.0):
            return None  # NEON: nothing is left to add
        clear = max(int(np.sum(values > max(SPACE_FLOOR * values[-1], _MET))), 1 - first)
        needed = 2 * first + max(int(np.sum(values > _LEFT_OUT)), 1)
        room = BLOCK * -(-needed // BLOCK) - 2 * first  # NEON: part-full costs as much
        kept = slice(len(values) - min(room, clear), None)
        block = scale @ (vectors[:, kept] / np.sqrt(values[kept]))
        core = None
        if check:
            core, block = space.combine(self.pairs[:, 0])[0], np.hstack([own, block])
        images = space.images(rest, block, core)
        if turn is not None and space.size + block.shape[1] > space.capacity:
            self._compress(turn)
        space.grow(rest, block, images[:, first:])
        if turn is None or core is None:
            return None
        fixed, shrinkage = turn.profile.fixed, turn.point.shrinkage
        image = max(float(space.inner[space.starts[-1], space.starts[-1]]), 0.0)

        def size(residual):
            # The residual sent to the kernel came from single precision. What it lacks of the true
            # one is measured by the trace of M, which is more than M's norm.
            lacks = np.linalg.norm(residual - rest[:, 0])
            return sizes[0] * np.sqrt(image) + np.sqrt(self.trace) * lacks

        return true_fit(self.data, fixed, shrinkage, core, images[:, 0], size)

    def recompute(self, turn: _Turn, core: NDArray) -> TrueFit:
        """The fit with row vector ``W^(1/2) core`` from the kernel's own values: two products."""
        pairs = self.space.product((self.data.root * core)[:, None])[:, 0]
        fixed, shrinkage = turn.profile.fixed, turn.point.shrinkage
        return true_fit(
            self.data, fixed, shrinkage, core, pairs, lambda rest: _norm(rest, self._image(rest))
        )

    def finish(self, turn: _Turn, true: TrueFit | None, good: bool) -> PairsFit:
        return result(
            self.data, turn.point, true, route="krylov", rounds=self.rounds,
            products=self.space.products, shrinkage_error=_shrinkage_error(turn.point),
            converged=good and turn.settled,
        )  # fmt: skip

    def _compress(self, turn: _Turn) -> None:
        """Keep every solution and the leading Ritz vectors in half of a full space."""
        solutions = turn.profile.solutions(self.working)[1]
        joined = np.column_stack([solutions, np.eye(len(solutions))[:, ::-1]])
        basis = np.linalg.qr(joined)[0][:, : self.space.capacity // 2]
        self.pairs = basis.T @ solutions / self.space.compress(turn.profile.directions @ basis)
        self.stored.forget()

    def polish(self, turn: _Turn, true: TrueFit, allowed: float) -> TrueFit:
        """``true`` improved in double precision until its error is allowed or stops falling.

        For tolerances near single precision. Conjugate gradients on the pair coefficients, one
        product a step, with the stored space and ``1 / lam`` outside it as preconditioner. Row
        vectors stand for pair coefficients throughout: ``<x, y>`` is ``x' M y``.
        """
        data, space, shrinkage = self.data, self.space, turn.point.shrinkage
        profile = self.stored.profile(turn.point.lambdas)  # the space has grown since
        core = np.divide(true.rows, data.root, where=data.root > 0.0, out=np.zeros(len(data.root)))
        for _ in range(_RESTARTS):
            if true.error <= allowed:
                break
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
                if _norm(rest, image) <= allowed * np.sqrt(data.rows * shrinkage):
                    break  # half of what the fit's error may be
            better = self.recompute(turn, core)
            if better.error >= true.error:
                break
            true = better
        return true

    def _image(self, rows: NDArray) -> NDArray:
        """``M rows``."""
        return self.data.root * self.space.product((self.data.root * rows)[:, None])[:, 0]


def _norm(rest: NDArray, image: NDArray) -> float:
    """The norm of the pair residual of ``rest``, given ``M rest``."""
    return float(np.sqrt(max(float(rest @ image), 0.0)))


def solve_space(
    data: Data,
    kernel,
    lambdas: NDArray,
    shrinkage: float,
    *,
    probes: int,
    seed: int,
    tolerance: float,
    max_rounds: int,
) -> PairsFit | None:
    """The iterative route; ``None`` when the named terms leave nothing for the pairs.

    Each turn re-chooses the parameters inside the space and grows it by the residuals. When the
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
        if search.ready and not turn.settled and search.rounds < max_rounds:
            turn = search.choose(tolerance, max_rounds)  # settled before it is checked
            shortfall = search.shortfall(turn, tolerance)
        if search.off and (search.ready and still or not left):
            return search.finish(turn, None, turn.settled and left > 0)
        if checked is not None and checked[1].error > max(error, 0.5 * best) or not left:
            break  # blocks no longer help, or there are no more
        best = np.inf if checked is None else checked[1].error
        true = search.grow(turn, shortfall, check=search.ready and not search.off)
        checked = None if true is None else (turn, true)
    if checked is None:
        checked = turn, search.recompute(turn, search.space.combine(turn.pairs)[0])
    turn, true = checked[0], search.polish(*checked, error)
    return search.finish(turn, true, left > 0 and true.error <= error)
