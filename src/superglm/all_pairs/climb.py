"""The outer steps: the named terms' smoothing values moved to the restricted likelihood's maximum.

``Climb`` works inside whatever problem it is given: the whole regression on the direct route, the
stored space on the iterative one, where a step costs no kernel product. Each step costs one
factorisation of the named terms, so a step is predicted before it is taken and none is thrown away.
The shrinkage is not stepped: ``profile.best_shrinkage`` compares all of its values.

Method: average-information steps (Gilmour, Thompson and Cullis 1995, *Biometrics* 51), with three
changes for smoothing values that the data barely determine.

- The step is taken in the variance ratio ``1 / lambda``. For one direction with share
  ``e = t / (t + lambda)`` and squared signal ``z^2`` the score is ``e (1 - z^2 (1 - e))`` and the
  average information ``z^2 e^2 (1 - e)``. So the step ``D`` they give in log lambda leads to the
  maximum itself, from any distance, as ``1 / lambda`` times ``1 - D (energy / scale) / edf``.
- The average information can be a third of the true curvature there, and steps then jump to and
  fro over the maximum. The change of the scores along the last step says by how much.
- Each value keeps the last places it was sent up from and down from, and halves the distance
  rather than pass one of them (safeguarded Newton, one parameter at a time).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.profile import Point, at_lowest, best_shrinkage, nearby_shrinkage
from superglm.all_pairs.regression import Data

# Tuned on synthetic 60- and 120-column tables (20k-100k rows, one smoothing value per column),
# settling in 7-10 factorisations with unchanged kernel calls.
#: Minimum scaled curvature share of ``energy / scale`` and maximum log-smoothing move (except
#: returning from infinity); looser floors or shorter moves added up to 4 factorisations.
_CURVATURE_FLOOR, _LONGEST = 0.1, 4.0
#: Penalised edf share treated as effectively at infinity, and minimum 2 * log-likelihood gain to
#: step back from it in one jump (0.01 added up to 3 factorisations).
_FAR, _SMALL_GAIN = 0.01, 0.1
_LEARNT = 0.01  # minimum log-smoothing step needed to update the secant curvature correction
#: Thresholds on ``(energy / scale) / edf`` for a penalty with negligible effect. Below
#: ``_NO_EFFECT`` (while ``edf > _FAR``) it advances by ``_LONGEST`` rather than tiny AI steps;
#: below ``_ROUNDING`` it jumps straight to the top of its smoothing range (jumping from 1e-4
#: cost up to 34 in twice the log restricted likelihood).
_NO_EFFECT, _ROUNDING = 1e-4, float(np.finfo(np.float64).eps)
#: Step budget shared across all ``top`` calls of one ``Climb``; ``PairsFit.converged`` is False if spent.
MOST_STEPS = 100


class Climb:
    """Outer smoothing steps inside ``problem``, carrying secant curvature memory across turns."""

    def __init__(self, problem):
        self.problem, self._data = problem, problem.data
        self._stiffer = np.zeros(len(problem.data.smoothing.penalties) + 1)
        self._left = MOST_STEPS

    def top(
        self, lambdas: NDArray, tolerance: float, *, lacking: float = 0.0, most: int = MOST_STEPS
    ) -> tuple[Point, bool]:
        """Maximise the restricted likelihood from ``lambdas`` in up to ``most`` steps.

        Returns ``(point, settled)``. A fit has settled when the predicted next move changes
        fitted values by at most ``max(tolerance * typical_error * sqrt(rows), lacking)``, no
        other shrinkage improves the criterion there, and no negligible-effect penalty still holds
        ``edf > _FAR`` below its upper search bound. Returns ``settled=False`` when the loss hits
        the rounding floor or shrinkage stops at its lower search bound. Intermediate steps track
        the current shrinkage maximum; the first and final checks compare all maxima.
        """
        data, problem = self._data, self.problem
        low, high = np.full(len(lambdas), -np.inf), np.full(len(lambdas), np.inf)
        profile = problem.profile(lambdas)
        point, compared, stop = profile.at(best_shrinkage(profile)), True, max(self._left - most, 0)
        while True:
            if point.scale * point.freedom <= 1.001 * profile.least:
                return point, False  # loss is at the rounding floor; further steps chase noise
            move, idle = _step(data, point, self._stiffer)
            move[:-1], low, high = _inside(np.log(point.lambdas), move[:-1], low, high)
            allowed = max(tolerance * data.typical_error(point) * np.sqrt(data.rows), lacking)
            settled = _change(point, move) <= allowed and not np.any(idle & (move[:-1] > 0.0))
            if (settled or self._left == stop) and not compared:
                best, compared = best_shrinkage(profile), True
                if not math.isclose(best, point.shrinkage):  # else one root, found twice
                    other = profile.at(best)
                    if np.sqrt(problem.distance(other, point)) > allowed:
                        point = other
                        continue
            if settled or self._left == stop:
                return point, settled and not at_lowest(profile, point.shrinkage)
            profile = problem.profile(data.smoothing.clip(point.lambdas * np.exp(move[:-1])))
            trial = profile.at(nearby_shrinkage(profile, point.shrinkage))
            self._stiffer = _stiffer(point, trial, self._stiffer)
            point, compared, self._left = trial, False, self._left - 1


def _step(data: Data, point: Point, stiffer: NDArray) -> tuple[NDArray, NDArray]:
    """Return log-parameter moves (with ``stiffer`` added to AI diagonal) and idle-penalty mask.

    A named penalty is marked idle when ``energy / scale < _NO_EFFECT * edf`` and ``edf > _FAR``.
    """
    ratio, edf = point.energy / point.scale, point.edf
    on, root, values, vectors = point.curvature(stiffer)
    turned = vectors.T @ (point.score[on] / root)
    move = np.zeros(len(ratio))
    move[on] = vectors @ (turned / np.maximum(values, _CURVATURE_FLOOR)) / root
    weight = np.divide(ratio, edf, where=edf > 0.0, out=np.ones(len(ratio)))
    move = np.maximum(-np.log(np.maximum(1.0 - weight * move, np.exp(-_LONGEST))), -_LONGEST)
    own, ratio, edf = move[:-1], ratio[:-1], edf[:-1]
    idle = (ratio < _NO_EFFECT * edf) & (edf > _FAR)
    _come_back(data, point, own)
    own[idle] = _LONGEST
    own[ratio < _ROUNDING * edf] = np.inf
    own[:] = np.log(data.smoothing.clip(point.lambdas * np.exp(own)) / point.lambdas)
    return move, idle


def _come_back(data: Data, point: Point, move: NDArray) -> None:
    """Set the ``move`` of penalties that leave almost nothing of their coefficients: the way back.

    Out there a term is apart from all others, and the one-direction formulas of the module give
    its maximum and what the likelihood gains by it, ``z^2 - 1 - log z^2`` a direction.
    """
    rank = np.array([max(penalty.rank, 1) for penalty in data.smoothing.penalties], dtype=float)
    share, ratio = point.edf[:-1] / rank, point.energy[:-1] / point.scale
    back = (share < _FAR) & (share > 0.0) & (point.edf[:-1] < ratio * (1.0 - share))
    signal = ratio[back] / point.edf[:-1][back] / (1.0 - share[back])
    gain = rank[back] * (signal - 1.0 - np.log(signal))
    move[back] = np.where(gain > _SMALL_GAIN, np.log(share[back] / (signal - 1.0)), 0.0)


def _inside(at: NDArray, move: NDArray, low: NDArray, high: NDArray):
    """The moves kept between the places each value was last sent up from and down from.

    A place that no longer holds, because the other values have moved, is forgotten: the value
    still wants past it by ten times what is left between the two.
    """
    low, high = np.where(move > 0.0, at, low), np.where(move < 0.0, at, high)
    past = (at + move <= low) & (move < 0.0) | (at + move >= high) & (move > 0.0)
    stale = past & (high - low < 0.1 * np.abs(move))
    low = np.where(stale & (move < 0.0), -np.inf, low)
    high = np.where(stale & (move > 0.0), np.inf, high)
    half = np.where(move > 0.0, high - at, low - at) / 2.0
    return np.where(past & ~stale, half, move), low, high


def _change(point: Point, move: NDArray) -> float:
    """Upper bound on weighted root sum of squared fitted-value changes after ``move``.

    With ``S_j`` denoting ``lambda_j S_j`` and ``g_j = exp(move_j) - 1``, coefficients shift by
    ``H'^-1 F g`` where ``H' >= X' W X`` and ``H' >= exp(min move) H``, bounding the squared
    change by ``g' F' H^-1 F g exp(-min move)``. Since ``t / (t + s)^2 <= 1 / (4 s)``, it is also
    bounded by ``sum_j sinh(move_j / 2)^2 b' S_j b``, tighter on large upward moves and immune to
    cross-term inflation when another penalty steps down.
    """
    grown = np.expm1(move)
    near = max(float(grown @ point.coupling @ grown), 0.0) * np.exp(-min(move.min(), 0.0))
    far = float(np.sinh(move / 2.0) ** 2 @ point.energy)
    return float(np.sqrt(min(near, far)))


def _stiffer(one: Point, two: Point, before: NDArray) -> NDArray:
    """What the scores at two points show each curvature to exceed the average information by.

    The secant equation, one parameter at a time; ``before`` stands where a parameter hardly moved.
    A curvature is at most ``edf + energy / scale``, as each of the two changes by no more than
    itself for one unit of log smoothing.
    """
    moved = np.zeros(len(one.energy))
    moved[:-1] = np.log(two.lambdas / one.lambdas)
    if np.isfinite(one.shrinkage) and np.isfinite(two.shrinkage):
        moved[-1] = np.log(two.shrinkage / one.shrinkage)
    missed = one.score - two.score - (one.information + two.information) @ moved / 2.0
    learnt = (np.abs(moved) > _LEARNT) & (one.score * two.score < 0.0)
    extra = np.divide(missed, moved, where=learnt, out=before.copy())
    extra[-1] = 0.0  # the shrinkage is searched, not stepped
    most = two.edf + two.energy / two.scale - np.diag(two.information)
    return np.clip(extra, 0.0, np.maximum(most, 0.0))
