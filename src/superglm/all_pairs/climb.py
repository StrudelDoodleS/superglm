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

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.profile import Point, at_lowest, best_shrinkage, nearby_shrinkage
from superglm.all_pairs.regression import Data

# Measured on three made-up tables (60 and 120 columns, 20,000 to 100,000 rows) with a smoothing value
# a column, where a fit takes 7 to 10 factorisations at these values. None changed the kernel calls.
#: A step divides by at least this share of ``energy / scale``, and no log parameter moves by more
#: than ``_LONGEST`` but on the way back from infinity. Floors of 0.01 and 0.001 took up to 4
#: factorisations more, and a longest move of 2 up to 4 more.
_CURVATURE_FLOOR, _LONGEST = 0.1, 4.0
#: A penalty that leaves less than this share of its coefficients is as good as at infinity. It
#: comes back in one step, and only when that should gain this much in twice the log likelihood: 0.01
#: took up to 3 factorisations more.
_FAR, _SMALL_GAIN = 0.01, 0.1
_LEARNT = 0.01  # a log parameter that moved by less says nothing of its curvature
#: NEON: a penalty whose energy over the scale is less than this share of its effective coefficients
#: has next to no effect: the steps that take the coefficients off move no fitted value, and the
#: average information makes them short. It takes the longest step until it holds fewer than ``_FAR``,
#: or, at a share of rounding, goes to the top of its range at once. Doing that from 1e-4 on ended up
#: to 34 worse in twice the log likelihood.
_NO_EFFECT, _ROUNDING = 1e-4, float(np.finfo(np.float64).eps)
MOST_STEPS = 100  # in one climb; ``PairsFit.converged`` says when it was met


class Climb:
    """Smoothing steps inside ``problem``, which remember the curvature they have met."""

    def __init__(self, problem):
        self.problem, self._data = problem, problem.data
        self._stiffer = np.zeros(len(problem.data.smoothing.penalties) + 1)

    def top(
        self, lambdas: NDArray, tolerance: float, *, lacking: float = 0.0, most: int = MOST_STEPS
    ) -> tuple[Point, bool]:
        """The maximum reached from ``lambdas`` in up to ``most`` steps, and whether they settled.

        They have settled when the next step would move the fitted values by less than
        ``tolerance`` times their typical statistical error, or than ``lacking`` (a weighted root
        sum of squares), no other shrinkage is better there, and (NEON:) no penalty with next to no
        effect still holds coefficients. A fit that leaves no noise to estimate, its
        shrinkage at the lower end of its range or its loss mere rounding, has not. Steps in between
        follow one maximum of the shrinkage; the first and the last compare them all.
        """
        data, problem = self._data, self.problem
        low, high = np.full(len(lambdas), -np.inf), np.full(len(lambdas), np.inf)
        profile = problem.profile(lambdas)
        point, compared, taken = profile.at(best_shrinkage(profile)), True, 0
        while True:
            if point.scale * point.freedom <= 1.001 * profile.least:
                return point, False  # NEON: steps would only follow the loss's rounding
            move = _step(data, point, self._stiffer)
            move[:-1], low, high = _inside(np.log(point.lambdas), move[:-1], low, high)
            allowed = max(tolerance * data.typical_error(point) * np.sqrt(data.rows), lacking)
            leaving = np.any(_idle(point) & (move[:-1] > 0.0))
            settled = _change(point, move) <= allowed and not leaving
            if (settled or taken == most) and not compared:
                best, compared = best_shrinkage(profile), True
                if not _same(best, point.shrinkage):
                    other = profile.at(best)
                    if np.sqrt(problem.distance(other, point)) > allowed:
                        point = other
                        continue
            if settled or taken == most:
                return point, settled and not at_lowest(profile, point.shrinkage)
            profile = problem.profile(data.smoothing.clip(point.lambdas * np.exp(move[:-1])))
            trial = profile.at(nearby_shrinkage(profile, point.shrinkage))
            self._stiffer = _stiffer(point, trial, self._stiffer)
            point, compared, taken = trial, False, taken + 1


def _same(one: float, two: float) -> bool:
    """Whether two searches found one root, each to its own rounding."""
    return one == two or abs(one - two) <= 1e-9 * two < np.inf


def _step(data: Data, point: Point, stiffer: NDArray) -> NDArray:
    """The move of every log parameter, with ``stiffer`` added to the average information's diagonal."""
    ratio = point.energy / point.scale
    on = ratio > 0.0
    root = np.sqrt(ratio[on])
    curved = (point.information + np.diag(stiffer))[np.ix_(on, on)]
    values, vectors = np.linalg.eigh(curved / root / root[:, None])
    turned = vectors.T @ (point.score[on] / root)
    move = np.zeros(len(ratio))
    move[on] = vectors @ (turned / np.maximum(values, _CURVATURE_FLOOR)) / root
    weight = np.divide(ratio, point.edf, where=point.edf > 0.0, out=np.ones(len(ratio)))
    move = -np.log(np.maximum(1.0 - weight * move, np.exp(-_LONGEST)))
    move = np.maximum(move, -_LONGEST)
    move[:-1] = _from_infinity(data, point, move[:-1])
    move[:-1][_idle(point)] = _LONGEST
    move[:-1][point.energy[:-1] < _ROUNDING * point.scale * point.edf[:-1]] = np.inf
    move[:-1] = np.log(data.smoothing.clip(point.lambdas * np.exp(move[:-1])) / point.lambdas)
    return move


def _idle(point: Point) -> NDArray:
    """NEON: which named penalties hold effective coefficients but next to no effect."""
    weak = point.energy[:-1] < _NO_EFFECT * point.scale * point.edf[:-1]
    return weak & (point.edf[:-1] > _FAR)


def _from_infinity(data: Data, point: Point, move: NDArray) -> NDArray:
    """``move`` with the way back of penalties that leave almost nothing of their coefficients.

    Out there a term is apart from all others, and the one-direction formulas of the module give
    its maximum and what the likelihood gains by it, ``z^2 - 1 - log z^2`` a direction.
    """
    rank = np.array([max(penalty.rank, 1) for penalty in data.smoothing.penalties], dtype=float)
    share, ratio = point.edf[:-1] / rank, point.energy[:-1] / point.scale
    back = (share < _FAR) & (share > 0.0) & (point.edf[:-1] < ratio * (1.0 - share))
    signal = ratio[back] / point.edf[:-1][back] / (1.0 - share[back])
    gain = rank[back] * (signal - 1.0 - np.log(signal))
    move = move.copy()
    move[back] = np.where(gain > _SMALL_GAIN, np.log(share[back] / (signal - 1.0)), 0.0)
    return move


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
    """A bound on the weighted root sum of squared changes of the fitted values after ``move``.

    With ``S_j`` standing for ``lambda_j S_j`` and ``g_j`` for ``exp(move_j) - 1``, the
    coefficients move by ``H'^-1 F g``, ``H'`` the penalised Hessian after the step. ``H'`` is at
    least ``X'WX`` and ``exp(min move) H``, so the squared change is at most
    ``g' F'H^-1 F g exp(-min move)``. As ``t / (t + s)^2 <= 1 / (4 s)`` it is also at most
    ``sum_j g_j^2 exp(-move_j) b'S_j b / 4``, which stays finite on the way to infinity.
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
