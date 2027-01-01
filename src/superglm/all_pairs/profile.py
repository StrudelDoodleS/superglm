"""The restricted likelihood of the pairs' shrinkage at fixed smoothing of the named terms.

With ``A = X'WX + S`` eliminated, the pairs keep ``C = Z'QZ`` and ``h = Z'Qy``, where
``Q = W - WX A^-1 X'W``. For every shrinkage ``lam`` at once,

    criterion(lam) = nu log P(lam) + log|I + C / lam| + log|A| - log|S|_+ ,

minus twice the log restricted likelihood, with ``P`` the penalised residual sum of squares and
``scale = P / nu``. A ``Profile`` evaluates it; ``best_shrinkage`` takes its smallest value over
every local minimum and both ends, one of which is no pairs at all. ``Point`` holds the fit at one
shrinkage with the scores and the average information (Gilmour, Thompson and Cullis 1995,
*Biometrics* 51) that the outer step uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

#: The search covers this multiple of the largest eigenvalue of ``C`` in shrinkage. Below it the
#: pairs are not shrunk to eight digits. Above it ``log|I + C / lam|`` is linear in ``1 / lam`` to
#: one part in a thousand, so its sign of slope no longer changes.
_LOWEST, _HIGHEST = 1e-8, 1e3
#: Grid step in log shrinkage. The criterion is a sum of logistic curves in log shrinkage, whose
#: slope takes a full unit to turn, so half a unit separates its local extremes.
_STEP = 0.5


@dataclass(frozen=True)
class Point:
    """The penalised fit at one set of smoothing values and one shrinkage.

    Arrays over the smoothing parameters hold the named penalties first and the pairs last.
    ``pairs`` is in the profile's own coordinates.
    """

    lambdas: NDArray
    shrinkage: float
    scale: float
    freedom: int  # nu, the residual degrees of freedom of the scale
    named: NDArray
    pairs: NDArray
    edf: NDArray  # effective coefficients of each penalised part
    energy: NDArray  # b' lambda_j S_j b, and lam |u|^2
    coupling: NDArray  # F' H^-1 F, F the penalties' gradients and H the penalised Hessian
    probe_scores: NDArray  # (probes, parameters) each probe's share of ``edf``; no rows if exact

    @property
    def score(self) -> NDArray:
        """Twice the derivative of the log restricted likelihood in each log parameter."""
        return self.edf - self.energy / self.scale

    @property
    def information(self) -> NDArray:
        """Twice the average information of the log parameters, with the scale profiled out."""
        ratio = self.energy / self.scale
        return np.diag(ratio) - self.coupling / self.scale - np.outer(ratio, ratio) / self.freedom

    def curvature(self, more: NDArray | float = 0.0) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """The information with ``more`` on its diagonal, for the parameters that have energy.

        Returns which they are, the roots of their energy over the scale, and the eigenvalues and
        eigenvectors of the information divided by those roots on both sides.
        """
        ratio = self.energy / self.scale
        on = ratio > 0.0
        root = np.sqrt(ratio[on])
        scaled = (self.information + np.diag(more + np.zeros(len(on))))[np.ix_(on, on)]
        return on, root, *np.linalg.eigh(scaled / root / root[:, None])


class Profile(Protocol):
    """The criterion as a function of the shrinkage, at fixed smoothing."""

    largest: float  # the largest eigenvalue of C, or a bound on it; zero if the pairs add nothing
    least: float  # NEON: a penalised loss below it is rounding, and counts as this much

    def criterion(self, shrinkages: NDArray) -> NDArray: ...

    def slope(self, shrinkages: NDArray) -> NDArray:
        """Twice the score in log shrinkage: minus the criterion's derivative."""
        ...

    def at(self, shrinkage: float) -> Point: ...


def best_shrinkage(profile: Profile) -> float:
    """The shrinkage with the largest restricted likelihood; ``inf`` when that is no pairs."""
    if not profile.largest > 0.0:
        return np.inf
    low, high = _range(profile)
    grid = np.linspace(low, high, int(np.ceil((high - low) / _STEP)) + 1)
    slope = profile.slope(np.exp(grid))
    tops = np.flatnonzero((slope[:-1] > 0.0) & (slope[1:] <= 0.0))
    found = [_top(profile, grid[k], grid[k + 1]) for k in tops]
    if slope[0] <= 0.0:
        found.append(np.exp(low))
    candidates = np.array([*found, np.inf])
    return float(candidates[np.argmin(profile.criterion(candidates))])


def nearby_shrinkage(profile: Profile, start: float) -> float:
    """The maximum reached uphill from ``start``: it follows one maximum while smoothing moves.

    "No pairs" stays "no pairs"; only ``best_shrinkage`` compares maxima.
    """
    if not np.isfinite(start) or not profile.largest > 0.0:
        return np.inf
    low, high = _range(profile)
    at = float(np.clip(np.log(start), low, high))
    side = 1.0 if profile.slope(np.exp([at]))[0] > 0.0 else -1.0
    while low <= at + side * _STEP <= high:
        after = at + side * _STEP
        if profile.slope(np.exp([after]))[0] * side <= 0.0:
            return _top(profile, min(at, after), max(at, after))
        at = after
    return float(np.exp(low)) if side < 0.0 else np.inf


def at_lowest(profile: Profile, shrinkage: float) -> bool:
    """Whether the search stopped at its lower end, above the shrinkage REML wants."""
    return shrinkage <= 1.001 * _LOWEST * profile.largest


def _range(profile: Profile) -> tuple[float, float]:
    return np.log(profile.largest * _LOWEST), np.log(profile.largest * _HIGHEST)


def _top(profile: Profile, low: float, high: float) -> float:
    """The root of the slope between two log shrinkages where it changes sign."""
    return float(np.exp(brentq(lambda v: float(profile.slope(np.exp([v]))[0]), low, high)))
