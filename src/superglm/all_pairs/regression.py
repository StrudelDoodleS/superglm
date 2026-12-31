"""The weighted regression that both routes solve: its data, its outer steps and its result.

``Data`` holds the regression in its own units. ``climb`` moves the smoothing values to the maximum
of the restricted likelihood inside whatever problem it is given: the whole one on the direct
route, the stored space on the iterative one, where it costs no kernel product. ``true_fit``
recomputes a fit in double precision with its true residual, and ``result`` turns it into the
public ``PairsFit``.

Method: the outer step is the generalised Fellner-Schall step (Wood and Fasiolo 2017, *Biometrics*
73) with the average information (Gilmour, Thompson and Cullis 1995, *Biometrics* 51) in place of
its diagonal bound. The shrinkage is not stepped: ``profile.best_shrinkage`` takes the largest
restricted likelihood over all of its values.

The solve's error: with the named coefficients exact for approximate pair coefficients ``u`` and
``r = h - (C + lam I) u``, the weighted sum of squared errors of the fit is at most
``r'H^-1 C H^-1 r <= |r|^2 / (4 lam)``, because ``t / (t + lam)^2`` is at most ``1 / (4 lam)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.named import NamedDesign, Smoothing, SmoothingPoint
from superglm.all_pairs.profile import Point, best_shrinkage, nearby_shrinkage

# The step constants here, and ``_LEFT_OUT`` in ``iterative``, were set on five made-up tables (12,
# 30 and 60 columns, 20,000 to 60,000 rows, one smoothing value a column) against a tight solve
# with the same probes. At these values the fit lies within 0.6% of its statistical error of the
# tight one.
#: A smoothing step divides by at least this share of the Fellner-Schall curvature, so it is at
#: most ten Fellner-Schall steps long, and no log parameter moves by more than ``_LONGEST``.
#: Floors of 0.3 and 0.03 and moves of 1 and 10 changed neither the steps nor the products.
_CURVATURE_FLOOR, _LONGEST = 0.1, 4.0
#: Smoothing steps settle to this share of the tolerance, and a probe's regression is solved until
#: its error adds this share of the probes' own standard error to the effective coefficients.
#: Against 0.1 it saves up to 13% of the products.
FINER = 0.3
_FALLING = np.exp(-1.0)  # a smoothing value whose next step is a smaller factor is still falling
#: A rise of the predicted gain, in units of twice the log likelihood, that does not shorten a
#: step: a smoothing value on its way back from infinity has nothing to gain at first.
_SMALL_GAIN = 0.1
_MOST_STEPS = 100  # smoothing steps in one climb; ``PairsFit.converged`` says when it was met


@dataclass(frozen=True)
class PairsFit:
    """NEON: result of ``fit_pairs``.

    Facts: ``coefficients`` named terms; ``lambdas`` one per penalty; ``shrinkage`` inf when REML
    wants no pairs or there are none; ``pair_rows`` a, so that the pair coefficients are ``Z' a``;
    ``fitted`` every row, zero-weight rows included; ``scale`` noise variance at weight one, nan
    when not estimable; ``named_edf`` one per penalty, effective coefficients of its penalised
    directions, so unpenalised directions are not counted; ``pairs_edf`` the same for the pairs;
    ``log_shrinkage_error`` standard error of log shrinkage from the random probes, 0 on the direct
    route, nan when the iterative route chose no pairs; ``solve_error`` bound on the weighted root
    mean square distance of ``fitted`` from the converged fit at these smoothing values;
    ``rounds`` times the smoothing was re-estimated; ``products`` vectors passed to the kernel;
    ``route`` "named only" when no pair is left to fit; ``converged`` false when a limit stopped it.
    """

    coefficients: NDArray
    lambdas: NDArray
    shrinkage: float
    pair_rows: NDArray
    fitted: NDArray
    scale: float
    named_edf: NDArray
    pairs_edf: float
    log_shrinkage_error: float
    solve_error: float
    rounds: int
    products: int
    route: Literal["direct", "krylov", "named only"]
    converged: bool


@dataclass(frozen=True)
class Data:
    """The weighted regression both routes solve, in its own units.

    The response and the weights are divided by powers of two near their sizes, which rounds
    nothing and keeps the single-precision space in range, and the unpenalised fit is taken off.
    """

    named: NamedDesign
    smoothing: Smoothing
    response: NDArray
    weights: NDArray
    root: NDArray
    rows: int  # rows with positive weight
    freedom: int
    shift: NDArray  # the unpenalised coefficients taken off
    shift_rows: NDArray
    response_unit: float
    weight_unit: float

    def eliminate(self, fixed: SmoothingPoint, rows: NDArray) -> NDArray:
        """``P rows``, ``P = I - W^(1/2) X A^-1 X' W^(1/2)``: the named terms taken off."""
        named = fixed.solve(self.named.gather((self.root * rows)[:, None]))
        return rows - self.root * self.named.multiply(named)[:, 0]

    def error_bound(self, rest: NDArray, image: NDArray, shrinkage: float) -> float:
        """The weighted rms distance from the converged fit that a pair residual allows."""
        size = np.sqrt(max(float(rest @ image), 0.0))
        return float(size / (2.0 * np.sqrt(self.rows * shrinkage)))

    def typical_error(self, point: Point) -> float:
        """The root mean square statistical error of the fitted values."""
        edf = float(point.edf.sum()) + self.smoothing.fixed_rank
        return float(np.sqrt(point.scale * max(edf, 0.0) / self.rows))


def _step(point: Point) -> tuple[NDArray, float]:
    """The step in the named log smoothing values, and twice the gain it predicts."""
    ratio = point.energy / point.scale
    on = ratio > 0.0
    root = np.sqrt(ratio[on])
    values, vectors = np.linalg.eigh(point.information[np.ix_(on, on)] / root / root[:, None])
    turned = vectors.T @ (point.score[on] / root)
    move = np.zeros(len(ratio))
    move[on] = vectors @ (turned / np.maximum(values, _CURVATURE_FLOOR)) / root
    gain = float(point.score @ move)
    return np.clip(move[:-1], -_LONGEST, _LONGEST), gain


def climb(problem, lambdas: NDArray, tolerance: float) -> tuple[Point, bool]:
    """The maximum of the restricted likelihood in ``problem``, and whether the steps settled.

    They have settled when the last one moved the fitted values by less than ``tolerance`` times
    their typical statistical error and no other shrinkage is better there. A smoothing value
    still falling fast has not settled: on its way back from infinity its first steps move nothing.
    Steps in between follow one maximum of the shrinkage; the first and the last compare them all.
    """
    data = problem.data
    profile = problem.profile(lambdas)
    point = profile.at(best_shrinkage(profile))
    if not len(lambdas):
        return point, True
    move, gain = _step(point)
    for _ in range(_MOST_STEPS):
        for _ in range(4):  # a step that leaves more to gain than before went too far
            profile = problem.profile(data.smoothing.clip(point.lambdas * np.exp(move)))
            trial = profile.at(nearby_shrinkage(profile, point.shrinkage))
            next_move, next_gain = _step(trial)
            if next_gain <= max(gain, _SMALL_GAIN):
                break
            move = move / 2.0
        allowed = tolerance * data.typical_error(trial) * np.sqrt(data.rows)
        ahead = data.smoothing.clip(trial.lambdas * np.exp(next_move)) / trial.lambdas
        if np.sqrt(problem.distance(point, trial)) <= allowed and ahead.min() > _FALLING:
            best = profile.at(best_shrinkage(profile))
            if np.sqrt(problem.distance(best, trial)) <= allowed:
                return trial, True
            trial, (next_move, next_gain) = best, _step(best)
        point, move, gain = trial, next_move, next_gain
    return point, False


@dataclass(frozen=True)
class TrueFit:
    """A fit recomputed from its row vector ``a``, with the pairs' true residual."""

    rows: NDArray
    named: NDArray
    fitted: NDArray
    loss: float
    error: float  # bound on the weighted rms distance of ``fitted`` from the converged fit
    rest: NDArray  # W^(1/2)-scaled residual, whose pair residual is Z' W^(1/2) rest
    image: NDArray  # M rest


def true_fit(data: Data, product, point: Point, core: NDArray) -> TrueFit:
    """Recompute the fit with ``a = W^(1/2) core`` in double precision, at a cost of two products.

    The named coefficients are exact for these pairs, which the error bound needs.
    """
    shrinkage, root = point.shrinkage, data.root
    rows = root * core
    pairs = product(rows[:, None])[:, 0]
    fixed = data.smoothing.at(point.lambdas)
    right = data.named.gather((data.weights * (data.response - pairs))[:, None])[:, 0]
    named = fixed.solve(right)
    fitted = data.named.multiply(named[:, None])[:, 0] + pairs
    noise = root * (data.response - fitted)
    rest = noise - shrinkage * core
    image = root * product((root * rest)[:, None])[:, 0]
    loss = noise @ noise + float((named @ fixed.apply(named)).sum()) + shrinkage * (rows @ pairs)
    error = data.error_bound(rest, image, shrinkage)
    return TrueFit(rows, named, fitted, float(loss), error, rest, image)


def result(
    data: Data,
    point: Point,
    true: TrueFit | None,
    *,
    route: Literal["direct", "krylov", "named only"],
    rounds: int,
    products: int,
    converged: bool,
    shrinkage_error: float = 0.0,
) -> PairsFit:
    """The public result; without ``true`` the fit has no pairs."""
    if true is None:
        rows = np.zeros(len(data.response))
        named, fitted = point.named, data.named.multiply(point.named[:, None])[:, 0]
        scale, error = point.scale, 0.0
    else:
        rows, named, fitted = true.rows, true.named, true.fitted
        scale, error = true.loss / data.freedom, true.error
    unit, weight = data.response_unit, data.weight_unit
    return PairsFit(
        coefficients=unit * (named + data.shift),
        lambdas=weight * point.lambdas,
        shrinkage=weight * point.shrinkage,
        pair_rows=unit * rows,
        fitted=unit * (fitted + data.shift_rows),
        scale=unit**2 * weight * scale,
        named_edf=point.edf[:-1],
        pairs_edf=float(point.edf[-1]),
        log_shrinkage_error=shrinkage_error,
        solve_error=unit * float(np.sqrt(weight)) * error,
        rounds=rounds,
        products=products,
        route=route,
        converged=bool(converged),
    )
