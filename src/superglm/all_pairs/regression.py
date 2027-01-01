"""The weighted regression that both routes solve: its data, a fit's true residual, and the result.

``Data`` holds the regression in its own units. ``true_fit`` recomputes a fit in double precision
with its true residual, and ``result`` turns it into the public ``PairsFit``. The smoothing values
are chosen in ``climb``.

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
from superglm.all_pairs.passes import Threads
from superglm.all_pairs.profile import Point

#: Smoothing steps settle to this share of the tolerance, and a probe's regression is solved until
#: its error adds this share of the probes' own standard error to the effective coefficients.
#: Against 0.1 it saves up to 13% of the products, on the tables described in ``iterative``.
FINER = 0.3


@dataclass(frozen=True)
class PairsFit:
    """NEON: result of ``fit_pairs``.

    Facts: ``coefficients`` named terms; ``lambdas`` one per penalty; ``shrinkage`` inf when REML
    wants no pairs or there are none; ``pair_rows`` a, so that the pair coefficients are ``Z' a``;
    ``fitted`` every row, zero-weight rows included; ``scale`` noise variance at weight one, nan
    when not estimable; ``named_edf`` one per penalty, effective coefficients of its penalised
    directions, so unpenalised directions are not counted; ``pairs_edf`` the same for the pairs;
    ``log_shrinkage_error`` standard error of log shrinkage from the random probes, 0 on the direct
    route, nan when the iterative route chose no pairs or they explain nothing; ``solve_error``
    bound on the weighted root mean square distance of ``fitted`` from the converged fit at these
    smoothing values;
    ``rounds`` times the smoothing was re-estimated; ``products`` vectors passed to the kernel;
    ``route`` "named only" when no pair is left to fit; ``converged`` false when a limit stopped it,
    the solve missed the tolerance or no noise is left to estimate.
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
    right: NDArray  # X'W response
    weights: NDArray
    root: NDArray
    rows: int  # rows with positive weight
    freedom: int
    shift: NDArray  # the unpenalised coefficients taken off
    shift_rows: NDArray
    response_unit: float
    weight_unit: float
    threads: Threads

    def at(self, lambdas: NDArray) -> SmoothingPoint:
        """The named terms' factor and traces, two thirds of their number cubed: a step's whole cost."""
        with self.threads.dense(self.smoothing.size):
            fixed = self.smoothing.at(lambdas)
            _ = fixed.traces  # formed here, while BLAS may use the threads
        return fixed

    def eliminate(self, fixed: SmoothingPoint, rows: NDArray) -> NDArray:
        """``P rows``, ``P = I - W^(1/2) X A^-1 X' W^(1/2)``: the named terms taken off."""
        named = fixed.solve(self.named.gather((self.root * rows)[:, None]))
        return rows - self.root * self.named.multiply(named)[:, 0]

    def error_bound(self, size: float, shrinkage: float) -> float:
        """The weighted rms distance from the converged fit that a pair residual of ``size`` allows."""
        return float(size / (2.0 * np.sqrt(self.rows * shrinkage)))

    def typical_error(self, point: Point) -> float:
        """The root mean square statistical error of the fitted values."""
        edf = float(point.edf.sum()) + self.smoothing.fixed_rank
        return float(np.sqrt(point.scale * max(edf, 0.0) / self.rows))


@dataclass(frozen=True)
class TrueFit:
    """A fit recomputed in double precision from its row vector ``a``."""

    rows: NDArray  # a, so that the pair coefficients are Z' a
    named: NDArray
    fitted: NDArray
    loss: float
    rest: NDArray  # weighted residual rows, whose pair residual is Z' W^(1/2) rest
    error: float = np.inf  # bound on the weighted rms distance of ``fitted`` from the converged fit


def true_fit(
    data: Data, fixed: SmoothingPoint, shrinkage: float, core: NDArray, pairs: NDArray
) -> TrueFit:
    """The fit with ``a = W^(1/2) core``, given ``pairs = Z Z' a`` from the kernel.

    The named coefficients are exact for these pairs, which the error bound needs.
    """
    root = data.root
    right = data.named.gather((data.weights * (data.response - pairs))[:, None])[:, 0]
    named = fixed.solve(right)
    fitted = data.named.multiply(named[:, None])[:, 0] + pairs
    noise = root * (data.response - fitted)
    rows = root * core
    loss = noise @ noise + float((named @ fixed.apply(named)).sum()) + shrinkage * (rows @ pairs)
    return TrueFit(rows, named, fitted, float(loss), noise - shrinkage * core)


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
