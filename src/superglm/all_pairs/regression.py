"""The weighted regression that both routes solve: its data, a fit's true residual, and the result.

``Data`` holds the regression in its own units. ``true_fit`` recomputes a fit in double precision
with its true residual, and ``result`` turns it into the public ``PairsFit``. The smoothing values
are chosen in ``climb``.

The solve's error: with the named coefficients exact for approximate pair coefficients ``u`` and
``r = h - (C + lam I) u``, the weighted sum of squared errors of the fit is at most
``r'H^-1 C H^-1 r <= |r|^2 / (4 lam)``, because ``t / (t + lam)^2`` is at most ``1 / (4 lam)``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.named import NamedDesign, Smoothing, SmoothingPoint
from superglm.all_pairs.passes import Threads
from superglm.all_pairs.profile import Point

#: Target factor for sub-tolerances: smoothing steps settle to ``FINER * tolerance``, and probes
#: stop once their solve error is ``FINER`` of the probes' standard error (~13% fewer products vs 0.1).
FINER = 0.3


@dataclass(frozen=True)
class PairsFit:
    """Fitted result returned by :func:`reml.fit_pairs`.

    ``coefficients`` holds the named-term coefficients, ``lambdas`` one smoothing value per named
    penalty, and ``shrinkage`` the pairs' shared shrinkage (``inf`` when REML omits pairs or none
    remain). ``pair_rows`` is the row vector ``a`` such that pair coefficients are ``Z' a`` (zeros
    when no pairs are fitted). ``fitted`` gives fitted values for every row including zero-weight
    rows. ``scale`` is the noise variance at precision weight 1 (``nan`` when the named terms fit
    exactly). ``named_edf`` and ``pairs_edf`` are effective coefficients on the penalised
    directions of each named penalty and of the pairs, excluding unpenalised directions.
    ``log_shrinkage_error`` is the probe-induced standard error of ``log(shrinkage)`` (``0.0`` on
    the direct and ``"named only"`` routes; ``nan`` on Krylov when pairs are omitted, have zero
    energy or have singular curvature). ``solve_error`` bounds the weighted root mean square
    distance of ``fitted`` from the converged fit at these smoothing values and shrinkage.
    ``rounds`` counts outer smoothing re-estimations, ``products`` counts non-padding vectors
    passed to ``kernel.product``, and ``route`` is ``"direct"``, ``"krylov"`` or ``"named only"``.
    ``converged`` is ``False`` when a step or block limit is reached, ``solve_error`` exceeds
    tolerance, shrinkage stops at its lower search bound or the loss hits its rounding floor
    during optimisation (an exact named-term fit warns and returns ``converged=True`` with
    ``scale=nan``).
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
    """Weighted regression shared by both routes, scaled by exact powers of two.

    Precision weights and response are divided by powers of two near their maxima (no rounding) to
    keep float32 Krylov storage in range, with the unpenalised fit subtracted out.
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

    def eliminate(self, fixed: SmoothingPoint, rows: NDArray) -> NDArray:
        """``P rows``, ``P = I - W^(1/2) X A^-1 X' W^(1/2)``: the named terms taken off."""
        named = fixed.solve(self.named.gather((self.root * rows)[:, None]))
        return rows - self.root * self.named.multiply(named)[:, 0]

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
    error: float  # bound on the weighted rms distance of ``fitted`` from the converged fit


def true_fit(
    data: Data,
    fixed: SmoothingPoint,
    shrinkage: float,
    core: NDArray,
    pairs: NDArray,
    size: Callable[[NDArray], float],
) -> TrueFit:
    """The fit with ``a = W^(1/2) core``, given ``pairs = Z Z' a`` from the kernel.

    The named coefficients are exact for these pairs, which the error bound needs. ``size`` gives
    the norm of the pair residual ``Z' W^(1/2) rest``, or more.
    """
    root = data.root
    right = data.named.gather((data.weights * (data.response - pairs))[:, None])[:, 0]
    named = fixed.solve(right)
    fitted = data.named.multiply(named[:, None])[:, 0] + pairs
    noise = root * (data.response - fitted)
    rows = root * core
    loss = noise @ noise + float((named @ fixed.apply(named)).sum()) + shrinkage * (rows @ pairs)
    rest = noise - shrinkage * core
    error = size(rest) / (2.0 * np.sqrt(data.rows * shrinkage))
    return TrueFit(rows, named, fitted, float(loss), rest, float(error))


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
        fitted = data.named.multiply(point.named[:, None])[:, 0]
        rest = data.root * (data.response - fitted)
        loss = float(rest @ rest + point.energy.sum())
        true = TrueFit(np.zeros(len(rest)), point.named, fitted, loss, rest, 0.0)
    scale = true.loss / data.freedom if np.isfinite(point.scale) else np.nan
    unit, weight = data.response_unit, data.weight_unit
    return PairsFit(
        coefficients=unit * (true.named + data.shift),
        lambdas=weight * point.lambdas,
        shrinkage=weight * point.shrinkage,
        pair_rows=unit * true.rows,
        fitted=unit * (true.fitted + data.shift_rows),
        scale=unit**2 * weight * scale,
        named_edf=point.edf[:-1],
        pairs_edf=float(point.edf[-1]),
        log_shrinkage_error=shrinkage_error,
        solve_error=unit * float(np.sqrt(weight)) * true.error,
        rounds=rounds,
        products=products,
        route=route,
        converged=bool(converged),
    )
