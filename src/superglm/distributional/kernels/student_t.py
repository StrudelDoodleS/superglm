"""Location-scale Student-t row law in ``(mean, scale, df)``: jets, windows, tails, CRPS and start.

Entry points: ``carrier``, ``density_jets``, ``window_jets`` and
``analytic_window_admitted`` (orders up to 4); ``cdf``, ``quantile``, ``mean``,
``variance``, ``mean_excess`` and ``expected_shortfall``; complete-row
``expected_information``; closed-form ``crps``; and ``scale_and_df_start``.
In weighted calls, ``root`` is the square root of a prior weight, so each row
has scale ``scale / root``.

Not here: compiled ``(z, df)`` engines (``_student_t_engines``) and their
generated chain-rule kernels (``_declared.student_t``).

Method: expected information and EM scale start from Lange, Little and Taylor
(1989, *JASA* 84(408), 881-896); closed-form CRPS from Jordan, Krüger and Lerch
(2019, *J. Stat. Softw.* 90(12)).
"""

from __future__ import annotations

from math import comb

import numpy as np
import scipy.linalg  # noqa: F401  (scipy.special enters it; tests/test_import_compat.py)
from numpy.typing import NDArray
from scipy import special

from superglm.distributional.kernels._common import whole_rows
from superglm.distributional.kernels._declared import law_jets, student_t
from superglm.distributional.kernels._declared_adapter import ScalarJetResult, probabilities
from superglm.distributional.kernels._declared_bounds import tail_window_jets
from superglm.distributional.kernels._response_tails import NARROW_WINDOW, quadrature_window_jets

PARAMETERS = student_t.PARAMETERS
COORDINATES = student_t.COORDINATES
_START_DF = np.array([1.2, 1.6, 2.2, 3.0, 4.5, 7.0, 12.0, 25.0, 100.0])
_START_STEPS = 30
_SPREAD_NODES = np.polynomial.legendre.leggauss(12)


def carrier(y: NDArray, multiplier: NDArray, root: NDArray) -> NDArray[np.float64]:
    """Return the parameter-independent log-density carrier ``multiplier * log(root)``."""
    return multiplier * np.log(root)


def density_jets(y, theta, multiplier, root, *, order: int) -> ScalarJetResult:
    """Return packed natural-parameter density derivatives to ``order`` (at most 4), excluding ``carrier``."""
    jets, valid = law_jets(student_t, "density", order, y, theta, (root,), multiplier)
    return ScalarJetResult(jets, carrier(y, multiplier, root), valid)


def window_jets(lower, upper, theta, root=None, *, order: int) -> tuple[tuple, NDArray[np.bool_]]:
    """Return ``log P(lower < Y <= upper)``, its packed derivatives to ``order``, and a validity mask."""
    root = np.ones(len(theta)) if root is None else root
    lo, hi = (
        np.array(np.broadcast_to(end, len(theta)), dtype=np.float64) for end in (lower, upper)
    )
    whole = np.isneginf(lo) & np.isposinf(hi)
    with np.errstate(invalid="ignore", over="ignore"):
        ends = [(end - theta[:, 0]) / (theta[:, 1] / root) for end in (lo, hi)]
        # Upper bound on the log-density slope in z: min(|z|, (sqrt(df) + 1) / 2).
        steep = np.minimum(np.max(np.abs(ends), axis=0), 0.5 * (theta[:, 2] ** 0.5 + 1.0))
        narrow = (ends[1] - ends[0]) * np.maximum(1.0, steep) <= NARROW_WINDOW
        from_lower = ends[0] + ends[1] < 0.0

    def law(name: str, points: NDArray, rows: NDArray):
        return law_jets(student_t, name, order, points, theta[rows], (root[rows],))[0]

    def tails(rows: NDArray):
        return tail_window_jets(
            lo[rows],
            hi[rows],
            3,
            order=order,
            from_lower=from_lower[rows],
            tail_jets=lambda name, points, at: law(name, points, rows[at]),
            support_start=-np.inf,
        )

    def inside(rows: NDArray):
        def nodes(fraction: float):
            jets = law("density", lo[rows] + fraction * (hi[rows] - lo[rows]), rows)
            return (jets[0] + np.log(root[rows]), *jets[1:])

        return quadrature_window_jets(0.5 * (hi - lo)[rows], nodes, order=order)

    result = tuple(
        np.zeros((len(theta), comb(2 + level, level)) if level else len(theta))
        for level in range(order + 1)
    )
    for read, group in ((tails, ~whole & ~narrow), (inside, narrow)):
        if len(rows := np.flatnonzero(group)):
            for target, source in zip(result, read(rows), strict=True):
                target[rows] = source
    valid = np.isfinite(result[0])
    for channel in result[1:]:
        valid &= whole_rows(np.isfinite(channel))
    return result, valid


def analytic_window_admitted(lower, upper, theta) -> NDArray[np.bool_]:
    """Return whether analytic order-3 and order-4 window derivatives are admitted per row.

    Returns ``False`` when a window starts more than 15 scales from the mean at
    ``df > 200``, where tail third and fourth derivatives lose more accuracy than
    differencing the order-2 window likelihood.
    """
    mean, scale, df = theta.T
    away = np.maximum(lower - mean, mean - upper) / scale
    return (away <= 15.0) | (df <= 200.0)


def _standard(y: NDArray, theta: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    mean, scale, df = theta.T
    return (np.broadcast_to(np.asarray(y, dtype=np.float64), len(df)) - mean) / scale, scale, df


def cdf(y, theta) -> NDArray[np.float64]:
    z, _, df = _standard(y, theta)
    return special.stdtr(df, z)


def quantile(p, theta) -> NDArray[np.float64]:
    mean, scale, df = theta.T
    return mean + scale * special.stdtrit(df, probabilities(p, len(df)))


def mean(theta) -> NDArray[np.float64]:
    return theta[:, 0]


def variance(theta) -> NDArray[np.float64]:
    """Return the row variance ``scale**2 * df / (df - 2)``, or ``inf`` for ``df <= 2``."""
    _, scale, df = theta.T
    with np.errstate(divide="ignore", over="ignore"):
        return np.where(df > 2.0, scale * scale * (df / np.maximum(df - 2.0, 0.0)), np.inf)


def mean_excess(v, theta) -> NDArray[np.float64]:
    """Return ``E[Y - v | Y > v]`` per row, or ``inf`` at ``df = 1``.

    Uses ``E[T | T > z] = (df + z**2) / (df - 1) * f(z) / S(z)`` for standardised ``T``.
    """
    z, scale, df = _standard(v, theta)
    unit = np.column_stack((0.0 * z, 0.0 * z + 1.0, df))
    jets, _ = law_jets(student_t, "logsf", 1, z, unit, (unit[:, 1],))
    with np.errstate(divide="ignore"):
        return scale * ((df + z * z) / (df - 1.0) * jets[1][:, 0] - z)


def _at_centre(df: NDArray, order: int) -> tuple:
    """Return the unit-law log density at 0 and its ``df`` derivatives up to ``order`` (at most 2)."""
    unit = np.column_stack((0.0 * df, 0.0 * df + 1.0, df))
    jets, _ = law_jets(student_t, "density", order, unit[:, 0], unit, (unit[:, 1],))
    return tuple(jet if level == 0 else jet[:, -1] for level, jet in enumerate(jets))


def expected_shortfall(p, theta) -> NDArray[np.float64]:
    """Return ``E[Y | Y > q_p]`` per row, or ``inf`` at ``df = 1``."""
    mean, scale, df = theta.T
    p = probabilities(p, len(df))
    z, over = special.stdtrit(df, p), df - 1.0
    with np.errstate(divide="ignore"):
        above = df * np.exp(_at_centre(df, 0)[0] - 0.5 * over * np.log1p(z * z / df)) / over
    return mean + scale * above / (1.0 - p)


def expected_information(theta, multiplier, root) -> NDArray[np.float64]:
    """Return packed per-row expected information for complete observations (positive semidefinite)."""
    _, scale, df = theta.T
    result = np.zeros((len(theta), comb(4, 2)))
    result[:, 0] = (df + 1.0) / (df + 3.0) * (root / scale) ** 2
    result[:, 3] = 2.0 * df / (df + 3.0) / scale**2
    # On the log(df) scale, score decays as 1 / df while Fisher information decays as 1 / df**2,
    # so the Fisher step grows with df and a joint step cap stalls mean and scale. Above df = 1e5,
    # where rows carry negligible df information, substitute 0.02 / df in log(df) with zero cross term.
    within = df <= 1e5
    outer = 1.0 / (df + 1.0) / (df + 3.0)
    own = -_at_centre(df, 2)[2] - 0.5 * (df - 3.0) / df / df * outer
    result[:, 4] = np.where(within, -2.0 * outer / scale, 0.0)
    result[:, 5] = np.where(within, own, 0.02 / df / df / df)
    return result * np.asarray(multiplier)[:, None]


def crps(y, theta) -> NDArray[np.float64]:
    """Return closed-form CRPS per row without 0/0 cancellation near ``df = 1``.

    Rewrites Jordan, Krüger and Lerch's (2019) two terms with ``d = df - 1`` as
    ``2 * df * f(0; df) * (exp(a * d) - exp(b * d)) / d``, where
    ``a = -log1p(z**2 / df) / 2`` and ``-b`` is the mean over ``(df, 2 * df - 1)``
    of the derivative of ``lgamma((s + 1) / 2) - lgamma(s / 2)``, evaluated by
    12-point Gauss-Legendre quadrature.
    """
    z, scale, df = _standard(y, theta)
    over = df - 1.0
    a, b = -0.5 * np.log1p(z * z / df), np.zeros(len(df))
    for node, mass in zip(*_SPREAD_NODES, strict=True):
        at = df + 0.5 * (1.0 + node) * over
        b -= 0.5 * mass * (_at_centre(at, 1)[1] + 0.5 / at)
    spread = np.exp(_at_centre(df, 0)[0] + b * over) * (a - b) * special.exprel((a - b) * over)
    return scale * (z * (2.0 * special.stdtr(df, z) - 1.0) + 2.0 * df * spread)


def scale_and_df_start(z: NDArray, mass: NDArray) -> tuple[float, float]:
    """Return ``(scale, df)`` for residuals ``z`` by picking the best ``_START_DF`` at its EM scale."""
    square, mass = z * z, mass / np.sum(mass)
    df = _START_DF[:, None]
    scale2 = np.full_like(df, np.median(square) / 0.45 or np.sum(mass * square) or 1.0)
    for _ in range(_START_STEPS):
        scale2 = ((df + 1.0) / (df + square / scale2) * square) @ mass[:, None]
        scale2 = np.maximum(scale2, np.finfo(float).tiny)
    value = _at_centre(_START_DF, 0)[0] - 0.5 * np.log(scale2[:, 0])
    value -= (0.5 * (df + 1.0) * np.log1p(square / (df * scale2))) @ mass
    best = np.argmax(value)
    return float(np.sqrt(scale2[best, 0])), float(_START_DF[best])
