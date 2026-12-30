"""Row numerics for the median sinh-arcsinh normal law in ``(location, scale, skew, tail)``.

Entry points: :func:`density_jets`, :func:`window_jets`, :func:`cdf`, :func:`quantile`,
:func:`mean`, :func:`variance`, :func:`expected_information`, :func:`mean_excess`,
:func:`expected_shortfall` and :func:`quantile_start`.

Not here: generated row derivatives (:mod:`superglm.distributional.kernels._declared.shash`)
and the two-argument inverse-score engine (:mod:`superglm.distributional.kernels._lean_arcsinh`).

Method: Jones and Pewsey's (2009, *Biometrika* 96(4), 761–780) law in median coordinates
``Y = location + scale * (sinh(tail * W) + skew * (cosh(tail * W) - 1)) / tail`` with
``sinh(W)`` standard normal and ``skew`` in ``(-1, 1)``, mapping to theirs via
``delta = 1 / tail``, ``epsilon = atanh(skew) / tail``,
``sigma = scale * sqrt(1 - skew**2)`` and ``mu = location - scale * skew / tail``.
Moments and expected information use a 69-node trapezoidal rule over ``W`` whose
double-exponentially decaying density reaches float64 rounding (Trefethen and Weideman
2014, *SIAM Review* 56(3), 385–458), avoiding the ``1 / tail**2`` cancellation in the
Bessel-function moment formula at small ``tail``.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy import special

from superglm.distributional.kernels._common import blocked_rows, readonly, whole_rows
from superglm.distributional.kernels._declared import law_jets
from superglm.distributional.kernels._declared import shash as generated
from superglm.distributional.kernels._declared_adapter import (
    ScalarJetResult,
    generated_density,
    jet_order,
    probabilities,
)
from superglm.distributional.kernels._declared_bounds import _integrated, tail_window_jets
from superglm.distributional.kernels._response_tails import NARROW_WINDOW

PARAMETERS = generated.PARAMETERS
COORDINATES = generated.COORDINATES
LOG_CONSTANT = 0.25 - math.log(2.0) - 0.5 * math.log(2.0 * math.pi)
# Past |W| = 5 (sinh(5) ~ 74 normal deviations), the nearer tail probability rounds to 1 with zero derivatives.
_CERTAIN = 5.0
_STEP = 0.125
# Symmetric W nodes and positive weights (7e-267 at the outer ends), avoiding 0 * inf in finite moments.
_NODES = _STEP * np.arange(-34, 35)
_NODE_MASS = _STEP * np.cosh(_NODES) * np.exp(-0.5 * np.sinh(_NODES) ** 2) / np.sqrt(2.0 * np.pi)
# Nonnegative W nodes and folded weights for functions even in W.
_W, _MASS = _NODES[34:], np.where(_NODES[34:] == 0.0, 1.0, 2.0) * _NODE_MASS[34:]
# Minimum tail used in expected_information so O(tail) differences do not cancel when divided by tail.
_LEAST_TAIL = 1e-5
# If the farthest response exceeds _WILD (~200 normal deviations), raise the starting tail to bring it within _FAR (~10).
_WILD, _FAR = 6.0, 3.0
# Double-exponential quadrature nodes on (0, inf) for tail expectations (Takahasi and Mori 1974).
_XI = np.arange(-3.75, 4.5, _STEP / 2.0)
_REACH = np.exp(_XI - np.exp(-_XI))
_REACH_MASS = _STEP / 2.0 * _REACH * (1.0 + np.exp(-_XI))


def _by_rows(block, n_rows) -> None:
    """Run ``block(first, last)`` across rows in chunks of 4,096 to bound per-row node arrays."""

    def share(start, stop):
        for first in range(start, stop, 4096):
            block(first, min(first + 4096, stop))

    blocked_rows(share, n_rows)


def _valid(theta, order):
    valid = whole_rows(np.isfinite(theta)) & whole_rows(theta[:, [1, 3]] > 0.0)
    valid = valid & (np.abs(theta[:, 2]) < 1.0)
    if order:
        inside = (theta[:, [1, 3]] >= 2.0**-200) & (theta[:, [1, 3]] <= 2.0**200)
        valid = valid & whole_rows(inside)
    return valid


def carrier(y, multiplier):
    del y
    return LOG_CONSTANT * np.asarray(multiplier, dtype=float)


def density_jets(y, theta, multiplier, *, order):
    theta = np.asarray(theta, dtype=float)
    result = generated_density(generated, y, theta, multiplier, order=order)
    return ScalarJetResult(result.jets, carrier(y, multiplier), result.valid & _valid(theta, order))


def standard_normal_arcsinh(y, theta) -> NDArray[np.float64]:
    """Return ``W`` per row such that ``sinh(W)`` is the standard normal score of ``y``."""
    location, scale, skew, tail = np.asarray(theta, dtype=float).T
    r = (y - location) / scale
    side = np.where(r < 0.0, -1.0, 1.0)
    z, lean = tail * np.abs(r), side * skew
    root = np.sqrt((z + lean) ** 2 + (1.0 - lean) * (1.0 + lean))
    with np.errstate(over="ignore", invalid="ignore"):
        near = np.log1p(2.0 * z / (1.0 - np.minimum(z, 1.0) + root))
    return side * np.where(z < 1.0, near, np.log((z + lean + root) / (1.0 + lean))) / tail


def window_jets(lower, upper, theta, *, order):
    """Return ``log P(lower < Y <= upper)`` and packed natural derivatives for each row.

    Uses ``-inf`` and ``inf`` for open bounds, switching from tail differences to three-point
    density quadrature on narrow windows.
    """
    order = jet_order(order)
    theta = np.asarray(theta, dtype=float)
    n = len(theta)
    lo, hi = (np.array(np.broadcast_to(end, (n,)), dtype=float) for end in (lower, upper))

    def tail_jets(law, points, rows):
        jets = law_jets(generated, law, order, points, theta[rows])[0]
        sign = 1.0 if law == "logcdf" else -1.0
        certain = sign * standard_normal_arcsinh(points, theta[rows]) > _CERTAIN
        for level in jets:
            level[certain] = 0.0
        return jets

    with np.errstate(over="ignore", invalid="ignore"):
        from_lower = standard_normal_arcsinh(lo, theta) + standard_normal_arcsinh(hi, theta) < 0.0
        result = tail_window_jets(
            lo,
            hi,
            4,
            order=order,
            from_lower=from_lower,
            tail_jets=tail_jets,
            support_start=-np.inf,
        )
        # Local density rate from |l'|, |l''|^(1/2) in y and the peak width scale / max(1, tail).
        width, middle = hi - lo, 0.5 * lo + 0.5 * hi
        ended = np.flatnonzero(np.isfinite(width))
        at = density_jets(middle[ended], theta[ended], np.ones(len(ended)), order=2)
        slope, bend = np.abs(at.jets[1][:, 0]), np.sqrt(np.abs(at.jets[2][:, 0]))
        peak = np.maximum(1.0, theta[ended, 3]) / theta[ended, 1]
        rate = np.maximum(peak, np.maximum(slope, bend))
        rows = ended[at.valid & (width[ended] * rate <= NARROW_WINDOW)]
    if len(rows):

        def node_jets(fraction):
            points = lo[rows] + fraction * width[rows]
            found = density_jets(points, theta[rows], np.ones(len(rows)), order=order)
            return (found.jets[0] + found.carrier, *found.jets[1:])

        result = _integrated(result, rows, 0.5 * width[rows], node_jets, order)
    valid = _valid(theta, order) & np.isfinite(result[0])
    for level in result[1:]:
        valid = valid & whole_rows(np.isfinite(level))
    return result, valid


def analytic_window_admitted(lower, upper, theta):
    return True


def cdf(y, theta):
    y = np.broadcast_to(np.asarray(y, dtype=float), (len(theta),))
    if np.isnan(y).any():
        raise ValueError("CDF response must not be NaN")
    with np.errstate(over="ignore"):
        return readonly(special.ndtr(np.sinh(standard_normal_arcsinh(y, theta))))


def quantile(p, theta):
    return readonly(at_score(special.ndtri(probabilities(p, len(theta))), theta))


def at_score(z, theta) -> NDArray[np.float64]:
    """Return the response value corresponding to standard normal score ``z`` for each row."""
    location, scale, skew, tail = np.asarray(theta, dtype=float).T
    # Write the transform in exp(tail * W) to avoid cancellation near skew = +/-1.
    w = tail * np.arcsinh(z)
    return location + scale * ((1.0 + skew) * np.expm1(w) - (1.0 - skew) * np.expm1(-w)) / (
        2.0 * tail
    )


def _tail_moments(tail):
    """Return ``E[(cosh(t * W) - 1) / t]``, ``Var(cosh(t * W)) / t**2`` and ``E[sinh(t * W)**2 / t**2]`` per ``tail``, or ``inf`` past float64."""
    values, back = np.unique(tail, return_inverse=True)
    found = np.empty((3, len(values)))

    def block(first, last):
        t = values[first:last, None]
        lifted = np.sinh(0.5 * t * _W)
        rise = 2.0 * lifted * lifted / t
        found[0, first:last] = (rise * _MASS).sum(axis=1)
        found[1, first:last] = ((rise - found[0, first:last, None]) ** 2 * _MASS).sum(axis=1)
        found[2, first:last] = ((np.sinh(t * _W) / t) ** 2 * _MASS).sum(axis=1)

    with np.errstate(over="ignore", invalid="ignore"):
        _by_rows(block, len(values))
    found[np.isnan(found)] = np.inf
    return found[:, back]


def mean(theta):
    location, scale, skew, tail = np.asarray(theta, dtype=float).T
    rise, _, _ = _tail_moments(tail)
    return readonly(location + scale * skew * np.where(skew == 0.0, 0.0, rise))


def variance(theta):
    _, scale, skew, tail = np.asarray(theta, dtype=float).T
    _, of_cosh, of_sinh = _tail_moments(tail)
    return readonly(scale**2 * (of_sinh + skew**2 * np.where(skew == 0.0, 0.0, of_cosh)))


def _unit_scores(skew, tail) -> tuple[NDArray[np.float64], ...]:
    """Return the four unit-scale score arrays over ``_NODES`` for column vectors ``skew`` and ``tail``.

    Every ratio over ``R`` is written in powers of ``exp(-tail * |W|)`` so no term overflows at
    large ``tail``.
    """
    side = np.where(_NODES < 0.0, -1.0, 1.0)
    lean, fall = side * skew, np.exp(-tail * np.abs(_NODES))
    root = (1.0 + lean) + (1.0 - lean) * fall * fall  # 2 R exp(-tail |W|)
    drop = 1.0 - fall
    steep = 2.0 * fall / root  # 1/R
    slant = side * ((1.0 + lean) - (1.0 - lean) * fall * fall) / root  # (tail r + skew)/R
    reach = side * drop * ((1.0 + lean) + (1.0 - lean) * fall) / (root * tail)  # r/R
    normal = np.tanh(_NODES) - np.sinh(_NODES) * np.cosh(_NODES)
    pull = normal - tail * slant
    return (
        -pull * steep,
        -1.0 - reach * pull,
        -normal * drop * drop / (root * tail) - tail * reach * steep,
        normal * (reach - _NODES) / tail - reach * slant,
    )


def expected_information(theta, multiplier) -> NDArray[np.float64]:
    """Return the packed upper-triangular Fisher information ``E[score score']`` per row.

    Evaluated by the same ``W`` node sum as moments; because the unit-scale matrix depends only
    on ``skew`` and ``tail``, rows sharing both reuse one sum.
    """
    theta = np.asarray(theta, dtype=float)
    shapes = np.maximum(theta[:, 2:], [-1.0, _LEAST_TAIL])
    shapes, back = np.unique(shapes, axis=0, return_inverse=True)
    left, right = np.triu_indices(4)
    unit = np.empty((len(shapes), len(left)))

    def block(first, last):
        scores = _unit_scores(shapes[first:last, :1], shapes[first:last, 1:])
        for column, (one, other) in enumerate(zip(left, right)):
            unit[first:last, column] = (scores[one] * scores[other] * _NODE_MASS).sum(axis=1)

    _by_rows(block, len(shapes))
    # Location and scale scores each carry one factor of 1 / scale.
    powers = np.array([1.0, 1.0, 0.0, 0.0])
    return readonly(
        multiplier[:, None]
        * unit[back.reshape(-1)]
        / theta[:, 1:2] ** (powers[left] + powers[right])
    )


def _upper_excess(z, skew, tail):
    """Return ``E[X - x(z) | Z > z]`` for ``z >= 0``, where ``X = x(Z)`` is the unit-scale response."""
    z, skew, tail = z[:, None], skew[:, None], tail[:, None]
    root = np.sqrt(1.0 + z * z)
    step = _REACH / (1.0 + z)
    further = np.sqrt(1.0 + (z + step) ** 2)
    # Compute tail * (asinh(z + step) - asinh(z)) without subtracting nearly equal arcsinh values.
    rise = tail * np.log1p((step + step * (2.0 * z + step) / (further + root)) / (z + root))
    at = np.exp(tail * np.arcsinh(z))
    gain = (1.0 + skew) * at * np.expm1(rise) - (1.0 - skew) / at * np.expm1(-rise)
    mass = _REACH_MASS / (1.0 + z) * np.exp(-step * (z + 0.5 * step))
    chance = np.sqrt(0.5 * np.pi) * special.erfcx(z[:, 0] / np.sqrt(2.0))
    return (gain * mass).sum(axis=1) / (2.0 * tail[:, 0] * chance)


def _excess(y, z, theta):
    """Return ``E[Y - y | Y > y]`` per row at response threshold ``y`` with normal score ``z``."""
    _, scale, skew, tail = theta.T
    result = np.empty(len(theta))
    below = z < 0.0
    side = np.where(below, -1.0, 1.0)

    def block(first, last):
        rows = slice(first, last)
        result[rows] = scale[rows] * _upper_excess(
            np.abs(z[rows]), side[rows] * skew[rows], tail[rows]
        )

    with np.errstate(over="ignore", invalid="ignore"):
        _by_rows(block, len(theta))
    if below.any():
        # Use E[(Y - y)+] = E[Y] - y + E[(y - Y)+], reflecting the lower tail (0 when P(Y <= y) == 0).
        chance = special.ndtr(z[below])
        beyond = np.where(chance > 0.0, result[below], 0.0)
        result[below] = (mean(theta[below]) - y[below] + chance * beyond) / (1.0 - chance)
    return readonly(np.where(z == np.inf, 0.0, result))


def mean_excess(v, theta):
    with np.errstate(over="ignore"):
        return _excess(v, np.sinh(standard_normal_arcsinh(v, theta)), theta)


def expected_shortfall(p, theta):
    score = special.ndtri(probabilities(p, len(theta)))
    y = at_score(score, theta)
    return readonly(y + _excess(y, score, theta))


def quantile_start(y, mass, complete) -> NDArray[np.float64]:
    """Estimate constant starting ``(location, scale, skew, tail)`` from sample quantiles.

    Matches the median, quartiles and 5% and 95% points: symmetric quantiles at ``-w`` and ``w``
    lie ``2 * scale * sinh(tail * w) / tail`` apart, so the outer-to-inner width ratio sets
    ``tail`` (clipped to ``[0.5, 1.5]``) and the outer midpoint offset sets ``skew`` (clipped to
    ``[-0.8, 0.8]``). When the farthest observation exceeds ``_WILD`` under that law, ``tail``
    is raised (up to ``20``) to bring it within ``_FAR``. Falls back to a normal start when rows
    are censored or truncated or the quartiles are equal.
    """
    order = np.argsort(y, kind="stable")
    mass = np.cumsum(mass[order])
    at = np.searchsorted(mass, np.multiply((0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0), mass[-1]))
    least, low, lower, middle, upper, high, most = y[order[at]]
    if not (complete and upper > lower):
        return np.array([middle, (upper - lower) / 1.349 or np.std(y), 0.0, 1.0])
    inner, outer = np.arcsinh(special.ndtri([0.75, 0.95]))
    tails = np.geomspace(0.5, 1.5, 9)
    widths = np.sinh(tails * outer) / np.sinh(tails * inner)
    tail = tails[np.argmin(np.abs(widths - (high - low) / (upper - lower)))]
    lean = (high + low - 2.0 * middle) / (high - low) / np.tanh(0.5 * tail * outer)
    scale = 0.5 * tail * (high - low) / np.sinh(tail * outer)
    farthest = max(most - middle, middle - least)
    if np.arcsinh(tail * farthest / scale) > _WILD * tail:
        tails = np.geomspace(tail, 20.0, 40)
        reach = 2.0 * farthest * np.sinh(tails * inner) / (upper - lower)
        tail = tails[np.argmax(np.arcsinh(reach) <= _FAR * tails)]
        scale = 0.5 * tail * (upper - lower) / np.sinh(tail * inner)
    return np.array([middle, scale, np.clip(lean, -0.8, 0.8), tail])


def _warmup_shash() -> None:
    """Compile the ``SHASHLSS`` lower- and upper-tail window kernels on one row each."""
    ends = np.array([-np.inf, 0.0]), np.array([0.0, np.inf])
    window_jets(*ends, np.tile([0.0, 1.0, 0.0, 1.0], (2, 1)), order=2)
