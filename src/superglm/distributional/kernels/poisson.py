"""Primitive Poisson row numerics in the mean: density jets, carrier, moments, tails and quantiles."""

import numpy as np
import scipy.linalg  # noqa: F401  (scipy.special enters it; tests/test_import_compat.py)
from scipy import special

from superglm.distributional.kernels._common import readonly, whole_rows
from superglm.distributional.kernels._declared import poisson as generated
from superglm.distributional.kernels._declared_adapter import (
    ScalarJetResult,
    generated_density,
    probabilities,
)

PARAMETERS = generated.PARAMETERS
COORDINATES = generated.COORDINATES


def carrier(y, multiplier):
    return -np.asarray(multiplier) * special.gammaln(np.asarray(y) + 1.0)


def density_jets(y, theta, multiplier, *, order):
    result = generated_density(generated, y, theta, multiplier, order=order)
    valid = result.valid & whole_rows((theta >= 2.0**-200) & (theta <= 2.0**200))
    return ScalarJetResult(result.jets, result.carrier, valid)


def expected_information(theta, multiplier):
    return readonly(multiplier[:, None] / theta)


def mean(theta):
    return readonly(theta[:, 0])


variance = mean


def tail(y, theta, *, above=False):
    """Return ``P(Y <= y)`` per row, or ``P(Y > y)`` when ``above=True`` (0 or 1 for ``y < 0``)."""
    count = np.broadcast_to(np.floor(np.asarray(y, dtype=float)), (len(theta),))
    if np.any(np.isnan(count)):
        raise ValueError("Poisson threshold y must not contain NaN.")
    function = special.pdtrc if above else special.pdtr
    values = function(np.maximum(count, 0.0), theta[:, 0])
    return readonly(np.where(count < 0.0, 1.0 if above else 0.0, values))


def cdf(y, theta):
    return tail(y, theta)


def quantile(p, theta):
    """Return the smallest integer count ``k`` with ``P(Y <= k) >= p``.

    Steps down by 1 when ``ceil(pdtrik(p, mean))`` overshoots a stored probability due to
    floating-point rounding.
    """
    levels, mean = probabilities(p, len(theta)), theta[:, 0]
    count = np.ceil(np.maximum(special.pdtrik(levels, mean), 0.0))
    below = np.maximum(count - 1.0, 0.0)
    return readonly(np.where(special.pdtr(below, mean) >= levels, below, count))
