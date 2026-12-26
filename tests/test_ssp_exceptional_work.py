"""Accuracy of discretised spline moments when some working weights are 2**-140 below the rest."""

import math

import numpy as np
import pytest

from superglm.group_matrix import DesignMatrix, DiscretizedSSPGroupMatrix
from tests._exact_reference import exact_matmul, exact_weighted_gram

_U = 2.0**-53


def _gamma(k: int) -> float:
    return k * _U / (1.0 - k * _U)


def _separated_rows(n: int = 600, bins: int = 12):
    """A support whose last column only the last two bins reach, those bins' rows at 2**-140.

    Rows whose fitted mean ran to zero carry working weights like these
    beside ordinary ones, and the last column's moments then sit near
    1e-42, so a bound read there is relative to them.
    """
    rng = np.random.default_rng(140)
    basis = np.zeros((bins, 4))
    basis[: bins - 2, :3] = rng.uniform(0.0, 1.0, (bins - 2, 3))
    basis[bins - 2 :, 3] = rng.uniform(0.5, 1.0, 2)
    transform = np.zeros((4, 4))
    transform[:3, :3] = np.eye(3) + 0.3 * rng.standard_normal((3, 3))
    transform[3, 3] = 1.7
    index = np.arange(n) % bins
    separated = index >= bins - 2
    weights = rng.uniform(0.5, 2.0, n)
    weights[separated] *= math.ldexp(1.0, -140)
    rhs = rng.standard_normal(n)
    rhs[separated] *= math.ldexp(1.0, -150)
    return DiscretizedSSPGroupMatrix(basis, transform, index), weights, rhs


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("route", ["gram", "fused", "assembly"])
def test_tiny_working_weights_keep_the_accuracy_of_the_moments(route):
    """Pins discretised spline moment accuracy when some working weights sit 2**-140 below the rest.

    The Gram, ``X'w`` and ``X'(wz)`` stay within ``gamma_{n+m} |S|'(|S| o |w|_b)`` of the exact
    moments of ``S = fl(B R)``, where ``|w|_b`` is the per-bin sum of ``|w|``.
    """
    group, weights, rhs = _separated_rows()
    if route == "gram":
        moments = (group.gram(weights),)
    elif route == "fused":
        moments = group.gram_rmatvec(weights, rhs)
    else:
        plan = DesignMatrix([group], len(weights), 4).execution_plan
        result = plan.moments(weights, rhs=(rhs,), include_xtw=True)
        moments = (result.gram, result.xtw, result.xt_rhs[0])
    support = group.B_unique @ group.R_inv
    rows = support[group.bin_idx]
    n, m = len(weights), group.n_bins
    gamma = _gamma(n + m)
    mass = np.bincount(group.bin_idx, weights=np.abs(weights), minlength=m)
    rhs_mass = np.bincount(group.bin_idx, weights=np.abs(rhs), minlength=m)
    references = (
        (
            exact_weighted_gram(rows, rows, weights),
            np.abs(support).T @ (np.abs(support) * mass[:, None]),
        ),
        (exact_matmul((rows.T, weights)), np.abs(support).T @ mass),
        (exact_matmul((rows.T, rhs)), np.abs(support).T @ rhs_mass),
    )
    for moment, (reference, magnitude) in zip(moments, references):
        assert np.all(np.abs(moment - reference) <= gamma * magnitude)
    # The separated column's moments are themselves of order 2**-140.
    assert 0.0 < moments[0][3, 3] < math.ldexp(1.0, -130)
