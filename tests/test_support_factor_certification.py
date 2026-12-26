"""Discretised spline moments and cross-Grams observe live factor and weight changes between calls."""

import numpy as np
import pytest

from superglm._group_matrix import _group_matrix_algebra as algebra
from superglm._group_matrix import _group_matrix_discretized as discrete
from superglm._group_matrix._group_matrix_execution import MatrixExecutionPlan


def _group(dtype=np.float64):
    return discrete.DiscretizedSSPGroupMatrix(
        np.array([[1, 2], [2, 1]], dtype=dtype),
        np.array([[1, 0], [0, 2]], dtype=dtype),
        np.array([0, 1, 0]),
    )


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_certified_moments_observe_changed_factors_weights_and_rhs(replace, fused):
    group = _group()
    plan = MatrixExecutionPlan((group,), n=3)
    weights = np.array([1.0, -0.5, 2.0])
    rhs = np.array([-0.5, 2.0, 1.0])
    for iteration in range(2):
        if iteration:
            for name in ("B_unique", "R_inv"):
                changed = getattr(group, name) * 0.5
                if replace:
                    setattr(group, name, changed)
                else:
                    getattr(group, name)[:] = changed
            weights *= 2.0
            rhs *= -0.5
        design = group.B_unique[group.bin_idx] @ group.R_inv
        expected = design.T @ (weights[:, None] * design)
        moments = plan.moments(weights, signed=True, rhs=(rhs,) if fused else ())
        scale = np.max(abs(design).T @ (abs(weights[:, None]) * abs(design)))
        bound = 16 * np.finfo(float).eps * max(design.shape) * scale
        np.testing.assert_allclose(moments.gram, expected, rtol=0, atol=bound)
        if fused:
            np.testing.assert_array_equal(moments.xt_rhs[0], design.T @ rhs)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_discrete_pair_observes_changed_factors_and_weights(cached, compressed):
    """Pins that a discretised pair's cross-Gram reflects factor and weight changes between assemblies."""
    left, right = _group(), _group()
    if compressed:
        right = discrete.SupportCompressedSSPGroupMatrix(right.B_unique, right.R_inv, right.bin_idx)
    weights = np.array([1.0, -0.5, 2.0])
    for iteration in range(2):
        if iteration:
            left.B_unique *= 0.5
            right.R_inv *= 2
            weights *= -0.5
        cache = algebra._BlockWeightCache() if cached else None
        actual = algebra._cross_gram(left, right, weights, cache)
        first = left.B_unique[left.bin_idx] @ left.R_inv
        second = right.B_unique[right.bin_idx] @ right.R_inv
        target = first.T @ (weights[:, None] * second)
        scale = abs(first).T @ (abs(weights[:, None]) * abs(second))
        np.testing.assert_allclose(
            actual, target, rtol=0, atol=32 * np.finfo(float).eps * scale.max()
        )
