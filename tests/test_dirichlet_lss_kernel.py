import numpy as np
import pytest
from scipy import stats

from superglm.distributional.kernels.dirichlet import evaluate_dirichlet_rows, prepare_log_shares

from ._dirichlet_oracle import mp_row


def evaluate(y, alpha, mass=None, order=2):
    mass = np.ones(len(y)) if mass is None else mass
    return evaluate_dirichlet_rows(prepare_log_shares(y), alpha, mass, derivative_order=order)


def test_beta_reduction_and_signed_mixed_channels():
    y = np.array([[0.25, 0.75], [0.875, 0.125], [0.5, 0.5]])
    alpha = np.array([[0.2, 4.0], [5.0, 0.3], [20.0, 31.0]])
    mass = np.array([1.0, 2.0, 3.0])
    full = evaluate(y, alpha, mass)
    assert full.valid.all()
    np.testing.assert_allclose(
        full.optimizing_log_likelihood,
        mass * stats.beta.logpdf(y[:, 0], alpha[:, 0], alpha[:, 1]),
        rtol=3e-13,
    )
    for i in range(len(y)):
        value, score, hessian = mp_row(y[i], alpha[i])
        np.testing.assert_allclose(full.optimizing_log_likelihood[i], mass[i] * value, rtol=3e-13)
        np.testing.assert_allclose(full.score[i], mass[i] * score, rtol=4e-13, atol=1e-14)
        np.testing.assert_allclose(full.hessian_packed[i], mass[i] * hessian, rtol=4e-13)
    assert np.all(full.hessian_packed[:, 1] > 0)
    for order in (0, 1):
        partial = evaluate(y, alpha, mass, order)
        np.testing.assert_array_equal(
            partial.optimizing_log_likelihood, full.optimizing_log_likelihood
        )
        assert (partial.score is None) == (order == 0) and partial.hessian_packed is None


@pytest.mark.parametrize("concentration", [1e2, 1e6, 1e10, 1e12])
@pytest.mark.parametrize("k", [3, 5])
def test_high_concentration_near_mean(concentration, k):
    alpha = concentration * np.arange(1, k + 1, dtype=float) / (k * (k + 1) / 2)
    y = alpha / alpha.sum()
    y[0] = np.nextafter(y[0], 1.0)
    value, score, hessian = mp_row(y, alpha)
    got = evaluate(y[None], alpha[None])
    assert got.valid[0]
    np.testing.assert_allclose(got.optimizing_log_likelihood[0], value, rtol=2e-13, atol=2e-13)
    # The row's scores vary by sqrt(alpha). These are within a rounding of each share, a tenth of
    # what the digammas alone would leave.
    np.testing.assert_allclose(got.score[0] * alpha, score * alpha, atol=4e-16 * concentration)
    np.testing.assert_allclose(got.hessian_packed[0], hessian, rtol=3e-13)


@pytest.mark.parametrize(
    "alpha,y",
    [
        ([1e-8, 0.2, 40.0], [1e-250, 0.1, 0.9]),
        ([1e-5, 1e10, 3.0], [1e-15, 1 - 3e-10, 3e-10 - 1e-15]),
        ([0.3, 0.4, 0.5], [1e-250, 0.25, 0.75]),
        ([1e12, 2.0, 1e-4], [1 - 2e-12, 1.9999e-12, 1e-16]),
    ],
)
def test_small_shapes_tiny_shares_and_unequal_shapes(alpha, y):
    alpha, y = np.array(alpha), np.array(y)
    want = mp_row(y, alpha)
    got = evaluate(y[None], alpha[None])
    assert got.valid[0]
    for actual, expected in zip(
        (got.optimizing_log_likelihood[0], got.score[0], got.hessian_packed[0]), want
    ):
        np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=3e-13)


@pytest.mark.parametrize("alpha", [[1e-200, 1.0, 2.0], [1e308, 1e308, 1e308]])
def test_unrepresentable_core_has_finite_placeholders(alpha):
    got = evaluate(np.array([[0.2, 0.3, 0.5]]), np.array([alpha]))
    assert not got.valid[0]
    assert np.isfinite(got.score).all()
    assert np.isfinite(got.hessian_packed).all()


@pytest.mark.parametrize("large", [4.0, 1e6])
def test_a_dominant_share(large):
    y = np.array([1 - 2e-6, 1e-6, 1e-6])
    alpha = large * y
    value, score, hessian = mp_row(y, alpha)
    got = evaluate(y[None], alpha[None])
    assert got.valid[0]
    deviation = np.sqrt(-hessian[[0, 3, 5]])
    assert np.max(np.abs(got.score[0] - score) / deviation) < 1e-10
    np.testing.assert_allclose(got.hessian_packed[0], hessian, rtol=1e-9)
    np.testing.assert_allclose(got.optimizing_log_likelihood[0], value, rtol=3e-13)


def test_finite_underflowed_natural_hessian_is_not_valid_linked_curvature():
    y = np.array([[1.0, 1e-200, 1e-200]])
    alpha = np.array([[1e200, 1.0, 1.0]])
    result = evaluate(y, alpha)
    # The large component's natural diagonal is ~-2e-400, but its log-link
    # curvature is about 2: finite natural zero must not certify that channel.
    assert not result.valid[0]
