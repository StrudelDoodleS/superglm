"""Programs the dual active-set method of ``solvers/constrained_qp.py`` takes first.

A cap read on finer knots than its spline's gives many more rows than coefficients. The
reference is the same program as a nonnegative least-squares problem (Lawson and Hanson, *Solving
Least Squares Problems*, 1974, chapter 23), solved by SciPy.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg
import scipy.optimize
from scipy.interpolate import BSpline

from superglm.solvers import constrained_qp as qp


def _cubic(coefficients, points):
    knots = np.r_[[0.0] * 3, np.linspace(0.0, 1.0, coefficients - 2), [1.0] * 3]
    return BSpline.design_matrix(np.linspace(0.0, 1.0, points), knots, 3).toarray()


def _capped_surface(coefficients, points, cap):
    """A wavy surface, fitted by least squares, capped at ``points`` values of each input."""
    rows = np.kron(_cubic(coefficients, points), _cubic(coefficients, points))
    X = np.kron(_cubic(coefficients, 25), _cubic(coefficients, 25))
    y = 0.6 * np.sin(np.linspace(0.0, 9.0, len(X)))
    y += 0.3 * np.random.default_rng(0).normal(size=len(X))
    H = X.T @ X + 0.05 * np.eye(X.shape[1])
    return H, X.T @ y, np.vstack([rows, -rows]), np.full(2 * len(rows), -cap)


def _reference(H, g, A, b):
    factor = scipy.linalg.cholesky(H, lower=True)
    free = scipy.linalg.cho_solve((factor, True), g)
    rows = scipy.linalg.solve_triangular(factor, A.T, lower=True)
    E = np.vstack([rows, b - A @ free])
    f = np.r_[np.zeros(len(g)), 1.0]
    r = E @ scipy.optimize.nnls(E, f)[0] - f
    return free + scipy.linalg.solve_triangular(factor, -r[:-1] / r[-1], lower=True, trans="T")


@pytest.mark.parametrize("size", [(7, 20, 0.1), (8, 24, 0.1), (8, 24, 0.02)], ids=str)
def test_many_more_rows_than_coefficients_reach_their_optimum(size):
    H, g, A, b = _capped_surface(*size)
    result = qp.solve_constrained_qp(H, g, A, b, max_iter=200)
    assert result.converged
    np.testing.assert_allclose(result.beta, _reference(H, g, A, b), rtol=0, atol=1e-9)
    assert np.linalg.matrix_rank(A[result.active_set]) == len(result.active_set)


def test_a_warm_start_goes_on_from_the_rows_it_is_given():
    H, g, A, b = _capped_surface(8, 24, 0.1)
    cold = qp.solve_constrained_qp(H, g, A, b, max_iter=200)
    near = qp.solve_constrained_qp(H, 1.001 * g, A, b, cold.active_set, max_iter=200)
    assert cold.converged and near.converged
    assert 10 * near.n_iter < cold.n_iter
    np.testing.assert_allclose(near.beta, _reference(H, 1.001 * g, A, b), rtol=0, atol=1e-9)


def test_a_warm_start_from_the_wrong_rows_reaches_the_same_optimum():
    H, g, A, b = _capped_surface(7, 20, 0.1)
    opposite = qp.solve_constrained_qp(H, -g, A, b, max_iter=200).active_set
    result = qp.solve_constrained_qp(H, g, A, b, opposite, max_iter=200)
    assert result.converged
    np.testing.assert_allclose(result.beta, _reference(H, g, A, b), rtol=0, atol=1e-9)


def test_a_coefficient_the_rank_rule_drops_leaves_the_rest_their_optimum():
    """Two columns alike, read alike by every row: the fit and the rows know only their sum."""
    H, g, A, b = _capped_surface(7, 20, 0.1)
    twice = np.r_[np.arange(len(g)), 0]
    result = qp.solve_constrained_qp(H[np.ix_(twice, twice)], g[twice], A[:, twice], b, None, 200)
    assert result.converged and result.rank == len(g) < result.width
    np.testing.assert_allclose(
        A[:, twice] @ result.beta, A @ _reference(H, g, A, b), rtol=0, atol=1e-9
    )


@pytest.mark.pins_behaviour
def test_rows_that_no_point_meets_are_reported():
    """Rows no point meets leave a solve without its certificate, and raise nothing."""
    H, g, A, b = _capped_surface(7, 20, 0.1)
    assert not qp.solve_constrained_qp(H, g, A, -b, max_iter=20).converged
