"""Programs the dual active-set method of ``solvers/constrained_qp.py`` takes first.

A cap read on finer knots than its spline's gives many more rows than coefficients. The
reference is the same program as a nonnegative least-squares problem (Lawson and Hanson, *Solving
Least Squares Problems*, 1974, chapter 23), solved by SciPy.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
import scipy.linalg
import scipy.optimize
from scipy.interpolate import BSpline

from superglm.solvers import constrained_qp as qp


def _cubic(coefficients, points):
    knots = np.r_[[0.0] * 3, np.linspace(0.0, 1.0, coefficients - 2), [1.0] * 3]
    return BSpline.design_matrix(np.linspace(0.0, 1.0, points), knots, 3).toarray()


@functools.cache
def _capped_surface(coefficients, points, cap):
    """A wavy surface, fitted by least squares, capped at ``points`` values of each input."""
    rows = np.kron(_cubic(coefficients, points), _cubic(coefficients, points))
    X = np.kron(_cubic(coefficients, 25), _cubic(coefficients, 25))
    y = 0.6 * np.sin(np.linspace(0.0, 9.0, len(X)))
    y += 0.3 * np.random.default_rng(0).normal(size=len(X))
    H = X.T @ X + 0.05 * np.eye(X.shape[1])
    return H, X.T @ y, np.vstack([rows, -rows]), np.full(2 * len(rows), -cap)


@functools.cache
def _capped_reference(coefficients, points, cap):
    return _reference(*_capped_surface(coefficients, points, cap))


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
    assert result.converged and not result._budget_hits
    np.testing.assert_allclose(result.beta, _capped_reference(*size), rtol=0, atol=1e-9)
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
    assert result.converged and not result._budget_hits
    np.testing.assert_allclose(result.beta, _capped_reference(7, 20, 0.1), rtol=0, atol=1e-9)


def test_a_nearly_flat_fit_meets_its_rows_within_the_certificates_tolerance():
    """A cap of two rows that nearly agree, on a fit of condition 1e4."""
    H, g = np.array([[0.857, -0.407], [-0.407, 0.194]]), np.array([-0.395, -3.97])
    rows = np.array([[0.213, -1.23], [0.213, -1.23], [-0.391, 1.48]])
    A, b = np.vstack([rows, -rows]), np.array([0.163, 0.166, -0.237, -0.306, -0.246, 0.213])
    result = qp.solve_constrained_qp(H, g, A, b)
    assert result.converged
    # The optimum is the corner where the second row and the third meet their bounds.
    np.testing.assert_allclose(rows @ result.beta, [0.246, 0.246, -0.213], rtol=0, atol=1e-9)


@pytest.mark.parametrize("apart", [0.0, 1e-9])
def test_a_coefficient_the_rank_rule_drops_leaves_the_rest_their_optimum(apart):
    """Two columns all but alike, read alike by every row: the fit and the rows know their sum."""
    H, g, A, b = _capped_surface(7, 20, 0.1)
    last = np.eye(len(g))[0] + apart * np.random.default_rng(0).normal(size=len(g))
    twice = np.column_stack([np.eye(len(g)), last])
    A = np.column_stack([A, A[:, 0]])
    result = qp.solve_constrained_qp(twice.T @ H @ twice, g @ twice, A, b, None, 200)
    assert result.converged and not result._budget_hits
    assert result.rank == len(g) < result.width
    read = A[:, :-1] @ _capped_reference(7, 20, 0.1)
    np.testing.assert_allclose(A @ result.beta, read, rtol=0, atol=1e-7 if apart else 1e-9)


def test_values_a_spline_must_take_need_no_start_that_takes_them():
    """Three values held by a row and its opposite each, on a penalised cubic spline.

    Zero breaks them, so the primal loop starts from a repair and circles in some of these
    draws. The optimum is the solution of the equalities' own saddle system.
    """
    knots = np.r_[[0.0] * 3, np.linspace(0.0, 1.0, 8), [1.0] * 3]
    bends = np.diff(np.eye(10), 2, axis=0)[:, 1:]
    for draw in range(50):
        rng = np.random.default_rng([10, 1, draw])
        x, at = np.sort(rng.uniform(0.0, 1.0, 200)), np.sort(rng.uniform(0.03, 0.97, 3))
        basis, held = (BSpline.design_matrix(u, knots, 3).toarray()[:, 1:] for u in (x, at))
        X, rows, values = basis - basis.mean(0), held - basis.mean(0), rng.normal(0.0, 0.25, 3)
        H, g = X.T @ X + 1e-3 * bends.T @ bends, X.T @ (np.sin(5 * x) + rng.normal(size=200))
        result = qp.solve_constrained_qp(H, g, np.vstack([rows, -rows]), np.r_[values, -values])
        saddle = np.block([[H, rows.T], [rows, np.zeros((3, 3))]])
        optimum = np.linalg.solve(saddle, np.r_[g, values])[:9]
        assert result.converged, draw
        np.testing.assert_allclose(result.beta, optimum, rtol=0, atol=1e-6 * abs(optimum).max())


def test_a_coefficient_nothing_sees_leaves_the_rest_their_optimum():
    """Two rising runs, whose rows are fewer than their coefficients, beside one coefficient
    that neither the fit nor a row reads, as a level with no responses leaves."""
    rng = np.random.default_rng(0)
    steps = np.diff(np.eye(12), axis=0)
    A = scipy.linalg.block_diag(steps, steps)
    b = np.zeros(len(A))
    for _ in range(8):
        X = rng.normal(size=(100, 24))
        H, g = X.T @ X, X.T @ rng.normal(size=100)
        unseen = scipy.linalg.block_diag(H, 0.0), np.r_[g, 0.0], np.pad(A, ((0, 0), (0, 1)))
        result = qp.solve_constrained_qp(*unseen, b, max_iter=200)
        assert result.converged and not result._budget_hits
        np.testing.assert_allclose(result.beta[:-1], _reference(H, g, A, b), rtol=0, atol=1e-9)


def test_a_coefficient_that_almost_nothing_moves_costs_no_steps():
    """Its value at the optimum is rounding, which is no reason to look for another optimum."""
    p, rng = 20, np.random.default_rng(0)
    root, eye = rng.normal(size=(p + 4, p)), np.eye(p)
    H, g = root.T @ root, -rng.uniform(1.0, 3.0, p)
    A = np.vstack([eye, eye + np.roll(eye, 1, axis=1), eye + np.roll(eye, 3, axis=1)])
    b = np.full(len(A), -1e-11)
    wide = scipy.linalg.block_diag(H, 1.0)
    wide[p, :p] = wide[:p, p] = 1e-8 * rng.normal(size=p)
    alone = qp.solve_constrained_qp(H, g, A, b)
    beside = qp.solve_constrained_qp(wide, np.append(g, 0.0), np.pad(A, ((0, 0), (0, 1))), b)
    assert beside.converged
    assert beside.n_iter < 1.5 * alone.n_iter


def _with_a_shift(coefficients=8, points=24, cap=0.02):
    """Return a capped-surface QP whose constraint rows also read a zero-curvature column."""
    H, g, A, b = _capped_surface(coefficients, points, cap)
    A = np.column_stack([A, np.repeat([1.0, -1.0], len(A) // 2)])
    return scipy.linalg.block_diag(H, 0.0), np.r_[g, 0.0], A, b


def test_a_coefficient_that_moves_every_row_and_not_the_fit_is_chosen_with_the_rest():
    """A zero-curvature column read by constraints still converges to the constrained optimum.

    The reference adds 1e-9 of ``H.max()`` to that column's curvature so SciPy NNLS can solve it.
    """
    H, g, A, b = _with_a_shift()
    result = qp.solve_constrained_qp(H, g, A, b, max_iter=200)
    assert result.converged and not result._budget_hits
    slight = H + np.diag(np.r_[np.zeros(len(g) - 1), 1e-9 * H.max()])
    reference = _reference(slight, g, A, b)
    np.testing.assert_allclose(result.beta[:-1], reference[:-1], rtol=0, atol=1e-7)


@pytest.mark.pins_behaviour
def test_a_solve_that_does_not_converge_still_meets_its_rows(monkeypatch):
    """Pin that an uncertified QP solve still returns a feasible point when one was found.

    KKT certification is forced to fail so neither path certifies; the dual method's feasible
    point is kept instead of an infeasible primal iterate.
    """
    monkeypatch.setattr(qp, "_certifies_kkt_point", lambda *args, **kwargs: (False, None))
    H, g, A, b = _with_a_shift(5, 12, 0.05)
    result = qp.solve_constrained_qp(H, g, A, b, max_iter=60)
    assert not result.converged and np.all(A @ result.beta >= b - 1e-9)


@pytest.mark.pins_behaviour
def test_a_coefficient_only_the_rows_read_is_not_held_at_zero():
    """Pin that a zero-curvature column read only by constraints can move to satisfy them."""
    H, g = np.diag([1.0, 1.0, 0.0]), np.array([1.0, 1.0, 0.0])
    A = np.array([[-1.0, 0.0, 1.0]] * 2 + [[0.0, -1.0, 1.0]] * 2 + [[0.0, 0.0, -1.0]])
    b = np.array([-0.5, -0.6, -0.5, -0.6, -10.0])
    result = qp.solve_constrained_qp(H, g, A, b, max_iter=200)
    assert result.converged
    np.testing.assert_allclose(result.beta[:2], 1.0, rtol=0, atol=1e-9)


def _with_copies():
    """Return a 12-level capped QP where 5 level columns each equal the sum of two cell columns."""
    rng = np.random.default_rng(3)
    level = rng.integers(0, 12, 600)
    cell = np.where(level < 5, 2 * level + rng.integers(0, 2, 600), -1)
    levels, cells = np.eye(12)[level], np.eye(10)[cell] * (cell >= 0)[:, None]
    X, y = np.column_stack([levels, cells]), 0.4 * rng.normal(size=12)[level] + rng.normal(size=600)
    A = np.vstack([np.eye(12, 22), -np.eye(12, 22)])
    return level, cell, y, (X.T @ X, X.T @ y, A, np.full(24, -0.05))


@pytest.mark.pins_behaviour
def test_a_solve_that_does_not_converge_gives_its_better_point(monkeypatch):
    """Pin that when neither path certifies, the feasible point with lower objective is returned.

    The dual method is stubbed to return zero while the primal loop stops early at a feasible
    point with strictly lower objective.
    """
    monkeypatch.setattr(qp, "_dual_active_set", lambda *args: (np.zeros(22), [0], 1))
    H, g, A, b = _with_copies()[-1]
    result = qp.solve_constrained_qp(H, g, A, b, max_iter=3)
    beta = result.beta
    assert not result.converged and np.all(A @ beta >= b - 1e-9)
    assert 0.5 * beta @ H @ beta < g @ beta


@pytest.mark.parametrize("warm", [False, True])
def test_capped_columns_that_others_copy_need_no_saddle_solve(monkeypatch, warm):
    """Capped columns copied by cell columns converge without calling the saddle SVD solver.

    Each cell keeps its own mean (level plus cell effect), each uncopied level clips to the cap,
    and each copied level moves only as far as needed to sit inside its cap.
    """
    level, cell, y, (H, g, A, b) = _with_copies()
    active = qp.solve_constrained_qp(H, 0.9 * g, A, b).active_set if warm else None
    monkeypatch.setattr(qp, "_solve_saddle_least_squares", lambda *args: pytest.fail("SVD"))
    result = qp.solve_constrained_qp(H, g, A, b, active)
    assert result.converged and result.rank == 17 < result.width
    means = np.bincount(level, y) / np.bincount(level)
    halves = np.bincount(cell[cell >= 0], y[cell >= 0]) / np.bincount(cell[cell >= 0])
    np.testing.assert_allclose(result.beta[5:12], np.clip(means[5:], -0.05, 0.05), atol=1e-10)
    np.testing.assert_allclose(np.repeat(result.beta[:5], 2) + result.beta[12:], halves, atol=1e-9)
    np.testing.assert_allclose(result.beta[:5], np.clip(halves[1::2], -0.05, 0.05), atol=1e-9)
    assert np.linalg.matrix_rank(A[result.active_set]) == len(result.active_set)


@pytest.mark.pins_behaviour
def test_rows_that_no_point_meets_are_reported():
    """Rows no point meets leave a solve without its certificate, and raise nothing."""
    H, g, A, b = _capped_surface(7, 20, 0.1)
    assert not qp.solve_constrained_qp(H, g, A, -b, max_iter=20).converged
