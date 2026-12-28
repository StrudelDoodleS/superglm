"""Analytic scalar-fit oracles under changes of objective and coefficient units."""

from __future__ import annotations

import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
import scipy.linalg

from superglm import Categorical, Numeric, SeparationWarning, SuperGLM
from superglm.distributions import Gaussian, Poisson
from superglm.links import IdentityLink, LogLink
from superglm.penalties.group_elastic_net import GroupElasticNet
from superglm.penalties.group_lasso import GroupLasso
from superglm.solvers.irls_state import _evaluate_irls_state
from superglm.solvers.pirls import (
    _composite_kkt_violation,
    _radial_block_eigensystems,
    _solve_radial_block,
    _wrap_dense_X,
    fit_pirls,
)
from superglm.types import GroupSlice

_EPS = np.finfo(float).eps
_TOL = 1e-10


def _fit(X, y, penalty, groups=None, **kwargs):
    if groups is None:
        groups = [GroupSlice(f"x{j}", j, j + 1, weight=1.0) for j in range(X.shape[1])]
    return fit_pirls(
        X,
        y,
        np.ones(len(y)),
        Gaussian(),
        IdentityLink(),
        groups,
        penalty,
        tol=_TOL,
        weight_semantics="frequency",
        **kwargs,
    )


def _correlated_problem(correlation=0.5):
    H = np.array([[1.0, correlation], [correlation, 1.0]])
    Q = 0.5 * np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    root = np.linalg.cholesky(H)
    X = Q @ root.T
    target = np.array([0.6, 0.8])
    y = Q @ np.linalg.solve(root, H @ target + 0.1)
    return X, y, H, target


@pytest.mark.parametrize("c", [1.0, 1e-8, 1e8])
@pytest.mark.parametrize("base_lambda, expected", [(0.0, 1.0), (0.5, 0.75), (3.0, 0.0)])
def test_scalar_lasso_preserves_whole_objective_scale(c, base_lambda, expected):
    """An absolute PSD cutoff must not erase positive condition-one curvature."""
    X = c * np.array([[-1.0], [1.0]])
    result = _fit(X, X[:, 0].copy(), GroupLasso(lambda1=base_lambda * c**2))
    assert result.converged
    np.testing.assert_allclose(result.beta, [expected], rtol=0.0, atol=_TOL + 8 * _EPS)


@pytest.mark.parametrize("c", [1.0, 1e-8, 1e8])
def test_scalar_elastic_net_scales_its_ridge_with_the_quadratic(c):
    X = c * np.array([[-1.0], [1.0]])
    result = _fit(X, X[:, 0].copy(), GroupElasticNet(lambda1=c**2, alpha=0.5))
    assert result.converged
    np.testing.assert_allclose(result.beta, [0.6], rtol=0.0, atol=_TOL + 8 * _EPS)


@pytest.mark.parametrize("scale", [1e-16, 1.0, 1e16])
@pytest.mark.parametrize("elastic_net", [False, True])
@pytest.mark.parametrize("inactive", [False, True])
def test_radial_quadratic_has_scale_invariant_kkt_solution(scale, elastic_net, inactive):
    """A root tolerance in raw Hessian units leaves a visible radial KKT error."""
    H = np.array([[2.0, 1.0], [1.0, 3.0]])
    A = H + (0.4 * np.eye(2) if elastic_net else 0.0)
    expected = np.array([0.6, 0.8])
    threshold = 0.5
    rhs = np.array([0.1, 0.2]) if inactive else A @ expected + threshold * expected
    group = GroupSlice("pair", 0, 2, weight=1.0)
    penalty = (
        GroupElasticNet(lambda1=0.9 * scale, alpha=5.0 / 9.0)
        if elastic_net
        else GroupLasso(lambda1=threshold * scale)
    )
    _, systems = _radial_block_eigensystems([scale * H], [group], penalty)
    beta = _solve_radial_block(systems[0], scale * rhs, scale * threshold)
    if inactive:
        np.testing.assert_array_equal(beta, np.zeros(2))
        assert scipy.linalg.norm(rhs) < threshold
    else:
        # Conditioned forward error and the original normalized KKT equations.
        bound = 64 * _EPS * len(beta) * np.linalg.cond(A)
        np.testing.assert_allclose(beta, expected, rtol=0.0, atol=bound)
        residual = A @ beta - rhs + threshold * beta / scipy.linalg.norm(beta)
        assert scipy.linalg.norm(residual) <= bound * scipy.linalg.norm(rhs)


@pytest.mark.parametrize("coefficient_scale", [1e-200, 1e200])
def test_radial_root_does_not_square_raw_rhs_coordinates(coefficient_scale):
    H = np.array([[2.0, 1.0], [1.0, 3.0]])
    target = np.array([0.6, 0.8])
    rhs = coefficient_scale * (H @ target + 0.5 * target)
    _, systems = _radial_block_eigensystems(
        [H],
        [GroupSlice("pair", 0, 2, weight=1.0)],
        GroupLasso(lambda1=0.0),
    )
    beta = _solve_radial_block(systems[0], rhs, 0.5 * coefficient_scale)
    normalized = beta / coefficient_scale
    residual = H @ normalized - rhs / coefficient_scale
    residual += 0.5 * normalized / scipy.linalg.norm(normalized)
    bound = 64 * _EPS * len(beta) * np.linalg.cond(H)
    np.testing.assert_allclose(normalized, target, rtol=0.0, atol=bound)
    assert scipy.linalg.norm(residual) <= bound * scipy.linalg.norm(rhs / coefficient_scale)


class _IdentityProxLasso(GroupLasso):
    """The inherited lambda does not describe this custom penalty's semantics."""

    def prox_group(self, bg, group, step):
        return bg

    def eval(self, beta, groups):
        return 0.0


def test_tiny_positive_generic_curvature_keeps_custom_prox_semantics():
    X = 1e-8 * np.array([[-1.0], [1.0]])
    result = _fit(X, X[:, 0].copy(), _IdentityProxLasso(lambda1=1e-16))
    assert result.converged
    np.testing.assert_allclose(result.beta, [1.0], rtol=0.0, atol=_TOL + 8 * _EPS)


@pytest.mark.parametrize("response_scale", [1.0, 1e-13])
def test_small_nonzero_groups_remain_active(response_scale):
    X, y, H, target = _correlated_problem(0.8)
    fits = [
        _fit(
            X,
            response_scale * y,
            GroupLasso(lambda1=0.1 * response_scale),
            active_set=active,
        )
        for active in (False, True)
    ]
    bound = 2 * _TOL * np.linalg.cond(H) * scipy.linalg.norm(target)
    for result in fits:
        assert result.converged
        normalized = result.beta / response_scale
        np.testing.assert_allclose(normalized, target, rtol=0.0, atol=bound)
        kkt = X.T @ (X @ normalized + result.intercept / response_scale - y) + 0.1
        assert scipy.linalg.norm(kkt) <= bound * np.linalg.norm(H, 2)
    np.testing.assert_allclose(
        (X @ fits[0].beta + fits[0].intercept) / response_scale,
        (X @ fits[1].beta + fits[1].intercept) / response_scale,
        rtol=0.0,
        atol=2 * bound * np.linalg.norm(X, 2),
    )


def test_active_set_does_not_freeze_small_nonzero_blocks_within_a_sweep_budget():
    X, y, H, target = _correlated_problem(0.8)
    groups = [GroupSlice(f"x{j}", j, j + 1, weight=1.0) for j in range(2)]
    # A small requested tolerance keeps the unchanged absolute inner heuristic
    # from ending this single outer step before the active-set branch runs.
    fits = [
        fit_pirls(
            X,
            1e-13 * y,
            np.ones(len(y)),
            Gaussian(),
            IdentityLink(),
            groups,
            GroupLasso(lambda1=1e-14),
            active_set=active,
            max_iter_outer=1,
            max_iter_inner=80,
            tol=1e-28,
            weight_semantics="frequency",
        )
        for active in (False, True)
    ]
    bound = 128 * _EPS * np.linalg.cond(H)
    for result in fits:
        normalized = result.beta / 1e-13
        np.testing.assert_allclose(normalized, target, rtol=0.0, atol=bound)
        kkt = X.T @ (X @ normalized + result.intercept / 1e-13 - y) + 0.1
        assert scipy.linalg.norm(kkt) <= bound * np.linalg.norm(H, 2)


@pytest.mark.parametrize("design_scale, response_scale", [(1.0, 1.0), (1e13, 1.0), (1.0, 1e-13)])
def test_final_stationarity_is_homogeneous_in_coefficient_units(design_scale, response_scale):
    """Objective stagnation must not accept an unfinished small coefficient."""
    X, y, H, target = _correlated_problem()
    result = _fit(
        design_scale * X,
        response_scale * y,
        GroupLasso(lambda1=0.1 * design_scale * response_scale),
    )
    assert result.converged
    normalized = result.beta * design_scale / response_scale
    bound = 2 * _TOL * np.linalg.cond(H) * scipy.linalg.norm(target)
    np.testing.assert_allclose(normalized, target, rtol=0.0, atol=bound)
    kkt = X.T @ (X @ normalized + result.intercept / response_scale - y) + 0.1
    assert scipy.linalg.norm(kkt) <= bound * np.linalg.norm(H, 2)


@pytest.mark.parametrize("signal", [0.0, 1e-14, 1e-10])
def test_cancellation_uses_absolute_score_error_not_relative_zero_accuracy(signal):
    """An orthogonal response must not exhaust the budget chasing assembly error."""
    X, _, H, target = _correlated_problem()
    y = np.array([1.0, -1.0, -1.0, 1.0]) + signal * (X @ target)
    result = _fit(X, y, GroupLasso(lambda1=0.0), max_iter_outer=40)

    # Independent exact rational normal equations for the represented rows.
    x_exact, y_exact = (np.vectorize(Fraction, otypes=[object])(array) for array in (X, y))
    x_exact -= x_exact.mean(axis=0)
    y_exact -= y_exact.mean()
    gram = x_exact.T @ x_exact
    rhs = x_exact.T @ y_exact
    determinant = gram[0, 0] * gram[1, 1] - gram[0, 1] ** 2
    expected = (
        np.array(
            [gram[1, 1] * rhs[0] - gram[0, 1] * rhs[1], gram[0, 0] * rhs[1] - gram[0, 1] * rhs[0]]
        )
        / determinant
    )
    eta = X @ result.beta + result.intercept
    n, p = X.shape
    gamma = (n + p + 4) * _EPS / (1 - (n + p + 4) * _EPS)
    score_error = gamma * scipy.linalg.norm(abs(X).T @ (abs(y) + abs(eta)))
    bound = 4 * score_error / np.linalg.eigvalsh(H)[0]
    assert result.converged
    assert result.n_iter < 40
    error = (np.vectorize(Fraction, otypes=[object])(result.beta) - expected).astype(float)
    assert np.linalg.norm(error) <= bound


@pytest.mark.parametrize("c", [1.0, 1e-8])
def test_intercept_has_an_independent_scale_relative_score(c):
    X = c * np.array([[1.0], [2.0]])
    result = _fit(X, X[:, 0].copy(), GroupLasso(lambda1=0.0), max_iter_outer=400)
    assert result.converged
    # The augmented, normalized design is well conditioned; account for its
    # normal-equation condition number rather than an absolute response bound.
    condition = np.linalg.cond(np.column_stack((np.ones(2), X[:, 0] / c))) ** 2
    bound = 2 * _TOL * condition
    np.testing.assert_allclose(result.beta, [1.0], rtol=0.0, atol=bound)
    assert abs(result.intercept / c) <= bound


@pytest.mark.parametrize("c", [1.0, 1e-8])
def test_stalled_radial_update_cannot_report_convergence(monkeypatch, c):
    """Mutation: a zero feature update must not be hidden by a fitted intercept."""
    import superglm.solvers.pirls as pirls

    monkeypatch.setattr(
        pirls, "_solve_radial_block", lambda system, rhs, threshold: np.zeros_like(rhs)
    )
    X = c * np.array([[1.0], [2.0]])
    result = _fit(X, X[:, 0].copy(), GroupLasso(lambda1=0.0), max_iter_outer=4)
    assert not result.converged
    assert result.termination_reason == "max_iter"


def test_final_check_recomputes_curvature_when_working_weights_change():
    """Old weights may define a proximal step but cannot bound current score error."""
    X = np.array([[-1.0], [1.0]])
    groups = [GroupSlice("x", 0, 1, weight=1.0)]
    dm = _wrap_dense_X(X, groups)
    y = np.exp(np.array([-0.2, 0.2]))
    weights = np.ones(2)
    offset = np.zeros(2)
    state = _evaluate_irls_state(
        dm,
        y,
        weights,
        Poisson(),
        LogLink(),
        offset,
        np.array([0.2 - 1e-5]),
        0.0,
    )
    kwargs = dict(
        dm=dm,
        state=state,
        y=y,
        weights=weights,
        family=Poisson(),
        link=LogLink(),
        offset=offset,
        groups=groups,
        penalty=GroupLasso(lambda1=0.0),
        S=None,
        has_smooth_penalty=False,
    )
    expected = _composite_kkt_violation(**kwargs)
    stale = _composite_kkt_violation(**kwargs, L_groups=[1e20], curvature_weights=weights)
    assert expected > _TOL
    assert stale == pytest.approx(expected, rel=64 * _EPS, abs=0.0)


@pytest.mark.parametrize("c, intercept", [(1e-160, 0.0), (0.0, 1e308)])
def test_nonfinite_stationarity_arithmetic_cannot_certify_a_zero_residual(c, intercept):
    """A nonfinite proximal step or allowance invalidates an apparent fixed point."""
    X = c * np.array([[-1.0], [1.0]])
    groups = [GroupSlice("x", 0, 1, weight=1.0)]
    dm = _wrap_dense_X(X, groups)
    y = X[:, 0] + intercept
    weights, offset = np.ones(2), np.zeros(2)
    state = _evaluate_irls_state(
        dm,
        y,
        weights,
        Gaussian(),
        IdentityLink(),
        offset,
        np.ones(1),
        intercept,
        deviance=0.0,
    )
    violation = _composite_kkt_violation(
        dm=dm,
        state=state,
        y=y,
        weights=weights,
        family=Gaussian(),
        link=IdentityLink(),
        offset=offset,
        groups=groups,
        penalty=_IdentityProxLasso(lambda1=0.0),
        S=None,
        has_smooth_penalty=False,
        tol=_TOL,
    )
    assert np.isinf(violation)


@pytest.mark.parametrize("scale", [1e-16, 1.0, 1e16])
def test_radial_refuses_materially_indefinite_quadratic_at_any_scale(scale):
    with pytest.raises(np.linalg.LinAlgError, match="positive semidefinite"):
        _radial_block_eigensystems(
            [scale * np.diag([1.0, -0.25])],
            [GroupSlice("pair", 0, 2, weight=1.0)],
            GroupLasso(lambda1=0.0),
        )


@pytest.mark.parametrize("threshold", [0.0, 0.5])
def test_radial_refuses_unbounded_zero_quadratic(threshold):
    _, systems = _radial_block_eigensystems(
        [np.zeros((1, 1))],
        [GroupSlice("x", 0, 1, weight=1.0)],
        GroupLasso(lambda1=0.0),
    )
    with pytest.raises(np.linalg.LinAlgError, match="unbounded"):
        _solve_radial_block(systems[0], np.ones(1), threshold)


def test_radial_zero_quadratic_can_return_a_certified_zero():
    _, systems = _radial_block_eigensystems(
        [np.zeros((2, 2))],
        [GroupSlice("pair", 0, 2, weight=1.0)],
        GroupLasso(lambda1=0.0),
    )
    np.testing.assert_array_equal(_solve_radial_block(systems[0], np.array([0.1, 0.2]), 0.5), 0.0)


@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("c", [1e-8, 1.0, 1e8])
def test_aliased_unpenalized_block_preserves_predictions_and_score(width, c):
    """An eigensystem's null-projection roundoff is not an incompatible score."""
    X = c * np.tile(np.array([[-1.0], [1.0]]), (1, width))
    y = X[:, 0].copy()
    result = _fit(
        X,
        y,
        GroupLasso(lambda1=0.0),
        groups=[GroupSlice("aliases", 0, width, weight=1.0)],
    )
    assert result.converged
    normalized_residual = (X @ result.beta + result.intercept - y) / c
    bound = 16 * _EPS * (len(y) + width) + _TOL
    assert scipy.linalg.norm(normalized_residual) <= bound * scipy.linalg.norm(y / c)
    normalized_score = (X / c).T @ normalized_residual
    assert scipy.linalg.norm(normalized_score) <= bound * scipy.linalg.norm(X / c) ** 2


@pytest.mark.parametrize("scale", [1e-16, 1.0, 1e16])
@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
def test_radial_singular_quadratic_preserves_incompatible_null_score(scale, threshold):
    """Discarding every null projection would hide an unbounded or unattained mode."""
    _, systems = _radial_block_eigensystems(
        [scale * np.diag([0.0, 1.0])],
        [GroupSlice("pair", 0, 2, weight=1.0)],
        GroupLasso(lambda1=0.0),
    )
    message = "no finite minimizer" if threshold == 1.0 else "unbounded"
    with pytest.raises(np.linalg.LinAlgError, match=message):
        _solve_radial_block(systems[0], scale * np.ones(2), scale * threshold)


@pytest.mark.parametrize("null_score", [1e-16, 1e-100])
def test_small_resolved_null_score_is_not_hidden_by_a_large_range_score(null_score):
    _, systems = _radial_block_eigensystems(
        [np.diag([0.0, 1.0])],
        [GroupSlice("pair", 0, 2, weight=1.0)],
        GroupLasso(lambda1=0.0),
    )
    with pytest.raises(np.linalg.LinAlgError, match="unbounded"):
        _solve_radial_block(systems[0], np.array([null_score, 1.0]), 0.0)


@pytest.mark.parametrize("scale", [1e-16, 1.0, 1e16])
def test_radial_bounded_singular_quadratic_retains_a_resolved_null_penalty_force(scale):
    H = np.diag([0.0, 2.0])
    target = np.array([0.6, 0.8])
    rhs = H @ target + 0.5 * target
    _, systems = _radial_block_eigensystems(
        [scale * H],
        [GroupSlice("pair", 0, 2, weight=1.0)],
        GroupLasso(lambda1=0.0),
    )
    beta = _solve_radial_block(systems[0], scale * rhs, scale * 0.5)
    # The nonzero selection force resolves this null direction; certify KKT,
    # without using the arbitrary representative of an unpenalized null space.
    residual = H @ beta - rhs + 0.5 * beta / scipy.linalg.norm(beta)
    bound = 128 * _EPS * len(beta) * scipy.linalg.norm(rhs)
    assert scipy.linalg.norm(residual) <= bound


@pytest.mark.parametrize("scale", [1e-16, 1.0, 1e16])
@pytest.mark.parametrize("rhs", [np.array([1.0, 1.0]), np.array([1.0, 2.0]), np.array([0.6, 0.8])])
def test_nearly_inactive_radial_block_has_a_certified_finite_solution(scale, rhs):
    """Losing an ulp in the radial norm must not turn a bounded SPD fit into refusal."""
    H = np.array([[2.0, 1.0], [1.0, 3.0]])
    threshold = np.nextafter(scipy.linalg.norm(rhs), 0.0)
    _, systems = _radial_block_eigensystems(
        [scale * H],
        [GroupSlice("pair", 0, 2, weight=1.0)],
        GroupLasso(lambda1=0.0),
    )
    beta = _solve_radial_block(systems[0], scale * rhs, scale * threshold)
    assert np.all(np.isfinite(beta))
    # At this boundary a backward-certified zero and an accurate nonzero
    # solution are both valid.  Do not assert an eigenvalue-roundoff sign.
    beta_norm = scipy.linalg.norm(beta)
    if beta_norm == 0.0:
        residual = max(scipy.linalg.norm(rhs) - threshold, 0.0)
    else:
        residual = scipy.linalg.norm(H @ beta - rhs + threshold * beta / beta_norm)
    dimension = len(beta)
    gamma = (2 * dimension + 8) * _EPS / (1 - (2 * dimension + 8) * _EPS)
    bound = 2 * gamma * (scipy.linalg.norm(H @ beta) + scipy.linalg.norm(rhs) + threshold)
    assert residual <= bound


def test_public_nearly_inactive_group_finishes_with_a_certified_score():
    X = np.array(
        [
            [1.0, 1.0],
            [-1.0, -1.0],
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
            [0.0, 1.0],
            [0.0, -1.0],
        ]
    )
    y = np.array([0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    threshold = np.nextafter(np.sqrt(2.0), 0.0)
    result = _fit(
        X,
        y,
        GroupLasso(lambda1=threshold),
        groups=[GroupSlice("pair", 0, 2, weight=1.0)],
    )
    assert result.converged
    score = X.T @ (X @ result.beta + result.intercept - y)
    beta_norm = scipy.linalg.norm(result.beta)
    if beta_norm == 0.0:
        violation = max(scipy.linalg.norm(score) - threshold, 0.0)
    else:
        violation = scipy.linalg.norm(score + threshold * result.beta / beta_norm)
    bound = 32 * _EPS * (len(y) + X.shape[1]) * threshold
    assert violation <= bound


@pytest.mark.parametrize("family", ["poisson", "gamma"])
def test_a_fit_does_not_depend_on_the_scale_of_its_prior_weights(family):
    """A ``SuperGLM`` fit with tiny or normalised prior weights would stop early as converged with wrong coefficients instead of matching unit-weight iterations and estimates."""
    rng = np.random.default_rng(1)
    n = 2_000
    frame = pd.DataFrame({"x": rng.uniform(size=n)})
    mean = np.exp(-1.0 + 1.5 * frame["x"].to_numpy())
    y = rng.poisson(mean).astype(float) if family == "poisson" else rng.gamma(2.0, mean / 2.0)

    def fit(weight):
        model = SuperGLM(family=family, features={"x": Numeric()}, selection_penalty=0.0)
        return model.fit(frame, y, sample_weight=np.full(n, weight)).result

    unit = fit(1.0)
    for weight in (1.0 / n, 1e-9):
        small = fit(weight)
        assert small.converged
        assert small.n_iter == unit.n_iter
        np.testing.assert_allclose(small.beta, unit.beta, rtol=1e-10)


@pytest.mark.parametrize("solver", ["gram", "qr"])
def test_a_fit_does_not_depend_on_how_equal_rows_are_joined(solver):
    """A Poisson rate fit would depend on weight units or on whether identical rows are aggregated or split, stopping early with wrong group means."""
    kilometres, claims = np.array([1.0e8, 2.5e7]), np.array([125.0, 100.0])
    rounds = set()
    for copies in (1, 5):
        frame = pd.DataFrame({"region": np.repeat([0.0, 1.0], copies)})
        rate = np.repeat(claims / kilometres, copies)
        for unit in (1.0, 1.0 / kilometres.sum(), 1e-9):
            model = SuperGLM(
                family="poisson",
                features={"region": Numeric()},
                selection_penalty=0.0,
                direct_solve=solver,
            )
            weight = np.repeat(kilometres * unit / copies, copies)
            result = model.fit(frame, rate, sample_weight=weight).result
            assert result.converged
            rounds.add(result.n_iter)
            np.testing.assert_allclose(model.predict(frame), rate, rtol=1e-8)
    assert len(rounds) == 1


@pytest.mark.parametrize("solver", ["gram", "qr"])
@pytest.mark.parametrize("family", ["poisson", "binomial"])
def test_a_small_group_beside_a_large_one_reaches_its_own_mean(family, solver):
    """A small group beside a much larger weighted group would stop early with a badly wrong fitted mean because the large group's deviance hides its movement."""
    frame = pd.DataFrame({"x": [0.0, 0.0, 1.0, 1.0]})
    y = np.array([0.0, 1.0, 0.0, 1.0])
    weight = np.array([8.5e8, 1.5e8, 3.0, 2.0])
    model = SuperGLM(
        family=family, features={"x": Numeric()}, selection_penalty=0.0, direct_solve=solver
    )
    assert model.fit(frame, y, sample_weight=weight).result.converged
    np.testing.assert_allclose(model.predict(frame), [0.15, 0.15, 0.4, 0.4], rtol=1e-3)


@pytest.mark.parametrize("low", [0.03, 0.05, 0.3])
def test_a_slow_fit_is_converged_only_at_its_answer(low):
    """A slowly converging Gamma log-link fit would stop early and claim convergence 3%–6% from the true mean instead of running until accurate or warning at ``max_iter``.

    At mean ``exp(0.95 x)`` both Gamma score equations vanish, so the true slope is 0.95.
    """
    x = np.repeat([-1.0, 0.0, 1.0], 10)
    mean = 1000.0 * np.exp(0.95 * x)
    frame = pd.DataFrame({"x": x})
    model = SuperGLM(family="gamma", features={"x": Numeric()}, selection_penalty=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(frame, mean * np.where(x == 0.0, 3.0 - 2.0 * low, low)).result
    gap = np.max(np.abs(model.predict(frame) / mean - 1.0))
    assert result.converged == (low == 0.3)
    assert gap < 1e-3 or not result.converged


@pytest.mark.pins_behaviour
def test_a_book_without_claims_stops_at_once():
    """Pins that an all-zero Poisson response (zero deviance scale) still converges in one iteration with near-zero predictions."""
    frame = pd.DataFrame({"x": np.linspace(0.0, 1.0, 50)})
    model = SuperGLM(family="poisson", features={"x": Numeric()}, selection_penalty=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(frame, np.zeros(50)).result
    assert result.converged
    assert result.n_iter == 1
    assert np.max(model.predict(frame)) < 1e-9


@pytest.mark.pins_behaviour
def test_a_small_level_without_claims_costs_no_rounds():
    """Pins that a separated zero-response level does not stall convergence of a large Poisson fit because boundary-heading rows are excluded from the mean-step check."""
    rng = np.random.default_rng(3)
    n = 50_000
    level = np.where(np.arange(n) < 5, "none", rng.choice(["a", "b", "c"], n))
    y = np.where(level == "none", 0.0, rng.poisson(0.1 + 0.05 * (level == "b"), n))
    model = SuperGLM(
        family="poisson", features={"level": Categorical(base="a")}, selection_penalty=0.0
    )
    with pytest.warns(SeparationWarning):
        result = model.fit(pd.DataFrame({"level": level}), y).result
    assert result.converged
    assert result.n_iter == 5
