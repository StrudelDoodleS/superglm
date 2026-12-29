"""Small dense REML oracles for fully penalized factor smooths."""

from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import pytest

from superglm import FactorSmooth, LambdaPolicy, Spline, SuperGLM
from superglm.reml.penalty_algebra import build_penalty_matrix


def _gaussian_data() -> tuple[pd.DataFrame, np.ndarray]:
    x_level = np.linspace(-1.0, 1.0, 24)
    levels = np.array(["a", "b", "c"], dtype=object)
    x = np.tile(x_level, len(levels))
    group = np.repeat(levels, len(x_level))
    effects = {
        "a": 0.8 * np.sin(2.2 * x_level) + 0.2 * x_level,
        "b": -0.4 * np.cos(1.7 * x_level) - 0.3 * x_level,
        "c": 0.25 + 0.55 * x_level**2,
    }
    y = 1.1 + np.concatenate([effects[level] for level in levels])
    return pd.DataFrame({"x": x, "group": group}), y


def test_fixed_lambda_gaussian_fit_matches_explicit_penalized_least_squares() -> None:
    X, y = _gaussian_data()
    policies = {
        "wiggle": LambdaPolicy.fixed(1.4),
        "null_0": LambdaPolicy.fixed(0.7),
        "null_1": LambdaPolicy.fixed(2.1),
    }
    model = SuperGLM(
        family="gaussian",
        interactions=[FactorSmooth("x", group="group", k=6, lambda_policy=policies)],
        selection_penalty=0.0,
        direct_solve="gram",
    )

    model.fit_reml(X, y, max_reml_iter=2)

    design = model._dm.toarray()
    augmented = np.column_stack([np.ones(len(X)), design])
    penalty = build_penalty_matrix(
        list(model._dm.group_matrices),
        model._groups,
        model._reml_result.lambdas,
        model._dm.p,
        reml_penalties=model._reml_penalties,
    )
    augmented_penalty = np.zeros((model._dm.p + 1, model._dm.p + 1))
    augmented_penalty[1:, 1:] = penalty
    expected = np.linalg.solve(
        augmented.T @ augmented + augmented_penalty,
        augmented.T @ y,
    )

    assert model.result.intercept == pytest.approx(expected[0], abs=2e-9)
    np.testing.assert_allclose(model.result.beta, expected[1:], rtol=2e-9, atol=2e-9)


@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_estimated_lambda_dense_factor_smooth_fit_is_finite(family: str) -> None:
    X, gaussian_y = _gaussian_data()
    if family == "gaussian":
        y = gaussian_y
    else:
        rng = np.random.default_rng(571)
        mean = np.exp(-0.3 + 0.35 * gaussian_y)
        y = rng.poisson(mean).astype(np.float64)
    model = SuperGLM(
        family=family,
        interactions=[FactorSmooth("x", group="group", k=6)],
        selection_penalty=0.0,
        direct_solve="gram",
    )

    model.fit_reml(
        X,
        y,
        max_reml_iter=8,
        reml_tol=1e-5,
    )

    assert np.all(np.isfinite(model.result.beta))
    assert np.isfinite(model.result.intercept)
    assert model._reml_result is not None
    assert set(model._reml_result.lambdas) == {
        "x:group:fs:wiggle",
        "x:group:fs:null_0",
        "x:group:fs:null_1",
    }
    assert all(np.isfinite(value) and value > 0.0 for value in model._reml_result.lambdas.values())


def _polynomial_null_reference(X, y, test, lambdas, *, k, m):
    """Penalized least squares with ``null_j`` on degree ``j``, built without SuperGLM.

    Its own cubic B-spline design on FactorSmooth's knot rule (equal spacing over
    the range widened by 0.1% per side), augmented per level with the rows of the
    m-th difference penalty for the wiggle and, for ``null_j``, the row
    ``q_j' B / sqrt(n)``, ``q_j`` the degree-``j`` coefficient polynomial on the rows
    orthonormalized by QR, so its penalty is ``(n_j' G beta)^2`` with ``n_j``
    orthonormal in ``G = B'B / n``.  Returns the predictions and the augmented
    design's condition number.
    """
    from scipy.interpolate import BSpline

    x = X["x"].to_numpy(dtype=float)
    lo, hi = x.min(), x.max()
    edge = 0.001 * (hi - lo)
    step = (hi - lo + 2.0 * edge) / (k - 3)
    knots = lo - edge + step * np.arange(-3, k + 1)
    basis = BSpline.design_matrix(x, knots, 3).toarray()
    q, _ = np.linalg.qr(basis @ np.vander(np.linspace(-1.0, 1.0, k), m, increasing=True))
    rows = np.vstack(
        (
            np.sqrt(lambdas[0]) * np.diff(np.eye(k), n=m, axis=0),
            np.sqrt(np.asarray(lambdas[1:]))[:, None] * q.T @ basis / np.sqrt(len(x)),
        )
    )
    levels = sorted(X["group"].unique())

    def design(frame_rows):
        raw = BSpline.design_matrix(frame_rows["x"].to_numpy(dtype=float), knots, 3).toarray()
        groups = frame_rows["group"].to_numpy()
        blocks = [raw * (groups == level)[:, None] for level in levels]
        return np.column_stack([np.ones(len(frame_rows)), *blocks])

    augmented = np.vstack((design(X), np.pad(np.kron(np.eye(len(levels)), rows), ((0, 0), (1, 0)))))
    target = np.r_[y, np.zeros(len(augmented) - len(y))]
    beta = np.linalg.lstsq(augmented, target, rcond=None)[0]
    return design(test) @ beta, np.linalg.cond(augmented)


def _smooth_case() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    X, y = _gaussian_data()
    test = pd.DataFrame(
        {"x": np.tile(np.linspace(-0.95, 0.95, 7), 3), "group": np.repeat(["a", "b", "c"], 7)}
    )
    return X, y + 0.05 * np.cos(9.0 * X["x"].to_numpy()), test


def _two_band_case() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Three levels on two bands of x, with the knot spans between them empty of rows."""
    support = np.r_[0:21, 60:71] / 70.0
    code = np.repeat(np.arange(3), len(support))
    x = np.tile(support, 3)
    X = pd.DataFrame({"x": x, "group": np.array(["a", "b", "c"], dtype=object)[code]})
    y = np.cos(3.0 * x) * (1 + code) + 0.8 * code + 0.1 * np.cos(50.0 * x)
    return X, y, X


def _bunched_case() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Three levels with 20 rows across the range and 300 within 3% of it.

    The rows leave knot spans nearly empty, so the row factor's condition number is
    about 1e13: a wiggle built through its inverse missed the reference by 2e-5.
    """
    u = np.random.default_rng(316).uniform(-1.0, 1.0, 320)
    support = np.r_[u[:20], 0.03 * u[20:]]
    code = np.repeat(np.arange(3), len(support))
    x = np.tile(support, 3)
    X = pd.DataFrame({"x": x, "group": np.array(["a", "b", "c"], dtype=object)[code]})
    y = np.sin(2.0 * x) * (1 + code) + 0.3 * code + 0.1 * np.cos(40.0 * x)
    return X, y, X


def _wide_case() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Two levels on uniform rows for ``k=150, m=12``: 138 wiggle contrasts.

    The difference matrix's singular values span 14 orders of magnitude, so a wiggle
    built from its explicit right inverse missed the reference by 2.9e-4.
    """
    rng = np.random.default_rng(316)
    n = 1800
    x = rng.uniform(-1.0, 1.0, n)
    group = np.resize(np.array(["a", "b"], dtype=object), n)
    a = group == "a"
    y = np.sin(2.0 * x) + 0.25 * a + 0.35 * np.cos(35.0 * x) * a + 0.25 * rng.standard_normal(n)
    X = pd.DataFrame({"x": x, "group": group})
    test = pd.DataFrame({"x": np.linspace(x.min(), x.max(), 301), "group": np.resize(group, 301)})
    return X, y, test


@pytest.mark.parametrize(
    ("case", "k", "m", "lambdas"),
    [
        (_smooth_case, 6, 3, (10.0, 1.0, 5.0e4, 1.0e3)),
        (_two_band_case, 10, 2, (2.0, 1.0, 50.0)),
        (_bunched_case, 20, 2, (3.0, 1.0, 30.0)),
        (_wide_case, 150, 12, (1.0,) * 13),
    ],
    ids=["m3", "two_bands", "bunched", "wide"],
)
def test_fixed_null_lambdas_penalize_each_polynomial_degree_in_any_row_order(
    case, k, m, lambdas
) -> None:
    """Each ``null_j`` is the level's degree-j curve, orthonormal over the rows, in any row order.

    Unequal fixed null lambdas give one model: the reference's.  Before, ``null_j``
    was the j-th vector an eigensolver returned for the penalty's repeated zero
    eigenvalue, so its lambda shrank whatever mix of constant, line and quadratic
    that was, and the same rows in another order or on another platform priced
    differently.  With two bands of rows the whitened penalty's eigenvectors also
    mixed the null space into the wiggle columns, so the wiggle is built in the
    complement of the null axes over the rows, applying the row factor and the
    difference matrix forward only (the bunched and wide cases).
    """
    X, y, test = case()
    names = ("wiggle", *(f"null_{j}" for j in range(m)))
    policies = {name: LambdaPolicy.fixed(value) for name, value in zip(names, lambdas, strict=True)}
    expected, condition = _polynomial_null_reference(X, y, test, lambdas, k=k, m=m)
    # The reference and the fit each round row sums of n terms and a least-squares
    # solve with this conditioning (Higham 2002, section 3.1 and chapter 20).
    n = len(X)
    u = np.finfo(np.float64).eps / 2
    atol = 64.0 * (n * u / (1.0 - n * u)) * condition * np.max(np.abs(expected))
    for order in (np.arange(n), np.random.default_rng(630).permutation(n)):
        model = SuperGLM(
            family="gaussian",
            interactions=[FactorSmooth("x", group="group", k=k, m=m, lambda_policy=policies)],
            selection_penalty=0.0,
            tol=1e-12,
        )
        model.fit_reml(X.iloc[order], y[order])
        np.testing.assert_allclose(model.predict(test), expected, rtol=0.0, atol=atol)


@pytest.mark.pins_behaviour
def test_high_order_null_axes_leave_out_the_penalized_contrast() -> None:
    """Control: at ``m = k - 1`` the null space is every direction but the binomial contrast.

    Master's eigenbasis spanned it too, and with equal null lambdas its basis does not
    matter, so this pins the span the degree-ordered frame must keep at high order;
    the degree-by-degree guard is
    ``test_fixed_null_lambdas_penalize_each_polynomial_degree_in_any_row_order``.

    Equal null lambdas make the model independent of the null axes' basis, so it is
    the reference's: unit-penalty least squares on the complement, over the rows, of
    the one difference contrast, whose own penalty (above 1e35) leaves it no weight.
    A null frame sampled from Legendre polynomials at the coefficient index loses its
    high degrees as ``m`` nears ``k`` and leaks that contrast into ``null_j``.
    """
    import math

    from scipy.interpolate import BSpline
    from scipy.linalg import null_space, solve_triangular

    rng = np.random.default_rng(316)
    n, k = 960, 60
    x = rng.uniform(-1.0, 1.0, n)
    group = np.resize(np.array(["a", "b", "c"], dtype=object), n)
    y = np.sin(2.0 * x) + 0.25 * (group == "a") + 0.25 * rng.standard_normal(n)
    X = pd.DataFrame({"x": x, "group": group})
    test = pd.DataFrame({"x": np.linspace(-0.99, 0.99, 99), "group": np.resize(group, 99)})
    lo, hi = x.min(), x.max()
    edge = 0.001 * (hi - lo)
    knots = lo - edge + (hi - lo + 2.0 * edge) / (k - 3) * np.arange(-3, k + 1)
    R = np.linalg.qr(BSpline.design_matrix(x, knots, 3).toarray() / np.sqrt(n), mode="r")
    contrast = np.array([(-1.0) ** j * math.comb(k - 1, j) for j in range(k)])
    whitened = solve_triangular(R, contrast / np.linalg.norm(contrast), trans="T")
    null = solve_triangular(R, null_space(whitened[None, :]))

    def design(rows: pd.DataFrame) -> np.ndarray:
        curves = BSpline.design_matrix(rows["x"].to_numpy(), knots, 3).toarray() @ null
        levels = rows["group"].to_numpy()
        blocks = [curves * (levels == level)[:, None] for level in ("a", "b", "c")]
        return np.column_stack([np.ones(len(rows)), *blocks])

    A = design(X)
    hessian = A.T @ A + np.diag(np.r_[0.0, np.ones(A.shape[1] - 1)])
    expected = design(test) @ np.linalg.solve(hessian, A.T @ y)
    u = np.finfo(np.float64).eps / 2
    atol = 64.0 * (n * u / (1.0 - n * u)) * np.linalg.cond(hessian) * np.max(np.abs(expected))
    policies = {f"null_{j}": LambdaPolicy.fixed(1.0) for j in range(k - 1)}
    policies["wiggle"] = LambdaPolicy.fixed(10.0)
    for order in (np.arange(n), rng.permutation(n)):
        model = SuperGLM(
            family="gaussian",
            interactions=[FactorSmooth("x", group="group", k=k, m=k - 1, lambda_policy=policies)],
            selection_penalty=0.0,
            tol=1e-11,
        )
        model.fit_reml(X.iloc[order], y[order])
        np.testing.assert_allclose(model.predict(test), expected, rtol=0.0, atol=atol)


@functools.cache
def _high_order_moments(k: int, m: int, n: int):
    """Return ``(x, R, R_mp, gram, null, difference)`` with 50-digit mpmath moments and penalties."""
    import math

    import mpmath as mp
    from scipy.interpolate import BSpline

    x = np.random.default_rng(316).uniform(-1.0, 1.0, n)
    lo, hi = x.min(), x.max()
    edge = 0.001 * (hi - lo)
    knots = lo - edge + (hi - lo + 2.0 * edge) / (k - 3) * np.arange(-3, k + 1)
    R = np.linalg.qr(BSpline.design_matrix(x, knots, 3).toarray(), mode="r")
    with mp.workdps(50):
        R_mp = mp.matrix(R.tolist())
        gram = R_mp.T * R_mp
        powers = mp.matrix(
            [[(mp.mpf(2) * i / (k - 1) - 1) ** j for j in range(m)] for i in range(k)]
        )
        projected = gram * powers
        null = projected * mp.inverse(powers.T * projected) * projected.T / n
    stencil = np.array([(-1) ** (m - j) * math.comb(m, j) for j in range(m + 1)], dtype=object)
    difference = np.zeros((k, k), dtype=object)
    for row in range(k - m):
        difference[row : row + m + 1, row : row + m + 1] += np.outer(stencil, stencil)
    return x, R, R_mp, gram, null, mp.matrix(difference.tolist())


@pytest.mark.parametrize("wiggle_lambda", [1.0e6, 1.0e10])
def test_high_order_coordinates_give_the_raw_penalized_smoother(wiggle_lambda) -> None:
    """``k=60, m=30``: the natural coordinates' fixed-lambda smoother is the raw penalty's.

    The difference matrix's condition number is 5e11, and its SVD leaves the weakly
    penalized wiggle directions, which a large lambda prices, a penalty that moved this
    smoother by up to 1.4e-6 until the triangular factor of their penalty image
    re-whitened them.  The
    reference, in mpmath, is ``R (R'R + lambda D'D + S_null)^-1 R'`` with ``S_null``
    the projection onto the polynomials of degree below m over the rows (equal null
    lambdas of 1, so any basis of them).
    """
    mp = pytest.importorskip("mpmath")
    k, m, n = 60, 30, 720
    x, R, R_mp, gram, null, difference = _high_order_moments(k, m, n)
    spec = FactorSmooth("x", group="group", k=k, m=m)
    spec.build(x, np.resize(np.array(["a", "b"], dtype=object), n), {})
    with mp.workdps(50):
        penalized = gram + null + mp.mpf(wiggle_lambda) * difference
        expected = np.array((R_mp * mp.inverse(penalized) * R_mp.T).tolist(), dtype=float)

    natural = R @ spec._natural_map
    (_, wiggle), *nulls = spec._base_penalty_components
    diagonal = np.diag(wiggle_lambda * wiggle + sum(null for _, null in nulls))
    stacked = np.vstack((natural, np.diag(np.sqrt(diagonal))))
    stacked /= np.linalg.norm(stacked, axis=0)
    rows = np.linalg.qr(stacked)[0][:k]
    u = np.finfo(np.float64).eps / 2
    atol = 64.0 * (2 * k * u / (1.0 - 2 * k * u)) * np.linalg.cond(stacked)
    np.testing.assert_allclose(rows @ rows.T, expected, rtol=0.0, atol=atol)


def _bunched_rows(k: int, seed: int) -> np.ndarray:
    """A jittered row near every knot plus ``2k`` rows bunched in a random sub-interval."""
    rng = np.random.default_rng(seed)
    lo, hi = sorted(rng.uniform(-0.8, 0.8, 2))
    grid = np.linspace(-1.0, 1.0, k)
    spread = np.r_[-1.0, grid[1:-1] + rng.uniform(-0.23, 0.23, k - 2) / (k - 3), 1.0]
    return np.r_[spread, rng.uniform(lo, hi, 2 * k)]


def test_bunched_rows_build_the_wiggle_at_a_high_admitted_order() -> None:
    """``k=120, m=101`` on unweighted bunched rows builds, in any row order.

    Bunching tilts the complement of the null axes away from ``D``'s row space, so
    the difference operator on it is far worse conditioned than ``D`` (lower bound
    2^42): the Gram of the weak directions' penalty image was singular in float64 and
    its Cholesky factorization raised on every OpenBLAS kernel.  The image's QR gives
    the same triangular factor without forming the Gram.  The wiggle columns stay
    orthogonal over the rows to each other and to the null axes, and the whitened
    fixed-lambda smoother does not depend on the row order: the columns' Gram to
    ``16 u cond(R)``, since an orthogonalisation errs by a modest multiple of ``u`` times
    the conditioning (Higham 2002, ch. 19) and the multiple differs by BLAS kernel, and the
    smoother to ``u cond(R)`` (cond(R) is 1.9e13 here; the Gram measured 6e-4 on x86-64
    and 2.2e-3 on Linux ARM64, the smoother 3e-8).
    """
    k, m = 120, 101
    x = _bunched_rows(k, 0)
    rank = k - m
    u = np.finfo(np.float64).eps / 2
    smoothers = []
    for order in (np.arange(len(x)), np.random.default_rng(630).permutation(len(x))):
        spec = FactorSmooth("x", group="group", k=k, m=m)
        spec.build(x[order], np.full(len(x), "a", dtype=object), {})
        natural = spec._natural_map
        assert np.all(np.isfinite(natural))
        basis = spec._spline._basis_matrix(x).toarray()
        tolerance = u * np.linalg.cond(np.linalg.qr(basis, mode="r"))
        rows = basis @ natural
        scale = np.linalg.norm(rows, axis=0)
        gram = (rows.T @ rows) / np.outer(scale, scale)
        assert np.max(np.abs(gram[:rank] - np.eye(k)[:rank])) < 16.0 * tolerance
        (_, wiggle), *nulls = spec._base_penalty_components
        penalty = np.diag(2.0 * wiggle + sum(null for _, null in nulls))
        smoothers.append(rows @ np.linalg.solve(rows.T @ rows + np.diag(penalty), rows.T))
    np.testing.assert_allclose(smoothers[1], smoothers[0], rtol=0.0, atol=tolerance)


def test_unpenalized_wiggle_admits_any_order_and_gives_least_squares() -> None:
    """With the wiggle fixed at zero ``D``'s conditioning does not enter, so the refused
    ``k=79, m=35`` fits: one level, ``null_0`` at one and every other component off
    leave ordinary least squares on the spline design (condition 36), as ``m=1`` does.
    """
    from scipy.interpolate import BSpline

    k, m = 79, 35
    x = np.linspace(-1.0, 1.0, 320)
    X = pd.DataFrame({"x": x, "group": "a"})
    basis = BSpline.design_matrix(x, -1.002 + 2.004 / (k - 3) * np.arange(-3, k + 1), 3).toarray()
    y = 2.0 + np.sin(9.0 * x) + 0.2 * np.cos(92.0 * x)
    coefficients, *_ = np.linalg.lstsq(basis, y, rcond=None)
    with pytest.raises(ValueError, match="cannot represent an m=35"):
        FactorSmooth("x", group="group", k=k, m=m)
    policy = {"wiggle": LambdaPolicy.off(), "null_0": LambdaPolicy.fixed(1.0)}
    policy.update({f"null_{j}": LambdaPolicy.off() for j in range(1, m)})
    smooth = FactorSmooth("x", group="group", k=k, m=m, lambda_policy=policy)
    model = SuperGLM(family="gaussian", interactions=[smooth], selection_penalty=0.0)
    u = np.finfo(np.float64).eps / 2
    np.testing.assert_allclose(
        model.fit_reml(X, y).predict(X), basis @ coefficients, rtol=0.0, atol=1e3 * u * np.max(y)
    )


def test_estimated_null_lambdas_keep_their_names_in_any_row_order() -> None:
    """Each named ``null_j`` is the same penalty, fixed or estimated, whatever order the rows arrive in.

    At fixed, unequal lambdas the two row orders fit the same model: their
    forecasts and EDF agree to ``p u cond(H)`` of their magnitude, ``H`` the
    penalized Hessian (``cond`` read from the fit's covariance).  A null axis
    that moved with row order (the eigenbasis null of 5f28e8e80) prices the
    same rows differently at the same lambdas.

    Estimated, each search stops near the one REML optimum, so the two fits
    are compared on what that stop resolves.  Every coordinate here has
    curvature well above the freeze bar, so each log lambda lies within about
    ``|g_i| / H_ii`` of the optimum (the fit's own projected outer gradient and
    curvature, ``reml_freeze_decision``); the two fits' lambdas agree within
    four times the sum of those Newton distances, the four for the coupling a
    diagonal leaves out.  The objectives agree within the same coupling factor
    times ``g_i**2 / H_ii`` plus ``n u`` of their magnitude, and the forecasts
    and EDF within the lambda bound times their measured sensitivity to each
    log lambda (fixed-lambda refits a step ``h`` apart, doubled for the
    linearization), plus the fixed-lambda rounding bound.  Mutation check:
    building fs's null axes from the eigenbasis (``difference_order = None``
    in ``_natural_parameterization_from_r``) fails the fixed-lambda forecasts
    and the estimated lambdas.
    """
    rng = np.random.default_rng(20261119)
    n = 600
    x = rng.uniform(-1.0, 1.0, n)
    group = rng.choice(np.array(["a", "b", "c", "d"], dtype=object), n)
    level = {"a": 0.0, "b": 0.35, "c": -0.2, "d": 0.1}
    trend = {"a": 0.0, "b": 0.3, "c": -0.25, "d": 0.05}
    curve = {"a": 0.0, "b": 0.2, "c": 0.15, "d": -0.3}
    y = np.sin(2.5 * x) + np.array(
        [level[g] + trend[g] * xi + curve[g] * xi**2 for g, xi in zip(group, x, strict=True)]
    )
    y += rng.normal(scale=0.3, size=n)
    X = pd.DataFrame({"x": x, "group": group})
    test = pd.DataFrame(
        {"x": np.tile(np.linspace(-0.9, 0.9, 5), 4), "group": np.repeat(["a", "b", "c", "d"], 5)}
    )
    u = np.finfo(np.float64).eps / 2
    names = ("wiggle", "null_0", "null_1", "null_2")
    orders = (np.arange(n), np.random.default_rng(7).permutation(n))

    def fit(order: np.ndarray, lambdas: dict[str, float] | None = None) -> SuperGLM:
        policy = None if lambdas is None else {k: LambdaPolicy.fixed(v) for k, v in lambdas.items()}
        model = SuperGLM(
            family="gaussian",
            interactions=[FactorSmooth("x", group="group", k=6, m=3, lambda_policy=policy)],
            selection_penalty=0.0,
            tol=1e-12,
        )
        model.fit_reml(X.iloc[order], y[order], max_reml_iter=100, reml_tol=1e-10)
        return model

    def rounding(model: SuperGLM) -> tuple[float, float]:
        """``p u cond(H)`` of the forecasts' and the EDF's magnitudes."""
        covariance = np.asarray(model._coef_covariance[0])
        relative = covariance.shape[0] * u * np.linalg.cond(covariance)
        return relative * float(np.max(np.abs(model.predict(test)))), relative * covariance.shape[0]

    fixed = {"wiggle": 0.01, "null_0": 1.4, "null_1": 0.19, "null_2": 25.0}
    first, second = (fit(order, fixed) for order in orders)
    forecast_rounding, edf_rounding = rounding(first)
    np.testing.assert_allclose(
        second.predict(test), first.predict(test), rtol=0.0, atol=forecast_rounding
    )
    assert abs(second.result.effective_df - first.result.effective_df) <= edf_rounding

    fits = [fit(order) for order in orders]
    lambdas = [model.factor_smooth("x:group:fs").lambdas for model in fits]
    newton = np.zeros(len(names))
    objective_slack = 0.0
    for model in fits:
        decision = model.reml_diagnostics()["profile"]["reml_freeze_decision"]
        assert decision["names"] == [f"x:group:fs:{name}" for name in names]
        assert not any(decision["frozen"])
        gradient = np.abs(np.asarray(decision["proj_grad"]))
        curvature = np.asarray(decision["hess_diag"])
        assert np.all(np.asarray(decision["normalized_curvature"]) > decision["curvature_bar"])
        newton += gradient / curvature
        objective_slack += 4.0 * float(np.sum(gradient**2 / curvature))
    movement = 4.0 * newton
    for index, name in enumerate(names):
        assert abs(np.log(lambdas[1][name]) - np.log(lambdas[0][name])) <= movement[index], name

    objectives = [model.reml_diagnostics()["objective"] for model in fits]
    objective_slack += n * u * (1.0 + abs(objectives[0]))
    assert abs(objectives[1] - objectives[0]) <= objective_slack

    base = fit(orders[0], lambdas[0])
    forecast_rounding, edf_rounding = rounding(base)
    step = 1e-3
    forecast_bound, edf_bound = forecast_rounding, edf_rounding
    for index, name in enumerate(names):
        nudged = fit(orders[0], {**lambdas[0], name: lambdas[0][name] * np.exp(step)})
        forecast_slope = np.max(np.abs(nudged.predict(test) - base.predict(test))) / step
        edf_slope = abs(nudged.result.effective_df - base.result.effective_df) / step
        forecast_bound += 2.0 * forecast_slope * movement[index]
        edf_bound += 2.0 * edf_slope * movement[index]
    np.testing.assert_allclose(
        fits[1].predict(test), fits[0].predict(test), rtol=0.0, atol=forecast_bound
    )
    assert abs(fits[1].result.effective_df - fits[0].result.effective_df) <= edf_bound


def _gap_book(low: float, high: float) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Build a 4-level dataset with a gap in ``x`` between ``low`` and ``high``, plus a grid.

    The returned grid spans both observed ranges and the gap (a range of ``x`` that no row
    falls in) inside every level's observed range.
    """
    rng = np.random.default_rng(1223)
    n = 480
    code = np.arange(n) % 4
    x = np.where(rng.random(n) < 0.5, low * rng.random(n), high + (1.0 - high) * rng.random(n))
    x = np.round(x, 2)
    group = np.array(["a", "b", "c", "d"], dtype=object)
    y = np.sin(3.0 * x) * (1.0 + 0.3 * code) + 0.4 * code + 0.2 * rng.standard_normal(n)
    own = pd.Series(x).groupby(code)
    at = np.r_[own.min().max(), low, np.linspace(low, high, 7)[1:-1], high, own.max().min()]
    grid = pd.DataFrame({"x": np.tile(at, 4), "group": np.repeat(group, len(at))})
    return pd.DataFrame({"x": x, "group": group[code]}), y, grid


def _raw_curves(model, X, y, grid, *, basis, k):
    """Refit ``model`` on raw cubic B-splines at the same smoothing parameters without natural coordinates.

    Stacks the data rows with the per-level second-difference penalties (plus each ``null_j``
    for ``fs``) and the main spline's penalty, using a sum-to-zero level contrast for ``sz``.
    Returns predictions on ``grid``, unscaled standard errors, and total EDF.
    """
    from scipy.interpolate import BSpline
    from scipy.linalg import block_diag

    x, levels = X["x"].to_numpy(), sorted(X["group"].unique())
    edge = 0.001 * np.ptp(x)
    step = (np.ptp(x) + 2.0 * edge) / (k - 3)
    knots, main = x.min() - edge + step * np.arange(-3, k + 1), model._specs["x"]._knots
    contrast = np.eye(4) if basis == "fs" else np.vstack([np.eye(3), -np.ones(3)])

    def design(frame):
        at, level = frame["x"].to_numpy(), pd.Index(levels).get_indexer(frame["group"])
        raw = BSpline.design_matrix(at, knots, 3).toarray()
        curves = np.einsum("ij,ik->ijk", contrast[level], raw).reshape(len(at), -1)
        return np.hstack([BSpline.design_matrix(at, main, 3).toarray(), curves])

    lambdas = model.factor_smooth(f"x:group:{basis}").lambdas
    rows = np.sqrt(lambdas["wiggle"]) * np.diff(np.eye(k), n=2, axis=0)
    if basis == "fs":
        margin = BSpline.design_matrix(x, knots, 3).toarray()
        q, _ = np.linalg.qr(margin @ np.vander(np.linspace(-1.0, 1.0, k), 2, increasing=True))
        lines = np.sqrt([[lambdas["null_0"]], [lambdas["null_1"]]]) * q.T @ margin
        rows = np.vstack([rows, lines / np.sqrt(len(x))])
    smooth = np.sqrt(model._reml_lambdas["x"]) * np.diff(np.eye(len(main) - 4), n=2, axis=0)
    data, at = design(X), design(grid)
    solve = np.linalg.pinv(np.vstack([data, block_diag(smooth, np.kron(contrast, rows))]))
    spread = np.linalg.norm(at @ solve, axis=1)
    return at @ solve[:, : len(y)] @ y, spread, float(np.trace(data @ solve[:, : len(y)]))


def _gap_model(basis, k, **options):
    return SuperGLM(
        family="gaussian",
        features={"x": Spline(kind="ps", k=8)},
        interactions=[FactorSmooth("x", group="group", basis=basis, k=k)],
        selection_penalty=0.0,
        tol=1e-12,
        **options,
    )


@pytest.mark.parametrize(
    ("low", "high", "k"),
    [(0.0, 0.5, 7), (0.0, 0.5, 13), (0.3, 0.7, 13), (0.11, 0.55, 12), (0.1, 0.6, 13)],
    ids=["one_unset", "four_unset", "curve_lost", "penalty_off_by_5e-5", "eigenvalue_lost"],
)
@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_a_stretch_without_rows_takes_the_curve_the_wiggle_penalty_gives(basis, low, high, k):
    """A factor smooth over a gap in ``x`` matches a raw penalised B-spline fit.

    If this fails, a model over a gap (a range of ``x`` that no row falls in) either refuses
    to fit or returns wrong curves, standard errors or EDF (including where inverting the
    marginal row factor loses the penalty).
    """
    X, y, grid = _gap_book(low, high)
    model = _gap_model(basis, k).fit_reml(X, y)
    expected, spread, edf = _raw_curves(model, X, y, grid, basis=basis, k=k)
    fitted, error = model.predict_link(grid, se_fit=True)

    # Tolerances reflect float64 rounding between the two solves (scale ~1, cond < 1e6).
    np.testing.assert_allclose(fitted, expected, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(error, np.sqrt(model.result.phi) * spread, rtol=1e-7)
    assert model.result.effective_df == pytest.approx(edf, abs=1e-8)
    # Because these curves bend across the data, standard errors widen inside the gap
    # (this does not hold for straight or nearly straight curves).
    error = error.reshape(4, -1)
    assert np.all(error[:, 2:-2].max(axis=1) > error[:, [1, -2]].max(axis=1))


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_rows_of_no_weight_leave_a_stretch_without_rows(basis, discrete) -> None:
    """Zero-weight rows inside a gap leave factor-smooth predictions unchanged.

    If this fails, zero-weight observations alter the fitted curve across a gap in ``x``.
    """
    X, y, grid = _gap_book(0.0, 0.5)
    inside = pd.DataFrame({"x": np.linspace(0.05, 0.45, 8), "group": np.resize([*"abcd"], 8)})
    fits = [
        _gap_model(basis, 8, discrete=discrete, n_bins=600).fit_reml(rows, target, sample_weight=w)
        for rows, target, w in (
            (X, y, np.ones(480)),
            (pd.concat([X, inside]), np.r_[y, np.full(8, 50.0)], np.r_[np.ones(480), np.zeros(8)]),
        )
    ]
    np.testing.assert_allclose(fits[1].predict(grid), fits[0].predict(grid), rtol=0.0, atol=1e-9)


def test_superlss_bridges_a_stretch_without_rows_on_both_parameters() -> None:
    """``SuperLSS`` fits factor smooths over a gap on both location and scale.

    If this fails, a distributional model with a gap in ``x`` refuses to fit or diverges from
    the penalised smooth obtained when the gap is filled with negligible case weight (1e-8).
    """
    from superglm import GaussianLS, SuperLSS, interaction, s

    X, y, grid = _gap_book(0.0, 0.5)
    inside = pd.DataFrame({"x": np.tile([0.1, 0.2, 0.3, 0.4], 4), "group": np.repeat([*"abcd"], 4)})
    parameters = []
    for rows, target, w in (
        (X, y, np.ones(480)),
        (pd.concat([X, inside]), np.r_[y, np.zeros(16)], np.r_[np.ones(480), np.full(16, 1e-8)]),
    ):
        family = GaussianLS()
        terms = [
            (s("x", k=8, kind="ps"), interaction(FactorSmooth("x", group="group", basis="sz", k=8)))
            for _ in range(2)
        ]
        model = SuperLSS(
            family,
            family.location(*terms[0]),
            family.scale(*terms[1]),
            weight_semantics="case",
        )
        model.fit_reml(rows, target, sample_weight=w, reml_tol=1e-8)
        parameters.append(model.predict_parameters(grid).to_numpy(dtype=float))
    np.testing.assert_allclose(parameters[0], parameters[1], rtol=1e-5)
