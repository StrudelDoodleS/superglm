"""The block Krylov solver, its REML loop and the direct route for ``superglm.all_pairs``.

``ExplicitKernel`` has the interface of ``PairKernel`` and holds ``Z`` as a dense matrix. The
reference is REML in the space of the rows: it integrates the penalised coefficients out of the
rows' covariance and never forms ``Z'QZ``, a Schur complement or a trace, so it shares no formula
with the package. ``test_reference_formulas_agree`` checks it against a third form of the same
criterion.
"""

import tracemalloc
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve, null_space
from scipy.optimize import minimize, minimize_scalar

from superglm.all_pairs import direct, iterative, krylov, named, passes, reml
from superglm.all_pairs.columns import pair_columns
from superglm.all_pairs.designs import DenseColumns
from superglm.all_pairs.kernel import PairKernel
from superglm.all_pairs.reml import Penalty, fit_pairs
from tests.all_pairs_reference import explicit_matrix


@pytest.fixture
def few_probes(monkeypatch):
    """Let a test ask for fewer probes than a user may, to force what few of them do."""
    monkeypatch.setattr(reml, "_LEAST_PROBES", 2)


class ExplicitKernel:
    """``PairKernel``'s interface over an explicit ``Z``; ``products`` counts vectors."""

    threads = 1

    def __init__(self, codes, *, weights=None, scale=None):
        codes = np.asarray(codes, dtype=np.int32)
        n, count = codes.shape
        weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        levels = codes.max(axis=0).astype(np.int64) + 1
        scale = np.triu(np.ones((count, count)), 1) if scale is None else np.triu(scale, 1)
        shares = [
            np.bincount(codes[:, c], weights, levels[c]) / weights.sum() for c in range(count)
        ]
        self.columns = SimpleNamespace(
            codes=codes,
            levels=levels,
            offsets=np.r_[0, np.cumsum(levels)].astype(np.int64),
            shares=np.concatenate(shares),
            commonest=np.array([np.argmax(share) for share in shares]),
            scale=scale,
        )
        centred = [np.eye(levels[c])[codes[:, c]] - shares[c] for c in range(count)]
        self.pairs = [(a, b) for a, b in combinations(range(count), 2) if scale[a, b] > 0]
        parts = [
            np.sqrt(scale[a, b]) * (centred[a][:, :, None] * centred[b][:, None, :]).reshape(n, -1)
            for a, b in self.pairs
        ]
        self.Z = np.column_stack(parts) if parts else np.empty((n, 0))
        self.n, self.cells = self.Z.shape
        self.products = 0

    def work(self, counted):
        """The pairs of uncommon levels that the rows flagged have; a product reads them all."""
        rare = self.columns.codes[counted] != self.columns.commonest
        entries = int(sum((rare[:, a] & rare[:, b]).sum() for a, b in self.pairs))
        return entries, entries

    def product(self, rows):
        self.products += rows.shape[1]
        return self.Z @ (self.Z.T @ np.asarray(rows, dtype=np.float64))

    def signs(self, count, seed):
        levels = self.columns.levels
        draws = [
            np.random.default_rng([seed, a, b]).integers(0, 2, (count, levels[a] * levels[b]))
            for a, b in self.pairs
        ]
        return self.Z @ (2.0 * np.hstack(draws).T - 1.0)


class ExplicitNamed:
    """``NamedDesign`` over a dense matrix, counting the passes over the rows."""

    def __init__(self, X):
        self.X = np.asarray(X, dtype=float)
        self.size = self.X.shape[1]
        self.grams = self.multiplies = self.gathers = 0

    def gram(self, weights):
        self.grams += 1
        return self.X.T @ (weights[:, None] * self.X)

    def multiply(self, coefficients):
        self.multiplies += 1
        return self.X @ coefficients

    def gather(self, rows):
        self.gathers += 1
        return self.X.T @ rows


def smooth_block(x, size=8):
    """A cosine basis with a curvature penalty; its straight-line column is unpenalised."""
    k = np.arange(1, size + 1)
    basis = np.cos(np.pi * np.outer(x, k))
    basis[:, 0] = x - x.mean()
    penalty = np.diag(np.where(k == 1, 0.0, (k / 2.0) ** 4))
    turn = np.linalg.qr(np.random.default_rng(5).normal(size=(size, size)))[0]
    return basis @ turn, turn.T @ penalty @ turn, size - 1


class Reference:
    """REML from the rows' covariance ``W^-1 + X S^+ X' + Z Z' / lam``, dense in the rows."""

    def __init__(self, X, penalties, Z, y, weights=None):
        n = len(y)
        self.keep = np.ones(n, bool) if weights is None else np.asarray(weights) > 0
        w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        self.X, self.Z, self.y, self.w = X[self.keep], Z[self.keep], y[self.keep], w[self.keep]
        self.full = X, Z
        self.penalties = penalties
        total = np.zeros((X.shape[1],) * 2)
        self.parts = []
        for penalty in penalties:
            block = np.zeros_like(total)
            block[penalty.where, penalty.where] = penalty.matrix
            self.parts.append(block)
            total += block / np.trace(block)
        free = null_space(total) if penalties else np.eye(X.shape[1])
        self.range = null_space(free.T) if free.size else np.eye(X.shape[1])
        self.fixed = self.X @ free
        self.K = self.Z @ self.Z.T
        self.nu = len(self.y) - np.linalg.matrix_rank(self.fixed)

    def _eliminate(self, log_lambdas, log_shrinkage):
        cover = np.diag(1.0 / self.w)
        if self.parts:
            S = sum(np.exp(v) * part for v, part in zip(log_lambdas, self.parts, strict=True))
            wide = self.X @ self.range
            cover += wide @ np.linalg.solve(self.range.T @ S @ self.range, wide.T)
        if np.isfinite(log_shrinkage):
            cover += self.K * np.exp(-log_shrinkage)
        factor = cho_factor(cover, lower=True)
        both = np.column_stack([self.fixed, self.y])
        cross = both.T @ cho_solve(factor, both)
        slope = np.linalg.lstsq(cross[:-1, :-1], cross[:-1, -1], rcond=None)[0]
        scale = (cross[-1, -1] - cross[:-1, -1] @ slope) / self.nu
        return factor, cross, slope, scale

    def criterion(self, log_lambdas, log_shrinkage):
        """Minus twice the log restricted likelihood, up to a constant."""
        factor, cross, _, scale = self._eliminate(log_lambdas, log_shrinkage)
        cover = 2.0 * np.log(np.diag(factor[0])).sum()
        eigen = np.linalg.eigvalsh(cross[:-1, :-1])
        fixed = np.log(eigen[eigen > 1e-10 * eigen[-1]]).sum() if len(eigen) else 0.0
        return self.nu * np.log(scale) + cover + fixed

    def fit(self, log_lambdas, log_shrinkage):
        """Fitted values on every row, the pairs' part of them, and the scale."""
        factor, _, slope, scale = self._eliminate(log_lambdas, log_shrinkage)
        dual = cho_solve(factor, self.y - self.fixed @ slope)
        noise = np.zeros(len(self.keep))
        noise[self.keep] = dual / self.w
        fitted = np.full(len(self.keep), np.nan)
        fitted[self.keep] = self.y - noise[self.keep]
        return fitted, scale

    def best(self, start, grid=None):
        """The largest restricted likelihood: every grid start is climbed, and "no pairs" is tried."""
        count = len(self.parts)
        grid = np.arange(-2.0, 13.0, 1.0) if grid is None else grid
        at = np.asarray(start, dtype=float)[:count]
        curve = [self.criterion(at, shrinkage) for shrinkage in grid]
        low = [
            k
            for k in range(1, len(grid) - 1)
            if curve[k] <= curve[k - 1] and curve[k] <= curve[k + 1]
        ]
        found = []
        for k in low:
            result = minimize(lambda v: self.criterion(v[:-1], v[-1]), np.r_[at, grid[k]], tol=1e-9)
            found.append((result.fun, result.x[:-1], result.x[-1]))
        if count:
            off = minimize(lambda v: self.criterion(v, np.inf), at, tol=1e-9)
            found.append((off.fun, off.x, np.inf))
        else:
            found.append((self.criterion([], np.inf), np.empty(0), np.inf))
        return min(found, key=lambda item: item[0])


def book(seed=0, n=400, sizes=(2, 4, 3, 5), pairs=0.35, noise=1.0, named="ridge"):
    """A made-up table with correlated columns, a near-copy, and named terms of one kind."""
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=n)
    codes = np.column_stack(
        [
            np.digitize(0.5 * shared + rng.normal(size=n), np.linspace(-1.0, 1.3, k - 1))
            for k in sizes
        ]
    )
    codes = np.column_stack(
        [codes, np.where(rng.random(n) < 0.95, codes[:, 0], (codes[:, 0] + 1) % sizes[0])]
    )
    weights = rng.gamma(2.0, 0.5, n)
    x = rng.random(n)
    factor = np.eye(sizes[1])[codes[:, 1]]
    if named == "ridge":
        X = np.column_stack([np.ones(n), factor])
        penalties = [Penalty(slice(1, 1 + sizes[1]), np.eye(sizes[1]), sizes[1])]
    elif named == "spline":
        basis, matrix, rank = smooth_block(x)
        X = np.column_stack([np.ones(n), basis, factor])
        width = 1 + basis.shape[1]
        penalties = [
            Penalty(slice(1, width), matrix, rank),
            Penalty(slice(width, width + sizes[1]), np.eye(sizes[1]), sizes[1]),
        ]
    else:
        X = np.column_stack([np.ones(n), x, factor[:, 1:]])
        penalties = []
    kernel = ExplicitKernel(codes)
    y = 2.0 + np.sin(5.0 * x) + 0.3 * codes[:, 1] + noise * rng.normal(size=n)
    y = y + kernel.Z @ rng.normal(size=kernel.cells) * pairs
    return SimpleNamespace(
        codes=codes, X=X, penalties=penalties, y=y, weights=weights, kernel=kernel
    )


def weighted_rms(gap, weights=None):
    return np.sqrt(np.mean(gap**2 if weights is None else weights * gap**2))


def test_reference_formulas_agree():
    """Row-space REML against the joint penalised Hessian, up to one constant."""
    data = book(named="spline")
    w = data.weights
    reference = Reference(data.X, data.penalties, data.kernel.Z, data.y, w)
    design = np.column_stack([data.X, data.kernel.Z])
    gaps = []
    for lambdas, shrinkage in (([1.0, 5.0], 40.0), ([30.0, 0.5], 3.0), ([0.2, 90.0], 900.0)):
        S = np.zeros((design.shape[1],) * 2)
        logs = 0.0
        for value, penalty in zip(lambdas, data.penalties, strict=True):
            S[penalty.where, penalty.where] += value * penalty.matrix
            logs += penalty.rank * np.log(value)
        pairs = np.arange(data.X.shape[1], design.shape[1])
        S[pairs, pairs] = shrinkage
        logs += len(pairs) * np.log(shrinkage)
        hessian = design.T @ (w[:, None] * design) + S
        beta = np.linalg.solve(hessian, design.T @ (w * data.y))
        loss = w @ (data.y - design @ beta) ** 2 + beta @ S @ beta
        joint = reference.nu * np.log(loss) + np.linalg.slogdet(hessian)[1] - logs
        gaps.append(joint - reference.criterion(np.log(lambdas), np.log(shrinkage)))
    np.testing.assert_allclose(gaps, gaps[0], atol=1e-7)


@pytest.mark.parametrize("route", ["direct", "krylov"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("named", ["ridge", "spline", "unpenalised"])
def test_matches_dense_reml(named, weighted, route):
    data = book(named=named)
    weights = data.weights if weighted else None
    kernel = ExplicitKernel(data.codes, weights=weights)
    reference = Reference(data.X, data.penalties, kernel.Z, data.y, weights)
    _, log_lambdas, log_shrinkage = reference.best(np.zeros(len(data.penalties)))
    assert np.isfinite(log_shrinkage)
    design = ExplicitNamed(data.X)

    # The solve alone: at the dense answer's smoothing, max_rounds=0 changes none of it.
    held = fit_pairs(
        design, data.penalties, kernel, data.y, weights=weights, route=route, tolerance=1e-7,
        start=(np.exp(log_lambdas), np.exp(log_shrinkage)), max_rounds=0,
    )  # fmt: skip
    fitted, scale = reference.fit(log_lambdas, log_shrinkage)
    assert np.abs(held.fitted - fitted).max() <= 1e-6 * np.std(data.y)
    assert held.scale == pytest.approx(scale, rel=1e-6)
    assert held.route == route and held.rounds == 0

    probes = 60
    free = fit_pairs(
        design, data.penalties, kernel, data.y, weights=weights, route=route, tolerance=1e-4,
        probes=probes,
    )  # fmt: skip
    assert free.converged
    gap = np.log(free.shrinkage) - log_shrinkage
    if route == "direct":
        assert free.log_shrinkage_error == 0.0
        assert abs(gap) < 1e-3
        np.testing.assert_allclose(np.log(free.lambdas), log_lambdas, atol=1e-3)
    else:
        assert 0.0 < free.log_shrinkage_error < 0.5
        assert abs(gap) < 4.0 * free.log_shrinkage_error
        np.testing.assert_allclose(np.log(free.lambdas), log_lambdas, atol=0.05)


def intercept(n):
    return ExplicitNamed(np.ones((n, 1)))


def rare_pair_book(signal, n=4096):
    """One balanced yes/no pair and two pairs with a rare level, orthogonal to each other.

    The response carries ``signal`` in one rare pair and noise outside every pair. Returns the
    codes, the response and the criterion in closed form, which orthogonal pairs allow.
    """
    i = np.arange(n)
    codes = np.column_stack([i % 2, (i // 2) % 2, i < 8]).astype(int)
    a, b, c = codes.T
    wanted = (a - 0.5) * (c - c.mean())
    noise = (2 * a - 1) * (2 * b - 1) * (c - c.mean())
    y = np.sqrt(signal) * wanted / np.linalg.norm(wanted)
    y = y + np.sqrt(n - 4) * noise / np.linalg.norm(noise)
    parts = [a - 0.5, b - 0.5, c - c.mean()]
    pairs = np.column_stack([parts[p] * parts[q] for p, q in combinations(range(3), 2)])
    norms = np.linalg.norm(pairs, axis=0)
    eigen, load = 4.0 * norms**2, (pairs / norms).T @ y  # a yes/no pair's |cells|^2 is 4 (a b)^2

    def criterion(log_shrinkage):
        shrinkage = np.exp(log_shrinkage)
        loss = y @ y - np.sum(load**2 * eigen / (eigen + shrinkage))
        return (n - 1) * np.log(loss) + np.sum(np.log1p(eigen / shrinkage))

    return codes, y, criterion


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_chooses_the_maximum_not_the_nearest_root(route):
    """The score has two roots: the maximum, and a minimum that is nearer to the start."""
    codes, y, criterion = rare_pair_book(18.0)
    grid = np.linspace(-2.0, 8.0, 2001)
    curve = np.array([criterion(value) for value in grid])
    turns = np.sign(np.diff(curve))
    (top,), (trap,) = (np.flatnonzero(np.diff(turns) * side > 0) for side in (1, -1))
    assert grid[trap] - grid[top] > 4.0 and curve[top] < criterion(50.0) - 4.0

    beside = np.exp(grid[trap] + 0.5)  # uphill from here lies "no pairs"
    fit = fit_pairs(
        intercept(len(y)), [], ExplicitKernel(codes), y, route=route, start=([], beside), probes=200
    )
    best = minimize_scalar(criterion, bracket=grid[[top - 50, top, top + 50]], tol=1e-9).x
    gap = abs(np.log(fit.shrinkage) - best)
    assert gap <= max(4.0 * fit.log_shrinkage_error, 1e-5)


@pytest.mark.parametrize("route", ["direct", "krylov"])
@pytest.mark.parametrize("signal", [0.0, 10.0])
def test_switches_off_when_reml_wants_no_pairs(route, signal):
    """The score has no root for ``signal`` 0; for 10 it has a maximum lower than "no pairs"."""
    codes, y, criterion = rare_pair_book(signal)
    curve = np.array([criterion(value) for value in np.linspace(-6.0, 12.0, 500)])
    assert (np.diff(np.sign(np.diff(curve))) > 0).any() == (signal > 0)
    assert criterion(50.0) < curve.min()

    fit = fit_pairs(
        intercept(len(y)), [], ExplicitKernel(codes), y, route=route, start=([], 4.4), probes=200
    )
    assert fit.converged and fit.route == route
    assert fit.shrinkage == np.inf and fit.pairs_edf == 0.0
    assert not fit.pair_rows.any()
    np.testing.assert_allclose(fit.fitted, y.mean(), atol=1e-12)
    assert fit.scale == pytest.approx(np.var(y, ddof=1), rel=1e-12)


class ChosenSigns(ExplicitKernel):
    """A kernel whose probes are given, to force a rank loss in the first block."""

    chosen: np.ndarray

    def signs(self, count, seed):
        return self.Z @ np.tile(self.chosen[:, None], (1, count))


def test_residual_counts_dropped_directions(few_probes):
    """The response equals a probe to six digits, so the first block has one direction, not three."""
    codes = (np.arange(1024)[:, None] >> np.arange(3)) & 1
    kernel = ChosenSigns(codes)
    kernel.chosen = np.ones(kernel.cells)
    kernel.chosen[:4] = [1.0, -1.0, -1.0, 1.0]
    y = kernel.Z @ kernel.chosen + 1e-6 * kernel.Z[:, 4]
    shrinkage = 1.0
    reference = Reference(np.ones((len(y), 1)), [], kernel.Z, y)
    exact, _ = reference.fit([], np.log(shrinkage))
    fit = fit_pairs(
        intercept(len(y)), [], kernel, y, route="krylov", probes=2, tolerance=1e-6,
        start=([], shrinkage), max_rounds=0,
    )  # fmt: skip
    gap = weighted_rms(fit.fitted - exact)
    assert fit.converged
    assert gap <= fit.solve_error + 1e-13
    assert gap <= 1e-8  # the direction worth 1e-6 of the response is not lost


@pytest.mark.parametrize("tolerance", [0.3, 0.03, 1e-3])
@pytest.mark.parametrize("weighted", [False, True])
def test_solve_error_bounds_the_distance_from_the_converged_fit(few_probes, tolerance, weighted):
    data = book(seed=3, n=600, sizes=(4, 6, 5, 7, 3), named="spline")
    weights = data.weights if weighted else None
    kernel = ExplicitKernel(data.codes, weights=weights)
    reference = Reference(data.X, data.penalties, kernel.Z, data.y, weights)
    lambdas, shrinkage = np.array([2.0, 7.0]), 0.5
    exact, scale = reference.fit(np.log(lambdas), np.log(shrinkage))
    fit = fit_pairs(
        ExplicitNamed(data.X), data.penalties, kernel, data.y, weights=weights, route="krylov",
        start=(lambdas, shrinkage), max_rounds=0, tolerance=tolerance, probes=4,
    )  # fmt: skip
    gap = weighted_rms(fit.fitted - exact, weights)
    typical = np.sqrt(scale * (fit.pairs_edf + fit.named_edf.sum() + 2) / len(data.y))
    assert fit.converged
    assert gap <= fit.solve_error * (1 + 1e-9) <= 1.05 * tolerance * typical


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_zero_start_block_is_named_only(route):
    """Nothing of the pairs is left: columns of one level, or named terms that hold every pair."""
    rng = np.random.default_rng(2)
    n = 300
    codes = rng.integers(0, 3, (n, 2))
    y = rng.normal(size=n)
    constant = ExplicitKernel(np.column_stack([codes[:, 0], np.zeros((n, 2), int)]))
    assert not constant.Z.any()
    cell = np.eye(9)[3 * codes[:, 0] + codes[:, 1]]
    for X, kernel in ((np.ones((n, 1)), constant), (cell, ExplicitKernel(codes))):
        fit = fit_pairs(ExplicitNamed(X), [], kernel, y, route=route)
        assert fit.route == "named only" and fit.shrinkage == np.inf and fit.converged
        np.testing.assert_allclose(fit.fitted, X @ np.linalg.lstsq(X, y)[0], atol=1e-12)


@pytest.mark.parametrize("kind", ["one column", "every pair left out"])
def test_no_pairs_left_is_named_only(kind):
    data = book(named="spline")
    codes = data.codes[:, :1] if kind == "one column" else data.codes
    kernel = ExplicitKernel(codes, scale=np.zeros((codes.shape[1],) * 2))
    assert kernel.cells == 0
    fit = fit_pairs(ExplicitNamed(data.X), data.penalties, kernel, data.y, tolerance=1e-4)
    reference = Reference(data.X, data.penalties, np.empty((len(data.y), 0)), data.y)
    off = minimize(lambda v: reference.criterion(v, np.inf), np.zeros(2), tol=1e-9)
    assert fit.route == "named only" and fit.shrinkage == np.inf and fit.products == 0
    np.testing.assert_allclose(np.log(fit.lambdas), off.x, atol=1e-3)
    np.testing.assert_allclose(fit.fitted, reference.fit(off.x, np.inf)[0], atol=1e-4)
    np.testing.assert_allclose(data.X @ fit.coefficients, fit.fitted, atol=1e-10)


@pytest.mark.parametrize("penalised", [False, True])
def test_response_fitted_exactly_finishes(penalised):
    data = book(named="spline")
    y = 1e3 + data.X @ np.arange(1.0, 1.0 + data.X.shape[1])
    penalties = data.penalties if penalised else []
    with pytest.warns(RuntimeWarning, match="fit the response exactly"):
        fit = fit_pairs(ExplicitNamed(data.X), penalties, data.kernel, y)
    assert np.isnan(fit.scale) and fit.shrinkage == np.inf and fit.route == "named only"
    np.testing.assert_allclose(fit.fitted, y, atol=1e-5)


def test_an_exact_fit_keeps_the_smoothing_it_was_given():
    data = book(named="spline")
    with pytest.warns(RuntimeWarning, match="fit the response exactly"):
        fit = fit_pairs(
            ExplicitNamed(data.X), data.penalties, data.kernel, np.full(len(data.y), 7.0),
            start=([2.0, 3.0], 5.0), max_rounds=0,
        )  # fmt: skip
    np.testing.assert_allclose(fit.lambdas, [2.0, 3.0], rtol=1e-15)
    np.testing.assert_allclose(fit.fitted, 7.0, rtol=1e-14)


@pytest.mark.parametrize("route", ["direct", "krylov"])
@pytest.mark.parametrize("level", [1e7, 1e10])
def test_a_large_average_changes_the_fitted_values_by_itself_alone(route, level):
    """Noise of one around 1e10 is no exact fit: what rounding leaves of the response is 1e-6."""
    data = book(seed=16, named="spline")
    named, settings = ExplicitNamed(data.X), {"route": route, "tolerance": 1e-3}
    plain = fit_pairs(named, data.penalties, data.kernel, data.y, **settings)
    moved = fit_pairs(named, data.penalties, data.kernel, data.y + level, **settings)
    rounding = 1e-14 * level
    assert moved.route == route and np.isfinite(moved.shrinkage)
    assert moved.scale == pytest.approx(plain.scale, rel=max(rounding, 1e-7))
    np.testing.assert_allclose(moved.fitted - level, plain.fitted, atol=max(rounding, 1e-6))


@pytest.mark.parametrize("held", [False, True])
def test_a_ridge_with_a_coefficient_a_row_is_smoothed_as_usual(held):
    """It could fit any response. With rows of two sizes REML has a closed form.

    A row of size ``t`` has variance ``scale (1 + t / lambda)``: 2 and 5 for sizes 1 and 4 when
    both are one, which are the two groups' mean squares here.
    """
    sizes = np.repeat([1.0, 4.0], 16)
    y = np.sqrt(1.0 + sizes) * np.tile([1.0, -1.0], 16)
    settings = {"start": ([1.0], np.inf), "max_rounds": 0} if held else {"tolerance": 1e-5}
    fit = fit_pairs(
        ExplicitNamed(np.diag(np.sqrt(sizes))), [Penalty(slice(0, 32), np.ones(32), 32)],
        ExplicitKernel(np.zeros((32, 1), int)), y, **settings,
    )  # fmt: skip
    assert fit.converged
    assert fit.lambdas[0] == pytest.approx(1.0, rel=1e-3)
    assert fit.scale == pytest.approx(1.0, rel=1e-3)
    assert fit.named_edf[0] == pytest.approx(16 * (1 / 2 + 4 / 5), rel=1e-3)
    np.testing.assert_allclose(fit.fitted, y * sizes / (1.0 + sizes), atol=1e-3)


def test_a_ridge_wider_than_the_table_matches_dense_reml():
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(150), rng.normal(size=(150, 200))])
    y = 1.0 + X[:, 1:] @ rng.normal(size=200) * 0.1 + rng.normal(size=150)
    penalties = [Penalty(slice(1, 201), np.ones(200), 200)]
    kernel = ExplicitKernel(np.zeros((150, 1), int))
    fit = fit_pairs(ExplicitNamed(X), penalties, kernel, y, tolerance=1e-4)
    reference = Reference(X, [Penalty(slice(1, 201), np.eye(200), 200)], np.empty((150, 0)), y)
    best = minimize(lambda v: reference.criterion(v, np.inf), np.array([4.0]), tol=1e-9).x
    fitted, scale = reference.fit(best, np.inf)
    assert fit.converged and 1.0 < np.exp(best[0]) < 1e4
    assert fit.lambdas[0] == pytest.approx(np.exp(best[0]), rel=1e-2)
    assert fit.scale == pytest.approx(scale, rel=1e-2)
    np.testing.assert_allclose(fit.fitted, fitted, atol=1e-2)


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_an_identifier_column_keeps_the_smoothing_it_was_given(route):
    """An own effect for every row beside the pairs, at a fixed smoothing and shrinkage."""
    data = book(seed=17, n=300)
    X = np.column_stack([np.ones(300), np.eye(300)])
    penalties = [Penalty(slice(1, 301), np.ones(300), 300)]
    reference = Reference(X, [Penalty(slice(1, 301), np.eye(300), 300)], data.kernel.Z, data.y)
    fitted, scale = reference.fit(np.log([2.0]), np.log(6.0))
    fit = fit_pairs(
        ExplicitNamed(X), penalties, data.kernel, data.y, route=route, start=([2.0], 6.0),
        max_rounds=0, tolerance=1e-7,
    )  # fmt: skip
    assert fit.scale == pytest.approx(scale, rel=1e-8)
    np.testing.assert_allclose(fit.fitted, fitted, atol=1e-6)


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_same_answer_twice_and_after_shuffling_rows(route):
    data = book(seed=4, n=600, named="spline")
    named, w = ExplicitNamed(data.X), data.weights
    kernel = ExplicitKernel(data.codes, weights=w)
    once, again = (
        fit_pairs(named, data.penalties, kernel, data.y, weights=w, route=route) for _ in range(2)
    )
    for name in ("coefficients", "lambdas", "fitted", "pair_rows"):
        assert np.array_equal(getattr(once, name), getattr(again, name))
    assert once.shrinkage == again.shrinkage

    order = np.random.default_rng(0).permutation(len(w))
    moved = fit_pairs(
        ExplicitNamed(data.X[order]), data.penalties,
        ExplicitKernel(data.codes[order], weights=w[order]), data.y[order], weights=w[order],
        route=route,
    )  # fmt: skip
    assert moved.products == once.products
    assert moved.shrinkage == pytest.approx(once.shrinkage, rel=1e-6)
    np.testing.assert_allclose(moved.fitted, once.fitted[order], atol=1e-6)


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_zero_weight_rows_count_as_left_out(route):
    data = book(seed=5, n=500, named="spline")
    w = data.weights * (np.arange(500) % 5 > 0)
    y = np.where(w > 0, data.y, np.nan)
    keep = w > 0
    whole = fit_pairs(
        ExplicitNamed(data.X), data.penalties, ExplicitKernel(data.codes, weights=w), y,
        weights=w, route=route,
    )  # fmt: skip
    part = fit_pairs(
        ExplicitNamed(data.X[keep]), data.penalties,
        ExplicitKernel(data.codes[keep], weights=w[keep]), y[keep], weights=w[keep], route=route,
    )  # fmt: skip
    assert whole.shrinkage == pytest.approx(part.shrinkage, rel=1e-6)
    assert whole.scale == pytest.approx(part.scale, rel=1e-8)
    np.testing.assert_allclose(whole.fitted[keep], part.fitted, atol=1e-6)
    assert np.all(np.isfinite(whole.fitted))


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_named_terms_with_aliased_columns_and_shared_penalties(route):
    """An intercept beside every indicator, and two penalties on the same columns."""
    data = book(seed=6, named="spline")
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(len(data.y), 6))
    first, second = (np.diag(d) for d in ([1.0, 2.0, 3.0, 0, 0, 0], [0, 0, 1.0, 1.0, 2.0, 0]))
    X = np.column_stack([np.ones(len(data.y)), np.eye(4)[data.codes[:, 1]], basis])
    y = data.y + basis @ [0.05, 0.1, 0.0, 0.4, 0.3, 0.5]
    penalties = [Penalty(slice(5, 11), first, 3), Penalty(slice(5, 11), second, 3)]
    reference = Reference(X, penalties, data.kernel.Z, y)
    assert reference.nu == len(y) - 5  # five unpenalised columns with rank four, and one more
    lambdas, shrinkage = np.array([30.0, 4.0]), 6.0
    fit = fit_pairs(
        ExplicitNamed(X), penalties, data.kernel, y, route=route, tolerance=1e-7,
        start=(lambdas, shrinkage), max_rounds=0,
    )  # fmt: skip
    fitted, scale = reference.fit(np.log(lambdas), np.log(shrinkage))
    np.testing.assert_allclose(fit.fitted, fitted, atol=1e-6)
    assert fit.scale == pytest.approx(scale, rel=1e-7)

    free = fit_pairs(
        ExplicitNamed(X), penalties, data.kernel, y, route=route, tolerance=1e-4, probes=60
    )
    value, log_lambdas, log_shrinkage = reference.best(np.log(lambdas), np.arange(-1.0, 6.0))
    reached = reference.criterion(np.log(free.lambdas), np.log(free.shrinkage))
    assert reached - value < (1e-5 if route == "direct" else 0.1)


def strong_book():
    """Strong pairs, so the shrinkage is small and the solve takes many blocks."""
    return book(seed=8, n=800, sizes=(6, 7, 8, 5, 6), pairs=2.0, named="spline")


def test_a_full_space_is_compressed_without_losing_the_answer(few_probes, monkeypatch):
    data = strong_book()
    settings = {"route": "krylov", "probes": 4, "tolerance": 1e-3}
    settings |= {"start": ([1.0, 5.0], 0.3), "max_rounds": 0}
    roomy = fit_pairs(ExplicitNamed(data.X), data.penalties, data.kernel, data.y, **settings)
    sizes = []
    compress = iterative.PairSpace.compress

    blocks = []
    gains = iterative.PairSpace.gains

    def watched(space, keep):
        sizes.append(space.size)
        blocks.append([])
        return compress(space, keep)

    def counted(space, *args):
        found = gains(space, *args)
        if blocks:
            blocks[-1].append(len(found))
        return found

    monkeypatch.setattr(iterative.PairSpace, "compress", watched)
    monkeypatch.setattr(iterative.PairSpace, "gains", counted)
    monkeypatch.setattr(iterative, "_BLOCKS", 10)
    tight = fit_pairs(ExplicitNamed(data.X), data.penalties, data.kernel, data.y, **settings)
    assert sizes and max(sizes) <= 50 < roomy.products
    assert all(counts[:1] in ([], [1]) for counts in blocks)  # the kept space is not a block
    assert tight.converged and roomy.converged
    assert weighted_rms(tight.fitted - roomy.fitted) <= tight.solve_error + roomy.solve_error
    assert tight.pairs_edf == pytest.approx(roomy.pairs_edf, rel=0.02)


def test_a_solve_stopped_by_its_limit_says_so(few_probes, monkeypatch):
    """The bound still holds for the fit it returns."""
    data = strong_book()
    monkeypatch.setattr(iterative, "_MOST_BLOCKS", 2)
    monkeypatch.setattr(iterative, "_MOST_CORRECTIONS", 0)
    fit = fit_pairs(
        ExplicitNamed(data.X), data.penalties, data.kernel, data.y, route="krylov", probes=2
    )
    reference = Reference(data.X, data.penalties, data.kernel.Z, data.y)
    exact, _ = reference.fit(np.log(fit.lambdas), np.log(fit.shrinkage))
    assert not fit.converged
    assert 0.0 < weighted_rms(fit.fitted - exact) <= fit.solve_error


def test_new_smoothing_costs_no_new_solve():
    """Named smoothing 1,000 times off at the start adds a few products, not a solve a round."""
    data = book(seed=9, n=1500, sizes=(4, 5, 6, 5, 4), pairs=0.1, named="spline")
    named = ExplicitNamed(data.X)
    settings = {"route": "krylov", "tolerance": 1e-3}
    settled = fit_pairs(named, data.penalties, data.kernel, data.y, **settings)
    start = settled.lambdas, settled.shrinkage
    held = fit_pairs(
        named, data.penalties, data.kernel, data.y, start=start, max_rounds=0, **settings
    )
    named.grams = 0
    far = fit_pairs(
        named, data.penalties, data.kernel, data.y, **settings,
        start=(settled.lambdas * [1e3, 1e-3], settled.shrinkage * 1e3),
    )  # fmt: skip
    np.testing.assert_allclose(np.log(far.lambdas), np.log(settled.lambdas), atol=1e-2)
    assert far.products <= held.products + 2 * 16
    assert named.grams == 1


def test_auto_takes_the_cheaper_route():
    """Few coordinates go to the exact route; many over few rows go to the iterative one."""
    data = book(seed=10)
    few = fit_pairs(ExplicitNamed(data.X), data.penalties, data.kernel, data.y)
    assert few.route == "direct" and few.log_shrinkage_error == 0.0

    rng = np.random.default_rng(10)
    codes = rng.integers(0, 50, (400, 2))
    codes = np.column_stack([np.unique(c, return_inverse=True)[1] for c in codes.T])
    kernel = ExplicitKernel(codes)
    many = fit_pairs(intercept(400), [], kernel, rng.normal(size=400) + 5.0 * kernel.Z[:, 7])
    assert many.route == "krylov" and many.products > 0


@pytest.mark.parametrize("kind", ["two columns", "ten columns"])
def test_rows_without_weight_do_not_change_the_route(kind):
    """24,000 of them beside 400 or 2,000 that count: the same predicted work and the same answer."""
    rng = np.random.default_rng(2)
    if kind == "two columns":
        codes, levels = rng.integers(0, 35, (400, 2)), [35, 35]
    else:
        driver = rng.normal(size=(2000, 1))
        codes = np.digitize(driver + rng.normal(size=(2000, 10)), [-1.0, 0.5, 1.5])
        codes, levels = np.where(codes > 1, codes, 0), [4] * 10
    rows = len(codes)
    y = rng.normal(size=rows) + 1.5 * rng.normal(size=(35, 35))[codes[:, 0], codes[:, 1]]
    more = np.vstack([codes, rng.permuted(codes[rng.integers(0, rows, 24_000)], axis=1)])
    weights = np.r_[np.ones(rows), np.zeros(24_000)]
    small = PairKernel(pair_columns(codes, levels))
    large = PairKernel(pair_columns(more, levels, weights=weights))
    design = DenseColumns(np.ones((rows, 1))), DenseColumns(np.ones((len(more), 1)))
    plain = fit_pairs(design[0], [], small, y)
    padded = fit_pairs(design[1], [], large, np.r_[y, np.zeros(24_000)], weights=weights)
    assert padded.route == plain.route
    assert padded.shrinkage == pytest.approx(plain.shrinkage, rel=1e-6)
    np.testing.assert_allclose(padded.fitted[:rows], plain.fitted, atol=1e-6)
    assert (
        large.work(weights > 0) == small.work(np.ones(rows, bool)) == (small.entries, small.visited)
    )


def test_columns_in_no_pair_cost_the_exact_route_nothing():
    """A constant column said to have 3,000 levels, and one of 3,000 levels left out of every pair."""
    rng = np.random.default_rng(3)
    codes = np.column_stack(
        [rng.integers(0, 3, 6000), np.zeros(6000, int), rng.integers(0, 4, 6000)]
    )
    codes = np.column_stack([codes, np.arange(6000) // 2])
    scale = np.ones((4, 4))
    scale[:, 3] = 0.0
    y = rng.normal(size=6000) + rng.normal(size=(3, 4))[codes[:, 0], codes[:, 2]]
    design = DenseColumns(np.ones((6000, 1)))
    plain = fit_pairs(design, [], PairKernel(pair_columns(codes[:, [0, 2]], [3, 4])), y)
    kernel = PairKernel(pair_columns(codes, [3, 3000, 4, 3000], scale=scale))
    tracemalloc.start()
    try:
        fit = fit_pairs(design, [], kernel, y)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert fit.route == plain.route == "direct" and peak < 20e6
    assert fit.shrinkage == pytest.approx(plain.shrinkage, rel=1e-9)
    np.testing.assert_allclose(fit.fitted, plain.fitted, atol=1e-10)


def dense_error_bound(data, fit, weights, fixed):
    """The bound on the distance from the converged fit, from a fit's own numbers and dense columns.

    ``|r| / (2 sqrt(n lam))`` with ``r = Z'W(y - fitted) - lam u``, the residual of the pairs'
    equations once the named coefficients are exact for these pairs, and ``fixed`` the penalty.
    """
    X, Z = data.X, data.kernel.Z
    pairs = Z.T @ fit.pair_rows
    right = X.T @ (weights * (data.y - Z @ pairs))
    named = np.linalg.solve(X.T @ (weights[:, None] * X) + fixed, right)
    residual = Z.T @ (weights * (data.y - X @ named - Z @ pairs)) - fit.shrinkage * pairs
    return np.linalg.norm(residual) / (2.0 * np.sqrt(len(weights) * fit.shrinkage))


@pytest.mark.parametrize("off", [0.0, 1e-3])
def test_the_exact_routes_error_is_measured(monkeypatch, off):
    """Coefficients put wrong by one part in a thousand, or by none, are found out by the kernel."""
    data = book(seed=21)
    weights = data.weights
    data.kernel = ExplicitKernel(data.codes, weights=weights)
    at = direct.DirectProfile.at

    def shifted(profile, shrinkage):
        point = at(profile, shrinkage)
        return replace(point, pairs=point.pairs * (1.0 + off))

    monkeypatch.setattr(direct.DirectProfile, "at", shifted)
    fit = fit_pairs(
        ExplicitNamed(data.X), data.penalties, data.kernel, data.y, weights=weights,
        route="direct", start=([3.0], 4.0), max_rounds=0, tolerance=1e-5,
    )  # fmt: skip
    reference = Reference(data.X, data.penalties, data.kernel.Z, data.y, weights)
    exact, _ = reference.fit(np.log([3.0]), np.log(4.0))
    gap = weighted_rms(fit.fitted - exact, weights)
    assert gap <= fit.solve_error + 1e-12
    if off:
        bound = dense_error_bound(data, fit, weights, np.diag([0.0, 3.0, 3.0, 3.0, 3.0]))
        assert gap > 1e-5 and fit.solve_error == pytest.approx(bound, rel=1e-6)
    assert fit.solve_error < (1e-2 if off else 1e-11)
    assert fit.converged == (off == 0.0) and fit.products == 1


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_codes_not_seen_before_add_nothing_to_their_columns_pairs(route):
    """The kernel's own unseen level, -1, on a tenth of the rows; the reference is explicit columns."""
    data = book(seed=23, n=500, named="spline")
    rng = np.random.default_rng(23)
    codes = np.where(rng.random(data.codes.shape) < 0.1, -1, data.codes)
    columns = pair_columns(codes, data.codes.max(axis=0) + 1, weights=data.weights)
    lambdas, shrinkage = np.array([2.0, 5.0]), 3.0
    reference = Reference(data.X, data.penalties, explicit_matrix(columns), data.y, data.weights)
    exact, scale = reference.fit(np.log(lambdas), np.log(shrinkage))
    fit = fit_pairs(
        ExplicitNamed(data.X), data.penalties, PairKernel(columns), data.y, weights=data.weights,
        route=route, tolerance=1e-7, start=(lambdas, shrinkage), max_rounds=0,
    )  # fmt: skip
    assert fit.converged and fit.scale == pytest.approx(scale, rel=1e-7)
    np.testing.assert_allclose(fit.fitted, exact, atol=1e-6)


def test_the_exact_routes_information_matches_the_joint_normal_equations():
    """``F'H^-1 F`` from the whole penalised Hessian ``H``, pairs and named terms together."""
    data = book(seed=24, named="spline")
    lambdas, shrinkage = np.array([2.0, 5.0]), 3.0
    regression = reml._prepare(
        ExplicitNamed(data.X), data.penalties, data.y, np.ones(len(data.y)), passes.Threads(1)
    )
    pairs = direct.DirectPairs(
        data.kernel.columns, regression.named, regression.weights, regression.response
    )
    profile = direct.DirectProfile(pairs, regression.smoothing, lambdas, regression.freedom)
    joint = np.column_stack([data.X, data.kernel.Z])
    parts = np.zeros((3, *(joint.shape[1],) * 2))
    for part, value, penalty in zip(parts, lambdas, data.penalties):
        part[penalty.where, penalty.where] = value * penalty.matrix
    parts[2][np.diag_indices(len(parts[2]))] = shrinkage * (np.arange(joint.shape[1]) >= 13)
    hessian = joint.T @ joint + parts.sum(axis=0)
    gradients = parts @ np.linalg.solve(hessian, joint.T @ regression.response)
    expected = gradients @ np.linalg.solve(hessian, gradients.T)
    assert np.abs(expected[2, :2]).min() > 0.01 * np.diag(expected).min()
    np.testing.assert_allclose(profile.at(shrinkage).coupling, expected, rtol=1e-8)


def test_direct_route_equals_krylov():
    """At the same smoothing and shrinkage every number agrees, the traces to the probes' error."""
    data = book(seed=11, n=900, sizes=(4, 6, 5), named="spline")
    w = data.weights
    kernel = ExplicitKernel(data.codes, weights=w, scale=np.linspace(0.5, 2.0, 16).reshape(4, 4))
    start = np.array([3.0, 8.0]), 12.0
    one, two = (
        fit_pairs(
            ExplicitNamed(data.X), data.penalties, kernel, data.y, weights=w, route=route,
            start=start, max_rounds=0, tolerance=1e-7, probes=200,
        )
        for route in ("direct", "krylov")
    )  # fmt: skip
    np.testing.assert_allclose(two.coefficients, one.coefficients, atol=1e-6)
    np.testing.assert_allclose(two.fitted, one.fitted, atol=1e-6)
    assert two.scale == pytest.approx(one.scale, rel=1e-8)
    assert two.pairs_edf == pytest.approx(one.pairs_edf, rel=0.05)
    np.testing.assert_allclose(two.named_edf, one.named_edf, rtol=0.01)
    u = kernel.Z.T @ one.pair_rows
    np.testing.assert_allclose(kernel.Z.T @ two.pair_rows, u, atol=1e-5 * np.abs(u).max())
    fitted = data.X @ one.coefficients + kernel.Z @ u
    np.testing.assert_allclose(one.fitted, fitted, atol=1e-10)


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_awkward_columns_change_nothing_else(route):
    """A constant column, a level with one row, an exact copy left out and an empty cell."""
    data = book(seed=12, n=500, sizes=(3, 4, 5), named="spline")
    first = data.codes[:, 0]
    lone = np.zeros(500, int)
    lone[17] = 1
    codes = np.column_stack([data.codes, np.zeros(500, int), lone, 2 - first])
    scale = np.ones((7, 7))
    scale[0, 6] = 0.0  # the copy of the first column, relabelled
    kernel = ExplicitKernel(codes, scale=scale)
    assert (0, 6) not in kernel.pairs and (4, 5) in kernel.pairs
    lambdas, shrinkage = np.array([2.0, 5.0]), 9.0
    reference = Reference(data.X, data.penalties, kernel.Z, data.y)
    exact, _ = reference.fit(np.log(lambdas), np.log(shrinkage))
    fit = fit_pairs(
        ExplicitNamed(data.X), data.penalties, kernel, data.y, route=route, tolerance=1e-7,
        start=(lambdas, shrinkage), max_rounds=0,
    )  # fmt: skip
    np.testing.assert_allclose(fit.fitted, exact, atol=1e-6)


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_units_of_the_response_and_the_weights_change_no_digit(route):
    data = book(seed=13, n=400, named="spline")
    kernel = ExplicitKernel(data.codes, weights=data.weights)
    named = ExplicitNamed(data.X)
    unit, weight = 2.0**90, 2.0**-130
    plain = fit_pairs(named, data.penalties, kernel, data.y, weights=data.weights, route=route)
    moved = fit_pairs(
        named, data.penalties, kernel, unit * data.y, weights=weight * data.weights, route=route
    )
    assert np.array_equal(moved.fitted, unit * plain.fitted)
    assert np.array_equal(moved.lambdas, weight * plain.lambdas)
    assert moved.shrinkage == weight * plain.shrinkage
    assert moved.scale == unit**2 * weight * plain.scale
    assert moved.converged and plain.converged


@pytest.mark.parametrize(
    "change, message",
    [
        ({"route": "fast"}, "route"),
        ({"weights": np.r_[-1.0, np.ones(399)]}, "weights"),
        ({"weights": np.zeros(400)}, "weights"),
        ({"weights": np.ones(399)}, "one value for each row"),
        ({"probes": 7, "route": "krylov"}, "probes"),
        ({"tolerance": 0.0}, "tolerance"),
        ({"tolerance": np.nan}, "tolerance"),
        ({"max_rounds": -1, "start": ([1.0], 5.0)}, "max_rounds"),
        ({"max_rounds": 0}, "max_rounds"),
        ({"start": ([1.0, 1.0], 5.0)}, "start"),
        ({"start": ([0.0], 5.0)}, "start"),
        ({"start": ([np.inf], 5.0)}, "start"),
        ({"start": ([np.nan], 5.0)}, "start"),
        ({"start": ([1.0], 0.0)}, "start"),
        ({"start": ([1.0], -5.0)}, "start"),
        ({"start": ([1.0], np.nan)}, "start"),
    ],
)
def test_bad_input_is_named(change, message):
    data = book()
    with pytest.raises(ValueError, match=message):
        fit_pairs(ExplicitNamed(data.X), data.penalties, data.kernel, data.y, **change)
    y = data.y.copy()
    y[3] = np.nan
    with pytest.raises(ValueError, match="response"):
        fit_pairs(ExplicitNamed(data.X), data.penalties, data.kernel, y)


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_smoothing_comes_back_from_infinity(route):
    """Alone the factor wants infinite smoothing; beside the pairs it does not.

    On the way back its first steps change no fitted value.
    """
    rng = np.random.default_rng(1)
    n = 600
    codes = np.column_stack([rng.integers(0, 4, n), rng.integers(0, 5, n), rng.integers(0, 3, n)])
    kernel = ExplicitKernel(codes)
    factor = np.eye(4)[codes[:, 0]]
    X = np.column_stack([np.ones(n), factor])
    penalties = [Penalty(slice(1, 5), np.eye(4), 4)]
    noise = rng.normal(size=n)
    y = 3.0 * kernel.Z @ rng.normal(size=kernel.cells)
    # The factor's effect is hidden by the pairs' own share of it.
    y -= factor @ np.linalg.lstsq(factor, y + noise)[0]
    y += noise + factor @ [0.08, -0.08, 0.08, -0.08]
    reference = Reference(X, penalties, kernel.Z, y)
    alone = minimize(lambda v: reference.criterion(v, np.inf), np.zeros(1), tol=1e-9)
    beside = reference.best([3.0], np.arange(-3.0, 3.0))
    fit = fit_pairs(
        ExplicitNamed(X), penalties, kernel, y, route=route, probes=60, tolerance=1e-3,
        start=(np.exp([18.0]), 1.0),
    )  # fmt: skip
    assert alone.x[0] > 10.0 and np.isfinite(beside[2])
    np.testing.assert_allclose(np.log(fit.lambdas), beside[1], atol=0.1)


@pytest.mark.parametrize("route", ["direct", "krylov"])
@pytest.mark.parametrize("far", [1e-30, 1e30])
def test_a_start_beyond_the_smoothing_range_reaches_the_same_answer(route, far):
    data = book(seed=18)
    named, settings = ExplicitNamed(data.X), {"route": route, "tolerance": 1e-3}
    plain = fit_pairs(named, data.penalties, data.kernel, data.y, **settings)
    moved = fit_pairs(
        named, data.penalties, data.kernel, data.y, start=([far], plain.shrinkage), **settings
    )
    assert moved.converged and 0.1 < plain.named_edf[0] < 3.0
    np.testing.assert_allclose(np.log(moved.lambdas), np.log(plain.lambdas), atol=0.02)
    np.testing.assert_allclose(moved.fitted, plain.fitted, atol=1e-3)


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_a_penalised_column_with_nothing_of_its_own_changes_nothing(value):
    """A level nobody has, and one that everybody has beside an intercept: no effective coefficient."""
    data = book(seed=19, n=1024)
    plain = fit_pairs(ExplicitNamed(data.X), data.penalties, data.kernel, data.y, route="krylov")
    wide = np.column_stack([data.X, np.full(len(data.y), value)])
    penalties = [*data.penalties, Penalty(slice(5, 6), np.ones(1), 1)]
    fit = fit_pairs(ExplicitNamed(wide), penalties, data.kernel, data.y, route="krylov")
    assert fit.converged and fit.shrinkage == pytest.approx(plain.shrinkage, rel=1e-3)
    assert fit.named_edf[0] == pytest.approx(plain.named_edf[0], rel=1e-3)
    assert abs(fit.named_edf[1]) < 1e-9
    np.testing.assert_allclose(fit.fitted, plain.fitted, atol=1e-4)


def test_a_space_with_nothing_left_to_add_stays_as_it_is():
    data = book(seed=20)
    regression = reml._prepare(
        ExplicitNamed(data.X), data.penalties, data.y, np.ones(len(data.y)), passes.Threads(1)
    )
    search = iterative._Search(regression, data.kernel, regression.smoothing.unit, 5.0, 8, 0)
    search.grow(None, np.full(9, np.inf))
    size, turn = search.space.size, search.choose(0.01, 1)
    assert search.grow(turn, np.zeros(9)) is None
    assert search.space.size == size


@pytest.mark.parametrize("ridge", [False, True])
def test_pairs_that_explain_nothing_have_no_uncertainty(ridge):
    """A balanced two by two table whose response is one column's effect: ``Z'y`` is exactly zero."""
    codes = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (50, 1))
    y = 1.0 - 2.0 * codes[:, 0]
    X = np.column_stack([np.ones(200), y]) if ridge else np.ones((200, 1))
    penalties = [Penalty(slice(1, 2), np.ones(1), 1)] if ridge else []
    fit = fit_pairs(
        ExplicitNamed(X), penalties, ExplicitKernel(codes), y, route="krylov",
        start=([200.0] * ridge, 5.0), max_rounds=0,
    )  # fmt: skip
    assert np.isnan(fit.log_shrinkage_error) and fit.converged
    # Each cell's centred indicator is plus or minus a quarter: one direction of weight 200 / 4.
    assert fit.pairs_edf == pytest.approx(50.0 / 55.0, rel=0.5)
    np.testing.assert_allclose(fit.fitted, 0.5 * y if ridge else 0.0, atol=1e-12)


@pytest.mark.parametrize("levels", [2, 50])
def test_pairs_that_explain_everything_have_no_uncertainty(levels):
    """With the response wholly the pair's, the scale does what the shrinkage does."""
    codes = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (16, 1))
    y = (1.0 - 2.0 * codes[:, 0]) * (1.0 - 2.0 * codes[:, 1])
    fit = fit_pairs(
        DenseColumns(np.ones((64, 1))), [], PairKernel(pair_columns(codes, [levels] * 2)), y,
        route="krylov", start=([], 16.0), max_rounds=0,
    )  # fmt: skip
    assert np.isnan(fit.log_shrinkage_error) and fit.solve_error < 1e-7
    # One direction of weight 64 / 4 = 16, so it keeps half of its effect at this shrinkage.
    np.testing.assert_allclose(fit.fitted, y / 2.0, atol=1e-7)
    assert fit.scale == pytest.approx(32.0 / 63.0, rel=1e-7)


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_a_pair_too_strong_for_the_search_leaves_the_named_terms_their_smoothing(route):
    """The shrinkage stops at the lower end of its range; the ridge still goes to its maximum.

    The two are orthogonal. With the pair as good as free, the ridge's effect ``b`` of squared
    standard error ``v`` has its maximum at ``b (1 - v / b^2)``.
    """
    n = 4096
    codes = (np.random.default_rng(3).permutation(n)[:, None] >> np.arange(2)) & 1
    first, second = 1.0 - 2.0 * codes.T
    y = 400.0 * first * second + 0.3 * first + np.random.default_rng(4).normal(size=n)
    fit = fit_pairs(
        DenseColumns(np.column_stack([np.ones(n), first])),
        [Penalty(slice(1, 2), np.ones(1), 1)], PairKernel(pair_columns(codes, [2, 2])), y,
        route=route,
    )  # fmt: skip
    effect = first @ y / n
    assert not fit.converged
    expected = effect * (1.0 - fit.scale / n / effect**2)
    assert fit.coefficients[1] == pytest.approx(expected, abs=0.1 * np.sqrt(fit.scale / n))


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_the_scale_without_pairs_comes_from_the_rows(route):
    """A ridge column with ten thousand times the noise: sums of squares keep few of its digits."""
    rng = np.random.default_rng(4)
    codes, x = rng.integers(0, 40, (1024, 2)), rng.normal(size=1024)
    y = 1e4 * x + rng.normal(size=1024)
    fit = fit_pairs(
        DenseColumns(np.column_stack([np.ones(1024), x])), [Penalty(slice(1, 2), np.ones(1), 1)],
        PairKernel(pair_columns(codes, [40, 40])), y, route=route,
    )  # fmt: skip
    assert np.isinf(fit.shrinkage)
    x, y = x - x.mean(), y - y.mean()
    slope = x @ y / (x @ x + fit.lambdas[0])
    loss = np.sum((y - slope * x) ** 2) + fit.lambdas[0] * slope**2
    assert fit.scale == pytest.approx(loss / 1023, rel=1e-6)


def test_a_very_strong_curve_leaves_the_pairs_as_they_are():
    """Several thousand times the noise comes off with the named terms, in double precision."""
    data = book(seed=3, n=600, named="spline")
    x = np.random.default_rng(3).random(600)
    basis, matrix, rank = smooth_block(x)
    X, penalties = np.column_stack([np.ones(600), basis]), [Penalty(slice(1, 9), matrix, rank)]
    y = 8e3 * np.cos(2.0 * np.pi * x) + data.kernel.Z @ np.random.default_rng(4).normal(
        0.0, 0.5, data.kernel.cells
    )
    y = y + np.random.default_rng(5).normal(size=600)
    exact, fit = (
        fit_pairs(ExplicitNamed(X), penalties, data.kernel, y, route=route, probes=30)
        for route in ("direct", "krylov")
    )
    assert exact.converged and fit.converged and np.isfinite(exact.shrinkage)
    assert abs(np.log(fit.shrinkage / exact.shrinkage)) < 5.0 * fit.log_shrinkage_error
    assert fit.scale == pytest.approx(exact.scale, rel=0.02)


def test_rows_without_weight_do_not_raise_the_exact_routes_floor():
    data = book(seed=6, n=200)
    weights = np.repeat([1.0, 0.0], 100)
    floors = []
    for rows in (slice(0, 100), slice(None)):
        columns = pair_columns(data.codes[rows], data.kernel.columns.levels, weights=weights[rows])
        pairs = direct.DirectPairs(
            columns, ExplicitNamed(data.X[rows]), weights[rows], data.y[rows]
        )
        smoothing = named.Smoothing(data.penalties, data.X[:100].T @ data.X[:100], 100)
        floors.append(direct.DirectProfile(pairs, smoothing, np.ones(1), 99).least)
    assert floors[0] == pytest.approx(floors[1], rel=1e-12, abs=0.0)


def test_levels_that_never_meet_add_no_effective_coefficients():
    """Four of twelve levels occur in each column: nine directions, each of weight 1024."""
    codes = np.tile(np.stack(np.divmod(np.arange(16), 4), axis=1), (1024, 1))
    y = np.random.default_rng(5).normal(size=len(codes)) + (codes[:, 0] == codes[:, 1])
    fit = fit_pairs(
        DenseColumns(np.ones((len(y), 1))), [], PairKernel(pair_columns(codes, [12, 12])), y,
        route="direct", start=([], 1e-12), max_rounds=0,
    )  # fmt: skip
    assert fit.pairs_edf == pytest.approx(9.0, rel=1e-9)


@pytest.mark.parametrize("shrinkage", [1e-3, 1e-7, 1e-12])
def test_the_exact_route_keeps_its_digits_at_small_shrinkages(shrinkage):
    """Two balanced yes/no columns whose pair is one direction of weight ``n / 4``, in closed form.

    The fitted values are the pair's effect times ``n / (n + 4 shrinkage)``; its row vector is a
    difference of numbers that agree in all but the last digits when the shrinkage is small.
    """
    n = 65_536
    codes = (np.arange(n)[:, None] >> np.arange(3)) & 1
    first, second, other = 1.0 - 2.0 * codes.T
    kernel = PairKernel(pair_columns(codes[:, :2], [2, 2]))
    y = first * second + 0.03 * other
    fit = fit_pairs(
        DenseColumns(np.ones((n, 1))), [], kernel, y, route="direct", start=([], shrinkage),
        max_rounds=0,
    )  # fmt: skip
    kept = n / (n + 4.0 * shrinkage)
    gap = np.sqrt(np.mean((fit.fitted - kept * first * second) ** 2))
    assert gap <= 1e-11
    # What rounding leaves of a residual grows with the root of weight over shrinkage in the bound.
    assert gap <= fit.solve_error <= 1e-12 * np.sqrt(n / shrinkage)
    assert fit.converged
    loss = n * (0.03**2 + (1.0 - kept))
    assert fit.scale == pytest.approx(loss / (n - 1), rel=1e-11)
    from_rows = kernel.product(fit.pair_rows)
    np.testing.assert_allclose(fit.coefficients[0] + from_rows, fit.fitted, atol=1e-12)


def test_a_very_small_tolerance_does_not_spoil_the_effective_coefficients():
    """The same probes at two tolerances: one answer, as only the fit itself is refined."""
    rng, sizes = np.random.default_rng(1), (6, 7, 8, 5, 6)
    shared = rng.normal(size=2000)
    columns = [
        np.digitize(0.5 * shared + rng.normal(size=2000), np.linspace(-1.0, 1.3, k - 1))
        for k in sizes
    ]
    y = rng.normal(size=2000)
    for a, b in combinations(range(5), 2):
        y = y + rng.normal(size=(sizes[a], sizes[b]))[columns[a], columns[b]]
    kernel = PairKernel(pair_columns(np.column_stack(columns), sizes))
    usual, fine = (
        fit_pairs(
            DenseColumns(np.ones((2000, 1))), [], kernel, y, tolerance=tolerance,
            route="krylov", start=([], 5.0), max_rounds=0,
        )
        for tolerance in (1e-3, 1e-7)
    )  # fmt: skip
    assert fine.converged and fine.solve_error < usual.solve_error
    assert fine.pairs_edf == pytest.approx(usual.pairs_edf, rel=5e-3)


@pytest.mark.parametrize("signal", [10.0, 18.0])
def test_a_round_limit_keeps_the_last_choice_and_says_so(signal):
    """One round is too few for two turns: "no pairs" stays "no pairs"."""
    codes, y, _ = rare_pair_book(signal)
    kernel = ExplicitKernel(codes)
    fit = fit_pairs(
        intercept(len(y)), [], kernel, y, route="krylov", probes=200, max_rounds=1, start=([], 4.4)
    )
    assert fit.rounds == 1 and not fit.converged
    assert np.isfinite(fit.shrinkage) == (signal == 18.0)


def test_no_pairs_is_decided_without_resolving_small_shrinkages():
    """The shrinkages far below any that could win are not solved to the fit's own tolerance."""
    data = book(seed=22, n=1500, sizes=(6, 7, 5, 8, 4, 6), pairs=0.0, named="spline")
    fit = fit_pairs(
        ExplicitNamed(data.X), data.penalties, data.kernel, data.y, route="krylov", probes=15
    )
    assert fit.converged and fit.shrinkage == np.inf
    assert fit.products <= 3 * 16


def test_the_space_holds_two_single_precision_copies_allocated_once(monkeypatch):
    seen = []
    build = iterative.PairSpace.__init__

    def watched(space, *args):
        build(space, *args)
        seen.append((space, {name: id(value) for name, value in vars(space).items()}))

    monkeypatch.setattr(iterative.PairSpace, "__init__", watched)
    data = strong_book()
    fit = fit_pairs(ExplicitNamed(data.X), data.penalties, data.kernel, data.y, route="krylov")
    ((space, before),) = seen
    assert fit.products > 5 * 16
    rows = [v for v in vars(space).values() if isinstance(v, np.ndarray) and len(v) == len(data.y)]
    wide = [array for array in rows if array.ndim == 2 and array.shape[1] == space.capacity]
    assert [array.dtype for array in wide] == [np.float32, np.float32]
    assert all(id(array) in before.values() for array in wide)
    rest = sum(array.nbytes for array in rows) - sum(array.nbytes for array in wide)
    assert rest <= len(data.y) * (4 * 16 + 8)  # the targets and the weights' roots


def test_probe_noise_takes_no_more_than_a_term_has(few_probes):
    """Barely shrunk pairs hold nearly all that is known about a correlated factor.

    With two probes the estimate of what they take is often more than the factor has.
    """
    rng = np.random.default_rng(3)
    shared = rng.normal(size=600)
    codes = np.column_stack(
        [
            np.digitize(shared + 0.3 * rng.normal(size=600), cuts)
            for cuts in ([-0.5, 0.5], [-1, 0, 1])
        ]
    )
    codes = np.column_stack([codes, rng.integers(0, 3, 600)])
    kernel = ExplicitKernel(codes)
    X = np.column_stack([np.ones(600), np.eye(3)[codes[:, 0]]])
    penalties = [Penalty(slice(1, 4), np.eye(3), 3)]
    y = 3.0 * kernel.Z @ rng.normal(size=kernel.cells) + rng.normal(size=600)
    own = fit_pairs(
        ExplicitNamed(X), penalties, kernel, y, start=([200.0], np.inf), max_rounds=0
    ).named_edf[0]
    for seed in range(12):
        fit = fit_pairs(
            ExplicitNamed(X), penalties, kernel, y, route="krylov", probes=2, seed=seed,
            start=([200.0], 0.05), max_rounds=0,
        )  # fmt: skip
        assert 0.0 < fit.named_edf[0] < own


def test_the_stated_error_of_the_shrinkage_covers_its_spread_over_seeds():
    """Two factors beside coarser copies of themselves, whose pairs can take over the factors.

    The probes' noise reaches the shrinkage through the factors' smoothing too: the shrinkage's own
    information alone would state 0.7 of the spread.
    """
    rng = np.random.default_rng(3)
    first, second = (rng.integers(0, 6, 800) for _ in range(2))
    kernel = ExplicitKernel(np.column_stack([first, second, first // 2, second // 2]))
    X = np.column_stack([np.ones(800), np.eye(6)[first], np.eye(6)[second]])
    penalties = [Penalty(slice(a, a + 6), np.ones(6), 6) for a in (1, 7)]
    y = X[:, 1:] @ rng.normal(size=12) * 0.2 + 0.3 * kernel.Z @ rng.normal(size=kernel.cells)
    y = y + rng.normal(size=800)
    fits = [
        fit_pairs(
            ExplicitNamed(X), penalties, kernel, y, route="krylov", probes=40, seed=seed,
            tolerance=1e-3,
        )
        for seed in range(40)
    ]  # fmt: skip
    spread = np.std([np.log(fit.shrinkage) for fit in fits], ddof=1)
    stated = np.sqrt(np.mean([fit.log_shrinkage_error**2 for fit in fits]))
    assert 0.85 * spread < stated < 2.0 * spread


def test_probe_noise_is_weighed_against_what_the_space_leaves_open():
    """Barely shrunk pairs, whose share of a factor the stored space holds nearly all of.

    Eight probes say less about the rest than the space does: taken at their word, within what
    the factor has, they leave errors of 0.26 and not 0.15 in its effective coefficients.
    """
    rng = np.random.default_rng(0)
    shared = rng.normal(size=900)
    codes = np.column_stack(
        [
            np.digitize(shared + 0.5 * rng.normal(size=900), np.linspace(-1, 1, levels - 1))
            for levels in (4, 5, 3)
        ]
    )
    kernel = ExplicitKernel(codes)
    X = np.column_stack([np.ones(900), np.eye(4)[codes[:, 0]], np.eye(5)[codes[:, 1]]])
    penalties = [Penalty(slice(1, 5), np.ones(4), 4), Penalty(slice(5, 10), np.ones(5), 5)]
    y = kernel.Z @ rng.normal(size=kernel.cells) + X[:, 1:] @ rng.normal(size=9) * 0.3
    y = y + rng.normal(size=900)
    settings = {"start": ([20.0, 20.0], 0.05), "max_rounds": 0}
    exact = fit_pairs(ExplicitNamed(X), penalties, kernel, y, route="direct", **settings).named_edf
    gaps = [
        fit_pairs(
            ExplicitNamed(X), penalties, kernel, y, route="krylov", probes=8, seed=seed, **settings
        ).named_edf[0]
        - exact[0]
        for seed in range(20)
    ]
    assert np.sqrt(np.mean(np.square(gaps))) < 0.2


def test_named_terms_lose_what_the_pairs_take():
    """The stored space sees a third of it here; the probes supply the rest."""
    data = book(seed=4, n=800, sizes=(10, 12, 9, 11), pairs=0.3, named="spline")
    exact, near = (
        fit_pairs(
            ExplicitNamed(data.X), data.penalties, data.kernel, data.y, route=route, probes=40,
            start=(np.array([3.0, 8.0]), 1.0), max_rounds=0,
        ).named_edf
        for route in ("direct", "krylov")
    )  # fmt: skip
    own = fit_pairs(
        ExplicitNamed(data.X), data.penalties, data.kernel, data.y, max_rounds=0,
        start=(np.array([3.0, 8.0]), np.inf),
    ).named_edf  # fmt: skip
    assert np.all(own - exact > 0.8)
    np.testing.assert_allclose(near, exact, atol=0.35)


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_pairs_that_fit_exactly_finish_unconverged(route):
    """No noise is left at any shrinkage, so REML goes to the lower end of its range."""
    data = book(seed=14, n=300, sizes=(3, 4, 3), named="unpenalised")
    y = data.X @ np.arange(1.0, 1.0 + data.X.shape[1])
    y = y + data.kernel.Z @ np.random.default_rng(1).normal(size=data.kernel.cells)
    fit = fit_pairs(ExplicitNamed(data.X), [], data.kernel, y, route=route)
    assert not fit.converged
    assert fit.scale < 1e-6 * np.var(y)
    np.testing.assert_allclose(fit.fitted, y, atol=1e-3)


@pytest.mark.parametrize("seed", [16, 37])
def test_a_ridge_and_pairs_that_fit_every_row_together_finish_unconverged(seed):
    """45 ridge columns and 60 coordinates of pairs on 60 rows that hold next to no noise.

    REML sends the noise to zero, and the loss with it below the rounding of the stored vectors.
    """
    rng = np.random.default_rng(seed)
    kernel = ExplicitKernel(np.column_stack([rng.integers(0, levels, 60) for levels in (4, 5, 6)]))
    ridge = rng.normal(size=(60, 45))
    y = ridge @ rng.normal(size=45) + kernel.Z @ rng.normal(size=kernel.cells)
    y = y + 1e-3 * rng.normal(size=60)
    fit = fit_pairs(
        ExplicitNamed(np.column_stack([np.ones(60), ridge])),
        [Penalty(slice(1, 46), np.ones(45), 45)], kernel, y, route="krylov",
    )  # fmt: skip
    assert not fit.converged and 0.0 < fit.scale < 1e-3
    assert fit.pairs_edf > 0.0 and fit.named_edf[0] + fit.pairs_edf < 60.0
    assert weighted_rms(fit.fitted - y) < 1e-3


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_chunks_of_rows_and_named_columns_change_nothing(monkeypatch, route):
    """600 rows in pieces of 250, each in chunks of 61 and a ragged last; 13 named columns by 3."""
    data = book(seed=15, n=600, named="spline")
    settings = {"route": route, "weights": data.weights}
    kernel = ExplicitKernel(data.codes, weights=data.weights)
    whole = fit_pairs(ExplicitNamed(data.X), data.penalties, kernel, data.y, **settings)
    monkeypatch.setattr(krylov, "_CHUNK", 61)
    monkeypatch.setattr(passes, "PIECE", 250)
    monkeypatch.setattr(direct, "BLOCK", 3)
    parts = fit_pairs(ExplicitNamed(data.X), data.penalties, kernel, data.y, **settings)
    assert parts.products == whole.products
    assert parts.shrinkage == pytest.approx(whole.shrinkage, rel=1e-6)
    np.testing.assert_allclose(parts.fitted, whole.fitted, atol=1e-6)
    np.testing.assert_allclose(parts.named_edf, whole.named_edf, rtol=1e-6)
