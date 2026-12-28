"""The Dirichlet's compiled rows: their numbers against mpmath, what they decline, and the fits
that run on them.
"""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
import pytest

from superglm import DirichletLSS, SuperLSS, cat, s
from superglm._parallel import parallel_config
from superglm.distributional.family import COMPLETE_OBSERVATION
from superglm.distributional.kernels import _predictor_rows
from superglm.distributional.kernels.dirichlet import evaluate_dirichlet_rows, prepare_log_shares
from superglm.distributional.smoothing import derivatives as derivatives_module
from superglm.distributional.solver import solver as solver_module
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
from superglm.links import IdentityLink, LogLink

from ._dirichlet_oracle import mp_curvature_direction, mp_row


def _family(k):
    return DirichletLSS(tuple(f"c{j}" for j in range(k)))


def _links(k):
    return (LogLink(),) * k


def _plan(y, weights=None):
    resolved = resolve_likelihood_weights(
        weights, n_observations=len(y), contract=WeightContract("frequency")
    )
    return _family(y.shape[1]).bind_likelihood(y, resolved, COMPLETE_OBSERVATION)


def _compositions(rng, alpha):
    y = np.maximum(rng.gamma(alpha), 1e-250)
    return y / y.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("k", [2, 3, 5])
@pytest.mark.parametrize("size", [1e-4, 1e-2, 1.0, 30.0, 1e3, 1e6])
def test_the_rows_match_the_density_over_the_parameters_a_book_has(k, size):
    """Value, scores and curvature of three rows, each with its own weight, and the derivatives of
    the curvature along each predictor. A score is held on its standard deviation, and a curvature
    on the row's information, which sets a coefficient's standard error."""
    rng = np.random.default_rng([k, int(1e4 * size)])
    eta = np.log(size) + rng.normal(0, 0.8, (3, k))
    alpha = np.exp(eta)
    y, weights = _compositions(rng, alpha), np.array([2.0, 1.0, 3.0])
    plan, pairs = _plan(y, weights), list(combinations_with_replacement(range(k), 2))
    rows = _family(k).predictor_rows(y, plan, _links(k), False)
    stack = np.full((len(pairs) + k, 3), np.nan)
    stack[:k] = eta.T
    total = 0.0
    for i in range(3):
        served, value = rows.evaluate(0, i, i + 1, stack, 0)
        assert served and (served, value) == rows.evaluate(0, i, i + 1, stack, 2)
        total += value
        want, score, hessian = mp_row(y[i], alpha[i])
        assert value == pytest.approx(weights[i] * want, rel=1e-12, abs=1e-12)
        curvature = [
            -a * (alpha[i, p] * alpha[i, q]) - (p == q) * score[p] * alpha[i, p]
            for a, (p, q) in zip(hessian, pairs, strict=True)
        ]
        deviation = alpha[i] * np.sqrt([-hessian[pairs.index((j, j))] for j in range(k)])
        scale = np.array([deviation[p] * deviation[q] for p, q in pairs])
        got = stack[:, i] / weights[i]
        assert np.max(np.abs(got[len(pairs) :] - alpha[i] * score) / deviation) < 1e-10
        assert np.max(np.abs(got[: len(pairs)] - curvature) / scale) < 1e-10
    assert rows.carrier == 0.0
    if k != 3:
        return
    third = np.empty((k, 3, len(pairs)))
    assert _family(k).predictor_third_rows(y, plan, _links(k)).blocks(eta, third)(0, 3)
    for axis in range(k):
        expected = weights[2] * mp_curvature_direction(y[2], eta[2], np.eye(k)[axis])
        assert np.max(np.abs(third[axis, 2] - expected) / (weights[2] * scale)) < 1e-10


@pytest.mark.parametrize("k", [2, 7, 17])
def test_the_rows_at_the_edges_of_the_special_functions_branches(k):
    shapes = np.resize(np.array([0.25, 10.0, 0.2, 0.7, 25.0]), k)
    for alpha in (
        shapes,
        np.nextafter(shapes, 0),
        np.nextafter(shapes, np.inf),
        np.linspace(1, 2, k) * 1e12,
        np.r_[2.0**64, np.full(k - 1, 2.0**-64)],
    ):
        y = alpha / alpha.sum()
        y[0] = np.nextafter(y[0], 1.0)
        value, score, hessian = mp_row(y, alpha)
        logs = prepare_log_shares(y[None])
        full = evaluate_dirichlet_rows(logs, alpha[None], np.array([3.0]))
        assert full.valid[0]
        np.testing.assert_allclose(
            full.optimizing_log_likelihood[0], 3 * value, rtol=3e-12, atol=3e-12
        )
        np.testing.assert_allclose(
            full.score[0] * alpha, 3 * score * alpha, rtol=3e-11, atol=1e-15 * alpha.sum()
        )
        np.testing.assert_allclose(full.hessian_packed[0], 3 * hessian, rtol=3e-12)
        for array in (full.score, full.hessian_packed, full.optimizing_log_likelihood, full.valid):
            assert not array.flags.writeable


@pytest.mark.pins_behaviour
def test_curvature_directions_of_seven_components():
    """Pins the natural route's two curvature directions, which a link outside the package's own
    and a covariance's smoothing correction still read."""
    eta = np.linspace(-1.7, 3.2, 7)[None]
    y = np.exp(eta) / np.exp(eta).sum()
    first, second = np.linspace(-0.5, 0.3, 7)[None], np.linspace(0.2, -0.7, 7)[None]
    family, plan = _family(7), _plan(y, np.array([3.0]))
    got = family.predictor_curvature_directional_derivative(y, eta, first, _links(7), plan)
    expected = 3 * mp_curvature_direction(y[0], eta[0], first[0])
    np.testing.assert_allclose(got[0], expected, rtol=3e-11, atol=1e-12)
    got = family.predictor_curvature_second_directional_derivative(
        y, eta, first, second, _links(7), plan
    )
    expected = 3 * mp_curvature_direction(y[0], eta[0], first[0], second[0])
    np.testing.assert_allclose(got[0], expected, rtol=3e-11, atol=1e-12)


def test_a_row_past_float64_or_outside_the_support_refuses_alone():
    alpha = np.array(
        [
            [1e-50, 0.2, 2.0],
            [1e-200, 1.0, 2.0],
            [1e308, 1e308, 1e308],
            [-1e300, 1.0, 2.0],
            [np.nan, 1.0, 2.0],
        ]
    )
    y = np.tile([0.2, 0.3, 0.5], (5, 1))
    logs = prepare_log_shares(y)
    full = evaluate_dirichlet_rows(logs, alpha, np.ones(5))
    np.testing.assert_array_equal(full.valid, [True, False, False, False, False])
    value, score, hessian = mp_row(y[0], alpha[0])
    np.testing.assert_allclose(full.optimizing_log_likelihood[0], value, rtol=3e-12)
    np.testing.assert_allclose(full.score[0], score, rtol=3e-12)
    np.testing.assert_allclose(full.hessian_packed[0], hessian, rtol=3e-12)
    for array in (full.score, full.hessian_packed, full.optimizing_log_likelihood):
        np.testing.assert_array_equal(array[1:], 0)
    value_only = evaluate_dirichlet_rows(logs, alpha, np.ones(5), derivative_order=0)
    np.testing.assert_array_equal(value_only.valid, [True, True, False, False, False])


def test_what_the_rows_decline():
    """A predictor past the compiled range declines the passes that hold its row, and a link that
    is not the package's own, or leaves the parameters' support, declines them all."""

    class OwnLog(LogLink):
        pass

    rng = np.random.default_rng(4)
    n = _predictor_rows.BLOCK_ROWS + 500
    eta = rng.normal(0.5, 0.5, (n, 3))
    y = _compositions(rng, np.exp(eta))
    family, plan = _family(3), _plan(y)
    rows = family.predictor_rows(y, plan, _links(3), False)
    stack = np.empty((9, n))
    for far in (-800.0, 150.0, np.nan):
        eta[-5, 1] = far
        for stop, served in ((n - 5, True), (n, False)):
            for order in (0, 2):
                stack[:3] = eta.T
                assert rows.evaluate(0, 0, stop, stack, order)[0] is served
            assert rows.blocks(eta, np.empty((3, n, 6)))(0, stop) is served
    for last in (OwnLog(), IdentityLink()):
        assert family.predictor_rows(y, plan, (*_links(2), last), False) is None
        assert family.predictor_third_rows(y, plan, (*_links(2), last)) is None


def test_the_rows_are_the_same_bits_at_any_number_of_threads(monkeypatch):
    monkeypatch.setattr(derivatives_module, "_THIRD_ROW_BLOCK", 97)
    rng = np.random.default_rng(6)
    eta = rng.normal(0.5, 0.5, (12_000, 3))
    y = _compositions(rng, np.exp(eta))
    family, plan = _family(3), _plan(y)
    assert family.predictor_third_rows(y, plan, _links(3)) is not None

    def outputs(workers):
        with parallel_config(n_jobs=workers):
            natural = family.evaluate_natural(y, np.exp(eta), plan)
            third = derivatives_module._analytic_first_derivative(
                family, y, eta, _links(3), plan, len(y), 3
            )
        return (
            natural.optimizing_log_likelihood,
            natural.score,
            natural.hessian_packed,
            third.stacked,
        )

    for one, four in zip(outputs(1), outputs(4), strict=True):
        np.testing.assert_array_equal(one, four)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(("k", "size"), [(2, 0.0), (4, 0.0), (3, 8.0), (3, -1.0)])
def test_a_binned_fit_asks_the_natural_route_for_no_row(monkeypatch, k, size):
    """Pins that a binned Dirichlet fit computes its likelihood rows by the compiled route and
    gives the same answers as the uncompiled ("natural") route. The four cases cover two and four
    components, a concentrated data set and a sparse one, with sample weights and an offset."""
    rng = np.random.default_rng([k, int(size) + 9])
    n = 1500
    X = pd.DataFrame(
        {"x": rng.uniform(-1, 1, n), "o": rng.normal(0, 0.2, n), "g": rng.choice(list("abc"), n)}
    )
    eta = size + np.column_stack([0.4 * np.sin((2 + j) * X.x) + 0.2 * j for j in range(k)])
    eta[:, 0] += X.o
    y = _compositions(rng, np.exp(eta))
    family, weights = _family(k), rng.integers(1, 4, n).astype(float)

    def fitted():
        last = [family.alpha(f"c{j}", cat("g")) for j in range(1, k)]
        model = SuperLSS(
            family,
            family.alpha("c0", s("x"), offset="o"),
            *last,
            discrete=True,
            weight_semantics="frequency",
        )
        return model.fit_reml(X, y, sample_weight=weights)

    asked = []
    for name in ("evaluate_natural", "predictor_curvature_directional_derivative"):

        def counted(*args, _name=name, _method=getattr(DirichletLSS, name), **kwargs):
            asked.append(_name)
            return _method(*args, **kwargs)

        monkeypatch.setattr(DirichletLSS, name, counted)
    bound = solver_module._evaluation_error

    def rounding(*args):
        # On a refused full step, _evaluation_error bounds objective rounding with one row read
        # by the natural route; refusal near the end depends on platform rounding, so leave it out.
        before = len(asked)
        error = bound(*args)
        del asked[before:]
        return error

    monkeypatch.setattr(solver_module, "_evaluation_error", rounding)
    compiled = fitted()
    assert asked == []
    monkeypatch.setattr(DirichletLSS, "predictor_rows", lambda *args: None)
    monkeypatch.setattr(DirichletLSS, "predictor_third_rows", lambda *args: None)
    other = fitted()
    assert len(set(asked)) == 2
    errors = np.sqrt(np.diag(other.covariance_))
    moved = np.abs(compiled.result_.coefficients - other.result_.coefficients)
    assert np.all(moved <= 1e-5 * errors)
    np.testing.assert_allclose(np.sqrt(np.diag(compiled.covariance_)), errors, rtol=1e-5)
    assert compiled.result_.total_effective_df == pytest.approx(
        other.result_.total_effective_df, rel=1e-5
    )
