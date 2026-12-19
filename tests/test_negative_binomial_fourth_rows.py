"""Compiled negative binomial fourth-derivative rows for the LAML Hessian pass.

``fourth_predictor_rows`` writes each row's packed second curvature derivatives
across the three axis pairs ``((0, 0), (0, 1), (1, 1))`` in ``(log mean, log size)``
and bounds ``l_bbbb``. Each entry is verified against high-precision mpmath
fourth central differences and against the natural array route.
"""

from __future__ import annotations

import itertools
import math
from unittest import mock

import numpy as np
import pytest

mp = pytest.importorskip("mpmath")

from superglm._parallel import parallel_config  # noqa: E402
from superglm.distributional.families import NegativeBinomialLS  # noqa: E402
from superglm.distributional.family import (  # noqa: E402
    COMPLETE_OBSERVATION,
    bounded_observation,
)
from superglm.distributional.observation import ResponseBounds  # noqa: E402
from superglm.distributional.smoothing import derivatives as derivatives_module  # noqa: E402
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights  # noqa: E402
from superglm.links import IdentityLink, LogLink  # noqa: E402
from tests import _route_edges as edges  # noqa: E402
from tests._distributional_family_kernels import negative_binomial as nb_kernel  # noqa: E402

U = 2.0**-53
ALLOWANCE = 128.0
BOUND_ALLOWANCE = 512.0
LINKS = (LogLink(), LogLink())
PAIRS = ((0, 0), (0, 1), (1, 1))
_EDGE = 450.0 * math.log(2.0)


def _kernel(columns, semantics):
    """``(completed, values, error)`` of compiled fourth rows over ``(count, eta_m, eta_t, w)``."""
    count, eta_mean, eta_theta, weight = (np.asarray(c, dtype=np.float64) for c in columns)
    rows = nb_kernel.negative_binomial_predictor_rows(count, weight, semantics, 0.0)
    values, error = np.full((3, len(count), 3), np.nan), np.full(len(count), np.nan)
    evaluate = rows.fourth_blocks(np.column_stack((eta_mean, eta_theta)), values, error)
    return evaluate(0, len(count)), values, error


def _natural_rows(columns, semantics):
    """Natural route values across ``((0,0), (0,1), (1,1))`` and the ``l_bbbb`` certificate."""
    count, eta_mean, eta_theta, weight = (np.asarray(c, dtype=np.float64) for c in columns)
    first = np.zeros((3, 1, 2), dtype=np.float64)
    second = np.zeros_like(first)
    for idx, (q, r) in enumerate(PAIRS):
        first[idx, 0, q] = 1.0
        second[idx, 0, r] = 1.0
    values, cert = nb_kernel.negative_binomial_certified_predictor_curvature_second_directional(
        count, np.column_stack((eta_mean, eta_theta)), first, second, weight, semantics
    )
    return values, cert[2, :, 2]


def _scales(columns, semantics):
    """Magnitude scale ``(3, n, 3)`` for closed-form fourth channels."""
    count, eta_mean, eta_theta, weight = (np.asarray(c, dtype=np.float64) for c in columns)
    scale, mass = (weight, 1.0) if semantics == "prior" else (np.ones_like(weight), weight)
    mean, size = scale * np.exp(eta_mean), scale * np.exp(eta_theta)
    q = mean / (mean + size)
    p = size / (mean + size)
    limit = np.maximum(mean, count - 1.0) < 2.0**-52 * size
    base = mass * np.where(limit, count + 4.0 * mean, (count + size) * q * p * 4.0)
    mixed = mass * np.where(limit, 1.0, q * p * 4.0) * (count + 4.0 * mean)
    bounded = np.where(limit, mixed, 0.0)
    return np.stack(
        (
            np.stack((base, mixed, mixed), 1),
            np.stack((mixed, mixed, mixed), 1),
            np.stack((mixed, mixed, bounded), 1),
        )
    )


def _edge_grid(semantics):
    """Counts 0..300 across geometric, series switch (1/16), and Poisson limit (2^-52)."""
    switches = (math.log(16.0), 52.0 * math.log(2.0))
    beyond = (-50.0, -3.0, 8.0, 20.0, 45.0, *(s + d for s in switches for d in (-1e-9, 1e-9)))
    weights = itertools.cycle((1e-3, 1.0, 1e3) if semantics == "prior" else (1.0, 3.0, 2.0**40))
    rows = []
    for count, eta_mean, past in itertools.product(
        (0.0, 1.0, 2.0, 7.0, 120.0), (-80.0, -3.0, 0.0, 5.0, 80.0), beyond
    ):
        weight = next(weights)
        scale = weight if semantics == "prior" else 1.0
        reach = max(math.exp(eta_mean) * scale, count - 1.0)
        rows.append((count, eta_mean, math.log(reach / scale) + past, weight))
    return tuple(zip(*rows, strict=True))


def _differentiated(count, eta_mean, eta_theta, weight, prior):
    """``(l_aaaa, l_aaab, l_aabb, l_abbb, l_bbbb)`` by mpmath central differences."""
    with mp.workprec(900):
        step = mp.ldexp(1, -56)
        scale, mass = (mp.mpf(weight), mp.mpf(1)) if prior else (mp.mpf(1), mp.mpf(weight))
        y = int(count)
        means = {i: scale * mp.exp(mp.mpf(eta_mean) + i * step) for i in range(-2, 3)}
        sizes = {j: scale * mp.exp(mp.mpf(eta_theta) + j * step) for j in range(-2, 3)}
        rising = {j: mp.log(mp.fprod(size + k for k in range(y))) for j, size in sizes.items()}

        def f(i, j):
            mean, size = means[i], sizes[j]
            total = mean + size
            return mass * (rising[j] + y * mp.log(mean / total) - size * mp.log1p(mean / size))

        d4 = (
            f(2, 0) - 4 * f(1, 0) + 6 * f(0, 0) - 4 * f(-1, 0) + f(-2, 0),
            (
                (f(2, 1) - 2 * f(1, 1) + 2 * f(-1, 1) - f(-2, 1))
                - (f(2, -1) - 2 * f(1, -1) + 2 * f(-1, -1) - f(-2, -1))
            )
            / 4,
            (
                (f(1, 1) - 2 * f(0, 1) + f(-1, 1))
                - 2 * (f(1, 0) - 2 * f(0, 0) + f(-1, 0))
                + (f(1, -1) - 2 * f(0, -1) + f(-1, -1))
            ),
            (
                (f(1, 2) - 2 * f(1, 1) + 2 * f(1, -1) - f(1, -2))
                - (f(-1, 2) - 2 * f(-1, 1) + 2 * f(-1, -1) - f(-1, -2))
            )
            / 4,
            f(0, 2) - 4 * f(0, 1) + 6 * f(0, 0) - 4 * f(0, -1) + f(0, -2),
        )
        return [float(val / (step**4)) for val in d4]


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_fourth_rows_match_mpmath_across_the_edges(semantics):
    columns = _edge_grid(semantics)
    completed, values, error = _kernel(columns, semantics)
    assert completed and np.all(np.isfinite(values)) and np.all(error > 0.0)
    allowed = ALLOWANCE * U * _scales(columns, semantics)
    allowed[2, :, 2] += error
    for i, row in enumerate(zip(*columns, strict=True)):
        aaaa, aaab, aabb, abbb, bbbb = _differentiated(*row, semantics == "prior")
        ref = -np.array([[aaaa, aaab, aabb], [aaab, aabb, abbb], [aabb, abbb, bbbb]])
        assert np.all(np.abs(values[:, i] - ref) <= allowed[:, i]), (row, ref)


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_fourth_rows_and_bound_match_the_natural_route(semantics):
    grid = edges._nb_predictor_grid
    wide = grid if semantics == "prior" else edges._frequency(grid)
    for columns in (wide(False), _edge_grid(semantics)):
        completed, values, error = _kernel(columns, semantics)
        natural, bound = _natural_rows(columns, semantics)
        assert completed
        allowed = ALLOWANCE * U * _scales(columns, semantics)
        allowed[2, :, 2] += error + bound
        assert np.all(np.abs(values - natural) <= allowed)
        np.testing.assert_array_equal(values == 0.0, natural == 0.0)
        np.testing.assert_allclose(error, bound, rtol=BOUND_ALLOWANCE * U)


@pytest.mark.parametrize(
    ("inside", "outside"),
    [
        ((2.0, _EDGE - 0.01, 0.0, 1.0), (2.0, _EDGE + 0.01, 0.0, 1.0)),
        ((0.0, 0.01 - _EDGE, 0.0, 1.0), (0.0, -0.01 - _EDGE, 0.0, 1.0)),
        ((1.0, 0.0, 0.01 - _EDGE, 1.0), (1.0, 0.0, -0.01 - _EDGE, 1.0)),
        ((1.0, 10.0, 10.0, 2.0**-450), (1.0, 10.0, 10.0, 2.0**-451)),
        ((0.0, 270.0, 320.0, 1.0), (0.0, 280.0, 348.0, 1.0)),
        ((1.0, 0.0, 700.0, 1.0), (1.0, 0.0, 710.0, 1.0)),
        ((1.0, 0.0, 0.0, 1.0), (1.0, np.nan, 0.0, 1.0)),
        ((1.0, 0.0, 0.0, 1.0), (1.0, 0.0, np.nan, 1.0)),
    ],
)
def test_fourth_rows_refuse_what_the_natural_route_refuses(inside, outside):
    assert _kernel(tuple([v] for v in inside), "prior")[0]
    assert np.all(np.isfinite(_natural_rows(tuple([v] for v in inside), "prior")[0]))
    assert not _kernel(tuple([v] for v in outside), "prior")[0]
    with pytest.raises((ValueError, FloatingPointError)):
        _natural_rows(tuple([v] for v in outside), "prior")


def test_fourth_rows_decline_on_shape_mismatch_without_writing():
    for counts in (3, 1):
        ones = np.ones(counts)
        rows = nb_kernel.negative_binomial_predictor_rows(ones, ones, "prior", 0.0)
        values, error = np.full((3, 2, 3), np.nan), np.full(2, np.nan)
        assert not rows.fourth_blocks(np.zeros((2, 2)), values, error)(0, 2)
        assert np.all(np.isnan(values)) and np.all(np.isnan(error))


def _plan(y, weights=None, semantics="prior", observation=COMPLETE_OBSERVATION):
    resolved = resolve_likelihood_weights(
        weights, n_observations=len(y), contract=WeightContract(semantics)
    )
    return NegativeBinomialLS().bind_likelihood(y[resolved.input_positions], resolved, observation)


def _book_rows(n=1000, seed=7):
    rng = np.random.default_rng(seed)
    eta = np.column_stack((rng.normal(-1.5, 0.6, n), rng.normal(0.5, 1.5, n)))
    return rng.poisson(0.4, n).astype(np.float64), eta


def _second(y, eta, plan, links=LINKS, family=None):
    return derivatives_module._analytic_second_derivatives(
        NegativeBinomialLS() if family is None else family,
        y,
        eta,
        links,
        plan,
        step=1e-3,
    )


def _natural(y, eta, plan, links=LINKS):
    with mock.patch.object(NegativeBinomialLS, "predictor_fourth_rows", lambda *args: None):
        return _second(y, eta, plan, links)


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_a_negative_binomial_hessian_pass_takes_the_compiled_fourth_rows_in_blocks(
    monkeypatch, semantics
):
    """Ragged blocks of 97 rows at 1 and 4 workers match single-call and natural route."""
    monkeypatch.setattr(derivatives_module, "_THIRD_ROW_BLOCK", 97)
    y, eta = _book_rows()
    weights = np.random.default_rng(5).integers(0, 4, len(y)).astype(np.float64)
    plan = _plan(y, weights, semantics)
    kept = weights > 0.0
    y, eta, weights = y[kept], eta[kept], weights[kept]
    calls = []
    orig = nb_kernel.NegativeBinomialPredictorRows.fourth_blocks

    def counted(self, *args):
        evaluate = orig(self, *args)
        return lambda first, last: calls.append((first, last)) or evaluate(first, last)

    monkeypatch.setattr(nb_kernel.NegativeBinomialPredictorRows, "fourth_blocks", counted)
    with parallel_config(n_jobs=1):
        one_val, one_cert = _second(y, eta, plan)
    assert sorted(calls) == [(start, min(start + 97, len(y))) for start in range(0, len(y), 97)]
    with parallel_config(n_jobs=4):
        four_val, four_cert = _second(y, eta, plan)
    columns = (plan.exact_count, *eta.T, weights)
    _, whole, error = _kernel(columns, semantics)
    allowed = ALLOWANCE * U * _scales(columns, semantics)
    allowed[2, :, 2] += 2.0 * error
    bounds = np.zeros_like(whole)
    bounds[2, :, 2] = error
    nat_val, nat_cert = _natural(y, eta, plan)
    for idx, pair in enumerate(PAIRS):
        for val, cert in ((one_val[pair], one_cert[pair]), (four_val[pair], four_cert[pair])):
            np.testing.assert_array_equal(val, whole[idx])
            np.testing.assert_array_equal(cert, bounds[idx])
        assert np.all(np.abs(whole[idx] - nat_val[pair]) <= allowed[idx])
        np.testing.assert_allclose(
            bounds[idx], nat_cert[pair], rtol=BOUND_ALLOWANCE * U, atol=1e-300
        )


def test_fourth_rows_refusal_subclass_and_bounded_fallback():
    """Refused rows, subclasses, non-log links and bounded plans decline cleanly."""
    y, eta = _book_rows(n=120)
    plan = _plan(y)
    family = NegativeBinomialLS()
    assert family.predictor_fourth_rows(y, plan, LINKS) is not None

    bad_eta = eta.copy()
    bad_eta[17, 0] = _EDGE + 1.0
    assert _second(y, bad_eta, plan) is None
    assert _natural(y, bad_eta, plan) is None

    class OwnLog(LogLink):
        pass

    for links in ((IdentityLink(), LogLink()), (LogLink(), OwnLog())):
        assert family.predictor_fourth_rows(y, plan, links) is None
        assert _second(y, eta, plan, links) is None

    called = []

    class CustomNB(NegativeBinomialLS):
        def certified_predictor_curvature_second_directional_derivative(self, *args, **kwargs):
            called.append(True)
            return super().certified_predictor_curvature_second_directional_derivative(
                *args, **kwargs
            )

    assert _second(y, eta, plan, family=CustomNB()) is not None
    assert called

    side = np.zeros(len(y), dtype=int)
    side[0] = 1
    bounds = ResponseBounds.from_arrays(np.full(len(y), -np.inf), np.full(len(y), np.inf), side)
    bplan = _plan(y, observation=bounded_observation(bounds))
    assert family.predictor_fourth_rows(y, bplan, LINKS) is None
    assert _second(y, eta, bplan) is None
