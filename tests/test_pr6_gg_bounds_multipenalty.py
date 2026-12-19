"""Focused adversarial regression tests for PR 6:
1. Compiled third predictor rows for GeneralizedGammaLSS (mean & location).
2. Pooled block evaluation of GammaLS bounded windows without nested pools.
3. Direct-sum promotion and certified unit-weight caching in multi_penalty.
"""

from __future__ import annotations

import copy
import math
import pickle
import threading
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import superglm
import superglm.distributional.kernels._declared_bounds as declared_bounds
import superglm.distributional.kernels._generalized_gamma_numba as gg_compiled
import superglm.distributional.kernels.generalized_gamma as gg
import superglm.distributional.smoothing.derivatives as lss_derivatives
import superglm.reml.multi_penalty as multi_penalty
from superglm._parallel import fit_pool, parallel_config, pooled_for
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.generalized_gamma import GeneralizedGammaLSS
from superglm.distributional.family import COMPLETE_OBSERVATION, bounded_observation
from superglm.distributional.observation import ResponseBounds
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
from superglm.links import LogLink
from superglm.reml.penalty_support import PenaltyNumericalError, _penalty_support_from_roots

U = 2.0**-53


def _gg_switch_inputs(form: str):
    """Rows spanning every order-3 branch switch: Q=0, |Q|<1e-8, k=30/16/8, |u|<1/>=1,
    |v|<0.25/0.5/0.8 and toward -1, non-unit weights, and repeated (sigma, Q) runs."""
    q_values = np.array(
        [
            0.0,
            0.0,
            5.0e-9,
            -5.0e-9,
            1.0 / math.sqrt(30.0) * 0.99,
            1.0 / math.sqrt(30.0) * 1.01,
            -1.0 / math.sqrt(30.0) * 0.99,
            -1.0 / math.sqrt(30.0) * 1.01,
            1.0 / math.sqrt(16.0) * 0.99,
            1.0 / math.sqrt(16.0) * 1.01,
            1.0 / math.sqrt(8.0) * 0.99,
            1.0 / math.sqrt(8.0) * 1.01,
            0.4,
            0.4,
            0.4,
            0.4,
            -0.35,
            -0.35,
            -0.5,
            1.4,
            -0.8,
            2.2,
        ],
        dtype=np.float64,
    )
    sigma_values = np.array(
        [
            0.4,
            0.4,
            0.5,
            0.5,
            0.6,
            0.6,
            0.6,
            0.6,
            0.8,
            0.8,
            0.9,
            0.9,
            0.55,
            1.1,  # A, B, A at fixed Q=0.4 forces genuine third_entries hash-table reuse
            0.55,
            1.1,
            1.2,
            2.6,  # v = -0.91 (near -1 mean wall, still exists!)
            2.0 * (1.0 - 1.0e-12),  # 1 + sigma*Q = 1e-12 (one_plus_product regime)
            0.7,
            1.1,  # v = -0.88
            0.45,
        ],
        dtype=np.float64,
    )
    # Repeat with different responses to cover |u| < 1 and |u| >= 1 plus table reuse.
    y_scales = np.array([0.15, 0.7, 1.3, 4.5, 18.0], dtype=np.float64)
    y = np.tile(y_scales, len(q_values))
    q = np.repeat(q_values, len(y_scales))
    sigma = np.repeat(sigma_values, len(y_scales))
    first = (
        np.where(np.arange(len(y)) % 2 == 0, 2.2, 0.85)
        if form == "mean"
        else np.where(np.arange(len(y)) % 2 == 0, 0.4, -0.3)
    )
    multiplier = np.where(np.arange(len(y)) % 3 == 0, 1.0, 3.0)
    return y, first.astype(np.float64), sigma, q, multiplier.astype(np.float64)


@pytest.mark.parametrize("form", ["mean", "location"])
def test_generalized_gamma_compiled_third_rows_match_array_and_workers_bitwise(form):
    """Compiled order-3 rows match array third derivatives across every series/recurrence
    switch, match single-row table-free bits, and are invariant across worker counts."""
    y, first, sigma, q, multiplier = _gg_switch_inputs(form)
    n = len(y)
    mean_form = form == "mean"
    assert not mean_form or np.all(gg.mean_exists(sigma, q))

    opt = np.zeros(n)
    score = np.zeros((n, 3))
    hess = np.zeros((n, 6))
    third = np.zeros((n, 10))
    valid = np.zeros(n, dtype=np.bool_)
    status, _ = gg_compiled._evaluate_rows(
        y, first, sigma, q, multiplier, mean_form, 3, 0, n, opt, score, hess, third, valid
    )
    assert status == gg_compiled.KERNEL_OK
    assert bool(valid.all())

    # Table reuse must yield the exact same bits as evaluating each row alone.
    alone_third = np.zeros((n, 10))
    for i in range(n):
        s_opt = np.zeros(n)
        s_score = np.zeros((n, 3))
        s_hess = np.zeros((n, 6))
        s_valid = np.zeros(n, dtype=np.bool_)
        st, _ = gg_compiled._evaluate_rows(
            y,
            first,
            sigma,
            q,
            multiplier,
            mean_form,
            3,
            i,
            i + 1,
            s_opt,
            s_score,
            s_hess,
            alone_third,
            s_valid,
        )
        assert st == gg_compiled.KERNEL_OK and bool(s_valid[i])
    np.testing.assert_array_equal(third, alone_third)

    # Hash-table saturation (> 384 distinct sigma values at fixed Q) at order=3 matches single-row bits.
    n_sat = 420
    sat_y = np.full(n_sat, 1.7, dtype=np.float64)
    sat_first = np.full(n_sat, 1.2 if mean_form else 0.2, dtype=np.float64)
    sat_sigma = np.linspace(0.3, 1.5, n_sat, dtype=np.float64)
    sat_q = np.full(n_sat, 0.4, dtype=np.float64)
    sat_mult = np.ones(n_sat, dtype=np.float64)
    sat_opt, sat_sc, sat_h, sat_t, sat_v = (
        np.zeros(n_sat),
        np.zeros((n_sat, 3)),
        np.zeros((n_sat, 6)),
        np.zeros((n_sat, 10)),
        np.zeros(n_sat, dtype=np.bool_),
    )
    sat_st, _ = gg_compiled._evaluate_rows(
        sat_y,
        sat_first,
        sat_sigma,
        sat_q,
        sat_mult,
        mean_form,
        3,
        0,
        n_sat,
        sat_opt,
        sat_sc,
        sat_h,
        sat_t,
        sat_v,
    )
    assert sat_st == gg_compiled.KERNEL_OK
    for row_idx in (0, 383, 384, n_sat - 1):
        one_t = np.zeros((n_sat, 10))
        st1, _ = gg_compiled._evaluate_rows(
            sat_y,
            sat_first,
            sat_sigma,
            sat_q,
            sat_mult,
            mean_form,
            3,
            row_idx,
            row_idx + 1,
            np.zeros(n_sat),
            np.zeros((n_sat, 3)),
            np.zeros((n_sat, 6)),
            one_t,
            np.zeros(n_sat, dtype=np.bool_),
        )
        assert st1 == gg_compiled.KERNEL_OK
        np.testing.assert_array_equal(
            sat_t[row_idx].view(np.uint64), one_t[row_idx].view(np.uint64)
        )

    # Agreement against the array-route natural third derivatives, scaled per row so the
    # near-wall (1 + sigma*Q = 1e-12, O(1e37)) row cannot mask ordinary-row discrepancies.
    ref_third, _ = (gg.mean_third_fourth if mean_form else gg.location_third_fourth)(
        y, first, sigma, q, multiplier
    )
    row_scale = np.maximum(np.max(np.abs(ref_third), axis=1, keepdims=True), 1.0)
    assert np.max(np.abs(third - ref_third) / row_scale) < 16384 * U

    # Compiled predictor_third_rows against predictor_curvature_directional_derivative.
    family = GeneralizedGammaLSS(parametrisation=form)
    links = tuple(spec.default_link for spec in family.parameters)
    plan = family.bind_likelihood(
        y,
        resolve_likelihood_weights(
            multiplier, n_observations=n, contract=WeightContract(semantics="frequency")
        ),
        COMPLETE_OBSERVATION,
    )
    eta = np.column_stack(
        [
            links[0].link(first),
            links[1].link(sigma),
            links[2].link(q),
        ]
    )
    rows = family.predictor_third_rows(y, plan, links)
    assert rows is not None

    with parallel_config(n_jobs=1):
        out_1 = np.zeros((3, n, 6))
        assert rows.blocks(eta, out_1)(0, n)
    with parallel_config(n_jobs=4):
        out_4 = np.zeros((3, n, 6))
        assert rows.blocks(eta, out_4)(0, n)
    np.testing.assert_array_equal(out_1, out_4)

    unit = np.zeros((3, n, 3))
    for axis in range(3):
        unit[axis, :, axis] = 1.0
    ref_pred = family.predictor_curvature_directional_derivative(y, eta, unit, links, plan)
    pred_row_scale = np.maximum(np.max(np.abs(ref_pred), axis=(0, 2), keepdims=True), 1.0)
    assert np.max(np.abs(out_1 - ref_pred) / pred_row_scale) < 16384 * U


def test_generalized_gamma_compiled_third_rows_refusals_and_fallbacks():
    """Refusal semantics: missing mean, overflowing exp(Qw), bounded rows, subclass, bad link."""
    y = np.array([1.2, 2.5, 3.8], dtype=np.float64)
    family = GeneralizedGammaLSS(parametrisation="mean")
    links = tuple(spec.default_link for spec in family.parameters)
    plan = family.bind_likelihood(
        y,
        resolve_likelihood_weights(
            np.ones(3), n_observations=3, contract=WeightContract(semantics="prior")
        ),
        COMPLETE_OBSERVATION,
    )
    rows = family.predictor_third_rows(y, plan, links)
    assert rows is not None

    # Non-existent mean (Q = -1.5, sigma = 1.0 -> sigma |Q| = 1.5 >= 1): must decline.
    eta_no_mean = np.array(
        [
            [0.5, links[1].link(np.array([1.0]))[0], -1.5],
            [0.5, links[1].link(np.array([0.5]))[0], 0.5],
            [0.5, links[1].link(np.array([0.5]))[0], 0.5],
        ]
    )
    assert not rows.blocks(eta_no_mean, np.zeros((3, 3, 6)))(0, 3)

    # Overflowing exp(Q w) in location form: must decline.
    loc_family = GeneralizedGammaLSS(parametrisation="location")
    loc_links = tuple(spec.default_link for spec in loc_family.parameters)
    loc_plan = loc_family.bind_likelihood(
        y,
        resolve_likelihood_weights(
            np.ones(3), n_observations=3, contract=WeightContract(semantics="prior")
        ),
        COMPLETE_OBSERVATION,
    )
    loc_rows = loc_family.predictor_third_rows(y, loc_plan, loc_links)
    assert loc_rows is not None
    eta_overflow = np.array(
        [
            [-100.0, loc_links[1].link(np.array([0.05]))[0], 10.0],
            [0.5, loc_links[1].link(np.array([0.5]))[0], 0.5],
            [0.5, loc_links[1].link(np.array([0.5]))[0], 0.5],
        ]
    )
    assert not loc_rows.blocks(eta_overflow, np.zeros((3, 3, 6)))(0, 3)

    # Bounded observation returns None (never bypasses bounded windows).
    bounded_plan = family.bind_likelihood(
        y,
        resolve_likelihood_weights(
            np.ones(3), n_observations=3, contract=WeightContract(semantics="prior")
        ),
        bounded_observation(
            ResponseBounds.from_arrays(
                np.full(3, -np.inf), np.full(3, np.inf), np.array([0, 1, 0], dtype=np.int8)
            )
        ),
    )
    assert family.predictor_third_rows(y, bounded_plan, links) is None

    # Subclass must not dispatch through _compiled_third_rows.
    class CustomGG(GeneralizedGammaLSS):
        pass

    assert lss_derivatives._compiled_third_rows(CustomGG(), y, links, plan) is None

    # Unsupported custom link returns None.
    class CustomLink(LogLink):
        pass

    assert family.predictor_third_rows(y, plan, (CustomLink(), links[1], links[2])) is None


@pytest.mark.parametrize("form", ["mean", "location"])
def test_generalized_gamma_lss_fit_dispatches_compiled_third_rows(monkeypatch, form):
    """End-to-end SuperLSS fit_reml dispatches compiled third rows and matches uncompiled."""
    rng = np.random.default_rng(123 if form == "mean" else 456)
    n = 1200
    x1 = rng.uniform(0.0, 1.0, n)
    x2 = rng.uniform(0.0, 1.0, n)
    mu = 1.0 + 0.4 * np.sin(2.0 * np.pi * x1) + 0.25 * (x2 - 0.5)
    sigma = np.exp(-0.7 + 0.2 * np.cos(2.0 * np.pi * x1))
    q_true = 0.6
    k = 1.0 / (q_true * q_true)
    g = rng.gamma(k, 1.0, size=n)
    w = np.log(q_true * q_true * g) / q_true
    y = np.exp(mu + sigma * w)
    df = pd.DataFrame({"x1": x1, "x2": x2})

    first_helper = "mean" if form == "mean" else "location"
    compiled_calls = 0
    orig_compiled = lss_derivatives._compiled_first_derivative

    def tracked_compiled(*args, **kwargs):
        nonlocal compiled_calls
        res = orig_compiled(*args, **kwargs)
        if res is not None:
            compiled_calls += 1
        return res

    monkeypatch.setattr(lss_derivatives, "_compiled_first_derivative", tracked_compiled)
    fam = GeneralizedGammaLSS(parametrisation=form)
    model_compiled = superglm.SuperLSS(
        fam,
        getattr(fam, first_helper)(superglm.s("x1", n_knots=6), superglm.s("x2", n_knots=6)),
        fam.scale(superglm.s("x1", n_knots=5)),
        fam.shape(),
        discrete=True,
    )
    model_compiled.fit_reml(df, y)
    assert compiled_calls > 0

    monkeypatch.setattr(GeneralizedGammaLSS, "predictor_third_rows", lambda *a, **kw: None)
    fam_ref = GeneralizedGammaLSS(parametrisation=form)
    model_ref = superglm.SuperLSS(
        fam_ref,
        getattr(fam_ref, first_helper)(superglm.s("x1", n_knots=6), superglm.s("x2", n_knots=6)),
        fam_ref.scale(superglm.s("x1", n_knots=5)),
        fam_ref.shape(),
        discrete=True,
    )
    model_ref.fit_reml(df, y)

    obj_c = float(model_compiled._model.fit_state.smoothing.objective)
    obj_r = float(model_ref._model.fit_state.smoothing.objective)
    assert abs(obj_c - obj_r) <= 1e-8 * max(1.0, abs(obj_r))
    p_c = model_compiled.predict_parameters(df.iloc[:200]).to_numpy()
    p_r = model_ref.predict_parameters(df.iloc[:200]).to_numpy()
    np.testing.assert_allclose(p_c, p_r, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("bound_kind", ["censored", "truncation"])
def test_gamma_ls_bounded_evaluate_natural_pools_blocks_bitwise_and_avoids_nesting(
    monkeypatch, bound_kind
):
    """GammaLS.evaluate_natural pools large bounded windows bitwise-identically across workers,
    respects max_memory, keeps shared-window deduplication, and never nests pools."""
    rng = np.random.default_rng(77 if bound_kind == "censored" else 88)
    n = 12_000
    mean = np.exp(1.5 + 0.6 * rng.normal(size=n))
    cv = np.exp(-0.6 + 0.3 * rng.normal(size=n))
    # Include very large shapes (uniform expansion branch: 1/cv^2 > 1e4).
    cv[:500] = 5e-3
    theta = np.column_stack([mean, cv])
    y = rng.gamma(1.0 / (cv * cv), mean * cv * cv)
    if bound_kind == "censored":
        obs = bounded_observation(
            ResponseBounds.from_arrays(
                np.full(n, -np.inf), np.full(n, np.inf), np.ones(n, dtype=np.int8)
            )
        )
    else:
        lo = np.minimum(y * 0.5, np.quantile(y, 0.25))
        obs = bounded_observation(
            ResponseBounds.from_arrays(lo, np.full(n, np.inf), np.zeros(n, dtype=np.int8))
        )

    family = GammaLS()
    plan = family.bind_likelihood(
        y,
        resolve_likelihood_weights(
            np.ones(n), n_observations=n, contract=WeightContract(semantics="prior")
        ),
        obs,
    )

    with parallel_config(n_jobs=1):
        serial = family.evaluate_natural(y, theta, plan, derivative_order=2)

    # Barrier proves two blocks run concurrently inside GammaLS.evaluate_natural at n_jobs=4.
    original = declared_bounds._gamma_window_jets
    barrier = threading.Barrier(2)
    meetings = [barrier, barrier]

    def concurrent_window(*args, **kwargs):
        if meetings:
            meetings.pop().wait(timeout=5)
        return original(*args, **kwargs)

    monkeypatch.setattr(declared_bounds, "_gamma_window_jets", concurrent_window)
    with parallel_config(n_jobs=4), fit_pool():
        pooled = family.evaluate_natural(y, theta, plan, derivative_order=2)
    assert not meetings
    np.testing.assert_array_equal(
        pooled.optimizing_log_likelihood.view(np.uint64),
        serial.optimizing_log_likelihood.view(np.uint64),
    )
    np.testing.assert_array_equal(pooled.score.view(np.uint64), serial.score.view(np.uint64))
    np.testing.assert_array_equal(
        pooled.hessian_packed.view(np.uint64), serial.hessian_packed.view(np.uint64)
    )
    np.testing.assert_array_equal(pooled.valid, serial.valid)

    # Inside an active pooled_for section, EVERY thread (workers AND caller) must run blocked_rows
    # serially without nesting a second crew or re-entering fit_pool.
    monkeypatch.setattr(declared_bounds, "_gamma_window_jets", original)
    local_calls = threading.local()

    def count_calls(lo_a, hi_a, th_a, w_a, **kw):
        bucket = getattr(local_calls, "sizes", None)
        if bucket is not None:
            bucket.append(len(lo_a))
        return original(lo_a, hi_a, th_a, w_a, **kw)

    monkeypatch.setattr(declared_bounds, "_gamma_window_jets", count_calls)
    with parallel_config(n_jobs=4), fit_pool():

        def inner_eval(_idx):
            local_calls.sizes = []
            family.evaluate_natural(y, theta, plan, derivative_order=0)
            return list(local_calls.sizes)

        results = pooled_for(inner_eval, list(range(8)), 1 << 12, long_items=True)
    assert len(results) == 8 and all(r == [n] for r in results)

    # Order-4 two-ended window workspace budgeting: intermediate max_memory admits 1 worker under
    # the conservative (16 + 14*4)=72 doubles/row estimate (where the old 44-double estimate admitted 2).
    local_calls.sizes = []
    # At block_rows=4096, order=4: old item_bytes = 4096*8*44 = 1.44 MiB (2 workers < 3.0 MiB);
    # new item_bytes = 4096*8*72 = 2.36 MiB (2 workers = 4.72 MiB > 3.0 MiB -> 1 worker!).
    with parallel_config(n_jobs=4, max_memory=3 << 20):
        declared_bounds.gamma_window_jets(
            np.full(n, 0.2),
            np.full(n, 8.0),
            theta,
            np.ones(n),
            order=4,
            block_rows=4096,
        )
    assert local_calls.sizes == [n]

    # Mixed E1 window parity: left-censored, narrow two-ended, mixed censored+truncated, order=1,
    # and _bounded_predictor_share at orders 3 and 4 across n_jobs=1 vs n_jobs=4.
    monkeypatch.setattr(declared_bounds, "_gamma_window_jets", original)
    mixed_side = np.zeros(n, dtype=np.int8)
    mixed_side[: n // 3] = -1  # left-censored
    mixed_side[n // 3 : 2 * n // 3] = 1  # right-censored
    mixed_lo = np.full(n, -np.inf)
    mixed_hi = np.full(n, np.inf)
    # 6,000 truncated rows (>= PARALLEL_MIN_ROWS=5,000) overlapping right-censored rows on
    # [n // 2 : 2 * n // 3], so both channels pool and mixed censored+truncated rows are tested.
    mixed_lo[n // 2 :] = y[n // 2 :] * 0.99  # narrow two-ended truncation
    mixed_hi[n // 2 :] = y[n // 2 :] * 1.01
    mixed_plan = family.bind_likelihood(
        y,
        resolve_likelihood_weights(
            np.ones(n), n_observations=n, contract=WeightContract(semantics="prior")
        ),
        bounded_observation(ResponseBounds.from_arrays(mixed_lo, mixed_hi, mixed_side)),
    )
    from superglm.distributional.families.gamma import _bounded_predictor_share

    eta = np.log(theta)
    with parallel_config(n_jobs=1):
        m1 = family.evaluate_natural(y, theta, mixed_plan, derivative_order=1)
        s3_1, v3_1 = _bounded_predictor_share(mixed_plan, eta, order=3)
        s4_1, v4_1 = _bounded_predictor_share(mixed_plan, eta, order=4)
    with parallel_config(n_jobs=4), fit_pool():
        m4 = family.evaluate_natural(y, theta, mixed_plan, derivative_order=1)
        s3_4, v3_4 = _bounded_predictor_share(mixed_plan, eta, order=3)
        s4_4, v4_4 = _bounded_predictor_share(mixed_plan, eta, order=4)
    np.testing.assert_array_equal(m4.score.view(np.uint64), m1.score.view(np.uint64))
    np.testing.assert_array_equal(v3_4, v3_1)
    np.testing.assert_array_equal(s3_4.view(np.uint64), s3_1.view(np.uint64))
    np.testing.assert_array_equal(v4_4, v4_1)
    np.testing.assert_array_equal(s4_4.view(np.uint64), s4_1.view(np.uint64))

    monkeypatch.setattr(declared_bounds, "_gamma_window_jets", count_calls)
    # Tight max_memory caps workers to 1 and runs as one serial call cleanly.
    local_calls.sizes = []
    with parallel_config(n_jobs=4, max_memory=1024):
        tight = family.evaluate_natural(y, theta, plan, derivative_order=2)
    assert local_calls.sizes == [n]
    np.testing.assert_array_equal(
        tight.optimizing_log_likelihood.view(np.uint64),
        serial.optimizing_log_likelihood.view(np.uint64),
    )

    # Shared windows (<= 16 distinct rows across n rows) still evaluate only distinct rows once.
    shared_y = np.tile(y[:2], n // 2)
    shared_theta = np.tile(theta[:2], (n // 2, 1))
    if bound_kind == "censored":
        shared_obs = bounded_observation(
            ResponseBounds.from_arrays(
                np.full(n, -np.inf), np.full(n, np.inf), np.ones(n, dtype=np.int8)
            )
        )
    else:
        shared_lo = np.tile(lo[:2], n // 2)
        shared_obs = bounded_observation(
            ResponseBounds.from_arrays(shared_lo, np.full(n, np.inf), np.zeros(n, dtype=np.int8))
        )
    shared_plan = family.bind_likelihood(
        shared_y,
        resolve_likelihood_weights(
            np.ones(n), n_observations=n, contract=WeightContract(semantics="prior")
        ),
        shared_obs,
    )
    local_calls.sizes = []
    with parallel_config(n_jobs=4), fit_pool():
        family.evaluate_natural(shared_y, shared_theta, shared_plan, derivative_order=2)
    assert local_calls.sizes == [2]

    # Chunk-level vs row-level routing: dense single-channel bounds with chunk_rows >= 5000
    # pool rows internally; small chunks (< 5000), sparse censoring, or split channels keep
    # chunk-level parallelism so multi-chunk fits never go 100% serial.
    from superglm.distributional.solver.chunks import _pools_rows

    assert _pools_rows(family, plan, n, chunk_rows=65_536) is True
    assert _pools_rows(family, plan, n, chunk_rows=8_000) is True
    assert _pools_rows(family, plan, n, chunk_rows=4_096) is False
    sparse_side = np.zeros(n, dtype=np.int8)
    sparse_side[: n // 10] = 1
    sparse_plan = family.bind_likelihood(
        y,
        resolve_likelihood_weights(
            np.ones(n), n_observations=n, contract=WeightContract(semantics="prior")
        ),
        bounded_observation(
            ResponseBounds.from_arrays(np.full(n, -np.inf), np.full(n, np.inf), sparse_side)
        ),
    )
    assert _pools_rows(family, sparse_plan, n, chunk_rows=8_000) is False
    assert _pools_rows(family, sparse_plan, n, chunk_rows=n) is True
    # 30% censored + 30% truncated: max channel is 30% < 50% -> keeps chunk-level pooling.
    split_side = np.zeros(n, dtype=np.int8)
    split_side[: (3 * n) // 10] = 1
    split_lo = np.full(n, -np.inf)
    split_lo[(3 * n) // 10 : (6 * n) // 10] = y[(3 * n) // 10 : (6 * n) // 10] * 0.5
    split_plan = family.bind_likelihood(
        y,
        resolve_likelihood_weights(
            np.ones(n), n_observations=n, contract=WeightContract(semantics="prior")
        ),
        bounded_observation(ResponseBounds.from_arrays(split_lo, np.full(n, np.inf), split_side)),
    )
    assert _pools_rows(family, split_plan, n, chunk_rows=8_000) is False


def _exact_direct_sum_logdet(roots, weights) -> Decimal:
    stacked = [[Fraction(float(v)) for v in row] for row in np.vstack(roots)]
    gram = [[sum(a * b for a, b in zip(r, s, strict=True)) for s in stacked] for r in stacked]
    det = Fraction(1)
    for i in range(len(gram)):
        pivot = next(j for j in range(i, len(gram)) if gram[j][i] != 0)
        if pivot != i:
            gram[i], gram[pivot] = gram[pivot], gram[i]
            det = -det
        det *= gram[i][i]
        for j in range(i + 1, len(gram)):
            factor = gram[j][i] / gram[i][i]
            gram[j] = [a - factor * b for a, b in zip(gram[j], gram[i], strict=True)]
    with localcontext() as ctx:
        ctx.prec = 60
        return (Decimal(det.numerator) / Decimal(det.denominator)).ln() + sum(
            len(root) * Decimal.from_float(float(w)).ln()
            for root, w in zip(roots, weights, strict=True)
        )


def test_direct_sum_summary_promotes_and_caches_certified_unit_with_invalidation(monkeypatch):
    """Multi-component direct sums evaluate unit geometry once, reuse certified evidence across
    weights, invalidate on copy/replace/pickle/mutation/precision, and skip overlapping pairs."""
    rng = np.random.default_rng(2026)
    null = rng.standard_normal((2, 9))
    wiggle = (10.0 ** np.linspace(0, -4, 7))[:, None] * rng.standard_normal((7, 9))
    support = _penalty_support_from_roots(
        [null, wiggle],
        resolution_limited=[False, False],
        input_error_bounds=[np.zeros_like(null), np.zeros_like(wiggle)],
    )
    assert support.rank == 9

    orig_geom = multi_penalty._evaluate_penalty_geometry
    geom_calls: list[tuple[float, ...]] = []

    def counted_geom(sup, lambdas, eps_rank, *, summary_only, _native_candidate=False):
        geom_calls.append(tuple(float(v) for v in lambdas))
        return orig_geom(
            sup, lambdas, eps_rank, summary_only=summary_only, _native_candidate=_native_candidate
        )

    monkeypatch.setattr(multi_penalty, "_evaluate_penalty_geometry", counted_geom)

    weight_list = [
        np.array([3.0, 7.0]),
        np.array([1.0, 1.0]),
        np.array([1e8, 1e-4]),
        np.array([1e-5, 1e6]),
        np.array([2.5, 0.25]),
    ]
    for w in weight_list:
        summary = multi_penalty._evaluate_penalty_summary(support, w)
        exact = _exact_direct_sum_logdet(support.component_roots, w)
        assert abs(Decimal.from_float(summary.logdet_s_plus) - exact) <= Decimal.from_float(
            summary._certificate.logdet_error
        )
        np.testing.assert_array_equal(summary.gradient, [2.0, 7.0])
        np.testing.assert_array_equal(summary.hessian, np.zeros((2, 2)))
        np.testing.assert_array_equal(summary._certificate.gradient_error, [0.0, 0.0])
        np.testing.assert_array_equal(summary._certificate.hessian_error, np.zeros((2, 2)))
        assert not summary.gradient.flags.writeable
        assert not summary.hessian.flags.writeable
    assert geom_calls == [(1.0, 1.0)]

    # Invalidation on copy, replace, pickle, changed eps_rank, precision, and in-place mutation.
    restored = pickle.loads(pickle.dumps(support))
    assert restored._direct_sum_unit_evidence is None
    for variant in (copy.copy(support), replace(support), restored):
        geom_calls.clear()
        multi_penalty._evaluate_penalty_summary(variant, np.array([2.0, 5.0]))
        assert geom_calls == [(1.0, 1.0)]

    geom_calls.clear()
    multi_penalty._evaluate_penalty_summary(support, np.array([2.0, 5.0]), eps_rank=1e-10)
    assert geom_calls == [(1.0, 1.0)]

    # Re-prime at default eps_rank, then mutate root in place -> must recompute.
    multi_penalty._evaluate_penalty_summary(support, np.array([2.0, 5.0]))
    geom_calls.clear()
    support.component_roots[0].setflags(write=True)
    support.component_roots[0][0, 0] += 0.25
    support.component_roots[0].setflags(write=False)
    multi_penalty._evaluate_penalty_summary(support, np.array([2.0, 5.0]))
    assert geom_calls == [(1.0, 1.0)]

    # Zero-weight face must NOT use direct-sum cache.
    geom_calls.clear()
    face_summary = multi_penalty._evaluate_penalty_summary(support, np.array([0.0, 5.0]))
    assert face_summary.rank == 7
    assert geom_calls == [(0.0, 5.0)]

    # Overlapping pair must NOT use direct-sum shortcut.
    overlap = _penalty_support_from_roots(
        [null, wiggle, wiggle[:2]],
        resolution_limited=[False, False, False],
        input_error_bounds=[np.zeros_like(null), np.zeros_like(wiggle), np.zeros_like(wiggle[:2])],
    )
    geom_calls.clear()
    ov_summary = multi_penalty._evaluate_penalty_summary(overlap, np.array([2.0, 3.0, 5.0]))
    assert geom_calls == [(2.0, 3.0, 5.0)]
    assert np.any(ov_summary.hessian != 0.0)

    # Failed unit geometry must NOT poison cache, and if the general route succeeds at lambda,
    # it still returns a valid summary with cache untouched.
    fresh = _penalty_support_from_roots(
        [null, wiggle],
        resolution_limited=[False, False],
        input_error_bounds=[np.zeros_like(null), np.zeros_like(wiggle)],
    )
    refused_calls: list[tuple[float, ...]] = []

    def fail_unit_only(sup, lambdas, eps_rank, *, summary_only, _native_candidate=False):
        vals = tuple(float(v) for v in lambdas)
        refused_calls.append(vals)
        if vals == (1.0, 1.0):
            raise PenaltyNumericalError("forced unit failure")
        return orig_geom(
            sup, lambdas, eps_rank, summary_only=summary_only, _native_candidate=_native_candidate
        )

    monkeypatch.setattr(multi_penalty, "_evaluate_penalty_geometry", fail_unit_only)
    fallback_summary = multi_penalty._evaluate_penalty_summary(fresh, np.array([2.0, 3.0]))
    assert refused_calls == [(1.0, 1.0), (2.0, 3.0)]
    assert fresh._direct_sum_unit_evidence is None
    assert math.isfinite(fallback_summary.logdet_s_plus)

    # Single-component extreme-exponent fallback: weighted inverse root overflows for
    # root=2**-530 and weight=2**-1000, while unit geometry + affine shift stays finite.
    monkeypatch.setattr(multi_penalty, "_evaluate_penalty_geometry", orig_geom)
    single_root = np.array([[2.0**-530]], dtype=np.float64)
    single_support = _penalty_support_from_roots(
        [single_root],
        resolution_limited=[False],
        input_error_bounds=[np.zeros_like(single_root)],
    )
    single_summary = multi_penalty._evaluate_penalty_summary(
        single_support, np.array([2.0**-1000], dtype=np.float64)
    )
    expected_logdet = -2060.0 * math.log(2.0)
    assert single_summary.logdet_s_plus == pytest.approx(expected_logdet, rel=1e-13)
    np.testing.assert_array_equal(single_summary.gradient, [1.0])
