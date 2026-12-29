"""The one-pass leverage route for the REML weight-derivative terms.

``reml_w_correction(leverage_hessian=True)`` forms the W(rho) gradient
correction and the outer Hessian's first-order cross terms from one pass of
solved rows ``H^-1 x_r`` (``reml/_leverage_rows.py``), in place of one
``p x p`` derivative Gram per smoothing parameter.  These tests pin its
values against the Gram route within a bound derived in the unit roundoff, on
both row producers, and its cost: one solved-row pass per REML iteration,
whatever the number of smoothing parameters.  A design of lookups reads its
leverages back from term-pair tables instead (``_group_matrix/_lookup_tables.py``,
``tests/test_reml_leverage_tables.py``); the solved-row tests here turn that
route off with ``_solved_rows_only``.  A structured factor reads them from its
augmented factor's row quadratic forms, pinned the same way against its
derivative operators.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest

import superglm.reml.direct as direct
import superglm.reml.w_derivatives as w_derivatives
from superglm import Categorical, FactorSmooth, Numeric, RandomEffect, Spline, SuperGLM
from superglm.distributions import Binomial, Poisson
from superglm.group_matrix import CategoricalGroupMatrix, DenseGroupMatrix, DesignMatrix
from superglm.links import LogitLink, LogLink
from superglm.reml._leverage_rows import reads_row_supports
from superglm.reml.penalty_algebra import (
    penalty_component_dense_matrix,
    penalty_component_matvec,
)
from superglm.solvers._structured.nested import (
    ProfiledNestedSchurFactor,
)
from superglm.solvers.pirls import PIRLSResult, REMLGeometrySummary
from superglm.types import GroupSlice, PenaltyComponent

_U = np.finfo(np.float64).eps / 2.0


def _gamma(k: int) -> float:
    return k * _U / (1.0 - k * _U)


def _solved_rows_only(monkeypatch) -> None:
    """Send the leverage route to the solved rows, as for a design that is not all lookups."""
    monkeypatch.setattr(w_derivatives, "lookup_plan", lambda *args, **kwargs: None)


def _poisson_frame(n: int, offset: float, seed: int = 31):
    rng = np.random.default_rng(seed)
    # Coarse covariates: every spline term has a small indexed support, so the
    # support route serves the design (one row of its tables per support row).
    frame = pd.DataFrame(
        {
            "a": np.round(rng.uniform(0.0, 1.0, n), 1),
            "b": np.round(rng.uniform(-2.0, 2.0, n), 1),
            "e": np.round(rng.uniform(0.0, 3.0, n), 1),
            "c": rng.integers(0, 5, n).astype(str),
            "d": rng.normal(offset, 4.0, n),
        }
    )
    eta = (
        -0.8
        + np.sin(3.0 * frame.a)
        + 0.25 * frame.b**2
        + 0.15 * (frame.c.astype(int) % 3)
        + 0.02 * (frame.d - offset)
        + 0.2 * np.cos(frame.e)
    )
    weights = rng.uniform(0.3, 1.0, n)
    y = rng.poisson(weights * np.exp(eta)) / weights
    return frame, y, weights


def _poisson_model(offset: float, n: int = 1500) -> SuperGLM:
    frame, y, weights = _poisson_frame(n, offset)
    return SuperGLM(
        family="poisson",
        features={
            "a": Spline(n_knots=6),
            "b": Spline(n_knots=6),
            "e": Spline(n_knots=5),
            "c": Categorical(),
            "d": Numeric(),
        },
        interactions=[("a", "b"), ("e", "c")],
        weight_semantics="frequency",
        discrete=False,
    ).fit_reml(frame, y, sample_weight=weights)


def _correction_inputs(model: SuperGLM) -> tuple[tuple, dict]:
    inverse = np.asarray(model._fit_inference_info["XtWX_inv"], dtype=np.float64)
    args = (model._dm, model._link, model._groups, model.result, inverse, model._reml_lambdas)
    kwargs = {
        "sample_weight": np.asarray(model._fit_weights, dtype=np.float64),
        "offset_arr": np.zeros(model._dm.n),
        "distribution": model._distribution,
        "reml_penalties": model._reml_penalties,
    }
    return args, kwargs


def _penalty_operands(dm, penalties, lambdas, beta) -> tuple[np.ndarray, np.ndarray]:
    """``S_i = lambda_i Omega_i`` stacked ``(p, p, m)`` and the directions ``s_j = S_j beta``."""
    p, m = dm.p, len(penalties)
    smoothing = np.zeros((p, p, m))
    penalty_rhs = np.zeros((p, m))
    for i, pc in enumerate(penalties):
        gm = dm.group_matrices[pc.group_index]
        smoothing[pc.group_sl, pc.group_sl, i] = lambdas[pc.name] * penalty_component_dense_matrix(
            pc, gm
        )
        penalty_rhs[pc.group_sl, i] = lambdas[pc.name] * penalty_component_matvec(
            pc, beta[pc.group_sl], gm
        )
    return smoothing, penalty_rhs


def _term_scales(
    magnitude, inverse, weight_derivative, penalty_rhs, smoothing, sum_w
) -> tuple[np.ndarray, np.ndarray]:
    """``E_j`` and ``F_ij`` of ``_rounding_bounds`` from the row magnitudes ``M_r``."""
    absolute_inverse = np.abs(inverse)
    weight_scale = np.abs(weight_derivative)[:, None] * (
        magnitude @ absolute_inverse @ np.abs(penalty_rhs)
    )
    leverage_scale = np.einsum("ij,jk,ik->i", magnitude, absolute_inverse, magnitude)
    gradient_scale = 0.5 * weight_scale.T @ (leverage_scale + 1.0 / sum_w)
    quadratic_scale = np.stack(
        [
            np.einsum(
                "ij,jk,ik->i",
                magnitude,
                absolute_inverse @ np.abs(smoothing[:, :, i]) @ absolute_inverse,
                magnitude,
            )
            for i in range(smoothing.shape[2])
        ],
        axis=1,
    )
    return gradient_scale, quadratic_scale.T @ weight_scale


def _rounding_bounds(
    model: SuperGLM, *, raw_centre_copies: int = 1, extra_roundings: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference terms from the Gram route and the bounds both routes keep, in ``u``.

    Each term is a sum over rows of products whose magnitudes the test forms
    from absolute values: with ``M_r = |x_r| + |c_raw|`` (the centred row, plus
    the centre on the indexed groups the support route reads raw),
    ``|a|_jr = |w'_r| M_r' |H^-1| |s_j|`` (the weight change and the scale of
    its rounding) and ``G_i = |H^-1| |S_i| |H^-1|``, the gradient term ``j`` is
    within ``gamma_K E_j`` of its exact value on either route, ``E_j = sum_r
    |a|_jr (M_r' |H^-1| M_r + 1/sum_w) / 2``, and the cross term ``P_ij`` within
    ``gamma_K F_ij``, ``F_ij = sum_r (M_r' G_i M_r) |a|_jr``: products, solves
    and sums of at most ``K = n + 4p + 16`` roundings along each chain (Higham
    2002, secs. 3.1, 3.5).  Two routes differ by at most twice that.  The
    table route reads a raw group's row and its centre as separate terms,
    ``|a_r| + |z|`` with ``|a_r| <= |x_r| + |c_raw|``, so it passes
    ``raw_centre_copies=2``, and adds its own row-sum count
    (``extra_roundings``, ``tests.test_reml_leverage_tables._count_roundings``).
    """
    args, kwargs = _correction_inputs(model)
    gradient, extra = w_derivatives.reml_w_correction(*args, **kwargs)
    dm, link, inverse = model._dm, model._link, args[4]
    penalties, lambdas = model._reml_penalties, model._reml_lambdas
    n, p, m = dm.n, dm.p, len(penalties)
    summary = model.result.reml_geometry
    dense = w_derivatives.dense_columns(dm)
    design = dm.toarray()
    centred = design - np.where(dense, design.mean(axis=0), np.asarray(summary.mean_x))
    magnitude = np.abs(centred) + raw_centre_copies * np.where(dense, 0.0, np.abs(summary.mean_x))
    eta = design @ model.result.beta + model.result.intercept
    mu = link.inverse(eta)
    weight_derivative = w_derivatives.compute_dW_deta(
        link, model._distribution, mu, eta, kwargs["sample_weight"]
    )
    smoothing, penalty_rhs = _penalty_operands(dm, penalties, lambdas, model.result.beta)
    gradient_scale, cross_scale = _term_scales(
        magnitude, inverse, weight_derivative, penalty_rhs, smoothing, summary.sum_w
    )
    k = n + 4 * p + 16 + extra_roundings
    hessian_terms = []
    for i in range(m):
        left = inverse @ smoothing[:, :, i]
        hessian_terms.append([float(np.sum(left * (inverse @ extra[j]).T)) for j in range(m)])
    cross = np.asarray(hessian_terms)
    reference_cross = -0.5 * (cross + cross.T)
    gradient_bound = 2.0 * _gamma(k) * gradient_scale
    cross_bound = _gamma(k) * (cross_scale + cross_scale.T)
    return gradient, reference_cross, gradient_bound, cross_bound


@pytest.fixture(scope="module")
def solved_row_fit():
    @cache
    def fit(offset):
        with pytest.MonkeyPatch.context() as patch:
            _solved_rows_only(patch)
            return _poisson_model(offset)

    return fit


@pytest.mark.parametrize("offset", [1.0e3, 1.0e9])
@pytest.mark.parametrize("producer", ["support", "chunked"])
def test_leverage_terms_match_derivative_grams_within_rounding(
    monkeypatch, producer, offset, solved_row_fit
):
    """Both row producers reproduce the Gram route's gradient and cross terms.

    The bound is in ``u`` (``_rounding_bounds``) and sharp: it is below a
    millionth of the terms, so a dropped or mis-weighted term fails it. The
    chunked producer reads the 1,500 rows in chunks of 97, sixteen chunks with
    a ragged last one, so a row dropped or counted twice at a chunk edge fails
    it too.
    """
    import superglm.reml._leverage_rows as leverage_rows
    import superglm.solvers.centered_system as centered_system

    _solved_rows_only(monkeypatch)
    model = solved_row_fit(offset)
    monkeypatch.setattr(centered_system, "_FACTOR_CHUNK_ROWS", 97)
    gradient, reference_cross, gradient_bound, cross_bound = _rounding_bounds(model)
    planned = []
    original_plan = leverage_rows._support_plan

    def plan(*args, **kwargs):
        result = original_plan(*args, **kwargs) if producer == "support" else None
        planned.append(result is not None)
        return result

    monkeypatch.setattr(leverage_rows, "_support_plan", plan)
    args, kwargs = _correction_inputs(model)
    leverage = w_derivatives.reml_w_correction(*args, leverage_hessian=True, **kwargs)

    assert planned == [producer == "support"]
    assert leverage is not None and leverage[1] is None
    assert np.all(np.abs(leverage[0] - gradient) <= gradient_bound)
    assert np.all(np.abs(leverage[2] - reference_cross) <= cross_bound)
    assert np.max(gradient_bound) < 1e-6 * np.max(np.abs(gradient))
    assert np.max(cross_bound) < 1e-6 * np.max(np.abs(reference_cross))


def test_solved_row_pass_is_bitwise_at_every_worker_count(monkeypatch, solved_row_fit):
    """The support route's blocks run on a pool and sum in row order: the same bits at any count.

    Small blocks make several independent jobs; the test records which
    threads formed them, so it fails if the pool never ran.
    """
    import threading

    import superglm.reml._leverage_rows as leverage_rows
    from superglm._parallel import parallel_config

    _solved_rows_only(monkeypatch)
    model = solved_row_fit(1.0e3)
    monkeypatch.setattr(leverage_rows, "_BLOCK_BYTES", 1)  # 256-row blocks
    threads: set[str] = set()
    original_block = leverage_rows._support_block

    def block(*args, **kwargs):
        threads.add(threading.current_thread().name)
        return original_block(*args, **kwargs)

    monkeypatch.setattr(leverage_rows, "_support_block", block)
    args, kwargs = _correction_inputs(model)
    results = {}
    for workers in (1, 2, 5):
        threads.clear()
        with parallel_config(n_jobs=workers):
            results[workers] = w_derivatives.reml_w_correction(
                *args, leverage_hessian=True, **kwargs
            )
        pooled = any(name.startswith("superglm-map") for name in threads)
        assert pooled == (workers > 1)
    for workers in (2, 5):
        assert results[workers][0].tobytes() == results[1][0].tobytes()
        assert results[workers][2].tobytes() == results[1][2].tobytes()


def test_a_pooled_block_forms_its_solved_rows_a_piece_at_a_time(monkeypatch):
    """A support-route job holds one piece of solved rows, never its whole block.

    The pool runs as many jobs as ``max_memory`` admits and each holds what it
    forms, so a whole ``rows x p`` block of solved rows per job multiplied the
    REML stop confirmation's peak memory by the worker count.  Each row is
    formed once, in pieces of at most ``_support_piece_rows`` rows, and the
    pool is charged one piece's copies, not the block's.  The terms keep the
    Gram route's rounding bound (``_rounding_bounds``) and the same bits at
    every worker count.  Mutation: one kernel call per block (the unpieced
    pass) fails the shape count and the charge.
    """
    import superglm.reml._leverage_rows as leverage_rows
    from superglm._parallel import parallel_config

    _solved_rows_only(monkeypatch)
    model = _poisson_model(1.0e3, n=4060)
    args, kwargs = _correction_inputs(model)
    n, p = model._dm.n, model._dm.p
    monkeypatch.setattr(leverage_rows, "_BLOCK_BYTES", 1)  # 256-row blocks
    formed: list[int] = []
    kernel = leverage_rows._solved_rows_and_leverages
    # Keep all serial views alive to distinguish reuse from the allocator
    # handing a fresh piece the same address.
    serial_pieces = []

    def counted(solved, *rest):
        formed.append(solved.shape[0])
        if workers == 1:
            serial_pieces.append(solved)
        return kernel(solved, *rest)

    monkeypatch.setattr(leverage_rows, "_solved_rows_and_leverages", counted)
    charged: list[int] = []
    pooled_map = w_derivatives.pooled_map

    def charged_map(fn, items, item_bytes):
        charged.append(item_bytes)
        return pooled_map(fn, items, item_bytes)

    monkeypatch.setattr(w_derivatives, "pooled_map", charged_map)
    monkeypatch.setattr(leverage_rows, "_PIECE_BYTES", 1, raising=False)  # 64-row pieces
    results = {}
    for workers in (1, 4, 16):
        formed.clear()
        with parallel_config(n_jobs=workers):
            results[workers] = w_derivatives.reml_w_correction(
                *args, leverage_hessian=True, **kwargs
            )
        assert sum(formed) == n  # every row once (Poisson log: every row has a weight derivative)
        assert max(formed) == 64 and len(formed) == 16 * 4
    assert charged and charged[-1] < 4 * 8 * 256 * p  # a block's copies were the charge
    for first in range(0, len(serial_pieces), 4):
        assert all(
            np.shares_memory(serial_pieces[first], other)
            for other in serial_pieces[first + 1 : first + 4]
        )
    for workers in (4, 16):
        assert results[workers][0].tobytes() == results[1][0].tobytes()
        assert results[workers][2].tobytes() == results[1][2].tobytes()
    gradient, reference_cross, gradient_bound, cross_bound = _rounding_bounds(model)
    assert np.all(np.abs(results[4][0] - gradient) <= gradient_bound)
    assert np.all(np.abs(results[4][2] - reference_cross) <= cross_bound)


def _wide_dense_case(n: int, width: int = 600, orders: tuple[int, ...] = (2,)) -> dict:
    """A ``width``-column dense group of cosines, three numeric columns and a categorical.

    A difference penalty of each order in ``orders`` on the wide group (the
    caller's dense-penalty products, one ``width`` wide each) and a ridge on
    each numeric column.  The inverse is any symmetric positive definite
    matrix: the test reads memory and bits, not values.
    """
    rng = np.random.default_rng(6203)
    u = rng.uniform(0.0, 1.0, n)
    wide = np.cos(np.pi * np.outer(u, np.arange(1, width + 1)))
    numeric = rng.normal(size=(n, 3))
    codes = rng.integers(0, 4, n)
    level = CategoricalGroupMatrix(np.where(codes == 3, -1, codes), 3)
    dense_groups = [DenseGroupMatrix(wide)] + [DenseGroupMatrix(numeric[:, [i]]) for i in range(3)]
    dm = DesignMatrix([*dense_groups, level], n=n, p=width + 6)
    p = dm.p
    design = np.column_stack((wide, numeric, level.toarray()))
    beta = rng.normal(scale=0.01, size=p)
    eta = design @ beta - 0.4
    link = LogLink()
    weights = link.inverse(eta)
    sum_w = float(np.sum(weights))
    mean_x = weights @ design / sum_w
    root = rng.normal(size=(p, p))
    inverse = root @ root.T / p + np.eye(p)
    ends = np.cumsum([0, width, 1, 1, 1, 3])
    names = ["wide", "x0", "x1", "x2", "lvl"]
    groups = [GroupSlice(name=name, start=ends[i], end=ends[i + 1]) for i, name in enumerate(names)]
    differences = {order: np.diff(np.eye(width), n=order, axis=0) for order in orders}
    wide_names = ["wide"] if len(orders) == 1 else [f"wide:{order}" for order in orders]
    penalties = [
        PenaltyComponent(
            name=name,
            group_name="wide",
            group_index=0,
            group_sl=groups[0].sl,
            omega_raw=None,
            omega_ssp=differences[order].T @ differences[order],
            penalty_kind="dense",
        )
        for name, order in zip(wide_names, orders, strict=True)
    ] + [
        PenaltyComponent(
            name=group.name,
            group_name=group.name,
            group_index=i,
            group_sl=group.sl,
            omega_raw=None,
            omega_ssp=None,
            penalty_kind="identity",
        )
        for i, group in enumerate(groups[1:4], start=1)
    ]
    result = PIRLSResult(
        beta=beta,
        intercept=-0.4,
        n_iter=1,
        deviance=0.0,
        converged=True,
        phi=1.0,
        effective_df=float(p),
        reml_geometry=REMLGeometrySummary(mean_x=mean_x, sum_w=sum_w, column_scale=np.ones(p)),
    )
    return {
        "dm": dm,
        "link": link,
        "groups": groups,
        "pirls_result": result,
        "XtWX_S_inv": inverse,
        "lambdas": {**dict.fromkeys(wide_names, 1.0), "x0": 2.0, "x1": 3.0, "x2": 0.5},
        "sample_weight": np.ones(n),
        "offset_arr": np.zeros(n),
        "distribution": Poisson(),
        "reml_penalties": penalties,
    }


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("width", [9, 23])
def test_four_penalties_on_the_same_columns_match_weighted_gram_traces(width):
    """Pin the gradient and cross traces for overlapping penalties on both product routes."""
    case = _wide_dense_case(90, width=width, orders=(1, 2, 3, 4))
    dm, result, inverse = case["dm"], case["pirls_result"], case["XtWX_S_inv"]
    geometry = result.reml_geometry
    design = dm.toarray()
    centred = design - geometry.mean_x
    w_prime = np.exp(design @ result.beta + result.intercept)
    smoothing, rhs = _penalty_operands(dm, case["reml_penalties"], case["lambdas"], result.beta)
    directions = -w_prime[:, None] * (centred @ (inverse @ rhs))
    grams = [centred.T @ (a[:, None] * centred) for a in directions.T]
    expected_gradient = 0.5 * (
        np.array([np.trace(inverse @ gram) for gram in grams])
        + directions.sum(axis=0) / geometry.sum_w
    )
    traces = np.array(
        [
            [np.trace(inverse @ s @ inverse @ gram) for gram in grams]
            for s in smoothing.transpose(2, 0, 1)
        ]
    )
    gradient, _, cross = w_derivatives.reml_w_correction(
        **case, leverage_hessian=True, lookup_tables=False
    )
    grad_scale, cross_scale = _term_scales(
        np.abs(centred) + np.abs(geometry.mean_x), inverse, w_prime, rhs, smoothing, geometry.sum_w
    )
    bound = _gamma(dm.n + 4 * dm.p + 16)
    assert np.all(np.abs(gradient - expected_gradient) <= 2 * bound * grad_scale)
    assert np.all(
        np.abs(cross + 0.5 * (traces + traces.T)) <= bound * (cross_scale + cross_scale.T)
    )


@pytest.mark.parametrize("orders", [(2,), (1, 2, 3, 4)], ids=["one_penalty", "four_penalties"])
def test_a_pooled_jobs_charge_covers_its_traced_peak(monkeypatch, orders):
    """The pool charges a job at least the memory it traces, dense centring and products included.

    The pool runs as many jobs as ``max_memory`` admits at the charge, so a
    charge below a job's peak lets the pass overrun the budget.  A wide dense
    group makes a job's dense values the larger part of what it holds: the
    test traces each job alone (``tracemalloc``, which counts numpy's arrays)
    and compares the charge with the least of three peaks, the job's own when
    another thread allocates (``_traced_memory``), then checks the pooled pass
    keeps the serial bits.  Blocks and pieces are scaled down together: three
    blocks of five pieces. Four difference penalties on the wide group
    (``Spline(kind="ps", m=(1, 2, 3, 4))``) must share their product workspace
    so three such jobs fit an 18 MiB pool budget. The old batched products
    cost over 7 MiB per job and admitted only two.
    """
    import tracemalloc

    import superglm.reml._leverage_rows as leverage_rows
    from superglm._parallel import parallel_config

    _solved_rows_only(monkeypatch)
    monkeypatch.setattr(leverage_rows, "_BLOCK_BYTES", 4 * 1024 * 1024)
    monkeypatch.setattr(leverage_rows, "_PIECE_BYTES", 1024 * 1024)
    case = _wide_dense_case(2560, orders=orders)
    p = case["dm"].p
    block_rows = leverage_rows._support_block_rows(p)
    assert -(-block_rows // leverage_rows._support_piece_rows(p)) == 5
    assert 2 * block_rows < case["dm"].n <= 3 * block_rows
    charged: list[int] = []
    peaks: list[int] = []
    pooled_map = w_derivatives.pooled_map

    def traced_map(fn, items, item_bytes):
        charged.append(item_bytes)
        for item in items:
            runs = []
            for _ in range(3):
                tracemalloc.reset_peak()
                held = tracemalloc.get_traced_memory()[0]
                part = fn(item)
                runs.append(tracemalloc.get_traced_memory()[1] - held)
            peaks.append(min(runs))
            yield part

    # The first pass also compiles or loads the kernel; trace a later one.
    with parallel_config(n_jobs=1):
        serial = w_derivatives.reml_w_correction(**case, leverage_hessian=True)
    monkeypatch.setattr(w_derivatives, "pooled_map", traced_map)
    tracemalloc.start()
    try:
        traced = w_derivatives.reml_w_correction(**case, leverage_hessian=True)
    finally:
        tracemalloc.stop()
    assert len(charged) == 1 and len(peaks) == 3
    assert max(peaks) <= charged[0]
    assert 3 * charged[0] <= 18 << 20
    monkeypatch.setattr(w_derivatives, "pooled_map", pooled_map)
    with parallel_config(n_jobs=3):
        pooled = w_derivatives.reml_w_correction(**case, leverage_hessian=True)
    for result in (traced, pooled):
        assert result[0].tobytes() == serial[0].tobytes()
        assert result[2].tobytes() == serial[2].tobytes()


def _outlier_case() -> dict:
    """A dense column with a ``1e200`` row that carries no weight, beside a categorical."""
    rng = np.random.default_rng(9411)
    n = 120
    columns = rng.normal(size=(n, 3))
    columns[0, 0] = 1.0e200
    sample_weight = np.ones(n)
    sample_weight[0] = 0.0
    codes = rng.integers(0, 4, n)
    level = CategoricalGroupMatrix(np.where(codes == 3, -1, codes), 3)
    beta = np.array([0.1, -0.07, 0.05, 0.2, -0.1, 0.05])
    link = LogLink()
    one_hot = level.toarray()
    eta = columns[:, :3] @ beta[:3] + one_hot @ beta[3:] - 0.4
    eta[0] = -0.4
    mu = link.inverse(eta)
    active = sample_weight > 0.0
    weights = sample_weight * mu
    sum_w = float(np.sum(weights[active]))
    design = np.column_stack((columns, one_hot))
    mean_x = np.sum(weights[active, None] * design[active], axis=0) / sum_w
    centred = design[active] - mean_x
    lambdas = {"x0": 1.0, "x1": 2.0, "x2": 3.0, "lvl": 0.5}
    penalty = np.diag([1.0, 2.0, 3.0, 0.5, 0.5, 0.5])
    inverse = np.linalg.inv(centred.T @ (weights[active, None] * centred) + penalty)
    groups = [GroupSlice(name=f"x{i}", start=i, end=i + 1) for i in range(3)]
    groups.append(GroupSlice(name="lvl", start=3, end=6))
    penalties = [
        PenaltyComponent(
            name=group.name,
            group_name=group.name,
            group_index=i,
            group_sl=group.sl,
            omega_raw=None,
            penalty_kind="identity",
        )
        for i, group in enumerate(groups)
    ]
    dm = DesignMatrix(
        [DenseGroupMatrix(columns[:, i : i + 1]) for i in range(3)] + [level], n=n, p=6
    )
    result = PIRLSResult(
        beta=beta,
        intercept=-0.4,
        n_iter=1,
        deviance=0.0,
        converged=True,
        phi=1.0,
        effective_df=6.0,
        reml_geometry=REMLGeometrySummary(
            mean_x=mean_x,
            sum_w=sum_w,
            column_scale=np.ones(6),
        ),
    )
    return {
        "dm": dm,
        "link": link,
        "groups": groups,
        "pirls_result": result,
        "XtWX_S_inv": inverse,
        "lambdas": lambdas,
        "sample_weight": sample_weight,
        "offset_arr": np.zeros(n),
        "distribution": Poisson(),
        "reml_penalties": penalties,
    }


@pytest.mark.parametrize("producer", ["support", "chunked", "tables"])
def test_leverage_route_never_forms_a_row_without_weight(monkeypatch, producer):
    """A ``1e200`` row with zero weight derivative must not overflow into the terms."""
    import superglm.reml._leverage_rows as leverage_rows

    if producer != "tables":
        _solved_rows_only(monkeypatch)
    if producer == "chunked":
        monkeypatch.setattr(leverage_rows, "_support_plan", lambda *args, **kwargs: None)
    case = _outlier_case()

    leverage = w_derivatives.reml_w_correction(**case, leverage_hessian=True)

    assert leverage is not None
    assert np.all(np.isfinite(leverage[0]))
    # The table route forms no per-row cross terms (``_lookup_tables``).
    assert (leverage[2] is None) == (producer == "tables")
    assert producer == "tables" or np.all(np.isfinite(leverage[2]))


def _count_row_passes(monkeypatch) -> dict:
    """Count W-correction calls, derivative Grams and solved-row passes during a fit."""
    counts = {"calls": 0, "grams": 0, "passes": 0}
    correction = direct.reml_w_correction

    def counted_correction(*args, **kwargs):
        counts["calls"] += 1
        return correction(*args, **kwargs)

    # every derivative Gram, beside a dense column or not, centres its signed moments once
    gram = w_derivatives._centered_signed_moments

    def counted_gram(*args, **kwargs):
        counts["grams"] += 1
        return gram(*args, **kwargs)

    passes = getattr(w_derivatives, "solved_row_blocks", None)

    def counted_passes(*args, **kwargs):
        counts["passes"] += 1
        return passes(*args, **kwargs)

    monkeypatch.setattr(direct, "reml_w_correction", counted_correction)
    monkeypatch.setattr(w_derivatives, "_centered_signed_moments", counted_gram)
    monkeypatch.setattr(w_derivatives, "solved_row_blocks", counted_passes)
    return counts


@pytest.mark.parametrize("pairs", [1, 2])
def test_weight_correction_makes_one_row_pass_per_reml_iteration(monkeypatch, pairs):
    """The cost model: one solved-row pass per REML iteration, no derivative Gram.

    The Gram route forms one ``p x p`` Gram per smoothing parameter per
    iteration (``m`` per call), so this fails there; here the count is the
    number of iterations whatever ``m`` is.
    """
    # A small fixture: admit it below the work bar that keeps cheap Grams.
    monkeypatch.setattr(direct, "_LEVERAGE_HESSIAN_MIN_GRAM_WORK", 0.0)
    _solved_rows_only(monkeypatch)
    counts = _count_row_passes(monkeypatch)
    frame, y, weights = _poisson_frame(1500, 1.0e3)
    interactions = [("a", "b"), ("e", "c")][:pairs]
    model = SuperGLM(
        family="poisson",
        features={
            "a": Spline(n_knots=6),
            "b": Spline(n_knots=6),
            "e": Spline(n_knots=5),
            "c": Categorical(),
            "d": Numeric(),
        },
        interactions=interactions,
        weight_semantics="frequency",
        discrete=False,
    ).fit_reml(frame, y, sample_weight=weights)

    assert len(model._reml_penalties) >= 4
    assert counts["calls"] >= 2
    assert counts["grams"] == 0
    assert counts["passes"] == counts["calls"]
    assert model._reml_profile["reml_w_correction_mode"] == "leverage_hessian"


def test_a_fit_whose_grams_are_cheap_keeps_them():
    """Below the work bar the exact first-order Hessian and its path are kept."""
    frame, y, weights = _poisson_frame(1500, 1.0e3)
    model = SuperGLM(
        family="poisson",
        features={
            "a": Spline(n_knots=6),
            "b": Spline(n_knots=6),
            "e": Spline(n_knots=5),
            "c": Categorical(),
            "d": Numeric(),
        },
        interactions=[("a", "b")],
        weight_semantics="frequency",
        discrete=False,
    ).fit_reml(frame, y, sample_weight=weights)

    m, n, p = len(model._reml_penalties), model._dm.n, model._dm.p
    assert m >= 4 and m * n * p * p < direct._LEVERAGE_HESSIAN_MIN_GRAM_WORK
    assert model._reml_profile["reml_w_correction_mode"] == "derivative_grams"


def _grouped_poisson_frame(n: int = 2000, grid: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """A Poisson response on ``x`` and ``z`` beside groupings of 6, 4 and 5 levels it ignores.

    ``grid`` puts ``x`` on a 0.1 grid, so its spline's rows repeat and the
    design reads row supports (``reads_row_supports``); off the grid the
    spline is a sparse basis, which reads none.
    """
    rng = np.random.default_rng(947)
    x = rng.uniform(-1.0, 1.0, n)
    frame = pd.DataFrame(
        {
            "x": np.round(x, 1) if grid else x,
            "z": rng.normal(size=n),
            "segment": [f"s{code}" for code in rng.integers(0, 6, n)],
            "region": [f"r{code}" for code in rng.integers(0, 4, n)],
            "branch": [f"b{code}" for code in rng.integers(0, 5, n)],
        }
    )
    eta = -0.2 + 0.3 * np.sin(2.0 * frame.x) + 0.1 * frame.z
    return frame, rng.poisson(np.exp(eta)).astype(np.float64)


def _random_effect_features() -> dict[str, Any]:
    return {
        "x": Spline(n_knots=5),
        "z": Numeric(),
        **{name: RandomEffect() for name in ("segment", "region", "branch")},
    }


@pytest.mark.parametrize(
    ("term", "mode", "direct_solve"),
    [
        ("random_effect", "leverage_tables", "gram"),
        ("random_effect", "leverage_tables", "structured"),
        # the dense solver's own route: the nested factor reads row forms, never the plan
        ("random_effect_solved_rows", "leverage_tables", "gram"),
        ("sparse_spline", "derivative_grams", "gram"),
        ("sparse_spline", "leverage_tables", "structured"),
        ("factor_smooth", "derivative_grams", "gram"),
        ("factor_smooth", "derivative_grams", "structured"),
    ],
)
def test_a_random_effect_takes_the_leverage_route_where_its_design_reads_row_supports(
    monkeypatch, term, mode, direct_solve
):
    """Check leverage-route selection above the work bar for random effects and factor smooths.

    Where the design supports row-table reads, both backends take the
    gradient-only Newton model: exact gradients every iteration and W(rho)
    cross terms at a candidate stop only.  The structured backend reads its
    augmented factor's row quadratic forms; the dense backend reads lookup
    tables, or solved rows under ``gradient_terms_only`` when no lookup plan
    exists (``random_effect_solved_rows``).  Beside a sparse spline basis,
    the dense solved-row pass costs ``n p^2`` and is dearer than block-sparse
    Grams, so the dense solver keeps derivative Grams while the nested factor
    still takes the leverage route because its row forms read only each row's
    own columns.  With a factor smooth alone, both solvers keep derivative
    Grams.  Mutations: without ``sparse_leverage`` the sparse spline and the
    factor smooth take the leverage route on the dense solver (the factor
    smooth's structured factor has no leverage route); without ``nested_leaf``
    the structured sparse spline keeps derivative Grams; without
    ``gradient_terms_only`` the dense solved rows form cross terms every
    iteration (``leverage_hessian``).
    """
    monkeypatch.setattr(direct, "_LEVERAGE_HESSIAN_MIN_GRAM_WORK", 0.0)
    if term == "random_effect_solved_rows":
        monkeypatch.setattr(w_derivatives, "lookup_plan", lambda dm: None)
    frame, y = _grouped_poisson_frame(grid=term != "sparse_spline")
    if term == "factor_smooth":
        features: dict[str, Any] = {"x": Spline(n_knots=5), "z": Numeric()}
        interactions = [FactorSmooth("x", group="segment", k=6)]
    else:
        features = _random_effect_features()
        interactions = []
    model = SuperGLM(
        family="poisson",
        features=features,
        interactions=interactions,
        selection_penalty=0.0,
        direct_solve=direct_solve,
    ).fit_reml(frame, y)

    assert len(model._reml_penalties) >= 4
    assert reads_row_supports(model._dm) == term.startswith("random_effect")
    assert model._reml_profile["direct_backend"] == direct_solve
    assert model._reml_profile["reml_w_correction_mode"] == mode


_REML_TOL = 1e-9  # NEWTON_REML_TOL_DEFAULT, passed explicitly so the bound below is its own


@pytest.mark.parametrize("direct_solve", ["gram", "structured"])
def test_the_leverage_route_does_not_read_the_machines_memory(monkeypatch, direct_solve):
    """A ``max_memory`` below the support tables' size leaves a random effect's REML route unchanged.

    The design alone decides the route (``reads_row_supports``, within the
    design's own table budget), and a design on the route forms its tables
    within that budget whatever ``max_memory`` says, so the constrained dense
    fit still reads them rather than solving rows in chunks.  The two fits take
    one path: the same route and iteration count, the objectives within
    ``tau (1 + |V|)``.  Mutations: the memory bar back in
    ``reads_row_supports`` sends the constrained fit to the derivative Grams;
    in ``_support_plan`` alone, it declines the tables.
    """
    from superglm.reml import _leverage_rows
    from superglm.reml.convergence import _score_scale

    monkeypatch.setattr(direct, "_LEVERAGE_HESSIAN_MIN_GRAM_WORK", 0.0)
    frame, y = _grouped_poisson_frame()

    def fit(max_memory) -> SuperGLM:
        return SuperGLM(
            family="poisson",
            features=_random_effect_features(),
            selection_penalty=0.0,
            direct_solve=direct_solve,
            max_memory=max_memory,
        ).fit_reml(frame, y, reml_tol=_REML_TOL)

    ample = fit("auto")
    dm = ample._dm
    tables = 8 * _leverage_rows._support_table_rows(dm) * dm.p
    plans: list[bool] = []
    support_plan = _leverage_rows._support_plan

    def recorded_plan(*args, **kwargs):
        plan = support_plan(*args, **kwargs)
        plans.append(plan is None)
        return plan

    monkeypatch.setattr(_leverage_rows, "_support_plan", recorded_plan)
    constrained = fit(4 * tables - 8)

    if direct_solve == "gram":
        assert 8 * _leverage_rows._support_table_rows(dm) * dm.p > (4 * tables - 8) // 4
        assert plans and not any(plans)
    for model in (ample, constrained):
        assert reads_row_supports(model._dm)
        assert model._reml_profile["direct_backend"] == direct_solve
        assert model._reml_profile["reml_w_correction_mode"] == "leverage_tables"
        assert model._reml_result.converged
    assert constrained._reml_result.n_reml_iter == ample._reml_result.n_reml_iter
    objective = ample._reml_result.objective
    assert abs(constrained._reml_result.objective - objective) <= _REML_TOL * _score_scale(
        objective
    )


def test_each_route_stops_where_the_other_route_is_stationary(monkeypatch):
    """Both routes stop at one stationary point, judged by the stopping rule itself.

    The exact REML engine has two certified exits, each a bar on the
    projected gradient with the directions it froze as flat zeroed:

    - ``score_objective_tolerance`` (``convergence.evaluate_reml_candidate``):
      below ``reml_tol * (1 + |V|)``, frozen directions masked by
      ``mask_frozen_stop_gradient``;
    - ``converged_at_precision`` (``convergence.classify_dead_feasible_exit``,
      a line search that rejected every trial): below ``max(1e-7, reml_tol) *
      (1 + |V|)``, or ``DECREMENT_GRADIENT_CEILING`` times that when the Newton
      decrement left is below the objective's resolution.

    Which exit a fit takes can turn on rounding in its last line search (it
    differs between OpenBLAS kernels), so the test reads the exit the fit took
    and applies that exit's bar.  The objective is no measure here: along a
    frozen direction it may still fall by up to the freeze bar, ``1e-7 * (1 +
    |V|)``, per unit of log-lambda.

    The leverage route (here the table read-back) leaves only Hessian terms
    out, so its gradient is the Gram route's.  Each fit's terminal candidate is therefore re-scored with
    the *other* route's weight correction, on the same PIRLS state, inverse
    and frozen set, and must pass the same bar.  Rounding between the routes
    is ``O(u)`` of the gradient terms (``test_leverage_terms_match_*``),
    orders below either bar.  A gradient that is wrong on either route moves
    that route's stationary point, and the other route's gradient there then
    misses the bar: halving the leverage route's gradient correction fails
    this test (the mutation run is recorded on PR #487).
    """
    from superglm.reml.convergence import (
        DECREMENT_GRADIENT_CEILING,
        FLAT_DIRECTION_FREEZE_FLOOR,
        _score_scale,
        mask_frozen_stop_gradient,
    )

    monkeypatch.setattr(direct, "_LEVERAGE_HESSIAN_MIN_GRAM_WORK", 0.0)
    frame, y, weights = _poisson_frame(1500, 1.0e3)
    correction = direct.reml_w_correction
    partial = direct.reml_direct_gradient

    def fit(leverage: bool) -> tuple[SuperGLM, dict]:
        last: dict = {}

        def recorded_correction(*args, **kwargs):
            kwargs["leverage_hessian"] = leverage and kwargs.get("leverage_hessian", False)
            last["correction"] = (args, dict(kwargs), correction(*args, **kwargs))
            return last["correction"][2]

        def recorded_partial(*args, **kwargs):
            last["partial"] = partial(*args, **kwargs)
            return last["partial"]

        monkeypatch.setattr(direct, "reml_w_correction", recorded_correction)
        monkeypatch.setattr(direct, "reml_direct_gradient", recorded_partial)
        monkeypatch.setattr(direct, "newton_step_resolved", lambda *_, **__: False)
        model = SuperGLM(
            family="poisson",
            features={
                "a": Spline(n_knots=6),
                "b": Spline(n_knots=6),
                "e": Spline(n_knots=5),
                "c": Categorical(),
                "d": Numeric(),
            },
            interactions=[("a", "b"), ("e", "c")],
            weight_semantics="frequency",
            discrete=False,
        ).fit_reml(frame, y, sample_weight=weights, reml_tol=_REML_TOL)
        return model, last

    for leverage in (True, False):
        model, last = fit(leverage)
        result = model._reml_result
        assert result.converged
        assert model._reml_profile["reml_w_correction_mode"] == (
            "leverage_tables" if leverage else "derivative_grams"
        )
        args, kwargs, own = last["correction"]
        swapped: dict[str, Any] = dict(kwargs)
        swapped["leverage_hessian"] = not leverage
        other = correction(*args, **swapped)
        assert own is not None and other is not None
        objective = float(result.objective_history[-1])
        scale = _score_scale(objective)
        frozen = np.asarray(model._reml_profile["reml_freeze_decision"]["frozen"])
        # Interior smoothing parameters, clear of both bounds REML clips log
        # lambda to (1e-6 and 1e10, ``reml/direct.py``): there the bound
        # projection is the identity, so the projected score is the score.
        rho = np.log(np.array([model._reml_lambdas[pc.name] for pc in model._reml_penalties]))
        assert np.all((rho > np.log(1e-6) + 0.01) & (rho < np.log(1e10) - 0.01))

        def stop_norm(
            weight_gradient: np.ndarray, *, exit: str = result.termination_reason
        ) -> float:
            gradient = last["partial"] + weight_gradient
            if exit == "score_objective_tolerance":
                stop = mask_frozen_stop_gradient(
                    gradient, frozen, objective=objective, tolerance=_REML_TOL
                )
            else:
                stop = np.where(frozen, 0.0, gradient)
            return float(np.max(np.abs(stop)))

        if result.termination_reason == "score_objective_tolerance":
            bar = _REML_TOL * scale
        else:
            assert result.termination_reason == "converged_at_precision"
            bar = max(FLAT_DIRECTION_FREEZE_FLOOR, _REML_TOL) * scale
            if stop_norm(own[0]) >= bar:  # the Newton-decrement arm
                bar *= DECREMENT_GRADIENT_CEILING
        assert stop_norm(own[0]) < bar
        assert stop_norm(other[0]) < bar


def test_a_row_without_weight_never_reaches_the_structured_row_forms(monkeypatch):
    """A ``1e200`` row with zero weight: the structured leverage route never forms it.

    The row's quadratic form overflows (the event, checked at the first call),
    and ``0 * inf`` made the gradient NaN and the fit raise.  The route skips
    rows without a weight derivative, the dense routes' rule
    (``test_leverage_route_never_forms_a_row_without_weight``), so every
    gradient is finite and the fit stops at the derivative-Gram fit's
    objective: within the stopping rule's ``tau (1 + |V|)``, plus the hold
    bar per unit of log lambda along any direction either fit held or clipped
    (``reml.convergence``, as ``tests/test_nested_structured_fit.py`` bounds a
    variance at its boundary).  Mutation: with every row formed the fit raises
    ``StructuredSolverError``.
    """
    from superglm.reml.convergence import _score_scale, hold_score_bar
    from superglm.solvers.centered_system import grouped_augmented_row_quadratic_forms

    frame, y = _grouped_poisson_frame()
    frame.loc[0, "z"] = 1.0e200
    weights = np.ones(len(y))
    weights[0] = 0.0
    correction = direct.reml_w_correction
    gradients: list[np.ndarray] = []
    overflows: list[bool] = []

    def recorded_correction(*args, **kwargs):
        result = correction(*args, **kwargs)
        dm, factor = args[0], args[4]
        if kwargs.get("leverage_hessian") and isinstance(factor, ProfiledNestedSchurFactor):
            if not overflows:
                with np.errstate(over="ignore", invalid="ignore"):
                    forms = grouped_augmented_row_quadratic_forms(
                        dm, factor.augmented_factor, weights
                    )
                overflows.append(not np.isfinite(forms[0]))
            gradients.append(result[0])
        return result

    def fit() -> SuperGLM:
        return SuperGLM(
            family="poisson",
            features=_random_effect_features(),
            selection_penalty=0.0,
            direct_solve="structured",
        ).fit_reml(frame, y, sample_weight=weights, reml_tol=_REML_TOL)

    with monkeypatch.context() as patch:
        patch.setattr(direct, "_LEVERAGE_MIN_PENALTIES", 99)
        gram = fit()
    monkeypatch.setattr(direct, "reml_w_correction", recorded_correction)
    leverage = fit()

    assert overflows == [True]
    assert gradients and all(np.all(np.isfinite(gradient)) for gradient in gradients)
    names = [pc.name for pc in gram._reml_penalties]
    flat = np.zeros(len(names), dtype=bool)
    rho = []
    for model, mode in ((gram, "derivative_grams"), (leverage, "leverage_tables")):
        profile = model._reml_profile
        assert profile["direct_backend"] == "structured"
        assert profile["reml_w_correction_mode"] == mode
        assert model._reml_result.converged
        rho.append(np.log([model._reml_lambdas[name] for name in names]))
        flat |= np.asarray(profile["reml_freeze_decision"]["frozen"], dtype=bool)
        flat |= (rho[-1] <= np.log(1e-6) + 1e-12) | (rho[-1] >= np.log(1e10) - 1e-12)
    objective = gram._reml_result.objective
    flat_change = float(np.sum(np.abs(rho[1] - rho[0])[flat]))
    hold_bar = hold_score_bar(objective, _REML_TOL)
    bound = _REML_TOL * _score_scale(objective) + hold_bar * flat_change
    assert abs(leverage._reml_result.objective - objective) <= bound


def _nested_iterate() -> tuple:
    """One logistic PIRLS iterate at fixed lambdas on a nested chain."""
    from superglm.model.reml_setup import collect_reml_groups
    from superglm.reml.penalty_algebra import build_penalty_context
    from superglm.solvers.irls_direct import fit_irls_direct
    from tests.test_nested_structured_fit import _fit, _response

    _, y, _, weight = _response("binomial")
    offset = np.zeros(len(y))
    held = {"x": 3.0, "crossed": 20.0, "make": 5.0, "model": 8.0, "variant": 20.0}
    model = _fit("binomial", "structured", lambdas=held)
    dm, groups, lambdas = model._dm, model._groups, dict(model._reml_lambdas)
    matrices = list(dm.group_matrices)
    penalties, _, _ = build_penalty_context(matrices, collect_reml_groups(groups, matrices))
    result, factor = fit_irls_direct(
        X=dm,
        y=y,
        weights=weight,
        family=Binomial(),
        link=LogitLink(),
        groups=groups,
        lambda2=lambdas,
        offset=offset,
        direct_solve="structured",
        reml_penalties=penalties,
        tol=1e-10,
        weight_semantics="prior",
    )
    return dm, groups, penalties, lambdas, result, factor, weight, offset


def test_the_nested_factor_takes_the_leverage_route_within_rounding(monkeypatch):
    """The nested factor's leverage route against the derivative operators at one PIRLS iterate.

    Its gradient reads each row's ``[1, x] H_aug^-1 [1, x]'`` from the
    augmented factor's row quadratic forms; the Gram route traces ``H^-1 C_j``
    through the factor.  Both are the exact gradient, evaluated from one factor
    by different recursions and from no explicit inverse (``1 / sum_w`` is
    the intercept's part of each row's form, nonzero in a logistic fit, whose
    weight derivative is not a multiple of its weight), so each term ``j``
    is within ``gamma_K kappa_s(H) E_j`` of it (``_rounding_bounds``' ``E_j``
    and ``K``, ``kappa_s`` the Jacobi-scaled condition number of ``H``), and
    the two within twice that.  The stop's cross terms (``lookup_tables=False``)
    are within ``gamma_K kappa_s(H) (F + F')`` of ``-(P + P') / 2`` formed from
    the materialised inverse and operators.  The row forms are read in chunks
    of 97 rows, so the rows span several chunks with a ragged last one.
    Mutations (each fails here): the row channel without its ``1 / sum_w``; the
    cross block read as ``[:m, :m]``; the rows after the first chunk dropped.
    """
    from superglm.solvers._structured import row_forms
    from superglm.solvers._structured.operators import (
        materialize_compact_operator,
    )

    dm, groups, penalties, lambdas, result, factor, weight, offset = _nested_iterate()
    monkeypatch.setattr(row_forms, "_CHUNK_ROWS", 97)
    assert dm.n > 2 * 97
    assert isinstance(factor, ProfiledNestedSchurFactor)
    args = (dm, LogitLink(), groups, result, factor, lambdas)
    kwargs = {
        "sample_weight": weight,
        "offset_arr": offset,
        "distribution": Binomial(),
        "reml_penalties": penalties,
    }
    gradient, operators = w_derivatives.reml_w_correction(*args, **kwargs)
    leverage = w_derivatives.reml_w_correction(*args, **kwargs, leverage_hessian=True)
    stop = w_derivatives.reml_w_correction(
        *args, **kwargs, leverage_hessian=True, lookup_tables=False
    )
    # the gradient-only Newton model, and the stop's cross terms in place of the operators
    assert leverage[1] is None and leverage[2] is None
    assert stop[1] is None and stop[2] is not None

    p, m = dm.p, len(penalties)
    inverse = factor.solve(np.eye(p))
    hessian = np.linalg.inv(inverse)
    jacobi = 1.0 / np.sqrt(np.abs(np.diag(hessian)))
    kappa = float(np.linalg.cond(jacobi[:, None] * hessian * jacobi[None, :]))
    smoothing, penalty_rhs = _penalty_operands(dm, penalties, lambdas, result.beta)
    eta = dm.matvec(result.beta) + result.intercept + offset
    weight_derivative = w_derivatives.compute_dW_deta(
        LogitLink(), Binomial(), LogitLink().inverse(eta), eta, weight
    )
    magnitude = np.abs(dm.toarray() - factor.mean_x)
    gradient_scale, cross_scale = _term_scales(
        magnitude, inverse, weight_derivative, penalty_rhs, smoothing, factor.sum_w
    )
    weight_operators = [inverse @ materialize_compact_operator(operators[j]) for j in range(m)]
    cross = np.array(
        [
            [float(np.sum((inverse @ smoothing[:, :, i]) * C.T)) for C in weight_operators]
            for i in range(m)
        ]
    )
    reference_cross = -0.5 * (cross + cross.T)
    rounding = _gamma(dm.n + 4 * p + 16) * kappa
    assert np.all(np.abs(leverage[0] - gradient) <= 2.0 * rounding * gradient_scale)
    assert np.all(np.abs(stop[2] - reference_cross) <= rounding * (cross_scale + cross_scale.T))
