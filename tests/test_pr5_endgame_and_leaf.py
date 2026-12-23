"""Adversarial regression tests for PR 5: endgame reuse, Arrow traces, and scalar leaf pipeline."""

from __future__ import annotations

import tracemalloc
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import superglm
from superglm._parallel import parallel_config
from superglm.distributional.smoothing import derivatives as derivatives_module
from superglm.distributional.solver.binned_rows import BinnedRows, binned_rows
from superglm.group_matrix import (
    DenseGroupMatrix,
    DesignMatrix,
    FactorSmoothGroupMatrix,
    RandomEffectGroupMatrix,
)
from superglm.solvers._structured import moments as moments_module
from superglm.solvers._structured.arrow import Arrow, decompose_arrow
from superglm.solvers._structured.layout import get_structured_layout
from superglm.types import GroupSlice


def _arrow_binned_lss_fixture():
    """Fit a small binned NB2 SuperLSS model with a shared RandomEffect (Arrow levels)."""
    rng = np.random.default_rng(17)
    n = 900
    n_levels = 40
    frame = pd.DataFrame(
        {
            "x": rng.uniform(0.0, 1.0, n),
            "g": rng.choice(["a", "b", "c"], n),
            "re_col": np.array([f"L{i}" for i in rng.integers(0, n_levels, n)]),
        }
    )
    mu = np.exp(-0.2 + 0.4 * np.sin(3.0 * frame["x"].to_numpy()))
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mu)).astype(np.float64)
    fam = superglm.NegativeBinomialLS()
    model = superglm.SuperLSS(
        fam,
        fam.mean(superglm.s("x", kind="cr", k=6), superglm.cat("g"), superglm.re("re_col")),
        fam.theta(superglm.s("x", kind="cr", k=5), superglm.re("re_col")),
        discrete=True,
    )
    model.fit_reml(frame, y)
    layout = model._model.fit_state.layout
    fit = model._model.fit_state.smoothing.terminal_fit
    tables = binned_rows(layout)
    assert tables is not None
    levels = tuple(
        slice(
            state.coefficient_slice.start + int(state.intercept_index is not None) + group.start,
            state.coefficient_slice.start + int(state.intercept_index is not None) + group.end,
        )
        for state in layout.predictors
        for group in state.groups
        if group.name == "re_col"
    )
    assert len(levels) == 2
    return layout, tables, fit, levels


def test_arrow_binned_crosses_reuses_direction_rows_without_duplicate_gather(monkeypatch) -> None:
    """Levels branch forms direction_rows once per batch and never duplicates via row_products."""
    layout, tables, fit, levels = _arrow_binned_lss_fixture()
    n = tables.n
    slices = tuple(state.coefficient_slice for state in layout.predictors)
    rng = np.random.default_rng(42)
    first = [rng.normal(scale=0.1, size=(n, 3)) for _ in range(len(slices))]
    count = 3
    directions = rng.normal(scale=0.05, size=(layout.n_coefficients, count))

    # Reference via _index_fits() = False (forces row_products fallback, kept = None).
    with mock.patch.object(BinnedRows, "_index_fits", return_value=False):
        ref_arrows, ref_kept, _ = derivatives_module._binned_crosses(
            layout, tables, first, directions, slices, levels=levels
        )
    assert isinstance(ref_arrows, list) and len(ref_arrows) == count and ref_kept is None

    # Full-batch reuse: direction_rows called ONCE (not twice); row_products called ONLY
    # inside direction_rows (K times), never directly per-direction in row_weights.
    dir_calls = []
    rp_calls = []
    orig_dir = BinnedRows.direction_rows
    orig_rp = BinnedRows.row_products

    def spy_dir(self, coeffs, sl):
        dir_calls.append(coeffs.shape[1])
        return orig_dir(self, coeffs, sl)

    def spy_rp(self, q, coeffs, **kw):
        rp_calls.append((q, coeffs.shape[1]))
        return orig_rp(self, q, coeffs, **kw)

    monkeypatch.setattr(BinnedRows, "direction_rows", spy_dir)
    monkeypatch.setattr(BinnedRows, "row_products", spy_rp)

    arrows, kept, _ = derivatives_module._binned_crosses(
        layout, tables, first, directions, slices, levels=levels
    )
    assert dir_calls == [count]
    # On unfixed master, row_weights called row_products(q, width=1) K*count times PLUS
    # direction_rows called it K times (width=count). Now width=1 calls must be ZERO.
    assert rp_calls == [(q, count) for q in range(len(slices))]
    assert kept is not None and kept.shape == (len(slices), n, count)
    for got, expected in zip(arrows, ref_arrows, strict=True):
        np.testing.assert_allclose(got.A, expected.A, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(got.C, expected.C, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(got.d, expected.d, rtol=1e-13, atol=1e-13)

    # Tight max_memory forces batch < count: direction_rows called in batches, kept is None.
    dir_calls.clear()
    rp_calls.clear()
    one_dir_bytes = 8 * n * len(slices)
    with parallel_config(max_memory=4 * one_dir_bytes + 1024):
        batched_arrows, batched_kept, _ = derivatives_module._binned_crosses(
            layout, tables, first, directions, slices, levels=levels
        )
    assert batched_kept is None
    assert dir_calls == [1, 1, 1]
    assert rp_calls == [(q, 1) for _ in range(count) for q in range(len(slices))]
    for got, expected in zip(batched_arrows, ref_arrows, strict=True):
        np.testing.assert_allclose(got.A, expected.A, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(got.d, expected.d, rtol=1e-13, atol=1e-13)

    # When joint_curvature declines, fall through to dense crosses without recomputing direction_rows.
    dir_calls.clear()
    with mock.patch.object(derivatives_module, "joint_curvature", return_value=None):
        crosses, fall_kept, _ = derivatives_module._binned_crosses(
            layout, tables, first, directions, slices, levels=levels
        )
    assert isinstance(crosses, np.ndarray) and crosses.shape == (
        count,
        layout.n_coefficients,
        layout.n_coefficients,
    )
    assert dir_calls == [count]
    assert fall_kept is not None


def test_arrow_inverse_product_traces_empty_and_multiworker_bitwise() -> None:
    """Empty sequence returns (0, 0); multi-matrix traces match dense oracle and are worker-invariant."""
    rng = np.random.default_rng(11)
    k, n_levels, border = 2, 18, 7
    width = border + k * n_levels
    starts = [border, border + n_levels]

    def make_arrow(spd: bool) -> Arrow:
        mat = rng.normal(scale=0.3, size=(border, border))
        A = mat.T @ mat + (5.0 * np.eye(border) if spd else 0.0)
        C = rng.normal(scale=0.2, size=(k, n_levels, border))
        d = np.zeros((k, n_levels, k))
        for lev in range(n_levels):
            b = rng.normal(scale=0.3, size=(k, k))
            d[:, lev, :] = b.T @ b + (4.0 * np.eye(k) if spd else 0.0)
        return Arrow.at(A, C, d, starts)

    base = make_arrow(spd=True)
    rank = decompose_arrow(base)
    assert rank is not None
    inv = rank.pseudo_inverse()

    empty = inv.product_traces([])
    assert isinstance(empty, np.ndarray) and empty.shape == (0, 0)

    others = [make_arrow(spd=False) for _ in range(6)]
    with parallel_config(n_jobs=1):
        one = inv.product_traces(others)
    with parallel_config(n_jobs=4):
        four = inv.product_traces(others)
    np.testing.assert_array_equal(one, four)

    dense_inv = np.asarray(inv)
    dense_others = [np.asarray(m) for m in others]
    expected = np.array(
        [[np.trace(dense_inv @ a @ dense_inv @ b) for b in dense_others] for a in dense_others]
    )
    np.testing.assert_allclose(four, expected, rtol=1e-12, atol=1e-12)
    assert width == dense_inv.shape[0]

    # Rectangular P from principal() (retaining 1 of 2 effects -> P.shape == (1, n_levels, 2)).
    principal_inv = inv.principal(slice(0, border + n_levels))
    assert principal_inv.P.shape == (1, n_levels, k)
    sub_arrows = [
        Arrow.at(
            m.A.copy(),
            m.C[:1].copy(),
            m.d[:1, :, :1].copy(),
            [border],
        )
        for m in others[:3]
    ]
    with parallel_config(n_jobs=1):
        p_one = principal_inv.product_traces(sub_arrows)
    with parallel_config(n_jobs=4):
        p_four = principal_inv.product_traces(sub_arrows)
    np.testing.assert_array_equal(p_one, p_four)
    dense_p_inv = np.asarray(principal_inv)
    dense_sub = [np.asarray(m) for m in sub_arrows]
    p_expected = np.array(
        [[np.trace(dense_p_inv @ a @ dense_p_inv @ b) for b in dense_sub] for a in dense_sub]
    )
    np.testing.assert_allclose(p_four, p_expected, rtol=1e-12, atol=1e-12)


def _large_leaf_case(
    *,
    n: int = 24_000,
    width: int = 32,
    leaves: int = 25,
    with_indicator: bool = True,
    curves: tuple[str, ...] = (),
):
    """Return ``(layout, matrices)`` for a nested layout exceeding ``_PIPELINE_MIN_ENTRIES``.

    ``curves`` appends four-level ``FactorSmooth`` border blocks: ``"fs"`` adds
    an unbinned (exact) sparse block, and ``"sz"`` adds a binned block.
    """
    rng = np.random.default_rng(23)
    leaf_codes = np.repeat(np.arange(leaves), n // leaves)
    if len(leaf_codes) < n:
        leaf_codes = np.concatenate((leaf_codes, np.full(n - len(leaf_codes), leaves - 1)))
    rng.shuffle(leaf_codes)
    X = rng.normal(size=(n, width))
    # Make columns 0 and 1 exact leaf constants (must stay exact zero in scatter/deviation).
    leaf_vals = rng.normal(size=(leaves, 2))
    X[:, :2] = leaf_vals[leaf_codes]
    matrices: list = [DenseGroupMatrix(X)]
    groups: list[GroupSlice] = [GroupSlice(name="dense", start=0, end=width, penalized=False)]
    offset = width
    if with_indicator:
        n_crossed = 12
        crossed_codes = rng.integers(0, n_crossed, size=n)
        matrices.append(RandomEffectGroupMatrix(crossed_codes, n_crossed))
        groups.append(
            GroupSlice(name="crossed", start=offset, end=offset + n_crossed, penalized=True)
        )
        offset += n_crossed
    for basis in curves:
        table, bins = rng.normal(size=(9, 3)), rng.integers(0, 9, n)
        block = FactorSmoothGroupMatrix(
            sp.csr_matrix(table[bins]) if basis == "fs" else table,
            rng.integers(0, 4, n),
            4,
            natural_map=np.eye(3),
            levels=tuple("abcd"),
            repeated_penalty_components=(("wiggle", np.eye(3)),),
            factor_basis=basis,
            bin_idx=None if basis == "fs" else bins,
        )
        matrices.append(block)
        end = offset + block.shape[1]
        groups.append(GroupSlice(name=basis, start=offset, end=end, penalized=True))
        offset = end
    matrices.append(RandomEffectGroupMatrix(leaf_codes, leaves))
    leaf_idx = len(matrices) - 1
    groups.append(GroupSlice(name="leaf", start=offset, end=offset + leaves, penalized=True))
    dm = DesignMatrix(matrices, n=n, p=offset + leaves)
    layout = get_structured_layout(
        dm, groups, dominant_group_index=leaf_idx, chain_group_indices=(leaf_idx,)
    )
    return layout, matrices


@pytest.mark.parametrize(
    ("with_indicator", "curves"),
    [(False, ()), (True, ()), (True, ("fs", "sz")), (False, ("sz",))],
)
def test_pipelined_leaf_pass_matches_serial_and_is_worker_invariant(
    monkeypatch, with_indicator, curves
) -> None:
    """Pipelined chunks match serial shifted sums bitwise and keep cut leaves, signs and zeros."""
    layout, matrices = _large_leaf_case(
        n=18_000, width=32, leaves=17, with_indicator=with_indicator, curves=curves
    )
    rng = np.random.default_rng(99)
    chunk_size = 2048  # 2048 * 32 = 65536 >= _PIPELINE_MIN_ENTRIES, 9 chunks with cut leaves
    weights = rng.exponential(size=18_000)
    # Inject exact zeros and negative weights to test signed_chunk + first-weighted reference.
    weights[::19] = 0.0
    weights[::23] *= -1.0
    rhs = rng.normal(size=18_000) * np.abs(weights)

    pipe_calls = []
    orig_pipe = moments_module._pipelined_leaf_chunks

    def spy_pipe(*args, **kwargs):
        pipe_calls.append(args[-2])  # workers
        return orig_pipe(*args, **kwargs)

    monkeypatch.setattr(moments_module, "_pipelined_leaf_chunks", spy_pipe)

    # Warm leaf kernels BEFORE any pipelined pass runs so a non-contiguous `means` layout
    # regression cannot hide behind an already-compiled signature.
    from superglm.solvers._structured import leaf_kernels

    leaf_kernels._warmup_leaf_kernels()
    seg_sigs_before = len(leaf_kernels._segment_means.signatures)
    ctr_sigs_before = len(leaf_kernels._center_rows_readonly.signatures)

    with parallel_config(n_jobs=1):
        s1, rhs1, w1 = moments_module._nested_pass(
            layout, matrices, weights, chunk_size=chunk_size, rhs=rhs
        )
    assert pipe_calls == []

    with parallel_config(n_jobs=2):
        s2, rhs2, w2 = moments_module._nested_pass(
            layout, matrices, weights, chunk_size=chunk_size, rhs=rhs
        )
    with parallel_config(n_jobs=4):
        s4, rhs4, w4 = moments_module._nested_pass(
            layout, matrices, weights, chunk_size=chunk_size, rhs=rhs
        )
    assert len(pipe_calls) == 2 and all(w > 1 for w in pipe_calls)

    # Shifted sums (rhs_dense, weight_dense) and leaf means MUST be bitwise identical to serial.
    np.testing.assert_array_equal(rhs2, rhs1)
    np.testing.assert_array_equal(rhs4, rhs1)
    np.testing.assert_array_equal(w2, w1)
    np.testing.assert_array_equal(w4, w1)
    np.testing.assert_array_equal(s2.weight, s1.weight)
    np.testing.assert_array_equal(s4.weight, s1.weight)
    np.testing.assert_array_equal(s2.mean, s1.mean)
    np.testing.assert_array_equal(s4.mean, s1.mean)

    # Across parallel worker counts (2 vs 4), every output is bitwise identical.
    np.testing.assert_array_equal(s2.within, s4.within)
    np.testing.assert_array_equal(s2.absolute, s4.absolute)
    np.testing.assert_array_equal(s2.deviation, s4.deviation)

    # Against serial syrk, within/absolute/deviation match to float64 rounding (within is scaled
    # by the Cauchy-Schwarz gross bound sqrt(abs_i * abs_j) because dsyrk vs dgemm rounding scales
    # with the uncancelled dot-product magnitude, not the cancelled net entry), and leaf-constant
    # columns (0, 1) stay exact zero.
    np.testing.assert_array_equal(s4.within[:2, :], 0.0)
    np.testing.assert_array_equal(s4.within[:, :2], 0.0)
    s_gross = np.maximum(np.sqrt(np.outer(s1.absolute, s1.absolute)), 1.0)
    assert np.max(np.abs(s4.within - s1.within) / s_gross) < 1e-12
    np.testing.assert_allclose(s4.absolute, s1.absolute, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s4.deviation, s1.deviation, rtol=1e-12, atol=1e-12)

    # Verify crossed-RE pipelined passes add zero extra signatures, keep `means` C-contiguous,
    # and never pass conditional _absent_levels (or _segment_means on signed passes) to pooled_for.
    # Omit _sparse_rows when no unbinned curve or sparse block is present: a
    # kernel no chunk calls is never compiled, and pooled_for starts no worker
    # threads until every listed kernel has compiled.
    seen_kernels: list[tuple] = []
    orig_pooled = moments_module.pooled_for

    def spy_pooled(fn, items, *args, **kwargs):
        seen_kernels.append(tuple(kwargs.get("kernels", ())))
        return orig_pooled(fn, items, *args, **kwargs)

    monkeypatch.setattr(moments_module, "pooled_for", spy_pooled)

    # Signed derivative pass about frozen data means preserves shared mean object and values.
    signed_w = rng.normal(size=18_000) * np.abs(weights)
    explicit_err = np.abs(signed_w) * 1.5 + 0.05
    with parallel_config(n_jobs=1):
        d1, _, dw1 = moments_module._nested_pass(
            layout,
            matrices,
            signed_w,
            mean=s1.mean,
            center=s1.center,
            chunk_size=chunk_size,
            error=explicit_err,
        )
    with parallel_config(n_jobs=4):
        d4, _, dw4 = moments_module._nested_pass(
            layout,
            matrices,
            signed_w,
            mean=s1.mean,
            center=s1.center,
            chunk_size=chunk_size,
            error=explicit_err,
        )
    assert d4.mean is s1.mean
    np.testing.assert_array_equal(dw4, dw1)
    np.testing.assert_array_equal(d4.within[:2, :], 0.0)
    np.testing.assert_array_equal(d4.deviation[:, :2], 0.0)
    d_gross = np.maximum(np.sqrt(np.outer(d1.absolute, d1.absolute)), 1.0)
    assert np.max(np.abs(d4.within - d1.within) / d_gross) < 1e-12
    np.testing.assert_allclose(d4.absolute, d1.absolute, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(d4.deviation, d1.deviation, rtol=1e-12, atol=1e-12)
    assert seen_kernels
    for ks in seen_kernels:
        assert leaf_kernels._absent_levels not in ks
        assert leaf_kernels._segment_means not in ks
        assert (leaf_kernels._sparse_rows in ks) is ("fs" in curves)
    assert len(leaf_kernels._segment_means.signatures) == seg_sigs_before
    assert len(leaf_kernels._center_rows_readonly.signatures) == ctr_sigs_before
    assert all(sig[6].layout == "C" for sig in leaf_kernels._center_rows_readonly.signatures)


def test_pipelined_leaf_pass_memory_is_capped_by_window_not_total_chunks(monkeypatch) -> None:
    """Peak traced memory scales with window slots (<= workers), not total chunk count."""
    n, width, leaves, chunk = 48_000, 32, 8, 2048  # 24 chunks, 2048 * 32 * 8 = 512 KiB/chunk
    layout, matrices = _large_leaf_case(n=n, width=width, leaves=leaves, with_indicator=False)
    weights = np.random.default_rng(7).exponential(size=n)
    # Warm layout caches and Numba signatures before tracing.
    with parallel_config(n_jobs=4):
        moments_module._nested_pass(layout, matrices, weights, chunk_size=chunk)

    seen_workers: list[int] = []
    orig_pipe = moments_module._pipelined_leaf_chunks

    def spy_pipe(*args, **kwargs):
        seen_workers.append(args[-2])
        return orig_pipe(*args, **kwargs)

    monkeypatch.setattr(moments_module, "_pipelined_leaf_chunks", spy_pipe)

    chunk_buf_bytes = chunk * width * 8
    # Cap max_memory so window <= 2 slots (4 buffers = 2 MiB), far below 24 chunks (~12 MiB).
    item_bytes = 2 * chunk_buf_bytes + 8 * width * width + leaves * width * 8
    tight_mem = 4 * (2 * item_bytes + 65_536)
    with parallel_config(n_jobs=4, max_memory=tight_mem):
        tracemalloc.start()
        try:
            moments_module._nested_pass(layout, matrices, weights, chunk_size=chunk)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert seen_workers == [2]
    # Peak must stay well below holding all 24 chunks at once (24 * 512 KiB = 12 MiB).
    assert peak < 12 * chunk_buf_bytes + 16 * n

    # Many short leaves + wide crossed indicators: item_bytes must charge chunk_mean and cap workers.
    rng = np.random.default_rng(123)
    n_short, w_short, n_leaves_short, n_ind = 16_384, 8, 8_192, 256
    leaf_codes = np.repeat(np.arange(n_leaves_short), 2)
    X_short = rng.normal(size=(n_short, w_short))
    ind_codes = rng.integers(0, n_ind, size=n_short)
    mats_short = [
        DenseGroupMatrix(X_short),
        RandomEffectGroupMatrix(ind_codes, n_ind),
        RandomEffectGroupMatrix(leaf_codes, n_leaves_short),
    ]
    grps_short = [
        GroupSlice(name="dense", start=0, end=w_short, penalized=False),
        GroupSlice(name="ind", start=w_short, end=w_short + n_ind, penalized=True),
        GroupSlice(
            name="leaf",
            start=w_short + n_ind,
            end=w_short + n_ind + n_leaves_short,
            penalized=True,
        ),
    ]
    dm_short = DesignMatrix(mats_short, n=n_short, p=w_short + n_ind + n_leaves_short)
    layout_short = get_structured_layout(
        dm_short, grps_short, dominant_group_index=2, chain_group_indices=(2,)
    )
    seen_workers.clear()
    # 20 MiB budget (quarter = 5 MiB) is well below ~18 MiB chunk_mean per 8192-row slot -> serial!
    with parallel_config(n_jobs=4, max_memory=20 << 20):
        moments_module._nested_pass(
            layout_short, mats_short, rng.exponential(size=n_short), chunk_size=8192
        )
    assert seen_workers == []


def test_pipelined_leaf_pass_multi_indicator_absent_levels_and_huge_leaf(monkeypatch) -> None:
    """Two crossed indicators (_crossed_blocks), cut pieces with absent crossed levels
    (_absent_pairs), whole-leaf chunks (huge leaf spanning >3 chunks), and all-zero pieces
    dispatch through the pipeline and match serial."""
    rng = np.random.default_rng(314)
    n, width, chunk = 16_384, 32, 2048
    # Leaf 0 spans 7,000 rows (> 3 chunks, so middle chunks are wholly inside leaf 0).
    leaf_codes = np.concatenate(
        (np.zeros(7_000, dtype=np.intp), rng.integers(1, 9, size=n - 7_000))
    )
    # Crossed indicator 1 only uses level 0 in the first half and level 1 in the second half of
    # leaf 0 -> cut pieces of leaf 0 deterministically have absent crossed levels in signed passes!
    c1 = np.zeros(n, dtype=np.intp)
    c1[3_500:7_000] = 1
    c1[7_000:] = rng.integers(0, 4, size=n - 7_000)
    c2 = rng.integers(0, 5, size=n, dtype=np.intp)
    X = rng.normal(size=(n, width))
    mats = [
        DenseGroupMatrix(X),
        RandomEffectGroupMatrix(c1, 4),
        RandomEffectGroupMatrix(c2, 5),
        RandomEffectGroupMatrix(leaf_codes, 9),
    ]
    grps = [
        GroupSlice(name="dense", start=0, end=width, penalized=False),
        GroupSlice(name="c1", start=width, end=width + 4, penalized=True),
        GroupSlice(name="c2", start=width + 4, end=width + 9, penalized=True),
        GroupSlice(name="leaf", start=width + 9, end=width + 18, penalized=True),
    ]
    dm = DesignMatrix(mats, n=n, p=width + 18)
    layout = get_structured_layout(dm, grps, dominant_group_index=3, chain_group_indices=(3,))
    weights = rng.exponential(size=n)
    weights[2_048:4_096] = 0.0  # all-zero chunk inside huge leaf 0

    pipe_calls: list[int] = []
    orig_pipe = moments_module._pipelined_leaf_chunks

    def spy_pipe(*args, **kwargs):
        pipe_calls.append(args[-2])
        return orig_pipe(*args, **kwargs)

    monkeypatch.setattr(moments_module, "_pipelined_leaf_chunks", spy_pipe)

    with parallel_config(n_jobs=1):
        s1, _, w1 = moments_module._nested_pass(layout, mats, weights, chunk_size=chunk)
    with parallel_config(n_jobs=2):
        s2, _, w2 = moments_module._nested_pass(layout, mats, weights, chunk_size=chunk)
    with parallel_config(n_jobs=4):
        s4, _, w4 = moments_module._nested_pass(layout, mats, weights, chunk_size=chunk)
    np.testing.assert_array_equal(s4.mean, s1.mean)
    np.testing.assert_array_equal(w4, w1)
    np.testing.assert_array_equal(s4.within, s2.within)
    np.testing.assert_array_equal(s4.absolute, s2.absolute)
    # Compare dgemm (_root_scatter_dot) against serial dsyrk (_root_scatter) relative to the
    # Cauchy-Schwarz gross sum sqrt(abs_i * abs_j), not the cancelled net entry.
    s_gross = np.maximum(np.sqrt(np.outer(s1.absolute, s1.absolute)), 1.0)
    assert np.max(np.abs(s4.within - s1.within) / s_gross) < 1e-12
    np.testing.assert_allclose(s4.absolute, s1.absolute, rtol=1e-12, atol=1e-12)

    signed_w = rng.normal(size=n)
    with parallel_config(n_jobs=1):
        d1, _, dw1 = moments_module._nested_pass(
            layout, mats, signed_w, mean=s1.mean, center=s1.center, chunk_size=chunk
        )
    with parallel_config(n_jobs=2):
        d2, _, dw2 = moments_module._nested_pass(
            layout, mats, signed_w, mean=s1.mean, center=s1.center, chunk_size=chunk
        )
    with parallel_config(n_jobs=4):
        d4, _, dw4 = moments_module._nested_pass(
            layout, mats, signed_w, mean=s1.mean, center=s1.center, chunk_size=chunk
        )
    assert len(pipe_calls) == 4 and all(w > 1 for w in pipe_calls)
    np.testing.assert_array_equal(dw4, dw1)
    np.testing.assert_array_equal(dw4, dw2)
    np.testing.assert_array_equal(d4.within, d2.within)
    np.testing.assert_array_equal(d4.deviation, d2.deviation)
    np.testing.assert_array_equal(d4.absolute, d2.absolute)
    d_gross = np.maximum(np.sqrt(np.outer(d1.absolute, d1.absolute)), 1.0)
    assert np.max(np.abs(d4.within - d1.within) / d_gross) < 1e-12
    np.testing.assert_allclose(d4.deviation, d1.deviation, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(d4.absolute, d1.absolute, rtol=1e-12, atol=1e-12)
