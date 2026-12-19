"""Single-consumer 2D scalar histograms are not retained in ``_BlockWeightCache._hist2d``."""

from __future__ import annotations

import threading

import numpy as np
import pytest
import scipy.sparse as sp

import superglm._group_matrix._group_matrix_algebra as algebra
from superglm._group_matrix._block_queue import block_queue_config
from superglm._group_matrix._cross_matrix_execution import CrossMatrixExecutionPlan
from superglm._group_matrix._group_matrix_centered import try_raw_moment_centering
from superglm._group_matrix._group_matrix_execution import MatrixExecutionPlan
from superglm.group_matrix import (
    DenseGroupMatrix,
    DesignMatrix,
    DiscretizedSSPGroupMatrix,
    DiscretizedTensorGroupMatrix,
    SparseSSPGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)


def _assert_bitwise(actual, expected) -> None:
    actual = np.ascontiguousarray(np.asarray(actual))
    expected = np.ascontiguousarray(np.asarray(expected))
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert np.array_equal(actual.view(np.uint8), expected.view(np.uint8))


def _support_group(
    rng: np.random.Generator,
    n: int,
    n_bins: int,
    width: int = 4,
    *,
    bin_idx: np.ndarray | None = None,
    cls=SupportCompressedSSPGroupMatrix,
):
    idx = rng.integers(0, n_bins, size=n, dtype=np.intp) if bin_idx is None else bin_idx
    B = rng.normal(size=(n_bins, width))
    R_inv = np.eye(width) + 0.05 * rng.normal(size=(width, width))
    return cls(B, R_inv, idx)


def _track_hist2d(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    stats = {"calls": 0, "max_live_entries": 0}
    lock = threading.Lock()
    original = algebra._BlockWeightCache.disc_disc_hist

    def tracked(self, idx_a, idx_b, W, n_a, n_b):
        result = original(self, idx_a, idx_b, W, n_a, n_b)
        with lock:
            stats["calls"] += 1
            stats["max_live_entries"] = max(stats["max_live_entries"], len(self._hist2d))
        return result

    monkeypatch.setattr(algebra._BlockWeightCache, "disc_disc_hist", tracked)
    return stats


def _plain_retained_moments(
    plan: MatrixExecutionPlan, W: np.ndarray, *, rhs=(), include_xtw=False, signed=False
):
    """Reference assembly using an unconfigured cache that retains every histogram."""
    return plan._moments_prevalidated(
        W, rhs=rhs, include_xtw=include_xtw, signed=signed, _cache=algebra._BlockWeightCache()
    )


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    "entry", ["moments", "signed_gram", "raw_moment_centering", "fixed_support"]
)
def test_single_consumer_symmetric_assembly_releases_histograms_serial_and_pooled(
    monkeypatch: pytest.MonkeyPatch, workers: int, entry: str
) -> None:
    rng = np.random.default_rng(1001)
    # Large enough for try_raw_moment_centering (n * p >= 100_000) when requested.
    n = 6_000 if entry == "raw_moment_centering" else 400
    g0 = _support_group(rng, n, 23, 5)
    g1 = _support_group(rng, n, 29, 5)
    g2 = _support_group(rng, n, 31, 5)
    dense = DenseGroupMatrix(rng.normal(size=(n, 2)))
    sparse_ssp = SparseSSPGroupMatrix(
        sp.csr_matrix(rng.normal(size=(n, 4)) * (rng.random((n, 4)) < 0.4)),
        np.eye(4),
    )
    groups = [g0, g1, g2, dense, sparse_ssp]
    dm = DesignMatrix(groups, n=n, p=sum(g.shape[1] for g in groups))
    plan = dm.execution_plan
    W = rng.uniform(0.2, 2.0, size=n)
    Wz = rng.normal(size=n)

    expected = _plain_retained_moments(
        plan,
        W,
        rhs=(Wz,) if entry in ("moments", "raw_moment_centering") else (),
        include_xtw=entry in ("moments", "raw_moment_centering", "fixed_support"),
        signed=entry in ("signed_gram", "fixed_support"),
    )

    stats = _track_hist2d(monkeypatch)
    profile: dict[str, float | int] = {}
    with block_queue_config(workers=workers, min_cost=0):
        if entry == "moments":
            actual = plan.moments(W, rhs=(Wz,), include_xtw=True, profile=profile)
            _assert_bitwise(actual.gram, expected.gram)
            _assert_bitwise(actual.xtw, expected.xtw)
            _assert_bitwise(actual.xt_rhs[0], expected.xt_rhs[0])
            assert profile["block_hist2d_builds"] == 3
            assert profile.get("block_hist2d_reuses", 0) == 0
        elif entry == "signed_gram":
            actual = plan.moments(W, signed=True, profile=profile)
            _assert_bitwise(actual.gram, expected.gram)
            assert profile["block_hist2d_builds"] == 3
            assert profile.get("block_hist2d_reuses", 0) == 0
        elif entry == "raw_moment_centering":
            centered = try_raw_moment_centering(dm=dm, W=W, weighted_z=Wz, sum_w=float(np.sum(W)))
            assert centered is not None
            mean_x, centered_gram, centered_rhs = centered
            expected_mean = expected.xtw / float(np.sum(W))
            expected_cg = expected.gram - np.outer(expected.xtw, expected_mean)
            expected_cg = 0.5 * (expected_cg + expected_cg.T)
            expected_rhs = expected.xt_rhs[0] - expected_mean * float(np.sum(Wz))
            _assert_bitwise(mean_x, expected_mean)
            _assert_bitwise(centered_gram, expected_cg)
            _assert_bitwise(centered_rhs, expected_rhs)
        else:
            owner = plan._fixed_support_cache()
            assert owner is not None
            actual = plan._signed_moments_fixed_support(W, owner)
            _assert_bitwise(actual.gram, expected.gram)
            _assert_bitwise(actual.xtw, expected.xtw)

    assert stats["calls"] == 3
    assert stats["max_live_entries"] == 0


@pytest.mark.parametrize("workers", [1, 2])
def test_mixed_shared_and_distinct_producers_retains_only_shared_pairs(
    monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    rng = np.random.default_rng(1002)
    # Large enough for total task cost to exceed _TINY_COST so workers=2 actually pools.
    n = 15_000
    shared_idx = rng.integers(0, 19, size=n, dtype=np.intp)
    # g0 and g1 share shared_idx:
    # - (g0, g1) is the sole cross pair for (shared_idx, shared_idx) -> single-consumer, not retained.
    # - (g0, g2) and (g1, g2) share (shared_idx, idx_b) -> retained & reused once.
    # - (g0, g3) and (g1, g3) share (shared_idx, idx_c) -> retained & reused once.
    # - (g2, g3) is unique -> single-consumer, not retained.
    g0 = _support_group(rng, n, 19, 4, bin_idx=shared_idx)
    g1 = _support_group(rng, n, 19, 3, bin_idx=shared_idx)
    g2 = _support_group(rng, n, 23, 4)
    g3 = _support_group(rng, n, 29, 4)
    plan = MatrixExecutionPlan([g0, g1, g2, g3], n=n, ordinary_tabmat=False)
    W = rng.uniform(0.1, 2.5, size=n)

    expected = _plain_retained_moments(plan, W, include_xtw=True)

    stats = _track_hist2d(monkeypatch)
    profile: dict[str, float | int] = {}
    with block_queue_config(workers=workers, min_cost=0):
        actual = plan.moments(W, include_xtw=True, profile=profile)

    _assert_bitwise(actual.gram, expected.gram)
    _assert_bitwise(actual.xtw, expected.xtw)
    assert profile.get("block_pool_workers", 1) == workers
    assert stats["calls"] == 6
    assert profile["block_hist2d_builds"] == 4
    assert profile["block_hist2d_reuses"] == 2
    assert stats["max_live_entries"] == 2


def test_three_shared_index_producers_retain_self_pair_while_releasing_unique_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(1003)
    n = 450
    shared_idx = rng.integers(0, 17, size=n, dtype=np.intp)
    g0 = _support_group(rng, n, 17, 3, bin_idx=shared_idx)
    g1 = _support_group(rng, n, 17, 3, bin_idx=shared_idx)
    g2 = _support_group(rng, n, 17, 3, bin_idx=shared_idx)
    g3 = _support_group(rng, n, 21, 3)
    g4 = _support_group(rng, n, 23, 3)
    plan = MatrixExecutionPlan([g0, g1, g2, g3, g4], n=n, ordinary_tabmat=False)
    W = rng.uniform(0.3, 1.7, size=n)

    expected = _plain_retained_moments(plan, W)

    stats = _track_hist2d(monkeypatch)
    profile: dict[str, float | int] = {}
    actual = plan.moments(W, profile=profile)

    _assert_bitwise(actual.gram, expected.gram)
    # 10 total pairs:
    # - (shared, shared) x3 -> 1 build, 2 reuses (retained)
    # - (shared, g3) x3 -> 1 build, 2 reuses (retained)
    # - (shared, g4) x3 -> 1 build, 2 reuses (retained)
    # - (g3, g4) x1 -> 1 build, 0 reuses (NOT retained)
    assert stats["calls"] == 10
    assert profile["block_hist2d_builds"] == 4
    assert profile["block_hist2d_reuses"] == 6
    assert stats["max_live_entries"] == 3


def test_cross_matrix_reverse_key_retains_while_distinct_pairs_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(1004)
    n = 360
    gA = _support_group(rng, n, 13, 3, cls=DiscretizedSSPGroupMatrix)
    gB = _support_group(rng, n, 17, 3, cls=DiscretizedSSPGroupMatrix)
    gC = _support_group(rng, n, 19, 3, cls=DiscretizedSSPGroupMatrix)
    gD = _support_group(rng, n, 23, 3, cls=DiscretizedSSPGroupMatrix)

    left = MatrixExecutionPlan([gA, gB, gC], n=n, ordinary_tabmat=False)
    right = MatrixExecutionPlan([gB, gA, gD], n=n, ordinary_tabmat=False)
    cross_plan = CrossMatrixExecutionPlan(left, right)
    W = rng.normal(size=n)

    # Plain reference without retention filtering.
    ref_cache = algebra._BlockWeightCache()
    expected = np.zeros(cross_plan.shape, dtype=np.float64)
    for pair, lg, rg in cross_plan._pair_entries:
        expected[pair.left.columns, pair.right.columns] = algebra._cross_gram(
            lg, rg, W, ref_cache, None, (pair.left.index, pair.right.index)
        )

    stats = _track_hist2d(monkeypatch)
    profile: dict[str, float | int] = {}
    actual = cross_plan.cross_moment(W, profile=profile)

    _assert_bitwise(actual, expected)
    # Only (gA, gB) / (gB, gA) share an unordered index pair (reverse key);
    # the other 7 cross pairs each have 1 consumer and must not enter _hist2d.
    assert stats["calls"] == 9
    assert profile["block_hist2d_builds"] == 8
    assert profile["block_hist2d_reuses"] == 1
    assert stats["max_live_entries"] == 1


def test_mutated_bin_idx_between_assemblies_updates_retention_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(1005)
    n = 300
    g0 = _support_group(rng, n, 15, 3)
    g1 = _support_group(rng, n, 15, 3)
    g2 = _support_group(rng, n, 19, 3)
    plan = MatrixExecutionPlan([g0, g1, g2], n=n, ordinary_tabmat=False)
    W = rng.uniform(0.2, 2.0, size=n)

    # Before mutation: all 3 bin_idx arrays are distinct -> 0 retained entries.
    stats1 = _track_hist2d(monkeypatch)
    p1: dict[str, float | int] = {}
    m1 = plan.moments(W, profile=p1)
    assert stats1["max_live_entries"] == 0
    assert p1["block_hist2d_builds"] == 3
    assert p1.get("block_hist2d_reuses", 0) == 0

    # Mutate g1.bin_idx in place so g0 and g1 now share bin_idx.
    g1.bin_idx = g0.bin_idx
    expected2 = _plain_retained_moments(plan, W)

    stats2 = _track_hist2d(monkeypatch)
    p2: dict[str, float | int] = {}
    m2 = plan.moments(W, profile=p2)
    _assert_bitwise(m2.gram, expected2.gram)
    assert not np.array_equal(m1.gram, m2.gram)
    # Now (g0, g2) and (g1, g2) share the histogram while (g0, g1) stays single-consumer.
    assert p2["block_hist2d_builds"] == 2
    assert p2["block_hist2d_reuses"] == 1
    assert stats2["max_live_entries"] == 1


def test_tensor_own_margin_grids_retained_while_unrelated_pairs_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(1006)
    n = 240
    n1, n2 = 7, 6
    idx1 = rng.integers(0, n1, size=n, dtype=np.intp)
    idx2 = rng.integers(0, n2, size=n, dtype=np.intp)
    B1 = rng.normal(size=(n1, 3))
    B2 = rng.normal(size=(n2, 2))
    pair_codes = idx1 * n2 + idx2
    observed_codes, pair_idx = np.unique(pair_codes, return_inverse=True)
    B_joint = (B1[observed_codes // n2, :, None] * B2[observed_codes % n2, None, :]).reshape(
        len(observed_codes), 6
    )
    main1 = DiscretizedSSPGroupMatrix(rng.normal(size=(n1, 4)), np.eye(4), idx1)
    main2 = DiscretizedSSPGroupMatrix(rng.normal(size=(n2, 5)), np.eye(5), idx2)
    tensor = DiscretizedTensorGroupMatrix(
        B1, B2, idx1, idx2, B_joint, np.eye(6), pair_idx.astype(np.intp), tensor_id=42
    )
    main3 = _support_group(rng, n, 11, 3)
    main4 = _support_group(rng, n, 13, 3)
    plan = MatrixExecutionPlan([main1, main2, tensor, main3, main4], n=n, ordinary_tabmat=False)
    W = rng.uniform(0.2, 1.8, size=n)
    Wz = rng.normal(size=n)

    expected = _plain_retained_moments(plan, W, rhs=(Wz,), include_xtw=True)

    stats = _track_hist2d(monkeypatch)
    profile: dict[str, float | int] = {}
    actual = plan.moments(W, rhs=(Wz,), include_xtw=True, profile=profile)

    _assert_bitwise(actual.gram, expected.gram)
    _assert_bitwise(actual.xtw, expected.xtw)
    _assert_bitwise(actual.xt_rhs[0], expected.xt_rhs[0])
    # Only the tensor's (idx1, idx2) grids (W and Wz) enter _hist2d; the 5 unrelated
    # disc-disc pairs (main1/main2/main3/main4) stay out of _hist2d.
    assert stats["max_live_entries"] == 2
    assert profile["block_hist2d_reuses"] == 2


def test_custom_subclass_and_mismatched_n_bins_fall_back_to_full_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CustomSupport(SupportCompressedSSPGroupMatrix):
        pass

    rng = np.random.default_rng(1007)
    n = 120
    g0 = _support_group(rng, n, 11, 3)
    g1 = _support_group(rng, n, 13, 3)
    g_custom = _support_group(rng, n, 17, 3, cls=CustomSupport)
    W = rng.uniform(0.2, 1.5, size=n)

    # Built-in single-consumer pair releases its histogram from _hist2d.
    stats_builtin = _track_hist2d(monkeypatch)
    MatrixExecutionPlan([g0, g1], n=n, ordinary_tabmat=False).moments(W)
    assert stats_builtin["calls"] == 1
    assert stats_builtin["max_live_entries"] == 0

    # Custom subclass plan falls back safely to full retention in _hist2d.
    stats_custom = _track_hist2d(monkeypatch)
    MatrixExecutionPlan([g0, g_custom], n=n, ordinary_tabmat=False).moments(W)
    assert stats_custom["calls"] == 1
    assert stats_custom["max_live_entries"] == 1

    # Mismatched n_bins after mutation also falls back safely to full retention in cross plans.
    g1.n_bins = 99
    stats_mismatch = _track_hist2d(monkeypatch)
    CrossMatrixExecutionPlan(
        MatrixExecutionPlan([g0], n=n, ordinary_tabmat=False),
        MatrixExecutionPlan([g1], n=n, ordinary_tabmat=False),
    ).cross_moment(W)
    assert stats_mismatch["calls"] == 1
    assert stats_mismatch["max_live_entries"] == 1


def test_batched_channels_keep_multichannel_hist_while_fixed_support_releases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(1008)
    n = 300
    g0 = _support_group(rng, n, 13, 3)
    g1 = _support_group(rng, n, 17, 3)
    plan = MatrixExecutionPlan([g0, g1], n=n, ordinary_tabmat=False)
    W0 = rng.normal(size=n)
    W1 = rng.normal(size=n)

    # Single-direction fixed-support call releases the single-consumer histogram.
    owner = plan._fixed_support_cache()
    assert owner is not None
    stats = _track_hist2d(monkeypatch)
    single0 = plan._signed_moments_fixed_support(W0, owner)
    single1 = plan._signed_moments_fixed_support(W1, owner)
    assert stats["calls"] == 2
    assert stats["max_live_entries"] == 0

    # Multi-channel batched call must still dispatch to _weighted_hist_channels and match bitwise.
    batched_calls = 0
    real_batch = algebra._weighted_hist_channels

    def counted_batch(*args, **kwargs):
        nonlocal batched_calls
        batched_calls += 1
        return real_batch(*args, **kwargs)

    monkeypatch.setattr(algebra, "_weighted_hist_channels", counted_batch)
    batched = plan._signed_moments_channels([W0, W1], owner)
    assert batched_calls >= 1
    _assert_bitwise(batched[0].gram, single0.gram)
    _assert_bitwise(batched[1].gram, single1.gram)
    _assert_bitwise(batched[0].xtw, single0.xtw)
    _assert_bitwise(batched[1].xtw, single1.xtw)
