"""Adversarial regression tests for fit-owned bounded raw GEMM (PR 4)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from superglm._group_matrix._group_matrix_centered import (
    RawMomentRejection,
    try_raw_moment_centering,
)
from superglm._parallel import parallel_config, retained_bytes
from superglm.distributions import Gaussian
from superglm.group_matrix import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    DesignMatrix,
    SparseGroupMatrix,
    SparseSSPGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)
from superglm.links import IdentityLink
from superglm.solvers.centered_system import TabmatCenteringState, build_centered_system
from superglm.solvers.irls_direct import fit_irls_direct
from superglm.types import GroupSlice


def _make_mixed_lossless_design(n: int = 3_000, seed: int = 404) -> DesignMatrix:
    """Eligible mixed lossless design (G >= 4, p >= 32, n*p >= 100_000) hitting raw_moment."""
    rng = np.random.default_rng(seed)
    gms = []
    # Two SparseSSPGroupMatrix blocks (width 9 each)
    for _ in range(2):
        k = 10
        rows = np.repeat(np.arange(n), 4)
        cols = (rng.integers(0, k - 3, size=n)[:, None] + np.arange(4)).ravel()
        vals = np.tile([0.125, 0.375, 0.375, 0.125], n)
        B = sp.csr_matrix((vals, (rows, cols)), shape=(n, k))
        R_inv = np.eye(k, k - 1) - 1.0 / k
        gms.append(SparseSSPGroupMatrix(B, R_inv))
    # Two SupportCompressedSSPGroupMatrix blocks (width 9 each, centered columns)
    for _ in range(2):
        k = 10
        n_bins = min(n, 400)
        B_unique = rng.normal(scale=0.5, size=(n_bins, k))
        B_unique -= B_unique.mean(axis=0, keepdims=True)
        R_inv = np.eye(k, k - 1)
        bin_idx = rng.integers(0, n_bins, size=n, dtype=np.intp)
        gms.append(SupportCompressedSSPGroupMatrix(B_unique, R_inv, bin_idx))
    # One CategoricalGroupMatrix (width 3)
    codes = rng.integers(0, 4, size=n, dtype=np.intp)
    gms.append(CategoricalGroupMatrix(codes, n_levels=3))
    # One SparseGroupMatrix (width 2)
    s_data = rng.normal(size=(n, 2))
    s_data -= s_data.mean(axis=0, keepdims=True)
    gms.append(SparseGroupMatrix(sp.csr_matrix(s_data)))
    p = sum(gm.shape[1] for gm in gms)
    assert p == 41 and n * p >= 100_000
    return DesignMatrix(gms, n=n, p=p)


def _raw_gemm_api():
    from superglm._group_matrix._raw_gemm import (
        _RAW_GEMM_CACHE,
        _RawGemmCache,
        raw_gemm_cache_scope,
        try_raw_gemm_moments,
    )

    return _RAW_GEMM_CACHE, _RawGemmCache, raw_gemm_cache_scope, try_raw_gemm_moments


def test_fit_irls_direct_uses_bounded_raw_gemm_and_matches_chunked():
    """Standalone fit_irls_direct dispatches bounded raw GEMM on eligible lossless designs and releases it."""
    dm = _make_mixed_lossless_design(n=3_000, seed=419)
    rng = np.random.default_rng(420)
    groups = []
    off = 0
    for idx, gm in enumerate(dm.group_matrices):
        w = gm.shape[1]
        groups.append(GroupSlice(name=f"g{idx}", start=off, end=off + w))
        off += w
    y = 0.5 + dm.matvec(rng.normal(scale=0.05, size=dm.p)) + rng.normal(scale=0.1, size=dm.n)
    fit_prof: dict = {}
    res, _ = fit_irls_direct(
        X=dm,
        y=y,
        weights=np.ones(dm.n),
        family=Gaussian(),
        link=IdentityLink(),
        groups=groups,
        lambda2=0.1,
        S_override=0.1 * np.eye(dm.p),
        profile=fit_prof,
        compute_rank_info=False,
        weight_semantics="frequency",
    )
    assert res.converged is True
    assert fit_prof.get("centered_raw_gemm_hits", 0) >= 1
    assert fit_prof.get("centered_raw_gemm_builds", 0) == 1
    assert fit_prof.get("centered_raw_gemm_retained_bytes", 0) == 8 * dm.n * dm.p
    assert retained_bytes() == 0

    # Matches the memory-refused fallback path closely.
    ref_prof: dict = {}
    with parallel_config(n_jobs=1, max_memory="256K"):
        ref, _ = fit_irls_direct(
            X=dm,
            y=y,
            weights=np.ones(dm.n),
            family=Gaussian(),
            link=IdentityLink(),
            groups=groups,
            lambda2=0.1,
            S_override=0.1 * np.eye(dm.p),
            profile=ref_prof,
            compute_rank_info=False,
            weight_semantics="frequency",
        )
    assert ref_prof.get("centered_raw_gemm_hits", 0) == 0
    np.testing.assert_allclose(res.beta, ref.beta, rtol=1e-11, atol=1e-11)
    assert res.intercept == pytest.approx(ref.intercept, rel=1e-11, abs=1e-11)


def test_bounded_raw_gemm_dispatches_and_matches_chunked_for_unit_and_weighted():
    """Fit-owned raw GEMM serves mixed lossless designs, matches chunked centering, and clears on exit."""
    _RAW_GEMM_CACHE, _, raw_gemm_cache_scope, _ = _raw_gemm_api()
    dm = _make_mixed_lossless_design()
    rng = np.random.default_rng(405)
    z = rng.normal(size=dm.n)
    penalty = np.zeros((dm.p, dm.p))

    # One-shot call outside any fit scope must not build or retain a raw GEMM matrix.
    one_shot_profile: dict = {}
    W_unit = np.ones(dm.n, dtype=np.float64)
    build_centered_system(dm=dm, W=W_unit, z_off=z, penalty=penalty, profile=one_shot_profile)
    assert one_shot_profile.get("centered_raw_gemm_hits", 0) == 0
    assert _RAW_GEMM_CACHE.get() is None

    # Inside fit scope: unit weights (fast path) + general weights with exact zeros and -0.0.
    W_var = rng.uniform(0.2, 2.5, size=dm.n)
    W_var[:25] = 0.0
    W_var[25:30] = -0.0
    profile: dict = {}
    with raw_gemm_cache_scope() as cache:
        sys_unit = build_centered_system(dm=dm, W=W_unit, z_off=z, penalty=penalty, profile=profile)
        sys_var = build_centered_system(dm=dm, W=W_var, z_off=z, penalty=penalty, profile=profile)
        assert cache.retained_bytes() == 8 * dm.n * dm.p
        assert retained_bytes() >= 8 * dm.n * dm.p

    # Cleared deterministically when the fit scope exits.
    assert _RAW_GEMM_CACHE.get() is None
    assert cache.retained_bytes() == 0
    assert retained_bytes() == 0

    assert profile["centered_raw_gemm_hits"] == 2
    assert profile["centered_raw_gemm_builds"] == 1
    assert profile["centered_raw_gemm_retained_bytes"] == 8 * dm.n * dm.p

    for got, W in ((sys_unit, W_unit), (sys_var, W_var)):
        want = build_centered_system(dm=dm, W=W, z_off=z, penalty=penalty, _force_chunked=True)
        np.testing.assert_array_equal(got.data_gram, got.data_gram.T)
        np.testing.assert_allclose(got.mean_x, want.mean_x, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(got.data_gram, want.data_gram, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(got.rhs, want.rhs, rtol=1e-11, atol=1e-11)


def test_raw_gemm_cache_invalidates_on_in_place_mutations_and_layout_swaps():
    """In-place buffer mutations, aliases, transpose views and sparse format swaps invalidate the cache."""
    _, _, raw_gemm_cache_scope, try_raw_gemm_moments = _raw_gemm_api()
    dm = _make_mixed_lossless_design(n=3_000, seed=406)
    rng = np.random.default_rng(407)
    W = rng.uniform(0.3, 2.0, size=dm.n)
    wz = rng.normal(size=dm.n)
    profile: dict = {}

    def _reference_gram() -> np.ndarray:
        X_ref = dm.toarray()
        return X_ref.T @ (W[:, None] * X_ref)

    with raw_gemm_cache_scope():
        g0, _, _ = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz, profile=profile)
        assert profile["centered_raw_gemm_builds"] == 1
        np.testing.assert_allclose(g0, _reference_gram(), rtol=1e-12, atol=1e-12)

        # 1. Hit with unchanged buffers does not rebuild.
        g0_hit, _, _ = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz, profile=profile)
        assert profile["centered_raw_gemm_builds"] == 1
        np.testing.assert_array_equal(g0_hit, g0)

        # 2. Mutate SparseSSPGroupMatrix.B.data in place through an alias view.
        ssp = dm.group_matrices[0]
        assert type(ssp) is SparseSSPGroupMatrix
        alias_data = ssp.B.data[:]
        alias_data[0] += 5.0
        g1, _, _ = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz, profile=profile)
        assert profile["centered_raw_gemm_builds"] == 2
        assert not np.allclose(g1, g0)
        np.testing.assert_allclose(g1, _reference_gram(), rtol=1e-12, atol=1e-12)

        # 2b. Mutate SparseSSPGroupMatrix.R_inv in place.
        ssp.R_inv[0, 0] += 3.0
        g1b, _, _ = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz, profile=profile)
        assert profile["centered_raw_gemm_builds"] == 3
        np.testing.assert_allclose(g1b, _reference_gram(), rtol=1e-12, atol=1e-12)

        # 3. Mutate SupportCompressedSSPGroupMatrix.B_unique, R_inv and bin_idx in place.
        sc = dm.group_matrices[2]
        assert type(sc) is SupportCompressedSSPGroupMatrix
        sc.B_unique[0, 0] += 4.0
        g2, _, _ = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz, profile=profile)
        assert profile["centered_raw_gemm_builds"] == 4
        np.testing.assert_allclose(g2, _reference_gram(), rtol=1e-12, atol=1e-12)

        sc.R_inv[0, 0] += 2.0
        g2b, _, _ = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz, profile=profile)
        assert profile["centered_raw_gemm_builds"] == 5
        np.testing.assert_allclose(g2b, _reference_gram(), rtol=1e-12, atol=1e-12)

        sc.bin_idx[0] = (int(sc.bin_idx[0]) + 1) % sc.n_bins
        g3, _, _ = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz, profile=profile)
        assert profile["centered_raw_gemm_builds"] == 6
        np.testing.assert_allclose(g3, _reference_gram(), rtol=1e-12, atol=1e-12)

        # 4. Mutate CategoricalGroupMatrix.codes and SparseGroupMatrix.M.data in place.
        cat = dm.group_matrices[4]
        assert type(cat) is CategoricalGroupMatrix
        cat.codes[0] = (int(cat.codes[0]) + 1) % (cat.n_levels + 1)
        g4, _, _ = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz, profile=profile)
        assert profile["centered_raw_gemm_builds"] == 7
        np.testing.assert_allclose(g4, _reference_gram(), rtol=1e-12, atol=1e-12)

        spg = dm.group_matrices[5]
        assert type(spg) is SparseGroupMatrix
        spg.M.data[0] += 7.0
        g5, _, _ = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz, profile=profile)
        assert profile["centered_raw_gemm_builds"] == 8
        np.testing.assert_allclose(g5, _reference_gram(), rtol=1e-12, atol=1e-12)

        # 4b. Mutate sparse structure (indices/indptr) in place on both SparseSSP and SparseGroup.
        ssp.B.indices[0] = (int(ssp.B.indices[0]) + 1) % ssp.B.shape[1]
        g5b, _, _ = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz, profile=profile)
        assert profile["centered_raw_gemm_builds"] == 9
        np.testing.assert_allclose(g5b, _reference_gram(), rtol=1e-12, atol=1e-12)

        spg.M.indices[0] = 1 - int(spg.M.indices[0])
        g5c, _, _ = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz, profile=profile)
        assert profile["centered_raw_gemm_builds"] == 10
        np.testing.assert_allclose(g5c, _reference_gram(), rtol=1e-12, atol=1e-12)

        # 5. Swap a square R_inv to its Fortran-order transpose view (same bytes, new layout).
        sq_base = np.eye(sc.B_unique.shape[1], dtype=np.float64)
        sq_base[0, 1] = 2.0
        sc_sq = SupportCompressedSSPGroupMatrix(sc.B_unique.copy(), sq_base, sc.bin_idx.copy())
        dm_sq = DesignMatrix([sc_sq, *dm.group_matrices[1:]], n=dm.n, p=dm.p + 1)
        g_sq0, _, _ = try_raw_gemm_moments(dm=dm_sq, W=W, weighted_z=wz, profile=profile)
        b_before = profile["centered_raw_gemm_builds"]
        sc_sq.R_inv = sq_base.T  # F-contiguous view sharing memory with sq_base
        g_sq1, _, _ = try_raw_gemm_moments(dm=dm_sq, W=W, weighted_z=wz, profile=profile)
        assert profile["centered_raw_gemm_builds"] == b_before + 1
        assert not np.allclose(g_sq1, g_sq0)
        X_sq = dm_sq.toarray()
        np.testing.assert_allclose(g_sq1, X_sq.T @ (W[:, None] * X_sq), rtol=1e-12, atol=1e-12)


def test_raw_gemm_single_slot_bounded_retention_across_rebuilds():
    """Replacing R_inv across rebuilt designs never retains more than one raw array."""
    _, _, raw_gemm_cache_scope, try_raw_gemm_moments = _raw_gemm_api()
    dm = _make_mixed_lossless_design(n=3_000, seed=408)
    rng = np.random.default_rng(409)
    W = rng.uniform(0.5, 1.5, size=dm.n)
    wz = rng.normal(size=dm.n)
    expected_bytes = 8 * dm.n * dm.p
    profile: dict = {}

    with raw_gemm_cache_scope() as cache:
        for step in range(5):
            rebuilt_gms = []
            for gm in dm.group_matrices:
                if type(gm) is SparseSSPGroupMatrix:
                    rebuilt_gms.append(SparseSSPGroupMatrix(gm.B, gm.R_inv * (1.0 + 0.1 * step)))
                elif type(gm) is SupportCompressedSSPGroupMatrix:
                    rebuilt_gms.append(
                        SupportCompressedSSPGroupMatrix(
                            gm.B_unique, gm.R_inv * (1.0 + 0.1 * step), gm.bin_idx
                        )
                    )
                else:
                    rebuilt_gms.append(gm)
            dm_step = DesignMatrix(rebuilt_gms, n=dm.n, p=dm.p)
            res = try_raw_gemm_moments(dm=dm_step, W=W, weighted_z=wz, profile=profile)
            assert res is not None
            assert cache.retained_bytes() == expected_bytes
            assert retained_bytes() == expected_bytes

    assert profile["centered_raw_gemm_builds"] == 5
    assert profile["centered_raw_gemm_hits"] == 5
    assert cache.retained_bytes() == 0
    assert retained_bytes() == 0


def test_raw_gemm_rejects_extreme_exponents_and_preserves_exact_cross_product():
    """Astra's 1e-160 / 1e20 / W=1e-165 counterexample, NaNs, negative weights and raised errstate fall back safely."""
    _, _RawGemmCache, raw_gemm_cache_scope, try_raw_gemm_moments = _raw_gemm_api()
    # Exact counterexample from REVIEW.md §D3: representable cross-product 1e-305.
    B_u = np.array([[1e-160, 1e20]], dtype=np.float64)
    gm = SupportCompressedSSPGroupMatrix(B_u, np.eye(2), np.array([0], dtype=np.intp))
    dm_probe = DesignMatrix([gm], n=1, p=2)
    W_probe = np.array([1e-165], dtype=np.float64)
    wz_probe = np.array([0.0], dtype=np.float64)

    cache = _RawGemmCache()
    with np.errstate(all="raise"):
        assert (
            try_raw_gemm_moments(
                dm=dm_probe, W=W_probe, weighted_z=wz_probe, cache=cache, min_groups=1, min_width=1
            )
            is None
        )
    stock = dm_probe.execution_plan._moments_prevalidated(
        W_probe, rhs=(wz_probe,), include_xtw=True
    )
    assert stock.gram[0, 1] == pytest.approx(1e-305, rel=1e-12, abs=0.0)
    assert stock.gram[1, 0] == pytest.approx(1e-305, rel=1e-12, abs=0.0)

    # Full-size eligible design: reject negative, NaN, Inf, tiny, huge W/wz under errstate(all='raise').
    dm = _make_mixed_lossless_design(n=3_000, seed=410)
    ones = np.ones(dm.n, dtype=np.float64)
    bad_vectors = [
        np.full(dm.n, -1.0),
        np.array([np.nan] + [1.0] * (dm.n - 1)),
        np.array([np.inf] + [1.0] * (dm.n - 1)),
        np.array([1e-165] + [1.0] * (dm.n - 1)),
        np.array([1e165] + [1.0] * (dm.n - 1)),
    ]
    with raw_gemm_cache_scope():
        for bad in bad_vectors:
            with np.errstate(all="raise"):
                assert try_raw_gemm_moments(dm=dm, W=bad, weighted_z=ones) is None
                if not np.all(bad == -1.0):  # negative weighted_z is legal if in range
                    assert try_raw_gemm_moments(dm=dm, W=ones, weighted_z=bad) is None

        # Out-of-bounds bin_idx cleanly declines instead of indexing out of bounds.
        dm_bad_idx = _make_mixed_lossless_design(n=3_000, seed=411)
        sc = dm_bad_idx.group_matrices[2]
        assert type(sc) is SupportCompressedSSPGroupMatrix
        sc.bin_idx[0] = sc.n_bins
        assert try_raw_gemm_moments(dm=dm_bad_idx, W=ones, weighted_z=ones) is None

        # Post-projection range check: B_unique and R_inv each sit in [2**-128, 2**128]
        # (2**-100), but their product 2**-200 falls below 2**-128 and must be rejected.
        B_tiny_prod = np.full((2, 2), 2.0**-100, dtype=np.float64)
        R_tiny_prod = np.eye(2, dtype=np.float64) * (2.0**-100)
        gm_tiny = SupportCompressedSSPGroupMatrix(
            B_tiny_prod, R_tiny_prod, np.array([0, 1], dtype=np.intp)
        )
        dm_tiny = DesignMatrix([gm_tiny], n=2, p=2)
        with np.errstate(all="raise"):
            assert (
                try_raw_gemm_moments(
                    dm=dm_tiny,
                    W=np.ones(2, dtype=np.float64),
                    weighted_z=np.ones(2, dtype=np.float64),
                    min_groups=1,
                    min_width=1,
                )
                is None
            )


def test_raw_gemm_respects_max_memory_and_is_bitwise_invariant_across_workers(
    monkeypatch: pytest.MonkeyPatch,
):
    """Tight max_memory and _MAX_RAW_GEMM_BYTES decline raw GEMM; multi-chunk pooled runs are bitwise invariant."""
    from superglm._group_matrix import _raw_gemm

    _, _, raw_gemm_cache_scope, try_raw_gemm_moments = _raw_gemm_api()
    dm = _make_mixed_lossless_design(n=3_000, seed=412)
    rng = np.random.default_rng(413)
    W = rng.uniform(0.2, 3.0, size=dm.n)
    wz = rng.normal(size=dm.n)
    penalty = np.zeros((dm.p, dm.p))

    # Tight budget below x_bytes rejects raw GEMM while build_centered_system still succeeds via fallback.
    tight_profile: dict = {}
    with parallel_config(n_jobs=1, max_memory="256K"), raw_gemm_cache_scope():
        sys_tight = build_centered_system(
            dm=dm, W=W, z_off=wz, penalty=penalty, profile=tight_profile
        )
    assert tight_profile.get("centered_raw_gemm_hits", 0) == 0
    assert np.all(np.isfinite(sys_tight.data_gram))

    # _MAX_RAW_GEMM_BYTES hard cap declines even under a generous max_memory budget.
    with monkeypatch.context() as cap_patch:
        cap_patch.setattr(_raw_gemm, "_MAX_RAW_GEMM_BYTES", 1024)
        with parallel_config(n_jobs=1, max_memory="256M"), raw_gemm_cache_scope():
            assert try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz) is None

    # Same design under sufficient budget dispatches raw GEMM and matches tight fallback.
    generous_profile: dict = {}
    with parallel_config(n_jobs=1, max_memory="256M"), raw_gemm_cache_scope():
        sys_gen = build_centered_system(
            dm=dm, W=W, z_off=wz, penalty=penalty, profile=generous_profile
        )
    assert generous_profile.get("centered_raw_gemm_hits", 0) == 1
    assert generous_profile.get("centered_raw_gemm_digest_s", 0.0) >= 0.0
    np.testing.assert_allclose(sys_gen.data_gram, sys_tight.data_gram, rtol=1e-11, atol=1e-11)

    # Bitwise determinism across n_jobs = 1, 2, 4 with multiple chunks so pooling actually runs.
    monkeypatch.setattr(_raw_gemm, "_RAW_GEMM_CHUNK_BYTES", 128 << 10)
    assert _raw_gemm._raw_gemm_chunk_rows(dm.n, dm.p) < dm.n
    results = []
    for n_jobs in (1, 2, 4):
        with parallel_config(n_jobs=n_jobs, max_memory="256M"), raw_gemm_cache_scope():
            got = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz)
            assert got is not None
            results.append(got)
    for got in results[1:]:
        for a, b in zip(got, results[0], strict=True):
            np.testing.assert_array_equal(a, b)


def test_raw_gemm_preserves_centering_ladder_rejection_latch_and_fit_lifecycle():
    """Ill-located columns still reject raw_moment, latch state, and fall back to stable centering."""
    _RAW_GEMM_CACHE, _, raw_gemm_cache_scope, _ = _raw_gemm_api()
    dm = _make_mixed_lossless_design(n=3_000, seed=414)
    # Shift one SparseSSPGroupMatrix column by +1e8 so |mean_x| >> centered_scale.
    ssp0 = dm.group_matrices[0]
    assert type(ssp0) is SparseSSPGroupMatrix
    shifted_r = ssp0.R_inv.copy()
    shifted_r[:, 0] += 1e8
    dm_shifted = DesignMatrix(
        [SparseSSPGroupMatrix(ssp0.B, shifted_r), *dm.group_matrices[1:]],
        n=dm.n,
        p=dm.p,
    )
    rng = np.random.default_rng(415)
    W = rng.uniform(0.3, 2.0, size=dm.n)
    z = rng.normal(size=dm.n)
    penalty = np.zeros((dm.p, dm.p))
    state = TabmatCenteringState()
    profile: dict = {}

    with raw_gemm_cache_scope():
        got = build_centered_system(
            dm=dm_shifted, W=W, z_off=z, penalty=penalty, tabmat_state=state, profile=profile
        )
        # Raw GEMM attempted, certificate rejected, state latched False, stable chunked fallback served it.
        assert state.raw_moment_eligible is False
        assert profile.get("centered_raw_moment_hits", 0) == 0
        assert profile.get("centered_raw_gemm_hits", 0) == 1

        # Subsequent call skips raw_moment completely because raw_moment_eligible is latched False.
        got2 = build_centered_system(
            dm=dm_shifted, W=W, z_off=z, penalty=penalty, tabmat_state=state, profile=profile
        )
        assert profile.get("centered_raw_gemm_hits", 0) == 1

    want = build_centered_system(dm=dm_shifted, W=W, z_off=z, penalty=penalty, _force_chunked=True)
    np.testing.assert_allclose(got.data_gram, want.data_gram, rtol=1e-7, atol=1e-6)
    np.testing.assert_allclose(got2.data_gram, want.data_gram, rtol=1e-7, atol=1e-6)

    # Standalone fit_irls_direct enters raw_gemm_cache_scope and cleans up on return.
    groups = []
    off = 0
    for idx, gm in enumerate(dm.group_matrices):
        w = gm.shape[1]
        groups.append(GroupSlice(name=f"g{idx}", start=off, end=off + w))
        off += w
    fit_prof: dict = {}
    y = 0.5 + dm.matvec(rng.normal(scale=0.05, size=dm.p)) + rng.normal(scale=0.1, size=dm.n)
    res, _ = fit_irls_direct(
        X=dm,
        y=y,
        weights=np.ones(dm.n),
        family=Gaussian(),
        link=IdentityLink(),
        groups=groups,
        lambda2=0.1,
        S_override=0.1 * np.eye(dm.p),
        profile=fit_prof,
        compute_rank_info=False,
        weight_semantics="frequency",
    )
    assert res.converged is True
    assert fit_prof.get("centered_raw_gemm_hits", 0) >= 1
    assert _RAW_GEMM_CACHE.get() is None
    assert retained_bytes() == 0


def test_raw_gemm_column_local_repair_works_with_supports_none():
    """Rejected raw GEMM moments on compact-support designs hand off cleanly to column_local_centering."""
    _, _, raw_gemm_cache_scope, _ = _raw_gemm_api()
    rng = np.random.default_rng(416)
    n = 3_000
    gms = []
    # Four SupportCompressedSSPGroupMatrix groups with large n_bins (so packed rung declines
    # via _MAX_PACKED_HIST_CELLS, reaching try_raw_moment_centering -> raw GEMM).
    n_bins = 2_400  # 2400 * 2400 = 5.76M > 5_000_000
    for idx in range(4):
        k = 10
        B_u = rng.normal(scale=0.5, size=(n_bins, k))
        B_u -= B_u.mean(axis=0, keepdims=True)
        R_inv = np.eye(k, k - 1)
        if idx == 0:
            # Make column 0 fail |mean_x| <= centered_scale while other columns pass.
            B_u[:, 0] += 50.0
        bin_idx = rng.integers(0, n_bins, size=n, dtype=np.intp)
        gms.append(SupportCompressedSSPGroupMatrix(B_u, R_inv, bin_idx))
    dm = DesignMatrix(gms, n=n, p=36)
    W = rng.uniform(0.3, 2.0, size=n)
    z = rng.normal(size=n)
    penalty = np.zeros((dm.p, dm.p))
    state = TabmatCenteringState()
    profile: dict = {}

    with raw_gemm_cache_scope():
        rejected = RawMomentRejection()
        raw_out = try_raw_moment_centering(
            dm=dm,
            W=W,
            weighted_z=W * z,
            sum_w=float(W.sum()),
            rejected=rejected,
            profile=profile,
        )
        assert raw_out is None
        assert rejected.source == "raw_moment"
        assert rejected.supports is None
        assert profile.get("centered_raw_gemm_hits", 0) == 1

        # Full build_centered_system repairs the failing column via column_local_centering.
        got = build_centered_system(
            dm=dm, W=W, z_off=z, penalty=penalty, tabmat_state=state, profile=profile
        )
    assert profile.get("centered_column_local_hits", 0) == 1
    assert state.raw_moment_eligible is None
    want = build_centered_system(dm=dm, W=W, z_off=z, penalty=penalty, _force_chunked=True)
    np.testing.assert_allclose(got.data_gram, want.data_gram, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(got.rhs, want.rhs, rtol=1e-10, atol=1e-10)


def test_raw_gemm_skips_zero_width_groups_and_leaves_signed_channels_untouched():
    """Zero-width groups do not shift column offsets, and signed channels never enter raw GEMM."""
    _, _, raw_gemm_cache_scope, try_raw_gemm_moments = _raw_gemm_api()
    dm = _make_mixed_lossless_design(n=3_000, seed=417)
    dm_with_empty = DesignMatrix(
        [DenseGroupMatrix(np.empty((dm.n, 0), dtype=np.float64)), *dm.group_matrices],
        n=dm.n,
        p=dm.p,
    )
    rng = np.random.default_rng(418)
    W = rng.uniform(0.2, 2.0, size=dm.n)
    wz = rng.normal(size=dm.n)
    with raw_gemm_cache_scope():
        g_plain = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz)
        g_empty = try_raw_gemm_moments(dm=dm_with_empty, W=W, weighted_z=wz)
    assert g_plain is not None and g_empty is not None
    for a, b in zip(g_plain, g_empty, strict=True):
        np.testing.assert_array_equal(a, b)

    # Signed channel assembly stays strictly on the stock execution plan path.
    directions = [rng.normal(size=dm.n) for _ in range(3)]
    plain_signed = dm.execution_plan._signed_moments_channels(directions, None)
    with raw_gemm_cache_scope() as cache:
        scoped_signed = dm.execution_plan._signed_moments_channels(directions, None)
        assert cache.retained_bytes() == 0
    for got, want in zip(scoped_signed, plain_signed, strict=True):
        np.testing.assert_array_equal(got.gram, want.gram)
        np.testing.assert_array_equal(got.xtw, want.xtw)


def test_raw_gemm_chunk_boundaries_match_single_chunk(monkeypatch: pytest.MonkeyPatch):
    """Shrinking the raw GEMM chunk size across ragged multi-chunk boundaries preserves exact moments."""
    from superglm._group_matrix import _raw_gemm

    _, _, raw_gemm_cache_scope, try_raw_gemm_moments = _raw_gemm_api()
    # 3_007 rows with chunk size 256 gives 11 full chunks and a ragged 191-row tail.
    dm = _make_mixed_lossless_design(n=3_007, seed=421)
    rng = np.random.default_rng(422)
    W_var = rng.uniform(0.25, 2.5, size=dm.n)
    W_unit = np.ones(dm.n, dtype=np.float64)
    wz = rng.normal(size=dm.n)

    for W in (W_unit, W_var):
        with parallel_config(n_jobs=1), raw_gemm_cache_scope():
            monkeypatch.setattr(_raw_gemm, "_RAW_GEMM_CHUNK_BYTES", 64 << 20)
            whole = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz)
            assert whole is not None
            monkeypatch.setattr(_raw_gemm, "_RAW_GEMM_CHUNK_BYTES", 1)
            chunked_serial = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz)
            assert chunked_serial is not None
        with parallel_config(n_jobs=4), raw_gemm_cache_scope():
            chunked_pooled = try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz)
            assert chunked_pooled is not None
        for a, b in zip(chunked_serial, chunked_pooled, strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(chunked_serial, whole, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def test_raw_gemm_ineligible_types_refusal_latch_strided_hash_and_rank_parity(
    monkeypatch: pytest.MonkeyPatch,
):
    """Exact-type eligibility rejects lossy/dense/subclass/float32 groups, post-projection
    refusals latch per digest, strided hashing streams without mismatch, nested retention
    chains in both orders, and near-collinear fits preserve rank, EDF, and predictions."""
    import hashlib

    from superglm._group_matrix import _raw_gemm
    from superglm.group_matrix import DiscretizedSSPGroupMatrix
    from superglm.solvers.centered_system import reuse_data_factors

    _, _, raw_gemm_cache_scope, try_raw_gemm_moments = _raw_gemm_api()
    dm = _make_mixed_lossless_design(n=3_000, seed=423)
    rng = np.random.default_rng(424)
    W = rng.uniform(0.3, 2.0, size=dm.n)
    wz = rng.normal(size=dm.n)

    class _SubSSP(SparseSSPGroupMatrix):
        pass

    ssp0 = dm.group_matrices[0]
    sc2 = dm.group_matrices[2]
    assert type(ssp0) is SparseSSPGroupMatrix and type(sc2) is SupportCompressedSSPGroupMatrix
    ineligible_designs = [
        # Lossy DiscretizedSSPGroupMatrix
        DesignMatrix(
            [
                DiscretizedSSPGroupMatrix(sc2.B_unique, sc2.R_inv, sc2.bin_idx),
                *dm.group_matrices[1:],
            ],
            n=dm.n,
            p=dm.p,
        ),
        # Non-empty DenseGroupMatrix
        DesignMatrix(
            [DenseGroupMatrix(rng.normal(size=(dm.n, 2))), *dm.group_matrices],
            n=dm.n,
            p=dm.p + 2,
        ),
        # Custom subclass (exact type check, not isinstance)
        DesignMatrix(
            [_SubSSP(ssp0.B, ssp0.R_inv), *dm.group_matrices[1:]],
            n=dm.n,
            p=dm.p,
        ),
        # Non-float64 R_inv
        DesignMatrix(
            [
                SparseSSPGroupMatrix(ssp0.B, ssp0.R_inv.astype(np.float32)),
                *dm.group_matrices[1:],
            ],
            n=dm.n,
            p=dm.p,
        ),
    ]
    with raw_gemm_cache_scope():
        for bad_dm in ineligible_designs:
            assert try_raw_gemm_moments(dm=bad_dm, W=W, weighted_z=wz) is None

    # Post-projection refusal latches on digest so repeated calls do not re-materialize X.
    B_tiny = np.full((2, 2), 2.0**-100, dtype=np.float64)
    R_tiny = np.eye(2, dtype=np.float64) * (2.0**-100)
    dm_tiny = DesignMatrix(
        [SupportCompressedSSPGroupMatrix(B_tiny, R_tiny, np.array([0, 1], dtype=np.intp))],
        n=2,
        p=2,
    )
    mat_calls = [0]
    orig_mat = _raw_gemm._materialize_raw_matrix

    def counted_mat(*args, **kwargs):
        mat_calls[0] += 1
        return orig_mat(*args, **kwargs)

    monkeypatch.setattr(_raw_gemm, "_materialize_raw_matrix", counted_mat)
    with raw_gemm_cache_scope():
        assert (
            try_raw_gemm_moments(
                dm=dm_tiny, W=np.ones(2), weighted_z=np.ones(2), min_groups=1, min_width=1
            )
            is None
        )
        assert (
            try_raw_gemm_moments(
                dm=dm_tiny, W=np.ones(2), weighted_z=np.ones(2), min_groups=1, min_width=1
            )
            is None
        )
    assert mat_calls[0] == 1
    monkeypatch.setattr(_raw_gemm, "_materialize_raw_matrix", orig_mat)

    # Chunked hashing of 1D and 2D strided arrays (> 256 KiB, crossing chunk boundaries)
    # matches contiguous hashing byte for byte.
    wide_buf = rng.normal(size=(1_200, 128))
    strided_view = wide_buf[::2, ::2]  # 600 x 64 x 8 = 307,200 > 262,144 bytes
    strided_1d = rng.normal(size=80_000)[::2]  # 40,000 x 8 = 320,000 > 262,144 bytes
    for arr in (strided_view, strided_1d):
        assert not arr.flags.c_contiguous and not arr.flags.f_contiguous
        d_strided, d_contig = hashlib.sha256(), hashlib.sha256()
        _raw_gemm._hash_array(d_strided, b"Bu", arr)
        _raw_gemm._hash_array(d_contig, b"Bu", np.ascontiguousarray(arr))
        assert d_strided.digest() == d_contig.digest()

    # Reverse scope nesting preserves raw GEMM retained_bytes accounting.
    with raw_gemm_cache_scope() as cache:
        assert try_raw_gemm_moments(dm=dm, W=W, weighted_z=wz) is not None
        with reuse_data_factors():
            assert retained_bytes() >= cache.retained_bytes() == 8 * dm.n * dm.p

    # Rank-sensitive near-collinear end-to-end fit: exact duplicate column gives rank = p - 1.
    dup_sc = SupportCompressedSSPGroupMatrix(
        sc2.B_unique.copy(), sc2.R_inv.copy(), sc2.bin_idx.copy()
    )
    dm_rank = DesignMatrix([*dm.group_matrices, dup_sc], n=dm.n, p=dm.p + dup_sc.shape[1])
    groups = []
    off = 0
    for idx, gm in enumerate(dm_rank.group_matrices):
        w = gm.shape[1]
        groups.append(GroupSlice(name=f"g{idx}", start=off, end=off + w))
        off += w
    y = (
        0.5
        + dm_rank.matvec(rng.normal(scale=0.05, size=dm_rank.p))
        + rng.normal(scale=0.1, size=dm_rank.n)
    )
    prof_gemm: dict = {}
    res_gemm, _ = fit_irls_direct(
        X=dm_rank,
        y=y,
        weights=np.ones(dm_rank.n),
        family=Gaussian(),
        link=IdentityLink(),
        groups=groups,
        lambda2=0.05,
        S_override=0.05 * np.eye(dm_rank.p),
        profile=prof_gemm,
        compute_rank_info=True,
        weight_semantics="frequency",
    )
    prof_ref: dict = {}
    with parallel_config(n_jobs=1, max_memory="256K"):
        res_ref, _ = fit_irls_direct(
            X=dm_rank,
            y=y,
            weights=np.ones(dm_rank.n),
            family=Gaussian(),
            link=IdentityLink(),
            groups=groups,
            lambda2=0.05,
            S_override=0.05 * np.eye(dm_rank.p),
            profile=prof_ref,
            compute_rank_info=True,
            weight_semantics="frequency",
        )
    assert prof_gemm.get("centered_raw_gemm_hits", 0) >= 1
    assert prof_ref.get("centered_raw_gemm_hits", 0) == 0
    assert res_gemm.rank_info is not None and res_ref.rank_info is not None
    assert res_gemm.rank_info.data.rank == res_ref.rank_info.data.rank < dm_rank.p
    assert res_gemm.rank_info.coefficient.rank == res_ref.rank_info.coefficient.rank
    np.testing.assert_allclose(
        res_gemm.rank_info.feature_edf, res_ref.rank_info.feature_edf, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        dm_rank.matvec(res_gemm.beta) + res_gemm.intercept,
        dm_rank.matvec(res_ref.beta) + res_ref.intercept,
        rtol=1e-10,
        atol=1e-10,
    )
