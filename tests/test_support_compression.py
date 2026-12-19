"""Lossless row-support compression for factored SSP group matrices.

Compression here is deduplication of repeated design rows, never binning, so it
must leave every fitted quantity unchanged.  It is unrelated to ``discrete=True``.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from superglm._group_matrix._group_matrix_support import (
    detect_row_support,
    plan_row_support,
)

from ._traced_memory import own_traced_peak


def _repeated_basis(n=20_000, n_support=60, p_b=9, nnz_row=4, seed=0):
    """A B-spline-shaped basis: locally supported rows drawn from a small support."""
    gen = np.random.default_rng(seed)
    base = np.zeros((n_support, p_b))
    for row in range(n_support):
        cols = gen.choice(p_b, size=nnz_row, replace=False)
        base[row, cols] = gen.normal(size=nnz_row)
    row_index = gen.integers(0, n_support, n)
    return sp.csr_matrix(base[row_index]), base, row_index


def test_plan_row_support_compresses_repeated_rows():
    basis, base, row_index = _repeated_basis()

    result = plan_row_support(basis, row_index)

    assert result is not None
    b_unique, returned_index = result
    assert b_unique.shape == base.shape
    np.testing.assert_allclose(b_unique[returned_index], basis.toarray())


def test_plan_row_support_declines_when_compression_would_be_slower():
    """40% distinct rows on a sparse spline basis costs more than it saves."""
    n = 20_000
    basis, _, row_index = _repeated_basis(n=n, n_support=n * 4 // 10, seed=1)

    assert plan_row_support(basis, row_index) is None


def test_plan_row_support_declines_when_support_buffer_too_large():
    basis, _, row_index = _repeated_basis(n=20_000, n_support=60)

    assert plan_row_support(basis, row_index, max_support_bytes=1) is None


def test_detect_row_support_matches_plan_row_support():
    basis, _, row_index = _repeated_basis()

    derived = detect_row_support(basis)
    planned = plan_row_support(basis, row_index)

    assert derived is not None and planned is not None
    np.testing.assert_allclose(derived[0][derived[1]], planned[0][planned[1]])


def test_detect_row_support_declines_when_rows_are_distinct():
    rows = np.arange(20.0).reshape(10, 2)

    assert detect_row_support(sp.csr_matrix(rows)) is None


def test_detect_row_support_declines_on_empty_basis():
    assert detect_row_support(sp.csr_matrix((0, 3))) is None


def test_nan_rows_decline_rather_than_compress_incorrectly():
    """The module claims exactness, so NaN must never be merged into a group."""
    base = np.array([[1.0, 0.0], [np.nan, 2.0]])
    rows = base[np.array([0, 1] * 500)]

    result = detect_row_support(sp.csr_matrix(rows))

    if result is not None:
        b_unique, row_index = result
        reconstructed = b_unique[row_index]
        finite = np.isfinite(rows)
        np.testing.assert_allclose(reconstructed[finite], rows[finite])
        assert np.isnan(reconstructed[~finite]).all()


def _assert_same_partition(labels_a, labels_b):
    """Two groupings are the same partition iff their joint has no new classes."""
    joint = labels_a.astype(np.int64) * (int(labels_b.max()) + 1) + labels_b
    n_joint = len(np.unique(joint))
    assert n_joint == len(np.unique(labels_a)) == len(np.unique(labels_b))


def _hash_grouping(basis, chunk_rows):
    from superglm._group_matrix import _group_matrix_support as mod

    hashes = mod._row_hashes(basis, chunk_rows)
    _, _, row_index = np.unique(hashes, return_index=True, return_inverse=True)
    return np.asarray(row_index, dtype=np.intp).ravel()


def test_hashed_grouping_matches_byte_keyed_grouping():
    from superglm._group_matrix._group_matrix_support import _row_index_chunked

    basis, _, _ = _repeated_basis(n=5000, n_support=40, seed=9)
    _assert_same_partition(
        _hash_grouping(basis, chunk_rows=16),
        _row_index_chunked(basis, chunk_rows=16),
    )

    special = np.array([[np.nan, 1.0], [np.nan, 1.0], [0.0, 2.0], [-0.0, 2.0]])
    rows = sp.csr_matrix(special[np.tile(np.arange(4), 300)])
    _assert_same_partition(
        _hash_grouping(rows, chunk_rows=7),
        _row_index_chunked(rows, chunk_rows=7),
    )


def test_compiled_row_scan_is_the_dense_scan_bit_for_bit():
    """The hashes and the verification read from stored entries equal the densified rows'.

    Stored -0.0 entries densify to +0.0 and NaN keeps its bits; a non-canonical
    matrix (duplicate entries) takes the dense scan.
    """
    from superglm._group_matrix import _group_matrix_support as mod

    special = np.array([[np.nan, 1.0, 0.0], [0.5, -0.0, 2.0], [0.0, 2.0, -3.0], [0.5, 0.0, 2.0]])
    index = np.tile(np.arange(4), 250)
    data, rows, cols = [], [], []
    for r, g in enumerate(index):
        for c in range(3):
            if special[g, c] != 0.0 or np.signbit(special[g, c]) or (g == 2 and c == 0):
                data.append(special[g, c])
                rows.append(r)
                cols.append(c)
    stored = sp.csr_matrix((data, (rows, cols)), shape=(len(index), 3))
    assert stored.has_canonical_format and np.signbit(stored.data).any()
    dense = stored.copy()
    dense.has_canonical_format = False  # takes the densified scan
    hashes = mod._row_hashes(stored, 64)
    assert np.array_equal(hashes, mod._row_hashes(dense, 64))
    _, first, row_index = np.unique(hashes, return_index=True, return_inverse=True)
    row_index = np.asarray(row_index, dtype=np.intp).ravel()
    compiled = mod._verified_representatives(stored, first, row_index, 64)
    densified = mod._verified_representatives(dense, first, row_index, 64)
    assert compiled is not None and densified is not None
    assert compiled.tobytes() == densified.tobytes()
    # A grouping the rows contradict fails on both scans.
    wrong = row_index.copy()
    wrong[5] = (wrong[5] + 1) % (wrong.max() + 1)
    assert mod._verified_representatives(stored, first, wrong, 64) is None
    assert mod._verified_representatives(dense, first, wrong, 64) is None


def test_hash_collision_falls_back_to_byte_keyed_grouping(monkeypatch):
    """With a degenerate hash every row collides; the PRODUCTION path must
    detect it, regroup byte-keyed, re-run the gates on the true support, and
    still return an exact compression."""
    from superglm._group_matrix import _group_matrix_support as mod

    monkeypatch.setattr(
        mod,
        "_row_hash_multipliers",
        lambda p_b: np.zeros(max(p_b, 1), dtype=np.uint64),
    )
    basis, base, row_index = _repeated_basis()  # known accept-shape (60 groups)

    result = detect_row_support(basis)

    assert result is not None  # gates re-ran on the true 60-group support
    b_unique, derived = result
    _assert_same_partition(derived, row_index.astype(np.intp))
    np.testing.assert_array_equal(b_unique[derived], basis.toarray())


def test_negative_zero_does_not_corrupt_reconstruction():
    base = np.array([[0.0, 1.0], [-0.0, 1.0], [2.0, 3.0]])
    rows = base[np.array([0, 1, 2] * 400)]

    result = detect_row_support(sp.csr_matrix(rows))

    if result is not None:
        b_unique, row_index = result
        # -0.0 and 0.0 may merge; that is harmless under + and *, but the
        # reconstruction must still be numerically equal to the input.
        np.testing.assert_allclose(b_unique[row_index], rows)


def test_support_compressed_gram_matches_sparse_ssp():
    from superglm._group_matrix._group_matrix_core import SparseSSPGroupMatrix
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    rng = np.random.default_rng(0)
    base = rng.normal(size=(40, 6))
    idx = rng.integers(0, 40, 5000)
    basis = sp.csr_matrix(base[idx])
    r_inv = rng.normal(size=(6, 4))
    weights = np.abs(rng.normal(1.0, 0.2, 5000))

    reference = SparseSSPGroupMatrix(basis, r_inv)
    b_unique, row_index = detect_row_support(basis)
    compressed = SupportCompressedSSPGroupMatrix(b_unique, r_inv, row_index)

    assert compressed.is_lossless_support is True
    assert compressed.shape == reference.shape
    np.testing.assert_allclose(
        compressed.gram(weights), reference.gram(weights), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(compressed.toarray(), reference.toarray(), rtol=1e-12, atol=1e-12)
    vector = rng.normal(size=4)
    np.testing.assert_allclose(
        compressed.matvec(vector), reference.matvec(vector), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        compressed.rmatvec(weights), reference.rmatvec(weights), rtol=1e-12, atol=1e-12
    )


def test_support_compressed_handles_signed_weights():
    """REML's W-correction passes arbitrary-sign weights; sqrt paths would fail."""
    from superglm._group_matrix._group_matrix_core import SparseSSPGroupMatrix
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    rng = np.random.default_rng(5)
    base = rng.normal(size=(25, 5))
    idx = rng.integers(0, 25, 3000)
    basis = sp.csr_matrix(base[idx])
    r_inv = rng.normal(size=(5, 3))
    signed = rng.normal(0.0, 1.0, 3000)

    reference = SparseSSPGroupMatrix(basis, r_inv)
    b_unique, row_index = detect_row_support(basis)
    compressed = SupportCompressedSSPGroupMatrix(b_unique, r_inv, row_index)

    np.testing.assert_allclose(
        compressed.gram(signed), reference.gram(signed), rtol=1e-11, atol=1e-11
    )


def _make_pair(n, n_support, p_b, p_g, seed):
    """Build the same block as both a SparseSSP and a support-compressed group."""
    from superglm._group_matrix._group_matrix_core import SparseSSPGroupMatrix
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    gen = np.random.default_rng(seed)
    base = gen.normal(size=(n_support, p_b))
    basis = sp.csr_matrix(base[gen.integers(0, n_support, n)])
    r_inv = gen.normal(size=(p_b, p_g))
    b_unique, row_index = detect_row_support(basis)
    return (
        SparseSSPGroupMatrix(basis, r_inv),
        SupportCompressedSSPGroupMatrix(b_unique, r_inv, row_index),
    )


def test_cross_gram_uses_fast_path_for_compressed_groups():
    from superglm._group_matrix._group_matrix_algebra import _cross_gram

    n = 4000
    reference_i, compressed_i = _make_pair(n, 30, 5, 3, seed=10)
    reference_j, compressed_j = _make_pair(n, 25, 4, 2, seed=11)
    weights = np.abs(np.random.default_rng(1).normal(1.0, 0.2, n))

    baseline_profile: dict = {}
    expected = _cross_gram(reference_i, reference_j, weights, profile=baseline_profile)
    profile: dict = {}
    actual = _cross_gram(compressed_i, compressed_j, weights, profile=profile)

    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    # Assert the positive branch, not merely the absence of the negative one, so
    # the test cannot pass vacuously if profiling keys are ever renamed.
    assert "block_cross_ssp_ssp_s" in baseline_profile, (
        f"uncompressed groups did not take the batched SSP path; profile={baseline_profile}"
    )
    assert baseline_profile["block_cross_ssp_ssp_calls"] == 1
    assert "block_cross_fallback_s" not in baseline_profile
    assert "block_cross_disc_disc_s" in profile, (
        f"compressed groups did not take the 2-D histogram path; profile={profile}"
    )
    assert "block_cross_fallback_s" not in profile, (
        f"compressed groups took the column-at-a-time fallback; profile={profile}"
    )


def test_row_subset_preserves_lossless_type():
    """A CV split must not silently convert a lossless group into a binned one."""
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    rng = np.random.default_rng(2)
    b_unique = rng.normal(size=(12, 4))
    row_index = rng.integers(0, 12, 400)
    r_inv = rng.normal(size=(4, 3))
    compressed = SupportCompressedSSPGroupMatrix(b_unique, r_inv, row_index)

    subset = compressed.row_subset(np.arange(0, 400, 3))

    assert type(subset) is SupportCompressedSSPGroupMatrix
    assert subset.is_lossless_support is True


def test_rebuild_with_lambdas_preserves_lossless_type():
    """Every REML lambda update rebuilds the design; the marker must survive."""
    import pandas as pd

    from superglm import SuperGLM
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )
    from superglm.dm_builder import rebuild_design_matrix_with_lambdas
    from superglm.features.spline import Spline

    rng = np.random.default_rng(4)
    n = 3000
    frame = pd.DataFrame({"age": rng.integers(18, 90, n).astype(float)})
    weights = np.full(n, 1.0)
    response = rng.poisson(0.2, n).astype(float)

    model = SuperGLM(
        family="poisson",
        selection_penalty=None,
        discrete=False,
        features={"age": Spline(kind="ps", k=8)},
    )
    model._build_design_matrix(frame, response, weights, None)

    original = model._dm.group_matrices[0]
    assert isinstance(original, SupportCompressedSSPGroupMatrix), (
        f"expected the exact path to compress this block, got {type(original).__name__}"
    )

    rebuilt = rebuild_design_matrix_with_lambdas(model._dm, model._groups, {"age": 2.0}, weights)
    assert type(rebuilt.group_matrices[0]) is SupportCompressedSSPGroupMatrix


def test_design_summary_does_not_label_lossless_group_as_binned():
    """design_summary() is public and is the only surface describing storage."""
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )
    from superglm.model.design_summary import _representation_metadata

    rng = np.random.default_rng(6)
    compressed = SupportCompressedSSPGroupMatrix(
        rng.normal(size=(10, 4)), rng.normal(size=(4, 3)), rng.integers(0, 10, 100)
    )

    metadata = _representation_metadata(compressed)

    assert metadata.representation != "discretized-ssp"
    assert metadata.specialised_discrete_route != "binned-ssp", (
        "a discrete=False fit must not be reported as taking the binned fREML route"
    )
    assert metadata.compressed is True


def test_support_compressed_class_is_publicly_reachable():
    """Pickled models must not carry a private module path."""
    import pickle

    from superglm import group_matrix as public
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    assert hasattr(public, "SupportCompressedSSPGroupMatrix")
    assert SupportCompressedSSPGroupMatrix.__module__ == "superglm.group_matrix"

    rng = np.random.default_rng(8)
    original = SupportCompressedSSPGroupMatrix(
        rng.normal(size=(6, 3)), rng.normal(size=(3, 2)), rng.integers(0, 6, 50)
    )
    restored = pickle.loads(pickle.dumps(original))
    assert type(restored) is SupportCompressedSSPGroupMatrix
    np.testing.assert_allclose(restored.toarray(), original.toarray())


# (p_b, nnz_row, support_ratio, measured_speedup) at n=200_000, median of 5 after
# warm-up.  The gate must agree with the sign of these measurements: compress
# where compression was actually faster, decline where it was actually slower.
_CALIBRATION = [
    (9, 4, 0.0005, 20.2),
    (9, 4, 0.05, 8.3),
    (9, 4, 0.40, 1.68),
    (9, 4, 0.95, 0.74),
    (20, 4, 0.005, 17.4),
    (20, 4, 0.40, 0.73),
    (81, 81, 0.05, 407.3),
    (81, 81, 0.40, 9.96),
    (81, 81, 0.95, 4.46),
]


def test_gate_agrees_with_measured_crossover():
    """The cost model is calibrated, not derived; pin it to the measurements."""
    from superglm._group_matrix._group_matrix_support import _estimated_speedup

    n = 200_000
    for p_b, nnz_row, ratio, measured in _CALIBRATION:
        n_support = int(n * ratio)
        predicted = _estimated_speedup(n, n_support, p_b, nnz=n * nnz_row)
        should_compress = predicted >= 1.5
        was_faster = measured >= 1.0
        assert should_compress == was_faster, (
            f"p_b={p_b} nnz_row={nnz_row} ratio={ratio}: gate says "
            f"{'compress' if should_compress else 'decline'} (predicted {predicted:.2f}) "
            f"but measured speedup was {measured}x"
        )


def test_gate_accepts_the_real_world_blocks():
    """The two shapes measured on freMTPL2 must both be accepted."""
    from superglm._group_matrix._group_matrix_support import _estimated_speedup

    # DrivAge k=10 spline: 82 distinct rows in 100k, 4 nonzeros per row.
    assert _estimated_speedup(100_000, 82, 9, nnz=400_000) >= 1.5
    # DrivAge:BonusMalus tensor: 2664 distinct rows, fully dense rows.
    assert _estimated_speedup(100_000, 2_664, 81, nnz=8_100_000) >= 1.5


def test_compression_does_not_change_fitted_results(monkeypatch):
    """The release gate: compression is storage-only and must move no result."""
    import pandas as pd

    from superglm import SuperGLM
    from superglm._group_matrix import _group_matrix_support
    from superglm.features.spline import Spline

    rng = np.random.default_rng(7)
    n = 4000
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 90, n).astype(float),
            "bm": rng.integers(50, 130, n).astype(float),
        }
    )
    weights = rng.uniform(0.2, 1.0, n)
    response = rng.poisson(0.2, n) / weights

    def fit(reml_tol):
        model = SuperGLM(
            family="poisson",
            selection_penalty=None,
            discrete=False,
            features={"age": Spline(kind="ps", k=10), "bm": Spline(kind="ps", k=10)},
        )
        model._add_interaction("age", "bm")
        return model.fit_reml(frame, response, sample_weight=weights, reml_tol=reml_tol)

    # Two regimes, two claims. At a matched loose bar both arms stop on the
    # same optimizer path, so compression must be coordinate-exact (beta to
    # 1e-8). At the shipped default the optimizer walks the flat tensor
    # direction far enough that accumulation-order roundoff separates the two
    # lambda paths at ~1e-7 in beta -- coordinate agreement structurally
    # cannot hold there -- but everything the user consumes must still match:
    # measured gaps at the default are 5.9e-11 (predictions), 8.2e-13
    # (deviance), 1.4e-9 (edf).
    compressed = fit(1e-6)
    compressed_default = fit(None)
    for detect in ("detect_row_support", "detect_cell_support"):
        monkeypatch.setattr(_group_matrix_support, detect, lambda *a, **k: None)
    uncompressed = fit(1e-6)
    uncompressed_default = fit(None)

    np.testing.assert_allclose(
        compressed.result.beta, uncompressed.result.beta, rtol=1e-8, atol=1e-8
    )
    np.testing.assert_allclose(compressed.result.deviance, uncompressed.result.deviance, rtol=1e-9)
    np.testing.assert_allclose(
        compressed.metrics(frame, response, sample_weight=weights).effective_df,
        uncompressed.metrics(frame, response, sample_weight=weights).effective_df,
        rtol=1e-6,
    )

    np.testing.assert_allclose(
        compressed_default.predict(frame), uncompressed_default.predict(frame), rtol=5e-9
    )
    np.testing.assert_allclose(
        compressed_default.result.deviance, uncompressed_default.result.deviance, rtol=5e-11
    )
    np.testing.assert_allclose(
        compressed_default.metrics(frame, response, sample_weight=weights).effective_df,
        uncompressed_default.metrics(frame, response, sample_weight=weights).effective_df,
        atol=1e-7,
    )


def _count_row_densifies(monkeypatch, calls):
    """Record the row count of every csr densify so tests can pin allocations."""
    orig_toarray = sp.csr_matrix.toarray
    orig_todense = sp.csr_matrix.todense

    def toarray(self, *args, **kwargs):
        out = orig_toarray(self, *args, **kwargs)
        calls.append(out.shape[0])
        return out

    def todense(self, *args, **kwargs):
        out = orig_todense(self, *args, **kwargs)
        calls.append(out.shape[0])
        return out

    monkeypatch.setattr(sp.csr_matrix, "toarray", toarray)
    monkeypatch.setattr(sp.csr_matrix, "todense", todense)


def test_declined_scan_never_densifies_the_support_block(monkeypatch):
    """Review finding: the no-repeats case densified the ENTIRE basis as
    'representatives' before the byte-budget gate could refuse it. Decline
    must now cost only the bounded hash chunks."""
    rng = np.random.default_rng(20)
    n = 70_000
    basis = sp.csr_matrix(rng.normal(size=(n, 3)))  # distinct rows a.s.
    calls = []
    _count_row_densifies(monkeypatch, calls)

    # A canonical CSR basis is hashed from its stored entries: nothing densifies.
    assert detect_row_support(basis) is None
    assert calls == []
    # Any other basis takes the chunked dense scan.
    basis.has_canonical_format = False
    assert detect_row_support(basis) is None
    assert calls, "expected the chunked hash scan to densify bounded blocks"
    assert max(calls) <= 65_536  # pre-fix: one 70_000-row representative block


def test_accepted_scan_densifies_the_support_exactly_once(monkeypatch):
    """Review finding: the accept path densified the representative block
    twice (verification, then plan_row_support). It must be built once and
    threaded through."""
    basis, base, row_index = _repeated_basis()
    calls = []
    _count_row_densifies(monkeypatch, calls)

    result = detect_row_support(basis)

    assert result is not None
    b_unique, derived = result
    np.testing.assert_array_equal(b_unique[derived], basis.toarray())
    assert calls.count(60) == 1  # pre-fix: 2 identical 60-row densifies


def test_hash_scan_chunks_honor_the_byte_ceiling(monkeypatch):
    """Review finding: fixed 65,536-row chunks densify gigabytes on wide
    tensor bases before any gate runs. Chunks must be sized in bytes."""
    rng = np.random.default_rng(21)
    n, p_b = 5000, 256
    basis = sp.csr_matrix(rng.normal(size=(n, p_b)))  # distinct rows a.s.
    calls = []
    _count_row_densifies(monkeypatch, calls)

    budget = 1 << 20  # 1 MiB => 512 rows per chunk at p_b=256
    assert detect_row_support(basis, max_support_bytes=budget) is None
    assert calls == []  # the compiled scan of a canonical CSR basis densifies nothing
    basis.has_canonical_format = False
    assert detect_row_support(basis, max_support_bytes=budget) is None
    assert calls
    assert max(calls) <= budget // (p_b * 8)


# ── spline_cat: one shared support, one gram per level ─────────────
#
# A varying-coefficient term stores a CSR basis shared by its levels plus a row
# subset per level, and each level runs its own weighted gram.  Compression
# replaces both with one dense block of distinct rows.  The levels partition the
# rows between them but each reads the whole shared support, so the cost model
# is told how many grams run over it.


def _spline_cat_frame(n=6000, distinct=60, levels=3, seed=11):
    """A repeated rating factor crossed with a small categorical."""
    import pandas as pd

    gen = np.random.default_rng(seed)
    pool = np.linspace(18.0, 90.0, distinct)
    x = pool[gen.integers(0, distinct, n)]
    level = gen.integers(0, levels, n).astype(str)
    frame = pd.DataFrame({"x": x, "f": pd.Categorical(level)})
    response = gen.poisson(0.4, n).astype(np.float64)
    return frame, response


def _fit_spline_cat(frame, response, kind="cr", k=10, sample_weight=None):
    from superglm import SuperGLM
    from superglm.features.categorical import Categorical
    from superglm.features.spline import Spline

    model = SuperGLM(
        family="poisson",
        selection_penalty=None,
        discrete=False,
        features={"x": Spline(kind=kind, k=k), "f": Categorical()},
        interactions=[("x", "f")],
    )
    model.fit_reml(frame, response, sample_weight=sample_weight)
    return model


def _spline_cat_blocks(model):
    return [gm for gm in model._dm.group_matrices if "SplineCategorical" in type(gm).__name__]


def test_verified_plan_declines_without_touching_the_basis(monkeypatch):
    """The decline is the case the spline_cat caller pays on every continuous
    covariate, so it must not densify the basis to reach it."""
    from superglm._group_matrix._group_matrix_support import plan_verified_row_support

    rng = np.random.default_rng(30)
    n = 70_000
    basis = sp.csr_matrix(rng.normal(size=(n, 3)))  # distinct rows a.s.
    calls = []
    _count_row_densifies(monkeypatch, calls)

    assert plan_verified_row_support(basis, np.arange(n)) is None
    assert not calls, f"declined block densified {calls} rows"


def test_verified_plan_matches_detection_when_it_accepts():
    from superglm._group_matrix._group_matrix_support import plan_verified_row_support

    basis, _, row_index = _repeated_basis()

    verified = plan_verified_row_support(basis, row_index)
    detected = detect_row_support(basis)

    assert verified is not None and detected is not None
    np.testing.assert_array_equal(verified[0][verified[1]], basis.toarray())
    np.testing.assert_allclose(verified[0][verified[1]], detected[0][detected[1]])


def test_verified_plan_rejects_a_grouping_the_basis_contradicts():
    """The caller's grouping is a claim about the basis, not a licence."""
    from superglm._group_matrix._group_matrix_support import (
        plan_row_support,
        plan_verified_row_support,
    )

    basis, _, row_index = _repeated_basis()
    # Merge two genuinely different groups: 0 and 1 become one.
    wrong = np.where(row_index == 1, 0, row_index).astype(np.intp)
    wrong = np.unique(wrong, return_inverse=True)[1].ravel().astype(np.intp)

    trusted = plan_row_support(basis, wrong)
    assert trusted is not None
    assert not np.array_equal(trusted[0][trusted[1]], basis.toarray()), (
        "the wrong grouping was supposed to be detectably wrong"
    )

    verified = plan_verified_row_support(basis, wrong)
    assert verified is not None
    np.testing.assert_array_equal(verified[0][verified[1]], basis.toarray())


def test_gram_repeats_scales_only_the_dense_support_term():
    """Levels share the support but partition the rows: the bincount term is
    counted once, the dense gram once per level."""
    from superglm._group_matrix._group_matrix_support import (
        _BLAS_ADVANTAGE,
        _estimated_speedup,
    )

    n, n_support, p_b, nnz = 100_000, 500, 20, 2_000_000
    current = n * (nnz / n) * ((nnz / n) + 1.0) / 2.0

    for repeats in (1, 3, 7):
        expected = _BLAS_ADVANTAGE * current / (n + repeats * n_support * p_b**2)
        assert _estimated_speedup(n, n_support, p_b, nnz, repeats) == expected


def test_level_count_can_decline_a_block_a_single_gram_would_accept():
    """The multiplier has to be able to change the decision, or it is decoration."""
    from superglm._group_matrix._group_matrix_support import (
        DEFAULT_MIN_SPEEDUP,
        _estimated_speedup,
    )

    n, n_support, p_b, nnz = 100_000, 50_000, 20, 2_000_000

    assert _estimated_speedup(n, n_support, p_b, nnz, 1) >= DEFAULT_MIN_SPEEDUP
    assert _estimated_speedup(n, n_support, p_b, nnz, 6) < DEFAULT_MIN_SPEEDUP


def test_spline_cat_exact_path_compresses_a_repeated_covariate():
    """The whole point: a rating factor recorded in whole years must not store
    one basis row per observation on the exact path."""
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSplineCategoricalGroupMatrix,
    )

    frame, response = _spline_cat_frame()
    blocks = _spline_cat_blocks(_fit_spline_cat(frame, response))

    assert blocks, "expected the model to build spline_cat level blocks"
    for block in blocks:
        assert type(block) is SupportCompressedSplineCategoricalGroupMatrix
        assert block.is_lossless_support is True
        assert block.n_bins < frame.shape[0]


def test_spline_cat_compression_leaves_every_fitted_quantity_unchanged(monkeypatch):
    """The release gate: compression must move no result beyond rounding.

    NOT bit-identity, and the distinction is the point of the weighting here.
    The level weights are the one thing the two paths do not compute the same
    way -- the compressed side aggregates them onto the shared support rows
    before ``compute_projected_R_inv`` sees them, the CSR side passes them per
    observation -- so a sum is reordered and the coefficients move at rounding
    scale.

    **"ROUNDING SCALE" WAS 3.5e-09 AND IS NOW 1.1e-05, AND THE REASON IS NOT
    THAT COMPRESSION GOT WORSE -- ISSUE #354.**  This measured 3.5e-9 absolute
    on beta and was pinned an order of magnitude looser "so the test does not
    fail on a different BLAS".  numpy 2.5.2 moves ``np.linalg.qr`` at the last
    bits, and on this fixture the reordered sum then moves beta by up to
    1.099e-05 -- about 3000x the original measurement, and 110x the bound that
    was supposed to allow for BLAS variation.

    What did NOT move is the fit.  Over the same sweep the DEVIANCE agrees to
    **3.805e-09 to 6.658e-09** relative -- 3412.135495 against 3412.135518, or
    seven parts per billion -- and the predictions to 9.615e-07.  A 5.4e-05
    move in the coefficients beside a 6.7e-09 move in the deviance is the
    signature of a direction the likelihood barely distinguishes: the two paths
    are choosing different points along a flat, not disagreeing about the fit.

    So the gate stands and its bounds are re-placed from the measurement rather
    than the claim being weakened.  What it now says is that compression moves
    no FITTED quantity beyond rounding, and moves the coefficients only within
    the span the reordering can reach.
    """
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSplineCategoricalGroupMatrix,
    )
    from superglm.features import interaction as interaction_module

    frame, response = _spline_cat_frame()
    weights = np.random.default_rng(31).uniform(0.2, 1.0, frame.shape[0])

    compressed = _fit_spline_cat(frame, response, sample_weight=weights)
    assert all(
        type(block) is SupportCompressedSplineCategoricalGroupMatrix
        for block in _spline_cat_blocks(compressed)
    ), "the comparison is vacuous unless the first fit actually compressed"

    monkeypatch.setattr(interaction_module, "_plan_spline_cat_support", lambda *a, **k: None)
    plain = _fit_spline_cat(frame, response, sample_weight=weights)
    assert not any(hasattr(block, "B_unique") for block in _spline_cat_blocks(plain)), (
        "the reference fit was supposed to stay on the CSR representation"
    )

    # ALL FOUR BOUNDS ARE SET FROM THE SWEEP, AND THE ORDER BETWEEN THEM IS
    # THE POINT -- see the docstring.  The reordered weight sum moves the
    # COEFFICIENTS most and the DEVIANCE least, because what it moves them
    # along is a direction the likelihood barely distinguishes.  A bound list
    # that did not respect that ordering would be pinning the least meaningful
    # quantity hardest.
    #
    # Measured over 7 ``OPENBLAS_CORETYPE`` microkernels x 2 thread settings
    # under numpy 2.5.2.  Thread count moves nothing; the kernels split into
    # two families, {SKYLAKEX, SANDYBRIDGE, NEHALEM} and the other four.
    #
    # **RE-VERIFIED AFTER #360 AND #361**, because this is the only one of this
    # branch's bounds whose path crosses either: ``_fit_spline_cat`` reaches
    # ``decompose_gram`` through REML, ``irls_direct`` and ``metrics``, so a
    # spread recorded before the Gram rank cut moved is a spread measured on a
    # different tree.  Re-run on the same 14 configurations, all four ranges
    # reproduce to four significant figures and the two-family split is
    # unchanged.  A #360-induced problem here would not have been a drift these
    # bounds could absorb: the change is a factor-of-``n`` coarsening of a RANK
    # cut, so it either moves nothing or flips a retained direction, and a flip
    # in one path and not the other moves ``effective_df`` by ~1 df -- six
    # orders above ``rtol=6e-6``.  The ranges below are therefore current, not
    # inherited:
    #
    #   beta        abs 6.281e-06 .. 1.099e-05    rel 3.106e-05 .. 5.436e-05
    #   deviance                                  rel 3.805e-09 .. 6.658e-09
    #   predictions                               rel 5.494e-07 .. 9.615e-07
    #   effective_df                              rel 1.106e-06 .. 1.935e-06
    #
    # Ratios of each bound to the largest measured difference: the
    # deviance clears by 3.00x, the predictions by 3.12x and ``effective_df``
    # by 3.10x.  beta's two components clear by 2.73x (atol) and 2.76x (rtol)
    # individually -- both a little under this file's 2.8x convention -- while
    # the combined ``allclose`` bound they form clears the binding element by
    # 6.41x, because at that element the two allowances add.  The per-component
    # figures are the ones to read.
    #
    # The predictions ``atol`` is an allowance the sweep above did not measure:
    # it is stated in relative terms, and on this fixture the smallest absolute
    # prediction is 0.348, so the ``atol`` never binds.  It is kept for the
    # shape of the assertion rather than earned, and is named here so it is not
    # mistaken for a measured number.
    np.testing.assert_allclose(compressed._result.beta, plain._result.beta, rtol=1.5e-4, atol=3e-5)
    np.testing.assert_allclose(compressed._result.deviance, plain._result.deviance, rtol=2e-8)
    np.testing.assert_allclose(
        compressed.predict(frame), plain.predict(frame), rtol=3e-6, atol=3e-6
    )
    np.testing.assert_allclose(
        compressed.metrics(frame, response, sample_weight=weights).effective_df,
        plain.metrics(frame, response, sample_weight=weights).effective_df,
        rtol=6e-6,
    )


def test_spline_cat_declines_when_the_covariate_never_repeats():
    """Guard, not a fix: a continuous covariate has nothing to deduplicate, and
    routing it through the dense support would slow the column-at-a-time
    cross-gram it still has to take."""
    import pandas as pd

    from superglm._group_matrix._group_matrix_core import SplineCategoricalGroupMatrix

    gen = np.random.default_rng(12)
    n = 6000
    frame = pd.DataFrame(
        {"x": gen.gamma(2.0, 1.5, n), "f": pd.Categorical(gen.integers(0, 3, n).astype(str))}
    )
    response = gen.poisson(0.4, n).astype(np.float64)

    blocks = _spline_cat_blocks(_fit_spline_cat(frame, response))

    assert blocks
    for block in blocks:
        assert type(block) is SplineCategoricalGroupMatrix


def test_spline_cat_compressed_block_algebra_matches_the_csr_block():
    from superglm._group_matrix._group_matrix_core import SplineCategoricalGroupMatrix
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSplineCategoricalGroupMatrix,
    )

    gen = np.random.default_rng(13)
    n, n_support, p_b, p_g = 4000, 30, 6, 4
    base = gen.normal(size=(n_support, p_b))
    row_index = gen.integers(0, n_support, n).astype(np.intp)
    basis = sp.csr_matrix(base[row_index])
    r_inv = gen.normal(size=(p_b, p_g))
    rows = np.flatnonzero(gen.integers(0, 3, n) == 1)
    weights = gen.normal(1.0, 0.3, n)  # signed: REML's W-correction passes these

    reference = SplineCategoricalGroupMatrix(basis, r_inv, rows)
    compressed = SupportCompressedSplineCategoricalGroupMatrix(base, r_inv, row_index, rows)

    assert compressed.shape == reference.shape
    np.testing.assert_allclose(compressed.toarray(), reference.toarray(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        compressed.gram(weights), reference.gram(weights), rtol=1e-11, atol=1e-11
    )
    vector = gen.normal(size=p_g)
    np.testing.assert_allclose(
        compressed.matvec(vector), reference.matvec(vector), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        compressed.rmatvec(weights), reference.rmatvec(weights), rtol=1e-11, atol=1e-11
    )
    for actual, expected in zip(
        compressed.gram_rmatvec(weights, weights * 0.5),
        reference.gram_rmatvec(weights, weights * 0.5),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


def test_spline_cat_row_subset_preserves_lossless_type():
    """A CV split must not silently convert a lossless level block into a binned one."""
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSplineCategoricalGroupMatrix,
    )

    gen = np.random.default_rng(14)
    compressed = SupportCompressedSplineCategoricalGroupMatrix(
        gen.normal(size=(12, 4)),
        gen.normal(size=(4, 3)),
        gen.integers(0, 12, 400).astype(np.intp),
        np.arange(0, 400, 2, dtype=np.intp),
    )

    subset = compressed.row_subset(np.arange(0, 400, 3))

    assert type(subset) is SupportCompressedSplineCategoricalGroupMatrix
    assert subset.is_lossless_support is True
    np.testing.assert_allclose(subset.toarray(), compressed.toarray()[np.arange(0, 400, 3)])


def test_spline_cat_rebuild_with_lambdas_preserves_lossless_type():
    """Every REML lambda update rebuilds the design; the marker must survive."""
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSplineCategoricalGroupMatrix,
    )
    from superglm.dm_builder import rebuild_design_matrix_with_lambdas

    frame, response = _spline_cat_frame()
    model = _fit_spline_cat(frame, response)
    weights = np.ones(frame.shape[0])
    lambdas = {group.name: 2.0 for group in model._groups}

    rebuilt = rebuild_design_matrix_with_lambdas(model._dm, model._groups, lambdas, weights)

    original = _spline_cat_blocks(model)
    assert original, "expected spline_cat blocks to rebuild"
    rebuilt_blocks = [
        gm for gm in rebuilt.group_matrices if "SplineCategorical" in type(gm).__name__
    ]
    assert len(rebuilt_blocks) == len(original)
    for block in rebuilt_blocks:
        assert type(block) is SupportCompressedSplineCategoricalGroupMatrix


def test_design_summary_does_not_label_lossless_spline_cat_as_binned():
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSplineCategoricalGroupMatrix,
    )
    from superglm.model.design_summary import _representation_metadata

    gen = np.random.default_rng(15)
    compressed = SupportCompressedSplineCategoricalGroupMatrix(
        gen.normal(size=(10, 4)),
        gen.normal(size=(4, 3)),
        gen.integers(0, 10, 100).astype(np.intp),
        np.arange(50, dtype=np.intp),
    )

    metadata = _representation_metadata(compressed)

    assert metadata.representation != "discretized-spline-categorical"
    assert metadata.specialised_discrete_route != "binned-spline-categorical", (
        "a discrete=False fit must not be reported as taking the binned fREML route"
    )
    assert metadata.compressed is True


def test_spline_cat_compressed_class_sits_where_its_siblings_do():
    """Reachable from ``superglm.group_matrix``, and deliberately NOT from the root.

    Reviewer question on #193: the package root neither imports this class nor
    lists it, so ``from superglm import ...`` fails.  That is the convention,
    not an omission -- no group-matrix class is a root export, and this one is
    not special.  It is rewritten onto ``superglm.group_matrix`` for the same
    reason ``SupportCompressedSSPGroupMatrix`` is: a pickled model must not
    carry a private module path.  Reachability for pickle and a root export are
    different things, and only the first is claimed.

    Pinned in both directions so that adding this one to the root without
    adding its twelve siblings fails here.
    """
    import pickle

    import superglm
    from superglm import group_matrix as public
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSplineCategoricalGroupMatrix,
        SupportCompressedSSPGroupMatrix,
    )

    assert hasattr(public, "SupportCompressedSplineCategoricalGroupMatrix")
    assert SupportCompressedSplineCategoricalGroupMatrix.__module__ == "superglm.group_matrix"

    # Same treatment as the SSP twin, in both directions.
    assert SupportCompressedSSPGroupMatrix.__module__ == "superglm.group_matrix"
    for name in (
        "SupportCompressedSplineCategoricalGroupMatrix",
        "SupportCompressedSSPGroupMatrix",
    ):
        assert not hasattr(superglm, name), (
            f"{name} became a package-root export; no group-matrix class is one, so "
            "either this class is special (say why) or the whole family moved"
        )
        assert name not in getattr(superglm, "__all__", ())

    gen = np.random.default_rng(16)
    original = SupportCompressedSplineCategoricalGroupMatrix(
        gen.normal(size=(6, 3)),
        gen.normal(size=(3, 2)),
        gen.integers(0, 6, 50).astype(np.intp),
        np.arange(0, 50, 2, dtype=np.intp),
    )
    restored = pickle.loads(pickle.dumps(original))
    assert type(restored) is SupportCompressedSplineCategoricalGroupMatrix
    np.testing.assert_allclose(restored.toarray(), original.toarray())


def _build_spline_cat_groups(x_spline, x_cat, kind="cr", k=10):
    """Run ``SplineCategorical.build`` the way the design-matrix builder does."""
    from superglm.features.categorical import Categorical
    from superglm.features.interaction import SplineCategorical
    from superglm.features.spline import Spline

    spline_spec = Spline(kind=kind, k=k)
    spline_spec.build_knots_and_penalty(np.asarray(x_spline, dtype=np.float64))
    cat_spec = Categorical()
    cat_spec.build(np.asarray(x_cat))

    term = SplineCategorical("x", "f")
    return term.build(
        np.asarray(x_spline, dtype=np.float64),
        np.asarray(x_cat),
        {"x": spline_spec, "f": cat_spec},
    )


def test_dominant_reference_level_rows_do_not_buy_compression():
    """Reviewer finding on #193: the base level is absorbed into the main
    effect, so its rows appear in NO emitted block.  Charging the CSR side for
    work that will never run lets the gate accept on the strength of a majority
    level that cannot benefit.

    The shipped benchmark samples levels uniformly and cannot see this, which
    is the whole point of pinning it here.
    """
    gen = np.random.default_rng(40)
    n, n_active = 200_000, 2_000
    x = np.empty(n, dtype=np.float64)
    x_cat = np.empty(n, dtype="<U1")

    # The base level repeats heavily, so the basis looks compressible overall.
    base_pool = np.linspace(18.0, 90.0, 72)
    x[n_active:] = base_pool[gen.integers(0, base_pool.size, n - n_active)]
    x_cat[n_active:] = "0"
    # The one non-base level is continuous: nothing repeats, so there is
    # nothing for deduplication to buy on the rows that actually reach a block.
    x[:n_active] = gen.uniform(18.0, 90.0, n_active)
    x_cat[:n_active] = "1"

    groups = _build_spline_cat_groups(x, x_cat)

    assert groups, "expected one block for the single non-base level"
    for info in groups:
        assert info.spline_cat_basis_unique is None, (
            f"compression was accepted on {n:,} rows of CSR work when only "
            f"{n_active:,} rows are in any emitted block, and those repeat nothing"
        )
        assert info.spline_cat_basis is not None
        assert info.spline_cat_support_lossless is False


def test_support_holds_only_rows_a_non_base_level_can_reach():
    """The support is shared across levels, so a row only the base level ever
    visits still widens every level's dense gram.  It must not be retained."""
    gen = np.random.default_rng(41)
    n = 60_000
    active_values = np.arange(20, dtype=np.float64)
    base_only_values = np.arange(100, 140, dtype=np.float64)

    x = np.empty(n, dtype=np.float64)
    x_cat = np.empty(n, dtype="<U1")
    half = n // 2
    # Base level sits on 40 x-values nothing else reaches.
    x[:half] = base_only_values[gen.integers(0, base_only_values.size, half)]
    x_cat[:half] = "0"
    # Two non-base levels share 20 x-values between them.
    x[half:] = active_values[gen.integers(0, active_values.size, n - half)]
    x_cat[half:] = np.where(gen.integers(0, 2, n - half) == 0, "1", "2")

    groups = _build_spline_cat_groups(x, x_cat)

    assert groups
    for info in groups:
        assert info.spline_cat_basis_unique is not None, "expected this shape to compress"
        assert info.spline_cat_support_lossless is True
        assert info.spline_cat_basis_unique.shape[0] == active_values.size, (
            "support retained rows only a base-level observation reaches: "
            f"{info.spline_cat_basis_unique.shape[0]} rows for "
            f"{active_values.size} reachable x values"
        )


def test_balanced_levels_still_compress():
    """Control beside the two above: the fix must decline the skewed case
    without declining the case compression exists for."""
    gen = np.random.default_rng(42)
    n = 60_000
    pool = np.linspace(18.0, 90.0, 72)
    x = pool[gen.integers(0, pool.size, n)]
    x_cat = gen.integers(0, 3, n).astype(str)

    groups = _build_spline_cat_groups(x, x_cat)

    assert groups
    for info in groups:
        assert info.spline_cat_basis_unique is not None
        assert info.spline_cat_support_lossless is True


def _support_cross_bound(n_rows, n_b):
    """gamma(n + n_b + 1) plus the reference's rounding (Higham 2002, eq. 3.5).

    Each aggregate entry adds at most ``n`` rounded products ``W * B_a``, and
    each output entry then adds ``n_b`` rounded products of those sums with
    ``B_b``; one more unit covers the bound's own arithmetic.
    ``exact_weighted_gram`` is correctly rounded, which adds ``2u`` relative
    to the magnitude.
    """
    unit = np.finfo(float).eps / 2
    count = n_rows + n_b + 1
    return count * unit / (1 - count * unit) + 2 * unit


def _spy_on_support_aggregates(monkeypatch):
    """Record each in-place aggregate the one-sided support cross builds as
    (target rows, columns, aggregated support's width)."""
    from superglm._group_matrix import _group_matrix_algebra as algebra

    seen: list[tuple[int, int, int]] = []
    original = algebra._support_weighted_bincount_2d

    def spy(out, bin_idx, weights, support, support_idx, col_start):
        seen.append((int(out.shape[0]), int(out.shape[1]), int(support.shape[1])))
        return original(out, bin_idx, weights, support, support_idx, col_start)

    monkeypatch.setattr(algebra, "_support_weighted_bincount_2d", spy)
    return seen


def test_expanded_cross_gram_is_chunked_by_bytes(monkeypatch):
    """Reviewer findings on #193 and #436: the cell cap routes here, and a
    lossless support does not bound the row count, so the aggregate is bounded
    by bytes. It is built in place, at most ``max_bytes`` at a time, with no
    gathered rows and no per-chunk result."""
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from tests._exact_reference import exact_weighted_gram

    gen = np.random.default_rng(43)
    n_rows, p_i, p_j = 50_000, 20, 20
    b_i = gen.normal(size=(400, p_i))
    b_j = gen.normal(size=(350, p_j))
    idx_i = gen.integers(0, 400, n_rows).astype(np.intp)
    idx_j = gen.integers(0, 350, n_rows).astype(np.intp)
    weights = np.abs(gen.normal(1.0, 0.2, n_rows))

    aggregates = _spy_on_support_aggregates(monkeypatch)
    expanded = _spy_on_row_expansion(monkeypatch)
    budget = 1 << 14  # 16 KiB: five of the twenty columns per pass
    actual = algebra._support_support_raw_cross(b_i, idx_i, b_j, idx_j, weights, max_bytes=budget)

    assert not expanded
    assert len(aggregates) > 1, "expected the aggregate to be built in column passes"
    for rows, columns, _ in aggregates:
        assert rows == 350 and rows * columns * 8 <= budget
    assert sum(columns for _, columns, _ in aggregates) == p_i  # every column once
    x, y = b_i[idx_i], b_j[idx_j]
    magnitude = exact_weighted_gram(np.abs(x), np.abs(y), np.abs(weights))
    error = np.abs(actual - exact_weighted_gram(x, y, weights))
    assert np.all(error <= _support_cross_bound(n_rows, 350) * magnitude)


def test_support_cross_peak_memory_is_its_byte_budget():
    """#436 review: the aggregate, each chunk's result and the gathered rows
    were live together, about three budgets. Accumulated in place, the traced
    peak is one aggregate of at most ``max_bytes``, the p x p output and one
    pass's slice of it."""
    from superglm._group_matrix import _group_matrix_algebra as algebra

    gen = np.random.default_rng(46)
    n_rows, n_support, p = 200_000, 20_000, 12
    b_i, b_j = gen.normal(size=(n_support, p)), gen.normal(size=(n_support, p))
    idx_i = gen.integers(0, n_support, n_rows).astype(np.intp)
    idx_j = gen.integers(0, n_support, n_rows).astype(np.intp)
    weights = gen.normal(size=n_rows)
    budget = 1 << 20
    step = budget // (8 * n_support)
    assert step < p  # several column passes
    small = slice(None, 8)
    algebra._support_support_raw_cross(b_i, idx_i[small], b_j, idx_j[small], weights[small])
    peak, _ = own_traced_peak(
        lambda: algebra._support_support_raw_cross(
            b_i, idx_i, b_j, idx_j, weights, max_bytes=budget
        )
    )
    assert peak <= budget + 8 * (p * p + step * p)


def test_support_cross_aggregates_the_narrow_side_within_its_rounding_bound(monkeypatch):
    """Li and Wood (2020): gather one block's rows onto the other's support.

    Shaped like a many-valued main effect beside a wide tensor: only the narrow
    side is gathered. Aggregating reorders the row sum, so the claim is the
    forward bound gamma(n + n_b + chunks) * sum_r |B_i||W||B_j| (Higham 2002, eq. 3.5).
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from tests._exact_reference import exact_weighted_gram

    gen = np.random.default_rng(45)
    n_rows, n_i, n_j = 30_000, 2_400, 1_300
    b_i = gen.normal(size=(n_i, 9))
    b_j = gen.normal(size=(n_j, 40))
    idx_i = gen.integers(0, n_i, n_rows).astype(np.intp)
    idx_j = gen.integers(0, n_j, n_rows).astype(np.intp)
    weights = gen.normal(0.0, 1.0, n_rows)  # signed, as REML passes
    aggregates = _spy_on_support_aggregates(monkeypatch)
    actual = algebra._support_support_raw_cross(b_i, idx_i, b_j, idx_j, weights)
    # The 9-column side is added onto the other side's 1,300 support rows.
    assert aggregates == [(n_j, 9, 9)]
    x, y = b_i[idx_i], b_j[idx_j]
    magnitude = exact_weighted_gram(np.abs(x), np.abs(y), np.abs(weights))
    error = np.abs(actual - exact_weighted_gram(x, y, weights))
    assert np.all(error <= _support_cross_bound(n_rows, n_j) * magnitude)


def test_support_cross_compacts_a_support_larger_than_its_rows(monkeypatch):
    """#436 review: one level of a by= smooth passes its own rows but the
    feature's whole support. The target is compacted to the rows it holds, so
    the aggregate and the contraction after it are bounded by the rows."""
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from tests._exact_reference import exact_weighted_gram

    gen = np.random.default_rng(47)
    n_rows, n_support = 300, 5_000
    b_i = gen.normal(size=(n_support, 6))
    b_j = gen.normal(size=(n_support, 8))
    idx_i = gen.integers(0, n_support, n_rows).astype(np.intp)
    idx_j = gen.integers(0, n_support, n_rows).astype(np.intp)
    weights = gen.normal(size=n_rows)
    aggregates = _spy_on_support_aggregates(monkeypatch)
    actual = algebra._support_support_raw_cross(b_i, idx_i, b_j, idx_j, weights)
    held = len(np.unique(idx_j))
    assert held <= n_rows and aggregates == [(held, 6, 6)]
    x, y = b_i[idx_i], b_j[idx_j]
    magnitude = exact_weighted_gram(np.abs(x), np.abs(y), np.abs(weights))
    error = np.abs(actual - exact_weighted_gram(x, y, weights))
    assert np.all(error <= _support_cross_bound(n_rows, held) * magnitude)


def test_support_cross_keeps_a_range_safe_association_outside_the_interval():
    """#436 review (Sol, Codex): weighting chosen by shape alone can turn a
    representable cross product into zero or infinity. Outside the
    reassociation interval the weighted-right expansion is kept.

    Sol's reproduction: two blocks that both represent the ordinary column v,
    stored with factors 2**-600 and 2**600 and weighted by 2**-500. Weighting
    the left basis underflows every term to zero. Every term v_r**2 2**-500
    is positive and every other scaling an exact power of two, so the entry
    is within gamma(n + 1) of the exact sum.
    """
    from fractions import Fraction

    from superglm._group_matrix import _group_matrix_algebra as algebra
    from superglm.group_matrix import DesignMatrix, SupportCompressedSSPGroupMatrix

    n = 2_300
    idx = np.arange(n)
    v = (1 + idx / 4096)[:, None]
    left = SupportCompressedSSPGroupMatrix(v * 2.0**-600, np.array([[2.0**600]]), idx)
    right = SupportCompressedSSPGroupMatrix(v * 2.0**600, np.array([[2.0**-600]]), idx)
    weights = np.full(n, 2.0**-500)
    assert n * n > algebra._MAX_DISC_DISC_HIST_CELLS  # the unguarded row route
    gram = DesignMatrix([left, right], n=n, p=2).execution_plan.moments(weights).gram
    exact = sum(Fraction(float(value)) ** 2 for value in v[:, 0]) * Fraction(2) ** -500
    unit = Fraction(1, 2**53)
    gamma = (n + 1) * unit / (1 - (n + 1) * unit)
    for value in (gram[0, 1], gram[1, 0]):
        assert abs(Fraction(float(value)) - exact) <= gamma * exact

    # Codex's overflow: two rows on one support value 1e308, beside 0.25.
    # Summed first, the weighted rows overflow; the products sum to 5e307.
    rows = np.zeros(2, dtype=np.intp)
    raw = algebra._support_support_raw_cross(
        np.array([[1e308]]), rows, np.array([[0.25]]), rows, np.ones(2)
    )
    assert raw[0, 0] == 5e307


def test_expanded_cross_gram_chunking_matches_the_unchunked_contraction():
    """Chunking is a partition of a sum over rows; only the order changes."""
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from tests._exact_reference import exact_weighted_gram

    gen = np.random.default_rng(44)
    n_rows = 9_000
    b_i = gen.normal(size=(60, 5))
    b_j = gen.normal(size=(40, 7))
    idx_i = gen.integers(0, 60, n_rows).astype(np.intp)
    idx_j = gen.integers(0, 40, n_rows).astype(np.intp)
    weights = gen.normal(0.0, 1.0, n_rows)  # signed, as REML passes

    one_shot = algebra._support_support_raw_cross(
        b_i, idx_i, b_j, idx_j, weights, max_bytes=1 << 30
    )
    chunked = algebra._support_support_raw_cross(b_i, idx_i, b_j, idx_j, weights, max_bytes=512)

    # Each evaluation is within its forward bound of the exact product, so
    # they differ by at most twice it; either target has at most 60 rows.
    magnitude = exact_weighted_gram(np.abs(b_i[idx_i]), np.abs(b_j[idx_j]), np.abs(weights))
    allowed = 2 * _support_cross_bound(n_rows, 60) * magnitude
    assert np.all(np.abs(chunked - one_shot) <= allowed)


def _spy_on_row_expansion(monkeypatch):
    """Record the row count of every support expansion, so a chunk bound can be
    asserted rather than described.

    One definition, used by every chunking test, so that a site added later
    inherits every assertion the others make rather than a subset.
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra

    seen: list[int] = []
    original = algebra._expand_support_rows

    def spy(B_unique, bin_idx):
        seen.append(int(np.size(bin_idx)))
        return original(B_unique, bin_idx)

    monkeypatch.setattr(algebra, "_expand_support_rows", spy)
    return seen


# Every cross-shaped aggregate goes through one of these, and each is
# responsible for keeping ``n_bins * n_cols`` inside _MAX_AGGREGATE_CELLS.
# A new call site anywhere else is the ninth instance of the bug that took
# five review rounds to stop finding, so it fails this file instead.
_BOUNDED_AGGREGATE_HELPERS = frozenset(
    {
        "_chunked_support_bincount_2d",
        "_support_csr_raw_cross",
        "_support_support_raw_cross",
    }
)

# Call sites whose output cannot run away, each with the reason. Every entry
# here is a claim that has to survive the pairing test below -- an allow-list
# with a wrong justification is worse than no invariant test, because it turns
# an unbounded site into a documented "we checked this". One of the original
# four said the two dimensions came from the same block; they did not, on the
# `DiscretizedSSP x SparseSSP` pairing, and that is why every entry now names
# the caller that supplies `n_bins` rather than reasoning about the callee.
_AGGREGATE_CALLS_BOUNDED_BY_CONSTRUCTION = {
    ("_aggregate_group_matrix_columns", "_weighted_bincount_2d"): (
        "no cross shape: this aggregates ONE generated column at a time, so the "
        "output is (n_bins, 1) per pass regardless of either block's width"
    ),
    ("_cross_gram_categorical_spline_categorical", "_csr_weighted_bincount"): (
        "n_bins is n_levels+1 of the categorical parent, which is a factor "
        "cardinality and not a support size, so it cannot scale with n"
    ),
    ("_cross_gram_tensor_spline_categorical", "_csr_weighted_bincount"): (
        "the CSR spline_cat branch: n_bins is the tensor's marginal bin count "
        "and n_cols its own basis width, both bin/width quantities that a "
        "lossless support cannot inflate"
    ),
    ("_cross_gram_tensor_spline_categorical", "_weighted_bincount_2d"): (
        "(n_bins1, K_cat), same reasoning; and the K2-deep accumulator built "
        "from it is now explicitly budgeted, inverting the loop nesting rather "
        "than growing past _MAX_AGGREGATE_CELLS"
    ),
    ("_agg_by_bin", "_csr_weighted_bincount"): (
        "IS cross-shaped and is NOT exempt on its own account: every caller "
        "checks _agg_by_bin_fits first and routes to the column-at-a-time "
        "_cross_gram_by_columns when the output would not fit"
    ),
    ("_agg_by_bin", "_weighted_bincount_2d"): (
        "same: guarded by _agg_by_bin_fits at every caller. The generic tail "
        "has also already materialised gm.toarray() at (n, p), so the "
        "aggregate is never the dominant allocation on that branch"
    ),
}

# Entries above that are guarded rather than structurally impossible: these
# name a guard that must exist, so the pairing test can check the guard is real.
_AGGREGATE_CALLS_GUARDED_AT_CALLER = {
    "_agg_by_bin": "_agg_by_bin_fits",
}


def _aggregate_call_sites():
    """Every call to a cross-shaped aggregation kernel, with its function."""
    import ast
    import pathlib

    import superglm._group_matrix._group_matrix_algebra as algebra

    source = pathlib.Path(algebra.__file__).read_text()
    tree = ast.parse(source)
    kernels = {"_weighted_bincount_2d", "_csr_weighted_bincount", "_support_weighted_bincount_2d"}
    sites = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Name)
                and inner.func.id in kernels
            ):
                sites.append((node.name, inner.func.id, inner.lineno))
    return sites


def test_every_cross_shaped_aggregate_is_bounded():
    """The invariant, not another site-specific test.

    Eight instances of one bug were found across five review rounds, each fix
    revealing the next, and the eighth was inside the helper written to fix the
    seventh.  They are all the same sentence: an aggregate whose output shape
    takes its row count from one block and its column count from the other,
    while every gate in the subsystem bounds a block against its OWN width.

    The 2-D histogram kernel never produced one of these, because every one of
    its call sites is guarded by a cell cap.  The two bincount kernels produced
    all eight, because none of theirs was.  So the rule is enforced here: a
    cross-shaped aggregate lives in a bounded helper, or it is listed with the
    reason it cannot grow.
    """
    unaccounted = []
    for function, kernel, lineno in _aggregate_call_sites():
        if function in _BOUNDED_AGGREGATE_HELPERS:
            continue
        if (function, kernel) in _AGGREGATE_CALLS_BOUNDED_BY_CONSTRUCTION:
            continue
        unaccounted.append(f"{function}:{lineno} calls {kernel}")

    assert not unaccounted, (
        "cross-shaped aggregate with no bound:\n  "
        + "\n  ".join(unaccounted)
        + "\n\nThis kernel allocates (n_bins, n_cols). If those two dimensions "
        "come from DIFFERENT blocks, no gate in this subsystem bounds their "
        "product -- the support gate bounds n_support against its own block's "
        "width, and the histogram caps bound bin counts against each other. "
        "Route the call through a helper in _BOUNDED_AGGREGATE_HELPERS, or add "
        "it to _AGGREGATE_CALLS_BOUNDED_BY_CONSTRUCTION with the reason its "
        "output cannot grow."
    )


def test_every_agg_by_bin_caller_is_guarded():
    """Every caller of ``_agg_by_bin``, whatever its enclosing function is named.

    The first version of this audit walked only functions named ``_cross_gram``.
    A random-effect cross (since retired with the scalar factor) called
    ``_agg_by_bin`` directly, so a high-cardinality random effect beside a wide
    raw-basis SSP term allocated ``n_levels x p_b`` with the audit green -- the
    scope hole was pre-declared as "syntactic and single-module" and found
    inside the hour. Scope is now every function in the module.
    """
    import ast
    import pathlib

    import superglm._group_matrix._group_matrix_algebra as algebra

    guard = _AGGREGATE_CALLS_GUARDED_AT_CALLER["_agg_by_bin"]
    assert hasattr(algebra, guard), f"the named guard {guard} does not exist"

    tree = ast.parse(pathlib.Path(algebra.__file__).read_text())
    unguarded = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        calls = [
            inner
            for inner in ast.walk(node)
            if isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Name)
            and inner.func.id == "_agg_by_bin"
        ]
        if not calls:
            continue
        guards = [
            inner
            for inner in ast.walk(node)
            if isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Name)
            and inner.func.id == guard
        ]
        if len(guards) < len(calls):
            unguarded.append(
                f"{node.name}: {len(calls)} call(s) to _agg_by_bin, "
                f"{len(guards)} call(s) to {guard} (line {calls[0].lineno})"
            )

    assert not unguarded, (
        "unguarded cross-shaped aggregate:\n  "
        + "\n  ".join(unguarded)
        + f"\n\n_agg_by_bin returns (n_bins, width-of-gm) with the two "
        "dimensions from different blocks. Every caller must check "
        f"{guard} first and fall back to _cross_gram_by_columns."
    )


def test_sparse_categorical_aggregate_budget_includes_mapped_output(monkeypatch):
    """The raw aggregate and its mapped result coexist, including the sink bin."""
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from superglm._group_matrix._group_matrix_core import (
        CategoricalGroupMatrix,
        SparseSSPGroupMatrix,
    )

    n, p_b, p, bins = 12, 4, 2, 4
    basis = np.eye(p_b)[np.arange(n) % p_b]
    transform = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    codes = np.arange(n, dtype=np.intp) % bins
    spline = SparseSSPGroupMatrix(sp.csr_matrix(basis), transform)
    category = CategoricalGroupMatrix(codes, bins - 1)
    weights = 1.0 + np.arange(n) / 16.0
    design = basis @ transform
    indicators = np.eye(bins)[codes, :-1]
    expected = design.T @ (weights[:, None] * indicators)
    bound = (
        (n + p_b + p)
        * np.finfo(np.float64).eps
        * np.linalg.norm(design, 1)
        * np.max(weights)
        * np.linalg.norm(indicators, np.inf)
    )
    aggregate_calls, fallback_calls = [], []
    aggregate, fallback = algebra._agg_by_bin, algebra._cross_gram_by_columns

    def record_aggregate(*args, **kwargs):
        aggregate_calls.append(1)
        return aggregate(*args, **kwargs)

    def record_fallback(*args, **kwargs):
        fallback_calls.append(1)
        return fallback(*args, **kwargs)

    monkeypatch.setattr(algebra, "_agg_by_bin", record_aggregate)
    monkeypatch.setattr(algebra, "_cross_gram_by_columns", record_fallback)
    required = bins * (p_b + p)
    for budget in (required - 1, required):
        monkeypatch.setattr(algebra, "_MAX_AGGREGATE_CELLS", budget)
        for count in (1, bins, bins + 1):
            assert algebra._agg_by_bin_fits(spline, count, extra_width=p) == (
                count * (basis.shape[1] + p) <= budget
            )
            assert algebra._agg_by_bin_fits(spline, count) == (count * p_b <= budget)
        for left, right, reference in (
            (spline, category, expected),
            (category, spline, expected.T),
        ):
            aggregate_calls.clear()
            fallback_calls.clear()
            actual = algebra._cross_gram(left, right, weights)
            np.testing.assert_allclose(actual, reference, rtol=0.0, atol=bound)
            assert len(aggregate_calls) == int(budget == required)
            assert len(fallback_calls) == int(budget < required)


def test_agg_by_bin_width_never_under_reports_the_allocated_width():
    """The load-bearing line of the guard, tested rather than left to review.

    ``_agg_by_bin_width`` infers the width the aggregate is ALLOCATED at by
    sniffing attributes, because it differs from ``shape[1]``: the SSP branches
    aggregate in basis space and apply ``R_inv`` afterwards, which is how the
    guard's first draft came to budget 4 where 600 was allocated. Under-report
    for any type and the guard permits exactly what it exists to stop, so this
    runs the real aggregation and compares against what the kernels were asked
    for.
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from superglm._group_matrix._group_matrix_core import (
        CategoricalGroupMatrix,
        DenseGroupMatrix,
        SparseGroupMatrix,
        SparseSSPGroupMatrix,
        SplineCategoricalGroupMatrix,
    )
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    gen = np.random.default_rng(150)
    n, n_bins = 2_000, 8
    bin_idx = gen.integers(0, n_bins, n).astype(np.intp)
    weights = np.abs(gen.normal(1.0, 0.2, n))
    basis = sp.csr_matrix(gen.normal(size=(n, 9)) * (gen.random((n, 9)) < 0.4))

    blocks = {
        # shape[1] is R_inv's width (4), the allocation is at _p_b (9).
        "SparseSSPGroupMatrix": SparseSSPGroupMatrix(basis, gen.normal(size=(9, 4))),
        "SparseGroupMatrix": SparseGroupMatrix(basis),
        "DenseGroupMatrix": DenseGroupMatrix(gen.normal(size=(n, 5))),
        "CategoricalGroupMatrix": CategoricalGroupMatrix(gen.integers(0, 4, n).astype(np.intp), 4),
        "SupportCompressedSSPGroupMatrix": SupportCompressedSSPGroupMatrix(
            gen.normal(size=(30, 6)),
            gen.normal(size=(6, 3)),
            gen.integers(0, 30, n).astype(np.intp),
        ),
        "SplineCategoricalGroupMatrix": SplineCategoricalGroupMatrix(
            basis, gen.normal(size=(9, 4)), np.arange(0, n, 2, dtype=np.intp)
        ),
    }

    for name, gm in blocks.items():
        widths: list[int] = []
        original_csr = algebra._csr_weighted_bincount
        original_2d = algebra._weighted_bincount_2d
        try:
            algebra._csr_weighted_bincount = lambda d, i, p, n_cols, b, w, nb, _o=original_csr: (
                widths.append(int(n_cols)) or _o(d, i, p, n_cols, b, w, nb)
            )
            algebra._weighted_bincount_2d = lambda b, w, M, nb, _o=original_2d: (
                widths.append(int(np.shape(M)[1])) or _o(b, w, M, nb)
            )
            result = algebra._agg_by_bin(gm, bin_idx, weights, n_bins)
        finally:
            algebra._csr_weighted_bincount = original_csr
            algebra._weighted_bincount_2d = original_2d

        claimed = algebra._agg_by_bin_width(gm)
        observed = max([*widths, int(result.shape[1])])
        assert claimed >= observed, (
            f"{name}: guard budgets against width {claimed} but the aggregation "
            f"allocated at width {observed}, so the guard under-counts by "
            f"{observed / max(claimed, 1):.1f}x"
        )


def test_bin_and_width_bounded_aggregates_do_not_grow_with_n(monkeypatch):
    """Measure the two allow-list entries that still rest on an argument.

    They claim `(n_bins1, K_cat)` is a bin count by a basis width, so a lossless
    support cannot inflate it. That is checkable: hold the bins and widths fixed,
    grow n tenfold, and the largest aggregate must not move.
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from superglm._group_matrix._group_matrix_discretized import (
        DiscretizedTensorGroupMatrix,
    )

    largest: dict[int, int] = {}
    for n in (5_000, 50_000):
        gen = np.random.default_rng(151)
        n_bins1, n_bins2, k1, k2 = 11, 7, 3, 2
        b1 = gen.normal(size=(n_bins1, k1))
        b2 = gen.normal(size=(n_bins2, k2))
        idx1 = gen.integers(0, n_bins1, n).astype(np.intp)
        idx2 = gen.integers(0, n_bins2, n).astype(np.intp)
        joint = np.einsum("ij,ik->ijk", b1[idx1], b2[idx2]).reshape(n, k1 * k2)
        tensor = DiscretizedTensorGroupMatrix(
            b1,
            b2,
            idx1,
            idx2,
            joint,
            gen.normal(size=(k1 * k2, 4)),
            np.arange(n, dtype=np.intp),
            0,
        )
        rows = np.arange(0, n, 2, dtype=np.intp)
        # n grows tenfold; the support and the widths deliberately do not.
        spline_cat = _spline_cat_support_block(n, 300, 5, 3, rows, seed=152)
        weights = np.abs(gen.normal(1.0, 0.2, n))

        # Force the over-cap fallback; the histogram path does not use this
        # kernel at all, so without this the spy records nothing.
        monkeypatch.setattr(algebra, "_MAX_DISC_DISC_HIST_CELLS", 1)
        cells: list[int] = []
        original = algebra._weighted_bincount_2d
        try:
            algebra._weighted_bincount_2d = lambda b, w, M, nb, _o=original: (
                cells.append(int(nb) * int(np.shape(M)[1])) or _o(b, w, M, nb)
            )
            algebra._cross_gram_tensor_spline_categorical(tensor, spline_cat, weights)
        finally:
            algebra._weighted_bincount_2d = original
        largest[n] = max(cells)

    assert largest[5_000] == largest[50_000], (
        f"the aggregate grew with n, so it is not bin-count x basis-width after all: {largest}"
    )


def test_the_invariant_test_can_actually_fail():
    """A guard that passes because it looks at nothing is worse than no guard."""
    sites = _aggregate_call_sites()

    assert sites, "the AST scan found no aggregation calls at all"
    assert any(fn in _BOUNDED_AGGREGATE_HELPERS for fn, _, _ in sites), (
        "no call site is inside a bounded helper, so the allow-list is doing "
        "all the work and a new site would land in neither category"
    )
    assert {fn for fn, _, _ in sites} - _BOUNDED_AGGREGATE_HELPERS, (
        "every site is in a helper, so the by-construction list is untested"
    )


def _mixed_spline_cat_pair(n, rows, seed):
    """One compressed block and one CSR block over the SAME rows.

    This is the pairing the compression gate creates: two ``spline_cat`` terms
    on one factor where one covariate repeats and the other does not.
    """
    from superglm._group_matrix._group_matrix_core import SplineCategoricalGroupMatrix

    gen = np.random.default_rng(seed)
    compressed = _spline_cat_support_block(n, 400, 5, 3, rows, seed=seed + 1)

    base = np.zeros((n, 6))
    for row in range(n):
        cols = gen.choice(6, size=2, replace=False)
        base[row, cols] = gen.normal(size=2)
    csr = SplineCategoricalGroupMatrix(sp.csr_matrix(base), gen.normal(size=(6, 2)), rows)
    csr.spline_cat_feature = "f"
    csr.spline_cat_level = "1"
    return compressed, csr


def test_mixed_compressed_and_csr_pair_never_densifies_an_observation_block(monkeypatch):
    """Reviewer P1 on 29f8e34, and a regression this PR introduced rather than
    exposed: before the class choice, two exact blocks contracted sparse
    against sparse.  Compressing one of them sent the pair down a branch that
    expanded the compressed side AND densified the weighted CSR side, making
    both worse than they had been.
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra

    n = 30_000
    rows = np.arange(0, n, 2, dtype=np.intp)
    compressed, csr = _mixed_spline_cat_pair(n, rows, seed=110)
    weights = np.abs(np.random.default_rng(111).normal(1.0, 0.2, n))

    # Reference: the all-CSR pairing this used to be, which is what the mixed
    # branch has to reproduce.
    dense_i = compressed.toarray()
    dense_j = csr.toarray()
    expected = dense_i.T @ (dense_j * weights[:, None])

    seen = _spy_on_row_expansion(monkeypatch)
    forbid_dense = _forbid_csr_densify(monkeypatch)

    actual = algebra._cross_gram_spline_categorical_spline_categorical(compressed, csr, weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    _assert_expansion_bounded(seen)
    assert not forbid_dense, f"densified a CSR block of {forbid_dense} rows"

    # And the transposed orientation, which takes the other branch.
    actual_t = algebra._cross_gram_spline_categorical_spline_categorical(csr, compressed, weights)
    np.testing.assert_allclose(actual_t, expected.T, rtol=1e-9, atol=1e-9)
    _assert_expansion_bounded(seen)
    assert not forbid_dense


def test_mixed_pair_on_partial_row_overlap_never_densifies(monkeypatch):
    """Same, on the branch that intersects two different row sets."""
    from superglm._group_matrix import _group_matrix_algebra as algebra

    n = 30_000
    compressed, _ = _mixed_spline_cat_pair(n, np.arange(0, n, 2, dtype=np.intp), seed=112)
    _, csr = _mixed_spline_cat_pair(n, np.arange(0, n, 3, dtype=np.intp), seed=114)
    csr.spline_cat_feature = "g"
    weights = np.abs(np.random.default_rng(115).normal(1.0, 0.2, n))

    dense_i = compressed.toarray()
    dense_j = csr.toarray()
    expected = dense_i.T @ (dense_j * weights[:, None])

    seen = _spy_on_row_expansion(monkeypatch)
    forbid_dense = _forbid_csr_densify(monkeypatch)

    actual = algebra._cross_gram_spline_categorical_spline_categorical(compressed, csr, weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    _assert_expansion_bounded(seen)
    assert not forbid_dense, f"densified a CSR block of {forbid_dense} rows"


def _assert_expansion_bounded(seen):
    """The property is that expansion is BOUNDED, not that it never happens.

    Asserting "no expansion" pinned one implementation: when the mixed helper
    moved from aggregating the CSR side to contracting over bounded row chunks,
    three tests broke without anything getting worse. Bounded is the requirement.
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra

    if not seen:
        return
    allowed = algebra._cross_expansion_chunk_rows(0, 0, algebra._MAX_CROSS_EXPANSION_BYTES)
    assert max(seen) <= allowed, (
        f"expanded {max(seen)} rows at once against a {allowed}-row ceiling"
    )


def _forbid_csr_densify(monkeypatch):
    """Record the row count of any CSR block densified to observation rows."""
    densified: list[int] = []
    for name in ("toarray", "todense"):
        original = getattr(sp.csr_matrix, name)

        def spy(self, *args, _orig=original, **kwargs):
            if self.shape[0] > 1_000:  # a (p_i, p_j) result is not the concern
                densified.append(self.shape[0])
            return _orig(self, *args, **kwargs)

        monkeypatch.setattr(sp.csr_matrix, name, spy)
    return densified


def test_tensor_fallback_bounds_its_channel_accumulator(monkeypatch):
    """Reviewer P1 on 8084eb7: row chunking bounded ``block`` but not ``agg``,
    which is ``(K2, n_bins1, K_cat)`` and follows a per-feature ``n_bins`` that
    nothing caps.

    Observable without measuring memory: holding every channel lets each row be
    expanded once, one channel at a time expands them K2 times. So the
    expansion count says which nesting ran.
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from superglm._group_matrix._group_matrix_discretized import (
        DiscretizedTensorGroupMatrix,
    )

    gen = np.random.default_rng(131)
    n, n_bins1, n_bins2 = 20_000, 40, 9
    k1, k2 = 3, 2
    b1 = gen.normal(size=(n_bins1, k1))
    b2 = gen.normal(size=(n_bins2, k2))
    idx1 = gen.integers(0, n_bins1, n).astype(np.intp)
    idx2 = gen.integers(0, n_bins2, n).astype(np.intp)
    joint = np.einsum("ij,ik->ijk", b1[idx1], b2[idx2]).reshape(n, k1 * k2)
    tensor = DiscretizedTensorGroupMatrix(
        b1,
        b2,
        idx1,
        idx2,
        joint,
        gen.normal(size=(k1 * k2, 4)),
        np.arange(n, dtype=np.intp),
        0,
    )
    rows = np.arange(0, n, 2, dtype=np.intp)
    spline_cat = _spline_cat_support_block(n, 300, 5, 3, rows, seed=132)
    weights = np.abs(gen.normal(1.0, 0.2, n))

    monkeypatch.setattr(algebra, "_MAX_DISC_DISC_HIST_CELLS", 1)  # force the fallback
    expected = algebra._cross_gram_tensor_spline_categorical(tensor, spline_cat, weights)

    # Below K2 * n_bins1 * K_cat (400) so the loops invert, but above n_bins1
    # (40) so tiling is meaningful rather than pinned at the irreducible floor.
    monkeypatch.setattr(algebra, "_MAX_AGGREGATE_CELLS", 100)
    seen = _spy_on_row_expansion(monkeypatch)
    actual = algebra._cross_gram_tensor_spline_categorical(tensor, spline_cat, weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    _assert_expansion_bounded(seen)
    # One pass per (channel, basis tile). The tile count is derived, not
    # assumed, so this still pins the inversion when the tiling changes.
    k_cat = spline_cat.B_unique.shape[1]
    tile = algebra._aggregate_column_chunk(n_bins1, k_cat)
    n_tiles = -(-k_cat // tile)
    assert sum(seen) == k2 * n_tiles * rows.size, (
        f"expected {k2} channels x {n_tiles} tiles x {rows.size} rows, saw {sum(seen)}"
    )
    assert sum(seen) > rows.size, "the all-channel accumulator was still built"
    assert n_bins1 * tile <= algebra._MAX_AGGREGATE_CELLS, (
        "a single channel tile still exceeds the aggregate budget"
    )


def test_compressed_ssp_beside_a_wide_sparse_term_bounds_the_aggregate(monkeypatch):
    """Reviewer P1 on 8084eb7, against the ALLOW-LIST rather than the source.

    A support-compressed `DiscretizedSSPGroupMatrix` crossed with a sparse term
    sends `_agg_by_bin` the discrete block's `n_bins` and the sparse block's
    width. Different blocks, so the exemption's stated reason -- that both came
    from the same block -- was false, and a narrow large support beside a wide
    sparse term still allocated without limit.
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from superglm._group_matrix._group_matrix_core import SparseSSPGroupMatrix
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    gen = np.random.default_rng(130)
    n, n_bins, p_narrow, p_wide = 4_000, 900, 3, 600
    compressed = SupportCompressedSSPGroupMatrix(
        gen.normal(size=(n_bins, p_narrow)),
        gen.normal(size=(p_narrow, 2)),
        gen.integers(0, n_bins, n).astype(np.intp),
    )
    wide_basis = sp.csr_matrix(gen.normal(size=(n, p_wide)) * (gen.random((n, p_wide)) < 0.02))
    wide = SparseSSPGroupMatrix(wide_basis, gen.normal(size=(p_wide, 4)))
    weights = np.abs(gen.normal(1.0, 0.2, n))

    expected = compressed.toarray().T @ (wide.toarray() * weights[:, None])

    budget = 10_000  # n_bins * p_wide = 540,000, far over
    monkeypatch.setattr(algebra, "_MAX_AGGREGATE_CELLS", budget)
    allocated = []
    original = algebra._csr_weighted_bincount

    def spy(data, indices, indptr, n_cols, bin_idx, W, n_bins_arg):
        allocated.append(int(n_bins_arg) * int(n_cols))
        return original(data, indices, indptr, n_cols, bin_idx, W, n_bins_arg)

    monkeypatch.setattr(algebra, "_csr_weighted_bincount", spy)

    actual = algebra._cross_gram(compressed, wide, weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    assert all(cells <= budget for cells in allocated), (
        f"allocated {max(allocated)} cells against a {budget}-cell budget"
    )


def test_mixed_chunk_bounds_the_sparse_payload_not_just_the_expansion(monkeypatch):
    """Reviewer P1 on 2e3af3e: the chunk budgeted the dense expansion only.

    ``nnz`` per row belongs to the OTHER block -- a cardinal-CR basis is
    structurally dense -- so a narrow compressed side permits a huge row count
    and the weighted CSR slice follows it. Five compressed columns admit ~1.68M
    rows, which against a 20-column dense CSR is tens of millions of entries.
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra

    gen = np.random.default_rng(160)
    n, n_support, p_b, p_csr = 6_000, 40, 5, 20
    b_unique = gen.normal(size=(n_support, p_b))
    support_idx = gen.integers(0, n_support, n).astype(np.intp)
    # Structurally dense, as a cardinal-CR interaction basis is.
    dense_csr = sp.csr_matrix(gen.normal(size=(n, p_csr)))
    weights = np.abs(gen.normal(1.0, 0.2, n))

    expected = b_unique[support_idx].T @ (dense_csr.toarray() * weights[:, None])

    budget = 4_000  # bytes
    monkeypatch.setattr(algebra, "_MAX_CROSS_EXPANSION_BYTES", budget)
    seen = _spy_on_row_expansion(monkeypatch)

    actual = algebra._support_csr_raw_cross(b_unique, support_idx, dense_csr, weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    assert seen, "expected the helper to run"

    assert sum(seen) == n, "the chunks must cover every row exactly once"

    # Do NOT re-derive ``nnz <= budget // 12`` from indptr here.  That is the
    # arithmetic ``_mixed_chunk_stop`` already used to CHOOSE the chunk, so
    # asserting it back observes no allocation and cannot fail -- which is
    # exactly how the 2.7x overshoot below survived the last time this class of
    # bug was fixed.  Measure the bytes instead; see the test that follows.


def test_mixed_chunk_peak_bytes_stay_inside_the_budget_the_sizing_assumes(monkeypatch):
    """The chunk budget assumes 12 B per stored entry.  Hold it to that.

    ``csr[a:b].multiply(w[:, None])`` costs three live buffers per entry, not
    one: the slice is a full copy and scipy routes the product through COO.
    Measured 32.2 B/entry, so a 64 MiB bound really peaked near 170 MiB.

    This asserts TRACED BYTES at the moment of the weighting, which is the
    quantity the budget is denominated in.  A structural assertion (no
    ``.multiply`` in the loop) would pin today's implementation rather than the
    property; a byte count survives a rewrite.
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra

    gen = np.random.default_rng(4)
    n_rows, p_csr = 12_000, 20
    dense_csr = sp.csr_matrix(gen.normal(size=(n_rows, p_csr)))
    weights = np.abs(gen.normal(1.0, 0.2, n_rows))
    nnz = int(dense_csr.nnz)

    peak, chunk = own_traced_peak(algebra._weighted_row_chunk, dense_csr, weights, 0, n_rows)

    bytes_per_entry = peak / nnz
    assert bytes_per_entry <= 12.0, (
        f"weighting the chunk peaked at {bytes_per_entry:.1f} bytes per stored "
        f"entry against the {12} the chunk budget assumes"
    )

    # Bit-exact against the route it replaces: same two floats, same order.
    reference = dense_csr.multiply(weights[:, None]).tocsr()
    assert np.array_equal(chunk.toarray(), reference.toarray())


def test_mixed_pairing_peak_stays_inside_the_two_budgets_it_maintains(monkeypatch):
    """End to end, through the public helper, on traced bytes.

    ``_support_csr_raw_cross`` maintains two budgets: the dense expansion of
    the compressed side, and the sparse payload beside it.  Their sum is the
    honest ceiling, so ~2x ``_MAX_CROSS_EXPANSION_BYTES`` is the bound -- and
    it holds regardless of how the weighting is implemented, which is what
    makes this survive a rewrite.

    Measured 3.11x before the chunk weighting was fixed and 1.73x after, so
    this discriminates on BEHAVIOUR rather than on the presence of a helper.
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra

    gen = np.random.default_rng(4)
    n_rows, p_b, p_csr, n_support = 12_000, 5, 20, 40
    b_unique = gen.normal(size=(n_support, p_b))
    support_idx = gen.integers(0, n_support, n_rows).astype(np.intp)
    dense_csr = sp.csr_matrix(gen.normal(size=(n_rows, p_csr)))
    weights = np.abs(gen.normal(1.0, 0.2, n_rows))

    budget = 1 << 16
    monkeypatch.setattr(algebra, "_MAX_CROSS_EXPANSION_BYTES", budget)

    expected = b_unique[support_idx].T @ (dense_csr.toarray() * weights[:, None])

    peak, actual = own_traced_peak(
        algebra._support_csr_raw_cross, b_unique, support_idx, dense_csr, weights
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)

    ratio = peak / budget
    assert ratio <= 2.0, (
        f"mixed pairing peaked at {ratio:.2f}x the {budget}-byte budget; the two "
        f"budgets it maintains (dense expansion, sparse payload) sum to 2x"
    )


def test_narrow_support_beside_a_wide_csr_term_bounds_the_aggregate(monkeypatch):
    """Reviewer P1 on 259fce2, inside the helper written to fix the previous
    P1: the compression gate bounds ``n_support`` against the COMPRESSED
    block's width, never against the paired CSR block's.  A narrow compressed
    term beside a wide CSR term passes both gates and still allocates without
    limit.  The shipped tests used widths 5 and 6 and could not see it."""
    from superglm._group_matrix import _group_matrix_algebra as algebra

    gen = np.random.default_rng(120)
    n, n_support, p_narrow, p_wide = 4_000, 40, 3, 700
    b_unique = gen.normal(size=(n_support, p_narrow))
    support_idx = gen.integers(0, n_support, n).astype(np.intp)
    wide = sp.csr_matrix(gen.normal(size=(n, p_wide)) * (gen.random((n, p_wide)) < 0.02))
    weights = np.abs(gen.normal(1.0, 0.2, n))

    expected = b_unique[support_idx].T @ (wide.toarray() * weights[:, None])

    # Lowered so a small fixture exercises the multi-pass path; the real budget
    # would need an n_support in the tens of thousands to trip on p_wide=700.
    budget = 4_000
    monkeypatch.setattr(algebra, "_MAX_AGGREGATE_CELLS", budget)

    # Observe the PROPERTY -- nothing observation-shaped and nothing
    # cross-shaped gets built -- rather than one implementation's mechanism.
    # An earlier version spied on the bincount kernel and broke when the helper
    # stopped using one, which is a test encoding the fix instead of the
    # requirement.
    seen = _spy_on_row_expansion(monkeypatch)
    forbid_dense = _forbid_csr_densify(monkeypatch)

    actual = algebra._support_csr_raw_cross(b_unique, support_idx, wide, weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    _assert_expansion_bounded(seen)
    assert not forbid_dense, f"densified the wide CSR term ({forbid_dense} rows)"
    assert sum(seen) == n, "each row should be expanded exactly once, in one pass"


def test_two_large_supports_never_build_a_cross_shaped_aggregate(monkeypatch):
    """Reviewer P1 on 259fce2: a compressed main effect beside a compressed
    ``spline_cat`` whose joint support exceeds the histogram cap used to fall
    through to ``_agg_by_bin``, whose output is ``(n_bins_main, p_spline_cat)``
    -- a row count from one block against a width from the other, bounded by
    neither support gate."""
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    gen = np.random.default_rng(121)
    n, n_bins_main, p_main = 20_000, 300, 4
    main = SupportCompressedSSPGroupMatrix(
        gen.normal(size=(n_bins_main, p_main)),
        gen.normal(size=(p_main, 3)),
        gen.integers(0, n_bins_main, n).astype(np.intp),
    )
    rows = np.arange(0, n, 2, dtype=np.intp)
    spline_cat = _spline_cat_support_block(n, 250, 5, 3, rows, seed=122)
    weights = np.abs(gen.normal(1.0, 0.2, n))

    expected = algebra._cross_gram(main, spline_cat, weights)

    # Force the histogram cap to decline, which is what a large joint support does.
    monkeypatch.setattr(algebra, "_MAX_DISC_DISC_HIST_CELLS", 1)
    called = []
    original = algebra._agg_by_bin
    monkeypatch.setattr(
        algebra,
        "_agg_by_bin",
        lambda *a, **k: called.append(1) or original(*a, **k),
    )

    actual = algebra._cross_gram(main, spline_cat, weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    assert not called, (
        "declining at the cell cap fell through to _agg_by_bin, whose output "
        "is cross-shaped and bounded by neither support gate"
    )


def test_agg_by_bin_expands_the_spline_cat_level_in_chunks(monkeypatch):
    """Reviewer finding on d2c4863, and the site my own sweep missed.

    Reached when ``_cross_gram_discrete_spline_categorical`` declines at its
    cell cap and dispatch falls through to the disc-x-non-disc branch.  That
    fall-through is newly reachable because a lossless support makes ``n_bins``
    large on both sides -- binned at the 256 default the cell product is 65,536,
    three orders under the cap.
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra

    gen = np.random.default_rng(90)
    n, n_bins, p_g = 40_000, 16, 4
    rows = np.arange(0, n, 2, dtype=np.intp)
    spline_cat = _spline_cat_support_block(n, 600, 5, p_g, rows, seed=91)
    bin_idx = gen.integers(0, n_bins, n).astype(np.intp)
    weights = np.abs(gen.normal(1.0, 0.2, n))

    expected = algebra._agg_by_bin(spline_cat, bin_idx, weights, n_bins)

    monkeypatch.setattr(algebra, "_MAX_CROSS_EXPANSION_BYTES", 1 << 12)
    seen = _spy_on_row_expansion(monkeypatch)

    actual = algebra._agg_by_bin(spline_cat, bin_idx, weights, n_bins)

    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    assert seen, "expected the aggregation to expand support rows"
    allowed = algebra._cross_expansion_chunk_rows(p_g, 0, 1 << 12)
    assert max(seen) <= allowed, f"expanded {max(seen)} rows at once against a {allowed}-row budget"
    assert sum(seen) == rows.size


def test_support_gate_thresholds_are_not_frozen_at_import(monkeypatch):
    """A threshold bound as a default argument cannot be lowered by a test, so
    a test written to force a decision silently observes the default instead.

    This is the defect that already produced one false pass in this branch; it
    survived on all three support entry points.
    """
    from superglm._group_matrix import _group_matrix_support as support

    basis, _, row_index = _repeated_basis()  # a known accept-shape

    assert support.detect_row_support(basis) is not None
    assert support.plan_row_support(basis, row_index) is not None
    assert support.plan_verified_row_support(basis, row_index) is not None

    # An unreachable speedup must turn every one of them down.
    monkeypatch.setattr(support, "DEFAULT_MIN_SPEEDUP", 1e12)

    assert support.detect_row_support(basis) is None
    assert support.plan_row_support(basis, row_index) is None
    assert support.plan_verified_row_support(basis, row_index) is None


def test_spline_cat_pre_gate_and_inner_gate_cannot_disagree(monkeypatch):
    """``_plan_spline_cat_support`` runs a cheap gate and then calls one that
    re-runs it.  They must resolve the SAME threshold: the outer read its value
    at call time while the inner used a frozen default, so a patch made the two
    disagree and the block fell back to CSR while the test believed it had
    forced acceptance."""
    from superglm._group_matrix import _group_matrix_support as support
    from superglm.features.interaction import _plan_spline_cat_support

    n = 20_000
    # A shape the default threshold turns down: 40% distinct rows on a sparse
    # basis costs more than it saves.  x is the grouping itself, so the offered
    # grouping matches the basis and verification cannot be what declines.
    basis, _, row_index = _repeated_basis(n=n, n_support=n * 4 // 10, seed=93)
    x = row_index.astype(np.float64)
    active = np.arange(n, dtype=np.intp)

    assert _plan_spline_cat_support(basis, x, active, n_levels=2) is None

    # Patch the threshold DOWN, which is the direction a test forcing
    # acceptance would use.  With the inner gate frozen at the default, the
    # outer accepts on the patched value and the inner declines on the old one,
    # so this returns None and reads as "the gate declined" -- believable and
    # wrong.  Both gates must now resolve the same number.
    monkeypatch.setattr(support, "DEFAULT_MIN_SPEEDUP", 0.5)
    assert _plan_spline_cat_support(basis, x, active, n_levels=2) is not None


def test_tensor_by_spline_cat_fallback_expands_rows_in_chunks(monkeypatch):
    """Reviewer finding on 814a0e0, the sibling of the bounded support-support
    fallback: over the cell cap this branch materialised the whole level."""
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from superglm._group_matrix._group_matrix_discretized import (
        DiscretizedTensorGroupMatrix,
    )

    gen = np.random.default_rng(70)
    n, n_bins1, n_bins2 = 40_000, 12, 9
    b1 = gen.normal(size=(n_bins1, 3))
    b2 = gen.normal(size=(n_bins2, 2))
    idx1 = gen.integers(0, n_bins1, n).astype(np.intp)
    idx2 = gen.integers(0, n_bins2, n).astype(np.intp)
    joint = np.einsum("ij,ik->ijk", b1[idx1], b2[idx2]).reshape(n, 6)
    tensor = DiscretizedTensorGroupMatrix(
        b1, b2, idx1, idx2, joint, gen.normal(size=(6, 4)), np.arange(n, dtype=np.intp), 0
    )
    rows = np.arange(0, n, 2, dtype=np.intp)
    spline_cat = _spline_cat_support_block(n, 400, 5, 3, rows, seed=71)
    weights = np.abs(gen.normal(1.0, 0.2, n))

    expected = algebra._cross_gram_tensor_spline_categorical(tensor, spline_cat, weights)

    # Force the over-cap branch, then hold it to the expansion budget.
    monkeypatch.setattr(algebra, "_MAX_DISC_DISC_HIST_CELLS", 1)
    monkeypatch.setattr(algebra, "_MAX_CROSS_EXPANSION_BYTES", 1 << 13)
    seen = _spy_on_row_expansion(monkeypatch)

    actual = algebra._cross_gram_tensor_spline_categorical(tensor, spline_cat, weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    assert seen, "expected the over-cap branch to expand support rows"
    allowed = algebra._cross_expansion_chunk_rows(5, 0, 1 << 13)
    assert max(seen) <= allowed, f"expanded {max(seen)} rows at once against a {allowed}-row budget"
    # Each row expanded exactly once across all K2 passes, not once per pass.
    assert sum(seen) == rows.size


def test_categorical_by_spline_cat_expands_rows_in_chunks(monkeypatch):
    """Found by sweeping for the same class rather than reported.

    Pre-dates support compression, but compression makes it hot: a Categorical
    main effect beside a spline_cat term is every model this targets.
    """
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from superglm._group_matrix._group_matrix_core import CategoricalGroupMatrix

    gen = np.random.default_rng(72)
    n = 40_000
    codes = gen.integers(0, 4, n).astype(np.int32)
    gm_cat = CategoricalGroupMatrix(codes, 4)
    rows = np.arange(0, n, 2, dtype=np.intp)
    spline_cat = _spline_cat_support_block(n, 300, 6, 3, rows, seed=73)
    weights = np.abs(gen.normal(1.0, 0.2, n))

    expected = algebra._cross_gram_categorical_spline_categorical(gm_cat, spline_cat, weights)

    monkeypatch.setattr(algebra, "_MAX_CROSS_EXPANSION_BYTES", 1 << 13)
    seen = _spy_on_row_expansion(monkeypatch)

    actual = algebra._cross_gram_categorical_spline_categorical(gm_cat, spline_cat, weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    assert seen, "expected the aggregation to expand support rows"
    allowed = algebra._cross_expansion_chunk_rows(6, 0, 1 << 13)
    assert max(seen) <= allowed, f"expanded {max(seen)} rows at once against a {allowed}-row budget"
    assert sum(seen) == rows.size


def test_a_one_bin_levels_blocks_form_one_weight_sum_bit_for_bit():
    """Every block that carries a one-bin level forms the same weight sum, to the bit.

    A level whose rows all sit in one support bin makes its dummy an exact
    alias of its spline_cat smooth, and the alias cancels in the formed Gram
    only if every block forms the level's weight sum identically: the
    categorical diagonal and ``X'W`` (``_bincount_levels`` over all rows),
    the categorical x spline_cat cross, and the spline's own Gram and ``X'W``
    (``gram_rmatvec`` over ``row_idx``).  Summed apart, the residue is the
    difference: 5.5e4 u over 103,957 rows on freMTPL2, -1.8e-12 against the
    eigensolver's bar of 2.4e-13.

    The bin's support row is ``1.0`` in one column and ``1.1`` in another,
    with an identity transform.  Through the ``1.0`` column every product is
    exact, so each block's entry IS the sum it formed, and all must be one
    number, whichever sign a difference would round to.  Through the ``1.1``
    column the cross must be that sum times ``1.1``, one rounding, not a sum
    of per-row products.  Read through the assembly a fit runs (the
    execution plan's moments, block queue included) and through each block's
    own method.  Mutations: the chunked row-product cross (6eb42f3f), the
    spline's rows or the categorical's levels summed in another order.
    """
    from superglm._group_matrix._group_matrix_algebra import _BlockWeightCache, _cross_gram
    from superglm._group_matrix._group_matrix_core import CategoricalGroupMatrix
    from superglm._group_matrix._group_matrix_discretized import (
        DiscretizedSplineCategoricalGroupMatrix,
    )
    from superglm.group_matrix import DesignMatrix

    gen = np.random.default_rng(91)
    n, n_bins, level, one_bin = 200_000, 6, 1, 4
    codes = gen.integers(0, 3, n)
    gm_cat = CategoricalGroupMatrix(codes, 3)
    rows = np.flatnonzero(gm_cat.codes == level)
    support = np.eye(n_bins)
    support[one_bin] = 0.0
    support[one_bin, :2] = (1.0, 1.1)
    spline_cat = DiscretizedSplineCategoricalGroupMatrix(
        support, np.eye(n_bins), np.full(n, one_bin, dtype=np.intp), rows
    )
    weights = gen.uniform(0.05, 0.15, n)
    weighted_z = weights * gen.normal(size=n)
    exact, scaled = 3, 4

    plan = DesignMatrix([gm_cat, spline_cat], n=n, p=3 + n_bins).execution_plan
    moments = plan._moments_prevalidated(
        weights, rhs=(weighted_z,), include_xtw=True, _cache=_BlockWeightCache()
    )
    own_gram, own_xtw, _ = spline_cat.gram_rmatvec(weights, weighted_z)
    cross = _cross_gram(gm_cat, spline_cat, weights)
    sums = {
        "assembled categorical diagonal": moments.gram[level, level],
        "assembled categorical X'W": moments.xtw[level],
        "assembled cross": moments.gram[level, exact],
        "assembled spline Gram": moments.gram[exact, exact],
        "assembled spline X'W": moments.xtw[exact],
        "categorical gram()": gm_cat.gram(weights)[level, level],
        "categorical rmatvec()": gm_cat.rmatvec(weights)[level],
        "cross": cross[level, 0],
        "spline gram_rmatvec() Gram": own_gram[0, 0],
        "spline gram_rmatvec() X'W": own_xtw[0],
    }
    level_sum = sums["assembled categorical diagonal"]
    assert all(value == level_sum for value in sums.values()), sums
    scaled_sum = 1.1 * level_sum
    assert moments.gram[level, scaled] == cross[level, 1] == scaled_sum
    assert moments.xtw[scaled] == own_xtw[1] == scaled_sum
    assert moments.gram[scaled, scaled] == own_gram[1, 1] == 1.1 * scaled_sum
    # the fixture sees order: the same rows summed backwards differ
    assert np.cumsum(weights[rows][::-1])[-1] != level_sum


def test_row_chunking_below_the_threshold_is_bit_identical():
    """Chunking reorders a sum, so it must not engage on ordinary fits."""
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from superglm._group_matrix._group_matrix_kernels import _weighted_bincount_2d

    gen = np.random.default_rng(74)
    n, n_bins, p_b = 5_000, 7, 6
    b_unique = gen.normal(size=(50, p_b))
    support_idx = gen.integers(0, 50, n).astype(np.intp)
    bin_idx = gen.integers(0, n_bins, n).astype(np.intp)
    weights = gen.normal(0.0, 1.0, n)

    one_shot = _weighted_bincount_2d(bin_idx, weights, b_unique[support_idx], n_bins)
    chunked = algebra._chunked_support_bincount_2d(bin_idx, weights, b_unique, support_idx, n_bins)

    # Default budget dwarfs this block, so the loop runs once: bit-identical.
    np.testing.assert_array_equal(chunked, one_shot)


def _forbid_2d_histogram(monkeypatch, pair_name):
    """Make the joint histogram fatal so a cap test cannot pass by taking it."""
    from superglm._group_matrix import _group_matrix_algebra as algebra

    def refuse(*args, **kwargs):
        raise AssertionError(f"{pair_name} built an unbounded joint histogram")

    monkeypatch.setattr(algebra, "_disc_disc_2d_hist", refuse)


def _spline_cat_support_block(n, n_support, p_b, p_g, rows, seed):
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSplineCategoricalGroupMatrix,
    )

    gen = np.random.default_rng(seed)
    base = gen.normal(size=(n_support, p_b))
    row_index = gen.integers(0, n_support, n).astype(np.intp)
    block = SupportCompressedSplineCategoricalGroupMatrix(
        base, gen.normal(size=(p_b, p_g)), row_index, rows
    )
    block.spline_cat_feature = "f"
    block.spline_cat_level = "1"
    return block


def test_wide_supports_cross_gram_without_a_joint_histogram(monkeypatch):
    """Two spline_cat terms over the same factor multiply their support sizes
    into one histogram.  A lossless support is bounded by the row count, not by
    a bin count, so that product has to be capped."""
    from superglm._group_matrix import _group_matrix_algebra as algebra

    n = 3000
    rows = np.arange(0, n, 2, dtype=np.intp)
    weights = np.abs(np.random.default_rng(17).normal(1.0, 0.2, n))
    left = _spline_cat_support_block(n, 400, 5, 3, rows, seed=18)
    right = _spline_cat_support_block(n, 350, 4, 2, rows, seed=19)

    expected = algebra._cross_gram_spline_categorical_spline_categorical(left, right, weights)

    monkeypatch.setattr(algebra, "_MAX_DISC_DISC_HIST_CELLS", 1_000)
    _forbid_2d_histogram(monkeypatch, "spline_cat x spline_cat")
    actual = algebra._cross_gram_spline_categorical_spline_categorical(left, right, weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


def test_wide_supports_cross_gram_on_partial_row_overlap_without_a_histogram(monkeypatch):
    """Same cap, on the branch that intersects two different row sets."""
    from superglm._group_matrix import _group_matrix_algebra as algebra

    n = 3000
    weights = np.abs(np.random.default_rng(20).normal(1.0, 0.2, n))
    left = _spline_cat_support_block(n, 400, 5, 3, np.arange(0, n, 2, dtype=np.intp), seed=21)
    right = _spline_cat_support_block(n, 350, 4, 2, np.arange(0, n, 3, dtype=np.intp), seed=22)
    right.spline_cat_feature = "g"

    expected = algebra._cross_gram_spline_categorical_spline_categorical(left, right, weights)

    monkeypatch.setattr(algebra, "_MAX_DISC_DISC_HIST_CELLS", 1_000)
    _forbid_2d_histogram(monkeypatch, "spline_cat x spline_cat")
    actual = algebra._cross_gram_spline_categorical_spline_categorical(left, right, weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


def test_tensor_by_wide_spline_cat_cross_gram_without_a_joint_histogram(monkeypatch):
    """A per-feature ``discrete=True`` spline can put a binned tensor beside a
    lossless spline_cat, and that pair histograms too."""
    from superglm._group_matrix import _group_matrix_algebra as algebra
    from superglm._group_matrix._group_matrix_discretized import (
        DiscretizedTensorGroupMatrix,
    )

    gen = np.random.default_rng(23)
    n, n_bins1, n_bins2 = 3000, 12, 9
    b1 = gen.normal(size=(n_bins1, 3))
    b2 = gen.normal(size=(n_bins2, 2))
    idx1 = gen.integers(0, n_bins1, n).astype(np.intp)
    idx2 = gen.integers(0, n_bins2, n).astype(np.intp)
    joint = np.einsum("ij,ik->ijk", b1[idx1], b2[idx2]).reshape(n, 6)
    tensor = DiscretizedTensorGroupMatrix(
        b1,
        b2,
        idx1,
        idx2,
        joint,
        gen.normal(size=(6, 4)),
        np.arange(n, dtype=np.intp),
        tensor_id=0,
    )
    rows = np.arange(0, n, 2, dtype=np.intp)
    spline_cat = _spline_cat_support_block(n, 400, 5, 3, rows, seed=24)
    weights = np.abs(gen.normal(1.0, 0.2, n))

    expected = algebra._cross_gram_tensor_spline_categorical(tensor, spline_cat, weights)

    monkeypatch.setattr(algebra, "_MAX_DISC_DISC_HIST_CELLS", 1_000)
    _forbid_2d_histogram(monkeypatch, "tensor x spline_cat")
    actual = algebra._cross_gram_tensor_spline_categorical(tensor, spline_cat, weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


# ── budget against the basis a decline keeps ──────────────────────
#
# On the full freMTPL2 book the exact-path Density x DrivAge tensor had 63,422
# distinct rows of 144 (73 MB) against the 64 MiB budget, so the gate kept its
# 1.17 GB CSR basis instead and every Gram, cross and matvec ran over 678k rows
# rather than 63k.  A budget that keeps the larger representation bounds nothing.


def test_support_over_the_budget_compresses_when_the_kept_csr_is_larger(monkeypatch):
    from superglm import dm_builder
    from superglm._group_matrix import _group_matrix_support
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    gen = np.random.default_rng(5)
    n, n_support, p_b = 20_000, 400, 36
    base = gen.uniform(0.1, 1.0, size=(n_support, p_b))  # saturated, like a cr tensor
    basis = sp.csr_matrix(base[gen.permutation(np.arange(n) % n_support)])
    budget = n_support * p_b * 8 - 1
    monkeypatch.setattr(_group_matrix_support, "DEFAULT_MAX_SUPPORT_BYTES", budget)

    assert detect_row_support(basis) is None  # over the budget, nothing replaced
    group = dm_builder._build_ssp_group(basis, np.eye(p_b))
    assert type(group) is SupportCompressedSSPGroupMatrix
    np.testing.assert_array_equal(group.B_unique[group.bin_idx], basis.toarray())


def test_budget_declines_a_compressed_group_the_kept_csr_cannot_hold():
    from superglm._group_matrix._group_matrix_support import _passes_support_gates

    n, n_support, p_b = 20_000, 400, 36
    support = n_support * p_b * 8
    # The block, its projection and weighted copy, and the row index.
    compressed = 3 * support + n * np.dtype(np.intp).itemsize
    over_budget = (n, n_support, p_b, n * p_b, 1.5, support - 1)

    assert _passes_support_gates(*over_budget, replaced_bytes=compressed)
    assert not _passes_support_gates(*over_budget, replaced_bytes=compressed - 1)
    assert not _passes_support_gates(*over_budget)
    assert _passes_support_gates(n, n_support, p_b, n * p_b, 1.5, support)


def test_exact_tensor_keeps_its_support_when_its_csr_basis_is_larger(monkeypatch):
    import pandas as pd

    from superglm import Spline, SuperGLM
    from superglm._group_matrix import _group_matrix_support
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    gen = np.random.default_rng(9)
    n = 8000
    frame = pd.DataFrame(
        {"a": gen.integers(0, 60, n).astype(float), "b": gen.integers(0, 25, n).astype(float)}
    )
    model = SuperGLM(
        family="poisson",
        selection_penalty=0,
        discrete=False,
        features={"a": Spline(kind="cr", n_knots=8), "b": Spline(kind="cr", n_knots=5)},
        interactions=[("a", "b")],
    )
    # Every support is now over the budget; each is smaller than its CSR.
    monkeypatch.setattr(_group_matrix_support, "DEFAULT_MAX_SUPPORT_BYTES", 1)
    model._build_design_matrix(frame, gen.poisson(1.0, n).astype(float), np.ones(n), None)

    kinds = [type(group) for group in model._dm.group_matrices]
    assert kinds.count(SupportCompressedSSPGroupMatrix) == 3, kinds


def test_decomposed_exact_tensor_detects_and_stores_one_support(monkeypatch):
    # A decompose=True tensor's bilinear and wiggly groups share one basis and
    # differ only in R_inv. Detected per group, the basis was hashed and
    # verified twice and each group kept its own rows: 2S + 16n retained,
    # against the one CSR basis that each group's 3S + 8n charge assumed.
    import pandas as pd

    from superglm import Spline, SuperGLM
    from superglm._group_matrix import _group_matrix_support
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    gen = np.random.default_rng(10)
    n = 8000
    frame = pd.DataFrame(
        {"a": gen.integers(0, 60, n).astype(float), "b": gen.integers(0, 25, n).astype(float)}
    )
    widths = []
    for name in ("detect_row_support", "detect_cell_support"):
        detect = getattr(_group_matrix_support, name)

        def counted(basis, *args, detect=detect, **kwargs):
            widths.append(basis.shape[1])
            return detect(basis, *args, **kwargs)

        monkeypatch.setattr(_group_matrix_support, name, counted)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0,
        discrete=False,
        features={"a": Spline(kind="cr", n_knots=8), "b": Spline(kind="cr", n_knots=5)},
    )
    model._add_interaction("a", "b", decompose=True)
    model._build_design_matrix(frame, gen.poisson(1.0, n).astype(float), np.ones(n), None)

    subgroups = {
        group.subgroup_type: matrix
        for group, matrix in zip(model._groups, model._dm.group_matrices, strict=True)
        if group.subgroup_type is not None
    }
    bilinear, wiggly = subgroups["bilinear"], subgroups["wiggly"]
    assert type(bilinear) is type(wiggly) is SupportCompressedSSPGroupMatrix
    assert bilinear.B_unique is wiggly.B_unique
    assert bilinear.bin_idx is wiggly.bin_idx
    assert widths.count(bilinear.B_unique.shape[1]) == 1
    # Null plus range space: the subgroups' Gram products total one block.
    assert bilinear.shape[1] + wiggly.shape[1] == bilinear.B_unique.shape[1]


# ── exact build on distinct values and occupied cells ─────────────
#
# An exact spline basis is evaluated once per distinct covariate value and a
# tensor's rows once per occupied cell, then indexed back to the rows (Wood,
# Li, Shaddick & Augustin 2017; Li & Wood 2020).  ``distinct_values``
# declining restores the build over every row, whose design and fit the
# distinct build must reproduce bit for bit.


def _distinct_build_case(seed=31, n=6000):
    import pandas as pd

    from superglm import Categorical, Spline, SuperGLM

    gen = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "a": gen.integers(18, 90, n).astype(float),
            "b": gen.integers(0, 30, n).astype(float),
            "c": np.round(gen.gamma(2.0, 3.0, n), 1),
            # "s" is a declared level no training row carries.
            "g": pd.Categorical(gen.choice(["p", "q", "r"], n), categories=["p", "q", "r", "s"]),
        }
    )
    y = gen.poisson(np.exp(0.3 * np.sin(frame["a"].to_numpy() / 9.0))).astype(float)
    weight = gen.uniform(0.5, 2.0, n)
    offset = np.log(gen.uniform(0.2, 1.0, n))

    def model():
        built = SuperGLM(
            family="poisson",
            selection_penalty=0,
            discrete=False,
            features={
                # The boundary clips both tails, so distinct values share rows.
                "a": Spline(kind="cr", n_knots=6, boundary=(25.0, 80.0)),
                "b": Spline(kind="ps", n_knots=5),
                "c": Spline(kind="bs", n_knots=5),
                "g": Categorical(unseen="base"),
            },
            interactions=[("a", "b"), ("a", "g")],
        )
        built._add_interaction("c", "b", decompose=True)
        return built

    return frame, y, weight, offset, model


def _assert_same_state(a, b, path="", depth=0, _partitions=None):
    """Equal types, and arrays equal in dtype, shape and bits, all the way down."""
    assert type(a) is type(b), path
    if _partitions is None:
        _partitions = ({}, {})
    if path.endswith("['_level_support']['partition']"):
        # An ownership token is unique to a compiled design. Compare the
        # sharing relation across its groups, preserving all support data below.
        assert type(a) is object, path
        left, right = _partitions
        assert left.setdefault(a, len(left)) == right.setdefault(b, len(right)), path
        return
    if isinstance(a, np.ndarray):
        assert (a.dtype, a.shape) == (b.dtype, b.shape), path
        if a.dtype == object:
            assert a.tolist() == b.tolist(), path
        else:
            assert a.tobytes() == b.tobytes(), path
    elif sp.issparse(a):
        assert (a.format, a.shape) == (b.format, b.shape), path
        for part in ("data", "indices", "indptr"):
            _assert_same_state(
                getattr(a, part), getattr(b, part), f"{path}.{part}", depth, _partitions
            )
    elif isinstance(a, float):
        assert a.hex() == b.hex(), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            _assert_same_state(a[key], b[key], f"{path}[{key!r}]", depth + 1, _partitions)
    elif isinstance(a, list | tuple):
        assert len(a) == len(b), path
        for i, (x, z) in enumerate(zip(a, b, strict=True)):
            _assert_same_state(x, z, f"{path}[{i}]", depth + 1, _partitions)
    elif callable(a):
        return
    elif depth < 6 and (state := _object_state(a)) is not None:
        _assert_same_state(state, _object_state(b), path, depth + 1, _partitions)
    else:
        assert a == b, path


def _object_state(obj) -> dict | None:
    """An object's attributes, from its ``__dict__`` and every class's ``__slots__``."""
    state = dict(getattr(obj, "__dict__", {}))
    for klass in type(obj).__mro__:
        slots = getattr(klass, "__slots__", ())
        for slot in (slots,) if isinstance(slots, str) else slots:
            if slot not in ("__dict__", "__weakref__") and hasattr(obj, slot):
                state[slot] = getattr(obj, slot)
    return state or None


def test_exact_build_on_distinct_values_is_the_row_build(monkeypatch):
    from superglm._group_matrix import _group_matrix_support

    frame, y, weight, offset, model = _distinct_build_case()
    distinct, rows = model(), model()
    distinct.fit_reml(frame, y, sample_weight=weight, offset=offset, max_reml_iter=3)
    with monkeypatch.context() as patch:
        patch.setattr(_group_matrix_support, "distinct_values", lambda x: None)
        rows.fit_reml(frame, y, sample_weight=weight, offset=offset, max_reml_iter=3)

    # Support rows, row index, R_inv and penalty of every group, and the specs.
    _assert_same_state(distinct._dm.group_matrices, rows._dm.group_matrices, "groups")
    _assert_same_state(dict(distinct._specs), dict(rows._specs), "specs")
    _assert_same_state(
        dict(distinct._interaction_specs), dict(rows._interaction_specs), "interactions"
    )
    np.testing.assert_array_equal(distinct.result.beta, rows.result.beta)
    # New rows: a level unseen at fit, and covariates past every knot.
    new = frame.iloc[:600].copy()
    new["g"] = new["g"].cat.add_categories("t")
    new.loc[new.index[::3], "g"] = "t"
    new.loc[new.index[::4], "a"] = 150.0
    new.loc[new.index[::5], "c"] = 90.0
    new.loc[new.index[::7], "b"] = -10.0
    np.testing.assert_array_equal(
        distinct.predict(new, offset=offset[:600]), rows.predict(new, offset=offset[:600])
    )


def _force_margin_rows_to_repeat(monkeypatch):
    """Give each tensor margin row its value's first row, so equal values give equal rows.

    The centred margins are n-row BLAS products, and whether a kernel rounds a
    row alike wherever it sits is its own business: forced, the cell route
    does not depend on it.
    """
    from superglm.features import interaction

    prepare = interaction.TensorInteraction._prepare_centered_marginals

    def repeated(self, x1, x2, *args, **kwargs):
        B1, B2, *rest = prepare(self, x1, x2, *args, **kwargs)
        margins = []
        for B, x in ((B1, x1), (B2, x2)):
            _, first, index = np.unique(np.asarray(x), return_index=True, return_inverse=True)
            margins.append(B[first][index.ravel()])
        return (*margins, *rest)

    monkeypatch.setattr(interaction.TensorInteraction, "_prepare_centered_marginals", repeated)


@pytest.mark.pins_behaviour
def test_exact_build_never_forms_a_basis_over_every_row(monkeypatch):
    """Pin that exact support-compressed spline builds evaluate fewer than ``n`` rows after inlining cardinal spec helpers."""
    from superglm._group_matrix import _group_matrix_support
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSplineCategoricalGroupMatrix,
        SupportCompressedSSPGroupMatrix,
    )
    from superglm.features import _spline_runtime, interaction, spline

    frame, y, weight, offset, model = _distinct_build_case()
    _force_margin_rows_to_repeat(monkeypatch)
    evaluated, kronecker_rows, scanned_rows, cell_rows = [], [], [], []

    def spy(target, name, record, rows_of):
        original = getattr(target, name)

        def counted(*args, **kwargs):
            record.append(rows_of(*args))
            return original(*args, **kwargs)

        monkeypatch.setattr(target, name, counted)

    for name in ("basis_matrix", "raw_basis_matrix"):
        spy(_spline_runtime, name, evaluated, lambda spec, x: np.size(x))
    for name in ("_basis_matrix", "_raw_basis_matrix"):
        spy(spline.CardinalCRSpline, name, evaluated, lambda spec, x: np.size(x))
    spy(interaction, "_row_kron", kronecker_rows, lambda b1, b2: b1.shape[0])
    spy(_group_matrix_support, "detect_row_support", scanned_rows, lambda b: b.shape[0])
    spy(_group_matrix_support, "detect_cell_support", cell_rows, lambda b, index: b.shape[0])
    built = model()
    built._build_design_matrix(frame, y, weight, offset)

    n = len(frame)
    assert evaluated and max(evaluated) < n
    assert kronecker_rows and max(kronecker_rows) < n
    assert cell_rows and max(cell_rows) < n
    assert all(rows < n for rows in scanned_rows)
    kinds = {group.name: type(gm) for group, gm in zip(built._groups, built._dm.group_matrices)}
    assert {kinds[name] for name in ("a", "b", "c", "a:b", "c:b:bilinear", "c:b:wiggly")} == {
        SupportCompressedSSPGroupMatrix
    }
    assert kinds["a:g[p]"] is SupportCompressedSplineCategoricalGroupMatrix


def _built_groups(model, frame, y, weight, offset, *, rows=False):
    """The design's group matrices, built as shipped or (``rows``) on every row."""
    from superglm._group_matrix import _group_matrix_support

    built = model()
    if rows:
        original = _group_matrix_support.distinct_values
        _group_matrix_support.distinct_values = lambda x: None
    try:
        built._build_design_matrix(frame, y, weight, offset)
    finally:
        if rows:
            _group_matrix_support.distinct_values = original
    return built._dm.group_matrices


def _spied(monkeypatch, module, name):
    """Record each call's first argument and result while ``module.name`` runs."""
    calls = []
    original = getattr(module, name)

    def recorded(first, *args, **kwargs):
        result = original(first, *args, **kwargs)
        calls.append((first, result))
        return result

    monkeypatch.setattr(module, name, recorded)
    return calls


def test_distinct_values_gates_on_the_share_of_rows_that_are_distinct():
    from superglm._group_matrix._group_matrix_support import distinct_values

    gen = np.random.default_rng(3)
    n = 20_000
    # 3,000 values (15% of the rows): an even 4,096-row sample of them is mostly distinct.
    x = gen.permutation(np.arange(n) % 3_000) * 0.25
    values, index = distinct_values(x)
    assert values.size == 3_000
    assert values[index].tobytes() == x.tobytes()
    # Exactly half the rows distinct still groups; one more value does not.
    assert distinct_values(gen.permutation(np.arange(n) % (n // 2)) * 1.0) is not None
    assert distinct_values(gen.permutation(np.arange(n) % (n // 2 + 1)) * 1.0) is None


def test_distinct_values_declines_values_it_cannot_group_bit_for_bit():
    from superglm._group_matrix._group_matrix_support import distinct_values

    x = np.repeat([0.0, 1.0, 2.0], 4)
    negative = np.where(x == 0.0, -0.0, x)
    values, index = distinct_values(negative)
    assert values[index].tobytes() == negative.tobytes()  # one sign of zero groups
    mixed = negative.copy()
    mixed[0] = 0.0
    assert distinct_values(mixed) is None  # -0.0 == 0.0 would merge them
    with_nan = x.copy()
    with_nan[[1, 2]] = np.nan
    assert distinct_values(with_nan) is None


def test_gather_counts_in_int64_once_int32_cannot_hold_the_entries():
    from superglm._group_matrix._group_matrix_support import gather_index_dtype, gather_rows

    # SciPy counts a gather's entries in its source's index dtype.
    rows_per_int32 = np.iinfo(np.int32).max // 4
    assert gather_index_dtype(rows_per_int32, 4) is np.int32
    assert gather_index_dtype(rows_per_int32 + 1, 4) is np.int64
    # Widened, the gather is the same matrix, its indices sized to its entries.
    source = sp.csr_matrix(np.random.default_rng(1).normal(size=(5, 4)) * (np.arange(4) < 3))
    index = np.random.default_rng(2).integers(0, 5, 40)
    widened = source.copy()
    widened.indptr, widened.indices = (a.astype(np.int64) for a in (source.indptr, source.indices))
    for gathered in (gather_rows(source, index), widened[index]):
        _assert_same_state(gathered, source[index], "gathered")


def test_rows_repeat_compares_every_block():
    from superglm.features.interaction import _rows_repeat

    index = np.arange(10) % 3
    basis = np.random.default_rng(4).normal(size=(3, 2))[index]
    assert _rows_repeat(basis, index, block_rows=3)
    basis[-1, 1] = np.nextafter(basis[-1, 1], np.inf)  # the last block's last row
    assert not _rows_repeat(basis, index, block_rows=3)
    assert not _rows_repeat(basis, index)


def test_a_margin_row_that_differs_within_its_value_takes_the_product_over_every_row(
    monkeypatch,
):
    from superglm.features import interaction

    frame, y, weight, offset, model = _distinct_build_case()
    _force_margin_rows_to_repeat(monkeypatch)
    prepare = interaction.TensorInteraction._prepare_centered_marginals

    def nudged(self, *args, **kwargs):
        B1, *rest = prepare(self, *args, **kwargs)
        # The last row is not the first of its value: only a row-by-row check sees it.
        B1[-1, 0] = np.nextafter(B1[-1, 0], np.inf)
        return (B1, *rest)

    monkeypatch.setattr(interaction.TensorInteraction, "_prepare_centered_marginals", nudged)
    products = _spied(monkeypatch, interaction, "_row_kron")
    groups = _built_groups(model, frame, y, weight, offset)

    assert len(frame) in [first.shape[0] for first, _ in products]
    _assert_same_state(groups, _built_groups(model, frame, y, weight, offset, rows=True), "groups")


def test_a_cell_hash_collision_falls_back_to_the_scan_of_every_row(monkeypatch):
    from superglm._group_matrix import _group_matrix_support

    frame, y, weight, offset, model = _distinct_build_case()
    _force_margin_rows_to_repeat(monkeypatch)
    # Every row hashes alike, so every grouping of more than one row collides.
    monkeypatch.setattr(
        _group_matrix_support,
        "_row_hash_multipliers",
        lambda p_b: np.zeros(max(p_b, 1), dtype=np.uint64),
    )
    cells = _spied(monkeypatch, _group_matrix_support, "detect_cell_support")
    scans = _spied(monkeypatch, _group_matrix_support, "detect_row_support")
    groups = _built_groups(model, frame, y, weight, offset)

    assert cells and all(result is None for _, result in cells)
    assert len(frame) in [first.shape[0] for first, _ in scans]
    _assert_same_state(groups, _built_groups(model, frame, y, weight, offset, rows=True), "groups")


def test_a_support_its_gates_decline_on_the_cells_is_not_scanned_again(monkeypatch):
    from superglm._group_matrix import _group_matrix_support
    from superglm.features import interaction

    frame, y, weight, offset, model = _distinct_build_case()
    _force_margin_rows_to_repeat(monkeypatch)
    monkeypatch.setattr(_group_matrix_support, "DEFAULT_MIN_SPEEDUP", np.inf)
    cells = _spied(monkeypatch, _group_matrix_support, "detect_cell_support")
    scans = _spied(monkeypatch, _group_matrix_support, "detect_row_support")
    tensors = _spied(monkeypatch, interaction, "_tensor_cell_support")
    groups = _built_groups(model, frame, y, weight, offset)

    assert cells and {result for _, result in cells} == {_group_matrix_support.DECLINED}
    assert [result for _, result in tensors] == [_group_matrix_support.DECLINED] * 2
    assert scans == []
    _assert_same_state(groups, _built_groups(model, frame, y, weight, offset, rows=True), "groups")


def test_tensor_build_returns_its_product_over_every_row(monkeypatch):
    from superglm import Spline
    from superglm._group_matrix import _group_matrix_support
    from superglm.features.interaction import TensorInteraction

    gen = np.random.default_rng(12)
    n = 3_000  # above the support gates' row floor, with cells that repeat
    x1, x2 = gen.integers(0, 30, n).astype(float), gen.integers(0, 20, n).astype(float)

    def build():
        specs = {"a": Spline(kind="ps", n_knots=5), "b": Spline(kind="cr", n_knots=4)}
        specs["a"].build(x1)
        specs["b"].build(x2)
        return TensorInteraction("a", "b").build(x1, x2, specs)

    info = build()
    with monkeypatch.context() as patch:
        patch.setattr(_group_matrix_support, "distinct_values", lambda x: None)
        rows = build()
    assert sp.issparse(info.columns) and info.row_support is None
    _assert_same_state(info.columns, rows.columns, "columns")


def test_a_spline_subclass_that_rescales_its_basis_in_place_is_fitted_on_it():
    import pandas as pd

    from superglm import PSpline, SuperGLM
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    class Rescaled(PSpline):
        def build(self, x, sample_weight=None):
            info = super().build(x, sample_weight)
            info.columns.data *= 2.0
            self.built = info.columns
            return info

    x = np.tile(np.linspace(0.0, 1.0, 20), 200)
    model = SuperGLM(
        family="gaussian", selection_penalty=0, discrete=False, features={"x": Rescaled(n_knots=5)}
    )
    model._build_design_matrix(pd.DataFrame({"x": x}), 2.0 + np.sin(4.0 * x), np.ones(x.size), None)

    (group,) = model._dm.group_matrices
    assert type(group) is SupportCompressedSSPGroupMatrix
    _assert_same_state(group.B_unique[group.bin_idx], model._specs["x"].built.toarray(), "basis")


def test_a_spline_subclass_that_replaces_its_basis_with_a_dense_one_keeps_it():
    """A ``build()`` that returns its basis dense keeps that basis and its penalty.

    Only a sparse block carries a penalty, so the builder holds the dense
    columns sparse, as they are, and finds their repeated rows. The
    override returns the stock spline's basis and penalty, so its fit,
    binned or not, is the stock fit in another storage form, agreeing to
    the solve's rounding, which 1e-10 bounds on these values near 2; a
    dropped penalty would leave it unpenalised.
    """
    import dataclasses

    import pandas as pd
    import pytest

    from superglm import PSpline, SuperGLM
    from superglm._group_matrix._group_matrix_discretized import (
        SupportCompressedSSPGroupMatrix,
    )

    class Densified(PSpline):
        def build(self, x, sample_weight=None):
            info = super().build(x, sample_weight)
            self.built = info.columns.toarray()
            return dataclasses.replace(info, columns=self.built)

    x = np.tile(np.linspace(0.0, 1.0, 20), 200)
    frame, y = pd.DataFrame({"x": x}), 2.0 + np.sin(4.0 * x)

    def fitted(spline, discrete):
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0,
            spline_penalty=100.0,
            discrete=discrete,
            features={"x": spline},
        )
        model.fit(frame, y)
        return model

    stock = fitted(PSpline(n_knots=5), False)
    for discrete in (False, True):
        if discrete:
            # A subclass is fitted on its rows, not binned.
            with pytest.warns(UserWarning, match="Term 'x' is fitted on its rows"):
                model = fitted(Densified(n_knots=5), discrete)
        else:
            model = fitted(Densified(n_knots=5), discrete)
        (group,) = model._dm.group_matrices
        assert type(group) is SupportCompressedSSPGroupMatrix
        _assert_same_state(group.B_unique[group.bin_idx], model._specs["x"].built, "basis")
        assert model.result.effective_df == pytest.approx(stock.result.effective_df, rel=1e-10)
        np.testing.assert_allclose(model.predict(frame), stock.predict(frame), rtol=0, atol=1e-10)
