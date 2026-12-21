from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

from superglm._group_matrix._group_matrix_execution import GroupSpan, MatrixExecutionPlan
from superglm.group_matrix import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    DesignMatrix,
    DiscretizedSSPGroupMatrix,
    DiscretizedTensorGroupMatrix,
    SparseGroupMatrix,
    SparseSSPGroupMatrix,
    _LazyRawSplineTabmatPlan,
    _LazyTabmatSplit,
)
from tests import _block_gram as block_gram


def _mixed_groups(seed: int = 170):
    rng = np.random.default_rng(seed)
    n = 720
    dense = DenseGroupMatrix(rng.normal(size=(n, 2)))

    sparse_values = rng.normal(size=(n, 3))
    sparse_values[rng.random(size=sparse_values.shape) < 0.9] = 0.0
    sparse = SparseGroupMatrix(sp.csr_matrix(sparse_values))

    codes = np.resize(np.arange(120, dtype=np.intp), n)
    rng.shuffle(codes)
    codes[::37] = -1
    categorical = CategoricalGroupMatrix(codes, n_levels=120)

    n_bins = 32
    bin_idx = rng.integers(0, n_bins, size=n, dtype=np.intp)
    bin_idx[:n_bins] = np.arange(n_bins)
    discrete = DiscretizedSSPGroupMatrix(
        rng.normal(size=(n_bins, 4)),
        rng.normal(size=(4, 3)),
        bin_idx,
    )

    n_bins1, n_bins2 = 8, 6
    B1 = rng.normal(size=(n_bins1, 2))
    B2 = rng.normal(size=(n_bins2, 2))
    idx1 = rng.integers(0, n_bins1, size=n, dtype=np.intp)
    idx2 = rng.integers(0, n_bins2, size=n, dtype=np.intp)
    pair_idx = idx1 * n_bins2 + idx2
    B_joint = np.einsum("ia,jb->ijab", B1, B2).reshape(n_bins1 * n_bins2, 4)
    tensor = DiscretizedTensorGroupMatrix(
        B1,
        B2,
        idx1,
        idx2,
        B_joint,
        np.eye(4),
        pair_idx,
        tensor_id=1,
    )
    groups = [dense, sparse, categorical, discrete, tensor]
    X = np.column_stack([group.toarray() for group in groups])
    return rng, groups, X


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("signed", [False, True])
def test_mixed_execution_plan_moments_match_dense_without_materializing_compressed_rows(
    signed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins that grouped execution-plan moments match dense products without calling toarray on compressed blocks."""
    rng, groups, X = _mixed_groups()
    W = rng.normal(size=X.shape[0]) if signed else rng.uniform(0.0, 2.0, size=X.shape[0])
    W[::41] = 0.0
    rhs = (rng.normal(size=X.shape[0]), rng.normal(size=X.shape[0]))
    plan = MatrixExecutionPlan(groups, n=X.shape[0])

    monkeypatch.setattr(
        DiscretizedSSPGroupMatrix,
        "toarray",
        lambda _self: pytest.fail("the execution plan must keep compressed rows compressed"),
    )
    moments = plan.moments(W, rhs=rhs, include_xtw=True, signed=signed)

    np.testing.assert_allclose(moments.gram, X.T @ (W[:, None] * X), rtol=2e-12, atol=2e-10)
    assert moments.xtw is not None
    np.testing.assert_allclose(moments.xtw, X.T @ W, rtol=2e-12, atol=2e-11)
    assert len(moments.xt_rhs) == 2
    for actual, vector in zip(moments.xt_rhs, rhs, strict=True):
        np.testing.assert_allclose(actual, X.T @ vector, rtol=2e-12, atol=2e-11)


@pytest.mark.pins_behaviour
def test_execution_plan_fuses_compressed_gram_and_transpose_products(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins that MatrixExecutionPlan dispatches compressed blocks through fused gram_rmatvec."""
    rng, groups, _X = _mixed_groups(seed=174)
    discrete = groups[3]
    X = discrete.toarray()
    W = rng.uniform(0.0, 2.0, size=X.shape[0])
    rhs = rng.normal(size=X.shape[0])

    monkeypatch.setattr(
        DiscretizedSSPGroupMatrix,
        "gram",
        lambda _self, _W: pytest.fail("plan should use fused gram_rmatvec"),
    )
    monkeypatch.setattr(
        DiscretizedSSPGroupMatrix,
        "rmatvec",
        lambda _self, _v: pytest.fail("plan should use fused gram_rmatvec"),
    )
    moments = MatrixExecutionPlan([discrete], n=X.shape[0]).moments(
        W,
        rhs=(rhs,),
        include_xtw=True,
    )

    np.testing.assert_allclose(moments.gram, X.T @ (W[:, None] * X), atol=2e-10)
    np.testing.assert_allclose(moments.xtw, X.T @ W, atol=2e-11)
    np.testing.assert_allclose(moments.xt_rhs[0], X.T @ rhs, atol=2e-11)


@pytest.mark.pins_behaviour
def test_execution_plan_never_materializes_sparse_support_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins that SparseSSPGroupMatrix blocks remain factored during MatrixExecutionPlan.moments."""
    rng = np.random.default_rng(175)
    n = 720
    B = sp.random(n, 6, density=0.2, format="csr", random_state=rng)
    support = SparseSSPGroupMatrix(B, rng.normal(size=(6, 3)))
    codes = np.resize(np.arange(120, dtype=np.intp), n)
    rng.shuffle(codes)
    categorical = CategoricalGroupMatrix(codes, n_levels=120)
    X = np.column_stack((support.toarray(), categorical.toarray()))
    W = rng.uniform(0.0, 2.0, size=n)
    rhs = rng.normal(size=n)

    monkeypatch.setattr(
        SparseSSPGroupMatrix,
        "toarray",
        lambda _self: pytest.fail("support-space rows must remain factored"),
    )
    moments = MatrixExecutionPlan([support, categorical], n=n).moments(
        W, rhs=(rhs,), include_xtw=True
    )

    np.testing.assert_allclose(moments.gram, X.T @ (W[:, None] * X), atol=2e-10)
    np.testing.assert_allclose(moments.xtw, X.T @ W, atol=2e-11)
    np.testing.assert_allclose(moments.xt_rhs[0], X.T @ rhs, atol=2e-11)


@pytest.mark.pins_behaviour
def test_design_matrix_caches_one_immutable_execution_plan() -> None:
    """Pins DesignMatrix.execution_plan caching and layout immutability."""
    _rng, groups, X = _mixed_groups(seed=172)
    dm = DesignMatrix(groups, n=X.shape[0], p=X.shape[1])

    first = dm.execution_plan
    second = dm.execution_plan

    assert first is second
    assert first.shape == dm.shape
    assert first.group_spans == tuple(first.group_spans)
    with pytest.raises(TypeError):
        dm.group_matrices[0] = DenseGroupMatrix(np.zeros_like(groups[0].toarray()))
    with pytest.raises(AttributeError):
        first.shape = (0, 0)
    with pytest.raises(AttributeError):
        first.group_matrices = ()


def test_design_matrix_pickle_round_trip_rebuilds_execution_plan_without_tabmat_state() -> None:
    rng = np.random.default_rng(185)
    n = 80
    groups = [
        DenseGroupMatrix(rng.normal(size=(n, 2))),
        CategoricalGroupMatrix(np.resize(np.arange(7), n), n_levels=7),
    ]
    X = np.column_stack([group.toarray() for group in groups])
    dm = DesignMatrix(groups, n=X.shape[0], p=X.shape[1])
    original_plan = dm.execution_plan

    restored = pickle.loads(pickle.dumps(dm, protocol=pickle.HIGHEST_PROTOCOL))

    assert restored._execution_plan is None
    assert isinstance(restored.group_matrices, tuple)
    assert "_tabmat_holder" not in restored.__dict__
    assert "_raw_spline_tabmat_holder" not in restored.__dict__
    rebuilt_plan = restored.execution_plan
    assert rebuilt_plan is not original_plan
    assert rebuilt_plan.shape == dm.shape
    np.testing.assert_allclose(restored.toarray(), X)


def test_design_matrix_restores_legacy_tabmat_pickle_state() -> None:
    """Pre-0.46 DesignMatrix pickles carrying legacy tabmat holders unpickle cleanly and drop them."""
    rng = np.random.default_rng(186)
    n = 50
    groups = [
        DenseGroupMatrix(rng.normal(size=(n, 2))),
        CategoricalGroupMatrix(np.resize(np.arange(7), n), n_levels=7),
    ]
    holder = _LazyTabmatSplit.__new__(_LazyTabmatSplit)
    holder.group_matrices = tuple(groups)
    holder.split = None
    holder.built = False
    raw_holder = _LazyRawSplineTabmatPlan.__new__(_LazyRawSplineTabmatPlan)
    raw_holder.group_matrices = tuple(groups)
    raw_holder.n = n
    raw_holder.plan = None
    raw_holder.built = False

    legacy = DesignMatrix.__new__(DesignMatrix)
    legacy.__dict__.update(
        {
            "group_matrices": list(groups),
            "n": n,
            "p": 9,
            "shape": (n, 9),
            "_tabmat_split": None,
            "_tabmat_built": False,
            "_tabmat_holder": holder,
            "_raw_spline_tabmat_holder": raw_holder,
            "_tabmat_centering_candidate": None,
            "_tabmat_vector_candidate": False,
            "_mixed_bin_space_centering_plan": None,
            "_mixed_bin_space_centering_plan_attempted": False,
            "_execution_plan": None,
            "_centered_pattern_plan": None,
            "_centered_solver_supports": None,
        }
    )

    restored = pickle.loads(pickle.dumps(legacy, protocol=pickle.HIGHEST_PROTOCOL))

    assert isinstance(restored.group_matrices, tuple)
    for dropped in (
        "_tabmat_split",
        "_tabmat_built",
        "_tabmat_holder",
        "_raw_spline_tabmat_holder",
        "_tabmat_centering_candidate",
        "_tabmat_vector_candidate",
        "_mixed_bin_space_centering_plan",
        "_mixed_bin_space_centering_plan_attempted",
    ):
        assert dropped not in restored.__dict__
    assert restored.execution_plan.shape == restored.shape
    np.testing.assert_allclose(restored.toarray(), np.column_stack([g.toarray() for g in groups]))

    # Hardening: legacy compatibility shells also absorb unknown dict/slot state.
    holder.__setstate__({"unknown_legacy_attr": 123})
    raw_holder.__setstate__((None, {"unknown_slot": 456}))


def test_weighted_moments_handles_zero_width_group_beside_large_categorical() -> None:
    """Zero-width groups produce empty cross-blocks instead of failing on stack()."""
    rng = np.random.default_rng(20261220)
    for n in (200, 50_000):
        dense = DenseGroupMatrix(rng.normal(size=(n, 3)))
        cat = CategoricalGroupMatrix(np.resize(np.arange(120, dtype=np.int32), n), n_levels=120)
        empty = DenseGroupMatrix(np.empty((n, 0), dtype=np.float64))
        dm = DesignMatrix([dense, cat, empty], n=n, p=123)
        W = rng.uniform(0.2, 2.0, size=n)
        v = rng.normal(size=n)

        for signed in (False, True):
            weights = W if not signed else rng.normal(size=n)
            moments = dm.execution_plan.moments(weights, rhs=(v,), include_xtw=True, signed=signed)
            expected = DesignMatrix([dense, cat], n=n, p=123).execution_plan.moments(
                weights, rhs=(v,), include_xtw=True, signed=signed
            )
            np.testing.assert_allclose(moments.gram, expected.gram, rtol=1e-12, atol=1e-12)
            assert moments.xtw is not None and expected.xtw is not None
            np.testing.assert_allclose(moments.xtw, expected.xtw, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                moments.xt_rhs[0], expected.xt_rhs[0], rtol=1e-12, atol=1e-12
            )


def test_v045_built_split_fixture_migrates_without_tabmat_via_documented_unpickler() -> None:
    """Genuine v0.45.0 built-split fixture migrates cleanly without tabmat using the guide's Unpickler."""
    import lzma
    import pickletools
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "tests" / "fixtures" / "saved_v0_45_0" / "tabmat_built_split.pkl.xz"
    raw = lzma.open(fixture, "rb").read()
    refs = {arg for _, arg, _ in pickletools.genops(raw) if isinstance(arg, str)}
    assert "tabmat.split_matrix" in refs

    script = (
        "import io, lzma, pathlib, pickle, re, sys\n"
        "class _BlockTabmat:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'tabmat' or fullname.startswith('tabmat.'):\n"
        "            raise ModuleNotFoundError(\"No module named 'tabmat'\")\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockTabmat())\n"
        "import numpy as np\n"
        "fixture = pathlib.Path('tests/fixtures/saved_v0_45_0/tabmat_built_split.pkl.xz')\n"
        "raw = lzma.open(fixture, 'rb').read()\n"
        "try:\n"
        "    pickle.loads(raw)\n"
        "except ModuleNotFoundError as exc:\n"
        "    assert 'tabmat' in str(exc)\n"
        "else:\n"
        "    raise AssertionError('plain pickle.loads should fail on a built split without tabmat')\n"
        "doc = pathlib.Path('docs/development/migrations/tabmat-removal.md').read_text(encoding='utf-8')\n"
        "blocks = re.findall(r'```python\\n(.*?)```', doc, flags=re.S)\n"
        "unpickler_block = next(b for b in blocks if '_Pre046Unpickler' in b)\n"
        "class_defs = unpickler_block.split('with Path(')[0]\n"
        "ns = {}\n"
        "exec(class_defs, ns)\n"
        "record = ns['_Pre046Unpickler'](io.BytesIO(raw)).load()\n"
        "assert record['version'] == '0.45.0'\n"
        "model = record['model']\n"
        "assert '_tabmat_holder' not in model._dm.__dict__\n"
        "assert not any(isinstance(v, ns['_RetiredTabmatPlaceholder']) for v in model._dm.__dict__.values())\n"
        "np.testing.assert_allclose(model.predict(record['quotes']), record['prediction'], rtol=1e-12, atol=1e-12)\n"
        "migrated = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)\n"
        "reloaded = pickle.loads(migrated)\n"
        "np.testing.assert_allclose(reloaded.predict(record['quotes']), record['prediction'], rtol=1e-12, atol=1e-12)\n"
        "assert 'tabmat' not in sys.modules\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout


def test_v045_built_split_fixture_loads_and_cleans_when_tabmat_installed() -> None:
    """When tabmat is installed, plain pickle.load strips the retired split so re-saving needs no tabmat."""
    import importlib.util
    import lzma
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("tabmat") is None:
        pytest.skip("tabmat not installed in this environment")

    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "tests" / "fixtures" / "saved_v0_45_0" / "tabmat_built_split.pkl.xz"
    with lzma.open(fixture, "rb") as handle:
        record = pickle.load(handle)

    assert record["version"] == "0.45.0"
    model = record["model"]
    assert "_tabmat_holder" not in model._dm.__dict__
    np.testing.assert_allclose(
        model.predict(record["quotes"]), record["prediction"], rtol=1e-12, atol=1e-12
    )

    payload = pickle.dumps(
        (model, record["quotes"], record["prediction"]),
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    script = (
        "import pickle, sys\n"
        "class _BlockTabmat:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'tabmat' or fullname.startswith('tabmat.'):\n"
        "            raise ModuleNotFoundError(\"No module named 'tabmat'\")\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockTabmat())\n"
        "import numpy as np\n"
        "model, quotes, expected = pickle.loads(sys.stdin.buffer.read())\n"
        "assert '_tabmat_holder' not in model._dm.__dict__\n"
        "np.testing.assert_allclose(model.predict(quotes), expected, rtol=1e-12, atol=1e-12)\n"
        "assert 'tabmat' not in sys.modules\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        input=payload,
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, (completed.stderr + completed.stdout).decode(
        "utf-8", "replace"
    )


@pytest.mark.pins_behaviour
def test_design_matrix_constructor_rejects_declared_width_mismatch() -> None:
    """Pins DesignMatrix shape validation when declared p disagrees with grouped width."""
    _rng, groups, X = _mixed_groups(seed=173)

    with pytest.raises(ValueError, match="declared design shape"):
        DesignMatrix(groups, n=X.shape[0], p=X.shape[1] + 1)


@pytest.mark.pins_behaviour
def test_design_matrix_constructor_rejects_declared_row_mismatch() -> None:
    """Pins DesignMatrix shape validation when declared n disagrees with grouped rows."""
    _rng, groups, X = _mixed_groups(seed=174)

    with pytest.raises(ValueError, match="declared design shape"):
        DesignMatrix(groups, n=X.shape[0] + 1, p=X.shape[1])


@pytest.mark.pins_behaviour
def test_execution_plan_keeps_validation_and_span_contracts() -> None:
    """Pins MatrixExecutionPlan input domain validation and span checks."""
    rng = np.random.default_rng(180)
    n = 30
    group = DenseGroupMatrix(rng.normal(size=(n, 2)))
    spans = [SimpleNamespace(start=0, end=2)]
    W = rng.uniform(0.1, 2.0, size=n)
    Wz = rng.normal(size=n)

    with pytest.raises(ValueError, match="row count"):
        block_gram._block_xtwx([group], spans, W[:-1])
    with pytest.raises(ValueError, match="row count"):
        block_gram._block_xtwx_rhs([group], spans, W, Wz[:-1])

    nonfinite = W.copy()
    nonfinite[0] = np.inf
    with pytest.raises(ValueError, match="must be finite"):
        block_gram._block_xtwx([group], spans, nonfinite)
    with pytest.raises(ValueError, match="must be finite"):
        block_gram._block_xtwx_signed([group], spans, nonfinite)

    negative = W.copy()
    negative[1] = -0.5
    with pytest.raises(ValueError, match="negative weights"):
        block_gram._block_xtwx([group], spans, negative)
    np.testing.assert_allclose(
        block_gram._block_xtwx_signed([group], spans, negative),
        group.toarray().T @ (negative[:, None] * group.toarray()),
    )

    nonfinite_rhs = Wz.copy()
    nonfinite_rhs[2] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        block_gram._block_xtwx_rhs([group], spans, W, nonfinite_rhs)

    wrong_spans = [SimpleNamespace(start=1, end=3)]
    with pytest.raises(ValueError, match="group slices must be contiguous"):
        block_gram._block_xtwx([group], wrong_spans, W)


@pytest.mark.pins_behaviour
def test_execution_plan_public_moments_reject_invalid_vectors() -> None:
    """Pins MatrixExecutionPlan.moments finiteness and sign validation."""
    rng, groups, _X = _mixed_groups(seed=178)
    n = groups[0].shape[0]
    plan = MatrixExecutionPlan(groups, n=n)
    nonfinite = rng.uniform(0.0, 2.0, size=n)
    nonfinite[3] = np.nan
    negative = rng.uniform(0.0, 2.0, size=n)
    negative[4] = -1.0

    with pytest.raises(ValueError, match="must be finite"):
        plan.moments(nonfinite)
    with pytest.raises(ValueError, match="negative weights"):
        plan.moments(negative)


@pytest.mark.pins_behaviour
def test_prevalidated_signed_compressed_moments_use_gram_only_assembly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins that prevalidated signed Gram-only requests bypass general moment dispatch."""
    rng, groups, _X = _mixed_groups(seed=184)
    compressed_groups = [groups[0], groups[3], groups[4]]
    plan = MatrixExecutionPlan(compressed_groups, n=compressed_groups[0].shape[0])
    W = rng.normal(size=plan.n)
    expected = np.full((plan.p, plan.p), 7.0)
    calls: list[tuple[np.ndarray, object]] = []

    def gram_only(self, weights, *, profile):
        calls.append((weights, profile))
        return expected

    monkeypatch.setattr(
        MatrixExecutionPlan,
        "_compressed_signed_gram",
        gram_only,
        raising=False,
    )
    monkeypatch.setattr(
        MatrixExecutionPlan,
        "_moments_impl",
        lambda *_args, **_kwargs: pytest.fail(
            "prevalidated signed Gram must bypass general moment dispatch"
        ),
    )

    moments = plan._moments_prevalidated(W, signed=True)

    assert calls == [(W, None)]
    assert moments.gram is expected
    assert moments.xtw is None
    assert moments.xt_rhs == ()


@pytest.mark.pins_behaviour
def test_prevalidated_signed_compressed_fast_path_matches_dense_and_profiles_once() -> None:
    """Pins signed compressed Gram accuracy and profile counters."""
    rng, groups, _X = _mixed_groups(seed=187)
    compressed_groups = [groups[0], groups[3]]
    X = np.column_stack([group.toarray() for group in compressed_groups])
    plan = MatrixExecutionPlan(compressed_groups, n=X.shape[0])
    W = rng.normal(size=plan.n)
    profile: dict[str, float | int] = {}

    moments = plan._moments_prevalidated(W, signed=True, profile=profile)

    np.testing.assert_allclose(moments.gram, X.T @ (W[:, None] * X), rtol=2e-12, atol=2e-10)
    assert moments.xtw is None
    assert moments.xt_rhs == ()
    assert profile["block_calls"] == 1
    assert profile["block_solver_support_builds"] == 1
    assert profile["block_solver_support_reuses"] == 1
    assert set(profile) == {
        "block_calls",
        "block_diag_discrete_ssp_s",
        "block_diag_other_s",
        "block_cross_disc_other_s",
        "block_solver_support_builds",
        "block_solver_support_reuses",
    }
    for key in set(profile) - {"block_calls"}:
        assert profile[key] > 0.0


@pytest.mark.pins_behaviour
def test_public_signed_compressed_moments_validate_before_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins that public moments(signed=True) validate weights before calling _compressed_signed_gram."""
    rng, groups, _X = _mixed_groups(seed=188)
    compressed_groups = [groups[0], groups[3]]
    plan = MatrixExecutionPlan(compressed_groups, n=compressed_groups[0].shape[0])
    W = rng.normal(size=plan.n)
    W[3] = np.nan

    monkeypatch.setattr(
        MatrixExecutionPlan,
        "_compressed_signed_gram",
        lambda *_args, **_kwargs: pytest.fail("public moments must validate before assembly"),
    )

    with pytest.raises(ValueError, match="must be finite"):
        plan.moments(W, signed=True)


@pytest.mark.pins_behaviour
def test_compressed_signed_gram_reuses_planned_column_slices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins that _compressed_signed_gram reads cached column slices instead of recomputing GroupSpan.columns."""
    rng, groups, _X = _mixed_groups(seed=185)
    compressed_groups = [groups[0], groups[3], groups[4]]
    plan = MatrixExecutionPlan(compressed_groups, n=compressed_groups[0].shape[0])
    W = rng.normal(size=plan.n)

    monkeypatch.setattr(
        GroupSpan,
        "columns",
        property(lambda _self: pytest.fail("signed Gram must reuse planned slices")),
    )

    gram = plan._compressed_signed_gram(W, profile=None)

    assert gram.shape == (plan.p, plan.p)
