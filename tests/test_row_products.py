"""A grouped design's products on the fit's threads: the serial bits, live codes, one crew a fit.

``_row_products`` and ``DesignMatrix.rmatvec`` share a long design's rows and groups among
threads. Each test shortens "long" to a few hundred rows, and checks that several threads did
the work before it reads the numbers.
"""

from __future__ import annotations

import functools
import subprocess
import sys
import threading
import tracemalloc

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from superglm import Categorical, Numeric, Spline, SuperGLM, Tweedie, _parallel
from superglm._group_matrix import _group_matrix_centered as centered
from superglm._group_matrix import _group_matrix_kernels as kernels
from superglm._group_matrix import _row_products as products
from superglm._group_matrix._level_partition import certify_level_partitions
from superglm._parallel import fit_pool, parallel_config
from superglm.dm_builder import rebuild_design_matrix_with_lambdas
from superglm.group_matrix import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    DesignMatrix,
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
    DiscretizedTensorGroupMatrix,
    RandomEffectGroupMatrix,
    SparseSSPGroupMatrix,
    SupportCompressedSplineCategoricalGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)
from superglm.solvers.centered_system import _bounded_transpose_products
from superglm.solvers.mode_score import centred_matvec

N = 403  # twenty-five blocks of 16 rows and a ragged one


@pytest.fixture(autouse=True)
def _short_rows(monkeypatch):
    """Share out anything above 32 rows, in blocks of 16."""
    monkeypatch.setattr(_parallel, "ROW_BLOCK", 32)
    monkeypatch.setattr(products, "ROW_BLOCK", 32)
    monkeypatch.setattr(products, "DENSE_ROWS", 8)


def _tensor(rng, bins1: int, bins2: int, widths: tuple[int, int]) -> DiscretizedTensorGroupMatrix:
    B1, B2 = rng.normal(size=(bins1, widths[0])), rng.normal(size=(bins2, widths[1]))
    idx1, idx2 = rng.integers(0, bins1, N), rng.integers(0, bins2, N)
    cells, pair = np.unique(idx1 * bins2 + idx2, return_inverse=True)
    joint = (B1[cells // bins2, :, None] * B2[cells % bins2, None, :]).reshape(len(cells), -1)
    R_inv = rng.normal(size=(joint.shape[1], joint.shape[1]))
    return DiscretizedTensorGroupMatrix(B1, B2, idx1, idx2, joint, R_inv, pair.astype(np.intp), 1)


def _by_level(rng, storage, name: str) -> list:
    """One spline per level of a three-level factor, whose third level has its own rows only."""
    level, bins, B = rng.integers(0, 3, N), rng.integers(0, 6, N), rng.normal(size=(6, 4))
    groups = [
        storage(B, rng.normal(size=(4, 3)), bins, np.flatnonzero(level == at)) for at in range(3)
    ]
    for at, group in enumerate(groups):
        group.spline_cat_feature, group.spline_cat_level = name, str(at)
    certify_level_partitions(groups, N)
    return groups


class _Doubled(CategoricalGroupMatrix):
    """A user's storage with a product of its own."""

    def matvec(self, v):
        return 2.0 * super().matvec(v)


def _design(seed: int = 20261221) -> DesignMatrix:
    """Every storage whose rows are added a block at a time, among some that form their own."""
    rng = np.random.default_rng(seed)
    basis = sp.random(N, 6, density=0.4, random_state=3, format="csr")
    groups = [
        DiscretizedSSPGroupMatrix(
            rng.normal(size=(9, 5)), rng.normal(size=(5, 4)), rng.integers(0, 9, N)
        ),
        DenseGroupMatrix(rng.normal(1e3, 1.0, size=(N, 1))),
        CategoricalGroupMatrix(rng.integers(-1, 5, N), 5),
        SparseSSPGroupMatrix(basis, rng.normal(size=(6, 4))),
        *_by_level(rng, DiscretizedSplineCategoricalGroupMatrix, "binned"),
        _tensor(rng, 4, 3, (3, 2)),  # few observed pairs: read as one table
        _Doubled(rng.integers(-1, 3, N), 3),
        _tensor(rng, 20, 19, (3, 2)),  # many: factored
        DenseGroupMatrix(rng.normal(size=(N, 3))),
        SupportCompressedSSPGroupMatrix(
            rng.normal(size=(40, 5)), rng.normal(size=(5, 5)), rng.integers(0, 40, N)
        ),
        *_by_level(rng, SupportCompressedSplineCategoricalGroupMatrix, "lossless"),
        RandomEffectGroupMatrix(rng.integers(0, 7, N), 7),
    ]
    return DesignMatrix(groups, N, sum(group.shape[1] for group in groups))


def _slices(dm: DesignMatrix):
    stops = np.cumsum([group.shape[1] for group in dm.group_matrices])
    return [
        (g, slice(stop - g.shape[1], stop))
        for g, stop in zip(dm.group_matrices, stops, strict=True)
    ]


def _one_group_at_a_time(dm: DesignMatrix, beta, center):
    """``(X - 1 center') beta`` as each group's own product less its shift, added in design order."""
    total = np.zeros(dm.n)
    for group, columns in _slices(dm):
        part, centre = beta[columns], center[columns]
        if type(group) is DenseGroupMatrix:
            for lo in range(0, dm.n, products.DENSE_ROWS):
                rows = slice(lo, lo + products.DENSE_ROWS)
                total[rows] += (group.M[rows] - centre) @ part
        else:
            total += group.matvec(part) - float(centre @ part)
    return total


def _recorded_threads(monkeypatch, *targets) -> set[int]:
    """The threads that call any of ``(module, name)``, each held until a second one arrives."""
    seen: set[int] = set()
    lock = threading.Lock()
    together = threading.Barrier(2)

    def watch(module, name):
        original = getattr(module, name)

        def called(*args, **kwargs):
            ident = threading.get_ident()
            with lock:
                first_pair = ident not in seen and len(seen) < 2
                seen.add(ident)
            if first_pair:
                together.wait(timeout=30)
            return original(*args, **kwargs)

        called.signatures = getattr(original, "signatures", True)
        monkeypatch.setattr(module, name, called)

    for target in targets:
        watch(*target)
    return seen


def test_a_long_designs_product_is_its_groups_own_added_in_design_order(monkeypatch):
    """``centred_matvec`` and ``matvec`` give the unshared bits, with several threads adding rows."""
    dm, rng = _design(), np.random.default_rng(1)
    beta, center = rng.normal(size=dm.p), rng.normal(size=dm.p)
    expected = _one_group_at_a_time(dm, beta, center)
    own = [products.row_adder(g, beta[c], center[c]) is None for g, c in _slices(dm)]
    assert [type(g).__name__ for g, alone in zip(dm.group_matrices, own, strict=True) if alone] == [
        "SparseSSPGroupMatrix",
        "_Doubled",
        "DiscretizedTensorGroupMatrix",
    ]
    with parallel_config(n_jobs=1):
        np.testing.assert_array_equal(centred_matvec(dm, beta, center), expected)
    threads = _recorded_threads(monkeypatch, (products, "_add_levels"))
    with parallel_config(n_jobs=3), fit_pool():
        np.testing.assert_array_equal(centred_matvec(dm, beta, center), expected)
        uncentred = dm.matvec(beta)
    assert len(threads) >= 2
    np.testing.assert_array_equal(
        uncentred, np.sum([g.matvec(beta[c]) for g, c in _slices(dm)], axis=0)
    )
    # A reference that shares no code with the products: the design's literal rows.
    X = np.hstack([g.toarray() * (2.0 if type(g) is _Doubled else 1.0) for g in dm.group_matrices])
    bound = 2.0**-52 * (dm.p + 8) ** 2 * ((np.abs(X) + np.abs(center)) @ np.abs(beta))
    assert np.all(np.abs(expected - (X - center) @ beta) <= bound)


def test_a_long_designs_transpose_product_shares_its_groups(monkeypatch):
    """``rmatvec`` gives each group's own bits, with several threads summing."""
    dm, w = _design(), np.random.default_rng(2).normal(size=N)
    expected = np.concatenate([group.rmatvec(w) for group in dm.group_matrices])
    threads = _recorded_threads(monkeypatch, (kernels, "_level_sums"))
    with parallel_config(n_jobs=3), fit_pool():
        np.testing.assert_array_equal(dm.rmatvec(w), expected)
    assert len(threads) >= 2


def test_dense_columns_meet_the_other_groups_on_several_threads(monkeypatch):
    """``X' diag(W) rows`` of a dense split's bounded groups: the serial bits, and the literal rows'."""
    from superglm.solvers import centered_system

    rng = np.random.default_rng(3)
    dm = _design()
    dm = DesignMatrix(
        [g for g in dm.group_matrices if type(g) is not _Doubled],
        N,
        dm.p - 3,
    )
    rows, W = np.asfortranarray(rng.normal(size=(N, 4))), rng.uniform(0.1, 2.0, N)
    with parallel_config(n_jobs=1):
        expected = _bounded_transpose_products(dm, rows, W, {})
    threads = _recorded_threads(monkeypatch, (centered_system, "_weighted_bincount_2d"))
    with parallel_config(n_jobs=3), fit_pool():
        np.testing.assert_array_equal(_bounded_transpose_products(dm, rows, W, {}), expected)
    assert len(threads) >= 2
    X = dm.toarray()
    bound = 2.0**-52 * (N + 16) * (np.abs(X).T @ (W[:, None] * np.abs(rows)))
    assert np.all(np.abs(expected - X.T @ (W[:, None] * rows)) <= 8.0 * bound)


def test_a_rebuild_reads_its_groups_weights_on_several_threads(monkeypatch):
    """A design whitened again at new smoothing parameters is the serial one to the bit."""
    model, frame = _fitted_serial("tweedie")
    dm, weights = model._dm, np.random.default_rng(8).uniform(0.5, 2.0, len(frame))
    lambdas = {name: 3.0 * value + 0.1 for name, value in model._reml_lambdas.items()}

    def rebuilt(n_jobs):
        with parallel_config(n_jobs=n_jobs), fit_pool():
            return rebuild_design_matrix_with_lambdas(dm, model._groups, lambdas, weights)

    serial = rebuilt(1)
    threads = _recorded_threads(monkeypatch, (kernels, "_level_sums"))
    pooled = rebuilt(3)
    assert len(threads) >= 2
    changed = 0
    for old, one, many in zip(
        dm.group_matrices, serial.group_matrices, pooled.group_matrices, strict=True
    ):
        assert (one is old) == (many is old)
        if one is not old:
            changed += 1
            np.testing.assert_array_equal(many.R_inv, one.R_inv)
    assert changed >= 2


def _pooled_sections(monkeypatch, section) -> None:
    """Run each pooled section as ``section(pooled_for, fn, items, item_bytes, **options)``."""
    pooled_for = _parallel.pooled_for
    monkeypatch.setattr(
        _parallel, "pooled_for", lambda *args, **options: section(pooled_for, *args, **options)
    )


def test_a_section_waits_only_for_the_kernels_its_groups_run(monkeypatch):
    """Each storage's product, transpose and dense split name the kernels they call, and no other.

    A section's helpers start once every kernel it names is loaded, so one that no group of the
    design calls would leave every row to the caller, pass after pass.
    """
    from superglm.solvers import centered_system

    named: set[str] = set()
    called: set[str] = set()

    def watch(module, name):
        original = getattr(module, name)

        def recorded(*args):
            called.add(name)
            return original(*args)

        recorded.__name__, recorded.signatures = name, original.signatures
        monkeypatch.setattr(module, name, recorded)

    def section(pooled_for, fn, items, item_bytes, **options):
        named.update(kernel.__name__ for kernel in options.get("kernels", ()))
        return pooled_for(fn, items, item_bytes, **options)

    for module, name in (
        (products, "_add_levels"),
        (products, "_add_level_rows"),
        (products, "_add_centred_column"),
        (kernels, "_level_sums"),
        (centered_system, "_weighted_bincount_2d"),
    ):
        watch(module, name)
    _pooled_sections(monkeypatch, section)
    rng = np.random.default_rng(10)
    rows = np.asfortranarray(rng.normal(size=(N, 2)))
    met = set()
    for group in _design().group_matrices:
        dm = DesignMatrix([group, DenseGroupMatrix(rng.normal(size=(N, 2)))], N, group.shape[1] + 2)
        passes = {
            "product": lambda: centred_matvec(dm, np.ones(dm.p), np.ones(dm.p)),
            "transpose": lambda: dm.rmatvec(np.ones(N)),
            "split": lambda: _bounded_transpose_products(dm, rows, np.ones(N), {}),
        }
        if type(group) is _Doubled:
            del passes["split"]  # a user's storage sums there by its own ``rmatvec``
        for which, run in passes.items():
            named.clear()
            called.clear()
            with parallel_config(n_jobs=1):
                run()
            assert named == called, (type(group).__name__, which)
            met |= called
    assert len(met) == 5


_COLD_DENSE_PASSES = """
import threading
import numpy as np
from superglm import _parallel
from superglm._group_matrix import _row_products as products
from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
from superglm.solvers.mode_score import centred_matvec

_parallel.ROW_BLOCK = products.ROW_BLOCK = 32
pooled_for = _parallel.pooled_for

def held(fn, items, *args, kernels=(), **options):
    seen, both = set(), threading.Barrier(2, timeout=60)
    def item(value):
        ident = threading.get_ident()
        if ident not in seen and all(kernel.signatures for kernel in kernels):
            seen.add(ident)
            both.wait()  # neither thread can finish the section before the other joins it
        return fn(value)
    found = pooled_for(item, items, *args, kernels=kernels, **options)
    print(len(seen))
    return found

_parallel.pooled_for = held
rng = np.random.default_rng(0)
for width in (1, 3):
    groups = [DenseGroupMatrix(rng.normal(size=(403, width))) for _ in range(2)]
    dm = DesignMatrix(groups, 403, 2 * width)
    with _parallel.parallel_config(n_jobs=2), _parallel.fit_pool():
        centred_matvec(dm, np.ones(dm.p), np.ones(dm.p))
        dm.rmatvec(np.ones(403))
"""


def test_a_fresh_process_shares_a_dense_designs_first_passes():
    """Two threads work on each of a dense design's first products, in a process with no kernel loaded."""
    ran = subprocess.run(
        [sys.executable, "-c", _COLD_DENSE_PASSES],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.split() == ["2"] * 4


@pytest.mark.parametrize("case", ["factors", "tensor", "dense"])
def test_a_section_charges_what_one_of_its_tasks_holds(monkeypatch, case):
    """The bytes that decide a section's workers cover its largest task, whatever the design's width.

    NumPy reports its buffers to ``tracemalloc``, which does not see a compiled kernel's table: a
    task holds at least what is measured. A wide factor's centred support and joint tables, a
    tensor's with its margin's, and a dense block's centred rows are all larger than a row vector.
    """
    rng = np.random.default_rng(11)
    sections = []

    def section(_pooled_for, fn, items, item_bytes, **_options):
        results, held = [], 0
        for item in items:
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            results.append(fn(item))
            held = max(held, tracemalloc.get_traced_memory()[1] - before)
        sections.append((item_bytes, held))
        return results

    factor = CategoricalGroupMatrix(rng.integers(-1, 60, N), 60)
    if case == "factors":
        groups = [factor, CategoricalGroupMatrix(rng.integers(-1, 60, N), 60)]
    elif case == "tensor":
        tensor = _tensor(rng, 20, 19, (8, 6))
        margin = DiscretizedSSPGroupMatrix(
            tensor.B1_unique_t, rng.normal(size=(8, 60)), tensor.idx1
        )
        groups = [margin, tensor, factor]
    else:
        monkeypatch.setattr(products, "DENSE_ROWS", 128)
        groups = [DenseGroupMatrix(rng.normal(size=(N, 60)))]
    dm = DesignMatrix(groups, N, sum(group.shape[1] for group in groups))

    def run():
        if case == "dense":
            centred_matvec(dm, np.ones(dm.p), np.ones(dm.p))
        else:
            found = centered.anchor_support_centered_gram_rhs(
                dm=dm, W=np.ones(N), z_centered=np.zeros(N)
            )
            assert found is not None

    run()  # the kernels are loaded, so only the tasks' own buffers are measured
    _pooled_sections(monkeypatch, section)
    tracemalloc.start()
    try:
        run()
    finally:
        tracemalloc.stop()
    assert len(sections) == (1 if case == "dense" else 2)
    for charged, held in sections:
        assert held > 8 * N + 4096  # a vector of the rows does not cover it
        assert held <= charged + 4096  # the interpreter's own objects are not charged


@pytest.mark.parametrize("width", [1, 2])
def test_a_dense_block_centres_its_rows_and_never_multiplies_the_centre_alone(width):
    """``(x - c) b`` is finite where ``c b`` is not, so a caller who raises on overflow gets it."""
    top = 1e308
    values = np.column_stack([[top, np.nextafter(top, 0.0)]] * width)
    dm = DesignMatrix([DenseGroupMatrix(values)], 2, width)
    with np.errstate(over="raise"):
        found = centred_matvec(dm, np.full(width, 2.0), np.full(width, top))
    np.testing.assert_array_equal(found, 2.0 * width * (values[:, 0] - top))


def test_a_product_inside_a_pooled_task_runs_on_that_tasks_thread(monkeypatch):
    """A task of the fit's pool forms a long product itself; it starts no threads of its own."""
    dm, rng = _design(), np.random.default_rng(9)
    beta, w = rng.normal(size=dm.p), rng.normal(size=N)
    expected = dm.matvec(beta), dm.rmatvec(w)
    started: list[str] = []
    start = threading.Thread.start
    with parallel_config(n_jobs=2), fit_pool():
        _parallel.pooled_for(lambda item: item, [0, 1], 1)  # the fit's one helper is running
        monkeypatch.setattr(
            threading.Thread, "start", lambda self: started.append(self.name) or start(self)
        )
        found = _parallel.pooled_for(lambda _: (dm.matvec(beta), dm.rmatvec(w)), [0, 1], 1)
    assert started == []
    for products_found in found:
        for got, value in zip(products_found, expected, strict=True):
            np.testing.assert_array_equal(got, value)


@pytest.mark.pins_behaviour
def test_a_product_reads_the_codes_as_they_are_now():
    """Pins that no product keeps a copy of a design's codes: its arrays may be a caller's own.

    A caller's bins changed through the array it passed in, or through a view of that array, are
    in the next product, whichever threads form it and inside one fit's scope.
    """
    rng = np.random.default_rng(4)
    bins, B, R_inv = rng.integers(0, 9, N), rng.normal(size=(9, 5)), rng.normal(size=(5, 4))
    alias = bins[::-1]
    dm = DesignMatrix([DiscretizedSSPGroupMatrix(B, R_inv, bins)], N, 4)
    beta, w = rng.normal(size=4), rng.normal(size=N)
    with parallel_config(n_jobs=3), fit_pool():
        for change in (lambda: None, lambda: bins.fill(2), lambda: alias.__setitem__(0, 7)):
            change()
            np.testing.assert_array_equal(dm.matvec(beta), (B @ (R_inv @ beta))[bins])
            sums = np.bincount(bins, weights=w, minlength=9)
            np.testing.assert_array_equal(dm.rmatvec(w), R_inv.T @ (B.T @ sums))


@pytest.mark.pins_behaviour
def test_strided_and_narrow_codes_give_the_contiguous_products():
    """Pins that a design built on every other element of a longer array reads those elements.

    Reversed, strided and 32-bit codes give the products of their contiguous ``intp`` copies.
    """
    rng = np.random.default_rng(5)
    long, B, R_inv = rng.integers(0, 9, 2 * N), rng.normal(size=(9, 5)), rng.normal(size=(5, 4))
    beta, w = rng.normal(size=9), rng.normal(size=N)
    for bins in (long[::2], long[::-2], long[::2].astype(np.int32)):
        given, copied = (
            DesignMatrix(
                [DiscretizedSSPGroupMatrix(B, R_inv, codes), CategoricalGroupMatrix(codes - 1, 5)],
                N,
                9,
            )
            for codes in (np.minimum(bins, 5)[:], np.minimum(bins, 5).astype(np.intp).copy())
        )
        with parallel_config(n_jobs=3), fit_pool():
            np.testing.assert_array_equal(given.matvec(beta), copied.matvec(beta))
            np.testing.assert_array_equal(given.rmatvec(w), copied.rmatvec(w))


@pytest.mark.parametrize("storage", ["bins", "one level"])
def test_a_code_outside_its_table_is_refused_and_the_threads_serve_the_next_product(storage):
    """A bad code stops the pass, writes nothing outside the rows and leaves the fit's threads usable."""
    rng = np.random.default_rng(6)
    B, R_inv = rng.normal(size=(6, 4)), np.eye(4)
    if storage == "bins":
        good = DiscretizedSSPGroupMatrix(B, R_inv, rng.integers(0, 6, N))
        bad = DiscretizedSSPGroupMatrix(B, R_inv, np.where(np.arange(N) == 300, 6, good.bin_idx))
        groups = [[good], [bad]]
    else:
        groups = [_by_level(rng, DiscretizedSplineCategoricalGroupMatrix, "c") for _ in range(2)]
        groups[1][1].bin_idx_level[-1] = -7
    fine, broken = (DesignMatrix(g, N, sum(m.shape[1] for m in g)) for g in groups)
    beta = rng.normal(size=fine.p)
    with parallel_config(n_jobs=3), fit_pool():
        with pytest.raises(IndexError, match="outside its table"):
            broken.matvec(beta)
        np.testing.assert_allclose(fine.matvec(beta), fine.toarray() @ beta, rtol=0, atol=1e-12)


def _anchor_design(seed: int):
    """A tensor with one of its margins, another spline and two factors: every kind of joint table."""
    rng = np.random.default_rng(seed)
    tensor = _tensor(rng, 6, 5, (4, 3))
    groups = [
        DiscretizedSSPGroupMatrix(tensor.B1_unique_t, rng.normal(size=(4, 3)), tensor.idx1),
        CategoricalGroupMatrix(rng.integers(-1, 4, N), 4),
        tensor,
        DiscretizedSSPGroupMatrix(
            rng.normal(size=(8, 4)), rng.normal(size=(4, 3)), rng.integers(0, 8, N)
        ),
        CategoricalGroupMatrix(rng.integers(-1, 2, N), 2),
    ]
    return DesignMatrix(groups, N, sum(g.shape[1] for g in groups)), rng


@pytest.mark.pins_behaviour
def test_a_groups_own_centred_gram_is_placed_as_it_is_formed(monkeypatch):
    """Pins each diagonal block to ``S' (m S)`` itself, whose triangles differ in their last bits.

    Mutation check: a block placed by the rule for a pair, which writes its transpose too, is
    turned over.
    """
    dm, rng = _anchor_design(7)
    W, z = rng.uniform(0.2, 2.0, N), rng.normal(size=N)
    supports = []
    centre = centered._anchor_center_support

    def recorded(**kwargs):
        supports.append(centre(**kwargs))
        return supports[-1]

    monkeypatch.setattr(centered, "_anchor_center_support", recorded)
    with parallel_config(n_jobs=1):
        found = centered.anchor_support_centered_gram_rhs(dm=dm, W=W, z_centered=z)
    assert found is not None and len(supports) == len(dm.group_matrices)
    turned = 0
    for support, (_group, columns) in zip(supports, _slices(dm), strict=True):
        own = support.values.T @ (support.mass[:, None] * support.values)
        np.testing.assert_array_equal(found[1][columns, columns], own)
        turned += not np.array_equal(own, own.T)
    assert turned


def test_the_anchor_centred_gram_is_the_serial_one_on_several_threads(monkeypatch):
    """Joint tables formed side by side give the mean, Gram and right-hand side to the bit."""
    dm, rng = _anchor_design(7)
    W, z = rng.uniform(0.2, 2.0, N), rng.normal(size=N)
    z -= W @ z / W.sum()
    with parallel_config(n_jobs=1):
        serial = centered.anchor_support_centered_gram_rhs(dm=dm, W=W, z_centered=z)
    threads = _recorded_threads(monkeypatch, (centered, "_disc_disc_2d_hist"))
    with parallel_config(n_jobs=3), fit_pool():
        pooled = centered.anchor_support_centered_gram_rhs(dm=dm, W=W, z_centered=z)
    assert len(threads) >= 2
    assert serial is not None and pooled is not None
    for got, expected in zip(pooled, serial, strict=True):
        np.testing.assert_array_equal(got, expected)
    X = dm.toarray()
    X = X - W @ X / W.sum()
    scale = np.sqrt(np.outer(*(2 * [np.einsum("ij,i,ij->j", X, W, X)])))
    assert np.max(np.abs(serial[1] - X.T @ (W[:, None] * X)) / scale) < 1e-12


def _book(n: int = 450):
    rng = np.random.default_rng(20261222)
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 80, n).astype(float),
            "power": rng.integers(4, 13, n).astype(float),
            "mass": rng.normal(1500.0, 200.0, n),
            "area": rng.choice(list("ABCD"), n),
        }
    )
    eta = 0.4 * np.sin(frame["age"] / 12.0) + 0.05 * frame["power"] + 0.2 * (frame["area"] == "B")
    return frame, eta.to_numpy(), rng


def _fitted(case: str, n_jobs: int):
    frame, eta, rng = _book()
    features = {
        "age": Spline(n_knots=8),
        "power": Spline(n_knots=4),
        "mass": Numeric(),
        "area": Categorical(),
    }
    interactions = []
    if case == "poisson":
        family, y = "poisson", rng.poisson(np.exp(eta)).astype(float)
    else:
        family = Tweedie(p=1.5)
        y = rng.poisson(np.exp(eta)) * rng.gamma(2.0, 0.5 * np.exp(0.3 * eta))
        interactions = [("age", "area"), ("age", "power")]
    model = SuperGLM(
        family=family,
        selection_penalty=0.0,
        features=features,
        interactions=interactions,
        discrete=True,
        n_jobs=n_jobs,
    )
    model.fit_reml(frame, y)
    return model, frame


@functools.cache
def _fitted_serial(case: str):
    return _fitted(case, 1)


def _reads(model, frame) -> dict:
    result = model.result
    return {
        "coefficients": np.r_[result.intercept, result.beta],
        "edf": np.array([result.effective_df]),
        "deviance": np.array([result.deviance]),
        "predictions": model.predict(frame),
    }


@pytest.mark.parametrize("case", ["poisson", "tweedie"])
def test_a_fit_reads_the_same_on_one_thread_and_on_three(monkeypatch, case):
    """A REML fit's coefficients, EDF, deviance and predictions do not depend on its threads.

    The binned fit reaches the pooled products, and gives the numbers of the same fit with no
    row passes shared at all.
    """
    alone, frame = _fitted_serial(case)
    # The caller can finish every short block before a helper wakes. Hold the first
    # thread at the kernel until another thread has claimed a block of its own.
    with monkeypatch.context() as patch:
        threads = _recorded_threads(patch, (products, "_add_levels"))
        shared, _ = _fitted(case, 3)
    assert alone.result.converged and shared.result.converged
    assert len(threads) >= 2
    monkeypatch.setattr(_parallel, "ROW_BLOCK", 10**9)
    monkeypatch.setattr(products, "ROW_BLOCK", 10**9)
    unshared, _ = _fitted(case, 3)
    expected = _reads(alone, frame)
    for name, values in _reads(shared, frame).items():
        np.testing.assert_array_equal(values, expected[name], err_msg=name)
    for name, values in _reads(unshared, frame).items():
        np.testing.assert_allclose(values, expected[name], rtol=1e-9, atol=1e-10, err_msg=name)


def test_a_fit_starts_its_threads_once_and_ends_them_when_it_raises(monkeypatch):
    """A GLM fit's sections share one crew, joined with the fit even when the fit fails part way."""
    started: list[threading.Thread] = []
    start = threading.Thread.start

    def recorded(self):
        if self.name.startswith("superglm"):
            started.append(self)
        return start(self)

    monkeypatch.setattr(threading.Thread, "start", recorded)
    _fitted("poisson", 3)
    # Two helpers beside the caller for the short sections, three workers for a Gram's queue.
    assert 1 <= len(started) <= 5
    assert not any(thread.is_alive() for thread in started)

    started.clear()
    gram = centered._disc_disc_2d_hist
    calls: list[int] = []

    def failing(*args):
        calls.append(1)
        if len(calls) > 25:
            raise KeyboardInterrupt
        return gram(*args)

    failing.signatures = gram.signatures
    monkeypatch.setattr(centered, "_disc_disc_2d_hist", failing)
    with pytest.raises(KeyboardInterrupt):
        _fitted("poisson", 3)
    assert started and not any(thread.is_alive() for thread in started)
