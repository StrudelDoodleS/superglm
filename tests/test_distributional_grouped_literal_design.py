"""Grouped chunk assembly matches an independent literal design."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import superglm._group_matrix._block_queue as block_queue
import superglm._group_matrix._group_matrix_algebra as algebra
import superglm._parallel as parallel
from superglm._frame import as_eager_frame
from superglm._group_matrix import _group_matrix_core, _group_matrix_execution
from superglm._group_matrix._block_queue import block_queue_config
from superglm.distributional.families.gaussian import GaussianLS
from superglm.distributional.layout import build_stacked_layout
from superglm.distributional.predictor import Predictor, PredictorExecutionPlan, compile_predictors
from superglm.distributional.solver import assembly, chunks
from superglm.features import Categorical, Numeric, RandomEffect, Spline
from superglm.group_matrix import DiscretizedSSPGroupMatrix

from ._distributional_weights import resolved_prior
from ._traced_memory import own_traced_peak
from .test_distributional_fused_trial import _literal_design


@pytest.fixture(autouse=True)
def _group_routes(monkeypatch):
    """This module's layouts have joint tables; its tests are of the group routes without them."""
    monkeypatch.setattr(chunks, "_joint_plan", lambda *_args: None)


def _problem():
    n = 29
    x = np.linspace(-1.1, 0.8, n)
    z = np.cos(np.arange(n) * 0.3)
    category = np.resize(["a", "b", "c"], n)
    family = GaussianLS()
    frame = as_eager_frame(pd.DataFrame({"x": x, "z": z, "g": category}))
    compiled = compile_predictors(
        frame,
        resolved_prior(np.ones(n)),
        family.parameters,
        (
            Predictor("location", {"x": Numeric(), "g": Categorical(base="c")}),
            Predictor("scale", {"z": Numeric()}, intercept=False),
        ),
    )
    layout = build_stacked_layout(compiled)
    # Literal model columns are independent of any stored-design renderer.
    literal = (
        np.column_stack((np.ones(n), x, category == "a", category == "b")),
        z[:, None],
    )
    score = np.column_stack((np.sin(np.arange(n)), np.linspace(-0.3, 0.8, n)))
    curvature = np.column_stack(
        (np.linspace(-0.7, 1.1, n), np.cos(np.arange(n)), np.linspace(1.3, -0.2, n))
    )
    curvature[::4] = 0
    return layout, literal, score, curvature


def _stream(layout, score, curvature):
    for start in range(0, len(score), 8):
        stop = min(start + 8, len(score))
        rows = np.arange(start, stop, dtype=np.intp)
        yield SimpleNamespace(
            plans=tuple(
                PredictorExecutionPlan(
                    state.design.row_subset(rows), state.intercept_index is not None
                )
                for state in layout.predictors
            ),
            score_eta=score[start:stop],
            curvature_packed=curvature[start:stop],
        )


def _assemble(monkeypatch, *, tiny_cross=False, problem=None):
    layout, literal, score, curvature = _problem() if problem is None else problem
    if tiny_cross:
        curvature[:, 1] *= 2.0**-200
    monkeypatch.setattr(
        chunks,
        "iter_likelihood_chunks",
        lambda *args, **kwargs: _stream(layout, score, curvature),
    )
    coefficients = np.linspace(-0.2, 0.1, layout.n_coefficients)
    penalty = np.diag(np.linspace(0, 0.3, layout.n_coefficients))
    result = chunks.assemble_chunked_geometry(
        None,
        layout,
        None,
        None,
        coefficients,
        penalty=penalty,
        chunk_size=8,
        curvature_source="observed",
    )
    return result, layout, literal, score, curvature, penalty, coefficients


def _assert_geometry(result, layout, literal, score, curvature, penalty, coefficients):
    expected_score = np.concatenate([matrix.T @ score[:, j] for j, matrix in enumerate(literal)])
    expected = np.zeros_like(penalty)
    for channel, (left, right) in enumerate(((0, 0), (0, 1), (1, 1))):
        block = literal[left].T @ (curvature[:, channel, None] * literal[right])
        ls = layout.predictors[left].coefficient_slice
        rs = layout.predictors[right].coefficient_slice
        expected[ls, rs] = block
        expected[rs, ls] = block.T
    absolute_design = np.column_stack([np.abs(matrix) for matrix in literal])
    scale = np.linalg.norm(absolute_design, "fro") ** 2 * np.max(np.abs(curvature))
    tolerance = 32 * len(score) * np.finfo(float).eps * max(1, scale)
    np.testing.assert_allclose(result.score_data, expected_score, rtol=0, atol=tolerance)
    np.testing.assert_allclose(result.data_curvature, expected, rtol=0, atol=tolerance)
    np.testing.assert_allclose(
        result.score_penalized, expected_score - penalty @ coefficients, rtol=0, atol=tolerance
    )
    np.testing.assert_allclose(
        result.penalized_curvature, expected + penalty, rtol=0, atol=tolerance
    )
    np.testing.assert_array_equal(result.data_curvature, result.data_curvature.T)


def test_default_geometry_matches_independent_literal_design(monkeypatch):
    _assert_geometry(*_assemble(monkeypatch))


def test_tiny_signed_cross_channel_matches_the_literal_design(monkeypatch):
    cross = PredictorExecutionPlan.cross_tasks
    contracted_rows = []

    def counted_cross(self, right, weights, **kwargs):
        contracted_rows.append(len(weights))
        return cross(self, right, weights, **kwargs)

    monkeypatch.setattr(PredictorExecutionPlan, "cross_tasks", counted_cross)
    result, layout, literal, _, curvature, _, _ = _assemble(monkeypatch, tiny_cross=True)
    expected = literal[0].T @ (curvature[:, 1, None] * literal[1])
    absolute_sum = np.abs(literal[0]).T @ (np.abs(curvature[:, 1, None]) * np.abs(literal[1]))
    tolerance = 32 * len(curvature) * np.finfo(float).eps * np.max(absolute_sum)
    np.testing.assert_allclose(
        result.data_curvature[
            layout.predictors[0].coefficient_slice, layout.predictors[1].coefficient_slice
        ],
        expected,
        rtol=0,
        atol=tolerance,
    )
    # Four 8-row chunks stream in; the cross channel is contracted once over all rows.
    assert contracted_rows == [len(curvature)]


def _mixed_problem(*, extended=False):
    n = 29
    rows = np.arange(n)
    frame = pd.DataFrame(
        {
            "x": np.linspace(-1.1, 0.8, n),
            "s": np.cos(rows * 0.7),
            "t": np.sin(rows * 0.4),
            "g": np.resize(list("abc"), n),
            "h": np.resize(list("pqrst"), n),
            "u": np.cos(rows * 0.3),
        }
    )
    location = {"x": Numeric(), "s": Spline(kind="cr", k=4), "g": Categorical()}
    interactions = (("s", "g"),)
    if extended:
        # A random effect, an exact spline and a second spline term on the
        # same categorical.
        location |= {
            "h": RandomEffect(),
            "t": Spline(kind="cr", k=4),
            "u": Spline(kind="cr", k=5, discrete=False),
        }
        interactions += (("t", "g"), ("u", "g"))
    family = GaussianLS()
    compiled = compile_predictors(
        as_eager_frame(frame),
        resolved_prior(np.ones(n)),
        family.parameters,
        (
            Predictor("location", location, interactions=interactions),
            Predictor("scale", {"s": Spline(kind="cr", k=4)}),
        ),
        model_discrete=True,
        n_bins_config=9,
    )
    layout = build_stacked_layout(compiled)
    score = np.column_stack((np.sin(rows), np.linspace(-0.3, 0.8, n)))
    curvature = np.column_stack(
        (np.linspace(-0.7, 1.1, n), np.cos(rows), np.linspace(1.3, -0.2, n))
    )
    literal = None if extended else _literal_design(layout)
    return layout, literal, score, curvature


def test_two_chunk_blocks_match_the_literal_mixed_design(monkeypatch):
    problem = _mixed_problem()
    kinds = {type(g).__name__ for g in problem[0].predictors[0].design.group_matrices}
    assert "DiscretizedSplineCategoricalGroupMatrix" in kinds
    # The location predictor packs its intercept, numeric and two categorical columns.
    assert chunks.predictor_panels(problem[0])[0].width == 1 + 1 + 2
    monkeypatch.setattr(chunks, "contraction_block_rows", lambda n, row_bytes, rows: 2 * rows)
    moments = []
    for name in ("diagonal_tasks", "cross_tasks"):
        original = getattr(PredictorExecutionPlan, name)

        def counted(self, *args, _original=original, **kwargs):
            moments.append(self.design.n)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(PredictorExecutionPlan, name, counted)
    _assert_geometry(*_assemble(monkeypatch, problem=problem))
    # Four 8-row chunks: blocks of 16 and 13 rows, three channels each.
    assert moments == [16] * 3 + [13] * 3


def test_a_pass_of_one_block_keeps_each_group_pairs_product(monkeypatch):
    problem = _mixed_problem()
    k = len(problem[0].predictors)
    assert chunks.predictor_panels(problem[0])[0] is not None
    # The 29 rows are one block, which packs no panel: its sums are the group pairs' own.
    packed, *_ = _assemble(monkeypatch, problem=problem)
    monkeypatch.setattr(chunks, "predictor_panels", lambda layout: (None,) * k)
    unpacked, *_ = _assemble(monkeypatch, problem=problem)
    for name in ("score_data", "data_curvature"):
        actual, expected = getattr(packed, name), getattr(unpacked, name)
        assert np.array_equal(actual.view(np.uint64), expected.view(np.uint64)), name


def test_blocks_whose_sums_could_leave_the_range_contract_chunk_by_chunk(monkeypatch):
    layout, literal, score, curvature = _problem()
    # A sum over the 29-row block could pass 2**1000; each 8-row chunk's cannot.
    score *= 2.0**996
    curvature *= 2.0**996
    moments = []
    for name in ("diagonal_tasks", "cross_tasks"):
        original = getattr(PredictorExecutionPlan, name)

        def counted(self, *args, _original=original, **kwargs):
            moments.append(self.design.n)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(PredictorExecutionPlan, name, counted)
    _assert_geometry(*_assemble(monkeypatch, problem=(layout, literal, score, curvature)))
    assert moments == [8] * 9 + [5] * 3


def _by_bin_contractions(monkeypatch):
    contracted = []
    original = algebra._by_bin_contraction

    def counted(gm, cache, table, **kwargs):
        contracted.append(table.shape)
        return original(gm, cache, table, **kwargs)

    monkeypatch.setattr(algebra, "_by_bin_contraction", counted)
    return contracted


@pytest.mark.parametrize("chunks_per_block", [1, 2])
@pytest.mark.parametrize("kept", [True, False], ids=["kept", "declined"])
def test_by_bin_tables_are_contracted_once_per_pass(monkeypatch, chunks_per_block, kept):
    problem = _mixed_problem()
    monkeypatch.setattr(
        chunks, "contraction_block_rows", lambda n, row_bytes, rows: chunks_per_block * rows
    )
    if not kept:
        monkeypatch.setattr(chunks, "PassTables", lambda budget: algebra.PassTables(0))
    contracted = _by_bin_contractions(monkeypatch)
    _assert_geometry(*_assemble(monkeypatch, problem=problem))
    # Four by-bin pairs: the numeric column and the categorical against the
    # location spline, and both against the scale spline. Four 8-row chunks
    # form 4 or 2 blocks; kept tables contract once per pass.
    blocks = -(-4 // chunks_per_block)
    assert len(contracted) == (4 if kept else 4 * blocks)


def test_pass_tables_charge_their_contraction_in_multiply_adds(monkeypatch):
    """A row pass's blocks are row visits; contracting the pass tables is multiply-adds."""
    seen = []
    run = assembly.run_block_tasks

    def spy(tasks, cache, profile, *, dispatch_bound=False, row_visits=False):
        seen.append(row_visits)
        run(tasks, cache, profile, dispatch_bound=dispatch_bound, row_visits=row_visits)

    monkeypatch.setattr(assembly, "run_block_tasks", spy)
    monkeypatch.setattr(chunks, "contraction_block_rows", lambda n, row_bytes, rows: 2 * rows)
    _assemble(monkeypatch, problem=_mixed_problem())
    assert set(seen) == {True, False}


def test_a_predictors_gram_charges_its_dispatch_in_row_visits(monkeypatch):
    """Its blocks pass over the rows. Mutation check: charged multiply-adds, a fit's starting
    Gram stays on one core."""
    seen = []
    run = _group_matrix_execution.run_block_tasks

    def spy(*args, row_visits=False):
        seen.append(row_visits)
        run(*args, row_visits=row_visits)

    monkeypatch.setattr(_group_matrix_execution, "run_block_tasks", spy)
    state = _mixed_problem()[0].predictors[0]
    PredictorExecutionPlan(state.design, True).diagonal_moment(np.ones(state.design.n))
    assert seen == [True]


def test_pass_tables_contract_on_the_pool_with_the_serial_result(monkeypatch):
    problem = _mixed_problem()
    monkeypatch.setattr(chunks, "contraction_block_rows", lambda n, row_bytes, rows: 2 * rows)
    original = algebra._by_bin_contraction
    threads = []

    def recorded(gm, cache, table, **kwargs):
        threads.append(threading.current_thread().name)
        return original(gm, cache, table, **kwargs)

    monkeypatch.setattr(algebra, "_by_bin_contraction", recorded)
    with block_queue_config(workers=1):
        serial = _assemble(monkeypatch, problem=problem)[0]
    threads.clear()
    monkeypatch.setattr(block_queue, "_TINY_COST", 0)
    with block_queue_config(workers=3, min_cost=0):
        pooled = _assemble(monkeypatch, problem=problem)[0]

    assert threads and all(name.startswith("superglm-gram") for name in threads)
    np.testing.assert_array_equal(pooled.data_curvature, serial.data_curvature)


def _joint_contractions(monkeypatch):
    contracted, histograms = [], []
    original_block, original_hist = algebra._joint_block, algebra._disc_disc_2d_hist

    def block(kind, gm_i, gm_j, H, cache):
        contracted.append(kind)
        return original_block(kind, gm_i, gm_j, H, cache)

    def hist(*args):
        histograms.append(len(args[2]))
        return original_hist(*args)

    monkeypatch.setattr(algebra, "_joint_block", block)
    monkeypatch.setattr(algebra, "_disc_disc_2d_hist", hist)
    return contracted, histograms


@pytest.mark.parametrize("chunks_per_block", [1, 2])
@pytest.mark.parametrize("kept", [True, False], ids=["kept", "declined"])
def test_joint_histograms_are_contracted_once_per_pass(monkeypatch, chunks_per_block, kept):
    problem = _mixed_problem()
    monkeypatch.setattr(
        chunks, "contraction_block_rows", lambda n, row_bytes, rows: chunks_per_block * rows
    )
    if not kept:
        monkeypatch.setattr(chunks, "PassTables", lambda budget: algebra.PassTables(0))
    contracted, histograms = _joint_contractions(monkeypatch)
    _assert_geometry(*_assemble(monkeypatch, problem=problem))
    # Five binned pairs: the location spline with each of the two levels of its
    # by-category term, and the scale spline with the location spline and with
    # each level. Kept, each histogram sums every block and is contracted once;
    # declined, every block forms and contracts its own.
    blocks = -(-4 // chunks_per_block)
    if kept:
        assert sorted(contracted) == ["level"] * 2 + ["level_t"] * 2 + ["supports"]
        assert histograms == []
    else:
        assert contracted == []
        assert len(histograms) == 5 * blocks


def test_pass_tables_are_contracted_before_their_sums_could_leave_the_range(monkeypatch):
    layout, literal, score, curvature = _mixed_problem()
    # One 8-row block's sums stay below 2**1000; two blocks' could pass it.
    score *= 2.0**996
    curvature *= 2.0**996
    monkeypatch.setattr(chunks, "contraction_block_rows", lambda n, row_bytes, rows: rows)
    contracted = _by_bin_contractions(monkeypatch)
    _assert_geometry(*_assemble(monkeypatch, problem=(layout, literal, score, curvature)))
    # The tables hold the first block and are contracted before the second;
    # the other three blocks contract their own four pairs.
    assert len(contracted) == 4 + 3 * 4


def test_a_block_of_several_chunks_contracts_the_tables_before_the_next_could_pass_the_range(
    monkeypatch,
):
    """Blocks of two chunks release the pass tables once the next block's sums could pass 2**1000.

    The first 16-row block's sums stay below the limit, so it adds into the
    tables; the next 13 rows could take them past it, so ``contract()``
    contracts the tables before that block and the block contracts its own
    pairs. Mutation check: without the range check in ``contract()`` the
    tables sum both blocks and contract once, four contractions instead of
    eight, and none before the second block.
    """
    layout, literal, score, curvature = _mixed_problem()
    score *= 2.0**995
    curvature *= 2.0**995
    peak = max(np.max(np.abs(score)), np.max(np.abs(curvature)))
    assert 16 * peak <= chunks._BLOCK_SUM_LIMIT < 29 * peak
    monkeypatch.setattr(chunks, "contraction_block_rows", lambda n, row_bytes, rows: 2 * rows)
    contracted = _by_bin_contractions(monkeypatch)
    joint, histograms = _joint_contractions(monkeypatch)
    # By-bin contractions made before each block adds its rows.
    before = []
    original = chunks.GroupedGeometryAccumulator.add_block

    def block(self, plans, *args, **kwargs):
        before.append((plans[0].design.n, len(contracted)))
        return original(self, plans, *args, **kwargs)

    monkeypatch.setattr(chunks.GroupedGeometryAccumulator, "add_block", block)
    _assert_geometry(*_assemble(monkeypatch, problem=(layout, literal, score, curvature)))
    # Each block is contracted whole; the first block's four by-bin and five
    # joint tables are contracted before the second, which forms its own.
    assert before == [(16, 0), (13, 4)]
    assert len(contracted) == 4 + 4
    assert sorted(joint) == ["level"] * 2 + ["level_t"] * 2 + ["supports"]
    assert len(histograms) == 5


def _table_adds(monkeypatch):
    """Each block's add into a kept pass table, recorded as whether a pool worker made it."""
    adds = []
    original = algebra.PassTables.add

    def counted(self, key, gm_i, gm_j, W, cache):
        kept = original(self, key, gm_i, gm_j, W, cache)
        if kept:
            adds.append(cache._shared is not None)
        return kept

    monkeypatch.setattr(algebra.PassTables, "add", counted)
    return adds


@pytest.mark.parametrize("chunks_per_block", [1, 2])
@pytest.mark.parametrize("extended", [False, True], ids=["mixed", "extended"])
def test_pass_tables_filled_on_a_pool_keep_the_serial_bits(monkeypatch, chunks_per_block, extended):
    """Pass tables filled by four pool workers give the serial score and curvature to the bit.

    Each block's queue (level and panel pairs, the by-bin and joint table
    adds, the score and formation tasks) runs on four workers, each adding
    into the tables through its own view of the cache; every key is written by
    its own task, so the pooled pass is the serial one. The extended problem
    puts random-effect and exact-level groups in the same queue. Mutation
    check: a worker view that drops its table adds, or a worker add that
    overwrites the earlier blocks' sums as a lost update would, changes the
    curvature's bits.
    """
    monkeypatch.setattr(
        chunks, "contraction_block_rows", lambda n, row_bytes, rows: chunks_per_block * rows
    )
    # Every task its own unit, and no task's overhead serial, so blocks this
    # small still reach the pool.
    monkeypatch.setattr(block_queue, "_TINY_COST", 0.0)
    monkeypatch.setattr(block_queue, "_ROW_TASK_OVERHEAD_COST", 1)
    adds = _table_adds(monkeypatch)
    workers = []
    original_section = parallel.section_executor

    def recorded(count, name):
        workers.append(count)
        return original_section(count, name)

    monkeypatch.setattr(parallel, "section_executor", recorded)
    runs = []
    for config in ({"workers": 1}, {"workers": 4, "min_cost": 0}):
        adds.clear()
        workers.clear()
        with block_queue_config(**config):
            result, *_ = _assemble(monkeypatch, problem=_mixed_problem(extended=extended))
        runs.append((result, list(adds), list(workers)))
    (serial, serial_adds, serial_workers), (pooled, pooled_adds, pooled_workers) = runs
    # Every block adds into each kept table: the mixed problem's four by-bin
    # and five joint pairs, or the extended problem's twenty-four.
    blocks = -(-4 // chunks_per_block)
    assert len(serial_adds) == (24 if extended else 9) * blocks
    assert not any(serial_adds) and not serial_workers
    assert pooled_adds == [True] * len(serial_adds) and max(pooled_workers) > 1
    for name in ("score_data", "data_curvature"):
        actual, expected = getattr(pooled, name), getattr(serial, name)
        assert np.array_equal(actual.view(np.uint64), expected.view(np.uint64)), name


def test_an_assembly_projects_each_support_once(monkeypatch):
    problem = _mixed_problem()
    monkeypatch.setattr(chunks, "contraction_block_rows", lambda n, row_bytes, rows: rows)
    formed, calls = [], []
    original = algebra.PassFactors.projection

    def counted(self, B_unique, R_inv):
        key = (id(B_unique), id(R_inv))
        calls.append(key)
        if key not in self.projections:
            formed.append(key)
        return original(self, B_unique, R_inv)

    monkeypatch.setattr(algebra.PassFactors, "projection", counted)
    _assert_geometry(*_assemble(monkeypatch, problem=problem))
    groups = [group for state in problem[0].predictors for group in state.design.group_matrices]
    supports = {
        (id(group.B_unique), id(group.R_inv))
        for group in groups
        if type(group) is DiscretizedSSPGroupMatrix
    }
    # Binned levels project their support too, where their tables contract.
    levels = {
        (id(group.B_unique), id(group.R_inv))
        for group in groups
        if type(group).__name__ == "DiscretizedSplineCategoricalGroupMatrix"
    }
    # Each block and channel asks again; each support is formed once.
    assert len(supports) == 2
    assert len(formed) == len(set(formed)) and supports <= set(formed) <= supports | levels
    assert all(calls.count(key) >= 4 for key in supports)


def test_assemblies_sharing_factors_project_each_support_once(monkeypatch):
    layout, _literal, score, curvature = _mixed_problem()
    monkeypatch.setattr(chunks, "contraction_block_rows", lambda n, row_bytes, rows: rows)
    monkeypatch.setattr(
        chunks,
        "iter_likelihood_chunks",
        lambda *args, **kwargs: _stream(layout, score, curvature),
    )
    formed = []
    original = algebra.PassFactors.projection

    def counted(self, B_unique, R_inv):
        if (id(B_unique), id(R_inv)) not in self.projections:
            formed.append(1)
        return original(self, B_unique, R_inv)

    monkeypatch.setattr(algebra.PassFactors, "projection", counted)

    def assemble(factors):
        return chunks.assemble_chunked_geometry(
            None,
            layout,
            None,
            None,
            np.linspace(-0.2, 0.1, layout.n_coefficients),
            penalty=np.diag(np.linspace(0, 0.3, layout.n_coefficients)),
            chunk_size=8,
            curvature_source="observed",
            pass_factors=factors,
        )

    alone = assemble(None)
    per_assembly = len(formed)
    del formed[:]
    shared = algebra.PassFactors()
    first, second = assemble(shared), assemble(shared)
    # The second assembly finds every support projected; the geometry is the same bits.
    assert per_assembly > 0 and len(formed) == per_assembly
    for name in ("score_data", "data_curvature"):
        for result in (first, second):
            actual, expected = getattr(result, name), getattr(alone, name)
            assert np.array_equal(actual.view(np.uint64), expected.view(np.uint64)), name


def _arrays(group):
    names = {name for kind in type(group).__mro__ for name in getattr(kind, "__slots__", ())}
    names |= set(getattr(group, "__dict__", {}))
    return [value for name in names if isinstance(value := getattr(group, name, None), np.ndarray)]


def _sparse_arrays(group):
    """The value, index and pointer arrays of a group's sparse attributes."""
    names = {name for kind in type(group).__mro__ for name in getattr(kind, "__slots__", ())}
    names |= set(getattr(group, "__dict__", {}))
    return [
        array
        for name in names
        if sp.issparse(value := getattr(group, name, None))
        for array in (value.data, value.indices, value.indptr)
    ]


def _owned_bytes(parent, child, block_rows):
    """Bytes a block child owns that share no memory with its parent, and its rows."""
    parents = _arrays(parent) + _sparse_arrays(parent)
    # A level group's row arrays cover only its level's rows; an exact level
    # group's value copy has one entry per stored value.
    child_rows = len(child.row_idx) if hasattr(child, "row_idx") else block_rows
    level = getattr(child, "B_level", None)
    shapes = {(child_rows,)} | ({(level.nnz,)} if sp.issparse(level) else set())
    # A sparse basis owns its slice whatever the arrays' lengths.
    candidates = [a for a in _arrays(child) if a.shape[:1] in shapes]
    candidates += _sparse_arrays(child)
    distinct = {a.__array_interface__["data"][0]: a for a in candidates}
    owned = sum(
        array.nbytes
        for array in distinct.values()
        if not any(np.shares_memory(array, source) for source in parents)
    )
    return owned, child_rows


def test_block_design_rows_own_no_more_than_the_budget_counts():
    layout = _mixed_problem(extended=True)[0]
    rows = chunks.RowChunk(start=5, stop=21, indices=np.arange(5, 21, dtype=np.intp))
    length = len(rows.indices)
    kinds, level_groups = set(), 0
    for state in layout.predictors:
        block = chunks._row_design(state, rows, copy=False)
        # Contract once, so arrays a group builds lazily are counted too.
        PredictorExecutionPlan(block, state.intercept_index is not None).diagonal_moment(
            np.linspace(0.5, 1.5, length)
        )
        # Owned spline-by-category bytes, spread over the block rows each level owns.
        per_row = np.zeros(length)
        for parent, child in zip(state.design.group_matrices, block.group_matrices, strict=True):
            owned, child_rows = _owned_bytes(parent, child, length)
            kinds.add(type(child).__name__)
            if type(parent) in chunks._SPLINE_CATEGORY_GROUPS:
                level_groups += 1
                if child_rows:
                    assert np.max(child.row_idx) < length
                    per_row[child.row_idx] += owned / child_rows
                continue
            counted = chunks._group_row_floats(parent)
            assert owned <= 8 * length * counted, (type(child).__name__, owned, counted)
        charged = chunks._spline_category_row_floats(state.design)
        assert np.max(per_row) <= 8 * charged, (np.max(per_row), charged)
    assert {"CategoricalGroupMatrix", "RandomEffectGroupMatrix"} <= kinds
    assert {"DiscretizedSSPGroupMatrix", "DiscretizedSplineCategoricalGroupMatrix"} <= kinds
    assert {"SparseSSPGroupMatrix", "SplineCategoricalGroupMatrix"} <= kinds
    # Two binned spline terms on one categorical, two non-base levels each.
    assert level_groups == 4


def test_chunk_design_rows_own_no_more_than_the_chunk_selector_counts():
    layout = _mixed_problem(extended=True)[0]
    rows = chunks.RowChunk(start=5, stop=21, indices=np.arange(5, 21, dtype=np.intp))
    length = len(rows.indices)
    # Owned bytes per chunk row: a level's own arrays over its rows, the rest
    # (an exact level group's basis slice included) over every row.
    per_row = np.zeros(length)
    kinds = set()
    for state in layout.predictors:
        chunk = chunks._row_design(state, rows)
        for parent, child in zip(state.design.group_matrices, chunk.group_matrices, strict=True):
            kinds.add(type(child).__name__)
            owned, child_rows = _owned_bytes(parent, child, length)
            basis = getattr(child, "B", None) if hasattr(child, "row_idx") else None
            spread = 0
            if sp.issparse(basis):
                spread = sum(a.nbytes for a in (basis.data, basis.indices, basis.indptr))
            per_row += spread / length
            if hasattr(child, "row_idx"):
                if child_rows:
                    per_row[child.row_idx] += (owned - spread) / child_rows
            else:
                per_row += owned / length
    assert np.max(per_row) <= 8 * chunks._chunk_design_floats(layout)
    assert {"DenseGroupMatrix", "CategoricalGroupMatrix", "RandomEffectGroupMatrix"} <= kinds
    assert {"DiscretizedSSPGroupMatrix", "DiscretizedSplineCategoricalGroupMatrix"} <= kinds
    assert {"SparseSSPGroupMatrix", "SplineCategoricalGroupMatrix"} <= kinds


def test_an_exact_level_group_filling_its_block_owns_no_more_than_its_charge():
    n = 40
    rows = np.arange(n)
    frame = pd.DataFrame(
        {
            "u": np.cos(rows * 0.3),
            # Sorted levels, so the block below lies inside level b.
            "g": np.where(rows < 20, "a", "b"),
        }
    )
    compiled = compile_predictors(
        as_eager_frame(frame),
        resolved_prior(np.ones(n)),
        GaussianLS().parameters,
        (
            Predictor(
                "location",
                {"u": Spline(kind="cr", k=6, discrete=False), "g": Categorical()},
                interactions=(("u", "g"),),
            ),
            Predictor("scale", {}),
        ),
        model_discrete=True,
        n_bins_config=9,
    )
    state = build_stacked_layout(compiled).predictors[0]
    block_rows = chunks.RowChunk(start=22, stop=38, indices=np.arange(22, 38, dtype=np.intp))
    length = len(block_rows.indices)
    block = chunks._row_design(state, block_rows, copy=False)
    # Contract once, so a saturated level's dense rows are built.
    PredictorExecutionPlan(block, state.intercept_index is not None).diagonal_moment(
        np.linspace(0.5, 1.5, length)
    )
    filled = []
    for parent, child in zip(state.design.group_matrices, block.group_matrices, strict=True):
        if type(child).__name__ != "SplineCategoricalGroupMatrix":
            continue
        owned, child_rows = _owned_bytes(parent, child, length)
        if child_rows == length:
            filled.append(type(child).__name__)
            counted = chunks._group_row_floats(parent)
            assert owned <= 8 * length * counted, (owned, counted)
    assert filled == ["SplineCategoricalGroupMatrix"]


def test_a_saturated_exact_spline_block_holds_one_dense_copy_of_its_rows():
    """A cubic basis with a knot row's zeros dropped is no dense view; its gram scratch is charged.

    The charge's weighted-copy term is 8 * width bytes per row. Mutation check:
    weighting every row at once beside the dense rows holds two copies (16 * width;
    the traced peak is 2.6 MB against 1.6 MB and the 1.9 MB bound).
    """
    n = 20_000
    x = np.random.default_rng(5).uniform(0.0, 1.0, n)
    x[0], x[-1] = 0.0, 1.0  # knot rows: both cubic terms vanish, so stored zeros drop
    compiled = compile_predictors(
        as_eager_frame(pd.DataFrame({"x": x})),
        resolved_prior(np.ones(n)),
        GaussianLS().parameters,
        (
            Predictor("location", {"x": Spline(kind="cr_cardinal", k=8, discrete=False)}),
            Predictor("scale", {}),
        ),
        model_discrete=True,
        n_bins_config=9,
    )
    state = build_stacked_layout(compiled).predictors[0]
    parent = next(
        g for g in state.design.group_matrices if type(g).__name__ == "SparseSSPGroupMatrix"
    )
    width = parent.B.shape[1]
    assert parent.B.data.size < n * width  # stored zeros dropped: not a dense view
    assert parent.B.data.size >= 0.9 * n * width  # saturated
    block_rows = chunks.RowChunk(start=0, stop=n, indices=np.arange(n, dtype=np.intp))
    block = chunks._row_design(state, block_rows, copy=False)
    plan = PredictorExecutionPlan(block, state.intercept_index is not None)
    weights = np.linspace(0.5, 1.5, n)
    peak, _ = own_traced_peak(plan.diagonal_moment, weights)
    assert peak < 1.5 * 8 * n * width, (peak, 8 * n * width)
    # The sub-blocks pair each row with its own weight: the gram matches one product.
    gram = _group_matrix_core._saturated_ssp_gram(parent.B, weights)
    dense = parent.B.toarray()
    reference = (dense * weights[:, None]).T @ dense
    scale = (np.abs(dense) * weights[:, None]).T @ np.abs(dense)
    gamma = n * 2.0**-53 / (1.0 - n * 2.0**-53)
    assert np.all(np.abs(gram - reference) <= 2.0 * gamma * scale)


def test_joint_pass_table_declines_projection_when_sj_amplifies_underflow(monkeypatch):
    """Issue #576 Item I Case 1: S_j-amplified underflow stays exact in _table_projects and chunks."""
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DesignMatrix
    from superglm.types import GroupSlice

    bins0 = np.zeros(4, dtype=np.intp)
    cache = algebra._BlockWeightCache(None)

    # Case 1 direct: B_i=1, R_i=2**-800, B_j=2**800, R_j=1, H=2**-300 -> exact 2**-300.
    gi = DiscretizedSSPGroupMatrix(np.array([[1.0]]), np.array([[2.0**-800]]), bins0)
    gj = DiscretizedSSPGroupMatrix(np.array([[2.0**800]]), np.array([[1.0]]), bins0)
    H1 = np.array([[2.0**-300]])
    assert algebra._table_projects(cache, H1, gi, gj)
    assert algebra._joint_block("supports", gi, gj, H1, cache)[0, 0] == 2.0**-300
    assert algebra._joint_block("supports", gi, gj, 4.0 * H1, cache)[0, 0] == 4.0 * 2.0**-300

    # Case 1b: R_i=2**-100, B_j=2**100, W=(1+2**-35)*2**-950 stays kept and contracts raw exact
    # (projected S_i' H loses the 2**-35 mantissa bit in subnormal rounding).
    gi_b = DiscretizedSSPGroupMatrix(np.array([[1.0]]), np.array([[2.0**-100]]), bins0)
    gj_b = DiscretizedSSPGroupMatrix(np.array([[2.0**100]]), np.array([[1.0]]), bins0)
    w_1b = np.full(4, (1.0 + 2.0**-35) * 2.0**-950)
    tables_b = algebra.PassTables(1 << 20)
    tables_b.reserve((0, 0, 1), gi_b, gj_b)
    assert tables_b.add((0, 0, 1), gi_b, gj_b, w_1b, algebra._BlockWeightCache(None))
    ((key_b, blk_b),) = tables_b.contracted(None)
    assert key_b == (0, 0, 1) and blk_b[0, 0] == 4.0 * (1.0 + 2.0**-35) * 2.0**-950

    # Round 19 P1 #3: projected S_i = 1.0 (B_i=2**-500, R_i=2**500) projects against S_j = 2.0.
    gi_p3 = DiscretizedSSPGroupMatrix(np.array([[2.0**-500]]), np.array([[2.0**500]]), bins0)
    gj_p3 = DiscretizedSSPGroupMatrix(np.array([[2.0]]), np.array([[1.0]]), bins0)
    assert algebra._table_projects(cache, np.array([[2.0**-598]]), gi_p3, gj_p3)

    # Case 1c: support-cancellation amplified underflow stays exact via power-of-2 equilibration.
    gi_c = DiscretizedSSPGroupMatrix(
        np.array([[2.0**-100, 2.0**-100]]),
        np.array([[2.0**-100], [-(1.0 - 2.0**-52) * 2.0**-100]]),
        bins0,
    )
    gj_c = DiscretizedSSPGroupMatrix(np.array([[2.0**300]]), np.array([[1.0]]), bins0)
    assert algebra._table_projects(cache, np.array([[2.0**-800]]), gi_c, gj_c)
    assert algebra._joint_block("supports", gi_c, gj_c, np.array([[2.0**-800]]), cache)[0, 0] == (
        2.0**-752
    )

    # Unit S_j = 1.0 still projects and matches direct _cross_gram (no table-vs-direct mismatch).
    gj_unit = DiscretizedSSPGroupMatrix(np.array([[1.0]]), np.array([[1.0]]), bins0)
    H_unit = np.array([[2.0**-400]])
    assert algebra._table_projects(cache, H_unit, gi_b, gj_unit)
    assert (
        algebra._joint_block("supports", gi_b, gj_unit, H_unit, cache)[0, 0]
        == algebra._cross_gram(gi_b, gj_unit, np.array([2.0**-400, 0.0, 0.0, 0.0]))[0, 0]
    )

    # Chunked GaussianLS cross-predictor assembly preserves exact cross-curvature (0 on master).
    family = GaussianLS(scale_floor=0.0)
    gi_f = DiscretizedSSPGroupMatrix(np.array([[1.0]]), np.array([[2.0**-500]]), bins0)
    gj_f = DiscretizedSSPGroupMatrix(np.array([[2.0**500]]), np.array([[1.0]]), bins0)
    y1 = np.array([2.0**-400, -(2.0**-400), 2.0**-600, 2.0**-600])
    layout1 = StackedLayout(
        predictors=(
            PredictorState(
                name="location",
                parameter_index=0,
                link=family.parameters[0].default_link,
                design=DesignMatrix([gi_f], 4, 1),
                groups=(GroupSlice("g1", 0, 1),),
                coefficient_slice=slice(0, 1),
                intercept_index=None,
                offset=np.zeros(4),
                penalties=(),
            ),
            PredictorState(
                name="scale",
                parameter_index=1,
                link=family.parameters[1].default_link,
                design=DesignMatrix([gj_f], 4, 1),
                groups=(GroupSlice("g2", 0, 1),),
                coefficient_slice=slice(1, 2),
                intercept_index=None,
                offset=np.zeros(4),
                penalties=(),
            ),
        ),
        n_coefficients=2,
        coefficient_names=("location:g1", "scale:g2"),
        term_slices={"location:g1": slice(0, 1), "scale:g2": slice(1, 2)},
        penalties=(),
    )
    plan1 = family.bind_likelihood(
        y1,
        resolve_likelihood_weights(
            np.ones(4), n_observations=4, contract=WeightContract(semantics="prior")
        ),
        COMPLETE_OBSERVATION,
    )
    monkeypatch.setattr(chunks, "contraction_block_rows", lambda n, rb, r: r)
    geom1 = chunks.assemble_chunked_geometry(
        family,
        layout1,
        y1,
        plan1,
        np.zeros(2),
        penalty=np.zeros((2, 2)),
        chunk_size=2,
        curvature_source="observed",
    )
    assert geom1.data_curvature[0, 1] == 2.0**-598


@pytest.mark.parametrize("per_chunk", [False, True], ids=["multi-chunk-block", "pass-tables"])
def test_chunked_raw_contraction_avoids_summed_histogram_overflow(monkeypatch, per_chunk):
    """Issue #576 Item I Case 2: 65,538-row raw H contraction stays finite in both chunk modes."""
    import math
    import warnings

    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DesignMatrix
    from superglm.types import GroupSlice

    n = 65_538
    family = GaussianLS(scale_floor=0.0)
    bins = np.zeros(n, dtype=np.intp)
    g1 = DiscretizedSSPGroupMatrix(
        np.array([[2.0**1020], [0.0], [0.0]]), np.array([[2.0**-1020]]), bins
    )
    g2 = DiscretizedSSPGroupMatrix(
        np.array([[2.0**20], [0.0], [0.0]]), np.array([[2.0**-20]]), bins
    )
    y = np.where(np.arange(n) % 2 == 0, 2.0**16, -(2.0**16))
    plan = family.bind_likelihood(
        y,
        resolve_likelihood_weights(
            np.ones(n), n_observations=n, contract=WeightContract(semantics="prior")
        ),
        COMPLETE_OBSERVATION,
    )
    layout = StackedLayout(
        predictors=(
            PredictorState(
                name="location",
                parameter_index=0,
                link=family.parameters[0].default_link,
                design=DesignMatrix([g1, g2], n, 2),
                groups=(GroupSlice("g1", 0, 1), GroupSlice("g2", 1, 2)),
                coefficient_slice=slice(0, 2),
                intercept_index=None,
                offset=np.zeros(n),
                penalties=(),
            ),
            PredictorState(
                name="scale",
                parameter_index=1,
                link=family.parameters[1].default_link,
                design=DesignMatrix([], n, 0),
                groups=(),
                coefficient_slice=slice(2, 3),
                intercept_index=2,
                offset=np.zeros(n),
                penalties=(),
            ),
        ),
        n_coefficients=3,
        coefficient_names=("location:g1", "location:g2", "scale:intercept"),
        term_slices={"location:g1": slice(0, 1), "location:g2": slice(1, 2)},
        penalties=(),
    )
    monkeypatch.setattr(
        chunks, "contraction_block_rows", lambda n_, rb, rows: rows if per_chunk else 2 * rows
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = fit_dense_fixed_lambda(
            family,
            layout,
            y,
            plan,
            np.diag([1.0, 1.0, 0.0]),
            initial=np.array([0.0, 0.0, 16.0 * math.log(2.0)]),
            chunk_size=32_768,
        )
    assert result.converged
    assert result.terminal_curvature.rank == 3
    assert np.isclose(
        result.terminal_data_curvature[0, 1], 1.525925472378731e-5, rtol=1e-12, atol=0.0
    )


@pytest.mark.parametrize("kind", ["joint", "dense", "panel", "projected"])
def test_keep_tables_in_range_releases_early_for_large_factor_exponents(monkeypatch, kind):
    """Factor-aware keep_tables_in_range releases on large projected factors, never on S=1 pairs."""
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.group_matrix import DesignMatrix
    from superglm.types import GroupSlice

    n = 12
    bins = np.zeros(n, dtype=np.intp)
    family = GaussianLS(scale_floor=0.0)
    g1 = DiscretizedSSPGroupMatrix(np.array([[2.0**400]]), np.array([[1.0]]), bins)
    weight_val = 2.0**217
    if kind == "projected":
        g1 = DiscretizedSSPGroupMatrix(np.array([[2.0**-510]]), np.array([[2.0**510]]), bins)
        g2 = DiscretizedSSPGroupMatrix(np.array([[2.0**-510]]), np.array([[2.0**510]]), bins)
        weight_val = 2.0**-56
        layout = StackedLayout(
            predictors=(
                PredictorState(
                    name="location",
                    parameter_index=0,
                    link=family.parameters[0].default_link,
                    design=DesignMatrix([g1, g2], n, 2),
                    groups=(GroupSlice("g1", 0, 1), GroupSlice("g2", 1, 2)),
                    coefficient_slice=slice(0, 2),
                    intercept_index=None,
                    offset=np.zeros(n),
                    penalties=(),
                ),
            ),
            n_coefficients=2,
            coefficient_names=("location:g1", "location:g2"),
            term_slices={"location:g1": slice(0, 1), "location:g2": slice(1, 2)},
            penalties=(),
        )
    elif kind == "joint":
        g2 = DiscretizedSSPGroupMatrix(np.array([[2.0**400]]), np.array([[1.0]]), bins)
        layout = StackedLayout(
            predictors=(
                PredictorState(
                    name="location",
                    parameter_index=0,
                    link=family.parameters[0].default_link,
                    design=DesignMatrix([g1, g2], n, 2),
                    groups=(GroupSlice("g1", 0, 1), GroupSlice("g2", 1, 2)),
                    coefficient_slice=slice(0, 2),
                    intercept_index=None,
                    offset=np.zeros(n),
                    penalties=(),
                ),
            ),
            n_coefficients=2,
            coefficient_names=("location:g1", "location:g2"),
            term_slices={"location:g1": slice(0, 1), "location:g2": slice(1, 2)},
            penalties=(),
        )
    elif kind == "dense":
        g2 = _group_matrix_core.DenseGroupMatrix(np.full((n, 1), 2.0**400))
        layout = StackedLayout(
            predictors=(
                PredictorState(
                    name="location",
                    parameter_index=0,
                    link=family.parameters[0].default_link,
                    design=DesignMatrix([g1, g2], n, 2),
                    groups=(GroupSlice("g1", 0, 1), GroupSlice("g2", 1, 2)),
                    coefficient_slice=slice(0, 2),
                    intercept_index=None,
                    offset=np.zeros(n),
                    penalties=(),
                ),
            ),
            n_coefficients=2,
            coefficient_names=("location:g1", "location:g2"),
            term_slices={"location:g1": slice(0, 1), "location:g2": slice(1, 2)},
            penalties=(),
        )
    else:
        # Two packable dense groups so predictor_panels genuinely builds an OrdinaryPanelGroupMatrix.
        g2 = _group_matrix_core.DenseGroupMatrix(np.full((n, 1), 2.0**400))
        g3 = _group_matrix_core.DenseGroupMatrix(np.ones((n, 1)))
        layout = StackedLayout(
            predictors=(
                PredictorState(
                    name="location",
                    parameter_index=0,
                    link=family.parameters[0].default_link,
                    design=DesignMatrix([g1, g2, g3], n, 3),
                    groups=(GroupSlice("g1", 0, 1), GroupSlice("g2", 1, 2), GroupSlice("g3", 2, 3)),
                    coefficient_slice=slice(0, 4),
                    intercept_index=0,
                    offset=np.zeros(n),
                    penalties=(),
                ),
            ),
            n_coefficients=4,
            coefficient_names=("location:intercept", "location:g1", "location:g2", "location:g3"),
            term_slices={
                "location:g1": slice(1, 2),
                "location:g2": slice(2, 3),
                "location:g3": slice(3, 4),
            },
            penalties=(),
        )
        assert any(p is not None for p in chunks.predictor_panels(layout))

    monkeypatch.setattr(chunks, "contraction_block_rows", lambda n_, rb, rows: rows)
    released_at = []
    block_count = [0]
    orig_release = assembly.GroupedGeometryAccumulator.release_tables
    orig_add = assembly.GroupedGeometryAccumulator.add_block

    def rec_release(self, *args, **kwargs):
        if self._tables is not None:
            released_at.append((block_count[0], getattr(self._tables, "max_factor_exp", 0)))
        return orig_release(self, *args, **kwargs)

    def rec_add(self, *args, **kwargs):
        block_count[0] += 1
        return orig_add(self, *args, **kwargs)

    monkeypatch.setattr(assembly.GroupedGeometryAccumulator, "release_tables", rec_release)
    monkeypatch.setattr(assembly.GroupedGeometryAccumulator, "add_block", rec_add)
    monkeypatch.setattr(
        chunks,
        "iter_likelihood_chunks",
        lambda *_a, **_kw: iter(
            [
                SimpleNamespace(
                    score_eta=np.zeros((4, 1)),
                    curvature_packed=np.full((4, 1), weight_val),
                ),
                SimpleNamespace(
                    score_eta=np.zeros((4, 1)),
                    curvature_packed=np.full((4, 1), weight_val),
                ),
                SimpleNamespace(
                    score_eta=np.zeros((4, 1)),
                    curvature_packed=np.full((4, 1), weight_val),
                ),
            ]
        ),
    )
    geom = chunks.assemble_chunked_geometry(
        family,
        layout,
        np.zeros(n),
        None,
        np.zeros(layout.n_coefficients),
        penalty=np.zeros((layout.n_coefficients, layout.n_coefficients)),
        chunk_size=4,
        curvature_source="observed",
    )
    if kind == "projected":
        # Balanced S = 1.0 stays kept through all 3 chunks and only contracts at finish().
        assert released_at == [(3, 2)]
        assert geom.data_curvature[0, 1] == 12.0 * 2.0**-56
    else:
        # Chunk 0 stays below 2**1022; an early release triggers before the final chunk.
        assert len(released_at) == 1 and 1 <= released_at[0][0] < 3 and released_at[0][1] >= 800
        i, j = (1, 2) if kind == "panel" else (0, 1)
        assert geom.data_curvature[i, j] == 12.0 * 2.0**1017


def test_pass_table_reserve_avoids_materializing_supports_and_declines_non_float64():
    """PassTables.reserve never projects full B @ R and safely declines non-native float64."""
    bins0 = np.zeros(4, dtype=np.intp)
    wide = DiscretizedSSPGroupMatrix(np.ones((65_536, 1)), np.ones((1, 256)), bins0)
    partner = DiscretizedSSPGroupMatrix(np.ones((1, 1)), np.ones((1, 1)), bins0)

    def reserve_fresh(left, right):
        pt = algebra.PassTables(1 << 20)
        pt.reserve((0, 0, 1), left, right)
        return pt

    peak, pt_ord = own_traced_peak(reserve_fresh, wide, partner)
    assert len(pt_ord._entries) == 1 and peak < 1 << 20

    # Extreme-but-formable (2**-511, 2**511) streams all 65,536 active bins in <= 64 KiB chunks,
    # reads the last chunk, and stays reserved.
    bins_all = np.arange(65_536, dtype=np.intp)
    B_ext = np.full((65_536, 1), 2.0**-511)
    B_ext[-1, 0] = 2.0**-311  # last chunk projects to 2**200
    wide_ext = DiscretizedSSPGroupMatrix(B_ext, np.full((1, 256), 2.0**511), bins_all)
    partner_ext = DiscretizedSSPGroupMatrix(
        np.array([[2.0**-511]]), np.array([[2.0**511]]), np.zeros(65_536, dtype=np.intp)
    )
    peak_ext, pt_ext = own_traced_peak(reserve_fresh, wide_ext, partner_ext)
    assert len(pt_ext._entries) == 1 and peak_ext < 1 << 20
    assert getattr(pt_ext, "max_factor_exp", 0) >= 200

    dense_f64 = _group_matrix_core.DenseGroupMatrix(np.ones((4, 1)))
    disc_f64 = DiscretizedSSPGroupMatrix(np.ones((2, 1)), np.ones((1, 1)), bins0)
    for dt in (np.longdouble, np.complex128, np.float32, np.int64, ">f8"):
        disc_dt = DiscretizedSSPGroupMatrix(
            np.ones((2, 1), dtype=dt), np.ones((1, 1), dtype=dt), bins0
        )
        dense_dt = _group_matrix_core.DenseGroupMatrix(np.ones((4, 1), dtype=dt))
        t_dt = algebra.PassTables(1 << 20)
        t_dt.reserve((0, 0, 1), disc_dt, dense_f64)
        t_dt.reserve((0, 0, 2), disc_f64, dense_dt)
        cache = algebra._BlockWeightCache(None)
        assert not t_dt.add((0, 0, 1), disc_dt, dense_f64, np.ones(4), cache)
        assert not t_dt.add((0, 0, 2), disc_f64, dense_dt, np.ones(4), cache)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "first,second,k,force_pass,dense",
    [
        ((-510, 510), (-510, 510), 28, False, False),
        ((-510, 510), (-510, 510), 28, True, False),
        ((-511, 511), (-511, 511), 27, True, False),
        ((-600, 400), (-300, 500), 100, True, False),
        ((600, -600), (450, -450), 0, True, False),
        ((-500, 500), (1, 0), 300, True, False),
        ((-650, 650), (400, 0), 450, True, True),
    ],
    ids=[
        "default-split",
        "early-release",
        "reserve-budget",
        "reserve-amplification",
        "reserve-overflow",
        "projection",
        "by-bin-budget",
    ],
)
def test_projected_support_bounds_keep_balanced_extreme_pairs(
    monkeypatch, first, second, k, force_pass, dense
):
    """Control: balanced extreme factor pairs whose S = B @ R forms in range stay kept and projected.

    Pins that the pass-table exponent bounds and chunk-block split guard use projected S = B @ R
    exponents whenever S forms in range, matching origin/master's rank-2 exact cross-curvature
    without spurious reserve refusals, early table release, or raw-chain fallback.
    """
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DesignMatrix
    from superglm.types import GroupSlice

    family = GaussianLS(scale_floor=0.0)
    y = np.array([-1.0, 1.0, -1.0, 1.0]) * 2.0**k
    weights = resolve_likelihood_weights(
        np.full(4, 2.0 ** (-2 * k)), n_observations=4, contract=WeightContract(semantics="prior")
    )
    plan = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
    bins0 = np.zeros(4, dtype=np.intp)
    groups = [
        DiscretizedSSPGroupMatrix(np.array([[2.0**b]]), np.array([[2.0**r]]), bins0)
        for b, r in (first, second)
    ]
    if dense:
        groups[1] = _group_matrix_core.DenseGroupMatrix(np.full((4, 1), 2.0 ** sum(second)))
    layout = StackedLayout(
        predictors=(
            PredictorState(
                name="location",
                parameter_index=0,
                link=family.parameters[0].default_link,
                design=DesignMatrix(groups, 4, 2),
                groups=(GroupSlice("a", 0, 1), GroupSlice("b", 1, 2)),
                coefficient_slice=slice(0, 2),
                intercept_index=None,
                offset=np.zeros(4),
                penalties=(),
            ),
            PredictorState(
                name="scale",
                parameter_index=1,
                link=family.parameters[1].default_link,
                design=DesignMatrix([], 4, 0),
                groups=(),
                coefficient_slice=slice(2, 3),
                intercept_index=2,
                offset=np.zeros(4),
                penalties=(),
            ),
        ),
        n_coefficients=3,
        coefficient_names=("location:a", "location:b", "scale:intercept"),
        term_slices={"location:a": slice(0, 1), "location:b": slice(1, 2)},
        penalties=(),
    )
    if force_pass:
        monkeypatch.setattr(chunks, "contraction_block_rows", lambda n_, rb, rows: rows)
    expected = 2.0 ** (2 + sum(first) + sum(second) - 2 * k)
    with np.errstate(over="ignore", invalid="ignore"):
        result = fit_dense_fixed_lambda(
            family, layout, y, plan, np.zeros((3, 3)), initial=np.zeros(3), chunk_size=2
        )
    assert result.converged
    assert result.terminal_curvature.rank == 2
    assert float(result.terminal_data_curvature[0, 1]) == expected


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    ("b_i_exp", "r_i_exp", "expected_cross"),
    [(-500, 500, 2.0**-100), (-501, 500, 2.0**-101)],
    ids=["unit-projected-S0", "half-projected-S0"],
)
def test_table_projects_keeps_projection_when_raw_fallback_would_underflow(
    monkeypatch, b_i_exp, r_i_exp, expected_cross
):
    """Control: mixed-scale ``H = [[2**-1023, 2**-600]]`` keeps projection when raw ``B_0' H`` underflows.

    Pins origin/master's projected exactness and certified rank 2 for proportional supports
    ``B_i = [[2**b_i_exp]], R_i = [[2**r_i_exp]]`` and ``B_j = [[1], [1]], R_j = [[2**500]]``
    so a tiny cell ``2**-1023`` in ``H`` never forces fallback into a raw contraction whose
    ``B_i' H`` underflows the dominant ``2**-600`` cell to zero (regressed on 140cc497b).
    """
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DesignMatrix
    from superglm.types import GroupSlice

    # Direct joint pass-table contraction check (exact reproducer of PR #991 thread r4901292399).
    bins_i = np.zeros(4, dtype=np.intp)
    bins_j = np.array([0, 0, 1, 1], dtype=np.intp)
    gi = DiscretizedSSPGroupMatrix(np.array([[2.0**b_i_exp]]), np.array([[2.0**r_i_exp]]), bins_i)
    gj = DiscretizedSSPGroupMatrix(np.array([[1.0], [1.0]]), np.array([[2.0**500]]), bins_j)
    H = np.array([[2.0**-1023, 2.0**-600]])
    cache = algebra._BlockWeightCache(None, algebra.PassFactors())
    assert algebra._table_projects(cache, H, gi, gj)
    block = algebra._joint_block("supports", gi, gj, H, cache)
    assert float(block[0, 0]) == expected_cross

    # Complete four-row GaussianLS fit in forced pass-table mode: proportional columns keep rank 2.
    family = GaussianLS(scale_floor=0.0)
    y = np.array([-1.0, 1.0, -1.0, 1.0]) * 2.0**300
    w_prior = np.array([2.0**-1024, 2.0**-1024, 2.0**-601, 2.0**-601])
    weights = resolve_likelihood_weights(
        w_prior, n_observations=4, contract=WeightContract(semantics="prior")
    )
    plan = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
    layout = StackedLayout(
        predictors=(
            PredictorState(
                name="location",
                parameter_index=0,
                link=family.parameters[0].default_link,
                design=DesignMatrix([gi, gj], 4, 2),
                groups=(GroupSlice("a", 0, 1), GroupSlice("b", 1, 2)),
                coefficient_slice=slice(0, 2),
                intercept_index=None,
                offset=np.zeros(4),
                penalties=(),
            ),
            PredictorState(
                name="scale",
                parameter_index=1,
                link=family.parameters[1].default_link,
                design=DesignMatrix([], 4, 0),
                groups=(),
                coefficient_slice=slice(2, 3),
                intercept_index=2,
                offset=np.zeros(4),
                penalties=(),
            ),
        ),
        n_coefficients=3,
        coefficient_names=("location:a", "location:b", "scale:intercept"),
        term_slices={"location:a": slice(0, 1), "location:b": slice(1, 2)},
        penalties=(),
    )
    monkeypatch.setattr(chunks, "contraction_block_rows", lambda n_, rb, rows: rows)
    with np.errstate(over="ignore", invalid="ignore"):
        result = fit_dense_fixed_lambda(
            family, layout, y, plan, np.zeros((3, 3)), initial=np.zeros(3), chunk_size=2
        )
    assert result.converged
    assert result.terminal_curvature.rank == 2
    assert float(result.terminal_data_curvature[0, 1]) > 0.0


def test_raw_fallback_guards_all_four_factors_and_active_bins_and_case2_variant(monkeypatch):
    """Joint-table guards protect all four raw factors, ignore unused bins, and split Case 2 variants.

    Covers:
    A. Small right basis ``B_1 = 2**-480`` keeps projection (avoids raw right-basis underflow).
    B. Large left transform ``R_0 = [2**-4, 2**460]'`` keeps projection (avoids left-transform overflow).
    C. Unused bins ``0.5`` and ``2.0`` beside active ``2**-510`` keep table reservation and avoid splitting.
    D. Case 2 variant ``(2**600, 2**-600)`` x ``(2**440, 2**-440)`` splits multi-chunk blocks cleanly.
    """
    import math

    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DesignMatrix
    from superglm.types import GroupSlice

    family = GaussianLS(scale_floor=0.0)
    signs = np.array([-1.0, 1.0, -1.0, 1.0])
    z = np.zeros(4, dtype=np.intp)
    bins = np.array([0, 0, 1, 1], dtype=np.intp)

    def run_fit(left, right, y_vec, w_vec, *, force=False, case2=False):
        n = len(y_vec)
        weights = resolve_likelihood_weights(
            w_vec, n_observations=n, contract=WeightContract(semantics="prior")
        )
        plan = family.bind_likelihood(y_vec, weights, COMPLETE_OBSERVATION)
        layout = StackedLayout(
            predictors=(
                PredictorState(
                    name="location",
                    parameter_index=0,
                    link=family.parameters[0].default_link,
                    design=DesignMatrix([left, right], n, 2),
                    groups=(GroupSlice("a", 0, 1), GroupSlice("b", 1, 2)),
                    coefficient_slice=slice(0, 2),
                    intercept_index=None,
                    offset=np.zeros(n),
                    penalties=(),
                ),
                PredictorState(
                    name="scale",
                    parameter_index=1,
                    link=family.parameters[1].default_link,
                    design=DesignMatrix([], n, 0),
                    groups=(),
                    coefficient_slice=slice(2, 3),
                    intercept_index=2,
                    offset=np.zeros(n),
                    penalties=(),
                ),
            ),
            n_coefficients=3,
            coefficient_names=("location:a", "location:b", "scale:intercept"),
            term_slices={"location:a": slice(0, 1), "location:b": slice(1, 2)},
            penalties=(),
        )
        init = np.array([0.0, 0.0, 16.0 * math.log(2.0)]) if case2 else np.zeros(3)
        pen = np.diag([1.0, 1.0, 0.0]) if case2 else np.zeros((3, 3))
        if force:
            monkeypatch.setattr(chunks, "contraction_block_rows", lambda n_, rb, rows: rows)
        else:
            monkeypatch.undo()
        with np.errstate(over="ignore", invalid="ignore"):
            return fit_dense_fixed_lambda(
                family, layout, y_vec, plan, pen, initial=init, chunk_size=32_768 if case2 else 2
            )

    # A. Raw right basis underflows -> must stay projected.
    left_a = DiscretizedSSPGroupMatrix(np.ones((1, 1)), np.array([[2.0**-4]]), z)
    right_a = DiscretizedSSPGroupMatrix(np.full((2, 1), 2.0**-480), np.array([[2.0**484]]), bins)
    H_a = np.array([[2.0**-1023, 2.0**-600]])
    cache_a = algebra._BlockWeightCache(None, algebra.PassFactors())
    assert algebra._table_projects(cache_a, H_a, left_a, right_a)
    assert float(algebra._joint_block("supports", left_a, right_a, H_a, cache_a)[0, 0]) == 2.0**-600
    res_a = run_fit(left_a, right_a, signs * 2.0**300, np.repeat(H_a.ravel() / 2.0, 2), force=True)
    assert res_a.converged and res_a.terminal_curvature.rank == 2

    # B. Left transform overflows -> must stay projected.
    left_b = DiscretizedSSPGroupMatrix(np.eye(2), np.array([[2.0**-4], [2.0**460]]), bins)
    right_b = DiscretizedSSPGroupMatrix(np.array([[2.0**600]]), np.array([[2.0**-596]]), z)
    H_b = np.array([[2.0**-1023], [1.0]])
    cache_b = algebra._BlockWeightCache(None, algebra.PassFactors())
    assert algebra._table_projects(cache_b, H_b, left_b, right_b)
    assert float(algebra._joint_block("supports", left_b, right_b, H_b, cache_b)[0, 0]) == 2.0**464
    res_b = run_fit(left_b, right_b, signs, np.repeat(H_b.ravel() / 2.0, 2), force=True)
    assert res_b.converged and res_b.terminal_curvature.rank == 2

    # C. Unused bins do not inflate active contraction bounds or refuse reservation.
    for unused in (0.5, 2.0):
        g_l = DiscretizedSSPGroupMatrix(
            np.array([[2.0**-510], [unused]]), np.array([[2.0**510]]), z
        )
        g_r = DiscretizedSSPGroupMatrix(
            np.array([[2.0**-510], [unused]]), np.array([[2.0**510]]), z
        )
        assert algebra._pass_table(g_l, g_r) is not None
        for force in (False, True):
            res_c = run_fit(g_l, g_r, signs * 2.0**28, np.full(4, 2.0**-56), force=force)
            assert res_c.converged and res_c.terminal_curvature.rank == 2
            assert float(res_c.terminal_data_curvature[0, 1]) == 2.0**-54

    # D. Item I case 2 variant splits multi-chunk buffered blocks cleanly (fails on origin/master).
    n = 65_538
    g_d1 = DiscretizedSSPGroupMatrix(
        np.array([[2.0**600], [0.0], [0.0]]), np.array([[2.0**-600]]), np.zeros(n, dtype=np.intp)
    )
    g_d2 = DiscretizedSSPGroupMatrix(
        np.array([[2.0**440], [0.0], [0.0]]), np.array([[2.0**-440]]), np.zeros(n, dtype=np.intp)
    )
    y_d = np.tile(signs[:2], n // 2) * 2.0**16
    for force in (False, True):
        res_d = run_fit(g_d1, g_d2, y_d, np.ones(n), force=force, case2=True)
        assert res_d.converged and res_d.terminal_curvature.rank == 3
        assert np.isclose(res_d.terminal_data_curvature[0, 1], n * 2.0**-32, rtol=1e-12, atol=0.0)


@pytest.mark.pins_behaviour
def test_pass_table_round22_projection_unused_bins_and_pair_isolation(monkeypatch):
    """Control: pins origin/master accuracy for raw-underflow projection, unused bins, and unrelated groups.

    Pins:
    A. Negative ``B_1 = 2**-416`` stays projected when raw ``R_0' (B_0' H B_1)`` would underflow.
    B. Mixed diagonal ``H = diag(2**-900, 2**-500)`` with sparse ``B_1`` stays projected.
    C. Extreme unused bins (``2**-1023``, ``2**510``) keep table reservation and exact ``2**-54`` rank 2.
    D. One unrelated high-raw-basis group does not split buffered blocks for a safe pair.
    E. One unrelated extreme pair releasing its table does not release safe pairs in the same pass.
    """
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DesignMatrix
    from superglm.types import GroupSlice

    family = GaussianLS(scale_floor=0.0)
    z = np.zeros(4, dtype=np.intp)
    bins = np.array([0, 0, 1, 1], dtype=np.intp)

    def run_fit(groups, k=28, prior=None, *, per_chunk=False):
        y = np.array([-1.0, 1.0, -1.0, 1.0]) * 2.0**k
        w = np.full(4, 2.0 ** (-2 * k)) if prior is None else prior
        weights = resolve_likelihood_weights(
            w, n_observations=4, contract=WeightContract(semantics="prior")
        )
        plan = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
        p = len(groups)
        names = tuple(f"location:{c}" for c in "abcd"[:p])
        location = PredictorState(
            "location",
            0,
            family.parameters[0].default_link,
            DesignMatrix(groups, 4, p),
            tuple(GroupSlice(c, i, i + 1) for i, c in enumerate("abcd"[:p])),
            slice(0, p),
            None,
            np.zeros(4),
            (),
        )
        scale = PredictorState(
            "scale",
            1,
            family.parameters[1].default_link,
            DesignMatrix([], 4, 0),
            (),
            slice(p, p + 1),
            p,
            np.zeros(4),
            (),
        )
        layout = StackedLayout(
            (location, scale),
            p + 1,
            (*names, "scale:intercept"),
            {name: slice(i, i + 1) for i, name in enumerate(names)},
            (),
        )
        if per_chunk:
            monkeypatch.setattr(chunks, "contraction_block_rows", lambda n_, rb, rows: rows)
        else:
            monkeypatch.undo()
        with np.errstate(over="ignore", invalid="ignore"):
            return fit_dense_fixed_lambda(
                family,
                layout,
                y,
                plan,
                np.zeros((p + 1, p + 1)),
                initial=np.zeros(p + 1),
                chunk_size=2,
            )

    # A. Raw left transform underflow stays projected.
    left_a = DiscretizedSSPGroupMatrix(np.ones((1, 1)), np.array([[2.0**-64]]), z)
    right_a = DiscretizedSSPGroupMatrix(np.full((2, 1), 2.0**-416), np.array([[2.0**480]]), bins)
    H_a = np.array([[2.0**-1000, 2.0**-600]])
    cache_a = algebra._BlockWeightCache(None, algebra.PassFactors())
    assert algebra._table_projects(cache_a, H_a, left_a, right_a)
    assert float(algebra._joint_block("supports", left_a, right_a, H_a, cache_a)[0, 0]) == 2.0**-600
    res_a = run_fit([left_a, right_a], 300, np.repeat(H_a.ravel() / 2.0, 2), per_chunk=True)
    assert res_a.converged and res_a.terminal_curvature.rank == 2
    assert float(res_a.terminal_data_curvature[0, 1]) > 0.0

    # B. Smaller diagonal cell is the only active term -> stays projected.
    left_b = DiscretizedSSPGroupMatrix(np.array([[1.0], [2.0**-200]]), np.array([[2.0**-4]]), bins)
    right_b = DiscretizedSSPGroupMatrix(
        np.array([[2.0**-200], [0.0]]), np.array([[2.0**380]]), bins
    )
    H_b = np.diag([2.0**-900, 2.0**-500])
    cache_b = algebra._BlockWeightCache(None, algebra.PassFactors())
    assert algebra._table_projects(cache_b, H_b, left_b, right_b)
    assert float(algebra._joint_block("supports", left_b, right_b, H_b, cache_b)[0, 0]) == 2.0**-724
    res_b = run_fit([left_b, right_b], 250, np.repeat(H_b.diagonal() / 2.0, 2), per_chunk=True)
    assert res_b.converged and res_b.terminal_curvature.rank == 3
    assert float(res_b.terminal_data_curvature[0, 1]) > 0.0

    # C. Extreme unused bins keep table reservation and exact 2**-54 cross.
    for unused in (2.0**-1023, 2.0**510):
        g_l = DiscretizedSSPGroupMatrix(
            np.array([[2.0**-510], [unused]]), np.array([[2.0**510]]), z
        )
        g_r = DiscretizedSSPGroupMatrix(
            np.array([[2.0**-510], [unused]]), np.array([[2.0**510]]), z
        )
        assert algebra._pass_table(g_l, g_r) is not None
        for per_chunk in (False, True):
            res_c = run_fit([g_l, g_r], per_chunk=per_chunk)
            assert res_c.converged and res_c.terminal_curvature.rank == 2
            assert float(res_c.terminal_data_curvature[0, 1]) == 2.0**-54

    def balanced():
        return DiscretizedSSPGroupMatrix(np.array([[2.0**-510]]), np.array([[2.0**510]]), z)

    def orthogonal(r):
        return DiscretizedSSPGroupMatrix(
            np.array([[2.0**510], [-(2.0**510)]]), np.array([[2.0**r]]), bins
        )

    # D. One unrelated high-raw-basis group does not split buffered blocks.
    res_d = run_fit([balanced(), balanced(), orthogonal(-510)], per_chunk=False)
    assert res_d.converged and res_d.terminal_curvature.rank == 3
    assert float(res_d.terminal_data_curvature[0, 1]) == 2.0**-54

    # E. One unrelated extreme pair does not release safe pairs' pass tables.
    for per_chunk in (False, True):
        res_e = run_fit([balanced(), balanced(), orthogonal(0), orthogonal(0)], per_chunk=per_chunk)
        assert res_e.converged and res_e.terminal_curvature.rank == 3
        assert float(res_e.terminal_data_curvature[0, 1]) == 2.0**-54


def test_pass_table_selective_release_and_active_basis_bounds_chunk_memory(monkeypatch):
    """Selective table release / channel splitting and <= 64 KiB active-row scans across chunk edges."""
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DesignMatrix
    from superglm.types import GroupSlice

    # 1. Cross-channel isolation in buffered mode: scale overflows on 8 rows (2**1024 on master)
    #    so channel 2 splits to chunk_size=2 while channel 0 stays unsplit and exact (2**-53).
    family = GaussianLS(scale_floor=0.0)
    n = 8
    z8 = np.zeros(n, dtype=np.intp)
    b8 = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.intp)
    loc_a = DiscretizedSSPGroupMatrix(np.array([[2.0**-510]]), np.array([[2.0**510]]), z8)
    loc_b = DiscretizedSSPGroupMatrix(np.array([[2.0**-510]]), np.array([[2.0**510]]), z8)
    sc_a = DiscretizedSSPGroupMatrix(
        np.array([[2.0**510], [-(2.0**510)]]), np.array([[2.0**-510]]), b8
    )
    sc_b = DiscretizedSSPGroupMatrix(
        np.array([[2.0**510], [-(2.0**510)]]), np.array([[2.0**-510]]), b8
    )
    y8 = np.tile(np.array([-1.0, 1.0]), n // 2) * 2.0**28
    w8 = resolve_likelihood_weights(
        np.full(n, 2.0**-56), n_observations=n, contract=WeightContract(semantics="prior")
    )
    plan8 = family.bind_likelihood(y8, w8, COMPLETE_OBSERVATION)
    layout8 = StackedLayout(
        predictors=(
            PredictorState(
                "location",
                0,
                family.parameters[0].default_link,
                DesignMatrix([loc_a, loc_b], n, 2),
                (GroupSlice("a", 0, 1), GroupSlice("b", 1, 2)),
                slice(0, 2),
                None,
                np.zeros(n),
                (),
            ),
            PredictorState(
                "scale",
                1,
                family.parameters[1].default_link,
                DesignMatrix([sc_a, sc_b], n, 2),
                (GroupSlice("c", 0, 1), GroupSlice("d", 1, 2)),
                slice(2, 5),
                2,
                np.zeros(n),
                (),
            ),
        ),
        n_coefficients=5,
        coefficient_names=("location:a", "location:b", "scale:intercept", "scale:c", "scale:d"),
        term_slices={
            "location:a": slice(0, 1),
            "location:b": slice(1, 2),
            "scale:c": slice(3, 4),
            "scale:d": slice(4, 5),
        },
        penalties=(),
    )
    with np.errstate(over="ignore", invalid="ignore"):
        res8 = fit_dense_fixed_lambda(
            family, layout8, y8, plan8, np.zeros((5, 5)), initial=np.zeros(5), chunk_size=2
        )
    assert res8.converged
    assert np.all(np.isfinite(res8.terminal_data_curvature))
    assert float(res8.terminal_data_curvature[0, 1]) == 2.0**-53
    assert res8.terminal_curvature.rank == 3

    # 2. Selective PassTables release: releasing an exceeding pair leaves safe pairs intact.
    pt = algebra.PassTables(1 << 20)
    pt.reserve((0, 0, 1), loc_a, loc_b)
    pt.reserve((2, 0, 1), sc_a, sc_b)
    assert not pt.empty
    pt.add((0, 0, 1), loc_a, loc_b, np.full(n, 2.0**-56), algebra._BlockWeightCache(None))
    pt.add((2, 0, 1), sc_a, sc_b, np.full(n, 2.0), algebra._BlockWeightCache(None))
    released = pt.drain_exceeding(lambda key, _exp: key == (2, 0, 1))
    assert [entry[0] for entry in released] == [(2, 0, 1)]
    assert not pt.empty
    remaining = pt.drain()
    assert [entry[0] for entry in remaining] == [(0, 0, 1)]
    assert pt.empty

    # 3. _active_basis_bounds, _group_factor_exps, and PassTables.reserve stay within < 1 MiB
    #    for wide bases with contiguous and non-contiguous inactive bins (crosses 64 KiB chunks).
    for n_act, width, exp in [(65_536, 256, 0), (8_192, 2_048, -510)]:
        codes = np.arange(n_act, dtype=np.intp)
        basis = np.broadcast_to(np.float64(2.0**exp), (n_act + 1, width))
        g = DiscretizedSSPGroupMatrix(basis, np.full((width, 1), 2.0**-exp / width), codes)
        partner = DiscretizedSSPGroupMatrix(np.ones((1, 1)), np.ones((1, 1)), np.zeros_like(codes))

        def _reserve(left, right):
            tables = algebra.PassTables(1 << 20)
            tables.reserve((0, 0, 1), left, right)
            assert len(tables._entries) == 1

        scan_peak, _ = own_traced_peak(assembly._group_factor_exps, g)
        res_peak, _ = own_traced_peak(_reserve, g, partner)
        assert scan_peak < 1 << 20
        assert res_peak < 1 << 20

    # Non-contiguous active indices cross _active_basis_bounds's 64 KiB chunk boundary and
    # pick up an exponent change on the final chunk without materializing B[active].
    non_contig_B = np.full((128, 256), 2.0**-10, dtype=np.float64)
    non_contig_B[64, :] = 2.0**500  # inactive row (must be ignored)
    non_contig_B[127, 0] = 2.0**12  # final chunk active row (must be observed)
    non_contig_active = np.array([i for i in range(128) if i != 64], dtype=np.intp)
    peak_nc, bounds_nc = own_traced_peak(
        algebra._active_basis_bounds, non_contig_B, non_contig_active
    )
    assert bounds_nc == (-10, 13, True)
    assert peak_nc < 1 << 18


def test_joint_pass_table_equilibrated_projection_round24(monkeypatch):
    """Projected joint-table contractions stay exact across extreme exponent spans.

    Covers Round 23 Cases F & G (both fail on master and on 884811df1) plus
    intermediate overflow, mixed-span histograms, multi-column mismatched
    scales, and wide-span support rows without reassociating through raw factors.
    """
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import chunks, fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DesignMatrix
    from superglm.types import GroupSlice

    bins0 = np.zeros(4, dtype=np.intp)
    bins2 = np.array([0, 0, 1, 1], dtype=np.intp)
    signs = np.array([-1.0, 1.0, -1.0, 1.0])
    cache = algebra._BlockWeightCache(None, algebra.PassFactors())

    # Round 23 Case G: minima from different cells (both orders return exact 2**-600).
    g_g = DiscretizedSSPGroupMatrix(np.ones((1, 1)), np.array([[2.0**-500]]), bins0)
    h_g = DiscretizedSSPGroupMatrix(
        np.array([[2.0**500], [2.0**400]]), np.array([[2.0**100]]), bins2
    )
    H_g = np.array([[2.0**-1000, 2.0**-600]])
    assert algebra._table_projects(cache, H_g, g_g, h_g)
    assert float(algebra._joint_block("supports", g_g, h_g, H_g, cache)[0, 0]) == 2.0**-600
    assert float(algebra._joint_block("supports", h_g, g_g, H_g.T, cache)[0, 0]) == 2.0**-600

    # Intermediate overflow (S_i=2**600, H=2**600, S_j=2**-600 -> exact 2**600).
    gi_ov = DiscretizedSSPGroupMatrix(np.array([[2.0**600]]), np.array([[1.0]]), bins0)
    gj_ov = DiscretizedSSPGroupMatrix(np.array([[1.0]]), np.array([[2.0**-600]]), bins0)
    with np.errstate(all="raise"):
        assert (
            float(
                algebra._joint_block("supports", gi_ov, gj_ov, np.array([[2.0**600]]), cache)[0, 0]
            )
            == 2.0**600
        )

    # Mixed-span H with negative S_i and positive S_j.
    gi_ms = DiscretizedSSPGroupMatrix(np.array([[2.0**-600], [0.0]]), np.array([[1.0]]), bins2)
    gj_ms = DiscretizedSSPGroupMatrix(
        np.array([[2.0**600, 0.0], [0.0, 2.0**600]]), np.eye(2), bins2
    )
    H_ms = np.array([[2.0**400, 2.0**-500], [0.0, 0.0]])
    with np.errstate(all="raise"):
        assert np.array_equal(
            algebra._joint_block("supports", gi_ms, gj_ms, H_ms, cache),
            np.array([[2.0**400, 2.0**-500]]),
        )

    # Multi-column mismatched scales and wide-span rows.
    gi_mc = DiscretizedSSPGroupMatrix(np.array([[1.0, 2.0**-600]]), np.eye(2), bins0)
    gj_mc = DiscretizedSSPGroupMatrix(np.array([[1.0, 2.0**600]]), np.eye(2), bins0)
    with np.errstate(all="raise"):
        assert np.array_equal(
            algebra._joint_block("supports", gi_mc, gj_mc, np.array([[1.0]]), cache),
            np.array([[1.0, 2.0**600], [2.0**-600, 1.0]]),
        )
    gi_ws = DiscretizedSSPGroupMatrix(np.array([[2.0**-600], [2.0**600]]), np.array([[1.0]]), bins2)
    gj_ws = DiscretizedSSPGroupMatrix(np.array([[2.0**600], [2.0**-600]]), np.array([[1.0]]), bins2)
    H_ws = np.array([[2.0**-500, 0.0], [0.0, 2.0**500]])
    with np.errstate(all="raise"):
        assert float(algebra._joint_block("supports", gi_ws, gj_ws, H_ws, cache)[0, 0]) == 2.0**500

    # Round 23 Case F: projected budget stays projected (no raw overflow), exact 2**1002 & rank 2.
    family = GaussianLS(scale_floor=0.0)
    f_a = DiscretizedSSPGroupMatrix(np.full((2, 1), 2.0**520), np.array([[2.0**-11]]), bins2)
    f_b = DiscretizedSSPGroupMatrix(np.full((2, 1), 2.0**520), np.array([[2.0**-11]]), bins2)
    H_f = np.diag([2.0**-17, 2.0**-17])
    assert algebra._table_projects(cache, H_f, f_a, f_b)
    y_f = signs * 2.0**9
    w_f = resolve_likelihood_weights(
        np.full(4, 2.0**-18), n_observations=4, contract=WeightContract(semantics="prior")
    )
    plan_f = family.bind_likelihood(y_f, w_f, COMPLETE_OBSERVATION)
    layout_f = StackedLayout(
        predictors=(
            PredictorState(
                "location",
                0,
                family.parameters[0].default_link,
                DesignMatrix([f_a, f_b], 4, 2),
                (GroupSlice("a", 0, 1), GroupSlice("b", 1, 2)),
                slice(0, 2),
                None,
                np.zeros(4),
                (),
            ),
            PredictorState(
                "scale",
                1,
                family.parameters[1].default_link,
                DesignMatrix([], 4, 0),
                (),
                slice(2, 3),
                2,
                np.zeros(4),
                (),
            ),
        ),
        n_coefficients=3,
        coefficient_names=("location:a", "location:b", "scale:intercept"),
        term_slices={"location:a": slice(0, 1), "location:b": slice(1, 2)},
        penalties=(),
    )
    for per_chunk in (False, True):
        with monkeypatch.context() as mp:
            if per_chunk:
                mp.setattr(chunks, "contraction_block_rows", lambda n, rb, rows: rows)
            with np.errstate(over="ignore", invalid="ignore"):
                res_f = fit_dense_fixed_lambda(
                    family,
                    layout_f,
                    y_f,
                    plan_f,
                    np.zeros((3, 3)),
                    initial=np.zeros(3),
                    chunk_size=2,
                )
        assert res_f.converged
        assert float(res_f.terminal_data_curvature[0, 1]) == 2.0**1002
        assert res_f.terminal_curvature.rank == 2


@pytest.mark.pins_behaviour
def test_pass_table_pair_isolation_last_binade_and_hole_budget_pins_behaviour(monkeypatch):
    """Pins Round 23 Cases A-E: per-pair splitting, cancellation-safe projection, finite 2**1023
    unused bins, dynamic factor_exp > 1022 admission, and O(1)-scratch budget rejection with a
    hole in the bin codes.
    """
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import chunks, fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.types import GroupSlice

    family = GaussianLS(scale_floor=0.0)
    bins0 = np.zeros(4, dtype=np.intp)
    bins2 = np.array([0, 0, 1, 1], dtype=np.intp)
    signs = np.array([-1.0, 1.0, -1.0, 1.0])

    def _fit_loc(groups, y, w, *, per_chunk=False):
        n, p = len(y), len(groups)
        weights = resolve_likelihood_weights(
            w, n_observations=n, contract=WeightContract(semantics="prior")
        )
        plan = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
        names = tuple(f"location:{c}" for c in "abcd"[:p])
        layout = StackedLayout(
            predictors=(
                PredictorState(
                    "location",
                    0,
                    family.parameters[0].default_link,
                    DesignMatrix(groups, n, p),
                    tuple(GroupSlice(c, i, i + 1) for i, c in enumerate("abcd"[:p])),
                    slice(0, p),
                    None,
                    np.zeros(n),
                    (),
                ),
                PredictorState(
                    "scale",
                    1,
                    family.parameters[1].default_link,
                    DesignMatrix([], n, 0),
                    (),
                    slice(p, p + 1),
                    p,
                    np.zeros(n),
                    (),
                ),
            ),
            n_coefficients=p + 1,
            coefficient_names=(*names, "scale:intercept"),
            term_slices={name: slice(i, i + 1) for i, name in enumerate(names)},
            penalties=(),
        )
        with monkeypatch.context() as mp:
            if per_chunk:
                mp.setattr(chunks, "contraction_block_rows", lambda n_, rb, rows: rows)
            with np.errstate(over="ignore", invalid="ignore"):
                return fit_dense_fixed_lambda(
                    family,
                    layout,
                    y,
                    plan,
                    np.zeros((p + 1, p + 1)),
                    initial=np.zeros(p + 1),
                    chunk_size=2,
                )

    # Case A: an exceeding pair in the same channel does not split unrelated pairs.
    const_a = DiscretizedSSPGroupMatrix(np.array([[2.0**-510]]), np.array([[2.0**510]]), bins0)
    const_b = DiscretizedSSPGroupMatrix(np.array([[2.0**-510]]), np.array([[2.0**510]]), bins0)
    ctr_a = DiscretizedSSPGroupMatrix(
        np.array([[2.0**538], [-(2.0**538)]]), np.array([[2.0**-538]]), bins2
    )
    ctr_b = DiscretizedSSPGroupMatrix(
        np.array([[2.0**538], [-(2.0**538)]]), np.array([[2.0**-538]]), bins2
    )
    for per_chunk in (False, True):
        res_a = _fit_loc(
            [const_a, const_b, ctr_a, ctr_b],
            signs * 2.0**28,
            np.full(4, 2.0**-56),
            per_chunk=per_chunk,
        )
        assert res_a.converged
        assert float(res_a.terminal_data_curvature[0, 1]) == 2.0**-54
        assert res_a.terminal_curvature.rank == 3

    # Case B: projected contraction preserves exact cancellation instead of raw reassociation.
    g_b = DiscretizedSSPGroupMatrix(
        np.array([[2.0**140, 2.0**140], [2.0**80, 0.0], [2.0**-300, 0.0]]),
        np.array([[2.0**-80], [-(2.0**-80)]]),
        np.repeat(np.arange(3), 2),
    )
    h_b = DiscretizedSSPGroupMatrix(
        np.array([[2.0**80], [2.0**410]]),
        np.array([[2.0**-80]]),
        np.array([0, 0, 0, 0, 1, 1], dtype=np.intp),
    )
    H_b = np.array([[3.0, 0.0], [3.0, 0.0], [0.0, 2.0**-700]])
    cache_b = algebra._BlockWeightCache(None, algebra.PassFactors())
    assert algebra._table_projects(cache_b, H_b, g_b, h_b)
    assert float(algebra._joint_block("supports", g_b, h_b, H_b, cache_b)[0, 0]) == 3.0
    res_b = _fit_loc(
        [g_b, h_b], np.tile([-1.0, 1.0], 3), np.repeat(H_b.sum(1) / 2, 2), per_chunk=True
    )
    assert res_b.converged
    assert float(res_b.terminal_data_curvature[0, 1]) == 3.0
    assert res_b.terminal_curvature.rank == 3

    # Case C: unused finite 2**1023 bin stays finite and does not reject reservation.
    for exp in (1022, 1023):
        c1 = DiscretizedSSPGroupMatrix(
            np.array([[2.0**-510], [2.0**exp]]), np.array([[2.0**510]]), bins0
        )
        c2 = DiscretizedSSPGroupMatrix(
            np.array([[2.0**-510], [2.0**exp]]), np.array([[2.0**510]]), bins0
        )
        assert algebra._pass_table(c1, c2) is not None
        for per_chunk in (False, True):
            res_c = _fit_loc([c1, c2], signs * 2.0**28, np.full(4, 2.0**-56), per_chunk=per_chunk)
            assert res_c.converged
            assert float(res_c.terminal_data_curvature[0, 1]) == 2.0**-54
            assert res_c.terminal_curvature.rank == 2

    # Case D: factor_exp > 1022 is still reserved and decided dynamically with actual weights.
    d1 = DiscretizedSSPGroupMatrix(
        np.array([[2.0**-507], [0.0]]),
        np.array([[2.0**1018]]),
        np.array([0, 1, 0, 1], dtype=np.intp),
    )
    d2 = DiscretizedSSPGroupMatrix(
        np.array([[2.0**-508], [0.0]]),
        np.array([[2.0**1019]]),
        np.array([0, 1, 0, 1], dtype=np.intp),
    )
    assert algebra._pass_table(d1, d2) is not None
    for per_chunk in (False, True):
        res_d = _fit_loc(
            [d1, d2],
            np.array([-1.0, -1.0, 1.0, 1.0]) * 2.0**30,
            np.full(4, 2.0**-60),
            per_chunk=per_chunk,
        )
        assert res_d.converged
        assert float(res_d.terminal_data_curvature[0, 1]) == 2.0**963
        assert res_d.terminal_curvature.rank == 2

    # Case E: PassTables.reserve checks byte budget and ordinary full-factor range before scanning.
    algebra._operand_exponent_bounds(np.ones((1, 1)))
    for n_bins in (1 << 20, 1 << 23):
        rows = np.arange(n_bins - 1, dtype=np.intp)
        rows[-1] = n_bins - 1
        g_e = DiscretizedSSPGroupMatrix(np.broadcast_to(1.0, (n_bins, 1)), np.ones((1, 1)), rows)
        other_e = DenseGroupMatrix(np.broadcast_to(1.0, (n_bins - 1, 1)))
        for budget, expect_reserved in ((1 << 20, 0), (1 << 26, 1)):

            def _reserve_hole(b=budget, left=g_e, right=other_e):
                pt = algebra.PassTables(b)
                pt.reserve((0, 0, 1), left, right)
                return len(pt._entries)

            peak, count = own_traced_peak(_reserve_hole)
            assert count == expect_reserved
            assert peak < 1 << 16


@pytest.mark.pins_behaviour
def test_pass_table_round25_equilibration_tabmat_raw_underflow_and_finiteness_pins_behaviour():
    """Pins Round 24 Cases A-F (pass on origin/master, failed on 996bf82bd):
    multi-column wide-span joint and by-bin projected contractions (A, B, F),
    Tabmat diagonal channels under per-pair splitting (C), column-matched raw
    bounds avoiding unnecessary piece underflow (D), and bounded-memory
    finiteness scanning on broadcast bases with 2**-1024 and 2**1023 (E).
    """
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import chunks, fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import (
        CategoricalGroupMatrix,
        DenseGroupMatrix,
        DesignMatrix,
        SparseGroupMatrix,
    )
    from superglm.types import GroupSlice

    def _gaussian_args(groups, w, *, sparse=False, yscale=1.0):
        n = len(w)
        family = GaussianLS(scale_floor=0.0)
        y = np.tile([-1.0, 1.0], n // 2) * yscale
        weights = resolve_likelihood_weights(
            w, n_observations=n, contract=WeightContract(semantics="prior")
        )
        plan = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
        names, slices, terms = [], [], {}
        for g, label in zip(groups, "abcd", strict=False):
            start = len(names)
            term = f"location:{label}"
            names.extend(f"{term}{j}" for j in range(g.shape[1]))
            slices.append(GroupSlice(label, start, len(names)))
            terms[term] = slice(start, len(names))
        p = len(names)
        location = PredictorState(
            "location",
            0,
            family.parameters[0].default_link,
            DesignMatrix(groups, n, p),
            tuple(slices),
            slice(0, p),
            None,
            np.zeros(n),
            (),
        )
        if sparse:
            scale_name = "scale:s"
            terms[scale_name] = slice(p, p + 1)
            scale = PredictorState(
                "scale",
                1,
                family.parameters[1].default_link,
                DesignMatrix([SparseGroupMatrix(np.ones((n, 1)))], n, 1),
                (GroupSlice("s", 0, 1),),
                slice(p, p + 1),
                None,
                np.zeros(n),
                (),
            )
        else:
            scale_name = "scale:intercept"
            scale = PredictorState(
                "scale",
                1,
                family.parameters[1].default_link,
                DesignMatrix([], n, 0),
                (),
                slice(p, p + 1),
                p,
                np.zeros(n),
                (),
            )
        layout = StackedLayout((location, scale), p + 1, (*names, scale_name), terms, ())
        return family, layout, y, plan

    # Case A: multi-column wide-span joint table retains significant cell.
    bins2 = np.array([0, 0, 1, 1], dtype=np.intp)
    S_a = np.array([[2.0**300, 2.0**-800], [0.0, 1.0]])
    H_a = np.diag([2.0**-600, 1.0])
    ga, ha = (DiscretizedSSPGroupMatrix(S_a.copy(), np.eye(2), bins2) for _ in range(2))
    assert (
        float(algebra._joint_block("supports", ga, ha, H_a, algebra._BlockWeightCache(None))[0, 0])
        == 1.0
    )
    for cs in (4, 2):
        res_a = fit_dense_fixed_lambda(
            *_gaussian_args([ga, ha], np.repeat(H_a.diagonal() / 2.0, 2), sparse=True),
            np.zeros((5, 5)),
            initial=np.zeros(5),
            chunk_size=cs,
        )
        assert res_a.converged and res_a.terminal_curvature.rank == 3
        assert float(res_a.terminal_data_curvature[0, 2]) == pytest.approx(
            float(res_a.terminal_data_curvature[0, 0]), rel=1e-12
        )

    # Case B: multi-column wide-span by-bin and joint contractions stay exact.
    S_b = np.array([[1.0, 2.0**-1000], [0.0, 2.0**509]])
    gb = DiscretizedSSPGroupMatrix(S_b, np.eye(2), bins2)
    assert (
        float(algebra._by_bin_block(gb, False, 2.0 * S_b, algebra._BlockWeightCache(None))[0, 0])
        == 2.0
    )
    for partner in (
        DenseGroupMatrix(S_b[bins2]),
        DiscretizedSSPGroupMatrix(S_b.copy(), np.eye(2), bins2),
    ):
        for cs in (4, 2):
            res_b = fit_dense_fixed_lambda(
                *_gaussian_args([gb, partner], np.ones(4), sparse=True),
                np.zeros((5, 5)),
                initial=np.zeros(5),
                chunk_size=cs,
            )
            assert res_b.converged and res_b.terminal_curvature.rank == 3
            assert float(res_b.terminal_data_curvature[0, 2]) == 2.0

    # Case C: Tabmat ordinary partition is not double-counted when a pair splits.
    n_c = 50_000
    X_c = np.zeros((n_c, 3))
    X_c[0, :2] = 2.0**505
    groups_c = [
        DenseGroupMatrix(X_c[:, :1].copy()),
        DenseGroupMatrix(X_c[:, 1:].copy()),
        CategoricalGroupMatrix(np.arange(n_c) % 101, 101),
    ]
    w_c = np.ones(n_c)
    w_c[:2] = [2.0**-1010, 2.0]
    args_c = _gaussian_args(groups_c, w_c)
    for cs in (n_c, n_c // 2):
        geom_c = chunks.assemble_chunked_geometry(
            *args_c,
            np.zeros(105),
            penalty=np.zeros((105, 105)),
            chunk_size=cs,
            curvature_source="observed",
        )
        np.testing.assert_array_equal(geom_c.data_curvature[:2, :2], np.ones((2, 2)))

    # Case D: column-matched raw bounds avoid splitting low-weight blocks into underflowing pieces.
    bins_d = np.array([0, 0, 0, 0, 1, 1], dtype=np.intp)
    w_d = np.full(6, 2.0**-56)
    for b_exp in (30, 510):
        groups_d = [
            DiscretizedSSPGroupMatrix(
                np.diag([2.0**-510, 2.0**b_exp]), np.array([[2.0**510], [2.0**-b_exp]]), bins_d
            )
            for _ in range(2)
        ]
        for sparse, cs in ((False, 6), (False, 2), (True, 2)):
            res_d = fit_dense_fixed_lambda(
                *_gaussian_args(groups_d, w_d, sparse=sparse, yscale=2.0**28),
                np.zeros((3, 3)),
                initial=np.zeros(3),
                chunk_size=cs,
            )
            assert res_d.converged and res_d.terminal_curvature.rank == 2
            assert float(res_d.terminal_data_curvature[0, 1]) == 6.0 * 2.0**-56

    # Case E: _has_nonfinite never allocates a full basis mask on broadcast/wide bases.
    algebra._operand_exponent_bounds(np.ones((1, 1)))
    n_e = 65_536
    for width in (256, 1024):
        for e_min in (-1023, -1024):
            col = np.ones(n_e)
            col[-2:] = [2.0**e_min, 2.0**1023]
            ge = DiscretizedSSPGroupMatrix(
                np.broadcast_to(col[:, None], (n_e, width)),
                np.full((width, 1), 1.0 / width),
                np.zeros(4, dtype=np.intp),
            )
            me = DenseGroupMatrix(np.ones((4, 1)))

            def _reserve_e(left=ge, right=me):
                pt = algebra.PassTables(1 << 20)
                pt.reserve((0, 0, 1), left, right)
                return len(pt._entries)

            peak_e, count_e = own_traced_peak(_reserve_e)
            assert count_e == 1
            assert peak_e < 1 << 19

    # Cross the 64 KiB chunk boundary in both _has_nonfinite and _active_column_matched_exp.
    contig_fin = np.ones((512, 256), dtype=np.float64)
    contig_fin[0, 0] = 2.0**-1024
    contig_fin[-1, -1] = 2.0**1023
    peak_hf, has_nf = own_traced_peak(algebra._has_nonfinite, contig_fin, -1024, 1024)
    assert not has_nf and peak_hf < 1 << 18
    contig_fin[-1, -1] = np.inf
    assert algebra._has_nonfinite(contig_fin, -1024, 1024)

    cm_B = np.full((128, 256), 2.0**-500, dtype=np.float64)
    cm_B[64, :] = 2.0**500  # inactive row (ignored)
    cm_B[127, 255] = 2.0**10  # active final-chunk entry paired with R[255]
    cm_R = np.full((256, 1), 2.0**500, dtype=np.float64)
    cm_R[255, 0] = 2.0**-8
    cm_mask = np.ones(128, dtype=np.bool_)
    cm_mask[64] = False
    peak_cm, exp_cm = own_traced_peak(algebra._active_column_matched_exp, cm_B, cm_R, cm_mask, 8)
    assert exp_cm == 12 and peak_cm < 1 << 18

    # Case F: second matmul in multi-column joint contraction stays exact without underflow.
    t_f = 2.0**-1000
    S_f = np.array([[2.0**350, 1.0, 0.0], [0.0, t_f, 1.0], [0.0, 1.0, t_f]])
    H_f = np.diag([2.0**-700, 1.0, 1.0])
    bins_f = np.repeat(np.arange(3, dtype=np.intp), 2)
    gf, hf = (DiscretizedSSPGroupMatrix(S_f.copy(), np.eye(3), bins_f) for _ in range(2))
    assert (
        float(algebra._joint_block("supports", gf, hf, H_f, algebra._BlockWeightCache(None))[0, 0])
        == 1.0
    )
    for cs in (6, 2):
        res_f = fit_dense_fixed_lambda(
            *_gaussian_args([gf, hf], np.repeat(H_f.diagonal() / 2.0, 2), sparse=True),
            np.zeros((7, 7)),
            initial=np.zeros(7),
            chunk_size=cs,
        )
        assert res_f.converged and res_f.terminal_curvature.rank == 4
        assert float(res_f.terminal_data_curvature[0, 3]) == pytest.approx(
            float(res_f.terminal_data_curvature[0, 0]), rel=1e-12
        )


def test_pass_table_mixed_projection_uncancelled_raw_bound_and_equilibration():
    """Round 25 Case C: cancelled projected bound never underestimates raw intermediates when a partner forces raw contraction."""
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DesignMatrix, SparseGroupMatrix
    from superglm.types import GroupSlice

    z = np.zeros(8, dtype=np.intp)
    g = DiscretizedSSPGroupMatrix(
        np.array([[2.0**200, 2.0**200, 1.0]]), np.array([[2.0**221], [-(2.0**221)], [1.0]]), z
    )
    h = DiscretizedSSPGroupMatrix(
        np.array([[2.0**600, 2.0**-600]]), np.array([[2.0**-600], [0.0]]), z
    )
    bg = algebra._support_table_bounds(g)
    bh = algebra._support_table_bounds(h)
    assert bg is not None and bh is not None
    assert bg[0] is True and bg[1] == 1 and bg[3] >= 423
    pt = algebra._pass_table(g, h)
    assert pt is not None and pt[4] >= 1024
    for mass in (2.0, 8.0):
        cross = float(
            algebra._joint_block(
                "supports", g, h, np.array([[mass]]), algebra._BlockWeightCache(None)
            )[0, 0]
        )
        assert cross == mass

    family = GaussianLS(scale_floor=0.0)
    y = np.tile(np.array([-1.0, 1.0]), 4)
    w = resolve_likelihood_weights(
        np.ones(8), n_observations=8, contract=WeightContract(semantics="prior")
    )
    plan = family.bind_likelihood(y, w, COMPLETE_OBSERVATION)
    for sparse in (False, True):
        loc = PredictorState(
            "location",
            0,
            family.parameters[0].default_link,
            DesignMatrix([g, h], 8, 2),
            (GroupSlice("a", 0, 1), GroupSlice("b", 1, 2)),
            slice(0, 2),
            None,
            np.zeros(8),
            (),
        )
        scale = PredictorState(
            "scale",
            1,
            family.parameters[1].default_link,
            DesignMatrix([SparseGroupMatrix(np.ones((8, 1)))] if sparse else [], 8, int(sparse)),
            (GroupSlice("s", 0, 1),) if sparse else (),
            slice(2, 3),
            None if sparse else 2,
            np.zeros(8),
            (),
        )
        terms = {"location:a": slice(0, 1), "location:b": slice(1, 2)}
        if sparse:
            terms["scale:s"] = slice(2, 3)
        layout = StackedLayout(
            (loc, scale),
            3,
            ("location:a", "location:b", "scale:s" if sparse else "scale:intercept"),
            terms,
            (),
        )
        res = fit_dense_fixed_lambda(
            family, layout, y, plan, np.zeros((3, 3)), initial=np.zeros(3), chunk_size=2
        )
        assert res.converged and res.terminal_curvature.rank == 2
        assert float(res.terminal_data_curvature[0, 1]) == 8.0


@pytest.mark.pins_behaviour
def test_pass_table_round26_raw_fallback_and_bounded_scratch_pins_behaviour():
    """Control: pins Round 25 Cases A, B, D, E, F against f7bce9d4 regressions while crossing chunk boundaries.

    Pins:
    A. Joint raw fallback after block splitting preserves 2**-1075 pieces (cross 6 * 2**-56, rank 2).
    B. By-bin raw fallback after block splitting preserves 2**-1075 pieces (cross 6 * 2**-56, rank 3).
    D. Broadcast transform row maxima stay O(1) memory during PassTables.reserve (< 64 KiB for 2048x2048).
    E. Sparse active bin selection stays O(1) memory during PassTables.reserve (< 64 KiB for 2**23 bins).
    F. Tiled Tier-2/Tier-3 joint table contraction stays bounded (< 1 MiB scratch on an 8 MiB table).
    Also crosses the 64 KiB chunk boundaries of _row_col_nonzero_2d, _row_abs_max_2d, and _bilinear_mantissa_exp.
    """
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix, SparseGroupMatrix
    from superglm.types import GroupSlice

    family = GaussianLS(scale_floor=0.0)

    def run_6(groups, *, sparse: bool, cs: int):
        k, m = (g.shape[1] for g in groups)
        p = k + m
        y = np.tile(np.array([-1.0, 1.0]), 3) * 2.0**28
        w = resolve_likelihood_weights(
            np.full(6, 2.0**-56), n_observations=6, contract=WeightContract(semantics="prior")
        )
        plan = family.bind_likelihood(y, w, COMPLETE_OBSERVATION)
        loc = PredictorState(
            "location",
            0,
            family.parameters[0].default_link,
            DesignMatrix(groups, 6, p),
            (GroupSlice("a", 0, k), GroupSlice("b", k, p)),
            slice(0, p),
            None,
            np.zeros(6),
            (),
        )
        scale = PredictorState(
            "scale",
            1,
            family.parameters[1].default_link,
            DesignMatrix([SparseGroupMatrix(np.ones((6, 1)))] if sparse else [], 6, int(sparse)),
            (GroupSlice("s", 0, 1),) if sparse else (),
            slice(p, p + 1),
            None if sparse else p,
            np.zeros(6),
            (),
        )
        names = tuple(f"location:a{i}" for i in range(k)) + tuple(
            f"location:b{i}" for i in range(m)
        )
        terms = {"location:a": slice(0, k), "location:b": slice(k, p)}
        if sparse:
            terms["scale:s"] = slice(p, p + 1)
        layout = StackedLayout(
            (loc, scale), p + 1, (*names, "scale:s" if sparse else "scale:intercept"), terms, ()
        )
        return fit_dense_fixed_lambda(
            family,
            layout,
            y,
            plan,
            np.zeros((p + 1, p + 1)),
            initial=np.zeros(p + 1),
            chunk_size=cs,
        )

    bins = np.array([0, 0, 0, 0, 1, 1], dtype=np.intp)
    # Case A: joint raw fallback after block splitting at b=538.
    groups_a = [
        DiscretizedSSPGroupMatrix(
            np.diag([2.0**-510, 2.0**538]), np.array([[2.0**510], [2.0**-538]]), bins
        )
        for _ in range(2)
    ]
    for sparse, cs in ((False, 6), (False, 2), (True, 2)):
        res_a = run_6(groups_a, sparse=sparse, cs=cs)
        assert res_a.converged and res_a.terminal_curvature.rank == 2
        assert res_a.terminal_curvature.certified is True
        assert float(res_a.terminal_data_curvature[0, 1]) == 6.0 * 2.0**-56

    # Case B: by-bin raw fallback after block splitting at (-1020, 1000).
    g_b = DiscretizedSSPGroupMatrix(
        np.diag([2.0**-1020, 2.0**1000]), np.array([[2.0**1020], [2.0**-1000]]), bins
    )
    h_b = DenseGroupMatrix(np.column_stack([np.ones(6), bins * 2.0**77]))
    for sparse, cs in ((False, 6), (False, 2), (True, 2)):
        res_b = run_6([g_b, h_b], sparse=sparse, cs=cs)
        assert res_b.converged and res_b.terminal_curvature.rank == 3
        assert float(res_b.terminal_data_curvature[0, 1]) == 6.0 * 2.0**-56

    # Case D: broadcast R_inv row maxima stay O(1) memory during PassTables.reserve.
    algebra._operand_exponent_bounds(np.ones((1, 1)))
    m2 = DenseGroupMatrix(np.ones((2, 1)))
    gd = DiscretizedSSPGroupMatrix(
        np.broadcast_to(2.0**1010, (1, 2048)),
        np.broadcast_to(2.0**-1010, (2048, 2048)),
        np.zeros(2, dtype=np.intp),
    )

    def _reserve_d():
        pt = algebra.PassTables(8)
        pt.reserve((0, 0, 1), gd, m2)
        return len(pt._entries)

    peak_d, count_d = own_traced_peak(_reserve_d)
    assert count_d == 1 and peak_d < 64 << 10

    # Case E: active selector avoids bin-sized bool masks and reversed copies.
    ge = DiscretizedSSPGroupMatrix(
        np.broadcast_to(2.0**256, (1 << 23, 1)),
        np.array([[2.0**-256]]),
        np.zeros(2, dtype=np.intp),
    )

    def _reserve_e():
        pt = algebra.PassTables(8 << 23)
        pt.reserve((0, 0, 1), ge, m2)
        return len(pt._entries)

    peak_e, count_e = own_traced_peak(_reserve_e)
    assert count_e == 1 and peak_e < 64 << 10

    # Case F: tiled Tier-2 & Tier-3 contraction stays < 1 MiB scratch on an 8 MiB table,
    # simultaneously crossing the 64 KiB chunk boundaries of _row_col_nonzero_2d and _bilinear_mantissa_exp.
    n_f = 1024
    bins_f = np.tile(np.arange(n_f, dtype=np.intp), 4)
    w_f = np.full(len(bins_f), 0.25)
    w_f[::n_f] *= 2.0**-700
    for exponent, expected in ((-5, 1022.0009765625), (-1000, 1022.0)):
        S_f = np.ones((n_f, 1))
        S_f[-1] = 2.0**exponent
        gf, hf = (DiscretizedSSPGroupMatrix(S_f.copy(), np.ones((1, 1)), bins_f) for _ in range(2))
        pts_f = []
        for _ in range(3):
            pt_f = algebra.PassTables(8 * n_f * n_f)
            pt_f.reserve((0, 0, 1), gf, hf)
            assert pt_f.add((0, 0, 1), gf, hf, w_f, algebra._BlockWeightCache(None))
            pts_f.append(pt_f)
        it_f = iter(pts_f)
        peak_f, contracted = own_traced_peak(
            lambda: tuple(next(it_f).contracted(algebra.PassFactors()))
        )
        ((_, G_f),) = contracted
        assert all(pt.empty for pt in pts_f)
        assert float(G_f[0, 0]) == expected
        assert peak_f < 1 << 20

    # Cross the 64 KiB chunk boundary in _row_abs_max_2d directly (contiguous + wide).
    rm_arr = np.ones((128, 256), dtype=np.float64)
    rm_arr[127, 255] = 42.0
    peak_rm, rm_out = own_traced_peak(algebra._row_abs_max_2d, rm_arr)
    assert float(rm_out[127]) == 42.0 and float(rm_out[0]) == 1.0 and peak_rm < 1 << 18


def test_pass_table_round27_projected_subnormal_and_portable_cancellation():
    """Round 27 Cases D & J: projected joint preserves representable subnormal sums and portable cancellation."""
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DesignMatrix, SparseGroupMatrix
    from superglm.types import GroupSlice

    family = GaussianLS(scale_floor=0.0)

    def _fit_pair(g, h, w, cs, *, sparse=False):
        n = len(w)
        k, m = g.shape[1], h.shape[1]
        p = k + m
        loc = PredictorState(
            "location",
            0,
            family.parameters[0].default_link,
            DesignMatrix([g, h], n, p),
            (GroupSlice("a", 0, k), GroupSlice("b", k, p)),
            slice(0, p),
            None,
            np.zeros(n),
            (),
        )
        scale = PredictorState(
            "scale",
            1,
            family.parameters[1].default_link,
            DesignMatrix([SparseGroupMatrix(np.ones((n, 1)))] if sparse else [], n, int(sparse)),
            (GroupSlice("s", 0, 1),) if sparse else (),
            slice(p, p + 1),
            None if sparse else p,
            np.zeros(n),
            (),
        )
        names = tuple(f"location:a{i}" for i in range(k)) + tuple(
            f"location:b{i}" for i in range(m)
        )
        terms = {"location:a": slice(0, k), "location:b": slice(k, p)}
        if sparse:
            terms["scale:s"] = slice(p, p + 1)
        layout = StackedLayout(
            (loc, scale), p + 1, (*names, "scale:s" if sparse else "scale:intercept"), terms, ()
        )
        y = np.tile(np.array([-1.0, 1.0]), n // 2)
        weights = resolve_likelihood_weights(
            w, n_observations=n, contract=WeightContract(semantics="prior")
        )
        plan = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
        return fit_dense_fixed_lambda(
            family,
            layout,
            y,
            plan,
            np.zeros((p + 1, p + 1)),
            initial=np.zeros(p + 1),
            chunk_size=cs,
        )

    # Case D: projected joint must guard final product underflow (2**-538 * 2**-538 summed over 8 bins = 2**-1073).
    bins_d = np.arange(8, dtype=np.intp)
    gd, hd = (
        DiscretizedSSPGroupMatrix(np.ones((8, 1)), np.array([[2.0**-538]]), bins_d)
        for _ in range(2)
    )
    expected_d = 2.0**-1073
    assert (
        float(
            algebra._joint_block("supports", gd, hd, np.eye(8), algebra._BlockWeightCache(None))[
                0, 0
            ]
        )
        == expected_d
    )
    assert float(algebra._cross_gram(gd, hd, np.ones(8))[0, 0]) == expected_d
    for cs, sparse in ((8, False), (4, True)):
        res_d = _fit_pair(gd, hd, np.ones(8), cs, sparse=sparse)
        assert res_d.converged and res_d.terminal_curvature.rank == 2
        assert res_d.terminal_curvature.certified is True
        assert float(res_d.terminal_data_curvature[0, 1]) == expected_d

    # Case J: portable exact cancellation across active-slice and full projection on extreme factors.
    z4 = np.zeros(4, dtype=np.intp)
    H_j = np.diag([4.0, 0.0])
    for pos, exp_val in ((2, 0), (1, 200)):
        B_j = np.array([[2.0**350, 2.0**350, 2.0**350, 0.0], [0.0, 0.0, 0.0, 2.0**508]])
        R_j = np.array([[2.0**100], [-(2.0**100)], [-(2.0**100)], [1.0]])
        B_j[0, pos] = 2.0**exp_val
        R_j[pos, 0] = 1.0
        gj = DiscretizedSSPGroupMatrix(B_j, R_j, z4)
        hj = DiscretizedSSPGroupMatrix(np.array([[2.0**exp_val], [2.0**510]]), np.ones((1, 1)), z4)
        pt_j = algebra._pass_table(gj, hj)
        assert pt_j is not None and pt_j[4] >= 2 * exp_val
        expected_j = 2.0 ** (2 * exp_val + 2)
        assert (
            float(
                algebra._joint_block("supports", gj, hj, H_j, algebra._BlockWeightCache(None))[0, 0]
            )
            == expected_j
        )
        assert float(algebra._cross_gram(gj, hj, np.ones(4))[0, 0]) == expected_j
        for cs, sparse in ((4, False), (2, True)):
            res_j = _fit_pair(gj, hj, np.ones(4), cs, sparse=sparse)
            assert res_j.converged and res_j.terminal_curvature.rank == 2
            assert float(res_j.terminal_data_curvature[0, 1]) == expected_j

    # Column-permutation invariance for 3-term extreme cancellation (ARM64/x86-64 parity).
    for perm in ((0, 1, 2), (0, 2, 1), (2, 0, 1)):
        B_p = np.array([[2.0**200, 2.0**200, 1.0]])[:, list(perm)]
        R_p = np.array([[2.0**221], [-(2.0**221)], [1.0]])[list(perm), :]
        gp = DiscretizedSSPGroupMatrix(B_p, R_p, z4)
        bp = algebra._support_table_bounds(gp)
        assert bp is not None and bp[0] is True and bp[1] == 1
        assert float(algebra._safe_support_projection(B_p, R_p)[0, 0]) == 1.0


@pytest.mark.pins_behaviour
def test_pass_table_round27_raw_cancellation_split_and_bounded_scratch_pins_behaviour():
    """Pin Round 27 raw-joint cancellation (A), projected pair-split (B), by-bin early release (C),
    and bounded tiled scratch & chunk boundaries across E-I, tile controls, and streaming dot products.
    """
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix, SparseGroupMatrix
    from superglm.types import GroupSlice

    family = GaussianLS(scale_floor=0.0)

    def _fit_pair(g, h, w, cs, *, sparse=False, yscale=1.0):
        n = len(w)
        k, m = g.shape[1], h.shape[1]
        p = k + m
        loc = PredictorState(
            "location",
            0,
            family.parameters[0].default_link,
            DesignMatrix([g, h], n, p),
            (GroupSlice("a", 0, k), GroupSlice("b", k, p)),
            slice(0, p),
            None,
            np.zeros(n),
            (),
        )
        scale = PredictorState(
            "scale",
            1,
            family.parameters[1].default_link,
            DesignMatrix([SparseGroupMatrix(np.ones((n, 1)))] if sparse else [], n, int(sparse)),
            (GroupSlice("s", 0, 1),) if sparse else (),
            slice(p, p + 1),
            None if sparse else p,
            np.zeros(n),
            (),
        )
        names = tuple(f"location:a{i}" for i in range(k)) + tuple(
            f"location:b{i}" for i in range(m)
        )
        terms = {"location:a": slice(0, k), "location:b": slice(k, p)}
        if sparse:
            terms["scale:s"] = slice(p, p + 1)
        layout = StackedLayout(
            (loc, scale), p + 1, (*names, "scale:s" if sparse else "scale:intercept"), terms, ()
        )
        y = np.tile(np.array([-1.0, 1.0]), n // 2) * yscale
        weights = resolve_likelihood_weights(
            w, n_observations=n, contract=WeightContract(semantics="prior")
        )
        plan = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
        return fit_dense_fixed_lambda(
            family,
            layout,
            y,
            plan,
            np.zeros((p + 1, p + 1)),
            initial=np.zeros(p + 1),
            chunk_size=cs,
        )

    # Case A: raw joint preserves per-group cancellation for both signs.
    z4 = np.zeros(4, dtype=np.intp)
    b_a, t_a = 2.0**52, 2.0**-27
    ga = DiscretizedSSPGroupMatrix(
        np.array([[b_a, t_a * b_a, (1.0 + t_a) * b_a, 1.0]]),
        np.array([[1.0], [1.0], [-1.0], [1.0]]),
        z4,
    )
    for sign in (1, -1):
        ha = DiscretizedSSPGroupMatrix(
            np.array([[1.0, 1.0, 2.0**-700, 2.0**-300]]),
            np.array([[1.0 + sign * t_a], [-sign * t_a], [1.0], [-(2.0**-400)]]),
            z4,
        )
        assert (
            float(
                algebra._joint_block(
                    "supports", ga, ha, np.array([[4.0]]), algebra._BlockWeightCache(None)
                )[0, 0]
            )
            == 4.0
        )
        assert float(algebra._cross_gram(ga, ha, np.ones(4))[0, 0]) == 4.0
        for cs, sparse in ((4, False), (2, True)):
            res_a = _fit_pair(ga, ha, np.ones(4), cs, sparse=sparse)
            assert res_a.converged and res_a.terminal_curvature.rank == 2
            assert float(res_a.terminal_data_curvature[0, 1]) == 4.0

    # Case B: projected buffered pair never splits on annihilated raw columns.
    z8 = np.zeros(8, dtype=np.intp)
    gb, hb = (
        DiscretizedSSPGroupMatrix(np.array([[2.0**509, 1.0]]), np.array([[0.0], [2.0**-538]]), z8)
        for _ in range(2)
    )
    for cs in (8, 4, 2):
        res_b = _fit_pair(gb, hb, np.ones(8), cs)
        assert res_b.converged and res_b.terminal_curvature.rank == 2
        assert res_b.terminal_curvature.certified is True
        assert float(res_b.terminal_data_curvature[0, 1]) == 2.0**-1073

    # Case C: by-bin early release keeps projected support matching PassTables.
    bins_c = np.tile(np.array([0, 0, 1, 1, 2, 2], dtype=np.intp), 2)
    gc = DiscretizedSSPGroupMatrix(
        np.array([[2.0**500, 2.0**500, 0.0], [2.0**200, 0.0, 0.0], [0.0, 0.0, 2.0**510]]),
        np.array([[2.0**-200, 0.0], [-(2.0**-200), 0.0], [0.0, 1.0]]),
        bins_c,
    )
    hc = DenseGroupMatrix(np.column_stack([np.ones(12), (bins_c == 2) * 2.0**510]))
    wc = np.where(bins_c == 2, 2.0**-1020, 1.0)
    assert float(algebra._cross_gram(gc, hc, wc)[0, 0]) == 4.0
    for cs in (2, 6):
        res_c = _fit_pair(gc, hc, wc, cs, sparse=True, yscale=np.sqrt(1.5))
        assert res_c.converged and res_c.terminal_curvature.rank == 4
        assert float(res_c.terminal_data_curvature[0, 2]) == 4.0

    # Case E: _active_support_rows chunks bin_idx over 8,192-element boundary in < 64 KiB scratch,
    # placing a required active bin in the final chunk so multi-chunk iteration always runs.
    algebra._operand_exponent_bounds(np.ones((1, 1)))
    bins_e = np.zeros(1 << 16, dtype=np.intp)
    bins_e[-1] = 1
    ge = DiscretizedSSPGroupMatrix(
        np.array([[2.0**256], [2.0**256], [1.0]]), np.array([[2.0**-256]]), bins_e
    )
    he = DenseGroupMatrix(np.broadcast_to(1.0, (len(bins_e), 1)))

    def _reserve_e():
        pt = algebra.PassTables(24)
        pt.reserve((0, 0, 1), ge, he)
        return len(pt._entries)

    peak_e, count_e = own_traced_peak(_reserve_e)
    assert count_e == 1 and peak_e < 64 << 10
    # Also cross the non-zero first offset chunk boundary in _active_support_rows.
    bins_e2 = np.ones(20_000, dtype=np.intp)
    bins_e2[-1] = 2
    ge2 = DiscretizedSSPGroupMatrix(
        np.array([[1.0], [2.0**256], [2.0**256], [1.0]]), np.array([[2.0**-256]]), bins_e2
    )
    assert algebra._active_support_rows(ge2, 4) == slice(1, 3)

    # Case F: wide K > 8,192 crosses _active_column_matched_exp, _safe_support_mantissa_exp, and _active_basis_bounds.
    k_f = 65_537
    gf = DiscretizedSSPGroupMatrix(
        np.broadcast_to(2.0**-256, (1, k_f)),
        np.full((k_f, 1), 2.0**256 / k_f),
        np.array([0, 0], dtype=np.intp),
    )
    hf = DenseGroupMatrix(np.broadcast_to(1.0, (2, 1)))

    def _reserve_f():
        pt = algebra.PassTables(8)
        pt.reserve((0, 0, 1), gf, hf)
        return len(pt._entries)

    peak_f, count_f = own_traced_peak(_reserve_f)
    assert count_f == 1 and peak_f < 1 << 20
    b_wide_idx = np.broadcast_to(2.0**-256, (3, k_f))
    lo_w, hi_w, nz_w = algebra._active_basis_bounds(b_wide_idx, np.array([0, 2], dtype=np.intp))
    exp_lo, exp_hi = algebra._operand_exponent_bounds(np.array([[2.0**-256]]))
    assert nz_w and lo_w == exp_lo and hi_w == exp_hi

    # Case G + tile_controls: zero-copy tiled Tier-2 (n=1025, e=-400), Tier-3 with hole (n=1024, hole=True),
    # and ragged column tiles (m=4097) all stay < 1 MiB and cross _active_2d_exp_bounds / _bilinear_mantissa_exp_split.
    for n_g, exp_g, hole_g, expected_g in (
        (1025, -400, False, 1023.0 + 2.0**-800),
        (1024, -1000, True, 1021.0),
    ):
        bins_g = np.tile(np.arange(n_g, dtype=np.intp), 4)
        S_g = np.ones((n_g, 1))
        S_g[-1] = 2.0**exp_g
        if hole_g:
            S_g[-2] = 0.0
        gg, hg = (DiscretizedSSPGroupMatrix(S_g.copy(), np.ones((1, 1)), bins_g) for _ in range(2))
        w_g = np.full(len(bins_g), 0.25)
        w_g[::n_g] *= 2.0**-700
        pts_g = []
        for _ in range(3):
            pt_g = algebra.PassTables(8 * n_g * n_g)
            pt_g.reserve((0, 0, 1), gg, hg)
            assert pt_g.add((0, 0, 1), gg, hg, w_g, algebra._BlockWeightCache(None))
            pts_g.append(pt_g)
        it_g = iter(pts_g)
        peak_g, contracted_g = own_traced_peak(
            lambda: tuple(next(it_g).contracted(algebra.PassFactors()))
        )
        ((_, G_g),) = contracted_g
        assert all(pt.empty for pt in pts_g)
        assert float(G_g[0, 0]) == expected_g
        assert peak_g < 1 << 20

    # Ragged Tier-3 column boundary (m = 4,097 > 4,096).
    m_rag = 4_097
    A_rag = np.array([[1.0], [2.0**-1000]])
    H_rag = np.ones((2, m_rag))
    H_rag[0, 0] = 2.0**-700
    H_rag[0, -1] = 2.0
    B_rag = np.ones((m_rag, 1))
    B_rag[1, 0] = 2.0**-1000
    v_rag, e_rag = algebra._bilinear_mantissa_exp(A_rag, H_rag, B_rag)
    assert float(np.ldexp(v_rag, e_rag)[0, 0]) == float(m_rag - 1)

    # Case H: tiled _col_pow2_shifts, _contract_raw_by_bin, and _mat_dot_mantissa_exp stay < 1 MiB.
    n_h = 32_768
    gh = DiscretizedSSPGroupMatrix(
        np.full((n_h, 1), 2.0**-1010), np.array([[2.0**1010]]), np.arange(n_h, dtype=np.intp)
    )
    hh = DenseGroupMatrix(np.broadcast_to(1.0, (n_h, 32)))
    pts_h = []
    for _ in range(3):
        pt_h = algebra.PassTables(8 * n_h * 32)
        pt_h.reserve((0, 0, 1), gh, hh)
        assert pt_h.add((0, 0, 1), gh, hh, np.full(n_h, 2.0**-20), algebra._BlockWeightCache(None))
        pts_h.append(pt_h)
    it_h = iter(pts_h)
    peak_h, contracted_h = own_traced_peak(
        lambda: tuple(next(it_h).contracted(algebra.PassFactors()))
    )
    ((_, G_h),) = contracted_h
    assert all(pt.empty for pt in pts_h)
    assert float(G_h[0, 0]) == n_h / (2.0**20)
    assert peak_h < 1 << 20

    # Cross both Tier-2 and Tier-3 row-chunk boundaries in _mat_dot_mantissa_exp directly.
    A_md = np.full((5_000, 1), 2.0**600)
    B_md = np.full((5_000, 1), 2.0**600)
    v_md, e_md = algebra._mat_dot_mantissa_exp(A_md, B_md)
    assert float(np.ldexp(v_md, e_md - 1200)[0, 0]) == 5_000.0
    # Combined centered span 750 + 750 = 1500 > 1022 enters Tier 3 across 4,096-row tiles.
    A_md3 = np.ones((5_000, 1))
    A_md3[0, 0] = 2.0**500
    A_md3[-1, 0] = 2.0**-1000
    B_md3 = np.ones((5_000, 1))
    B_md3[0, 0] = 2.0**-1000
    B_md3[1, 0] = 2.0**500
    v_md3, e_md3 = algebra._mat_dot_mantissa_exp(A_md3, B_md3)
    assert float(np.ldexp(v_md3, e_md3)[0, 0]) == 2.0**500 + 4_998.0

    # Case I: 512-column raw joint stays < 256 KiB scratch eagerly and exact.
    k_i = 512
    gi, hi = (
        DiscretizedSSPGroupMatrix(
            np.tile([2.0**200, 2.0**-900], (1, k_i // 2)),
            np.full((k_i, 1), 2.0**-199 / k_i),
            np.array([0, 0], dtype=np.intp),
        )
        for _ in range(2)
    )
    pts_i = []
    for _ in range(3):
        pt_i = algebra.PassTables(8)
        pt_i.reserve((0, 0, 1), gi, hi)
        assert pt_i.add((0, 0, 1), gi, hi, np.full(2, 0.5), algebra._BlockWeightCache(None))
        pts_i.append(pt_i)
    it_i = iter(pts_i)
    peak_i, contracted_i = own_traced_peak(
        lambda: tuple(next(it_i).contracted(algebra.PassFactors()))
    )
    ((_, G_i),) = contracted_i
    assert all(pt.empty for pt in pts_i)
    assert float(G_i[0, 0]) == 1.0
    assert peak_i < 256 << 10

    # Streaming _exact_dot_mantissa_exp crossing 4,096-element chunks with multi-window cancellation.
    a_ed = np.zeros(10_000, dtype=np.float64)
    b_ed = np.zeros(10_000, dtype=np.float64)
    a_ed[0], b_ed[0] = 2.0**500, 2.0**500
    a_ed[5_000], b_ed[5_000] = -(2.0**500), 2.0**500
    a_ed[9_999], b_ed[9_999] = 2.0**-400, 2.0**-400
    peak_ed, (m_ed, e_ed) = own_traced_peak(algebra._exact_dot_mantissa_exp, a_ed, b_ed)
    assert float(np.ldexp(m_ed, e_ed)) == 2.0**-800
    assert peak_ed < 512 << 10


def test_pass_table_round28_inactive_subnormal_and_wide_raw_scratch():
    """Round 28 Cases A & G: unused subnormal/normal bins keep underflow equilibration and wide raw contraction stays bounded."""
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix, SparseGroupMatrix
    from superglm.types import GroupSlice
    from tests._traced_memory import own_traced_peak

    def _fit_pair(g, h, w, cs, *, sparse=False):
        f = GaussianLS(scale_floor=0.0)
        n = len(w)
        k, m = g.shape[1], h.shape[1]
        p = k + m
        loc = PredictorState(
            "location",
            0,
            f.parameters[0].default_link,
            DesignMatrix([g, h], n, p),
            (GroupSlice("a", 0, k), GroupSlice("b", k, p)),
            slice(0, p),
            None,
            np.zeros(n),
            (),
        )
        scale = PredictorState(
            "scale",
            1,
            f.parameters[1].default_link,
            DesignMatrix([SparseGroupMatrix(np.ones((n, 1)))] if sparse else [], n, int(sparse)),
            (GroupSlice("s", 0, 1),) if sparse else (),
            slice(p, p + 1),
            None if sparse else p,
            np.zeros(n),
            (),
        )
        names = tuple(f"location:a{i}" for i in range(k)) + tuple(
            f"location:b{i}" for i in range(m)
        )
        terms = {"location:a": slice(0, k), "location:b": slice(k, p)}
        if sparse:
            terms["scale:s"] = slice(p, p + 1)
        layout = StackedLayout(
            (loc, scale), p + 1, (*names, "scale:s" if sparse else "scale:intercept"), terms, ()
        )
        y = np.tile([-1.0, 1.0], n // 2)
        weights = resolve_likelihood_weights(
            w, n_observations=n, contract=WeightContract(semantics="prior")
        )
        plan = f.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
        return fit_dense_fixed_lambda(
            f, layout, y, plan, np.zeros((p + 1, p + 1)), initial=np.zeros(p + 1), chunk_size=cs
        )

    # Case A: unused 2**-1022 / 2**-1074 bin never disables underflow protection (joint, by-bin, unit transforms).
    z = np.zeros(4, dtype=np.intp)
    for u in (-1022, -1074):
        for k in (-540, -565):
            g, h = (
                DiscretizedSSPGroupMatrix(
                    np.diag([2.0**k, 2.0**u]), np.array([[2.0**52], [0.5]]), z
                )
                for _ in range(2)
            )
            if k == -565:
                h = DenseGroupMatrix(np.full((4, 1), 2.0**-513))
            expected = 2.0 ** (2 * (k + 52) + 2)
            for sparse, cs in ((False, 4), (True, 2)):
                res = _fit_pair(g, h, np.ones(4), cs, sparse=sparse)
                assert res.converged and res.terminal_curvature.rank == 2
                assert res.terminal_curvature.certified is True
                assert float(res.terminal_data_curvature[0, 1]) == expected
    X_u = np.full((9, 1), 2.0**-538)
    X_u[-1] = 2.0**-1074
    gu, hu = (
        DiscretizedSSPGroupMatrix(X_u.copy(), np.ones((1, 1)), np.arange(8, dtype=np.intp))
        for _ in range(2)
    )
    for sparse, cs in ((False, 8), (True, 4)):
        res_u = _fit_pair(gu, hu, np.ones(8), cs, sparse=sparse)
        assert res_u.converged and res_u.terminal_curvature.rank == 2
        assert res_u.terminal_curvature.certified is True
        assert float(res_u.terminal_data_curvature[0, 1]) == 2.0**-1073

    # Case G (production): eager contraction of wide-basis narrow-solver raw joint avoids K x K scratch.
    algebra._operand_exponent_bounds(np.ones((1, 1)))
    k_g = 2_048
    gg = DiscretizedSSPGroupMatrix(
        np.full((1, k_g), 2.0**-600), np.full((k_g, 1), 2.0**-425), np.zeros(4, dtype=np.intp)
    )
    hg = DiscretizedSSPGroupMatrix(
        np.full((1, k_g), 2.0**400), np.full((k_g, 1), 1.0), np.zeros(4, dtype=np.intp)
    )
    pts_w = []
    for _ in range(3):
        pt_w = algebra.PassTables(8)
        pt_w.reserve((0, 0, 1), gg, hg)
        assert pt_w.add((0, 0, 1), gg, hg, np.full(4, 2.0**98), algebra._BlockWeightCache(None))
        pts_w.append(pt_w)
    it_w = iter(pts_w)
    peak_w, ((_, val_w),) = own_traced_peak(
        lambda: tuple(next(it_w).contracted(algebra.PassFactors()))
    )
    assert all(pt.empty for pt in pts_w)
    assert np.isclose(float(val_w[0, 0]), (k_g * k_g) * 2.0**-525, rtol=1e-12, atol=0.0)
    assert peak_w < 256 << 10


@pytest.mark.pins_behaviour
def test_pass_table_round28_split_window_release_and_scratch_pins_behaviour():
    """Pin Round 28 Cases B, C, D, E, F, H (intact equilibrated pairs, exact windowed expansion, early-release projection, tiled wide R, and linear active-row scan)."""
    import dis
    import sys

    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix, SparseGroupMatrix
    from superglm.types import GroupSlice
    from tests._traced_memory import own_traced_peak

    def _fit_pair(g, h, w, cs, *, sparse=False, yscale=1.0):
        f = GaussianLS(scale_floor=0.0)
        n = len(w)
        k, m = g.shape[1], h.shape[1]
        p = k + m
        loc = PredictorState(
            "location",
            0,
            f.parameters[0].default_link,
            DesignMatrix([g, h], n, p),
            (GroupSlice("a", 0, k), GroupSlice("b", k, p)),
            slice(0, p),
            None,
            np.zeros(n),
            (),
        )
        scale = PredictorState(
            "scale",
            1,
            f.parameters[1].default_link,
            DesignMatrix([SparseGroupMatrix(np.ones((n, 1)))] if sparse else [], n, int(sparse)),
            (GroupSlice("s", 0, 1),) if sparse else (),
            slice(p, p + 1),
            None if sparse else p,
            np.zeros(n),
            (),
        )
        names = tuple(f"location:a{i}" for i in range(k)) + tuple(
            f"location:b{i}" for i in range(m)
        )
        terms = {"location:a": slice(0, k), "location:b": slice(k, p)}
        if sparse:
            terms["scale:s"] = slice(p, p + 1)
        layout = StackedLayout(
            (loc, scale), p + 1, (*names, "scale:s" if sparse else "scale:intercept"), terms, ()
        )
        y = np.tile([-1.0, 1.0], n // 2) * yscale
        weights = resolve_likelihood_weights(
            w, n_observations=n, contract=WeightContract(semantics="prior")
        )
        plan = f.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
        return fit_dense_fixed_lambda(
            f, layout, y, plan, np.zeros((p + 1, p + 1)), initial=np.zeros(p + 1), chunk_size=cs
        )

    # Case B: equilibrated binned-support pair stays intact at cs=2, certifying rank 3 and 2**-1073.
    bins_b = np.repeat([0, 1], [8, 2]).astype(np.intp)
    gb, hb = (
        DiscretizedSSPGroupMatrix(np.diag([1.0, 2.0**509]), np.diag([2.0**-538, 1.0]), bins_b)
        for _ in range(2)
    )
    for cs in (10, 4, 2):
        res_b = _fit_pair(gb, hb, np.ones(10), cs)
        assert res_b.converged and res_b.terminal_curvature.rank == 3
        assert res_b.terminal_curvature.certified is True
        assert float(res_b.terminal_data_curvature[0, 2]) == 2.0**-1073

    # Case C: exact Shewchuk windowed dot preserves unit residual across both window sizes (8, 4096, 4097).
    z = np.zeros(4, dtype=np.intp)
    for k_c, e_c in ((8, 476), (4096, 451), (4097, 451)):
        idx = [0, 1, 2, 4, 3, 5, 6, 7] if k_c == 8 else [0, 32, 1, 2, 33, 65, 34, 66]
        basis = np.zeros((1, k_c))
        trans = np.zeros((k_c, 1))
        basis[0, idx] = [2.0**e_c, 2.0**e_c, 2.0**52 + 1.0, 2.0**52, *([2.0**51] * 4)]
        trans[idx, 0] = [2.0**e_c, -(2.0**e_c), 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
        assert float(np.ldexp(*algebra._exact_dot_mantissa_exp(basis[0], trans[:, 0]))) == 1.0
        gc = DiscretizedSSPGroupMatrix(basis, trans, z)
        hc = DiscretizedSSPGroupMatrix(np.ones((1, 1)), np.ones((1, 1)), z)
        assert float(algebra._cross_gram(gc, hc, np.ones(4))[0, 0]) == 4.0

    # Case D: lower exponent windows survive exact high-window cancellation in projected/raw by-bin and joint.
    n_d = 4_097
    X_d = np.full((n_d, 1), 2.0**-700)
    X_d[0, 0], X_d[1, 0], X_d[-1, 0] = 2.0**500, -(2.0**500), 2.0**-80
    Y_d = np.abs(X_d)
    Y_d[-1, 0] = 1.0
    for proj in (True, False):
        if proj:
            gd = DiscretizedSSPGroupMatrix(X_d, np.ones((1, 1)), np.arange(n_d, dtype=np.intp))
        else:
            b_d = np.zeros((n_d + 1, 2))
            b_d[:n_d, 0] = X_d[:, 0]
            b_d[n_d, 1] = 2.0**-1000
            gd = DiscretizedSSPGroupMatrix(
                b_d, np.array([[1.0], [2.0**-300]]), np.arange(n_d, dtype=np.intp)
            )
        T_d = np.zeros((gd.n_bins, 1))
        T_d[:n_d, 0] = Y_d[:, 0]
        assert float(algebra._cross_gram(gd, DenseGroupMatrix(Y_d), np.ones(n_d))[0, 0]) == 2.0**-80
        assert (
            float(algebra._by_bin_block(gd, False, T_d, algebra._BlockWeightCache(None))[0, 0])
            == 2.0**-80
        )
    Xj = np.array([2.0**500, -(2.0**500), 1.0, 0.5, 2.0**-1000])[:, None]
    Yj = np.array([2.0**500, 1.0, 2.0**-1000])[:, None]
    gj = DiscretizedSSPGroupMatrix(Xj, np.ones((1, 1)), np.arange(5, dtype=np.intp))
    hj = DiscretizedSSPGroupMatrix(Yj, np.ones((1, 1)), np.array([0, 0, 1, 1, 2], dtype=np.intp))
    Hj = np.eye(3)[hj.bin_idx]
    assert float(algebra._cross_gram(gj, hj, np.ones(5))[0, 0]) == 1.5
    assert (
        float(algebra._joint_block("supports", gj, hj, Hj, algebra._BlockWeightCache(None))[0, 0])
        == 1.5
    )

    # Case E: early joint-table release matches projected PassTables on identical columns (2**869).
    n_e = 1_024
    i_e = np.repeat([0, 1, 2], [512, 256, 256]).astype(np.intp)
    j_e = (i_e > 0).astype(np.intp)
    w_e = np.full(n_e, 2.0**-150)
    w_e[:2] = 4.0
    ge = DiscretizedSSPGroupMatrix(
        np.array([[0.0, 0.0, 0.0], [2.0**100, 2.0**100, 2.0**40], [2.0**40, 0.0, 0.0]]),
        np.array([[2.0**465], [-(2.0**465)], [2.0**465]]),
        i_e,
    )
    he = DiscretizedSSPGroupMatrix(np.array([[0.0], [1.0]]), np.array([[2.0**505]]), j_e)
    for cs in (1024, 512, 256):
        res_e = _fit_pair(ge, he, w_e, cs, sparse=True, yscale=np.sqrt(128.0))
        assert res_e.converged
        assert float(res_e.terminal_data_curvature[0, 0]) == 2.0**869
        assert float(res_e.terminal_data_curvature[1, 1]) == 2.0**869
        assert float(res_e.terminal_data_curvature[0, 1]) == 2.0**869

    # Case F: wide broadcast R_inv reservation stays O(1) scratch across p=16..1024.
    algebra._operand_exponent_bounds(np.ones((1, 1)))
    gf = DiscretizedSSPGroupMatrix(
        np.broadcast_to(2.0**200, (1, 4_096)),
        np.broadcast_to(2.0**-212, (4_096, 1_024)),
        np.zeros(4, dtype=np.intp),
    )
    hf = DenseGroupMatrix(np.ones((4, 1)))

    def _reserve_f():
        pt = algebra.PassTables(8)
        pt.reserve((0, 0, 1), gf, hf)
        return len(pt._entries)

    peak_f, count_f = own_traced_peak(_reserve_f)
    assert count_f == 1 and peak_f < 256 << 10

    # Case H: _active_support_rows sums seen mask once (linear work, not once per 8,192 chunk).
    fn_h = algebra._active_support_rows
    sum_lines = {op.positions.lineno for op in dis.get_instructions(fn_h) if op.argval == "sum"}
    calls_h: list[int] = []

    def _trace_h(frame, event, _arg):
        if frame.f_code is fn_h.__code__:
            if event == "line" and frame.f_lineno in sum_lines and "seen" in frame.f_locals:
                calls_h.append(int(frame.f_locals["seen"].size))
            return _trace_h
        return None

    n_h = 65_536
    gh = DiscretizedSSPGroupMatrix(
        np.broadcast_to(2.0**200, (n_h, 1)), np.array([[2.0**-200]]), np.arange(n_h, dtype=np.intp)
    )
    sys.settrace(_trace_h)
    try:
        assert fn_h(gh, n_h) is None
    finally:
        sys.settrace(None)
    assert calls_h == [n_h]


def test_pass_table_round29_tensor_cancellation_subnormal_and_scans_regression() -> None:
    """Round 29 regressions: tensor exponent budget, raw cancellation guard, subnormal rounding,
    post-release histogram retention, asymmetric raw scratch budget, subnormal preservation,
    and single-scan / broadcast-collapse factor bounds.
    """
    import sys
    from collections import Counter

    from superglm._group_matrix import _group_matrix_algebra as algebra
    from superglm.distributional.families.gaussian import GaussianLS
    from superglm.distributional.family import COMPLETE_OBSERVATION
    from superglm.distributional.layout import PredictorState, StackedLayout
    from superglm.distributional.solver import fit_dense_fixed_lambda
    from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
    from superglm.group_matrix import (
        DenseGroupMatrix,
        DesignMatrix,
        DiscretizedSSPGroupMatrix,
        DiscretizedTensorGroupMatrix,
        SparseGroupMatrix,
    )
    from superglm.types import GroupSlice

    def _fit_pair(g, h, cs, *, sparse=False):
        n = g.shape[0]
        family = GaussianLS(scale_floor=0.0)
        loc = PredictorState(
            "location",
            0,
            family.parameters[0].default_link,
            DesignMatrix([g, h], n, 2),
            (GroupSlice("a", 0, 1), GroupSlice("b", 1, 2)),
            slice(0, 2),
            None,
            np.zeros(n),
            (),
        )
        scale = PredictorState(
            "scale",
            1,
            family.parameters[1].default_link,
            DesignMatrix([SparseGroupMatrix(np.ones((n, 1)))] if sparse else [], n, int(sparse)),
            (GroupSlice("s", 0, 1),) if sparse else (),
            slice(2, 3),
            None if sparse else 2,
            np.zeros(n),
            (),
        )
        names = ("location:a", "location:b", "scale:s" if sparse else "scale:intercept")
        terms = {"location:a": slice(0, 1), "location:b": slice(1, 2)}
        if sparse:
            terms["scale:s"] = slice(2, 3)
        layout = StackedLayout((loc, scale), 3, names, terms, ())
        y = np.tile([-1.0, 1.0], n // 2)
        weights = resolve_likelihood_weights(
            np.ones(n), n_observations=n, contract=WeightContract(semantics="prior")
        )
        plan = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
        return fit_dense_fixed_lambda(
            family, layout, y, plan, np.zeros((3, 3)), initial=np.zeros(3), chunk_size=cs
        )

    # Case A: tensor × main keeps default exponent budget so 16-row chunks split instead of overflowing.
    z16 = np.zeros(16, dtype=np.intp)
    ga = DiscretizedSSPGroupMatrix(
        np.array([[2.0**520], [2.0**-504]]), np.array([[2.0**-520]]), z16
    )
    ha = DiscretizedTensorGroupMatrix(
        np.ones((1, 1)),
        np.array([[2.0**500]]),
        z16,
        z16,
        np.array([[2.0**500]]),
        np.array([[2.0**-500]]),
        z16,
        tensor_id=1,
    )
    assert algebra._block_pair_factor_exp(ga, ha) is None
    for cs, sp_flag in ((8, False), (4, False), (2, False), (2, True)):
        res_a = _fit_pair(ga, ha, cs, sparse=sp_flag)
        assert res_a.converged
        assert float(res_a.terminal_data_curvature[0, 0]) == 16.0
        assert float(res_a.terminal_data_curvature[0, 1]) == 16.0

    # Case B: unused 2**-1022 bin cannot bypass cancellation protection in joint or by-bin raw chains.
    bins_b = np.repeat([0, 1], 4).astype(np.intp)
    for u in (-1021, -1022, -1023):
        gb = DiscretizedSSPGroupMatrix(
            np.array([[2.0**60, 2.0**60, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0**u]]),
            np.array([[0.5], [-0.5], [0.5]]),
            bins_b,
        )
        for hb in (
            DiscretizedSSPGroupMatrix(
                np.full((1, 1), 2.0), np.full((1, 1), 0.25), np.zeros(8, dtype=np.intp)
            ),
            DenseGroupMatrix(np.full((8, 1), 0.5)),
        ):
            assert float(algebra._cross_gram(gb, hb, np.ones(8))[0, 0]) == 2.0
            res_b = _fit_pair(gb, hb, 2, sparse=True)
            assert res_b.converged
            assert float(res_b.terminal_data_curvature[0, 1]) == 2.0
    # Cross the 64 KiB tile boundary inside _abs_mat_mul directly.
    a_big = np.full((10_000, 2), -0.5)
    b_big = np.full((10_000, 2), 0.25)
    np.testing.assert_allclose(algebra._abs_mat_mul(a_big, b_big, trans_a=True), 1250.0)

    # Case C: subnormal final rounding preserves exact sticky residual (9 units, not double-rounded 8).
    x_c = float.fromhex("0x1.752e50db3a3a2p-537")
    d = 2.0**-1074
    gc, hc = (
        DiscretizedSSPGroupMatrix(np.array([[x_c]]), np.ones((1, 1)), np.zeros(4, dtype=np.intp))
        for _ in range(2)
    )
    wc = np.ones(4)
    assert (
        float(
            algebra._joint_block(
                "supports", gc, hc, np.array([[4.0]]), algebra._BlockWeightCache()
            )[0, 0]
        )
        == 9.0 * d
    )
    assert float(algebra._cross_gram(gc, hc, wc)[0, 0]) == 9.0 * d
    assert (
        float(algebra._cross_gram(gc, DenseGroupMatrix(np.full((4, 1), x_c)), wc)[0, 0]) == 9.0 * d
    )
    for cs in (4, 2):
        res_c = _fit_pair(gc, hc, cs)
        assert res_c.converged and res_c.terminal_curvature.rank == 2
        assert res_c.terminal_curvature.certified is True
        assert float(res_c.terminal_data_curvature[0, 1]) == 9.0 * d

    # Case D: short post-release chunks stay on equilibrated histogram instead of raw row reassociation.
    n_d = 2_048
    bins_d = np.r_[np.tile([0, 0, 2, 2], 256), np.tile([1, 1, 2, 2], 256)].astype(np.intp)
    B_d = np.zeros((256, 3))
    B_d[:3] = [
        [-(2.0**100), -(2.0**100), 2.0**40],
        [2.0**100, 2.0**100, 2.0**40],
        [2.0**40, 0.0, 0.0],
    ]
    C_d = np.zeros((256, 1))
    C_d[0, 0] = 1.0
    gd = DiscretizedSSPGroupMatrix(B_d, np.array([[2.0**465], [-(2.0**465)], [2.0**465]]), bins_d)
    hd = DiscretizedSSPGroupMatrix(C_d, np.array([[2.0**505]]), np.zeros(n_d, dtype=np.intp))
    unit_d = 2.0**1010
    for cs in (512, 128, 64):
        profile: dict[str, int | float] = {}
        idx = np.arange(n_d - cs, n_d)
        blk = algebra._cross_gram(
            gd.row_subset(idx), hd.row_subset(idx), np.ones(cs), profile=profile
        )
        assert float(blk[0, 0]) == cs * unit_d
        assert profile.get("block_cross_disc_disc_rows_calls", 0) == 0
        res_d = _fit_pair(gd, hd, cs, sparse=True)
        assert res_d.converged
        assert float(res_d.terminal_data_curvature[0, 0]) == 2048.0 * unit_d
        assert float(res_d.terminal_data_curvature[1, 1]) == 2048.0 * unit_d
        assert float(res_d.terminal_data_curvature[0, 1]) == 2048.0 * unit_d

    # Case E: asymmetric joint contraction budgets B_i.T @ H scratch (<< 1 MiB for k=4096, n=1024).
    ge = DiscretizedSSPGroupMatrix(
        np.full((1, 4_096), 2.0**-600),
        np.full((4_096, 1), 2.0**-425),
        np.zeros(1_024, dtype=np.intp),
    )
    he = DiscretizedSSPGroupMatrix(
        np.full((1_024, 1), 2.0**400), np.ones((1, 1)), np.arange(1_024, dtype=np.intp)
    )

    def _run_e():
        pt_e = algebra.PassTables(8 * 1_024)
        pt_e.reserve((0, 0, 1), ge, he)
        assert pt_e.add(
            (0, 0, 1), ge, he, np.full(1_024, 2.0**100), algebra._BlockWeightCache(None)
        )
        return tuple(pt_e.contracted(algebra.PassFactors()))

    peak_e, items_e = own_traced_peak(_run_e)
    assert peak_e < 512 << 10
    assert float(items_e[0][1][0, 0]) == (4_096 * 1_024) * 2.0**-525

    # Case F: subnormal supports preserve representable products symmetrically in joint and by-bin routes.
    for extra in (False, True):
        gf = DiscretizedSSPGroupMatrix(
            np.array([[d], [2.0**-1022]]) if extra else np.array([[d]]),
            np.array([[1.0]]),
            np.zeros(1, dtype=np.intp),
        )
        hf = DiscretizedSSPGroupMatrix(
            np.array([[2.0**42]]), np.array([[1.0]]), np.zeros(1, dtype=np.intp)
        )
        wf = np.array([0.5])
        assert float(algebra._cross_gram(gf, hf, wf)[0, 0]) == 2.0**41 * d
        assert float(algebra._cross_gram(hf, gf, wf)[0, 0]) == 2.0**41 * d
        gf_by = DiscretizedSSPGroupMatrix(gf.B_unique, np.array([[8.0]]), gf.bin_idx)
        assert (
            float(algebra._cross_gram(gf_by, DenseGroupMatrix(np.array([[1.0]])), wf)[0, 0])
            == 4.0 * d
        )

    # Case G: extreme factors scan once on none/local/shared caches and broadcast views collapse before scan.
    for exp_g in (1, 200, 530, 600):
        gg, hg = (
            DiscretizedSSPGroupMatrix(
                np.full((1, 2), 2.0**exp_g),
                np.full((2, 1), 2.0**-exp_g),
                np.zeros(4, dtype=np.intp),
            )
            for _ in range(2)
        )
        wg = np.ones(4)
        fac = (gg.B_unique, gg.R_inv, hg.B_unique, hg.R_inv, wg)
        for cache_g in (
            None,
            algebra._BlockWeightCache(),
            algebra._BlockWeightCache(None, algebra.PassFactors()),
        ):
            calls: Counter[str] = Counter()

            def _trace_g(frame, event, _arg):
                if event == "call" and frame.f_code is algebra._operand_exponent_bounds.__code__:
                    val = frame.f_locals["values"]
                    for key, arr in zip(("Bi", "Ri", "Bj", "Rj", "W"), fac, strict=True):
                        if np.shares_memory(val, arr) and arr.size == val.size:
                            calls[key] += 1

            sys.setprofile(_trace_g)
            try:
                out_g = algebra._cross_gram(gg, hg, wg, cache_g)
            finally:
                sys.setprofile(None)
            assert float(out_g[0, 0]) == 16.0
            assert calls == Counter({"Bi": 1, "Ri": 1, "Bj": 1, "Rj": 1, "W": 1})

    R_bc = np.broadcast_to(2.0**-212, (4_096, 1_024))
    g_bc = DiscretizedSSPGroupMatrix(
        np.broadcast_to(2.0**200, (1, 4_096)), R_bc, np.zeros(4, dtype=np.intp)
    )
    bc_scans: list[tuple[int, ...]] = []

    def _record_bc(frame, event, _arg):
        if event == "call" and frame.f_code is algebra._operand_exponent_bounds.__code__:
            val = frame.f_locals["values"]
            if np.shares_memory(val, R_bc):
                bc_scans.append(val.shape)

    sys.setprofile(_record_bc)
    try:
        algebra.PassTables(8).reserve((0, 0, 1), g_bc, DenseGroupMatrix(np.ones((4, 1))))
    finally:
        sys.setprofile(None)
    assert bc_scans == [(1, 1)]
