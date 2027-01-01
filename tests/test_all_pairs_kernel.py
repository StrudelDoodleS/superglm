"""The row kernel of the all-pairs term against explicit matrices."""

from __future__ import annotations

import subprocess
import sys
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from superglm.all_pairs import passes, row_keys
from superglm.all_pairs.columns import pair_columns
from superglm.all_pairs.kernel import PairKernel, level_table
from tests.all_pairs_reference import explicit_matrix, explicit_pairs, explicit_signs

UNIT_ROUNDOFF = 2.0**-53


def awkward_table(n=400, seed=0):
    """Codes and levels with the shapes that break table code.

    Skewed yes/no columns, a near-copy, an exact copy under other labels, a level nobody has,
    a constant column, a level with one row, ten even bands, and more levels than most rows.
    """
    rng = np.random.default_rng(seed)
    driver = rng.normal(size=n)
    rare = (driver + rng.normal(size=n) > 1.6).astype(np.int64)
    near = np.where(rng.random(n) < 0.97, rare, 1 - rare)
    skewed = np.minimum(rng.geometric(0.6, n) - 1, 4)
    copy = np.array([3, 0, 4, 1, 2])[skewed]
    gap = np.where(rng.random(n) < 0.3, 3, rng.integers(0, 2, n))  # level 2 is empty
    constant = np.zeros(n, np.int64)
    single = np.zeros(n, np.int64)
    single[n // 3] = 1
    bands = np.clip((driver * 2 + 5).astype(np.int64), 0, 9)
    many = rng.integers(0, 40, n)
    codes = np.column_stack([rare, near, skewed, copy, gap, constant, single, bands, many])
    return codes, np.array([2, 2, 5, 5, 4, 1, 2, 10, 40])


def awkward_columns(case, seed=0):
    codes, levels = awkward_table(seed=seed)
    rng = np.random.default_rng(seed + 100)
    weights = scale = None
    if case in ("weights", "everything"):
        weights = rng.gamma(2.0, size=len(codes)) * (rng.random(len(codes)) < 0.8)
    if case in ("scale", "everything"):
        scale = np.triu(rng.gamma(1.0, size=(len(levels), len(levels))), 1)
        scale[0, 7] = scale[2, 8] = 0.0
    if case == "holes":  # half the pairs left out, two columns from all of theirs
        scale = np.triu(rng.random((len(levels),) * 2) < 0.5, 1).astype(float)
        scale[[4, 7]] = scale[:, [4, 7]] = 0.0
    if case in ("unseen", "everything"):
        codes = np.where(rng.random(codes.shape) < 0.05, -1, codes)
    return pair_columns(codes, levels, weights=weights, scale=scale)


def assert_close(actual, expected, columns, explicit):
    """Within the rounding of the explicit sums, by the size of the largest explicit entry."""
    n, width = columns.codes.shape
    bound = 64 * UNIT_ROUNDOFF * n * width * max(np.abs(explicit).max(initial=0.0), 1.0)
    assert actual.shape == expected.shape
    assert np.abs(actual - expected).max(initial=0.0) <= bound


CASES = ["plain", "weights", "scale", "holes", "unseen", "everything"]


@pytest.mark.parametrize("vectors", [1, 5, 16, 35])
@pytest.mark.parametrize("case", CASES)
def test_product_matches_explicit_columns(case, vectors):
    columns = awkward_columns(case)
    rows = np.random.default_rng(1).normal(size=(len(columns.codes), vectors))
    z = explicit_matrix(columns)
    expected = z @ (z.T @ rows)
    kernel = PairKernel(columns)
    assert kernel.n == len(z)
    assert kernel.cells == z.shape[1]
    assert_close(kernel.product(rows), expected, columns, z @ z.T)
    before = rows.copy()
    assert_close(kernel.product(rows[:, 0]), expected[:, 0], columns, z @ z.T)
    np.testing.assert_array_equal(rows, before)


@pytest.mark.parametrize("case", CASES)
def test_signs_match_explicit_columns(case):
    columns = awkward_columns(case)
    z = explicit_matrix(columns)
    signs = explicit_signs(columns, 70, seed=3)
    kernel = PairKernel(columns)
    actual = kernel.signs(70, seed=3)
    assert_close(actual, z @ signs, columns, z)
    # A probe keeps its signs when more are asked for, and another seed gives others.
    np.testing.assert_array_equal(kernel.signs(5, seed=3), actual[:, :5])
    assert not np.allclose(kernel.signs(5, seed=4), actual[:, :5])


def test_signs_depend_on_the_pair_and_cell_only():
    codes, levels = awkward_table()
    order = np.random.default_rng(2).permutation(len(codes))
    base = PairKernel(pair_columns(codes, levels)).signs(8, seed=0)
    shuffled = PairKernel(pair_columns(codes[order], levels)).signs(8, seed=0)
    np.testing.assert_allclose(shuffled, base[order], rtol=0, atol=1e-12)
    # A further column whose pairs are left out changes no other pair's signs.
    wider = np.column_stack([codes, np.arange(len(codes)) % 3])
    scale = np.triu(np.ones((len(levels) + 1,) * 2), 1)
    scale[:, -1] = 0.0
    columns = pair_columns(wider, np.append(levels, 3), scale=scale)
    np.testing.assert_allclose(PairKernel(columns).signs(8, seed=0), base, rtol=0, atol=1e-12)


@pytest.mark.parametrize("vectors", [None, 18])
@pytest.mark.parametrize("case", CASES)
def test_read_matches_explicit_columns_and_ignores_unseen_levels(case, vectors):
    columns = awkward_columns(case)
    rng = np.random.default_rng(5)
    codes, _ = awkward_table(n=150, seed=9)
    codes = np.where(rng.random(codes.shape) < 0.1, -1, codes)
    codes[0] = -1
    a = rng.normal(size=len(columns.codes) if vectors is None else (len(columns.codes), vectors))
    z, z_new = explicit_matrix(columns), explicit_matrix(columns, codes)
    actual = PairKernel(columns).read(a, codes)
    assert_close(actual, z_new @ (z.T @ a), columns, z_new @ z.T)


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("rows", [0, 3])
def test_read_on_no_rows_or_on_the_commonest_levels_alone(rows, threads):
    columns = awkward_columns("unseen")
    a = np.random.default_rng(5).normal(size=(len(columns.codes), 2))
    codes = np.tile(columns.commonest, (rows, 1))
    z, z_new = explicit_matrix(columns), explicit_matrix(columns, codes)
    actual = PairKernel(columns, threads=threads).read(a, codes)
    assert_close(actual, z_new @ (z.T @ a), columns, z_new @ z.T)


@pytest.mark.parametrize("vectors", [None, 18])
@pytest.mark.parametrize("case", CASES)
def test_tables_add_up_to_the_product(case, vectors):
    columns = awkward_columns(case)
    n = len(columns.codes)
    a = np.random.default_rng(6).normal(size=n if vectors is None else (n, vectors))
    kernel, blocks = PairKernel(columns), explicit_pairs(columns)
    total, seen = np.zeros_like(a), set()
    for first, second, table in kernel.tables(a):
        assert table.shape[:2] == (columns.levels[first], columns.levels[second])
        left, right = columns.codes[:, first], columns.codes[:, second]
        both = (left >= 0) & (right >= 0)
        part = np.zeros_like(a)
        part[both] = table[left[both], right[both]]
        block = blocks[first, second]
        assert_close(part, block @ (block.T @ a), columns, block @ block.T)
        total += part
        seen.add((first, second))
    assert seen == set(blocks)
    z = explicit_matrix(columns)
    assert_close(total, kernel.product(a), columns, z @ z.T)


def wide_table(n=3000, seed=0):
    """Thirty correlated columns, enough for several groups and several blocks of rows."""
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, 30)) + rng.normal(size=(n, 3)) @ rng.normal(size=(3, 30))
    levels = np.r_[np.full(15, 2), rng.integers(3, 12, 15)]
    ranks = latent.argsort(0).argsort(0) / n
    return np.minimum(
        (ranks ** rng.uniform(1, 4, 30) * levels).astype(np.int64), levels - 1
    ), levels


def test_same_bits_for_1_2_4_8_threads():
    codes, levels = wide_table()
    columns = pair_columns(codes, levels)
    rng = np.random.default_rng(3)
    rows, new = rng.normal(size=(len(codes), 20)), rng.permuted(codes, axis=0)[:500]
    new[rng.random(new.shape) < 0.02] = -1
    one = PairKernel(columns)
    expected = one.product(rows), one.signs(20, 1), one.read(rows, new)
    for threads in (2, 4, 8):
        kernel = PairKernel(columns, threads=threads)
        actual = kernel.product(rows), kernel.signs(20, 1), kernel.read(rows, new)
        for left, right in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(left, right)


def test_shuffled_rows_agree_to_rounding():
    codes, levels = wide_table()
    rng = np.random.default_rng(4)
    rows, order = rng.normal(size=(len(codes), 7)), rng.permutation(len(codes))
    base = PairKernel(pair_columns(codes, levels)).product(rows)
    moved = PairKernel(pair_columns(codes[order], levels)).product(rows[order])
    size = 64 * UNIT_ROUNDOFF * codes.size * np.abs(base).max()
    assert np.abs(moved - base[order]).max() <= size


def test_same_bits_a_few_keys_at_a_time(monkeypatch):
    codes, levels = wide_table()
    columns = pair_columns(codes, levels)
    rows = np.random.default_rng(3).normal(size=(len(codes), 16))
    expected = PairKernel(columns).product(rows)
    monkeypatch.setattr(passes, "TABLE_BLOCKS", 500)
    monkeypatch.setattr(passes, "VALUE_BLOCKS", 2000)
    np.testing.assert_array_equal(PairKernel(columns, threads=3).product(rows), expected)


def test_renumbered_keys_equal_keys_listed_anew():
    codes, levels = awkward_table()
    columns = pair_columns(codes, levels)
    bundles = row_keys.choose_bundles(columns.codes, columns)
    unseen = np.arange(len(levels)) % 2 == 0
    old = level_table(columns, bundles, np.zeros(len(levels), bool))
    new = level_table(columns, bundles, unseen)
    moved = row_keys.renumbered(row_keys.row_keys(columns.codes, old), old, new)
    fresh = row_keys.row_keys(columns.codes, new)
    for name, expected in vars(fresh).items():
        np.testing.assert_array_equal(getattr(moved, name), expected, err_msg=name)


def test_bundles_from_a_sample_of_rows_give_the_same_product(monkeypatch):
    codes, levels = wide_table()
    columns = pair_columns(codes, levels)
    rows = np.random.default_rng(3).normal(size=(len(codes), 2))
    every = PairKernel(columns)
    monkeypatch.setattr(row_keys, "SAMPLE_ROWS", 250)
    some = PairKernel(columns)
    assert every.visited != some.visited < some.entries
    expected = every.product(rows)
    size = 64 * UNIT_ROUNDOFF * codes.size * np.abs(expected).max()
    assert np.abs(some.product(rows) - expected).max() <= size


def test_joint_codes_too_many_to_look_up_are_sorted(monkeypatch):
    codes, levels = wide_table()
    kernel = PairKernel(pair_columns(codes, levels))
    a = np.random.default_rng(3).normal(size=len(codes))
    expected = kernel.read(a, codes)
    monkeypatch.setattr(row_keys, "LOOKUP_SIZE", 1)
    np.testing.assert_allclose(kernel.read(a, codes), expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("many", [10_000, 70_000])
def test_large_level_count_uses_memory_by_cells(many, threads):
    n = 30_000
    rng = np.random.default_rng(7)
    codes = np.column_stack([rng.integers(0, many, n), rng.random(n) < 0.2]).astype(np.int64)
    columns = pair_columns(codes, [many, 2])
    rows = rng.normal(size=(n, 16))
    PairKernel(columns, threads=threads).product(rows)  # compile outside the measurement
    tracemalloc.start()
    try:
        kernel = PairKernel(columns, threads=threads)
        tracemalloc.reset_peak()
        actual = kernel.product(rows)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert kernel.cells == 2 * many
    assert peak <= kernel.memory(16) < 200e6
    # The pair's table is a sum of rows by level, centred both ways twice.
    shares = [np.bincount(codes[:, c], minlength=k) / n for c, k in enumerate((many, 2))]
    table = np.zeros((many, 2, 16))
    np.add.at(table, (codes[:, 0], codes[:, 1]), rows)
    table -= shares[0][:, None, None] * table.sum(0)
    table -= shares[1][:, None] * table.sum(1, keepdims=True)
    table -= np.einsum("l,lkq->kq", shares[0], table)
    table -= np.einsum("k,lkq->lq", shares[1], table)[:, None]
    assert_close(actual, table[codes[:, 0], codes[:, 1]], columns, np.ones(1))


def test_pairs_left_out_take_no_room():
    """Two copies of a 10,000-level column, whose own pair is no interaction, beside a small one."""
    rng = np.random.default_rng(7)
    ids, few = rng.integers(0, 10_000, 30_000), rng.integers(0, 4, 30_000)
    kernel = PairKernel(pair_columns(np.column_stack([ids, ids, few]), [10_000, 10_000, 4]))
    assert kernel.cells == 2 * 40_000
    assert kernel.memory(16) < 200e6  # first: the product asked for 26 GB
    rows = rng.normal(size=(30_000, 16))
    tracemalloc.start()
    try:
        actual = kernel.product(rows)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= kernel.memory(16)
    once = PairKernel(pair_columns(np.column_stack([ids, few]), [10_000, 4]))
    assert_close(actual, 2.0 * once.product(rows), kernel.columns, np.ones(1))


def uncommon_pairs(columns, codes):
    """Pairs of uncommon levels a row has, over the pairs kept, summed over rows."""
    uncommon = (codes != columns.commonest).astype(np.int64)
    kept = columns.scale > 0
    return int(np.einsum("ia,ab,ib->", uncommon, kept, uncommon, optimize=True))


@pytest.mark.parametrize("case", CASES)
def test_entries_skip_the_commonest_level(case):
    columns = awkward_columns(case)
    kernel = PairKernel(columns)
    assert kernel.entries == uncommon_pairs(columns, columns.codes)
    assert kernel.visited <= kernel.entries or case == "holes"  # pairs left out are read too


def test_joint_levels_cut_the_entries_visited():
    codes, levels = wide_table()
    kernel = PairKernel(pair_columns(codes, levels))
    assert kernel.visited < kernel.entries / 2


def test_zero_weight_rows_change_nothing_else():
    codes, levels = awkward_table()
    keep = np.random.default_rng(8).random(len(codes)) < 0.7
    weights = keep.astype(float)
    codes[np.flatnonzero(~keep)[:3], 3] = 0  # breaks the exact copy on dropped rows only
    full = pair_columns(codes, levels, weights=weights)
    part = pair_columns(codes[keep], levels)
    for name in ("shares", "commonest", "scale"):
        np.testing.assert_array_equal(getattr(full, name), getattr(part, name))
    rows = np.random.default_rng(9).normal(size=(len(codes), 4)) * weights[:, None]
    actual = PairKernel(full).product(rows)[keep]
    expected = PairKernel(part).product(rows[keep])
    assert_close(actual, expected, full, np.ones(1))


def test_exact_copies_are_left_out_and_near_copies_kept():
    codes, levels = awkward_table()
    columns = pair_columns(codes, levels)
    assert columns.scale[2, 3] == 0
    assert columns.scale[0, 1] == 1
    assert not np.tril(columns.scale).any()


@pytest.mark.parametrize("columns_left", [0, 1, 2])
def test_no_pairs_gives_zeros(columns_left):
    codes, levels = awkward_table()
    codes, levels = codes[:, :columns_left], levels[:columns_left]
    columns = pair_columns(codes, levels, scale=np.zeros((columns_left, columns_left)))
    kernel = PairKernel(columns)
    rows = np.ones((len(codes), 3))
    assert kernel.cells == kernel.entries == 0
    assert not kernel.product(rows).any()
    assert not kernel.signs(3, 0).any()
    assert not kernel.read(rows, codes[:7]).any()
    assert list(kernel.tables(rows)) == []


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (dict(codes=np.array([[0, 2], [1, 0]])), "level"),
        (dict(codes=np.array([[0, -2], [1, 0]])), "level"),
        (dict(codes=np.array([[0.5, 1.0], [1.0, 0.0]])), "integer"),
        (dict(levels=[2]), "levels"),
        (dict(weights=[1.0, -1.0]), "weights"),
        (dict(weights=[1.0, np.nan]), "weights"),
        (dict(weights=[0.0, 0.0]), "weight"),
        (dict(scale=np.full((2, 2), -1.0)), "scale"),
    ],
)
def test_bad_columns_are_refused(change, words):
    given = dict(codes=np.array([[0, 1], [1, 0]]), levels=[2, 2], weights=None, scale=None)
    given.update(change)
    with pytest.raises(ValueError, match=words):
        pair_columns(
            given["codes"], given["levels"], weights=given["weights"], scale=given["scale"]
        )


def test_bad_rows_are_refused():
    codes, levels = awkward_table()
    kernel = PairKernel(pair_columns(codes, levels))
    with pytest.raises(ValueError, match="rows"):
        kernel.product(np.ones((3, 2)))
    with pytest.raises(ValueError, match="columns"):
        kernel.read(np.ones(len(codes)), codes[:, :-1])
    with pytest.raises(ValueError, match="threads"):
        PairKernel(pair_columns(codes, levels), threads=0)


def test_import_superglm_does_not_import_all_pairs():
    script = "import sys, superglm; print([m for m in sys.modules if 'all_pairs' in m])"
    found = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert found.stdout.strip() == "[]", found.stderr


def test_products_side_by_side_do_not_share_work_space():
    """Two threads on one kernel: each product finds its own room, kept for the next one."""
    codes, levels = wide_table()
    kernel = PairKernel(pair_columns(codes, levels))
    rows = np.random.default_rng(3).normal(size=(4, len(codes), 16))
    alone = [kernel.product(block) for block in rows]
    with ThreadPoolExecutor(4) as pool:
        for _ in range(3):
            for left, right in zip(pool.map(kernel.product, rows), alone, strict=True):
                np.testing.assert_array_equal(left, right)
