"""Arrays as long as a fit's rows: how they are allocated, and passes that hold none."""

from __future__ import annotations

import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from superglm import _row_arrays
from superglm._row_arrays import as_numbers, frozen, row_array, row_blocks, row_take

HUGE = 1 << 30  # bytes of address space, never written: past any memory the tests gave back


def _asks_for_huge_pages(values: np.ndarray) -> bool:
    """Whether the mapping ``values`` starts in carries Linux's ``MADV_HUGEPAGE`` flag."""
    address = values.ctypes.data + values.nbytes // 2
    inside = False
    for line in Path("/proc/self/smaps").read_text(encoding="ascii").splitlines():
        head = line.split(maxsplit=1)[0]
        if "-" in head and not head.endswith(":"):
            start, stop = (int(end, 16) for end in head.split("-"))
            inside = start <= address < stop
        elif inside and head == "VmFlags:":
            return "hg" in line.split()
    raise AssertionError("no mapping holds the array")


@pytest.mark.skipif(sys.platform != "linux", reason="reads Linux's memory map")
def test_a_row_array_asks_for_no_huge_pages():
    """Mutation check: an array of ``np.empty``, whose mapping NumPy flags."""
    assert not _asks_for_huge_pages(row_array(HUGE // 8))


@pytest.mark.parametrize("dtype", (np.float64, np.intp, np.int32, np.uint16))
def test_a_row_array_has_the_shape_and_type_asked_for(dtype):
    for rows in (5, _row_arrays._HUGE_PAGE_BYTES + 1):  # NumPy's allocator, and the compiled one
        values = row_array(3, rows, dtype=dtype)
        values[:] = [[1], [2], [3]]
        assert (values.shape, values.dtype) == ((3, rows), np.dtype(dtype))
        assert values.flags.c_contiguous and values.flags.writeable and values.flags.aligned
        np.testing.assert_array_equal(values.ravel()[[0, rows, -1]], [1, 2, 3])
    assert row_array(2, 0, dtype=dtype).shape == (2, 0)


def test_row_blocks_cover_every_row_once():
    """Mutation check: a last block cut off, or a block's end read twice."""
    rows = np.concatenate([np.arange(300)[block] for block in row_blocks(300, 61)])
    np.testing.assert_array_equal(rows, np.arange(300))
    assert [block.stop - block.start for block in row_blocks(300, 61)] == [61] * 4 + [56]


def test_row_take_is_a_gather():
    values, index = np.array([5, -1, 7]), np.array([2, 0, 0, 1, 2])
    taken = row_take(values, index)
    np.testing.assert_array_equal(taken, values[index])
    assert taken.dtype == values.dtype


@pytest.mark.parametrize("held", ["datetime64[ms]", "datetime64[us]", "datetime64[ns]", object])
def test_an_instant_is_the_same_second_whatever_holds_it(held):
    """Dates and durations convert to the same float64 seconds across NumPy units and object arrays, including pre-1970 and sub-second values; blanks become ``NaN`` and time zones raise ``TypeError`` (reference: ``datetime.timestamp``)."""
    at = pd.DatetimeIndex(["1953-07-01 12:00:00.250", "1970-01-01", None, "2024-02-29 23:59:59.75"])
    seconds = [np.nan if day is pd.NaT else day.timestamp() for day in at]
    dates = np.asarray(at.astype(held))
    np.testing.assert_array_equal(as_numbers(dates), seconds)
    lengths = at.to_numpy() - np.datetime64("1970-01-01")
    lengths = pd.Index(lengths).astype(held) if held is object else lengths.astype(f"m8{held[10:]}")
    np.testing.assert_array_equal(as_numbers(lengths), seconds)
    with pytest.raises(TypeError, match="time zone"):
        as_numbers(at.tz_localize("UTC").astype(object))


def test_a_result_takes_a_frozen_array_and_copies_any_other():
    """A fit's predictors pass to its result without a copy, and no caller can write to them.
    Mutation checks: every array copied; a read-only view of a writable array taken."""
    from superglm.distributional.results.solver import _readonly_finite

    own = row_array(4, 2)
    own[:] = 1.0
    handed = _readonly_finite(frozen(own), name="eta")
    assert np.shares_memory(handed, own)
    for values in (handed, handed.reshape(-1)):
        with pytest.raises(ValueError, match="WRITEABLE"):
            values.setflags(write=True)
    readonly = own.view()
    readonly.setflags(write=False)
    for values in (own, readonly, handed[:, :1]):
        copied = _readonly_finite(values, name="eta")
        assert not np.shares_memory(copied, own) and not copied.flags.writeable


@pytest.mark.parametrize(
    "column",
    (
        lambda rng: rng.integers(18, 90, 4000) * 1.0,
        lambda rng: np.round(rng.gamma(2.0, 100.0, 4000), 1),
        lambda rng: np.array([np.inf, -np.inf, 2.0, 2.0]),
        lambda rng: np.array([1.0, np.nan, np.nan, 0.5]),
        lambda rng: np.array([0.0, -0.0, 1.0, -0.0]),
        lambda rng: rng.integers(0, 9, (50, 2)).astype(float)[:, 1],  # strided
        lambda rng: np.zeros(0),
    ),
    ids=("ages", "decimals", "infinite", "nan", "signed zeros", "strided", "empty"),
)
def test_a_columns_distinct_values_are_numpys(column):
    """Mutation checks: the values left in order of appearance, or two whose hashes meet taken
    for one."""
    from superglm._group_matrix._group_matrix_support import unique_inverse

    x = column(np.random.default_rng(3))
    values, index = unique_inverse(x)
    expected, inverse = np.unique(x, return_inverse=True)
    assert values.tobytes() == expected.tobytes()
    np.testing.assert_array_equal(index, inverse)
    assert index.dtype == np.intp


def test_values_whose_hashes_meet_are_numpys():
    """An evenly spaced column can hash to one slot, where numbering it would search every value
    for every row. Mutation check: the search left unbounded."""
    from superglm._group_matrix import _group_matrix_support as support

    # 2971215073 (a Fibonacci number) times the hash's golden-ratio multiplier is near 0 mod 2**64.
    bits = np.float64(1.25).view(np.uint64) + np.arange(4000, dtype=np.uint64) * np.uint64(
        2971215073
    )
    grid = bits.view(np.float64)
    assert support._numbered_values(grid, bits, np.empty(4000, np.intp), np.empty(4000)) == -1
    for found, expected in zip(
        support.unique_inverse(grid), np.unique(grid, return_inverse=True), strict=True
    ):
        np.testing.assert_array_equal(found, expected)


def test_more_values_than_the_table_holds_are_numpys(monkeypatch):
    from superglm._group_matrix import _group_matrix_support as support

    x = np.random.default_rng(4).integers(0, 40, 300) * 1.0
    monkeypatch.setattr(support, "_HASHED_VALUES", 39)
    for found, expected in zip(
        support.unique_inverse(x), np.unique(x, return_inverse=True), strict=True
    ):
        np.testing.assert_array_equal(found, expected)


def _peak(work) -> int:
    """The bytes ``work()`` adds to what was held, at its highest."""
    work()  # compiles and imports
    tracemalloc.start()
    try:
        work()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_a_columns_distinct_values_hold_no_row_length_array_but_their_index():
    """Mutation check: ``np.unique``, whose sort holds several."""
    from superglm._group_matrix._group_matrix_support import unique_inverse

    x = np.random.default_rng(5).integers(0, 90, 400_000) * 1.0
    assert _peak(lambda: unique_inverse(x)) < 1.5 * x.nbytes


def test_the_rounds_parameter_change_holds_no_row_length_array():
    """Blocks of rows on one thread; the base's whole-array expressions hold three."""
    from superglm._parallel import parallel_config
    from superglm.distributional.results.iteration import (
        _maximum_relative_natural_parameter_change as change,
    )

    before = np.random.default_rng(6).gamma(2.0, size=(300_000, 2))
    after = before * 1.001
    after[-1, 1] = 3.0 * before[-1, 1] + 5.0
    with parallel_config(n_jobs=1):
        found = change(before, after)
        peak = _peak(lambda: change(before, after))
    assert found == np.max(np.abs(after - before) / (1.0 + np.maximum(before, after)))
    assert peak < before.nbytes
    after[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        change(before, after)


@pytest.mark.pins_behaviour
def test_expected_information_is_formed_in_blocks_of_rows(monkeypatch):
    """Pins the NB2 information's bits and its refusal's row, which blocks of 61 rows keep."""
    from superglm.distributional.kernels import negative_binomial as kernel

    rng = np.random.default_rng(7)
    mean, size, weight = rng.gamma(2.0, size=(3, 400))
    whole = kernel.negative_binomial_expected_information(mean, size, weight, "prior")
    blocks = lambda n: _row_arrays.row_blocks(n, 61)  # noqa: E731
    monkeypatch.setattr(kernel, "row_blocks", blocks)
    monkeypatch.setattr(kernel, "even_rows", lambda *_args: 61)
    np.testing.assert_array_equal(
        kernel.negative_binomial_expected_information(mean, size, weight, "prior"), whole
    )
    mean[333] = 0.0
    with pytest.raises(kernel.NegativeBinomialNumericalDomainError, match="row 333"):
        kernel.negative_binomial_expected_information(mean, size, weight, "prior")
    with pytest.raises(kernel.NegativeBinomialNumericalDomainError, match="row 333"):
        kernel.poisson_limit_row_count(mean, size, weight, "prior", np.ones(400))
