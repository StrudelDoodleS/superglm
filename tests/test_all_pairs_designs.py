"""The all-pairs solver's own design matrices against explicit ones."""

import numpy as np
import pytest

from superglm.all_pairs import designs
from superglm.all_pairs.columns import pair_columns
from superglm.all_pairs.designs import DenseColumns, LevelEffects, StackedDesign


def indicators(columns, chosen=None):
    """Every level's indicator, column after column; the row of an unseen level (-1) is zero."""
    chosen = range(len(columns.levels)) if chosen is None else chosen
    return np.column_stack(
        [columns.codes[:, [c]] == np.arange(columns.levels[c]) for c in chosen]
    ).astype(float)


def coded_columns(rows=700, unseen=True):
    """A column of one level, a level nobody has, a level with one row, even bands and unseen codes."""
    rng = np.random.default_rng(3)
    lone = np.zeros(rows, int)
    lone[rows // 2] = 1
    gap = np.where(rng.random(rows) < 0.3, 3, rng.integers(0, 2, rows))
    codes = np.column_stack(
        [gap, np.zeros(rows, int), lone, rng.integers(0, 10, rows), rng.geometric(0.7, rows) % 6]
    )
    if unseen:
        codes = np.where(rng.random(codes.shape) < 0.05, -1, codes)
    return pair_columns(codes, np.array([4, 1, 2, 10, 6]))


def assert_products(design, explicit):
    """All three products, to the rounding of sums over the rows."""
    rng = np.random.default_rng(8)
    rows, size = explicit.shape
    assert design.size == size
    weights = rng.gamma(2.0, size=rows) * (rng.random(rows) < 0.9)
    close = {"rtol": 0.0, "atol": 1e-13 * rows}
    gram = design.gram(weights)
    np.testing.assert_allclose(gram, explicit.T @ (weights[:, None] * explicit), **close)
    assert np.array_equal(gram, gram.T)
    for width in (1, 5, 16, 35):
        coefficients, values = rng.normal(size=(size, width)), rng.normal(size=(rows, width))
        np.testing.assert_allclose(design.multiply(coefficients), explicit @ coefficients, **close)
        np.testing.assert_allclose(design.gather(values), explicit.T @ values, **close)
        turned = np.asfortranarray(values)
        assert np.array_equal(design.gather(turned), design.gather(values))


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("unseen", [False, True])
@pytest.mark.parametrize("chosen", [None, [3, 0], [1]])
def test_level_effects_match_indicators(chosen, unseen, threads):
    columns = coded_columns(unseen=unseen)
    design = LevelEffects(columns, chosen, threads=threads)
    assert_products(design, indicators(columns, chosen))


@pytest.mark.parametrize("piece", [61, 100_000])
def test_stacked_blocks_match_their_explicit_columns(monkeypatch, piece):
    """A dense block wider than the 16 columns expanded at a time, own effects, and a second set."""
    monkeypatch.setattr(designs, "PIECE", piece)  # the rows in one piece, and in twelve
    columns = coded_columns()
    dense = np.random.default_rng(1).normal(size=(700, 19))
    parts = [
        DenseColumns(dense, threads=2),
        LevelEffects(columns, [0, 1, 3]),
        LevelEffects(columns, [2, 4]),
    ]
    explicit = np.column_stack([dense, indicators(columns, [0, 1, 3]), indicators(columns, [2, 4])])
    assert_products(StackedDesign(parts), explicit)


def test_level_effects_have_the_same_bits_for_any_number_of_threads(monkeypatch):
    monkeypatch.setattr(designs, "PIECE", 50)
    columns = coded_columns()
    rng = np.random.default_rng(0)
    weights, values = rng.gamma(2.0, size=700), rng.normal(size=(700, 20))
    one, many = (LevelEffects(columns, threads=count) for count in (1, 4))
    assert np.array_equal(one.gram(weights), many.gram(weights))
    assert np.array_equal(one.gather(values), many.gather(values))
    coefficients = rng.normal(size=(one.size, 20))
    assert np.array_equal(one.multiply(coefficients), many.multiply(coefficients))


def test_a_design_with_other_rows_is_refused():
    parts = [DenseColumns(np.ones((5, 1))), DenseColumns(np.ones((6, 1)))]
    with pytest.raises(ValueError, match="rows"):
        StackedDesign(parts)
