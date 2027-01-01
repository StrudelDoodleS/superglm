"""The all-pairs solver's work, counted: kernel calls, factorisations, triangular solves and turns.

The counts are those of 1 January 2027 on these made-up tables, with one call or step to spare for
the rounding of other BLAS builds. A change that raises one has made every whole fit dearer.
"""

import runpy
import sys

import numpy as np
import pytest
from benchmarks import all_pairs_cost
from benchmarks.all_pairs_cost import made_up_response, made_up_table

from superglm.all_pairs import climb, named, passes, reml
from superglm.all_pairs.columns import pair_columns
from superglm.all_pairs.designs import DenseColumns, LevelEffects, StackedDesign
from superglm.all_pairs.kernel import PairKernel
from superglm.all_pairs.named import Penalty
from superglm.all_pairs.passes import Threads


@pytest.fixture
def factorisations(monkeypatch):
    """The size of each matrix factored."""
    sizes, factor = [], named.lower_factor

    def counted(matrix):
        sizes.append(len(matrix))
        return factor(matrix)

    monkeypatch.setattr(named, "lower_factor", counted)
    return sizes


def test_the_benchmark_loads_where_there_is_no_resource_module(monkeypatch):
    """Windows has none, and this file reads the benchmark's made-up table."""
    monkeypatch.setitem(sys.modules, "resource", None)
    assert callable(runpy.run_path(all_pairs_cost.__file__)["made_up_table"])


def level_ridges(levels, each):
    """An intercept and every level's effect, with a ridge for each column or one for all."""
    ends = 1 + np.r_[0, np.cumsum(levels)]
    spans = list(zip(ends[:-1], ends[1:], strict=True)) if each else [(1, ends[-1])]
    return [Penalty(slice(a, b), np.ones(b - a), int(b - a)) for a, b in spans]


@pytest.fixture
def solved(monkeypatch):
    """The number of right-hand sides of each triangular solve with the named terms' factor."""
    widths, against = [], named.against

    def counted(factor, right, **settings):
        widths.append(right.size // max(len(right), 1))
        return against(factor, right, **settings)

    monkeypatch.setattr(named, "against", counted)
    return widths


@pytest.mark.parametrize(
    "rows, columns, each, calls, factors, sides",
    [
        (4000, 24, False, 7, 6, 426),
        (4000, 24, True, 7, 9, 1034),
        (12000, 40, True, 7, 8, 1258),
    ],
)
def test_work_counts(factorisations, solved, rows, columns, each, calls, factors, sides):
    codes, levels = made_up_table(rows, columns=columns)
    coded = pair_columns(codes, levels)
    design = StackedDesign([DenseColumns(np.ones((rows, 1))), LevelEffects(coded)])
    kernel = PairKernel(coded)
    product, sent = kernel.product, []
    kernel.product = lambda block: sent.append(block.shape) or product(block)
    fit = reml.fit_pairs(
        design, level_ridges(levels, each), kernel, made_up_response(codes, levels), route="krylov"
    )
    assert fit.converged and fit.route == "krylov"
    assert len(sent) <= calls + 1
    assert len(factorisations) <= factors + 1
    assert fit.rounds <= len(sent) + 1
    assert sum(solved) <= 1.1 * sides  # a turn at the same smoothing solves for its own block alone
    assert all(shape == (rows, 16) for shape in sent)  # a full block costs the kernel no copy


def test_a_whole_fit_has_the_same_bits_on_several_threads(monkeypatch):
    """Every pass over the rows is cut into the same pieces, however many threads share them."""
    monkeypatch.setattr(passes, "PIECE", 300)
    codes, levels = made_up_table(4000, columns=20)
    response, coded = made_up_response(codes, levels), pair_columns(codes, levels)
    fits = []
    for threads in (1, 4):
        parts = [
            DenseColumns(np.ones((4000, 1)), threads=threads),
            LevelEffects(coded, threads=threads),
        ]
        kernel = PairKernel(coded, threads=threads)
        ridges = level_ridges(levels, True)
        fits.append(reml.fit_pairs(StackedDesign(parts), ridges, kernel, response, route="krylov"))
    one, many = fits
    for name in ("coefficients", "lambdas", "shrinkage", "pair_rows", "fitted", "solve_error"):
        assert np.array_equal(getattr(one, name), getattr(many, name)), name


class OneFactor:
    """A balanced factor beside an intercept, whose best ridge the analysis of variance gives."""

    def __init__(self, spread, levels=12, each=50):
        rng = np.random.default_rng(4)
        codes = np.repeat(np.arange(levels), each)
        effects = rng.normal(size=levels)
        effects = (effects - effects.mean()) / effects.std(ddof=1)
        noise = rng.normal(size=(levels, each))
        noise -= noise.mean(axis=1, keepdims=True)
        noise /= np.sqrt(np.sum(noise**2) / (levels * (each - 1)))  # mean square within: one
        between = (1.0 + spread) / each  # mean square between over within: one plus spread
        self.response = effects[codes] * np.sqrt(between) + noise.ravel()
        self.best = each / spread if spread > 0 else np.inf
        design = DenseColumns(np.column_stack([np.ones(len(codes)), np.eye(levels)[codes]]))
        penalty = [Penalty(slice(1, levels + 1), np.ones(levels), levels)]
        weights = np.ones(len(codes))
        self.data = reml._prepare(design, penalty, self.response, weights, Threads(1))
        self.problem = reml._NamedOnly(self.data)


@pytest.mark.parametrize("start", [1e-2, 1.0, 1e4, 1e6])
@pytest.mark.parametrize("spread", [0.3, 2.0, 50.0])
def test_few_steps_reach_a_balanced_factors_maximum_from_any_distance(
    factorisations, spread, start
):
    factor = OneFactor(spread)
    lambdas = factor.data.smoothing.unit * start
    point, settled = climb.Climb(factor.problem).top(lambdas, 1e-6)
    assert settled
    assert point.lambdas[0] * factor.data.weight_unit == pytest.approx(factor.best, rel=1e-4)
    assert len(factorisations) <= 6


def test_a_factor_without_signal_stays_at_infinity(factorisations):
    """Less variance between the levels than chance leaves: no step back, and no step is wasted."""
    factor = OneFactor(-0.4)
    top = factor.data.smoothing.unit * named.SMOOTHING_RANGE
    point, settled = climb.Climb(factor.problem).top(top, 1e-6)
    assert settled and len(factorisations) == 1
    assert point.edf[0] < 1e-6


@pytest.mark.parametrize("unit", [1.0, 1e-3 / 3.0])
def test_effects_of_exactly_zero_go_to_infinity(unit):
    """31 balanced yes/no columns and a response orthogonal to them all.

    Their scores are positive at every smoothing value, and no step moves a fitted value.
    """
    row = np.arange(256)
    signs = 1.0 - 2.0 * (np.bitwise_count(row[:, None] & np.arange(1, 32)) % 2)
    design = DenseColumns(np.column_stack([np.ones(256), signs]))
    coded = pair_columns(np.column_stack([row % 2, row % 2]), [2, 2])
    fit = reml.fit_pairs(
        design, [Penalty(slice(1, 32), np.ones(31), 31)], PairKernel(coded),
        unit * (1.0 - 2.0 * (row // 32 % 2)),
    )  # fmt: skip
    assert fit.route == "named only" and fit.converged
    assert fit.named_edf[0] < 1e-6
    assert fit.scale == pytest.approx(unit**2 * 256 / 255, rel=1e-12)


def test_a_diagonal_penalty_is_held_as_a_vector():
    """A ridge over thousands of coefficients must not cost their square in memory."""
    gram = np.diag(np.arange(1.0, 7.0))
    whole = named.Smoothing([Penalty(slice(1, 6), np.diag([1.0, 2, 0, 1, 1]), 4)], gram, 50)
    short = named.Smoothing([Penalty(slice(1, 6), np.array([1.0, 2, 0, 1, 1]), 4)], gram, 50)
    assert whole.penalties[0].matrix.ndim == 1
    one, two = (smoothing.at(np.array([3.0])) for smoothing in (whole, short))
    assert np.array_equal(one.factor, two.factor) and one.log_det == two.log_det
    inverse = np.linalg.inv(gram + np.diag([0, 3.0, 6, 0, 3, 3]))
    expected = np.trace(inverse @ np.diag([0, 3.0, 6, 0, 3, 3]))
    np.testing.assert_allclose(two.traces, [expected], rtol=1e-14)
    assert whole.fixed_rank == 2
