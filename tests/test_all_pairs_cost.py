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
from tests.all_pairs_reference import explicit_matrix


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
        self.problem = reml._alone(self.data)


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


def test_steps_that_overshoot_are_halved_between_the_places_they_came_from(factorisations):
    """Four small ridges on 102 rows of tangled columns, where full steps jump about the maximum.

    Halving settles them in 13 factorisations; without it they take 22.
    """
    rng = np.random.default_rng(191)
    rows, count = int(rng.integers(30, 200)), int(rng.integers(2, 6))
    ends = 1 + np.r_[0, np.cumsum(rng.integers(1, 6, count))]
    size = int(ends[-1]) - 1
    tangle = np.eye(size)
    plain = rng.normal(size=(rows, size))
    tangle = tangle + rng.normal(size=(size, size)) * rng.choice([0, 0.5, 2.0])
    design = np.column_stack([np.ones(rows), plain @ tangle])
    response = design[:, 1:] @ (rng.normal(size=size) * rng.choice([0.03, 0.1, 0.3]))
    response = response + rng.normal(size=rows)
    penalties = [
        Penalty(slice(a, b), np.ones(b - a), int(b - a)) for a, b in zip(ends[:-1], ends[1:])
    ]
    kernel = PairKernel(pair_columns(np.zeros((rows, 1), int), [1]))
    fit = reml.fit_pairs(DenseColumns(design), penalties, kernel, response, tolerance=1e-4)
    assert fit.converged and len(factorisations) <= 16


def test_all_calls_of_a_climb_share_one_limit(monkeypatch):
    """The iterative route climbs once a turn, and a climb that never settles stops for good."""
    monkeypatch.setattr(climb, "MOST_STEPS", 3)
    problem, profiles = OneFactor(2.0).problem, []
    profile = problem.profile
    monkeypatch.setattr(problem, "profile", lambda at: profiles.append(at) or profile(at))
    lambdas, steps = problem.data.smoothing.unit * 1e6, climb.Climb(problem)
    for _ in range(4):
        point, settled = steps.top(lambdas, -1.0, lacking=-1.0)  # no change is small enough
        lambdas = point.lambdas
        assert not settled
    assert len(profiles) == 4 + 3  # one where each call begins, and one a step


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


@pytest.mark.parametrize("size", [1.0, 1e6])
def test_two_penalties_on_the_same_columns_stay_exact_however_far_apart(size):
    """A tensor product's two margins, turned so that neither is diagonal."""
    bend = np.diff(np.eye(6), n=2, axis=0)
    values = np.linalg.eigvalsh(bend.T @ bend)
    values[:2] = 0.0
    one, two = np.tile(values, 6), size * np.repeat(values, 6)
    turn = np.linalg.qr(np.random.default_rng(1).normal(size=(36, 36)))[0]
    penalties = [Penalty(slice(0, 36), turn.T @ (v[:, None] * turn), 24) for v in (one, two)]
    smoothing = named.Smoothing(penalties, np.eye(36), 400)
    assert smoothing.fixed_rank == 4
    some = one + two > 0.0
    logs = []
    for ratio in (1.0, 1e-16, 1e-8, 1e8, 1e16):
        lambdas = np.array([np.sqrt(ratio), 1.0 / np.sqrt(ratio) / size])
        parts = lambdas * np.column_stack([one, two])[some]
        whole = parts.sum(axis=1)
        point = smoothing.at(lambdas)
        np.testing.assert_allclose(
            point.rank_terms, (parts / whole[:, None]).sum(axis=0), rtol=1e-12
        )
        determinant = np.sum(np.log1p(lambdas @ np.stack([one, two]))) - np.sum(np.log(whole))
        logs.append(point.log_det - determinant)
    np.testing.assert_allclose(logs, logs[0], atol=1e-10)


@pytest.mark.parametrize("route", ["direct", "krylov"])
def test_a_surface_that_bends_one_way_only_has_its_closed_form(route):
    """Strong bends that the second margin does not touch, and noise outside every column.

    Four directions are left to the first margin, nearly unshrunk, whose energy is then four times
    the scale; the second margin's own are left out, in a fit at smoothing values 1e16 apart too.
    """
    rng = np.random.default_rng(1)
    bend = np.diff(np.eye(4), n=2, axis=0)
    turn = np.linalg.qr(rng.normal(size=(16, 16)))[0]
    margins = [np.kron(np.eye(4), bend.T @ bend), np.kron(bend.T @ bend, np.eye(4))]
    one, two = (turn.T @ matrix @ turn for matrix in margins)
    design = np.column_stack([np.ones(400), rng.normal(size=(400, 16))])
    straight = np.array([[0.5, 0.5, 0.5, 0.5], [-1.5, -0.5, 0.5, 1.5]]).T  # what no bend touches
    effects = 50.0 * turn.T @ np.kron(straight, np.eye(4)) @ rng.normal(size=8)
    coded = pair_columns(rng.integers(0, 3, (400, 2)), [3, 3])
    held = np.linalg.qr(np.column_stack([design, explicit_matrix(coded)]))[0]
    noise = rng.normal(size=400)
    noise -= held @ (held.T @ noise)
    noise *= np.sqrt((400 - 5 - 4) / np.sum(noise**2))  # five unpenalised columns; scale one
    penalties = [Penalty(slice(1, 17), matrix, 8) for matrix in (one, two)]
    best = 4.0 / (effects @ one @ effects)
    response = design[:, 1:] @ effects + noise
    for settings in ({"start": ([best, 1e16 * best], np.inf), "max_rounds": 0}, {}):
        fit = reml.fit_pairs(
            DenseColumns(design), penalties, PairKernel(coded), response, route=route,
            tolerance=1e-4, **settings,
        )  # fmt: skip
        assert fit.converged and fit.lambdas[0] == pytest.approx(best, rel=0.1)
        np.testing.assert_allclose(fit.named_edf, [4.0, 0.0], atol=0.05)
        assert fit.scale == pytest.approx(1.0, rel=0.03)  # X'WX keeps eight digits at the top
        np.testing.assert_allclose(fit.fitted, response - noise, atol=0.01)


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
