"""Every kind of term reads the same numbers through the joint tables as through the group routes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import superglm.distributional.solver.chunks as chunking
from superglm import SuperLSS, cat, s
from superglm._frame import as_eager_frame
from superglm._group_matrix._group_matrix_algebra import PassFactors
from superglm._group_matrix._group_matrix_core import DenseGroupMatrix
from superglm._parallel import parallel_config
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.gaussian import GaussianLS
from superglm.distributional.families.negative_binomial import NegativeBinomialLS
from superglm.distributional.families.tweedie import TweedieLSS
from superglm.distributional.family import COMPLETE_OBSERVATION
from superglm.distributional.layout import build_stacked_layout
from superglm.distributional.predictor import Predictor, compile_predictors
from superglm.distributional.solver import _joint_tables
from superglm.distributional.solver._joint_tables import joint_table_plan
from superglm.features import Categorical, Numeric, RandomEffect, Spline
from superglm.features.polynomial import Polynomial

from ._distributional_weights import resolved_prior

N = 6000
BUDGET = chunking.AUTO_CONTRACTION_MEMORY_BYTES
# The families whose fits have compiled rows, and two that read theirs from the natural route.
COMPILED = (NegativeBinomialLS, TweedieLSS)
FAMILIES = (*COMPILED, GammaLS, lambda: GaussianLS(scale_floor=0.02))
NAMES = ("negative_binomial", "tweedie", "gamma", "gaussian")


def _frame(n=N):
    rng = np.random.default_rng(20261210)
    return as_eager_frame(
        pd.DataFrame(
            {
                "x": rng.choice(np.linspace(-1, 1, 25), n),
                "z": rng.choice(np.linspace(0, 3, 31), n),
                "g": rng.choice(["a", "b", "c", "d"], n),
                "r": rng.choice([f"r{level}" for level in range(9)], n),
                "u": rng.normal(size=n),
                "v": rng.uniform(-2, 2, n),
            }
        )
    ), rng


def _spline(knots):
    return Spline(kind="cr", n_knots=knots, discrete=True)


# Each case's first two predictors, as (features, interactions).
DENSE = {
    "beside_every_group": (
        {
            "x": _spline(8),
            "u": Numeric(),
            "g": Categorical(),
            "z": _spline(6),
            "r": RandomEffect(),
        },
        {"x": _spline(5), "g": Categorical()},
    ),
    "in_two_predictors": (
        {"u": Numeric(), "x": _spline(8), "v": Numeric(), "g": Categorical()},
        {"x": _spline(5), "u": Numeric(), "v": Numeric()},
    ),
    "polynomial": ({"v": Polynomial(degree=3), "x": _spline(8)}, {"u": Polynomial(degree=2)}),
    "beside_an_intercept": ({"x": _spline(8), "u": Numeric()}, {}),
    "in_the_second_alone": ({"x": _spline(8), "g": Categorical()}, {"u": Numeric()}),
    "dense_alone": ({"u": Numeric(), "v": Numeric()}, {"u": Numeric()}),
}


def _problem(make, features, *, offsets=False):
    """``(family, layout, response, plan, coefficients)``, weights and all."""
    family = make()
    frame, rng = _frame()
    weights = resolved_prior(rng.choice(np.linspace(0.1, 1.0, 10), N))
    names = [spec.name for spec in family.parameters]
    layout = build_stacked_layout(
        compile_predictors(
            frame,
            weights,
            family.parameters,
            tuple(
                Predictor(name, features[at] if at < len(features) else {})
                for at, name in enumerate(names)
            ),
            offsets={names[0]: 0.05 * rng.normal(size=N)} if offsets else None,
            model_discrete=True,
            n_bins_config=20,
        )
    )
    if isinstance(family, TweedieLSS):
        response = np.where(rng.random(N) < 0.15, rng.gamma(2.0, 1.5, N), 0.0)
    elif isinstance(family, NegativeBinomialLS):
        response = rng.poisson(0.2, N) / weights.values
    else:
        response = rng.gamma(2.0, 1.5, N) + 0.1
    plan = family.bind_likelihood(response, weights, COMPLETE_OBSERVATION)
    return family, layout, response, plan, 0.02 * rng.normal(size=layout.n_coefficients)


def _geometry(problem, monkeypatch, *, joint=True, sums=None, chunk="auto"):
    family, layout, response, plan, coefficients = problem
    with monkeypatch.context() as patch:
        if not joint:
            patch.setattr(chunking, "_joint_plan", lambda *_args: None)
        return chunking.assemble_chunked_geometry(
            family,
            layout,
            response,
            plan,
            coefficients,
            penalty=np.eye(layout.n_coefficients) * 0.1,
            chunk_size=chunk,
            curvature_source="observed",
            pass_factors=PassFactors(),
            _likelihood_sums=sums,
        )


def _assert_same_geometry(got, expected):
    """Score, curvature and the certificate's statistic, each on its own entry's scale."""
    scale = np.sqrt(np.abs(np.diag(expected.data_curvature)))
    entry = np.outer(scale, scale)
    assert np.max(np.abs(got.data_curvature - expected.data_curvature) / entry) <= 1e-11
    assert np.max(np.abs(got.score_data - expected.score_data) / (scale * np.sqrt(N))) <= 1e-11
    np.testing.assert_allclose(got.formed().majorant, expected.formed().majorant, rtol=1e-11)
    assert got.formed().rows == expected.formed().rows
    np.testing.assert_array_equal(got.data_curvature, got.data_curvature.T)


def _row_passes(monkeypatch):
    """How many rows reach the tables as a family's compiled rows, and how many as its natural ones."""
    seen = {"compiled": 0, "natural": 0}
    geometry = chunking._compiled_geometry
    add_rows = _joint_tables.JointTables.add_rows

    def compiled(rows, joint, *args):
        total = geometry(rows, joint, *args)
        seen["compiled"] += total is not None
        return total

    def natural(self, *args):
        seen["natural"] += 1
        return add_rows(self, *args)

    monkeypatch.setattr(chunking, "_compiled_geometry", compiled)
    monkeypatch.setattr(_joint_tables.JointTables, "add_rows", natural)
    return seen


def _check_geometry(problem, monkeypatch, *, compiled):
    expected_sums, sums = [0.0, 0.0], [0.0, 0.0]
    expected = _geometry(problem, monkeypatch, joint=False, sums=expected_sums)
    seen = _row_passes(monkeypatch)
    _assert_same_geometry(_geometry(problem, monkeypatch, sums=sums), expected)
    assert (seen["compiled"] > 0, seen["natural"] > 0) == (compiled, not compiled)
    assert sums[0] == pytest.approx(expected_sums[0], rel=1e-11)


@pytest.mark.parametrize("make", FAMILIES, ids=NAMES)
@pytest.mark.parametrize("case", DENSE)
def test_a_dense_column_reads_what_the_group_routes_form(monkeypatch, make, case):
    """Straight lines and polynomials beside every kind of group, through a family's compiled
    rows and through the natural route's. Mutation checks: a derived row that takes the wrong
    channel or dense column, a product read at the wrong dense column, a block left out for the
    channel between two predictors, a majorant without its squares, and groups' positions that
    skip the dense ones all fail here."""
    problem = _problem(make, DENSE[case], offsets=case == "beside_every_group")
    _check_geometry(problem, monkeypatch, compiled=make in COMPILED)


@pytest.mark.parametrize("shard_rows", (257, None), ids=("shards", "one_set"))
@pytest.mark.parametrize("make", (TweedieLSS, GammaLS), ids=("compiled", "natural"))
def test_the_blocks_rows_read_their_own_dense_values(monkeypatch, make, shard_rows):
    """Stack blocks, shards, morsels and buffers that start past the first row, at one worker and
    at four with the same bits. Mutation checks: dense values read from row 0 of a block, of a
    shard or of a buffer, a shard's products left out of the merge, and a buffer's products left
    out of its tasks."""
    problem = _problem(make, DENSE["in_two_predictors"])
    expected = _geometry(problem, monkeypatch, joint=False)
    monkeypatch.setattr(chunking, "STACK_BLOCK_ROWS", 31)
    monkeypatch.setattr(chunking, "MORSEL_ROWS", 31)
    monkeypatch.setattr(_joint_tables, "MORSEL_ROWS", 31)
    monkeypatch.setattr(_joint_tables, "TABLE_BLOCK_ROWS", 257)
    if shard_rows is not None:
        monkeypatch.setattr(_joint_tables, "_SHARD_ROWS", shard_rows)
    assert joint_table_plan(problem[1], BUDGET).one_table_set == (shard_rows is None)
    found = []
    for n_jobs in (1, 4):
        with parallel_config(n_jobs=n_jobs):
            found.append(_geometry(problem, monkeypatch, chunk=1000))
    _assert_same_geometry(found[0], expected)
    np.testing.assert_array_equal(found[0].data_curvature, found[1].data_curvature)
    np.testing.assert_array_equal(found[0].score_data, found[1].score_data)
    np.testing.assert_array_equal(found[0].formed().majorant, found[1].formed().majorant)


@pytest.mark.parametrize("make", COMPILED, ids=NAMES[:2])
def test_a_dense_predictor_reads_what_the_row_route_reads(monkeypatch, make):
    """The likelihood, the predictor change and the published predictors, the groups summed in the
    design's order. Mutation check: the dense columns summed after the tables."""
    problem = _problem(make, DENSE["beside_every_group"], offsets=True)
    family, layout, response, plan, coefficients = problem
    held, rows = {"pass_factors": PassFactors()}, {}

    def read(kwargs):
        return (
            chunking.evaluate_chunked_log_likelihood(
                family, layout, response, plan, coefficients, chunk_size="auto", **kwargs
            ).log_likelihood,
            chunking.maximum_chunked_predictor_change(
                layout, coefficients, chunk_size="auto", **kwargs
            ),
            *chunking.materialize_terminal_predictions(
                layout, coefficients, chunk_size="auto", **kwargs
            ),
        )

    seen = []
    compiled = chunking._compiled_likelihood
    monkeypatch.setattr(
        chunking, "_compiled_likelihood", lambda *a: seen.append(compiled(*a)) or seen[-1]
    )
    through_tables, through_rows = read(held), read(rows)
    assert len(seen) == 1 and seen[0] is not None
    assert through_tables[0] == pytest.approx(through_rows[0], rel=1e-11)
    assert through_tables[1] == through_rows[1]
    np.testing.assert_array_equal(through_tables[2], through_rows[2])
    np.testing.assert_array_equal(through_tables[3], through_rows[3])


def test_a_straight_line_on_the_power_gives_each_row_its_own(monkeypatch):
    """A Tweedie power that moves with a numeric column is not one value for every row. Mutation
    check: a plan that asks only its tables whether the last predictor is an intercept alone."""
    features = ({"x": _spline(8)}, {}, {"u": Numeric()})
    problem = _problem(TweedieLSS, features)
    assert not joint_table_plan(problem[1], BUDGET).shares_last_predictor
    _check_geometry(problem, monkeypatch, compiled=True)


@pytest.mark.parametrize("bad", (2.0**129, np.inf, np.nan))
def test_dense_values_past_the_plain_range_keep_the_group_routes(monkeypatch, bad):
    """A finite column of any smaller size, however small its values, is served.
    Mutation check: a plan that does not look at a dense column's values."""
    _, layout, *_ = problem = _problem(TweedieLSS, DENSE["beside_an_intercept"])
    group = next(
        group
        for group in layout.predictors[0].design.group_matrices
        if type(group) is DenseGroupMatrix
    )
    held = group.M
    group.M = held.copy()
    group.M[::7] = 2.0**-200
    _check_geometry(problem, monkeypatch, compiled=True)
    group.M[5] = bad
    assert joint_table_plan(layout, BUDGET) is None
    group.M = held.astype(np.float32)
    assert joint_table_plan(layout, BUDGET) is None


def test_derived_rows_over_the_allowance_keep_the_group_routes():
    """Mutation check: a plan that charges its tables alone."""
    layout = _problem(GammaLS, DENSE["in_two_predictors"])[1]
    plan = joint_table_plan(layout, BUDGET)
    # A dense column times each of its predictor's two channels and its row weight.
    assert len(plan.derived) == 3 * len(plan.dense) == 12
    block = 8 * len(plan.derived) * _joint_tables.STACK_BLOCK_ROWS
    assert plan.table_bytes < block
    assert joint_table_plan(layout, block) is not None
    assert joint_table_plan(layout, block - 1) is None


def _assert_same_fit(monkeypatch, build, frame, y):
    """What a user reads at one set of smoothing parameters, with the tables and without."""
    searched = build().fit_reml(frame, y)
    smoothing = searched._model.fit_state.smoothing
    lambdas = {
        name: min(value, 1e-4 * smoothing.config.upper(name))
        for name, value in smoothing.lambdas.items()
    }
    seen = _row_passes(monkeypatch)
    fitted = build().fit(frame, y, lambdas=lambdas)
    assert seen["compiled"] > 0
    with monkeypatch.context() as patch:
        patch.setattr(chunking, "_joint_plan", lambda *_args: None)
        reference_search = build().fit_reml(frame, y)
        reference = build().fit(frame, y, lambdas=lambdas)
    assert searched.result_.total_effective_df == pytest.approx(
        reference_search.result_.total_effective_df, abs=0.01
    )
    assert fitted.result_.total_effective_df == pytest.approx(
        reference.result_.total_effective_df, rel=1e-9
    )
    rows = frame.iloc[::37]
    np.testing.assert_allclose(
        np.asarray(fitted.predict_link(rows)), np.asarray(reference.predict_link(rows)), rtol=1e-9
    )
    variance = np.diag(reference.covariance_)
    scale = np.sqrt(np.outer(variance, variance))
    assert np.max(np.abs(fitted.covariance_ - reference.covariance_) / scale) <= 1e-9


def test_a_fit_with_a_straight_line_reads_the_same_numbers_through_the_tables(monkeypatch):
    """A search, and then a fit at fixed smoothing parameters, whose numbers agree to rounding.
    Mutation check: the straight line's score or curvature left out of the tables."""
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        {
            "x": rng.uniform(-1, 1, N),
            "u": rng.normal(size=N),
            "g": rng.choice(["a", "b", "c", "d"], N),
        }
    )
    mean = 0.4 * np.exp(0.5 * np.sin(3 * frame["x"]) + 0.3 * frame["u"])
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean.to_numpy())).astype(float)

    def build():
        family = NegativeBinomialLS()
        return SuperLSS(
            family,
            family.mean(s("x", kind="cr", k=8), "u", cat("g")),
            family.theta("u"),
            discrete=True,
        )

    _assert_same_fit(monkeypatch, build, frame, y)
