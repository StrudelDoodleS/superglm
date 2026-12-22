"""The dense SuperLSS route's row work, cut into fixed blocks that the fit's pool runs.

A dense fit's predictors, scores, inverse links, chain rule and curvature statistics are
each read over consecutive row blocks. The cut depends on the design's shape alone, so a fit
is the same at every worker count; a design too small to repay the threads it would wake
starts no pooled section. Each test shrinks the blocks (``small_blocks``) so a few hundred
rows span several with a ragged last one.
"""

from __future__ import annotations

import threading
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm.distributional.solver._formation as formation_module
import superglm.distributional.solver.assembly as assembly_module
import superglm.distributional.solver.derivatives as derivatives_module
import superglm.distributional.solver.solver as solver_module
from superglm import GammaLS, GaussianLS, Numeric, SuperLSS, cat, s, term
from superglm._group_matrix._group_matrix_core import DenseGroupMatrix
from superglm._parallel import fit_pool, parallel_config
from superglm.distributional.families.gaussian import LowerBoundedLogLink
from superglm.distributional.family import NaturalLikelihoodEvaluation
from superglm.distributional.solver.derivatives import transform_natural_derivatives
from superglm.links import IdentityLink, InverseLink, LogLink

from ._traced_memory import own_traced_peak

ROWS = 64  # a block: 300 rows are four and a ragged fifth
N = 300
U = 2.0**-53
SECTIONS = {
    (assembly_module, "_PRODUCT_BLOCK_ROWS"),
    (derivatives_module, "_CHAIN_BLOCK_ROWS"),
    (solver_module, "_THETA_BLOCK_ROWS"),
    (formation_module, "_SQUARE_BLOCK_ROWS"),
}


@pytest.fixture
def small_blocks(monkeypatch):
    for module, name in SECTIONS:
        monkeypatch.setattr(module, name, ROWS)
    monkeypatch.setattr(formation_module, "_SQUARE_TILE_ROWS", 24)
    monkeypatch.setattr(formation_module, "_POOL_ENTRIES", 0)


@pytest.fixture
def sections(monkeypatch):
    """``(module, rows)`` of every section the dense route opens, in order."""
    opened = []
    for module, _ in SECTIONS:
        original = module.pooled_row_blocks

        def recorded(fn, n_rows, block_rows, *, _module=module, _original=original, **options):
            opened.append((_module.__name__.rpartition(".")[2], n_rows))
            return _original(fn, n_rows, block_rows, **options)

        monkeypatch.setattr(module, "pooled_row_blocks", recorded)
    return opened


def _at_workers(count, call):
    with parallel_config(n_jobs=count), fit_pool():
        return call()


def _layout_of(*slices_and_offsets):
    states = tuple(
        SimpleNamespace(name=f"p{k}", coefficient_slice=columns, offset=offset, parameter_index=k)
        for k, (columns, offset) in enumerate(slices_and_offsets)
    )
    width = states[-1].coefficient_slice.stop
    return SimpleNamespace(predictors=states, n_coefficients=width)


@pytest.mark.parametrize("order", ["C", "F"])
def test_dense_products_read_every_row_once_at_any_worker_count(small_blocks, order) -> None:
    """The predictor and score products against exact sums, and bit for bit across workers.

    A block's row is a dot product of 5 terms plus an offset; a score is a sum over all rows.
    """
    rng = np.random.default_rng(2)
    matrices = tuple(np.array(rng.normal(size=(N, w)), order=order) for w in (5, 2))
    offsets = rng.normal(size=(2, N))
    layout = _layout_of((slice(0, 5), offsets[0]), (slice(5, 7), offsets[1]))
    beta = rng.normal(size=7)
    score = rng.normal(size=(N, 2))

    def products():
        eta = assembly_module._evaluate_predictors_from_matrices(layout, beta, matrices)
        geometry = assembly_module._assemble_dense_geometry_from_matrices(
            layout, matrices, score, np.ones((N, 3)), penalty=np.zeros((7, 7)), coefficients=beta
        )
        return eta, geometry.score_data

    eta, gradient = _at_workers(1, products)
    for pooled, serial in zip(_at_workers(4, products), (eta, gradient), strict=True):
        np.testing.assert_array_equal(pooled, serial)
    assert not eta.flags.writeable

    for k, (matrix, columns) in enumerate(zip(matrices, (slice(0, 5), slice(5, 7)), strict=True)):
        for row in (0, ROWS - 1, ROWS, N - 1):
            terms = [
                Fraction(float(a)) * Fraction(float(b)) for a, b in zip(matrix[row], beta[columns])
            ]
            terms.append(Fraction(float(offsets[k, row])))
            size = float(sum(map(abs, terms)))
            assert abs(float(sum(terms)) - eta[row, k]) <= 16 * U * size
        for column in range(matrix.shape[1]):
            terms = [
                Fraction(float(a)) * Fraction(float(b))
                for a, b in zip(matrix[:, column], score[:, k])
            ]
            size = float(sum(map(abs, terms)))
            assert abs(float(sum(terms)) - gradient[columns][column]) <= 2 * N * U * size


def test_a_square_that_underflows_is_kept_in_its_own_tile(small_blocks) -> None:
    """``w x^2`` of a row whose ``x^2`` underflows, beside tiles whose squares do not.

    Mutation check: leaving the fallback out, or writing its products into a tile of
    another length, loses the small column's 1e-280 or counts a row twice.
    """
    rng = np.random.default_rng(5)
    matrix = rng.uniform(0.5, 2.0, (N, 3))
    matrix[:, 1] = 0.0
    matrix[N - 3, 1] = 1e-170
    weights = np.full(N, 1e60)
    expected = [
        float(sum(Fraction(float(x)) ** 2 * Fraction(float(w)) for x, w in zip(column, weights)))
        for column in matrix.T
    ]
    assert matrix[N - 3, 1] ** 2 == 0.0 and expected[1] > 1e-281
    layout = _layout_of((slice(0, 3), np.zeros(N)))
    for workers in (1, 4):
        formed = _at_workers(
            workers,
            lambda: formation_module.dense_formation(layout, (matrix,), weights[:, None]),
        )
        np.testing.assert_allclose(formed.majorant, expected, rtol=4 * N * U)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("large_row", [-1, 1], ids=["separate-tiles", "same-tile"])
def test_rank_is_certified_when_only_the_unweighted_square_overflows(large_row) -> None:
    """Pin the full rank of the untiled calculation in either row order.

    The large row contributes 4 to each diagonal even though squaring it first overflows.
    Tiling with only an underflow check loses a slope and reports a zero standard error
    when the tiny row and the large one fall in different tiles.
    """
    i = np.arange(2048)
    x = 1.0 - 2.0 * (i % 2)
    contrast = 1.0 - 2.0 * ((i // 2) % 2)
    design = np.column_stack((x, x + 2.0**-23 * contrast))
    rows = np.vstack(([2.0**-600] * 2, design, [2.0**512] * 2))
    weights = np.r_[1.0, np.ones(len(i)), 2.0**-1022]
    y = np.r_[0.0, 1.0 - 2.0 * ((i // 4) % 2), 0.0]
    order = np.arange(len(y))
    order[large_row], order[-1] = order[-1], order[large_row]
    frame = pd.DataFrame(rows[order], columns=["x", "z"])
    family = GaussianLS(scale_floor=0.0)
    model = SuperLSS(
        family,
        family.location(term("x", Numeric()), term("z", Numeric())),
        family.scale(),
        discrete=False,
    )
    with parallel_config(n_jobs=1):
        model.fit(frame, y[order], sample_weight=weights[order])
    solver = model._require_fitted().fit_state.solver_result
    assert solver.converged and solver.terminal_curvature.certified
    assert solver.terminal_rank.rank == 4
    assert model.result_.total_effective_df == pytest.approx(4.0)
    assert np.all(np.diag(model.covariance_) > 0.0)


def test_the_curvature_statistics_hold_no_copy_of_the_design() -> None:
    """Mutation check: squaring the whole design holds a second copy of it."""
    n = 40_000
    matrix = np.random.default_rng(0).normal(size=(n, 40))
    channels = np.random.default_rng(1).uniform(0.5, 2.0, (n, 1))
    layout = _layout_of((slice(0, 40), np.zeros(n)))
    with parallel_config(n_jobs=1):
        peak, formed = own_traced_peak(
            formation_module.dense_formation, layout, (matrix,), channels
        )
    np.testing.assert_allclose(formed.majorant, (matrix * matrix).T @ channels[:, 0], rtol=1e-12)
    assert peak < 0.5 * matrix.nbytes


def test_a_chunks_statistic_starts_no_section_of_its_own(small_blocks, sections) -> None:
    """A chunk's statistic already runs on a pool thread, where a section would start threads.

    Mutation check: pooling inside ``_weighted_squares`` opens one here.
    """
    matrix = np.random.default_rng(0).normal(size=(N, 4))
    weights = np.random.default_rng(1).uniform(size=N)
    absolute = formation_module.abs_group(DenseGroupMatrix(matrix))
    squares = absolute.square_partial(0, N, weights)
    np.testing.assert_allclose(squares, (matrix * matrix).T @ weights, rtol=4 * N * U)
    assert sections == []
    formation_module.dense_formation(
        _layout_of((slice(0, 4), np.zeros(N))), (matrix,), weights[:, None]
    )
    assert sections == [("_formation", N)]


def _evaluation(score, hessian):
    return NaturalLikelihoodEvaluation(
        optimizing_log_likelihood=np.zeros(len(score)),
        parameter_independent_carrier=np.zeros(len(score)),
        score=score,
        hessian_packed=hessian,
    )


@pytest.mark.parametrize("lost_row", [None, 0, N - 1])
def test_the_chain_rule_in_blocks_holds_each_rows_own_bits(small_blocks, lost_row) -> None:
    """Every row as it is evaluated alone, with a product to rescale in one block or in none.

    Mutation check: reading only one block's status publishes the lost product as zero.
    """
    rng = np.random.default_rng(4)
    eta = rng.normal(size=(N, 2))
    score, hessian = rng.normal(size=(N, 2)), rng.normal(size=(N, 3))
    if lost_row is not None:  # H e^a e^b with e^a H below float64's range and the result inside
        eta[lost_row] = (-400.0, 400.0)
        hessian[lost_row] = (0.0, 1e-200, 0.0)
        score[lost_row] = 0.0
    links = (LogLink(), LogLink())

    def transformed():
        return transform_natural_derivatives(_evaluation(score, hessian), eta, links)

    whole = _at_workers(1, transformed)
    pooled = _at_workers(4, transformed)
    for name in ("score_eta", "hessian_eta_packed", "curvature_packed"):
        np.testing.assert_array_equal(getattr(whole, name), getattr(pooled, name))
        alone = [
            getattr(
                transform_natural_derivatives(
                    _evaluation(score[i : i + 1], hessian[i : i + 1]), eta[i : i + 1], links
                ),
                name,
            )[0]
            for i in range(N)
        ]
        np.testing.assert_array_equal(getattr(whole, name), np.array(alone))
    if lost_row is not None:
        assert whole.hessian_eta_packed[lost_row, 1] == pytest.approx(1e-200, rel=1e-12)


class _SteeperLog(LogLink):
    """A subclass whose derivatives are not its inverse."""

    def inverse(self, eta):
        return np.exp(2.0 * eta)

    def deriv_inverse(self, eta):
        return 2.0 * np.exp(2.0 * eta)

    def deriv2_inverse(self, eta):
        return 4.0 * np.exp(2.0 * eta)


def _overridden(**methods) -> LogLink:
    link = LogLink()
    for name, method in methods.items():
        setattr(link, name, method)
    return link


@pytest.mark.parametrize(
    "link",
    [
        LogLink(),
        IdentityLink(),
        LowerBoundedLogLink(0.5),
        _SteeperLog(),
        _overridden(deriv_inverse=lambda eta: 3.0 * np.exp(eta)),
        _overridden(deriv2_inverse=lambda eta: 5.0 * np.exp(eta)),
        _overridden(inverse=lambda eta: 1.0 + np.exp(eta)),
    ],
    ids=["log", "identity", "floored", "subclass", "own-first", "own-second", "own-inverse"],
)
def test_given_parameters_change_no_links_derivatives(link) -> None:
    """Only a plain log link's values are its derivatives; any other keeps the methods it has.

    Mutation check: reading them for a log link that overrides ``deriv2_inverse`` alone, which
    ``compiled_link_eligible`` allows, loses the override.
    """
    rng = np.random.default_rng(6)
    eta = rng.normal(size=(7, 1))
    evaluation = _evaluation(rng.normal(size=(7, 1)), rng.normal(size=(7, 1)))
    theta = np.asarray(link.inverse(eta[:, 0]))[:, None]
    given = transform_natural_derivatives(evaluation, eta, (link,), theta=theta)
    formed = transform_natural_derivatives(evaluation, eta, (link,))
    np.testing.assert_array_equal(given.score_eta, formed.score_eta)
    np.testing.assert_array_equal(given.hessian_eta_packed, formed.hessian_eta_packed)


def test_given_parameters_keep_the_derivative_checks() -> None:
    evaluation = _evaluation(np.ones((2, 1)), np.ones((2, 1)))
    eta = np.zeros((2, 1))
    with pytest.raises(ValueError, match="theta shape"):
        transform_natural_derivatives(evaluation, eta, (LogLink(),), theta=np.ones(2))
    with pytest.raises(ValueError, match="finite.*deriv_inverse"):
        transform_natural_derivatives(evaluation, eta, (LogLink(),), theta=np.full((2, 1), np.inf))


class _RecordingLog(LogLink):
    """A user's link, which never promised to be thread-safe or to read each row alone."""

    def __init__(self):
        self.reads = []

    def inverse(self, eta):
        self.reads.append((threading.get_ident(), len(eta)))
        return np.exp(eta - np.max(eta))


def test_only_the_packages_own_links_are_read_in_blocks(small_blocks, sections) -> None:
    """A user's class, an overridden instance and a link with a domain keep one whole column.

    Mutation check: cutting a column whose inverse reads its maximum changes its values.
    """
    eta = np.random.default_rng(8).uniform(0.1, 2.0, size=(N, 4))
    subclass = _RecordingLog()
    own_inverse = _overridden(inverse=lambda values: np.exp(values - np.max(values)))
    links = (LogLink(), subclass, own_inverse, InverseLink())
    context = SimpleNamespace(links=links)
    serial = _at_workers(1, lambda: solver_module._theta_from_eta(context, eta))
    subclass.reads.clear()
    sections.clear()
    theta = _at_workers(4, lambda: solver_module._theta_from_eta(context, eta))

    assert sections == [("solver", N)]
    assert subclass.reads == [(threading.get_ident(), N)]
    np.testing.assert_array_equal(theta, serial)
    whole = np.exp(eta[:, 1:3] - np.max(eta[:, 1:3], axis=0))
    np.testing.assert_array_equal(theta[:, 1:3], whole)
    np.testing.assert_allclose(theta[:, 0], np.exp(eta[:, 0]), rtol=4 * U)
    np.testing.assert_allclose(theta[:, 3], 1.0 / eta[:, 3], rtol=4 * U)
    assert not theta.flags.writeable


def test_a_bad_row_in_any_block_is_refused_as_before(small_blocks) -> None:
    """An overflow in the last block, and a predictor outside its link's domain."""
    eta = np.ones((N, 2))
    eta[-1, 1] = 800.0
    overflowing = SimpleNamespace(links=(LogLink(), LogLink()))
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="inverse link 1 produced"):
        _at_workers(4, lambda: solver_module._theta_from_eta(overflowing, eta))
    eta[-1, 1] = -1.0
    outside = SimpleNamespace(links=(LogLink(), InverseLink()))
    with pytest.raises(ValueError, match="linear predictor 1 left link domain"):
        _at_workers(4, lambda: solver_module._theta_from_eta(outside, eta))


_EVERY_SECTION = ["assembly", "assembly", "solver", "solver", "derivatives", "_formation"]


@pytest.mark.parametrize(("n", "opened"), [(20_000, []), (60_000, []), (2**18, _EVERY_SECTION)])
def test_a_section_opens_only_where_its_rows_repay_the_threads(sections, n, opened) -> None:
    """At the shipped sizes, for a narrow design of two blocks, of four and of many.

    Handing out a section of tens of microseconds costs more than it saves, and a fit opens
    hundreds. Mutation check: any section opened past its first block fails a small case.
    """
    width = 9
    layout = _layout_of((slice(0, width), np.zeros(n)))
    matrices, links = (np.ones((n, width)),), (LogLink(), LogLink())
    eta = np.zeros((n, 2))
    assembly_module._evaluate_predictors_from_matrices(layout, np.zeros(width), matrices)
    assembly_module._score_product(matrices[0], np.ones(n))
    solver_module._theta_from_eta(SimpleNamespace(links=links), eta)
    transform_natural_derivatives(_evaluation(np.ones((n, 2)), np.ones((n, 3))), eta, links)
    formation_module.dense_formation(layout, matrices, np.ones((n, 1)))

    assert [module for module, _ in sections] == opened


def _fitted(n_jobs):
    rng = np.random.default_rng(11)
    frame = pd.DataFrame({"a": rng.uniform(0.0, 6.0, N), "g": rng.choice(["u", "v", "w"], N)})
    y = rng.gamma(2.0, np.exp(1.0 + 0.4 * np.sin(frame["a"])) / 2.0)
    family = GammaLS()
    model = SuperLSS(
        family,
        family.mean(s("a", k=6), cat("g")),
        family.scale(cat("g")),
        discrete=False,
    )
    with parallel_config(n_jobs=n_jobs):
        return model.fit_reml(frame, y), frame


def test_a_dense_fit_in_blocks_is_the_fit_in_one(monkeypatch, sections) -> None:
    """A complete fit dispatches every section, is the same at any worker count, and agrees
    with the one-block fit, which opens none of the per-iteration sections and, given its
    parameters, never evaluates a log link's derivatives."""
    derivatives = []
    for name in ("deriv_inverse", "deriv2_inverse"):
        original = getattr(LogLink, name)
        monkeypatch.setattr(
            LogLink,
            name,
            lambda self, eta, _name=name, _original=original: (
                derivatives.append((_name, len(eta))) or _original(self, eta)
            ),
        )
    one, frame = _fitted(1)
    assert {module for module, _ in sections} <= {"_formation"}
    assert ("deriv2_inverse", N) not in derivatives

    for module, name in SECTIONS:
        monkeypatch.setattr(module, name, ROWS)
    monkeypatch.setattr(formation_module, "_POOL_ENTRIES", 0)
    sections.clear()
    serial, _ = _fitted(1)
    assert {module for module, _ in sections} == {"assembly", "derivatives", "solver", "_formation"}
    pooled, _ = _fitted(4)
    np.testing.assert_array_equal(pooled.predict(frame), serial.predict(frame))
    assert pooled.result_.log_likelihood == serial.result_.log_likelihood
    np.testing.assert_allclose(serial.predict(frame), one.predict(frame), rtol=1e-8)
    assert serial.result_.converged and one.result_.converged
