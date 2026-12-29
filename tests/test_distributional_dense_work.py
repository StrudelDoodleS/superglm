"""A SuperLSS fit does each piece of dense coefficient-space work once.

With a random effect of a few thousand levels the curvature is a few thousand wide, and a
fit's cost is then how many times that matrix is factored, checked and copied. These tests
count that work, and check that each cheaper route gives the answer of the one it replaced.
"""

import gc
import pickle
import warnings
from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest
import scipy.linalg

import superglm.distributional.results.solver as solver_results
import superglm.distributional.solver.assembly as assembly_module
import superglm.distributional.solver.certificate as certificate
import superglm.distributional.solver.curvature as curvature_module
import superglm.distributional.solver.solver as solver_module
import superglm.solvers.rank as rank
from superglm import GammaLS, NegativeBinomialLS, SuperLSS, re, s
from superglm.distributional.inference import compute_joint_inference
from superglm.distributional.serialization import pickle_state
from superglm.distributional.smoothing.penalty_face import build_penalty_face
from superglm.distributional.solver.assembly import GroupedGeometryAccumulator
from superglm.reml.efs_update import EFSComponentState, wood_fasiolo_update
from superglm.types import LambdaPolicy

LEVELS = 40


def _fit(family=None, **options):
    rng = np.random.default_rng(11)
    n = 4000
    x, g = rng.uniform(size=n), rng.integers(LEVELS, size=n)
    mean = np.exp(0.4 * np.sin(5 * x) + 0.35 * rng.normal(size=LEVELS)[g])
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean)) + 0.5 * (family is not None)
    frame = pd.DataFrame({"x": x, "g": [f"g{level:02d}" for level in g]})
    family = NegativeBinomialLS() if family is None else family
    second = getattr(family, family.parameters[1].name)
    model = SuperLSS(family, family.mean(s("x", k=8), re("g")), second(s("x", k=5)), discrete=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y, **options)
    return model._model


def _positive_definite(width, condition=1e4, seed=5):
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(width, width)))[0]
    matrix = (basis * np.geomspace(1.0, condition, width)) @ basis.T
    return 0.5 * (matrix + matrix.T)


def _spy(monkeypatch, owner, name, calls, *, when=lambda *args, **kwargs: True):
    original = getattr(owner, name)

    def counted(*args, **kwargs):
        if when(*args, **kwargs):
            calls.append(name)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, counted)


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.pins_behaviour
def test_a_fit_factors_its_curvature_once_a_step_and_twice_a_decision(monkeypatch):
    """Pins one Cholesky per Newton step, and per terminal decision its factor and its certificate.

    Uses ``GammaLS`` (no held columns); a held parameter adds one terminal covariance refit.
    Kills: factoring the terminal matrix again for the certificate, inverting the factor to
    bound its smallest eigenvalue, a tridiagonal reduction for the recorded smallest
    eigenvalue, and decomposing each fit's penalty at full width.
    """
    factored, attempts, stepped, decisions, certificates, others = [], [], [], [], [], []
    step = solver_module._solve_direction

    def stepping(*args, **kwargs):
        before = len(attempts)
        result = step(*args, **kwargs)
        stepped.extend(attempts[before:])
        return result

    def wide(*args, **_kwargs):
        return any(np.ndim(value) == 2 and len(value) > LEVELS for value in args)

    def of_the_fit(*_args, layout=None, **_kwargs):
        return layout is None or layout.n_coefficients > LEVELS

    monkeypatch.setattr(curvature_module, "_LANCZOS_WIDTH", LEVELS)
    _spy(monkeypatch, scipy.linalg, "cholesky", factored, when=wide)
    monkeypatch.setattr(solver_module, "_solve_direction", stepping)
    _spy(monkeypatch, solver_module, "decompose_gram", attempts, when=wide)
    _spy(monkeypatch, solver_results, "decompose_gram", attempts, when=wide)
    _spy(monkeypatch, solver_module, "resolve_curvature", decisions, when=wide)
    _spy(monkeypatch, certificate, "certify_terminal_rank", certificates, when=of_the_fit)
    for name in ("eigvalsh", "eigh"):
        _spy(monkeypatch, np.linalg, name, others, when=wide)
    _spy(
        monkeypatch,
        scipy.linalg,
        "get_lapack_funcs",
        others,
        when=lambda name, *_, **__: name == "trtri",
    )
    fitted = _fit(GammaLS())
    fits = len(fitted.smoothing.coefficient_fits)
    assert fitted.smoothing.converged and fits > 4
    assert len(decisions) == len(certificates) == fits
    # Every other one is a step's, but the starting values'.
    assert len(attempts) == len(stepped) + 1
    assert len(factored) == len(attempts) + len(decisions) + len(certificates)
    assert others == []


@pytest.mark.usefixtures("scale_at_the_fitted_means")
@pytest.mark.pins_behaviour
def test_a_search_validates_each_penalty_once(monkeypatch):
    """Pins that rounds do not re-validate a component's penalty for symmetry and definiteness.

    Uses ``GammaLS`` (no held columns); an endgame-free search with held columns takes a gradient pass per round.
    """
    validated = []
    _spy(monkeypatch, EFSComponentState, "__post_init__", validated)
    fitted = _fit(GammaLS(), outer="efs")
    assert len(fitted.smoothing.history) >= 4
    # The start's evidence, and the gradient pass that measures the slope at the stop.
    assert len(validated) <= 2 * len(fitted.layout.penalties)


def test_assembled_matrices_are_handed_over(monkeypatch):
    """Kills copying the data curvature into the geometry, and again into the reuse record,
    and validating the fit's penalty again at every assembly."""
    finished, records, validated = [], [], []
    for module in (assembly_module, solver_module):
        _spy(
            monkeypatch,
            module,
            "validated_dense_penalty",
            validated,
            when=lambda _penalty, width: width > LEVELS,
        )
    finish = GroupedGeometryAccumulator.finish

    def recorded(self):
        buffer = self._curvature
        geometry = finish(self)
        finished.append(np.shares_memory(geometry.data_curvature, buffer))
        return geometry

    remember = solver_module._DenseObservedReuseSession.remember

    def remembered(self, result, *args, **kwargs):
        remember(self, result, *args, **kwargs)
        record = self._chunk_results.get(id(result))
        if record is not None:
            records.append(record.data_curvature is result.terminal_data_curvature)

    monkeypatch.setattr(GroupedGeometryAccumulator, "finish", recorded)
    monkeypatch.setattr(solver_module._DenseObservedReuseSession, "remember", remembered)
    fits = len(_fit().smoothing.coefficient_fits)
    assert len(finished) > fits and all(finished)
    assert records and all(records)
    # Each coefficient fit's assembly, the starting values', and the terminal held-parameter refit.
    assert len(validated) == fits + 2


def _wide_arrays(value, width):
    """The names of ``value``'s arrays of a coefficient-square's size, ranks included."""
    found = []
    for field in fields(value):
        item = getattr(value, field.name)
        if isinstance(item, np.ndarray) and item.shape == (width, width):
            found.append(field.name)
        elif isinstance(item, rank.RankDecomposition):
            found.extend(f"{field.name}.{name}" for name in _wide_arrays(item, width))
    return found


def test_a_search_keeps_coefficient_square_matrices_for_its_terminal_fit_alone():
    """Kills holding every past fit's matrices: four a fit, for as long as the model lives."""
    fitted = _fit()
    smoothing, width = fitted.smoothing, fitted.layout.n_coefficients
    past = [fit for fit in smoothing.coefficient_fits if fit is not smoothing.terminal_fit]
    assert len(past) > 3
    assert all(_wide_arrays(fit, width) == [] for fit in past)
    assert set(_wide_arrays(smoothing.terminal_fit, width)) == {
        "penalty",
        "terminal_data_curvature",
        "terminal_penalized_curvature",
        "terminal_rank.cholesky_factor",
    }
    # What a past fit still says.
    assert all(fit.terminal_rank.rank == fit.terminal_curvature.rank for fit in past)
    assert all(replace(fit, score_relative=0.0).penalty is None for fit in past)
    restored = pickle.loads(pickle_state(fitted)).smoothing
    assert [fit.penalty is None for fit in restored.coefficient_fits] == [
        fit.penalty is None for fit in smoothing.coefficient_fits
    ]

    full = _fit(retain_history_rows=True)
    assert all(len(_wide_arrays(fit, width)) == 4 for fit in full.smoothing.coefficient_fits)
    np.testing.assert_array_equal(
        full.smoothing.terminal_fit.coefficients, smoothing.terminal_fit.coefficients
    )


def test_a_search_releases_each_fit_as_it_leaves_it(monkeypatch):
    """Kills releasing only at the end, where the search has already peaked."""
    import superglm.distributional.smoothing.loop as loop

    live = []
    compact = loop.compact_coefficient_history

    def measured(fits, history, **kwargs):
        compact(fits, history, **kwargs)
        gc.collect()
        live.append(sum(fit.penalty is not None for fit in fits))

    monkeypatch.setattr(loop, "compact_coefficient_history", measured)
    _fit(outer="efs")
    assert len(live) > 4 and max(live) == 1


def _solve_cases():
    rng = np.random.default_rng(3)
    width = 6
    definite = _positive_definite(width)
    dependent = rng.normal(size=(width, width - 1))
    deficient = dependent @ dependent.T
    inactive = definite.copy()
    inactive[2], inactive[:, 2] = 0.0, 0.0
    tiny = np.diag([1.0, 1e-309, 2.0, 3.0, 4.0, 5.0])
    return {
        "definite": rank.decompose_gram(definite),
        "representative": rank.decompose_gram(deficient),
        "inactive": rank.decompose_gram(inactive),
        "spectral": rank.decompose_gram(deficient - 0.3 * np.eye(width), allow_indefinite=True),
        "deferred": rank.decompose_factor(tiny),
        "none": rank.decompose_gram(np.zeros((width, width))),
    }


@pytest.mark.parametrize("case", sorted(_solve_cases()))
def test_a_matrix_solve_is_the_solve_of_each_column(case):
    decomposition = _solve_cases()[case]
    assert (decomposition.equilibrated_solution_basis is not None) == (case == "deferred")
    rhs = np.random.default_rng(8).normal(size=(6, 4))
    if case == "deferred":
        rhs[1] *= 1e-320  # the action of a subnormal column scale stays representable
    columns = np.column_stack([decomposition.solve(column) for column in rhs.T])
    solved = decomposition.solve(rhs)
    scale = np.max(np.abs(columns), axis=0)
    assert np.all(np.abs(solved - columns) <= 1e-12 * scale)
    with pytest.raises(ValueError, match="rhs width"):
        decomposition.solve(rhs[:5])


def test_the_influence_takes_one_solve_on_the_fit_and_on_a_face(monkeypatch):
    """Kills a solve per coefficient; the values are those of the columns."""
    fitted = _fit()
    layout, result = fitted.layout, fitted.smoothing.terminal_fit
    face = build_penalty_face(layout, ("mean:x#wiggle",))
    reduced = rank.decompose_gram(face.reduce_matrix(result.terminal_penalized_curvature))
    faced = replace(
        result,
        coefficient_face=face,
        terminal_reduced_rank=reduced,
        terminal_rank=face.lift_rank_decomposition(reduced),
    )
    for fit in (result, faced):
        data = np.asarray(fit.terminal_data_curvature)
        columns = np.column_stack([fit.solve_terminal(column) for column in data.T])
        calls = []
        with monkeypatch.context() as patched:
            _spy(patched, rank.RankDecomposition, "solve", calls)
            inference = compute_joint_inference(layout, fit)
        assert len(calls) == 1
        np.testing.assert_allclose(inference.influence, columns, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("condition", [1.0, 1e6, 1e10, 1e12])
@pytest.mark.parametrize("width", [2, 30, 120])
def test_the_smallest_eigenvalue_bound_decides_as_the_inverse_does(width, condition):
    """The triangular solves never claim a floor the inverse's norm would not.

    Mutation check: without the negated off-diagonal the sums bound nothing.
    """
    factor = np.linalg.cholesky(_positive_definite(width, condition))
    inverse, _ = scipy.linalg.lapack.dtrtri(factor, lower=1)
    exact = 1.0 / np.linalg.norm(inverse) ** 2
    for floor in exact * np.array([0.0, 1e-9, 0.5, 0.999, 1.001, 10.0]):
        bound = rank._smallest_eigenvalue_bound(factor, floor)
        assert bound <= exact * (1.0 + 1e-10)
        assert (bound > floor) == (exact > floor)


@pytest.mark.parametrize("width", [3, 40, 250])
def test_a_breakdown_refuses_only_what_the_eigenvalues_refuse(width):
    """A Cholesky that breaks down settles a resolved negative eigenvalue and no other.

    Mutation check: with no lift, the semidefinite matrix is refused too.
    """
    # Equal correlations r: the smallest eigenvalue is 1 + (width - 1) r, on the ones vector.
    bar = max(100.0, width) * np.finfo(float).eps
    for smallest, proved in ((0.0, False), (-bar / 2, False), (-1e-6, True), (-0.5, True)):
        correlation = (smallest - 1.0) / (width - 1)
        equilibrated = np.full((width, width), correlation)
        np.fill_diagonal(equilibrated, 1.0)
        assert rank._cholesky_proves_indefinite(equilibrated) is proved
        if proved:
            with pytest.raises(ValueError, match="materially indefinite"):
                rank.decompose_gram(equilibrated)
        else:
            assert rank.decompose_gram(equilibrated).rank == width - 1


def test_a_penalty_is_refused_by_its_blocks_exactly_where_the_whole_is(monkeypatch):
    """The blocks' refusal, and the whole's where a block alone is stricter.

    Mutation check: without the whole matrix's word, the last case is refused.
    """
    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])
    good = scipy.linalg.block_diag(3.0, np.array([[2.0, 1.0], [1.0, 2.0]]), 0.0, 5.0)
    with monkeypatch.context() as patched:
        _spy(patched, rank, "_decompose_gram", calls := [])
        rank.require_semidefinite_gram(good)
        rank.require_semidefinite_gram(np.zeros((3, 3)))
    assert calls == []
    for bad in (scipy.linalg.block_diag(4.0, indefinite), np.diag([1.0, -1.0]), indefinite):
        with pytest.raises(ValueError):
            rank.decompose_gram(bad)
        with pytest.raises(ValueError):
            rank.require_semidefinite_gram(bad)
    # A negative eigenvalue past 100 eps, the bar of a 2 x 2 block, inside 400 eps, the
    # bar at order 400.
    slight = np.array([[1.0, 1.0 + 2.0e-13], [1.0 + 2.0e-13, 1.0]])
    with pytest.raises(ValueError, match="materially indefinite"):
        rank.decompose_gram(slight)
    wide = scipy.linalg.block_diag(slight, np.eye(1200))
    rank.decompose_gram(wide)
    rank.require_semidefinite_gram(wide)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("width", [1, 200, 201, 260])
def test_the_recorded_smallest_eigenvalue_is_the_eigensolvers(width, monkeypatch):
    """Pins that the diagnostic smallest eigenvalue matches the eigensolver within 5e-4 relative.

    Also pins that the dense eigensolver is called only up to width 200 (Lanczos above that).
    """
    for matrix in (0.25 * _positive_definite(width), 3.0 * np.eye(width)):
        decomposition = rank.decompose_gram(matrix)
        expected = np.linalg.eigvalsh(matrix)[0]
        with monkeypatch.context() as patched:
            _spy(patched, np.linalg, "eigvalsh", reduced := [])
            actual = curvature_module._smallest_eigenvalue(matrix, decomposition)
        assert actual == pytest.approx(expected, rel=5e-4)
        assert len(reduced) == (width <= curvature_module._LANCZOS_WIDTH)


def test_eigenvalues_crowding_the_smallest_cost_few_solves(monkeypatch):
    """If this fails, a fit with a random effect of thin levels takes many times longer.

    Checks that a crowded smallest eigenvalue is found within 5e-4 relative in at most 200 solves.
    """
    width = 260
    axes = np.linalg.qr(np.random.default_rng(3).normal(size=(width, width)))[0]
    values = np.append(1.0, 1.0 + np.geomspace(5e-10, 50.0, width - 1))
    matrix = (axes * values) @ axes.T
    matrix = 0.5 * (matrix + matrix.T)
    decomposition = rank.decompose_gram(matrix)
    _spy(monkeypatch, curvature_module._Inverse, "matvec", solves := [])
    actual = curvature_module._smallest_eigenvalue(matrix, decomposition)
    assert actual == pytest.approx(1.0, rel=5e-4)
    assert len(solves) <= 200


@pytest.mark.parametrize("case", ["certified", "uncertified", "deficient"])
def test_a_certificate_handed_the_formed_decision_decides_as_if_it_formed_it(case):
    """The policy's decomposition, passed on, changes no field of the certified one."""
    width = 24
    matrix = _positive_definite(width)
    bound = 1e-9
    if case != "certified":
        # One direction inside the bound of the cut: kept by the rows, or dropped by them.
        column = np.random.default_rng(1).normal(size=width)
        size = 1e-10 if case == "uncertified" else 0.0
        matrix = matrix - np.outer(matrix @ column, matrix @ column) / (column @ matrix @ column)
        matrix = 0.5 * (matrix + matrix.T) + size * np.diag(np.diag(matrix))
        bound = 1e-6

    def project(basis):
        block = basis.T @ matrix @ basis
        return rank.SymmetricGreyProjection(block, matrix @ basis, 0.0, 0.0)

    formed = rank.decompose_gram(matrix)
    expected = rank.decompose_symmetric_deflated(matrix, project, formation_bound=bound)
    decided = rank.decompose_symmetric_deflated(
        matrix, project, formation_bound=bound, formed=formed
    )
    assert (expected.grey_subspace["rows_read"] == 0.0) == (case == "certified")
    for field in fields(expected):
        left, right = getattr(expected, field.name), getattr(decided, field.name)
        if isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        else:
            assert left == right


def test_a_diagonal_penalty_is_read_off_its_diagonal(monkeypatch):
    """A random effect's identity penalty needs no eigendecomposition and no matrix product."""
    width = 12
    matrix = _positive_definite(width)
    inverse = np.linalg.inv(matrix)
    inverse = 0.5 * (inverse + inverse.T)
    beta = np.random.default_rng(4).normal(size=width)
    penalty = np.diag(np.linspace(0.5, 2.0, width))
    with monkeypatch.context() as patched:
        patched.setattr(np.linalg, "eigvalsh", lambda *_: pytest.fail("diagonal eigenvalues"))
        state = EFSComponentState(
            "g", slice(0, width), penalty, float(width), 2.0, LambdaPolicy.estimate()
        )
    moved = state.at(rank=float(width), lambda_value=3.0)
    assert moved.penalty is state.penalty
    assert moved.lambda_value == 3.0 and state.lambda_value == 2.0
    update = wood_fasiolo_update((moved,), beta, inverse)
    assert update.trace_terms["g"] == pytest.approx(np.trace(inverse @ penalty), rel=1e-13)
    size = np.sum(np.abs(inverse) * penalty)
    assert moved.absolute_inverse_trace(inverse) == pytest.approx(size, rel=1e-13)
    with pytest.raises(ValueError, match="estimated lambda_value must be positive"):
        state.at(rank=1.0, lambda_value=0.0)
    with pytest.raises(ValueError, match="positive semidefinite"):
        EFSComponentState("g", slice(0, 2), np.diag([1.0, -1.0]), 1.0, 1.0, LambdaPolicy.estimate())
