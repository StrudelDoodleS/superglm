"""Tests for reading the EDF diagonal without the full product, AICc spare room, and ``edf1``.

The effective degrees of freedom (EDF) of coefficient j is entry j of ``diag(H^+ D)``, where ``D``
is the centred data Gram, ``S`` is the quadratic penalty, and ``H = D + S``. These tests check
that neither direct IRLS (including its rescaled fallback) nor proximal BCD forms the full
p-by-p product. They also check that ``influence_diagonal`` and ``RankDecomposition.solved_shares``
read each entry off the smaller of ``D`` and ``S`` (covering unpenalised fits, penalised
near-copies, shared copies and post-fit shape repairs), that AICc is ``inf`` when rounding leaves
a tiny sliver of spare room, and that ``_rank_edf1`` takes both parts of ``diag(2F - F^2)`` from
one ``F``.
"""

from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superglm import Constraint, Numeric, Piecewise, Spline, SuperGLM
from superglm.distributions import Gaussian
from superglm.links import IdentityLink
from superglm.model.state_ops import face_record_at
from superglm.penalties.ridge import Ridge
from superglm.solvers.rank import (
    decompose_factor,
    decompose_gram,
    decompose_gram_if_authoritative,
    face_pseudo_inverse,
)
from superglm.types import GroupSlice

U = np.finfo(np.float64).eps / 2


class _RefusesProducts(np.ndarray):
    """``ndarray`` subclass that raises on 2D matrix multiplication.

    Arrays derived from it via ufuncs (such as ``np.ldexp`` or addition) inherit the same guard.
    """

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if ufunc is np.matmul and all(np.ndim(value) == 2 for value in inputs):
            raise AssertionError("the full product with the data Gram was formed")
        plain = [np.asarray(value) for value in inputs]
        result = getattr(ufunc, method)(*plain, **kwargs)
        return result.view(_RefusesProducts) if isinstance(result, np.ndarray) else result


@pytest.mark.parametrize("on_face", [False, True], ids=["free", "on a face"])
@pytest.mark.parametrize("exponent", [0, -1030], ids=["ordinary", "inverse overflows"])
def test_the_direct_solver_reads_the_edf_without_the_full_product(exponent, on_face):
    """Check that direct IRLS (``_feature_edf``) reads EDF without forming ``H^+ D`` or ``H^+ S``.

    The entries are short binary fractions, so scaling by ``2**-1030`` adds no rounding error and
    the EDF matches the scale-1 closed-form solve, free or on an active constraint face (the
    coefficients a shape-constrained fit leaves free). At ``2**-1030`` the unscaled inverse
    overflows float64, so a finite matching answer confirms the rescaled fallback ran. Off a
    face, the unpenalised first column reads 1.

    Mutation: forming ``inverse @ data_gram`` or ``inverse @ penalty`` raises on its case (first
    reading, off-face fallback or on-face fallback); using ``diagonal_of_product`` instead of
    ``influence_diagonal`` off a face fails ``edf[0] == 1.0``; skipping the finiteness check
    fails both overflow cases.
    """
    from superglm.solvers.irls_direct._finalise import _feature_edf

    face = np.eye(3)[:, 1:] if on_face else None
    rows = np.array([[1.0, 0.5, 0.25], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    data, penalty = rows.T @ rows, np.diag([0.0, 0.5, 2.0])
    gram, scaled_penalty = np.ldexp(data, exponent), np.ldexp(penalty, exponent)
    hessian = gram + scaled_penalty
    decomposition = decompose_gram_if_authoritative(
        hessian if face is None else face.T @ hessian @ face, psd_by_construction=True
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        inverse = face_pseudo_inverse(decomposition, face)
    assert np.all(np.isfinite(inverse)) == (exponent == 0)

    centered = SimpleNamespace(
        data_gram=gram.view(_RefusesProducts),
        hessian=hessian,
        penalty=scaled_penalty.view(_RefusesProducts),
    )
    edf, edf1 = _feature_edf(
        centered, decomposition, lambda scale: pytest.fail("the Gram decides"), face, inverse
    )

    basis = np.eye(3) if face is None else face
    on_basis = basis.T @ (data + penalty) @ basis
    exact = np.diag(basis @ np.linalg.solve(on_basis, basis.T @ data))
    # an inverse's forward error, kappa u, on entries of order one
    np.testing.assert_allclose(edf, exact, rtol=0, atol=64 * U * np.linalg.cond(on_basis))
    assert on_face or edf[0] == 1.0  # unpenalised column reads 1 from S with no rounding
    assert edf1 is None


def test_coordinate_descent_reads_the_edf_without_the_full_product(monkeypatch):
    """Check that proximal BCD reads EDF without ``H^+ D`` and reads 1 on unpenalised columns.

    A Gaussian identity-link fit through ``fit_pirls`` puts a ``Ridge`` selection penalty on two
    centred, correlated columns beside eight unpenalised columns, so off-diagonal terms enter
    ``diag(H^+ D)``. The reference is the closed-form ridge influence diagonal, and each
    unpenalised column must equal 1.

    Mutation: restoring ``np.diag(inverse @ data_gram)`` in ``solvers/pirls.py`` raises; always
    reading ``D`` (in ``influence_diagonal`` or ``solvers/pirls.py``) fails the equality check.
    """
    import superglm.solvers.pirls as pirls

    real = pirls.build_centered_system

    def guarded(**kwargs):
        system = real(**kwargs)
        return replace(system, data_gram=system.data_gram.view(_RefusesProducts))

    monkeypatch.setattr(pirls, "build_centered_system", guarded)
    rng = np.random.default_rng(123)
    first = rng.standard_normal(200)
    X = np.column_stack((first, 0.8 * first + 0.2 * rng.standard_normal(200)))
    X = np.column_stack((X, first[:, None] + rng.standard_normal((200, 8))))
    X -= X.mean(axis=0)
    result = pirls.fit_pirls(
        X,
        X @ np.arange(-4.0, 6.0),
        np.ones(200),
        Gaussian(),
        IdentityLink(),
        [
            GroupSlice("pair", 0, 2, weight=np.sqrt(2.0)),
            GroupSlice("free", 2, 10, weight=1.0, penalized=False),
        ],
        Ridge(lambda1=10.0),
        weight_semantics="frequency",
    )
    exact = np.diag(np.linalg.solve(X.T @ X + np.diag([10.0] * 2 + [0.0] * 8), X.T @ X))
    np.testing.assert_allclose(result.rank_info.feature_edf, exact, rtol=1e-10)
    assert np.all(result.rank_info.feature_edf[2:] == 1.0)


@pytest.mark.parametrize(
    "gap",
    [None, 0.0, 1e-4, 1e-5],
    ids=["no copy", "exact copy", "near copy, Cholesky", "near copy, eigenvectors"],
)
def test_unpenalised_coefficients_count_as_whole_numbers(gap):
    """Check that unpenalised fits give whole EDF, infinite AICc and second-order ``edf1``.

    Each Gaussian fit has no quadratic penalty and ``rows = coefficients + 2`` rows: one for the
    estimated dispersion and one so that ``n - parameters - 1`` is zero. Across twelve seeds each,
    four cases cover no copy, a copied column and two near-copies exercising the Cholesky and
    eigenvector branches of ``_rank_edf1``. References are the whole rank for ``effective_df``,
    the EDF rebuilt by ``face_record_at`` and ``edf1``, and ``inf`` for ``aicc``.

    Mutation: always reading ``D`` fails all four cases; counting left-out copies in
    ``solved_shares`` fails "exact copy"; pairing the reported EDF with ``F^2`` in ``_rank_edf1``
    fails the near-copy case of its branch.
    """
    edf1_errors = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        coefficients = 5 if gap else 4
        rows = coefficients + 2  # one row for the dispersion, one so n - parameters - 1 is 0
        X = pd.DataFrame(rng.normal(size=(rows, 3)), columns=["a", "b", "c"])
        if gap is not None:
            X["copy"] = 2.0 * X["a"] + gap * rng.normal(size=rows)
        y = rng.normal(size=rows)
        model = SuperGLM(family="gaussian", features={name: Numeric() for name in X}).fit(X, y)

        assert model.result.effective_df == coefficients
        assert model.metrics(X, y).aicc == np.inf
        repaired = face_record_at(model, np.ones(rows))
        assert np.sum(repaired.feature_edf) == coefficients - 1
        edf1_errors.append(np.sum(model._fit_inference_info["edf1"]) - (coefficients - 1))
    # Taking both parts of edf1 from one F leaves only E^2, well under the first-order scale
    # U / gap**2 from pairing the reported EDF with a rounded F^2
    # (and 1e-12 with no near copy).
    assert np.median(np.abs(edf1_errors)) < (U / gap**2 if gap else 1e-12)


def _copy_under_a_ridge(rng):
    X = pd.DataFrame({"month": 1e3 * (rng.permutation(20)[:4] + 1.0)})
    X["quarter"] = 3.0 * X["month"]
    terms = {"month": Numeric(), "quarter": Numeric()}
    ridge = Ridge(lambda1=1.0, features=["quarter"])
    return X, rng.normal(size=4), {"features": terms, "penalty": ridge}


def _binding_shape_rule(rng):
    x = np.arange(6.0)
    X = pd.DataFrame({"u": rng.normal(size=6), "v": rng.normal(size=6), "x": x})
    y = -x + 3.0 * np.maximum(x - 2.0, 0.0) + 0.03 * rng.normal(size=6)
    rising = Constraint.fit.increasing
    line = Piecewise([2.0], lower=0.0, upper=5.0, base=2.0, constraint=rising)
    return X, y, {"features": {"u": Numeric(), "v": Numeric(), "x": line}}


@pytest.mark.parametrize("book", [_copy_under_a_ridge, _binding_shape_rule])
def test_aicc_is_infinite_when_rounding_leaves_a_sliver_of_room(book):
    """Check that AICc is ``inf`` when rounding leaves a tiny sliver of spare room.

    Across forty seeds each, two Gaussian fits leave ``n - parameters - 1 = 0`` mathematically
    (counting the estimated dispersion): a column of amounts in thousands beside its copy under
    a ``Ridge`` selection penalty, and a piecewise line under a binding ``increasing`` fit-time
    shape rule. In both cases rounding in the penalised or active-face EDF can sit just below
    the ``n - 2`` reference (within ``1e-4``), yet ``aicc`` must still be ``inf``.

    Mutation: setting the ``0.0005`` cut to zero fails both cases; ``5e-8`` fails the ridge case.
    """
    for seed in range(40):
        X, y, spec = book(np.random.default_rng(seed))
        model = SuperGLM(family="gaussian", spline_penalty=0.0, **spec).fit(X, y)
        assert model.result.effective_df == pytest.approx(len(X) - 2, abs=1e-4)
        assert model.metrics(X, y).aicc == np.inf


def test_a_penalised_near_copy_keeps_its_edf():
    """Check that a near-copy under a ``Ridge`` selection penalty keeps its true EDF.

    Across twelve seeds, a 64-row Gaussian fit pairs an unpenalised predictor with a near-copy
    differing by about ``1e-7`` of its spread under ``Ridge(lambda1=1.0)``. The reference is the
    closed-form total ``2 + own / (own + 1)`` evaluated in exact rational arithmetic, where
    ``own`` is the near-copy's sum of squares orthogonal to the first column.

    Mutation: always reading ``D`` in ``influence_diagonal`` fails this test.
    """
    for seed in range(12):
        rng = np.random.default_rng(seed)
        first = 1e7 * rng.normal(size=64)
        X = pd.DataFrame({"first": first, "copy": first + rng.normal(size=64)})
        model = SuperGLM(
            family="gaussian",
            features={"first": Numeric(), "copy": Numeric()},
            penalty=Ridge(lambda1=1.0, features=["copy"]),
        ).fit(X, rng.normal(size=64))

        a, b = ([Fraction(value) for value in X[name]] for name in X)
        a, b = ([value - sum(column) / 64 for value in column] for column in (a, b))
        aa, ab, bb = (sum(p * q for p, q in zip(*pair)) for pair in ((a, a), (a, b), (b, b)))
        own = bb - ab**2 / aa  # copy's sum of squares left after projecting out first
        exact = float(2 + own / (own + 1))
        assert model.result.effective_df == pytest.approx(exact, abs=1e-7)


def test_each_edf_is_read_off_the_smaller_of_data_and_penalty():
    """Check that ``influence_diagonal`` picks the smaller of ``D`` and ``S`` per entry.

    A two-column diagonal system has ``D = I`` and ``S = diag(2**40, 2**-40)``, so the first
    entry must read from ``D`` (avoiding cancellation near 1) and the second from ``S``. The
    reference is the closed-form diagonal ``1 / (1 + diag(S))`` within ``8 * U`` relative error.

    Mutation: always reading ``S`` in ``influence_diagonal`` fails this test.
    """
    from superglm.solvers.rank import influence_diagonal

    data, penalty = np.eye(2), np.diag([2.0**40, 2.0**-40])
    split = decompose_gram(data + penalty)
    edf = influence_diagonal(split, split.pseudo_inverse(), data, penalty)
    np.testing.assert_allclose(edf, 1.0 / (1.0 + np.diag(penalty)), rtol=8 * U)


@pytest.mark.parametrize(
    ("decompose", "exponent"),
    [
        (lambda rows: decompose_gram(rows.T @ rows), 0),
        (decompose_factor, 0),
        (decompose_factor, -1030),
    ],
    ids=["from the Gram", "from the rows", "from subnormal rows"],
)
def test_copies_solved_together_share_their_edf(monkeypatch, decompose, exponent):
    """Check that ``RankDecomposition.solved_shares`` splits EDF when copies are solved together.

    Representative selection is disabled on a rank-2 design with two proportional columns and one
    independent column, across three routes: from the Gram, from ordinary rows, and from
    subnormal rows (``2**-1030``, where inverse scaling is deferred). The reference is
    ``[0.5, 0.5, 1.0]``, the diagonal of ``M^+ M`` in equilibrated coordinates.

    Mutation: dropping the kept-column count check in ``solved_shares``, or squaring one basis
    instead of pairing ``solution_basis`` with ``estimable_functional_basis``, fails this test.
    """
    monkeypatch.setattr("superglm.solvers.rank._conditioned_representatives", lambda *_, **__: None)
    shared = decompose(np.ldexp(np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 1.0]]), exponent))
    assert (shared.rank, np.count_nonzero(shared.structural_aliases)) == (2, 0)
    np.testing.assert_allclose(shared.solved_shares(), [0.5, 0.5, 1.0], rtol=16 * U)


def test_a_repair_after_the_fit_keeps_the_edf_of_a_near_copy():
    """Check that a post-fit shape repair keeps whole-number EDF and ``edf1`` beside a near-copy.

    A Poisson fit combines an unsmoothed spline carrying a ``Constraint.postfit.increasing``
    post-fit repair with a column and its ``1e-5`` near-copy. The reference is ``1 + rank``
    for ``effective_df`` before and after ``apply_shape_postfit`` (while the repair moves
    predictions), and ``rank`` for the sum of ``edf1`` within ``U / gap**2``.

    Mutations: reading ``diag(H^+ D)`` in ``_legacy_active_state``, or pairing the EDF with
    ``F^2`` in ``_free_inference_info``, fails this test.
    """
    rng, gap = np.random.default_rng(0), 1e-5
    X = pd.DataFrame({"x": rng.uniform(size=200), "z": rng.normal(size=200)})
    X["copy"] = X["z"] + gap * rng.normal(size=200)
    y = rng.poisson(np.exp(np.sin(6.0 * X["x"]) + 0.2 * X["z"])).astype(float)
    line = Spline(n_knots=5, constraint=Constraint.postfit.increasing)
    terms = {"x": line, "z": Numeric(), "copy": Numeric()}
    model = SuperGLM(family="poisson", features=terms, spline_penalty=0.0).fit(X, y)
    whole = 1 + model.result.rank_info.augmented.rank
    assert model.result.effective_df == whole
    before = model.predict(X)
    model.apply_shape_postfit(X)
    assert not np.allclose(model.predict(X), before)
    assert model.result.effective_df == whole
    edf1 = np.sum(model._fit_inference_info["edf1"])
    # One F leaves E^2 rounding, well under the U / gap**2 scale of pairing EDF with F^2.
    assert edf1 == pytest.approx(whole - 1, abs=U / gap**2)


def test_an_unsmoothed_spline_under_a_sparse_group_lasso_is_tested_on_all_its_columns():
    """Check that smooth-term tests under ``SparseGroupLasso`` use ``F`` rather than reported EDF.

    A 400-row Gaussian fit puts a ``sparse_group_lasso`` selection penalty with
    ``spline_penalty=0.0`` on a six-column spline driven by a sine signal. Because the quadratic
    smoothing penalty is zero, ``F = I`` on those columns, so the reference is ``ref_df == 6.0``
    from ``diag(2F - F^2)`` and a small smooth-term Wald p-value (``wald_p < 1e-6``).

    Mutation: pairing the reported group-lasso EDF with ``F^2`` in ``_rank_edf1`` fails this test.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.uniform(size=400)})
    y = np.sin(3.0 * X["x"]) + 0.7 * rng.normal(size=400)
    model = SuperGLM(
        family="gaussian",
        features={"x": Spline(n_knots=5)},
        penalty="sparse_group_lasso",
        selection_penalty=0.2,
        spline_penalty=0.0,
    ).fit(X, y)
    row = next(row for row in model.metrics(X, y)._build_coef_rows() if row.name == "x")
    assert row.ref_df == pytest.approx(6.0, abs=1e-6)
    assert row.wald_p < 1e-6
