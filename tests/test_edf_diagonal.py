"""Tests for reading the EDF diagonal without the full product and settling known entries.

The effective degrees of freedom (EDF) of coefficient j is entry j of ``diag(H^+ D)``, where
``D`` is the centred data Gram, ``S`` is the quadratic penalty, and ``H = D + S``. These tests
confirm that neither direct IRLS (including its rescaled fallback) nor proximal BCD forms the
full p-by-p product, that kept unpenalised columns are set to 1 (leaving AICc infinite when
``n - parameters - 1`` is zero), and that ``edf1`` keeps second-order accuracy on near-copies.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superglm import SuperGLM
from superglm.distributions import Gaussian
from superglm.features.numeric import Numeric
from superglm.links import IdentityLink
from superglm.model.state_ops import face_record_at
from superglm.penalties.ridge import Ridge
from superglm.solvers.rank import decompose_gram_if_authoritative, face_pseudo_inverse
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
    """Check that direct IRLS (``_feature_edf``) computes EDF without forming ``H^+ D``.

    The entries are short binary fractions, so scaling by ``2**-1030`` introduces no rounding error
    and the EDF matches the scale-1 solve, free or on an active constraint face (the coefficients a
    shape-constrained fit leaves free). At ``2**-1030`` the unscaled inverse overflows float64, so
    a finite matching answer proves the power-of-two rescaled fallback ran.

    Mutation: restoring ``np.diag(inverse @ data_gram)`` at the first reading, off-face fallback or
    on-face fallback raises on its case; skipping the finiteness check fails both overflow cases.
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
        data_gram=gram.view(_RefusesProducts), hessian=hessian, penalty=scaled_penalty
    )
    edf, edf1 = _feature_edf(
        centered, decomposition, lambda scale: pytest.fail("the Gram decides"), face, inverse
    )

    basis = np.eye(3) if face is None else face
    on_basis = basis.T @ (data + penalty) @ basis
    exact = np.diag(basis @ np.linalg.solve(on_basis, basis.T @ data))
    # an inverse's forward error, kappa u, on entries of order one
    np.testing.assert_allclose(edf, exact, rtol=0, atol=64 * U * np.linalg.cond(on_basis))
    assert edf1 is None


def test_coordinate_descent_reads_the_edf_without_the_full_product(monkeypatch):
    """Check that proximal BCD reads EDF without forming ``H^+ D`` and sets unpenalised EDF to 1.

    A Gaussian identity-link fit through ``fit_pirls`` applies a ``Ridge`` selection penalty to
    two centred, correlated columns alongside eight unpenalised columns, exercising the
    curvature-based EDF path where off-diagonal terms enter ``diag(H^+ D)``. The reference is the
    closed-form ridge influence diagonal, and each unpenalised column must have EDF equal to 1.

    Mutation: restoring ``np.diag(inverse @ data_gram)`` in ``solvers/pirls.py`` raises;
    undoing the setting of 1 in ``solvers/pirls.py`` fails the equality check, and ignoring
    ``penalty`` in ``settle_known_edf`` fails the ridge reference check.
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
    """Check that unpenalised fits give whole EDF, infinite AICc and accurate ``edf1``.

    Each Gaussian fit has no quadratic penalty and ``rows = coefficients + 2`` observations: one
    for the estimated dispersion and one so that ``n - parameters - 1`` is zero. Because AICc
    divides by ``n - parameters - 1``, it must be ``inf``; any rounding shortfall below the whole
    EDF would leave a positive denominator and a huge finite AICc. Across twelve seeds each, four
    cases cover no copy, an exact copy of a column and two near-copies exercising the Cholesky
    and eigenvector branches of ``_rank_edf1``, checking ``effective_df``, ``aicc``, the EDF
    rebuilt by ``face_record_at``, and ``edf1``.

    Mutation: undoing the setting of 1 in direct IRLS or in ``face_record_at`` fails all four
    cases; ignoring ``structural_aliases`` fails "exact copy"; pairing the settled EDF with the
    rounded ``F^2`` in ``_rank_edf1`` fails the near-copy case of its branch.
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
    # U / gap**2 from pairing settled EDF with a rounded F^2 (and 1e-12 with no near copy).
    assert np.median(np.abs(edf1_errors)) < (U / gap**2 if gap else 1e-12)
