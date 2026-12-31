"""Tests for computing per-coefficient EDF without forming the p-by-p product.

The effective degrees of freedom (EDF) of coefficient j is entry j of ``diag(H^+ D)``, where
``D`` is the centred data Gram, ``S`` is the quadratic penalty, and ``H = D + S``. These tests
verify the computed values and confirm that neither direct IRLS (including its rescaled fallback)
nor proximal BCD ever forms the full p-by-p product.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from superglm.distributions import Gaussian
from superglm.links import IdentityLink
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
    """Check that proximal BCD (``fit_pirls``) computes EDF without forming ``H^+ D``.

    A Gaussian identity-link fit with a ``Ridge`` selection penalty on two centred, correlated
    columns exercises the curvature-based EDF path where off-diagonal terms enter ``diag(H^+ D)``;
    the reference is the closed-form ridge influence diagonal.

    Mutation: restoring ``np.diag(inverse @ data_gram)`` in ``solvers/pirls.py`` raises.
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
    X -= X.mean(axis=0)
    result = pirls.fit_pirls(
        X,
        X @ np.array([2.0, -1.0]),
        np.ones(200),
        Gaussian(),
        IdentityLink(),
        [GroupSlice("pair", 0, 2, weight=np.sqrt(2.0))],
        Ridge(lambda1=10.0),
        weight_semantics="frequency",
    )
    exact = np.diag(np.linalg.solve(X.T @ X + 10.0 * np.eye(2), X.T @ X))
    np.testing.assert_allclose(result.rank_info.feature_edf, exact, rtol=1e-10)
