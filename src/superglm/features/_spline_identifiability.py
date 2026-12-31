"""Private identifiability helpers for spline feature specs."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._group_matrix._group_matrix_core import _bincount_levels
from superglm._group_matrix._group_matrix_support import unique_inverse


def build_identifiability_projection(
    *,
    inverse: NDArray,
    basis: NDArray,
    constraint_projection: NDArray | None,
    n_basis: int,
    geometry_weight: NDArray | None = None,
) -> NDArray | None:
    """Compute the projection that removes the intercept-confounded direction."""
    n_cols = constraint_projection.shape[1] if constraint_projection is not None else n_basis
    if n_cols <= 1:
        return constraint_projection

    if geometry_weight is None:
        counts = np.bincount(inverse, minlength=basis.shape[0]).astype(np.float64)
    else:
        weights = np.asarray(geometry_weight, dtype=np.float64).ravel()
        if weights.shape != inverse.shape:
            raise ValueError("geometry_weight must be one-dimensional and match the spline rows")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("geometry_weight must be finite and non-negative")
        if not np.any(weights > 0.0):
            raise ValueError("geometry_weight must retain at least one spline row")
        counts = _bincount_levels(inverse, weights, basis.shape[0])
    return _leaving_out(counts @ basis, constraint_projection)


def _leaving_out(constraint: NDArray, constraint_projection: NDArray | None) -> NDArray | None:
    """Restrict ``constraint_projection`` to the subspace orthogonal to ``constraint``."""
    if np.linalg.norm(constraint) < 1e-12:
        return constraint_projection

    q, _ = np.linalg.qr(constraint.reshape(-1, 1), mode="complete")
    z = q[:, 1:]
    return z if constraint_projection is None else constraint_projection @ z


def projection_centred_on(total: NDArray, constraint_projection: NDArray | None) -> NDArray | None:
    """Compute ``build_identifiability_projection`` from the summed raw basis vector ``total``."""
    if constraint_projection is None:
        return _leaving_out(total, None) if len(total) > 1 else None
    if constraint_projection.shape[1] <= 1:
        return constraint_projection
    return _leaving_out(total @ constraint_projection, constraint_projection)


def apply_identifiability(
    *,
    omega: NDArray,
    projection: NDArray | None,
    projection_ident: NDArray | None,
    absorbs_intercept: bool,
) -> tuple[NDArray, int, NDArray | None]:
    """Apply identifiability projection to the penalty matrix when needed."""
    if not absorbs_intercept:
        return omega, omega.shape[0], projection

    if projection_ident is projection:
        return omega, omega.shape[0], projection

    if projection is not None:
        z = projection.T @ projection_ident
    else:
        z = projection_ident
    omega_ident = z.T @ omega @ z
    return omega_ident, omega_ident.shape[0], projection_ident


def build_identifiability_projection_for_spec(
    spec: Any,
    x: NDArray,
    constraint_projection: NDArray | None,
    geometry_weight: NDArray | None = None,
) -> NDArray | None:
    """Compute the identifiability projection for a spline spec."""
    x = np.asarray(x, dtype=np.float64).ravel()
    support, inverse = unique_inverse(x)
    basis = spec._basis_matrix(support).toarray()
    if constraint_projection is not None:
        basis = basis @ constraint_projection

    return build_identifiability_projection(
        inverse=inverse,
        basis=basis,
        constraint_projection=constraint_projection,
        n_basis=spec._n_basis,
        geometry_weight=geometry_weight,
    )


def apply_identifiability_for_spec(
    spec: Any,
    x: NDArray,
    omega: NDArray,
    projection: NDArray | None,
    geometry_weight: NDArray | None = None,
) -> tuple[NDArray, int, NDArray | None]:
    """Apply identifiability projection for a spline spec."""
    projection_ident = build_identifiability_projection_for_spec(
        spec,
        x,
        projection,
        geometry_weight,
    )
    return apply_identifiability(
        omega=omega,
        projection=projection,
        projection_ident=projection_ident,
        absorbs_intercept=spec.absorbs_intercept,
    )


def term_null_basis(null_raw: NDArray, projection: NDArray | None, nullity: int) -> NDArray | None:
    """An orthonormal basis of the penalty's null space in the term's coordinates, or None.

    ``null_raw`` spans the raw coefficients the penalty annihilates (the
    polynomials of degree below its order). The term keeps the ones its
    constraints and centring leave in ``range(P)``, ``P = projection``: ``N a``
    with ``(I - P P') N a = 0``, from the right singular vectors of
    ``(I - P P') N`` for an orthonormal ``N`` (constraints, polynomial ranges
    or a first-order penalty's centring can leave none). Their coordinates
    ``P' N a`` are the term's null basis. A member's residual is rounding,
    ``O(u)``; one outside ``range(P)`` leaves at least the share a constraint
    row or the centring direction takes, so the members are those under the
    shared factor resolution ``sqrt(eps)``, and they must number ``nullity``,
    the null dimension the penalty's declared rank leaves. Otherwise the term
    declares none, and its null space is read from its spectrum.
    """
    from superglm.solvers.rank import SHARED_RANK_POLICY

    basis, _ = np.linalg.qr(np.asarray(null_raw, dtype=np.float64))
    if projection is None:
        residual = np.zeros_like(basis)
    else:
        residual = basis - projection @ (projection.T @ basis)
    _, singular, rotation = np.linalg.svd(residual, full_matrices=False)
    kept = singular <= SHARED_RANK_POLICY.factor_rcond
    if np.count_nonzero(kept) != nullity:
        return None
    members = basis @ rotation[kept].T
    return members if projection is None else projection.T @ members


def null_explicit_coordinates(null_basis: NDArray) -> NDArray:
    """The orthogonal ``T = [theta, theta_perp]`` with the term's null basis ``theta`` first.

    One complete Householder QR of ``theta``. ``T' Omega T`` then holds the
    penalty with its null directions on the leading coordinates, where their
    rows and columns are exactly zero, and an upper triangular SSP whitening
    keeps them there (``C e_0 = e_0 / R_00``).
    """
    width, nullity = null_basis.shape
    if nullity == 0:
        return np.eye(width)
    return np.linalg.qr(null_basis, mode="complete")[0]


__all__ = [
    "apply_identifiability",
    "apply_identifiability_for_spec",
    "build_identifiability_projection",
    "build_identifiability_projection_for_spec",
    "null_explicit_coordinates",
    "projection_centred_on",
    "term_null_basis",
]
