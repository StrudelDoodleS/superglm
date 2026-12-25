"""Wood (2013) smooth-term significance tests.

This module implements the Bayesian smooth-component test described in:

    Wood, S.N. (2013). On p-values for smooth components of an extended
    generalized additive model. Biometrika, 100(1), 221-228.

The implementation is written from the paper-level construction:
- move the term into a numerically stable test space via pivoted QR
- eigendecompose the term covariance in that space
- build a rank-reduced quadratic form using the alternative EDF ``edf1``
- evaluate the tail under a weighted chi-square mixture (known scale) or
  an F-style correction (estimated scale)
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from superglm._roundoff import UNIT_ROUNDOFF
from superglm.stats.davies import psum_chisq, satterthwaite
from superglm.types import GroupSlice

_RANK_RTOL = np.finfo(float).eps ** 0.9
#: Eigenvalue threshold below which a shrunk curve direction is treated as absent.
_NOTHING_LEFT = 1.0e-6


def term_test_basis(group: GroupSlice, matrix) -> NDArray | None:
    """Express the term's constrained basis in its final solver coordinates."""
    basis = group.term_test_basis
    transform = getattr(matrix, "R_inv", None)
    if basis is None or transform is None:
        return basis
    if np.array_equal(basis, transform):
        return np.eye(transform.shape[1])
    return np.linalg.lstsq(transform, basis, rcond=None)[0]


def _ordered_eigensystem(matrix: NDArray) -> tuple[NDArray, NDArray]:
    """Symmetric eigendecomposition with descending eigenvalues."""
    evals, evecs = np.linalg.eigh((matrix + matrix.T) / 2.0)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    if evals.size:
        # Historical orientation retained by saved fits without a term basis.
        signs = np.sign(evecs[0])
        signs[signs == 0.0] = 1.0
        evecs = evecs * signs

    return evals, evecs


def _orient_boundary(vectors: NDArray, r_factor: NDArray, piv: NDArray, basis: NDArray) -> None:
    """Orient Wood's two boundary eigenvectors in the constrained term basis."""
    # The first axis of an unpivoted QR is the first column, up to a common
    # sign. If it is orthogonal to an eigenvector at the Wood test's
    # numerical resolution, use the next resolved column for that vector.
    pending = np.ones(2, dtype=bool)
    for direction in basis.T:
        column = r_factor @ direction[piv]
        scale = np.max(np.abs(column))
        if scale:
            column /= scale
            overlaps = column @ vectors
            resolved = pending & (np.abs(overlaps) > _RANK_RTOL * np.linalg.norm(column))
            vectors[:, resolved] *= np.sign(overlaps[resolved])
            pending[resolved] = False
            if not np.any(pending):
                break


def _frame_tied_boundary(
    evals: NDArray,
    evecs: NDArray,
    first: int,
    stop: int,
    r_factor: NDArray,
    piv: NDArray,
    basis: NDArray,
) -> None:
    """Resolve a repeated eigenvalue touched by the cutoff in the declared column order."""
    # Allow a few ulps of the spectral radius for the symmetric eigensolve.
    # The rank cutoff decides which axes to retain, not which ones can rotate.
    tolerance = 16 * UNIT_ROUNDOFF * evals[0]
    retained = evals > _RANK_RTOL * evals[0]
    i = first
    while i < stop:
        # Include the whole resolved eigenspace, also across the truncation.
        tied = np.flatnonzero((np.abs(evals - evals[i]) <= tolerance) & retained)
        i = int(tied[-1]) + 1
        if tied.size == 1:
            continue
        space = evecs[:, tied]
        frame: list[NDArray] = []
        for direction in basis.T:
            column = r_factor @ direction[piv]
            candidate = space.T @ column
            # Reorthogonalized Gram-Schmidt on the projected term columns.
            # A rotation in 'space' counter-rotates all their coordinates.
            if frame:
                axes = np.column_stack(frame)
                for _ in range(2):
                    candidate -= axes @ (axes.T @ candidate)
            size = np.linalg.norm(candidate)
            if size > _RANK_RTOL * np.linalg.norm(column):
                frame.append(candidate / size)
                if len(frame) == tied.size:
                    evecs[:, tied] = space @ np.column_stack(frame)
                    break


def _pivoted_test_space(X_j: NDArray, V_b_j: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Project a smooth into the orthogonal test space used by Wood's test."""
    from scipy.linalg import qr as scipy_qr

    _, r_factor, piv = scipy_qr(X_j, mode="economic", pivoting=True)
    cov_test = r_factor @ V_b_j[np.ix_(piv, piv)] @ r_factor.T
    return r_factor, cov_test, np.asarray(piv, dtype=np.int64)


def _clip_target_rank(edf1_j: float, p_g: int) -> float:
    """Clamp the target rank to the feasible coefficient dimension."""
    return max(0.0, min(float(edf1_j), float(p_g)))


def _effective_rank(evals: NDArray, requested_rank: float) -> tuple[int, float, int, float]:
    """Resolve the integer and fractional rank pieces against numerical rank."""
    if evals.size == 0 or evals[0] <= 0:
        return 0, 0.0, 0, 0.0

    rank_floor = max(0, int(math.floor(requested_rank)))
    frac = abs(requested_rank - rank_floor)
    working_dim = rank_floor + 1 if frac > 0.0 else rank_floor

    numerical_rank = int(np.sum(evals > evals[0] * _RANK_RTOL))
    if numerical_rank < working_dim:
        working_dim = numerical_rank
        rank_floor = min(rank_floor, numerical_rank)
        frac = 0.0
        requested_rank = float(numerical_rank)

    return rank_floor, frac, working_dim, requested_rank


def _identity_rank_maps(
    evecs: NDArray,
    evals: NDArray,
    rank_floor: int,
) -> tuple[NDArray, NDArray, float]:
    """Maps for the integer-rank case."""
    if rank_floor <= 0:
        vec = evecs[:, :1] * math.sqrt(1.0 / evals[0])
        return vec, vec.copy(), 1.0

    scaled = evecs[:, :rank_floor] / np.sqrt(evals[:rank_floor])
    ref_df = 1.0 if rank_floor == 1 else float(rank_floor)
    return scaled, scaled.copy(), ref_df


def _fractional_rank_maps(
    evecs: NDArray,
    evals: NDArray,
    rank_floor: int,
    frac: float,
    working_dim: int,
    requested_rank: float,
) -> tuple[NDArray, NDArray, NDArray, float]:
    """Maps for the fractional-rank interpolation in Wood (2013)."""
    if working_dim == 1:
        vec = evecs[:, :1] * math.sqrt(1.0 / evals[0])
        return vec, vec.copy(), np.array([1.0], dtype=np.float64), float(requested_rank)

    base = evecs[:, :working_dim].copy()
    if rank_floor > 1:
        base[:, : rank_floor - 1] /= np.sqrt(evals[: rank_floor - 1])

    coupling = math.sqrt(max(0.0, 0.5 * frac * (1.0 - frac)))
    boundary = np.array([[1.0, coupling], [coupling, frac]], dtype=np.float64)
    boundary /= np.sqrt(
        np.outer(evals[rank_floor - 1 : working_dim], evals[rank_floor - 1 : working_dim])
    )

    b_evals, b_evecs = np.linalg.eigh((boundary + boundary.T) / 2.0)
    b_evals = np.maximum(b_evals, 0.0)
    boundary_map = b_evecs @ np.diag(np.sqrt(b_evals)) @ b_evecs.T

    positive = base.copy()
    negative = base.copy()
    positive[:, rank_floor - 1 : working_dim] = (
        boundary_map @ base[:, rank_floor - 1 : working_dim].T
    ).T
    negative[:, rank_floor - 1 : working_dim] = (
        boundary_map @ np.diag([-1.0, 1.0]) @ base[:, rank_floor - 1 : working_dim].T
    ).T

    weights = np.ones(working_dim, dtype=np.float64)
    rp = frac + 1.0
    weights[rank_floor - 1] = (rp + math.sqrt(rp * (2.0 - rp))) / 2.0
    weights[-1] = rp - weights[rank_floor - 1]

    return positive, negative, weights, float(rank_floor + frac)


def _quadratic_stat(loadings: NDArray, projected_coef: NDArray) -> float:
    """Quadratic form induced by the test-space loadings."""
    return float(np.sum((loadings.T @ projected_coef) ** 2))


def _fractional_tail(
    stat: float,
    stat_alt: float,
    weights: NDArray,
    res_df: float,
) -> float:
    """Tail probability for the fractional-rank test statistic."""
    if res_df <= 0:
        p_primary, primary_fault = psum_chisq(stat, weights)
        if primary_fault != 0:
            p_primary, _, _ = satterthwaite(stat, weights)
        p_alt, alt_fault = psum_chisq(stat_alt, weights)
        if alt_fault != 0:
            p_alt, _, _ = satterthwaite(stat_alt, weights)
        return 0.5 * (p_primary + p_alt)

    denominator_df = float(res_df)
    base_df = np.ones(len(weights), dtype=np.float64)
    tail_df = np.concatenate([base_df, np.array([denominator_df], dtype=np.float64)])

    mix_primary = np.concatenate([weights, np.array([-stat / denominator_df], dtype=np.float64)])
    mix_alt = np.concatenate([weights, np.array([-stat_alt / denominator_df], dtype=np.float64)])
    p_primary, primary_fault = psum_chisq(0.0, mix_primary, df=tail_df)
    p_alt, alt_fault = psum_chisq(0.0, mix_alt, df=tail_df)
    if primary_fault != 0 or alt_fault != 0:
        # The reference rank displayed for a sub-unit smooth can be fractional
        # even though its live test mixture is exactly one chi-square term.
        # The fallback follows the mixture distribution, not that display rank.
        fallback_df = float(np.sum(weights))
        return _fallback_tail(stat, stat_alt, fallback_df, res_df)
    return 0.5 * (p_primary + p_alt)


def _fallback_tail(stat: float, stat_alt: float, ref_df: float, res_df: float) -> float:
    """Fallback when the mixture evaluation is unavailable or unstable."""
    if res_df <= 0:
        import scipy.spatial
        from scipy.stats import chi2 as chi2_dist

        return 0.5 * (chi2_dist.sf(stat, ref_df) + chi2_dist.sf(stat_alt, ref_df))

    from scipy.stats import f as f_dist

    return 0.5 * (
        f_dist.sf(stat / ref_df, ref_df, res_df) + f_dist.sf(stat_alt / ref_df, ref_df, res_df)
    )


def shrunk_tail(
    statistic: float, shares: NDArray, res_df: float = -1.0, *, dropped: bool = False
) -> float:
    """Return the upper-tail p-value for ``sum(F_j chi2_1)``, where ``shares`` are eigenvalues ``F_j`` in [0, 1].

    With ``dropped=True``, evaluates ``sum(F_j (2 - F_j) chi2_1)`` for a drop-in-deviance test.
    When ``res_df > 0``, treats ``statistic`` as scaled by an estimated dispersion on ``res_df``
    degrees of freedom. Falls back to a moment-matched chi-square or F when inversion is not
    certified, and returns 1.0 when no direction clears ``_NOTHING_LEFT``.
    """
    largest = shares.max(initial=0.0)
    if largest <= _NOTHING_LEFT:
        return 1.0
    # Conjugate harmonic pairs agree up to rounding, and Imhof's inversion fails to certify
    # across a near-zero gap between adjacent weights.
    shares = np.round(shares / largest, 10)
    shares = largest * shares[shares > _NOTHING_LEFT]
    weights = shares * (2.0 - shares) if dropped else shares
    if res_df > 0.0:
        over_scale = np.append(weights, -statistic / res_df)
        tail, fault = psum_chisq(0.0, over_scale, df=np.append(np.ones(len(weights)), res_df))
    else:
        tail, fault = psum_chisq(statistic, weights)
    if fault:
        mean = np.sum(weights)
        count = mean**2 / np.sum(weights**2)
        scaled = statistic * count / mean
        tail = _fallback_tail(scaled, scaled, count, res_df)
    return tail


def wood_test_smooth(
    beta_j: NDArray,
    X_j: NDArray,
    V_b_j: NDArray,
    edf1_j: float,
    res_df: float = -1.0,
    *,
    term_basis: NDArray | None = None,
) -> tuple[float, float, float]:
    """Wood (2013) Wald-like significance test for a smooth term.

    Tests ``H0: X_j @ beta_j = 0`` using the fractional-rank approximation of
    Wood (2013, *Biometrika* 100(1):221–228).

    Parameters
    ----------
    beta_j : NDArray, shape (p_j,)
        Fitted coefficient subvector for the term.
    X_j : NDArray, shape (n, p_j) or (r, p_j)
        Term design matrix (or its ``R`` factor) in the coordinates of ``beta_j``.
    V_b_j : NDArray or BinaryScaledCovariance, shape (p_j, p_j)
        Bayesian/frequentist covariance submatrix for ``beta_j``.
    edf1_j : float
        Effective degrees of freedom of the term (alternative EDF, ``2 * tr(F) - tr(F^2)``).
    res_df : float, default -1.0
        Residual degrees of freedom. Use ``<= 0`` for a known scale (chi-square
        reference distribution) or ``> 0`` for an estimated scale (F reference
        distribution).
    term_basis : NDArray or None, default None
        Optional transformation such that ``X_j @ term_basis`` holds the term's
        columns after its identifiability constraint; column order orients the
        boundary eigenvectors for the reported statistic. When ``None``, columns
        are ordered by descending Euclidean norm (breaking near-ties by declared
        column order). The p-value averages both signs in either case.

    Returns
    -------
    stat : float
        Test statistic.
    p_value : float
        Upper-tail p-value in ``[0, 1]``.
    ref_df : float
        Reference degrees of freedom used for the test.
    """
    from superglm.inference.covariance import BinaryScaledCovariance

    if isinstance(V_b_j, BinaryScaledCovariance):
        beta_j = np.ldexp(beta_j, -(V_b_j.exponent // 2))
        V_b_j = V_b_j.base
    p_g = len(beta_j)
    target_rank = _clip_target_rank(edf1_j, p_g)
    if target_rank < 1e-6:
        return 0.0, 1.0, 0.0

    r_factor, cov_test, piv = _pivoted_test_space(X_j, V_b_j)
    evals, evecs = _ordered_eigensystem(cov_test)
    if evals.size == 0 or evals[0] <= 0.0:
        return 0.0, 1.0, 0.0

    rank_floor, frac, working_dim, target_rank = _effective_rank(evals, target_rank)
    if working_dim == 0:
        return 0.0, 1.0, 0.0

    if frac > 0.0:
        if term_basis is None:
            # Order columns by descending norm (matching pivoted QR on the first
            # column) and break rounding-level ties by declared order, so row order
            # does not flip a boundary eigenvector and shift the statistic.
            length = np.linalg.norm(r_factor[:, np.argsort(piv)], axis=0)
            order = np.argsort(-np.round(length / length.max(), 10), kind="stable")
            term_basis = np.eye(p_g)[:, order]
        first = max(rank_floor - 1, 0)
        _frame_tied_boundary(evals, evecs, first, working_dim, r_factor, piv, term_basis)
        if working_dim >= 2:
            _orient_boundary(evecs[:, first:working_dim], r_factor, piv, term_basis)
        pos_map, neg_map, weights, ref_df = _fractional_rank_maps(
            evecs, evals, rank_floor, frac, working_dim, target_rank
        )
    else:
        pos_map, neg_map, ref_df = _identity_rank_maps(
            evecs, evals, max(rank_floor, 0) if frac == 0.0 else 0
        )
        weights = None

    projected_coef = r_factor @ beta_j[piv]

    stat = _quadratic_stat(pos_map, projected_coef)
    stat_alt = _quadratic_stat(neg_map, projected_coef)

    if frac > 0.0:
        if weights is None:
            weights = np.array([1.0], dtype=np.float64)
            ref_df = 1.0
        p_val = _fractional_tail(stat, stat_alt, weights, res_df)
    else:
        p_val = 2.0

    if p_val > 1.0:
        p_val = _fallback_tail(stat, stat_alt, ref_df, res_df)

    return stat, float(min(1.0, p_val)), float(ref_df)
