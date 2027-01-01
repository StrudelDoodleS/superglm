"""Active-set constrained penalized least-squares solver.

Solves ``min 0.5 beta' H beta - g' beta`` subject to ``A @ beta >= b`` with
``H`` positive semidefinite, by a primal active-set method (Nocedal and
Wright, *Numerical Optimization*, 2nd ed., 2006, Algorithm 16.3) and a dual
one (Goldfarb and Idnani, Math. Program. 27, 1983). A rank-deficient ``H`` is
rank-truncated by the shared rank policy, never regularized; a materially
indefinite one is refused. ``active_set_init`` warm-starts the working set
from a previous solve.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import numpy as np
import scipy.linalg
import scipy.sparse
import scipy.sparse.csgraph
from numpy.typing import NDArray

from superglm._fit_trace import TraceRun
from superglm._roundoff import EPS as _EPS
from superglm._roundoff import TINY, UNIT_ROUNDOFF, gamma
from superglm.solvers.rank import (
    SHARED_RANK_POLICY,
    RankDecomposition,
    _eigensolver_relative_bar,
    _symmetric_part,
    decompose_factor,
    decompose_gram,
)

# SciPy's type stubs do not declare its LAPACK wrappers (``dsyequb``, ``dgetrf``,
# ``dgetrs``); reaching them through ``Any`` keeps the checker off names that exist.
_LAPACK: Any = scipy.linalg.lapack
# SciPy's batch decorator (``scipy._lib._util._apply_over_batch``) converts each array to its
# namespace and, given no batch dimension, returns the routine it wraps called on them, so the
# small unbatched float64 updates and solves here call that routine itself.
_LINALG: Any = scipy.linalg
_qr_insert = getattr(_LINALG.qr_insert, "__wrapped__", _LINALG.qr_insert)
_qr_delete = getattr(_LINALG.qr_delete, "__wrapped__", _LINALG.qr_delete)
_solve_triangular = getattr(_LINALG.solve_triangular, "__wrapped__", _LINALG.solve_triangular)

# Safety factor on the spectral consistency floor (see ``_consistency_floor``).
# Kept separate from ``SHARED_RANK_POLICY.certification_band`` and from the
# structural floor below, so retuning either cannot move this gate.
_NULL_BASIS_ACCURACY_SLACK = 32.0

# The smallest action the coordinate-weighted certificate divides by.
_SQRT_TINY = TINY**0.5

# Dimension term for the spectral floor: ``eigh``'s backward error grows with
# the width even for a perfectly conditioned retained block (worst case seen
# 17.3 eps per unit width; 512 leaves about 30x margin).
_SPECTRAL_DIMENSION_SLACK = 512.0

# Floor for the structural half of the null space, whose basis vectors are
# exact unit vectors: it covers only rounding in the two norms of the ratio.
# Independent of the spectral slack, though the values coincide.
_STRUCTURAL_NORM_ROUNDING_SLACK = 32.0
_STRUCTURAL_CONSISTENCY_FLOOR = _STRUCTURAL_NORM_ROUNDING_SLACK * _EPS

# The share of its length that a row moves over the coefficients that meet the rows solved out,
# at or under which those rows imply it.
_IMPLIED_TOL = 1e-10

# Row actions past these, or tiny but nonzero, take the scaled path in ``_constraint_actions``.
_HUGE_ACTION = np.finfo(np.float64).max / 4
_TINY_ACTION = np.finfo(np.float64).tiny


class NullSpaceDescentError(ValueError):
    """Raised when the QP gradient has a non-negligible component in ``null(H)``.

    The unconstrained objective decreases along a direction ``H`` does not see,
    which neither the unconstrained solve nor the active-set loop can follow.
    Linear inequality constraints may still bound that direction, and in a
    warm-started direct-IRLS step the rank loss can come solely from starting
    where the working weights have vanished.
    """


def _maximum(values: NDArray, initial: float) -> float:
    """``np.max(values, initial=initial)``, without its dispatch."""
    return np.maximum.reduce(values, axis=None, initial=initial)


def _minimum(values: NDArray, initial: float) -> float:
    """``np.min(values, initial=initial)``, without its dispatch."""
    return np.minimum.reduce(values, axis=None, initial=initial)


@dataclass
class QPResult:
    """Result of a constrained QP solve.

    ``converged`` means the returned beta passed primal feasibility, dual
    feasibility, stationarity and complementarity; exhaustion or an incomplete
    certificate returns ``False`` even at a feasible point. A failed
    feasibility check does not imply the constraints are mutually infeasible.

    ``rank``, ``width``, ``method``, ``condition`` (the factor-scale
    ``pre_truncation_condition``, as the unconstrained branch reports) and
    ``used_svd_fallback`` describe the ``H`` decomposition the solve ran on.
    The defaults mean no decomposition was reached.
    """

    beta: NDArray
    active_set: list[int] = field(default_factory=list)
    n_iter: int = 0
    converged: bool = True
    rank: int = -1
    width: int = -1
    method: str = ""
    condition: float = 0.0
    used_svd_fallback: bool = False
    # Number of active-set loops that ran to exhaustion, including retries.
    _budget_hits: int = 0


def _null_space_mass(decomposition: RankDecomposition, g: NDArray) -> tuple[float, float]:
    """Split ``g``'s share of ``null(H)`` into its structural and spectral parts.

    The normal equations are consistent exactly when ``g`` is orthogonal to ``null(H)``, so
    ``g`` is projected on the null basis rather than read from a solve residual, which the
    retained condition amplifies. The basis holds exact unit vectors on structurally zero
    columns and ``D^-1 V_discarded`` on the scaled ones, with disjoint row supports. ``g`` is
    first scaled by a power of two (exact) so both norms lie in ``[0.5, sqrt(width)]`` and
    neither underflows to 0 or overflows to inf, hiding a breach. Returns
    ``(structural_mass, spectral_mass)``, each as a share of ``||g||``.
    """
    largest = float(np.max(np.abs(g), initial=0.0))
    if largest == 0.0:
        return 0.0, 0.0
    g = np.ldexp(g, -int(np.frexp(largest)[1]))

    reference = float(np.linalg.norm(g))
    structural = decomposition.column_scale == 0.0
    structural_mass = float(np.linalg.norm(g[structural])) / reference

    null_basis = decomposition.null_basis()
    scaled = ~structural
    spectral_mass = 0.0
    # Restricting to the scaled rows leaves exactly the spectral columns; with
    # no null columns, or no scaled columns, ``retained_columns`` is all-False.
    spectral_basis = null_basis[scaled, :]
    retained_columns = np.linalg.norm(spectral_basis, axis=0) > 0.0
    if np.any(retained_columns):
        orthonormal, _ = np.linalg.qr(spectral_basis[:, retained_columns])
        spectral_mass = float(np.linalg.norm(orthonormal.T @ g[scaled])) / reference
    return structural_mass, spectral_mass


def _consistency_floor(decomposition: RankDecomposition) -> float:
    """Largest spectral null mass the decomposition's own roundoff can manufacture.

    The computed spectral null basis is accurate to about ``eps`` times the retained condition
    (an eigenvalue ratio on the Gram scale, not ``pre_truncation_condition``'s factor scale), so
    the floor scales with it and a well-posed ill-conditioned rank-deficient system stays
    solvable; once the floor saturates at 1 (about ``1e14``) the test fails open rather than
    refuse a solvable system. The structural half uses ``_STRUCTURAL_CONSISTENCY_FLOOR``;
    ``retained_values is None`` means nothing spectral was dropped (the Cholesky paths).
    """
    retained = decomposition.retained_values
    if retained is None or retained.size == 0:
        # Cholesky without truncated spectrum: nothing spectral was dropped.
        retained_condition = 1.0
    else:
        magnitudes = np.abs(retained)
        smallest = float(np.min(magnitudes))
        retained_condition = (
            float(np.max(magnitudes)) / smallest if smallest > 0.0 else float("inf")
        )
    return float(
        min(
            1.0,
            _EPS
            * max(
                _NULL_BASIS_ACCURACY_SLACK * max(1.0, retained_condition),
                _SPECTRAL_DIMENSION_SLACK * decomposition.width,
            ),
        )
    )


def _constraint_actions(A, beta, b, abs_A=None, step=None, *, common=False):
    """Use a common power of two for each exceptional row's action and RHS.

    Product mantissas lie in [1/4, 1), and the chosen exponent bounds the
    absolute sum including the direction. No physical product or reciprocal
    scale is materialized. Terms that underflow in these dimensionless units
    are below the existing relative dot allowance. Normal rows retain their
    original matvecs and blocking-ratio rounding. Stationarity requests one
    common exponent across all rows to preserve multiplier units.
    """
    A, beta, b = np.asarray(A, float), np.asarray(beta, float), np.asarray(b, float)
    abs_A = np.abs(A) if abs_A is None else np.asarray(abs_A, dtype=float)
    # Ordinary binary64 row actions of ``beta`` and ``step``, as (vector, signed, absolute);
    # exceptional rows are scaled below. With no direction no caller reads its action.
    action = motion = None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        products = A @ beta
        magnitude = abs_A @ np.abs(beta)
        vectors = [(beta, products, magnitude)]
        if step is not None:
            step = np.asarray(step, dtype=float)
            action = A @ step
            motion = abs_A @ np.abs(step)
            vectors.append((step, action, motion))
    # Every row is normal when no |b| or action passes the range or falls below it; the
    # caller then reads ``b`` as the bounds, unscaled.
    if _maximum(np.abs(b), 0.0) <= _HUGE_ACTION and all(
        _maximum(absolute, 0.0) <= _HUGE_ACTION and _minimum(absolute, np.inf) >= _TINY_ACTION
        for _, _, absolute in vectors
    ):
        return products, magnitude, b, action, motion
    bound = b.copy()
    unsafe = np.abs(b) > _HUGE_ACTION
    for vector, _, absolute in vectors:
        unsafe |= ~np.isfinite(absolute) | (absolute > _HUGE_ACTION)
        small = absolute < _TINY_ACTION
        if np.any(small):
            unsafe[small] |= np.any((A[small] != 0) & (vector != 0), axis=1)
    if not np.any(unsafe):
        return products, magnitude, bound, action, motion
    if common:
        unsafe[:] = True
    coefficients, powers = np.frexp(A[unsafe])
    terms = []
    exponents = np.frexp(b[unsafe])[1]
    exponents = np.where(b[unsafe] != 0, exponents, -10000)
    for vector, _, _ in vectors:
        mantissa, exponent = np.frexp(vector)
        value = coefficients * mantissa
        exponent = np.where(value != 0, powers + exponent, -10000)
        exponents = np.maximum(exponents, np.max(exponent, axis=1) + A.shape[1].bit_length())
        terms.append((value, exponent))
    if common:
        exponents[:] = np.max(exponents)
    for (value, exponent), (_, signed, absolute) in zip(terms, vectors, strict=True):
        normalized = np.ldexp(value, exponent - exponents[:, None])
        signed[unsafe] = np.sum(normalized, axis=1)
        absolute[unsafe] = np.sum(np.abs(normalized), axis=1)
    bound[unsafe] = np.ldexp(b[unsafe], -exponents)
    return products, magnitude, bound, action, motion


def _feasibility_slack(
    A: NDArray,
    beta: NDArray,
    b: NDArray,
    *,
    abs_b: NDArray | None = None,
    abs_A: NDArray | None = None,
) -> NDArray:
    """Return the primal slack in homogeneous row-action units.

    The denominator is max(|b_i|, |A_i| @ |beta|). A positive rescaling
    of one constraint leaves this ratio unchanged. The absolute dot-product
    terms account for cancellation; a zero denominator means an exactly zero
    constraint action and has zero slack. Callers add their requested relative
    tolerance and the dimension-dependent dot-product rounding allowance.

    Optional abs_b and abs_A cache those exact input magnitudes.
    """
    products, magnitude, bounds, _, _ = _constraint_actions(A, beta, b, abs_A)
    scale = _feasibility_scale(products, bounds, abs_products=magnitude)
    slack = products - bounds
    return np.divide(slack, scale, out=np.zeros_like(slack), where=scale > 0.0)


def _feasibility_scale(
    products: NDArray,
    b: NDArray,
    *,
    abs_b: NDArray | None = None,
    abs_products: NDArray | None = None,
) -> NDArray:
    """Return max(|b|, |A| @ |beta|), without an additive unit floor.

    Production callers provide abs_products, the sum of absolute input terms.
    The products-only fallback remains for direct callers of this helper.
    Zero actions stay zero and must be handled explicitly by the caller.
    """
    magnitude = np.abs(products) if abs_products is None else abs_products
    return np.maximum(np.abs(b) if abs_b is None else abs_b, magnitude)


def _loose_rows(
    A: NDArray, beta: NDArray, b: NDArray, active: list[int], abs_A: NDArray, tol: float
) -> NDArray:
    """Positions in ``active`` of the working rows that do not bind at ``beta``.

    Binding is the feasibility test's band read from above: slack within ``tol`` plus the dot
    product's rounding, in the same relative units.
    """
    slack = _feasibility_slack(A[active], beta, b[active], abs_A=abs_A[active])
    return np.flatnonzero(slack > tol + _roundoff_tolerance(beta.size))


def _still_nonbinding(
    A: NDArray,
    beta: NDArray,
    b: NDArray,
    active: list[int],
    abs_A: NDArray,
    tol: float,
    nonbinding: set[int],
) -> NDArray:
    """Positions in ``active`` of the rows of ``nonbinding`` that still do not bind at ``beta``.

    The others leave ``nonbinding``: a row that has bound, or left the working set, rejoins it
    only through the ratio test, at its bound.
    """
    if not nonbinding:
        return np.empty(0, dtype=np.intp)
    loose = [j for j in _loose_rows(A, beta, b, active, abs_A, tol) if active[j] in nonbinding]
    nonbinding.intersection_update(active[j] for j in loose)
    return np.array(loose, dtype=np.intp)


def _release_nonbinding(
    A: NDArray,
    beta: NDArray,
    b: NDArray,
    active: list[int],
    abs_A: NDArray,
    tol: float,
    nonbinding: set[int],
    basis: _WorkingBasis,
    cycles: _CycleGuard,
) -> None:
    """Remove from ``active`` and ``basis`` the rows of ``nonbinding`` that do not bind at
    ``beta`` (Gill and Wong 2015, Result 3.2), and empty ``nonbinding``."""
    for position in _still_nonbinding(A, beta, b, active, abs_A, tol, nonbinding)[::-1].tolist():
        active.pop(position)
        basis.delete(position)
    nonbinding.clear()
    cycles.note(active, beta, basis)


@functools.lru_cache(maxsize=256)
def _roundoff_tolerance(width: int) -> float:
    """A dot-product allowance in relative action units, with no magnitude floor."""
    if (width + 2) * UNIT_ROUNDOFF >= 1.0:
        raise ValueError("QP dimensions do not admit a dot-product error bound")
    return gamma(width + 2)


def _scaled_constraint_step(
    products: NDArray, magnitude: NDArray, bounds: NDArray, action: NDArray, motion: NDArray
) -> NDArray:
    """Normalize a directional action, including motion off an exact zero row.

    The arguments are ``_constraint_actions(A, beta, b, abs_A, step)``.
    """
    scale = np.maximum(_feasibility_scale(products, bounds, abs_products=magnitude), motion)
    return np.divide(action, scale, out=np.zeros_like(action), where=scale > 0.0)


# A full-rank bound this many times ``matrix_rank``'s cutoff decides as its SVD does.
_RANK_CUTOFF_MARGIN = 2.0**10


def _full_column_rank(left_inverse: NDArray, matrix: NDArray) -> bool:
    """Whether ``np.linalg.matrix_rank(matrix)`` is the column count, shown by a left inverse.

    With ``X M = I + E``, ``||x|| <= ||X|| ||M x|| + ||E|| ||x||``, so ``sigma_min(M) >=
    (1 - ||E||_2) / ||X||_2``; Frobenius norms bound both 2-norms, and the computed ``E`` is
    within ``gamma_p |X| |M|`` of the exact one (Higham, *Accuracy and Stability of Numerical
    Algorithms*, 2nd ed., 2002, section 3.5). ``matrix_rank`` counts the singular values above
    ``sigma_max max(p, k) eps``, and LAPACK's SVD computes each within a modest multiple of
    ``eps sigma_max`` (LAPACK Users' Guide, 3rd ed., 1999, section 4.9), so a bound
    ``_RANK_CUTOFF_MARGIN`` times that cutoff is the decision ``matrix_rank`` makes, without
    its SVD. ``False`` says only that this bound does not show it.
    """
    p, k = matrix.shape
    with np.errstate(over="ignore", invalid="ignore"):
        defect = left_inverse @ matrix
        defect[np.diag_indices(k)] -= 1.0
        rounding = gamma(p) * np.linalg.norm(np.abs(left_inverse) @ np.abs(matrix))
        shortfall = 1.0 - (np.linalg.norm(defect) + rounding)
        cutoff = _RANK_CUTOFF_MARGIN * max(p, k) * _EPS * np.linalg.norm(matrix)
        return bool(shortfall > cutoff * np.linalg.norm(left_inverse))


def _stationarity_certificate(
    H: NDArray,
    g: NDArray,
    beta: NDArray,
    active_matrix: NDArray,
    tol: float,
    objective: tuple | None = None,
    keys: NDArray | None = None,  # the working rows' indices, for Bland's rule (_released)
) -> tuple[bool, int | None, NDArray]:
    """Certify a nonnegative dual force in homogeneous stationarity units.

    Constraint rows are normalized before their multipliers are found, and the objective by the
    absolute actions of ``H beta`` and ``g``; with ``M = A_active.T`` in those coordinates,
    ``|M^+|`` maps score-action uncertainty to multiplier uncertainty, and a multiplier below
    that allowance releases its constraint. The clipped multipliers must then reproduce
    stationarity; an uncertain sign never certifies success. The multipliers are fitted in the
    per-coefficient test's units (each equation divided by ``max(|H||beta|, |g|)``); Householder
    QR is row-wise backward stable under those weights, which span 1e32, with column pivoting
    and rows sorted by decreasing infinity norm (Powell and Reid 1969; Cox and Higham, Pitman
    Res. Notes Math. 380, 1998, Lemma 4.2, Theorem 3.2).
    """
    active_matrix = np.asarray(active_matrix, dtype=float)
    products, h_action, g_values = (
        _objective_actions(H, beta, g) if objective is None else objective
    )
    g_action = np.abs(g_values)
    objective_scale = max(_maximum(h_action, 0.0), _maximum(g_action, 0.0))
    if objective_scale == 0.0:
        return True, None, np.zeros(len(active_matrix))
    if not np.isfinite(objective_scale):
        return False, None, np.zeros(len(active_matrix))
    residual = (products - g_values) / objective_scale
    h_action = h_action / objective_scale
    g_action = g_action / objective_scale
    own = np.maximum(h_action, g_action)
    # ``g`` holds inner products with columns whose norms are the roots of ``H``'s diagonal, so
    # its rounding goes with those norms (Higham 2002, section 3.1). On a coefficient that no
    # other moves, that is far more than a rounding of ``H beta`` and ``g`` there.
    norm = np.sqrt(np.maximum(np.diagonal(H), 0.0))
    norm = norm / max(_maximum(norm, 0.0), _SQRT_TINY)
    per_norm = np.divide(own, norm, out=np.zeros_like(own), where=norm > _SQRT_TINY)
    objective_action = h_action + g_action + norm * _maximum(per_norm, 0.0)
    row_scale = np.maximum.reduce(np.abs(active_matrix), axis=1, initial=0.0)
    rows = np.divide(
        active_matrix,
        row_scale[:, None],
        out=np.zeros_like(active_matrix),
        where=row_scale[:, None] > 0.0,
    )
    arithmetic = _roundoff_tolerance(len(beta) + len(rows))
    if len(rows):
        # A positive diagonal weighting cannot change the rank, but it can
        # push a genuine singular value under a cutoff relative to the
        # largest weighted one: the rank is decided unweighted, and the
        # basic solution on the leading pivoted columns has that rank.
        # Weights stay at most 1 / sqrt(TINY), so the weighted rows and any
        # product of two of them are finite (the square-root safe range of
        # LAPACK's la_constants; Anderson, ACM TOMS 44, 2017).
        weight = 1.0 / np.where(own > 0.0, np.maximum(own, _SQRT_TINY), 1.0)
        weighted = rows.T * weight[:, None]
        order = np.argsort(-np.maximum.reduce(np.abs(weighted), axis=1, initial=0.0), kind="stable")
        q, r, pivots = scipy.linalg.qr(weighted[order], mode="economic", pivoting=True)

        def basic_inverse(rank: int) -> NDArray:
            basic = _solve_triangular(r[:rank, :rank], q[:, :rank].T)
            inverse = np.zeros((len(rows), len(beta)))
            inverse[np.ix_(pivots[:rank], order)] = basic * weight[order]
            return inverse

        # Working rows are kept independent, so full rank is tried first and shown from
        # the inverse it gives; ``matrix_rank``'s SVD decides only where that fails.
        inverse_action = None
        if len(rows) <= len(beta):
            try:
                inverse_action = basic_inverse(len(rows))
            except np.linalg.LinAlgError:
                pass
        if inverse_action is None or not _full_column_rank(inverse_action, rows.T):
            rank = int(np.linalg.matrix_rank(rows.T))
            if inverse_action is None or rank < len(rows):
                inverse_action = basic_inverse(rank)
        multipliers = inverse_action @ residual
        # ``inverse_action`` is an explicit inverse, and an inverse applied to a vector is not
        # backward stable (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
        # 2002, section 14.1). One step of fixed-precision iterative refinement restores
        # componentwise backward stability (Skeel 1980; Higham, Theorem 12.3), so a vertex
        # whose multipliers reproduce ``g`` exactly is not refused for the inverse's rounding.
        multipliers = multipliers + inverse_action @ (residual - rows.T @ multipliers)
        abs_rows_t = np.abs(rows.T)
        dual_action = abs_rows_t @ np.abs(multipliers)
        score_scale = np.maximum(own, dual_action)
        score_error = arithmetic * (objective_action + dual_action)
        multiplier_allowance = np.abs(inverse_action) @ (tol * score_scale + score_error)
        multiplier_allowance += arithmetic * np.abs(multipliers)
        if not np.isfinite(multipliers).all() or not np.isfinite(multiplier_allowance).all():
            return False, None, multipliers
        violating = multipliers < -multiplier_allowance
        if violating.any():
            return False, _released(multipliers, violating, keys), multipliers
        signed = multipliers
        multipliers = np.maximum(multipliers, 0.0)
        dual = rows.T @ multipliers
        dual_action = abs_rows_t @ multipliers
    else:
        multipliers = np.empty(0)
        dual = np.zeros_like(residual)
        dual_action = np.zeros_like(residual)
    score_scale = np.maximum(own, dual_action)
    allowance = tol * score_scale + arithmetic * (objective_action + dual_action)
    stationary = bool((np.abs(residual - dual) <= allowance).all())
    if not stationary and len(rows) and signed.min() < 0.0:
        # The sign band can be wider than the residual stationarity admits, so clipping a
        # negative multiplier inside it can break a face that the signed multipliers hold.
        # That face is stationary with a negative multiplier: release the most negative
        # (Nocedal and Wright 2006, Algorithm 16.3) rather than neither release nor certify.
        signed_action = abs_rows_t @ np.abs(signed)
        signed_allowance = tol * np.maximum(own, signed_action) + arithmetic * (
            objective_action + signed_action
        )
        if bool((np.abs(residual - rows.T @ signed) <= signed_allowance).all()):
            return False, _released(signed, signed < 0.0, keys), multipliers
    return stationary, None, multipliers


def _released(multipliers: NDArray, eligible: NDArray, keys: NDArray | None) -> int:
    """The working position to release: the most negative eligible multiplier, or, given the
    working rows' indices as ``keys``, the eligible row of least index (Bland's rule,
    ``_CycleGuard``)."""
    if keys is None:
        return int(np.argmin(np.where(eligible, multipliers, np.inf)))
    candidates = np.flatnonzero(eligible)
    return int(candidates[np.argmin(np.asarray(keys)[candidates])])


def _objective_actions(H: NDArray, beta: NDArray, g: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """``H beta``, ``|H||beta|`` and ``g`` in one common power of two: both certificates' units.

    The stationarity and complementarity certificates of one point take it as ``objective``.
    """
    products, h_action, g_values, _, _ = _constraint_actions(H, beta, g, common=True)
    return products, h_action, g_values


def _certifies_kkt_point(
    H: NDArray,
    g: NDArray,
    beta: NDArray,
    A: NDArray,
    b: NDArray,
    active: list[int],
    tol: float,
    abs_A: NDArray,
    *,
    feasible: bool = False,
    least_index: bool = False,
) -> tuple[bool, int | None]:
    """Whether ``beta`` passes the complete KKT certificate on ``active``, and the row to release.

    Primal feasibility, stationarity with multipliers no more negative than
    their allowance, and complementarity: the three tests the small-step
    branch of ``solve_constrained_qp`` converges on, read without repairing
    ``beta``. A multiplier below its allowance names the working position
    the face must release, as the small-step branch releases it.
    ``feasible`` says ``_is_feasible`` has already passed this ``beta``, and
    ``least_index`` releases by Bland's rule (``_stationarity_certificate``).
    """
    if not feasible and not _is_feasible(A, beta, b, tol, abs_A=abs_A):
        return False, None
    objective = _objective_actions(H, beta, g)
    working = A[active]
    stationary, drop_idx, multipliers = _stationarity_certificate(
        H, g, beta, working, tol, objective, np.asarray(active) if least_index else None
    )
    if not stationary or drop_idx is not None:
        return False, drop_idx
    certified = _complementarity_certificate(
        H, g, beta, working, b[active], multipliers, tol, objective
    )
    return certified, None


def _is_feasible(
    A: NDArray, beta: NDArray, b: NDArray, tol: float, *, abs_A: NDArray | None = None
) -> bool:
    """Whether ``beta`` satisfies ``A @ beta >= b`` to a scale-aware tolerance.

    ``abs_A`` is the loop-invariant ``np.abs(A)``.  The scale needs it on every
    call, and rebuilding it here is pure waste on the paths that already hold
    it -- the active-set loop, and ``irls_direct``, which tests the aggregate
    constraint system two to three times per IRLS iteration plus once per
    line-search halving.
    """
    slack = _feasibility_slack(A, beta, b, abs_A=abs_A)
    return bool((slack >= -tol - _roundoff_tolerance(A.shape[1])).all())


def _complementarity_certificate(
    H: NDArray,
    g: NDArray,
    beta: NDArray,
    active_matrix: NDArray,
    active_bounds: NDArray,
    multipliers: NDArray,
    tol: float,
    objective: tuple | None = None,
) -> bool:
    """Measure dual-weighted slack against the represented objective actions.

    Complementarity has objective units. A positive rounding residue on a
    binding coordinate need not have small *relative primal slack*: its dual
    product must instead be small relative to the quadratic and linear actions.
    The multipliers use the normalized units of _stationarity_certificate,
    and ``objective`` is that certificate's ``_objective_actions``, when held.
    """
    if not len(multipliers):
        return True
    x = np.asarray(beta, dtype=float)
    rows = np.asarray(active_matrix, dtype=float)
    row_scale = np.max(np.abs(rows), axis=1, initial=0.0)
    row_scale = np.where(row_scale > 0.0, row_scale, 1.0)
    rows = rows / row_scale[:, None]
    dual = np.asarray(multipliers, dtype=float)
    _, h_action, score = _objective_actions(H, x, g) if objective is None else objective
    objective_scale = max(np.max(h_action, initial=0.0), np.max(np.abs(score), initial=0.0))
    if objective_scale == 0.0:
        return bool(np.all(dual == 0.0))
    # Complementarity is homogeneous in coefficient units as well. Scale
    # before the energy products, so |x| cannot overflow those reductions.
    x_scale = max(float(np.max(np.abs(x), initial=0.0)), np.finfo(float).tiny)
    x = x / x_scale
    bound_mantissa, bound_exponent = np.frexp(np.asarray(active_bounds, dtype=float))
    x_mantissa, x_exponent = np.frexp(x_scale)
    row_mantissa, row_exponent = np.frexp(row_scale)
    # Both divisors are applied before restoring range. Sequential physical
    # divisions can overflow even when their final dimensionless bound is small.
    with np.errstate(over="ignore", under="ignore"):
        bounds = np.ldexp(
            bound_mantissa / (x_mantissa * row_mantissa),
            bound_exponent - x_exponent - row_exponent,
        )
    row_action = np.abs(rows) @ np.abs(x) + np.abs(bounds)
    energy = max(
        np.abs(x) @ (h_action / objective_scale),
        np.abs(x) @ (np.abs(score) / objective_scale),
        dual @ row_action,
    )
    error = _roundoff_tolerance(len(beta) + len(dual)) * (dual @ row_action)
    gap = dual @ np.abs(rows @ x - bounds)
    return bool(np.isfinite(gap) and gap <= tol * energy + error)


def _solve_saddle_direct(KKT: NDArray, rhs: NDArray) -> NDArray:
    """LU solve of a full-rank saddle system, symmetrically equilibrated by powers of two first.

    LU is normwise backward stable, so on a saddle matrix whose rows span many
    decades the small rows' equations carry the large rows' rounding, which the
    per-coefficient certificate refuses. LAPACK's ``xSYEQUB`` (Livne and Golub,
    Numer. Algorithms 35, 2004, binormalization) reads ``|K|``, symmetric
    whatever the constraint blocks' signs, and returns power-of-two ``D``:
    ``D K D`` and ``D rhs`` are the same equations, unrounded. A scale it cannot
    form (a zero row, or ``|K|`` sums past the binary64 range) leaves the raw
    solve, and a singular one the caller's least-squares fallback.
    """
    scale, _, _, info = _LAPACK.dsyequb(KKT)
    if info != 0 or not np.all(np.isfinite(scale) & (scale > 0.0)):
        return np.linalg.solve(KKT, rhs)
    return np.linalg.solve(KKT * scale[:, None] * scale[None, :], rhs * scale) * scale


def _solve_saddle_least_squares(KKT: NDArray, rhs: NDArray) -> NDArray:
    """Least-squares solve of a saddle system, symmetrically equilibrated first.

    ``lstsq``'s cutoff is relative to the largest singular value, so on an unscaled saddle
    matrix a large ``H`` hides every constraint direction (``H = diag(1e16, 0)``,
    ``A = [[1, 1]]`` keeps rank 1 of 3). One symmetric equilibration ``D K D``,
    ``D = diag(1 / sqrt(row inf-norm))`` (the first Ruiz step; Ruiz 2001), makes the cutoff
    separate directions by conditioning and keeps the saddle structure; equilibrated entries
    satisfy ``|K_ij| / sqrt(m_i m_j) <= 1``, and a zero row keeps scale 1. The solution is
    minimum-norm in equilibrated coordinates. ``rcond`` stays at ``lstsq``'s default, since an
    active constraint pins a near-null ``H`` direction at the constraint's scale.
    """
    row_norm = np.abs(KKT).max(axis=1)
    nonzero = row_norm > 0.0
    scale = np.where(nonzero, 1.0 / np.sqrt(np.where(nonzero, row_norm, 1.0)), 1.0)
    equilibrated = KKT * scale[:, None] * scale[None, :]
    return np.linalg.lstsq(equilibrated, rhs * scale, rcond=None)[0] * scale


def _coordinate_face_minimum(H: NDArray, g: NDArray, A: NDArray, b: NDArray) -> NDArray | None:
    """The same equality subproblem in coordinate null-space form, for a stalled face.

    Pivoted QR chooses basic columns ``C`` of the independent working rows;
    ``C x_basic + F x_free = b`` gives ``x = x0 + Z x_free``. The reduced
    positive-definite system is ``Z' H Z x_free = Z' (g - H x0)`` (Gill,
    Murray, Saunders and Wright 1991, sections 2.3 and 6.1). Reconstructing
    the basic coordinates from their equations avoids both the saddle
    system's squared constraint condition and cancellation in ``beta + step``.
    No rank is truncated here: only a full-rank H reaches this recovery.
    The caller still requires the original primal, dual and gap certificate.
    """
    k, p = A.shape
    if not 0 < k <= p:
        return None
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            q, r, pivots = scipy.linalg.qr(A, mode="economic", pivoting=True, check_finite=False)
            triangular = r[:, :k]
            particular = np.zeros(p)
            particular[pivots[:k]] = _solve_triangular(triangular, q.T @ b, check_finite=False)
            candidate = particular.copy()
            if k < p:
                null = np.zeros((p, p - k))
                null[pivots[:k]] = -_solve_triangular(triangular, r[:, k:], check_finite=False)
                null[pivots[k:]] = np.eye(p - k)
                reduced = _symmetric_part(null.T @ H @ null)
                score = null.T @ (g - H @ particular)
                if not np.isfinite(reduced).all() or not np.isfinite(score).all():
                    return None
                factor = scipy.linalg.cho_factor(reduced, check_finite=False)
                free = scipy.linalg.cho_solve(factor, score, check_finite=False)
                candidate[pivots[k:]] = free
                candidate[pivots[:k]] = _solve_triangular(
                    triangular, q.T @ (b - A[:, pivots[k:]] @ free), check_finite=False
                )
            # The global QR may mix equations from blocks of very different
            # magnitudes. Refine the basic coordinates in the original
            # equations when their residual exceeds dot-product roundoff.
            if np.any(np.abs(_feasibility_slack(A, candidate, b)) > _roundoff_tolerance(p)):
                correction = _solve_triangular(
                    triangular, q.T @ (b - A @ candidate), check_finite=False
                )
                if np.isfinite(correction).all():
                    candidate[pivots[:k]] += correction
    except (np.linalg.LinAlgError, ValueError):
        return None
    return candidate if np.isfinite(candidate).all() else None


# A saddle system at least this large, in a solve that has already taken this many
# direct saddle solves, is solved from one factorization updated by Schur complement.
_UPDATE_MIN_SIZE = 128
_UPDATE_AFTER = 32
# Working-set changes one base factorization carries before it is refactored.
_UPDATE_LIMIT = 32


class _SaddleUpdates:
    """Saddle solves on a changing working set from one equilibrated LU, by Schur complement.

    ``K0``, the saddle matrix of the working set at the last factorization, is
    equilibrated as in ``_solve_saddle_direct`` and LU-factored once. A row added
    since borders ``K0`` with its constraint row and column; a base row dropped
    borders it with a unit row and column that free its equation and hold its
    multiplier at zero. The bordered system is solved through its Schur complement
    (Gill, Murray, Saunders and Wright, SIAM J. Sci. Stat. Comput. 5(3), 1984,
    section 3.6.2). ``K0`` is refactored on the working set after ``_UPDATE_LIMIT``
    changes, and wherever an updated step fails its check (``step``), as SQIC does
    (Gill and Wong, UCSD CCoM 14-03, 2014, section 7). Owner and lifetime: one solve.
    """

    def __init__(self, H: NDArray, rows: NDArray, tol: float) -> None:
        self.H, self.rows, self.p, self.tol = H, rows, H.shape[0], tol
        self.lu: NDArray | None = None
        self.size = 0
        self.usable = True

    def _factor(self, active: list[int]) -> bool:
        p, k = self.p, len(active)
        K = np.zeros((p + k, p + k))
        K[:p, :p] = self.H
        K[:p, p:] = -self.rows[active].T
        K[p:, :p] = self.rows[active]
        scale, _, _, info = _LAPACK.dsyequb(K)
        if info != 0 or not np.all(np.isfinite(scale) & (scale > 0.0)):
            scale = np.ones(p + k)
        lu, pivots, info = _LAPACK.dgetrf(K * scale[:, None] * scale[None, :])
        if info != 0:
            self.usable = False
            return False
        self.lu, self.pivots, self.scale, self.size = lu, pivots, scale, p + k
        self.base = {row: p + position for position, row in enumerate(active)}
        self.borders: dict[tuple[int, bool], tuple[NDArray, NDArray]] = {}
        return True

    def _solve(self, rhs: NDArray) -> NDArray:
        return _LAPACK.dgetrs(self.lu, self.pivots, rhs)[0]

    def _border(self, row: int, added: bool) -> tuple[NDArray, NDArray]:
        """The scaled border row of ``row``, and ``K0`` solved against its scaled column."""
        if (row, added) not in self.borders:
            column, border = np.zeros(self.size), np.zeros(self.size)
            if added:
                column[: self.p], border[: self.p] = -self.rows[row], self.rows[row]
            else:
                column[self.base[row]] = border[self.base[row]] = 1.0
            self.borders[row, added] = (border * self.scale, self._solve(column * self.scale))
        return self.borders[row, added]

    def step(self, active: list[int], rhs: NDArray) -> NDArray | None:
        """The step of the saddle system on ``active``; ``None`` where only a direct solve can give it.

        ``K0``'s own solve is LU's, as the direct path's. An updated step is kept when the
        complement is not singular to working precision (a condition estimate below
        ``1 / u``) and the step meets the working rows to ``tol`` of their own magnitudes,
        ``|A_w||s| + |r|``. Its error shows there: ``K0``'s backward error times the
        bordered multipliers, large where the complement is ill-conditioned, which in the
        gradient rows is small beside those multipliers' own terms.
        """
        if self.lu is not None:
            added = [j for j, row in enumerate(active) if row not in self.base]
            dropped = sorted(set(self.base) - set(active))
            if len(added) + len(dropped) <= _UPDATE_LIMIT:
                step = self._bordered(active, rhs, added, dropped)
                unchanged = not (added or dropped)
                if step is not None and (unchanged or self._holds(active, rhs, step)):
                    return step
        if not self.usable or not self._factor(active):
            return None
        return self._bordered(active, rhs, [], [])

    def _holds(self, active: list[int], rhs: NDArray, step: NDArray) -> bool:
        """Whether ``step`` meets the working rows to ``tol`` of their own magnitudes."""
        rows, target = self.rows[active], rhs[self.p :]
        magnitude = np.abs(rows) @ np.abs(step) + np.abs(target)
        bound = (self.tol + _roundoff_tolerance(self.p)) * magnitude
        return bool(np.all(np.abs(rows @ step - target) <= bound))

    def _bordered(
        self, active: list[int], rhs: NDArray, added: list[int], dropped: list[int]
    ) -> NDArray | None:
        """``K0`` bordered by ``added`` and ``dropped``, solved; ``None`` past working precision."""
        p = self.p
        base_rhs = np.zeros(self.size)
        base_rhs[:p] = rhs[:p]
        for j, row in enumerate(active):
            if row in self.base:
                base_rhs[self.base[row]] = rhs[p + j]
        solution = self._solve(self.scale * base_rhs)
        borders = [self._border(active[j], True) for j in added]
        borders += [self._border(row, False) for row in dropped]
        if borders:
            rows = np.column_stack([border for border, _ in borders])
            solved = np.column_stack([column for _, column in borders])
            target = np.concatenate([rhs[p + np.asarray(added, dtype=int)], np.zeros(len(dropped))])
            complement = -(rows.T @ solved)
            lu, pivots, info = _LAPACK.dgetrf(complement)
            if info != 0:
                return None
            rcond, _ = _LAPACK.dgecon(lu, float(np.abs(complement).sum(axis=0).max()))
            if not rcond > UNIT_ROUNDOFF:
                return None
            solution = solution - solved @ _LAPACK.dgetrs(lu, pivots, target - rows.T @ solution)[0]
        step = (self.scale * solution)[:p]
        return step if np.all(np.isfinite(step)) else None


def _project_feasible(
    beta: NDArray,
    A: NDArray,
    b: NDArray,
    tol: float,
    *,
    structure: _ConstraintStructure | None = None,
) -> NDArray:
    """Repair a half-space violation, for at most 100 sweeps.

    Termination uses the same homogeneous primal predicate as the QP. Each
    repaired row is normalized before its squared norm is formed, preserving
    the projection under tiny or large constraint units. A violated zero row
    is impossible to repair and leaves an uncertified candidate. Exhaustion
    also requires the caller to check feasibility; neither case is success.
    ``structure``, when given, is ``_constraint_structure(A)``.
    """
    beta = beta.copy()
    # Loop-invariant: only ``A @ beta`` changes between sweeps.
    if structure is None:
        abs_A = np.abs(A)
        row_max = np.max(abs_A, axis=1, initial=0.0)
    else:
        abs_A, row_max = structure.abs_entries, structure.row_max
    for _ in range(100):
        # Inlined rather than calling ``_feasibility_slack``, which would
        # recompute the matvec; the arithmetic is identical term for term.
        products, magnitude, bounds, _, _ = _constraint_actions(A, beta, b, abs_A)
        violations = products - bounds
        scale = _feasibility_scale(products, bounds, abs_products=magnitude)
        slack = np.divide(violations, scale, out=np.zeros_like(violations), where=scale > 0.0)
        if slack.min() >= -tol - _roundoff_tolerance(A.shape[1]):
            break
        worst = int(np.argmin(violations))
        # Project onto the violated constraint: a^T x >= b_i
        a = A[worst]
        row_scale = float(row_max[worst])
        if row_scale == 0.0:
            break  # A violated structurally zero row cannot be repaired.
        normalized = a / row_scale
        deficit = b[worst] / row_scale - normalized @ beta
        beta += deficit / (normalized @ normalized) * normalized
    return beta


class _ConstraintBlocks(NamedTuple):
    """Coefficient blocks that no constraint row couples.

    ``columns[j]`` holds block ``j``'s coefficients and ``width[j]`` their
    count; ``row_label[i]`` is row ``i``'s block, ``-1`` for a zero row.
    ``least_width`` is the smallest count, 0 with no block.
    """

    columns: list[NDArray]
    row_label: NDArray
    width: NDArray
    least_width: int


def _constraint_blocks(A: NDArray) -> _ConstraintBlocks:
    """Coefficient blocks that no constraint row couples, each with its rows.

    These are the connected components of the bipartite row-column support
    graph of ``A``; in a fitted model, one shape-constrained term's
    coefficients. Each nonzero row lies in exactly one block, so a block's
    working rows constrain only that block's coefficients.
    """
    m, p = A.shape
    support = A != 0
    if p and np.any(np.all(support, axis=1)):
        # A row touching every coefficient joins them, and every nonzero row, in one block.
        return _ConstraintBlocks(
            columns=[np.arange(p)],
            row_label=np.where(np.any(support, axis=1), 0, -1).astype(np.intp),
            width=np.array([p]),
            least_width=p,
        )
    rows, cols = np.nonzero(A)
    # ``np.nonzero`` lists entries row by row, so the row nodes' adjacency is
    # already in CSR order; the column nodes have no stored entries.
    indptr = np.full(m + p + 1, rows.size, dtype=np.intp)
    indptr[0] = 0
    indptr[1 : m + 1] = np.cumsum(np.bincount(rows, minlength=m))
    graph = scipy.sparse.csr_matrix((np.ones(rows.size), m + cols, indptr), shape=(m + p, m + p))
    count, labels = scipy.sparse.csgraph.connected_components(graph, directed=False)
    row_component, column_component = labels[:m], labels[m:]
    has_columns = np.zeros(count, dtype=bool)
    has_columns[column_component] = True
    components = np.unique(row_component[has_columns[row_component]])
    block_of = np.full(count, -1, dtype=np.intp)
    block_of[components] = np.arange(components.size)
    column_label = block_of[column_component]
    width = np.bincount(column_label[column_label >= 0], minlength=components.size)
    return _ConstraintBlocks(
        columns=[np.flatnonzero(column_label == j) for j in range(components.size)],
        row_label=block_of[row_component],
        width=width,
        least_width=int(width.min()) if width.size else 0,
    )


class _Equalities(NamedTuple):
    """The rows that hold ``a @ beta`` at zero, a row and its opposite, and the system without them.

    ``rows`` are those rows and ``rest`` the others. ``free`` is an orthonormal basis of the
    coefficients that meet them, in which the other rows are ``A``, with ``structure``.
    """

    rows: list[int]
    rest: NDArray
    free: NDArray
    A: NDArray
    structure: _ConstraintStructure


class _ConstraintStructure(NamedTuple):
    """What a solve reads from ``A`` alone, for a system several solves share.

    ``abs_entries`` is ``|A|`` and ``row_max`` each row's largest ``|entry|``.
    ``scaled_rows`` is each row divided by ``row_max``, or by 1 for a zero row:
    the working subproblem's equality rows. ``unit_rows`` are those rows at
    unit Euclidean norm, zero for a zero row (``_WorkingBasis``), and
    ``blocks`` is ``_constraint_blocks(A)``. ``equalities`` are the rows
    to solve out, if any.
    """

    abs_entries: NDArray
    row_max: NDArray
    scaled_rows: NDArray
    unit_rows: NDArray
    blocks: _ConstraintBlocks
    equalities: _Equalities | None = None


def _constraint_structure(A: NDArray, equal: list[int] | None = None) -> _ConstraintStructure:
    """Build ``_ConstraintStructure`` for ``A``, once for every solve on that system.

    ``equal`` are rows that come in opposite pairs bounded by zero. An active-set path meets
    such a pair one row at a time and can circle between its sides; a basis of the
    coefficients that meet them all solves them out (the null-space method, Nocedal and
    Wright 2006, section 16.2). A row they imply is zero there, and not its rounding.
    """
    A = np.asarray(A, dtype=float)
    abs_A = np.abs(A)
    row_max = np.max(abs_A, axis=1, initial=0.0)
    scaled_rows = A / np.where(row_max > 0.0, row_max, 1.0)[:, None]
    norm = np.linalg.norm(scaled_rows, axis=1)
    unit_rows = np.divide(
        scaled_rows, norm[:, None], out=np.zeros_like(A), where=norm[:, None] > 0.0
    )
    equalities = None
    if equal:
        from superglm.solvers.irls_direct._finalise import _active_face_basis

        rest = np.setdiff1d(np.arange(len(A)), equal)
        free = _active_face_basis(A[equal])
        reduced = A[rest] @ free
        size = np.linalg.norm(A[rest], axis=1)
        reduced[np.linalg.norm(reduced, axis=1) <= _IMPLIED_TOL * size] = 0.0
        equalities = _Equalities(equal, rest, free, reduced, _constraint_structure(reduced))
    return _ConstraintStructure(
        abs_A, row_max, scaled_rows, unit_rows, _constraint_blocks(A), equalities
    )


def _homogeneous_feasible_start(
    beta: NDArray, A: NDArray, b: NDArray, tol: float
) -> NDArray | None:
    """Phase one for rows zero satisfies: each block that violates its rows restarts at zero.

    A primal active-set method needs a feasible start (Nocedal and Wright,
    *Numerical Optimization*, 2nd ed., 2006, section 16.5), found in general
    by a phase-one LP. A block whose rows all have ``b <= 0`` holds them at
    ``beta[block] = 0``, so no LP is needed: a homogeneous block (every
    ``b == 0``) is a cone with that point as its apex, and a cap, whose bounds
    contain a zero log effect, has ``b <= 0``. Blocks that satisfy their rows
    keep their coefficients. ``None`` when a violated block has a row zero
    violates (``b > 0``).
    """
    beta = beta.copy()
    blocks = _constraint_blocks(A)
    for j, block_cols in enumerate(blocks.columns):
        rows = np.flatnonzero(blocks.row_label == j)
        if _is_feasible(A[rows], beta, b[rows], tol):
            continue
        if np.any(b[rows] > 0.0):
            return None
        beta[block_cols] = 0.0
    return beta


def _raises_rank(distance: float | NDArray) -> bool | NDArray:
    """The shared factor rank rule for a unit vector at ``distance`` from an orthonormal span.

    ``distance`` may be an array of distances, each decided alone.

    The unit columns ``[Q, a]``, with ``a`` at relative distance ``rho`` from ``range(Q)``, have
    singular values 1 and ``sqrt(1 +- sqrt(1 - rho**2))``. ``decompose_factor``'s rule,
    ``sigma_min > factor_rcond * sigma_max``, reads ``rho > factor_rcond * (1 + sqrt(1 -
    rho**2))``, between ``factor_rcond`` and twice it, far above the projection's rounding.
    The rule is sequential (a Gram-Schmidt decision on ``[Q, a]``), not on ``[A_W.T, a]``: with
    ill-conditioned working rows the two can differ near the threshold, and the effect is a
    disclosed non-convergence, not a wrong number.
    """
    cosine = np.sqrt(np.maximum(0.0, 1.0 - distance * distance))
    return distance > SHARED_RANK_POLICY.factor_rcond * (1.0 + cosine)


class _WorkingBasis:
    """An orthonormal basis of the working rows' span, in working-set order.

    Working-set rows must stay linearly independent (Nocedal and Wright 2006, section 16.5;
    Gill and Wong, Math. Prog. Comp. 7, 2015, section 2): in exact arithmetic a dependent row
    cannot block, since ``A_w @ step = 0``; rounding makes it appear to.
    ``q`` and ``r`` are the thin QR factors of the working rows, each scaled to unit norm
    (``unit_rows``), taken as columns and updated by ``scipy.linalg.qr_insert`` and
    ``qr_delete`` (Golub and Van Loan 2013, section 6.5). A candidate raises the working rank
    when its distance from ``range(q)`` passes ``_raises_rank``: one ``O(p k)`` projection.
    """

    def __init__(self, unit_rows: NDArray) -> None:
        self.rows = unit_rows
        self.q = np.zeros((unit_rows.shape[1], 0))
        self.r = np.zeros((0, 0))

    def start(self, working: list[int]) -> list[int]:
        """Factor a warm working set; rows dependent on those before them are left out.

        In unpivoted QR, ``|r_jj|`` is column ``j``'s distance from the span
        of the columns before it, so one factorization of the leading rows
        decides them up to the first that does not raise the rank: the thin
        factors of that prefix are the leading columns of ``q`` and block of
        ``r``. The rows from there are decided one at a time, and once the rows
        kept span every coefficient, every later row is dependent.
        """
        p = self.q.shape[0]
        lead = min(len(working), p)
        kept: list[int] = []
        if lead:
            q, r = scipy.linalg.qr(self.rows[working[:lead]].T, mode="economic", check_finite=False)
            independent = _raises_rank(np.abs(np.diag(r)))
            prefix = lead if np.all(independent) else int(np.argmin(independent))
            self.q, self.r = q[:, :prefix], r[:prefix, :prefix]
            kept = list(working[:prefix])
            if prefix < lead:
                kept += self._extend(working[prefix + 1 :])
        return kept

    def _extend(self, rows: list[int]) -> list[int]:
        """Insert each of ``rows`` that raises the rank of those before it; return them."""
        kept: list[int] = []
        for row in rows:
            if self.q.shape[1] == self.q.shape[0]:
                break
            if self.raises_rank(row):
                self.insert(row)
                kept.append(row)
        return kept

    def distance(self, row: int) -> float:
        """The distance of unit row ``row`` from the working rows' span."""
        candidate = self.rows[row]
        residual = candidate - self.q @ (self.q.T @ candidate)
        # ``np.linalg.norm``'s own formula for a vector, without its dispatch.
        return math.sqrt(residual.dot(residual))

    def raises_rank(self, row: int) -> bool:
        """Whether row ``row`` of ``A`` is independent of the working rows."""
        return bool(_raises_rank(self.distance(row)))

    def rank_counts(self, row: int, floor: float) -> bool:
        """Whether ``matrix_rank`` counts row ``row`` independent of the working rows: a
        distance above ``floor`` shows it (_full_column_rank's margin), and below it the SVD
        decides."""
        if self.distance(row) > floor:
            return True
        stacked = np.column_stack([self.q, self.rows[row]])
        return int(np.linalg.matrix_rank(stacked)) > self.q.shape[1]

    def coordinates(self, along: NDArray) -> NDArray:
        """The weights of the working rows that sum to ``q @ along``."""
        return _solve_triangular(self.r, along, check_finite=False) if along.size else along

    def least_norm(self, target: NDArray) -> tuple[NDArray, NDArray]:
        """The point of least norm where the working rows read ``target``, and its multipliers."""
        if not target.size:
            return np.zeros(self.q.shape[0]), target
        along = _solve_triangular(self.r, target, trans="T", check_finite=False)
        return self.q @ along, self.coordinates(along)

    def exchange(self, row: int, positions: NDArray) -> int | None:
        """Of the working rows at ``positions``, the one whose removal lets dependent row ``row``
        raise the rank, or ``None``.

        ``row``'s unit vector is ``sum_k c_k w_k`` over the unit working rows (``r @ c = q.T @
        a``); with the dual basis ``inv(r) @ q.T``, ``row`` lies ``c_k / ||inv(r)[k]||`` from
        the others once ``w_k`` leaves. Only ``c_k > 0`` qualifies: ``w_k`` then turns slack
        along the step ``row`` blocks, where ``c_k < 0`` (a slab's far side) breaks it (Gill
        and Wong 2015, Result 3.3(b); qpOASES's ratio test (16) is one-signed too). The
        farthest, keeping the rows best separated, is taken if ``_raises_rank`` accepts it.
        """
        coefficients = scipy.linalg.solve_triangular(
            self.r, self.q.T @ self.rows[row], check_finite=False
        )
        dual = scipy.linalg.solve_triangular(self.r, np.eye(self.r.shape[0]), check_finite=False)
        distance = coefficients[positions] / _row_norms(dual[positions])
        best = int(np.argmax(distance))
        return int(positions[best]) if _raises_rank(distance[best]) else None

    def insert(self, row: int) -> None:
        """Append row ``row`` of ``A`` to the working rows."""
        self.q, self.r = _qr_insert(
            self.q, self.r, self.rows[row], self.q.shape[1], which="col", check_finite=False
        )

    def delete(self, position: int) -> None:
        """Remove the working row at ``position``.

        ``qr_delete`` reads a square ``q`` as a full factor and keeps all its
        columns, so with as many working rows as coefficients the result still
        spans every direction. The thin factor of the ``k`` rows left is the
        leading ``k`` columns of ``q`` and rows of ``r``, the rest of ``r``
        being zero.
        """
        q, r = _qr_delete(self.q, self.r, position, which="col", check_finite=False)
        k = r.shape[1]
        self.q, self.r = q[:, :k], r[:k]


def _row_norms(matrix: NDArray) -> NDArray:
    """The Euclidean norm of each row of ``matrix``, scaled by a power of two first, as LAPACK's
    ``xNRM2`` scales, so a finite row whose squares overflow keeps its finite norm."""
    exponent = np.frexp(np.max(np.abs(matrix), axis=1, initial=0.0))[1]
    scaled = np.ldexp(matrix, -exponent[:, None])
    return np.ldexp(np.sqrt(np.einsum("ij,ij->i", scaled, scaled)), exponent)


class _CycleGuard:
    """Anti-cycling for the active-set loop: Bland's rule once a degenerate cycle shows.

    A release undone by a zero step that re-blocks its row makes the working sets cycle with
    the objective fixed. A working set met again at a feasible point, the objective unchanged
    past its rounding, is that cycle. From then on a release takes the eligible row of least
    index, as the ratio test breaks its ties (Bland, Math. Oper. Res. 2(2), 1977; for
    active-set QP, Forsgren, Gill and Wong, Math. Program. 159, 2016, section 5.4). The rule
    assumes every working row binds (Nocedal and Wright 2006, Algorithm 16.3, ``W_0`` within
    the rows active at ``x_0``); a warm set may hold rows that do not, so the switch keeps
    only the binding ones. Owner and lifetime: one solve.
    """

    def __init__(
        self, H: NDArray, g: NDArray, A: NDArray, b: NDArray, tol: float, abs_A: NDArray
    ) -> None:
        self.A, self.b, self.tol, self.abs_A = A, b, tol, abs_A
        # The objective's two terms are compared in powers of two scaled out of H, g and the
        # points, so a finite problem near the exponent range cannot overflow the comparison.
        self.h_exponent = _exponent(H)
        self.g_exponent = _exponent(g)
        self.H = np.ldexp(H, -self.h_exponent)
        self.g = np.ldexp(g, -self.g_exponent)
        self.least_index = False
        # Each working set met, as the order-free set of its rows, with the point it was met at.
        self.visited: dict[frozenset[int], NDArray] = {}

    def keys(self, active: list[int]) -> NDArray | None:
        """The working rows' indices where releases follow Bland's rule; ``None`` before."""
        return np.asarray(active) if self.least_index else None

    def note(self, active: list[int], beta: NDArray, basis: _WorkingBasis) -> None:
        """Record the working set ``active`` at ``beta``, after the loop changes it; on the
        switch, leave out of ``active`` and ``basis`` the rows that do not bind at ``beta``."""
        if self.least_index:
            return
        key = frozenset(active)
        earlier = self.visited.get(key)
        self.visited[key] = beta
        if earlier is None or not self._tied(earlier, beta):
            return
        if not _is_feasible(self.A, beta, self.b, self.tol, abs_A=self.abs_A):
            return
        self.least_index = True
        loose = _loose_rows(self.A, beta, self.b, active, self.abs_A, self.tol)
        for position in loose[::-1].tolist():
            active.pop(position)
            basis.delete(position)

    def _tied(self, earlier: NDArray, beta: NDArray) -> bool:
        """Whether the objectives at ``earlier`` and ``beta`` agree within twice either's
        rounding bound (Higham 2002, section 3.1), both in one power of two. A cycle leaves the
        objective unchanged; a working set met again after the objective rose (a warm start
        whose rows were not tight) is not one."""
        return self._change(earlier, beta) == 0.0

    def _change(self, earlier: NDArray, beta: NDArray) -> float:
        """The objective at ``beta`` less that at ``earlier``, in one power of two, or zero
        where it is within twice either's rounding bound."""
        x_exponent = max(_exponent(earlier), _exponent(beta))
        quadratic = 2 * x_exponent + self.h_exponent
        linear = x_exponent + self.g_exponent
        top = max(quadratic, linear)
        values, magnitudes = [], []
        for point in (earlier, beta):
            x = np.ldexp(point, -x_exponent)
            values.append(
                np.ldexp(0.5 * float(x @ (self.H @ x)), quadratic - top)
                - np.ldexp(float(self.g @ x), linear - top)
            )
            magnitudes.append(
                np.ldexp(0.5 * float(np.abs(x) @ (np.abs(self.H) @ np.abs(x))), quadratic - top)
                + np.ldexp(float(np.abs(self.g) @ np.abs(x)), linear - top)
            )
        rounding = 2.0 * gamma(len(beta) + 2) * max(magnitudes)
        change = values[1] - values[0]
        return 0.0 if abs(change) <= rounding else float(change)

    def descended(self, earlier: NDArray, beta: NDArray) -> bool:
        """Whether the objective at ``beta`` is below that at ``earlier`` past their rounding."""
        return self._change(earlier, beta) < 0.0


def _exponent(values: NDArray) -> int:
    """The power of two that scales ``values``' largest magnitude into [0.5, 1)."""
    return int(np.frexp(float(np.max(np.abs(values), initial=0.0)))[1])


def _line_minimum(cycles: _CycleGuard, beta: NDArray, step: NDArray) -> float:
    """The step length ``alpha* = (g - H beta) @ step / step @ H @ step`` that minimizes the
    objective along ``step``, when it is below one, else ``1.0``.

    Every term is formed in powers of two scaled out of ``H``, ``g`` (the guard's copies),
    ``beta`` and ``step``, and the quotient of their mantissas carries the exponent, so a
    finite problem near the exponent range cannot overflow it. Zero or negative curvature
    reads as no minimum before the end.
    """
    s_exponent, x_exponent = _exponent(step), _exponent(beta)
    s = np.ldexp(step, -s_exponent)
    hs = cycles.H @ s
    curvature = float(s @ hs)
    if not curvature > 0.0:
        return 1.0
    linear = cycles.g_exponent - cycles.h_exponent
    top = max(linear, x_exponent)
    slope = np.ldexp(float(cycles.g @ s), linear - top) - np.ldexp(
        float(np.ldexp(beta, -x_exponent) @ hs), x_exponent - top
    )
    if not slope > 0.0:
        return 0.0
    slope_mantissa, slope_exponent = math.frexp(float(slope))
    curvature_mantissa, curvature_exponent = math.frexp(curvature)
    exponent = slope_exponent - curvature_exponent + top - s_exponent
    # The mantissas' quotient lies in (1/2, 2), so from 2**2 up alpha is at least 1.
    if exponent >= 2:
        return 1.0
    return min(math.ldexp(slope_mantissa / curvature_mantissa, exponent), 1.0)


def _beyond_return(beta: NDArray, step: NDArray, alpha: float, tol: float) -> bool:
    """Whether the full step reaches so far past ``beta + alpha * step`` that coming back
    cannot hold the feasibility band: a point ``reach`` times larger carries ``u * reach`` of
    rounding, in the units of the iterates around it, against ``tol``. Only the coordinates
    the step moves count, so a large coordinate it leaves alone cannot hide the reach."""
    moved = step != 0.0
    if not np.any(moved):
        return False
    far = float(np.max(np.abs(beta[moved] + step[moved])))
    near = max(
        float(np.max(np.abs(beta[moved]))), float(np.max(np.abs(beta[moved] + alpha * step[moved])))
    )
    return far * UNIT_ROUNDOFF > tol * near


def _zero_block_faces(
    beta: NDArray,
    A_eq: NDArray,
    b: NDArray,
    active: list[int],
    blocks: _ConstraintBlocks,
    full_rank: dict[tuple[int, ...], bool],
    zero_meets: NDArray,
) -> NDArray:
    """Construct the exact zero point of each block on a homogeneous zero face.

    This is the ``n_eq >= p`` construction in ``solve_constrained_qp`` applied to one block at
    a time. If a block's homogeneous working rows have full column rank, the face fixes
    ``beta[block_cols] == 0`` exactly; otherwise cancellation residue around 1e-15 stays in the
    block and primal slack, measured relative to it, reads as violated, up to ``-1``. ``A_eq``
    holds the normalized working rows in ``active`` order, ``full_rank`` caches the rank
    decision by row tuple, and only blocks with at least as many working rows as coefficients
    are examined. ``zero_meets[j]`` says zero meets every row of block ``j`` (``b <= 0`` there);
    elsewhere the zero point is not a move the loop may make, since a warm working row that does
    not bind can put it outside the other rows, and the saddle step goes through the ratio test.
    """
    if len(active) < blocks.least_width:
        # No block has as many working rows as coefficients.
        return beta
    labels = blocks.row_label[active]
    counts = np.bincount(labels[labels >= 0], minlength=blocks.width.size)
    for j in np.flatnonzero((counts >= blocks.width) & zero_meets):
        block_cols = blocks.columns[j]
        local = np.flatnonzero(labels == j)
        rows = tuple(active[k] for k in local)
        if np.any(b[list(rows)] != 0.0):
            continue
        if rows not in full_rank:
            rank = decompose_factor(A_eq[np.ix_(local, block_cols)]).rank
            full_rank[rows] = rank == block_cols.size
        if full_rank[rows] and np.any(beta[block_cols] != 0.0):
            beta = beta.copy()
            beta[block_cols] = 0.0
    return beta


def _inverse_root(decomposition: RankDecomposition) -> NDArray | None:
    """``S`` with ``S @ S.T`` the inverse that ``decomposition`` solves with, or ``None`` where
    its entries leave the float64 range."""
    if decomposition.equilibrated_solution_basis is not None:
        return None
    factor, basis = decomposition.cholesky_factor, decomposition.solution_basis
    if factor is None:
        values = decomposition.retained_values
        return None if basis is None or values is None else basis / np.sqrt(values)
    columns = decomposition.active_columns
    root = np.zeros((decomposition.width, columns.size))
    scale = np.diag(1.0 / decomposition.column_scale[columns])
    root[columns] = _solve_triangular(factor, scale, lower=True, check_finite=False).T
    return root


def _null_directions(decomposition: RankDecomposition, H: NDArray) -> NDArray:
    """Return null directions of ``H`` for the columns dropped by the rank rule.

    Each column moves one dropped coefficient while staying in ``null(H)``,
    scaled by ``2**10`` in the inverse-scale units of :func:`_inverse_root` so
    a step along it costs ``2**-20`` of a step along a retained direction. A
    zero column of ``H`` takes the largest inverse-scale unit of the retained
    columns.
    """
    kept, scale = decomposition.active_columns, decomposition.column_scale
    dropped = np.setdiff1d(np.arange(decomposition.width), kept)
    null = -decomposition.solve(H[:, dropped])
    null[dropped, np.arange(dropped.size)] = 1.0
    unit = np.where(scale[dropped] > 0.0, scale[dropped], np.min(scale[kept], initial=np.inf))
    return null * (2.0**10 / unit)


def _face_minimum(rows: NDArray, target: NDArray, kept: int) -> NDArray:
    """Return ``y`` solving ``rows @ y = target`` with least norm on its first ``kept`` entries.

    Eliminates the remaining unpenalised entries by projecting onto their left
    null space so row combinations independent of them decide the first
    ``kept`` entries, then solves for the remainder (null-space elimination,
    Nocedal and Wright 2006, section 16.2). Assumes non-zero rows in ``rows``.
    """
    rcond, size = SHARED_RANK_POLICY.factor_rcond, _row_norms(rows)
    target = target / size
    along, free = np.hsplit(rows / size[:, None], [kept])
    left, values, right = np.linalg.svd(free)
    read = int(np.count_nonzero(values > rcond))
    apart = left[:, read:].T
    y = np.linalg.lstsq(apart @ along, apart @ target, rcond=rcond)[0]
    rest = left[:, :read].T @ (target - along @ y) / values[:read]
    return np.r_[y, right[:read].T @ rest]


def _dual_active_set(
    root: NDArray,
    start: NDArray,
    A: NDArray,
    b: NDArray,
    warm: list[int],
    tol: float,
    structure: _ConstraintStructure,
    faces: tuple[_ConstraintBlocks, dict[tuple[int, ...], bool], NDArray],
) -> tuple[NDArray, list[int], int] | None:
    """The optimum, its working rows and the steps taken, by the dual active-set method.

    Goldfarb and Idnani (Math. Program. 27, 1983): from the unconstrained optimum ``start``, the
    most violated row enters, and a working row whose multiplier would turn negative leaves
    first. No point that meets the rows is needed, and a row in the working rows' span enters
    only once one of them has left, so they stay independent. With ``root @ root.T = H^-1`` and
    ``beta = start + root @ y`` it is the least ``||y||`` with ``A @ beta >= b``. A warm set keeps
    its rows with nonnegative multipliers. ``None`` where no solution is found.
    """
    if root.shape[1] < 2:  # SciPy's updates need two columns
        return None
    rows = A @ root
    size = _row_norms(rows)
    size = np.where(size > 0.0, size, 1.0)
    rows /= size[:, None]
    target = (b - A @ start) / size
    rounding = _roundoff_tolerance(A.shape[1])
    basis = _WorkingBasis(rows)
    active = basis.start(warm)
    y, multipliers = basis.least_norm(target[active])
    while np.any(multipliers < 0.0):
        for position in np.flatnonzero(multipliers < 0.0)[::-1].tolist():
            active.pop(position)
            basis.delete(position)
        y, multipliers = basis.least_norm(target[active])
    entering = -1
    for used in range(1, _qp_iteration_budget(A) + 1):
        if entering < 0:
            beta = start + root @ y
            # One step of iterative refinement on the working rows.
            gap, _ = basis.least_norm((b[active] - A[active] @ beta) / size[active])
            beta = _zero_block_faces(
                beta + root @ gap, structure.scaled_rows[active], b, active, *faces
            )
            slack = _feasibility_slack(A, beta, b, abs_A=structure.abs_entries)
            slack[active] = 0.0
            entering = int(np.argmin(slack))
            if slack[entering] >= -tol - rounding:
                return beta, active, used
        row = rows[entering]
        along = basis.q.T @ row
        step = row - basis.q @ along
        fall = basis.coordinates(along)
        length = float(step @ step)
        full = part = np.inf
        if _raises_rank(math.sqrt(length)):
            full = (target[entering] - row @ y) / length
        leaving = np.flatnonzero(fall > rounding * _maximum(np.abs(fall), 0.0))
        if leaving.size:
            ratios = multipliers[leaving] / fall[leaving]
            first = int(np.argmin(ratios))
            part, position = float(ratios[first]), int(leaving[first])
        if part < full:
            y = y + part * step
            multipliers = np.delete(multipliers - part * fall, position)
            active.pop(position)
            basis.delete(position)
        elif full < np.inf:
            active.append(entering)
            basis.insert(entering)
            y, multipliers = basis.least_norm(target[active])
            entering = -1
        else:
            return None  # no point meets every row
    return None


BLOCKING_TRACE_CHANNEL = "constrained_qp_blocking"


def _emit_blocking_decision(
    trace_run: TraceRun,
    *,
    iteration: int,
    A: NDArray,
    b: NDArray,
    beta: NDArray,
    beta_new: NDArray,
    step: NDArray,
    tol: float,
    products: NDArray,
    raw_step: NDArray,
    working_rows: tuple[int, ...],
    blocking: int,
    alpha_min: float,
) -> None:
    """Record one blocking-constraint decision as a ``step_decision`` event.

    Every recorded value is re-derived from the raw inputs, never copied from
    the loop's own arithmetic, so the trace can witness a wrong gate.
    """
    assert trace_run is not None  # narrowed by the caller's `tracing` guard
    products, magnitude, bounds, raw_step, direction_magnitude = _constraint_actions(
        A, beta, b, step=step
    )
    derived_scale = _feasibility_scale(products, bounds, abs_products=magnitude)
    direction_scale = np.maximum(derived_scale, direction_magnitude)
    derived_scaled_step = np.divide(
        raw_step, direction_scale, out=np.zeros_like(raw_step), where=direction_scale > 0.0
    )
    active_lookup = set(working_rows)
    considered = [
        index
        for index in range(A.shape[0])
        if index not in active_lookup and derived_scaled_step[index] < -tol
    ]
    scaled_slack = _feasibility_slack(A, beta, b)
    trace_run.emit_lazy(
        "step_decision",
        lambda: {
            "iteration": iteration,
            # Independently evaluated: the loop must reach this block only for
            # a step the convergence test rejects.
            "full_step_is_feasible": _is_feasible(A, beta_new, b, tol),
            "considered_rows": tuple(considered),
            # The working rows the candidate was tested against, in order.
            "working_rows": working_rows,
            # The ratio inputs (common power-of-two units on exceptional rows),
            # so a reader can recompute alpha instead of trusting its value.
            "row_products": tuple(float(products[i]) for i in considered),
            "row_b": tuple(float(bounds[i]) for i in considered),
            "row_raw_step": tuple(float(raw_step[i]) for i in considered),
            "row_scaled_slack": tuple(float(scaled_slack[i]) for i in considered),
            # Recorded because ``max(|b|, |A_i| @ |beta|)`` cannot be rebuilt
            # from ``row_products`` and ``row_b``.
            "row_scale": tuple(float(derived_scale[i]) for i in considered),
            "direction_scale": tuple(float(direction_scale[i]) for i in considered),
            # These dimensionless actions remain representable even when the
            # original-unit diagnostic floats above underflow during export.
            "row_scaled_step": tuple(float(derived_scaled_step[i]) for i in considered),
            "blocking_row": int(blocking),
            # Independently derived: a row the scaled gate excludes must never
            # be the one blocked on.
            "blocking_is_considered": blocking < 0 or blocking in considered,
            "blocking_scaled_step": (
                float(derived_scaled_step[blocking]) if blocking >= 0 else 0.0
            ),
            "alpha": float(alpha_min),
        },
        channel=BLOCKING_TRACE_CHANNEL,
        # Fixed: this seam is test-only and no caller passes a purpose.
        purpose="constrained_qp",
    )


def _qp_iteration_budget(A: NDArray) -> int:
    """Per-attempt limit, allowing for both working-set additions and releases."""
    m, p = A.shape
    return max(200, 4 * (m + p))


def solve_constrained_qp(
    H: NDArray,
    g: NDArray,
    A: NDArray,
    b: NDArray,
    active_set_init: list[int] | None = None,
    max_iter: int | None = None,
    tol: float = 1e-12,
    *,
    beta_start: NDArray | None = None,
    _trace_run: TraceRun | None = None,
    _structure: _ConstraintStructure | None = None,
    _decomposition: RankDecomposition | None = None,
    _dual_method: bool = True,
) -> QPResult:
    """Solve a convex quadratic subject to A @ beta >= b.

    H is symmetrized once, then decomposed by the shared PSD rank authority.
    A rank-deficient H is admitted only when g is consistent with its retained
    range. Material negative curvature and unresolved incompatible null scores
    are refused; constraints bounding an otherwise unbounded null direction
    remain outside this solver's capabilities.

    tol must lie in (0, 1). Primal feasibility uses the row-action scale
    max(|b_i|, |A_i| @ |beta|), plus a dimension-dependent rounding allowance.
    Dual signs and stationarity use normalized constraint rows and objective
    actions. Short coefficient steps, and a full step on a full-rank H, trigger
    the complete certificate rather than establish it. An exhausted or
    uncertified candidate is not converged.

    Where the rows outnumber the coefficients they move, or H is short of full
    rank, the dual method (_dual_active_set) goes first, and the primal loop,
    below, follows where it does not reach the certificate. Where zero breaks a
    row, the dual method follows a primal loop that ends off its rows.
    _dual_method=False leaves it out: the mean-space steps do, whose rows zero
    always meets.

    Each active-set attempt gets max_iter iterations, by default
    max(200, 4 * (number of constraint rows + number of coefficients)), which
    the dual method's cheaper steps always get. This limits work; active-set
    methods can visit many more faces.

    The working rows stay linearly independent (Nocedal and Wright 2006,
    section 16.5): the ratio test takes the least step among rows that raise
    the working rank (_WorkingBasis), ties to the lowest index. A row the step
    breaks that the rank cutoff calls dependent blocks by replacing a working
    row: one that does not bind (Gill and Wong 2015, Result 3.5), else one of
    the right sign while the objective falls (qpOASES's exchange, Ferreau et
    al. 2014, section 2.2), else it joins them where matrix_rank's rule counts
    it independent. A step toward warm rows that do not bind, which would
    reach too far past the objective's minimum along it to come back within
    tol, stops at that minimum, where they leave the working set (Gill and
    Wong 2015, section 3). A solve that leaves the plain loop this way and
    fails is solved again on the plain loop (_solve_qp). Each block whose
    homogeneous working rows have full column rank, and whose rows zero meets,
    is set to its exact zero point (_zero_block_faces), and the certificate's
    multipliers are fitted in the certificate's own units
    (_stationarity_certificate).

    A failed face certificate or an infeasible step with no independent
    blocker switches the equality subproblem to coordinate null-space form.
    A coordinate calculation on a face permits ordinary saddle refinement
    afterwards; changed faces try their ordinary solve first. The complete
    original certificate still decides convergence.

    active_set_init supplies a warm active set, whose rows need not bind at
    the start; a row dependent on those before it is left out. beta_start is a point the caller knows meets the
    rows: the loop starts from it, as the primal active-set method assumes
    (Nocedal and Wright 2006, Algorithm 16.3), instead of from the repair of
    the unconstrained optimum (_project_feasible), which need not reach the
    rows. A beta_start that does not meet them is ignored. The optional _trace_run emits blocking decisions
    only when explicitly enabled. _structure is _constraint_structure(A), for a
    caller that solves on one A repeatedly; without it each solve builds it.
    Its equalities, rows in opposite pairs, are solved out, and are in the
    active set the result reports.
    _decomposition is likewise decompose_gram of H's symmetric part.
    Result rank metadata describes the shared H decomposition; no ridge is
    added.
    """
    if _structure is not None and _structure.equalities is not None:
        equal, rest, free, reduced, structure = _structure.equalities
        warm = np.isin(rest, [] if active_set_init is None else active_set_init)
        result = solve_constrained_qp(
            free.T @ H @ free,
            free.T @ g,
            reduced,
            b[rest],
            np.flatnonzero(warm).tolist(),
            max_iter,
            tol,
            beta_start=None if beta_start is None else free.T @ beta_start,
            _trace_run=_trace_run,
            _structure=structure,
        )
        active = [*equal, *rest[result.active_set].tolist()]
        return replace(result, beta=free @ result.beta, active_set=active)
    if max_iter is None:
        max_iter = _qp_iteration_budget(A)
    departed: list[bool] = []
    first = _solve_qp(
        H,
        g,
        A,
        b,
        active_set_init,
        max_iter,
        tol,
        beta_start,
        _trace_run,
        _structure,
        _decomposition,
        conservative=False,
        departed=departed,
        dual_method=_dual_method,
    )
    if first.converged or not departed:
        return first
    # The warm-row and nearly-dependent-row moves gain far more solves than they lose, but a
    # degenerate path can still lose one the plain loop certifies. As qpOASES recedes to a safe
    # start when a warm start fails (Ferreau et al. 2014, section 3.12), the plain loop then
    # solves from the same start; the result reports both attempts' iterations.
    plain = _solve_qp(
        H,
        g,
        A,
        b,
        active_set_init,
        max_iter,
        tol,
        beta_start,
        _trace_run,
        _structure,
        _decomposition,
        conservative=True,
        departed=[],
        dual_method=False,
    )
    best = plain if plain.converged else first
    return replace(
        best,
        n_iter=first.n_iter + plain.n_iter,
        _budget_hits=first._budget_hits + plain._budget_hits,
    )


def _solve_qp(
    H: NDArray,
    g: NDArray,
    A: NDArray,
    b: NDArray,
    active_set_init: list[int] | None,
    max_iter: int,
    tol: float,
    beta_start: NDArray | None,
    _trace_run: TraceRun | None,
    _structure: _ConstraintStructure | None,
    _decomposition: RankDecomposition | None,
    *,
    conservative: bool,
    departed: list[bool],
    dual_method: bool,
) -> QPResult:
    """The active-set loop of ``solve_constrained_qp``.

    ``conservative`` turns off the moves for warm rows that do not bind and for rows the
    rank cutoff calls dependent, leaving the plain loop (Nocedal and Wright 2006, Algorithm
    16.3, with the rank filter and its recoveries). ``departed`` gains an entry when a solve
    leaves that loop's path, so its caller knows a plain solve could differ.
    """
    # Checked at the public boundary rather than at each use: every predicate
    # below reads ``tol``, and a vacuous one is not detectable from the result.
    # Spelled as a negated range so a NaN ``tol`` is rejected as well.
    if not 0.0 < tol < 1.0:
        raise ValueError(
            f"solve_constrained_qp requires 0 < tol < 1, got {tol!r}. tol is a "
            "relative tolerance whose normalized slack saturates at -1, so "
            "tol >= 1 accepts every finite constraint violation and the solve "
            "reports its unconstrained answer as converged. It is also the "
            "step-norm and multiplier-sign threshold, neither of which is "
            "meaningful at 1."
        )

    p = H.shape[0]
    m = A.shape[0]

    # Symmetrize once, in float: ``H + H.T`` in an integer dtype wraps.
    # ``rank._symmetric_part`` keeps a finite float ``H`` from overflowing.
    H_asarray = np.asarray(H, dtype=float)
    H_sym = _symmetric_part(H_asarray)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    g = np.asarray(g, dtype=float)

    # One decomposition by the shared rank policy serves every pure-H solve;
    # a singular H is rank-truncated rather than raising LinAlgError.
    try:
        decomposition = decompose_gram(H_sym) if _decomposition is None else _decomposition
    except ValueError as exc:
        raise ValueError(f"solve_constrained_qp requires a usable PSD H: {exc}") from exc

    def _result(
        beta: NDArray,
        active_set: list[int],
        n_iter: int,
        converged: bool = True,
    ) -> QPResult:
        """Build a result carrying the geometry every pure-H solve ran on.

        Attribute reads only -- no extra factorization.  A closure rather than a
        splatted dict so each field keeps its own type at every return site.
        """
        return QPResult(
            beta=beta,
            active_set=active_set,
            n_iter=n_iter,
            converged=converged,
            rank=int(decomposition.rank),
            width=int(decomposition.width),
            method=str(decomposition.method),
            condition=float(decomposition.pre_truncation_condition),
            used_svd_fallback=bool(decomposition.used_svd_fallback),
        )

    # --- Unconstrained solution ---
    beta_unc = decomposition.solve(g)

    # ``decomposition.solve`` is a pseudo-inverse: if g has a component outside
    # range(H) the objective is unbounded below and H^+ g is not stationary, so
    # refuse that before either early return. Only truncated H can have one.
    if decomposition.rank < decomposition.width:
        # The two halves of null(H) are known to different accuracies, so they
        # get their own floors; see _null_space_mass.
        structural_mass, spectral_mass = _null_space_mass(decomposition, g)
        spectral_floor = _consistency_floor(decomposition)
        # NEON: for ``H = X'X`` and ``g = X'z``, a dropped direction ``v`` has
        # ``|v'g| <= ||Xv|| ||z||`` (Cauchy-Schwarz) and ``||Xv||^2`` up to the rank cut, so the
        # gradient there can be as large as the cut's square root.
        cut = math.sqrt(_eigensolver_relative_bar(decomposition.width))
        dropped_floor = max(spectral_floor, _NULL_BASIS_ACCURACY_SLACK * cut)
        structural_breach = structural_mass > _STRUCTURAL_CONSISTENCY_FLOOR
        if structural_breach or spectral_mass > dropped_floor:
            kind, mass, floor = (
                ("a structurally aliased column", structural_mass, _STRUCTURAL_CONSISTENCY_FLOOR)
                if structural_breach
                else ("a truncated spectral direction", spectral_mass, dropped_floor)
            )
            raise NullSpaceDescentError(
                "solve_constrained_qp: H is rank-deficient (rank "
                f"{decomposition.rank} of {decomposition.width}) and g has a "
                f"component in null(H) along {kind} ({mass:.3e} of ||g||, "
                f"against a resolution floor of {floor:.3e}), so the "
                "unconstrained objective is unbounded below along that "
                "direction. The unconstrained solve and the active-set loop's "
                "empty-active-set step both form directions inside range(H), "
                "so neither entry path can follow it. Note the constraints may "
                "still bound the problem, in which case a finite optimum "
                "exists that this solver cannot reach: doing so needs a "
                "null-space descent direction, which is a filed follow-up "
                "rather than a capability it has today. Regularize H (for "
                "example add a ridge term) or drop the aliased columns."
            )
        if spectral_mass > spectral_floor:
            # NEON: drop that part of ``g`` with its direction: the rank-truncated problem.
            g = H_sym @ beta_unc

    abs_A = None if _structure is None else _structure.abs_entries
    # No constraints, or none the unconstrained solve breaks: it is the answer.
    if m == 0 or _is_feasible(A, beta_unc, b, tol, abs_A=abs_A):
        unconstrained_stationary, _, _ = _stationarity_certificate(
            H_sym, g, beta_unc, np.empty((0, p)), tol
        )
        return _result(beta_unc, [], 0, converged=unconstrained_stationary)

    structure = _constraint_structure(A) if _structure is None else _structure
    # ``|A|`` is loop-invariant; only the ``|beta|`` matvec is per iteration.
    abs_A = structure.abs_entries

    blocks = structure.blocks
    block_zero_face: dict[tuple[int, ...], bool] = {}
    # Zero meets a row exactly when ``b_i <= 0``. The exact zero face below is a jump, not a
    # step, so it is taken only where zero meets the rows it could break.
    zero_meets = np.ones(blocks.width.size, dtype=bool)
    if not conservative:
        zero_meets[blocks.row_label[(b > 0.0) & (blocks.row_label >= 0)]] = False

    # --- The dual method ---
    def by_dual(columns: NDArray, free: bool = False) -> QPResult | None:
        """Return the dual active-set result certified on ``columns``, or ``None`` on failure.

        When ``free`` is true, appends null directions of ``H`` at a small
        proximal cost so constraints reading them can move (Arnström, Bemporad
        and Axehill 2022, section IV-E), then solves the active working rows as
        equalities without that cost (solution polishing, Stellato et al. 2020,
        section 4) and keeps the polished point if it remains feasible.
        """
        warm = [] if active_set_init is None else list(active_set_init)
        faces = (blocks, block_zero_face, zero_meets)
        root = _inverse_root(decomposition)
        if root is None:
            return None
        whole = np.column_stack([root, _null_directions(decomposition, H_sym)]) if free else root
        found = _dual_active_set(whole, beta_unc, A, b, warm, tol, structure, faces)
        if found is None:
            return None
        beta, active, steps = found
        if free:
            rows, gap = A[active] @ whole, b[active] - A[active] @ beta_unc
            point = beta_unc + whole @ _face_minimum(rows, gap, root.shape[1])
            point = _zero_block_faces(point, structure.scaled_rows[active], b, active, *faces)
            beta = point if _is_feasible(A, point, b, tol, abs_A=abs_A) else beta
        certified, _ = _certifies_kkt_point(
            H_sym[np.ix_(columns, columns)],
            g[columns],
            beta[columns],
            A[:, columns],
            b,
            active,
            tol,
            abs_A[:, columns],
        )
        return _result(beta, active, steps, certified)

    # Rows that outnumber the coefficients they move depend on one another, and many can meet
    # at one point, where the primal loop takes steps of length zero; where ``H`` is short of
    # full rank the loop cannot tell that a face has no better point. The dual method does
    # neither, and needs no start that meets the rows. Coefficients dropped from ``H`` by the
    # rank rule stay at zero unless a constraint row reads them, in which case ``by_dual``
    # lets them move along ``null(H)``.
    many = dual_method and (m > blocks.width.sum() or decomposition.rank < p)
    kept = decomposition.active_columns
    dual = None
    if many and kept.size == decomposition.rank:
        free = kept.size < p and not all(map(decomposition.is_estimable, A))
        dual = by_dual(np.arange(p) if free else kept, free)
        if dual is not None and dual.converged:
            return dual

    # --- Initialize active set ---
    # The working rows stay linearly independent in every solve; a warm set
    # is a hint, so a row dependent on those before it is left out.
    basis = _WorkingBasis(structure.unit_rows)
    active = basis.start([] if active_set_init is None else list(active_set_init))

    # --- Feasible starting point ---
    # A caller's start that meets the rows is used as it is. The repair of the
    # unconstrained optimum may still be infeasible (see _project_feasible), so
    # feasibility is re-tested on the point actually returned, below.
    if beta_start is not None and _is_feasible(A, beta_start, b, tol, abs_A=abs_A):
        beta = np.array(beta_start, dtype=float)
        can_restart_from_zero = False
    else:
        beta = _project_feasible(beta_unc, A, b, tol, structure=structure)
        can_restart_from_zero = bool(np.all(b <= 0.0))
    # The warm rows that do not bind at the start: a working row need not bind (Gill and
    # Wong 2015, section 2), and a step moves these until they do. A row the ratio test adds
    # binds there, and one on a face the loop reaches binds, so their later slack is rounding
    # and they never count. Cold solves have none.
    nonbinding = (
        {active[k] for k in _loose_rows(A, beta, b, active, abs_A, tol)}
        if active and not conservative
        else set()
    )
    # Where a row last replaced a binding row since the last full step. The next such exchange
    # needs a lower objective, past its rounding (_CycleGuard), so the working sets of those
    # exchanges never repeat: two nearly dependent rows could otherwise replace each other
    # at a zero step indefinitely.
    swap_point: NDArray | None = None
    rank_floor = _RANK_CUTOFF_MARGIN * p * _EPS

    # Resolved once: the hot loop must not pay a per-row or per-iteration
    # attribute lookup for a seam that is off in every production call.
    tracing = _trace_run is not None and _trace_run.enabled

    # Route rank-truncated systems to the equilibrated least-squares solve.
    # ``decompose_gram`` equilibrates before deciding rank, so it reports
    # collinearity, not scale: a full-rank H can still give a near-singular
    # KKT system, on which ``np.linalg.solve`` succeeds but can pick a far
    # larger representative on a near-flat face. Widening the gate would change
    # every near-singular fit and is a separate decision.
    kkt_may_be_singular = decomposition.rank < decomposition.width

    zero_face_cache: dict[tuple[int, ...], bool] = {}
    # Saddle solves of a long solve on a large system (_SaddleUpdates).
    updates = None if kkt_may_be_singular else _SaddleUpdates(H_sym, structure.scaled_rows, tol)
    direct_solves = 0
    zero_meets_all = conservative or bool(np.all(b <= 0.0))
    if nonbinding or not zero_meets_all:
        departed.append(True)
    # Whether ``beta`` minimizes on the current face (previous iteration took
    # its full step and kept the active set). The exact next step is then zero
    # (Nocedal and Wright 2006, Algorithm 16.3); in floating point it is the
    # saddle solve's rounding, which an ill-conditioned H can lift above the
    # ``tol`` step gate, so the loop certifies directly instead. Full-rank H
    # only: on a rank-deficient one a face minimum is a flat set.
    at_face_minimum = False
    # Switch factorizations only after the ordinary face solve fails. Bland
    # tie-breaking or EXPAND cannot repair a step off an unchanged working
    # face: no independent row can block its numerical normal component.
    coordinate_face: tuple[int, ...] | None = None
    recovered_face: tuple[int, ...] | None = None
    infeasible_recovered_faces: set[frozenset[int]] = set()
    cycles = _CycleGuard(H_sym, g, A, b, tol, abs_A)

    used = 0
    for it in range(max_iter):
        used = it + 1
        if at_face_minimum and not kkt_may_be_singular:
            # Read before the next saddle solve, whose step a pass discards.
            # A negative multiplier releases its row (Nocedal and Wright 2006,
            # Algorithm 16.3): re-solving the same face repeats the same step.
            # Only a full step that passed ``_is_feasible`` sets the flag.
            at_face_minimum = False
            certified, release = _certifies_kkt_point(
                H_sym,
                g,
                beta,
                A,
                b,
                active,
                tol,
                abs_A,
                feasible=True,
                least_index=cycles.least_index,
            )
            if certified:
                return _result(beta, active, used, converged=True)
            if release is not None:
                active.pop(release)
                basis.delete(release)
                cycles.note(active, beta, basis)
                continue
            coordinate_face = tuple(active)
        at_face_minimum = False
        face_candidate = None
        # --- Equality-constrained subproblem on active set ---
        if len(active) == 0:
            # No active constraints — unconstrained step.  beta_unc is the same
            # quantity, already computed above the loop.
            step = beta_unc - beta
        else:
            # Equality rows express geometry, not objective units. Normalize
            # before the saddle solve so equivalent constraint scaling does
            # not manufacture a primal residual on an active boundary.
            A_eq = structure.scaled_rows[active]  # (|active|, p)
            row_max = structure.row_max[active]
            b_eq = b[active] / np.where(row_max > 0.0, row_max, 1.0)  # (|active|,)

            n_eq = len(active)
            zero_face = False
            if n_eq >= p and zero_meets_all and np.all(b[active] == 0.0):
                # A full-column-rank homogeneous active face is exactly {0}.
                # Construct that point rather than a cancellation residue from
                # beta + step. Check the original bounds: normalization must
                # not erase a nonzero affine right-hand side into this branch.
                key = tuple(active)
                if key not in zero_face_cache:
                    zero_face_cache[key] = decompose_factor(A_eq).rank == p
                zero_face = zero_face_cache[key]
            if not zero_face:
                beta = _zero_block_faces(beta, A_eq, b, active, blocks, block_zero_face, zero_meets)
            if zero_face:
                beta = np.zeros_like(beta)
                step = np.zeros_like(beta)
            else:
                # Solve KKT system:
                # [H    -A_eq^T] [step  ] = [g - H @ beta]
                # [A_eq  0     ] [lambda] = [b_eq - A_eq @ beta]
                rhs = np.zeros(p + n_eq)
                rhs[:p] = g - H_sym @ beta
                rhs[p:] = b_eq - A_eq @ beta

                step = None
                if (
                    coordinate_face is not None
                    and coordinate_face == tuple(active)
                    and coordinate_face != recovered_face
                ):
                    recovered_face = coordinate_face
                    face_candidate = _coordinate_face_minimum(H_sym, g, A_eq, b_eq)
                    if face_candidate is not None:
                        face_candidate = _zero_block_faces(
                            face_candidate, A_eq, b, active, blocks, block_zero_face, zero_meets
                        )
                        step = face_candidate - beta
                if (
                    step is None
                    and updates is not None
                    and p + n_eq >= _UPDATE_MIN_SIZE
                    and direct_solves >= _UPDATE_AFTER
                ):
                    # A long solve on a large system: reuse one factorization.
                    step = updates.step(active, rhs)
                if step is None:
                    KKT = np.zeros((p + n_eq, p + n_eq))
                    KKT[:p, :p] = H_sym
                    KKT[:p, p:] = -A_eq.T
                    KKT[p:, :p] = A_eq
                    if kkt_may_be_singular:
                        # A truncated H can leave a constraint-tangent null
                        # direction on which np.linalg.solve succeeds and drifts,
                        # so take the minimum-norm solution directly.
                        sol = _solve_saddle_least_squares(KKT, rhs)
                    else:
                        direct_solves += 1
                        try:
                            sol = _solve_saddle_direct(KKT, rhs)
                        except np.linalg.LinAlgError:
                            # Singular KKT: the same equilibrated least-squares
                            # solve as the branch above.
                            sol = _solve_saddle_least_squares(KKT, rhs)
                    step = sol[:p]

        # --- Check step feasibility ---
        # Judge movement per coordinate, relative to ``max(1, |beta_i|)``: an
        # absolute threshold is not scale-invariant, and at an active-boundary
        # KKT point cancellation in ``g - H @ beta`` leaves O(eps |beta|) steps.
        relative_step = step / np.maximum(1.0, np.abs(beta))
        # ``np.linalg.norm``'s own formula for a vector, without its dispatch.
        small_step = math.sqrt(relative_step.dot(relative_step)) < tol
        if small_step:
            if face_candidate is not None and _is_feasible(A, face_candidate, b, tol, abs_A=abs_A):
                beta = face_candidate
            objective = _objective_actions(H_sym, beta, g)
            stationary, drop_idx, multipliers = _stationarity_certificate(
                H_sym, g, beta, A[active], tol, objective, cycles.keys(active)
            )
            if drop_idx is not None:
                active.pop(drop_idx)
                basis.delete(drop_idx)
                cycles.note(active, beta, basis)
                continue
            feasible = _is_feasible(A, beta, b, tol, abs_A=abs_A)
            if not feasible:
                if active and not kkt_may_be_singular and coordinate_face != tuple(active):
                    coordinate_face = tuple(active)
                    continue
                beta = _project_feasible(beta, A, b, tol, structure=structure)
                feasible = _is_feasible(A, beta, b, tol, abs_A=abs_A)
                # A repair is a new candidate: recheck its full dual and
                # stationarity certificate before assigning convergence.
                objective = _objective_actions(H_sym, beta, g)
                stationary, drop_idx, multipliers = _stationarity_certificate(
                    H_sym, g, beta, A[active], tol, objective, cycles.keys(active)
                )
                if drop_idx is not None:
                    active.pop(drop_idx)
                    basis.delete(drop_idx)
                    cycles.note(active, beta, basis)
                    continue
            complementary = _complementarity_certificate(
                H_sym, g, beta, A[active], b[active], multipliers, tol, objective
            )
            if feasible and stationary and complementary:
                return _result(beta, active, used, converged=True)
            if feasible and face_candidate is not None:
                # A recovered face may still need ordinary saddle refinement.
                # Projection can also change the start: re-solve from it next
                # so an inactive row can block, even if the old step was 0.
                continue
            if not feasible or not np.any(step != 0.0):
                break
            # A small but uncertified direction can still encounter a
            # blocking row; coefficient units cannot complete a dual solve.

        # --- Step ratio: find blocking constraint ---
        # Both tests use the per-row scale of the convergence test, so a row
        # ``_is_feasible`` accepts is never treated as violated.
        beta_new = beta + step if face_candidate is None else face_candidate
        # A working row that does not bind puts ``beta`` off the face, so the step to the
        # face's minimum need not descend all the way; taking it is the warm start. Where it
        # would carry ``beta`` so far past the minimum along it that the way back cannot hold
        # ``tol`` (_beyond_return), it stops at that minimum instead, where the rows that do
        # not bind leave the working set (Gill and Wong 2015, section 3, the step
        # min(alpha*, alpha_F), and Result 3.2).
        off_face = not nonbinding.isdisjoint(active)
        alpha_line = _line_minimum(cycles, beta, step) if off_face else 1.0
        if alpha_line < 1.0 and not _beyond_return(beta, step, alpha_line, tol):
            alpha_line = 1.0
        if alpha_line < 1.0:
            beta_new = beta + alpha_line * step

        if alpha_line < 1.0 and _is_feasible(A, beta_new, b, tol, abs_A=abs_A):
            beta = beta_new
            _release_nonbinding(A, beta, b, active, abs_A, tol, nonbinding, basis, cycles)
        elif _is_feasible(A, beta_new, b, tol, abs_A=abs_A):
            # Full step is feasible
            beta = beta_new
            at_face_minimum = True
            nonbinding.clear()
            swap_point = None
        else:
            # Find blocking constraint (first to be violated along step)
            alpha_min = alpha_line
            blocking = -1

            actions = _constraint_actions(A, beta, b, abs_A, step)
            products, _, bounds, raw_step, _ = actions
            # Same scale ``_is_feasible`` uses, which is what makes "does this
            # step move the row" agree with "is this row satisfied".
            scaled_step = _scaled_constraint_step(*actions)
            # Gate on the scaled derivative, as _is_feasible does; take the
            # ratio from the raw pair, which rounds once.
            gated = scaled_step < -tol
            gated[active] = False
            candidates = np.flatnonzero(gated)
            alphas = (products[candidates] - bounds[candidates]) / -raw_step[candidates]
            ahead = alphas < alpha_min
            candidates, alphas = candidates[ahead], alphas[ahead]
            # The least step among rows that raise the working rank, ties to the lowest
            # index: rows are tested in that order until one does.
            skipped = []
            for k in np.lexsort((candidates, alphas)):
                if basis.raises_rank(int(candidates[k])):
                    alpha_min = float(alphas[k])
                    blocking = int(candidates[k])
                    break
                skipped.append(k)
            # A skipped row the step breaks, in ``_is_feasible``'s band, blocks. It moves either
            # through a working row that does not bind (a warm set's rows need not), which it
            # replaces (Gill and Wong, Math. Prog. Comp. 7, 2015, section 3, Result 3.5), or
            # because ``_raises_rank`` calls dependent a row nearly parallel to binding rows,
            # which in exact arithmetic is independent. qpOASES decides dependence at a
            # tolerance and then exchanges a working row (Ferreau et al., Math. Prog. Comp. 6,
            # 2014, section 2.2, step 6(b), and section 3.9), and so does the loop, while the
            # objective has fallen since its last such exchange; failing an exchange, the row
            # is added where ``matrix_rank``'s rule counts it independent. Removing a non-
            # binding row bounds those exchanges, the falling objective bounds the others, and
            # an added row raises the rank. A skipped row the step leaves within the band moved
            # only by rounding, and one an inaccurate face step breaks is first given the
            # face's recovered step, as a step with no independent blocker is below.
            exchanged = None
            if skipped and not conservative:
                rows = candidates[skipped]
                reached = beta + alpha_min * step
                band = -tol - _roundoff_tolerance(p)
                slack = _feasibility_slack(A[rows], reached, b[rows], abs_A=abs_A[rows])
                # A row already broken at ``beta`` (an infeasible iterate) is not this step's
                # blocker: its ratio is negative, and the step would run backwards.
                held = _feasibility_slack(A[rows], beta, b[rows], abs_A=abs_A[rows]) >= band
                broken = (slack < band) & held
                if np.any(broken):
                    departed.append(True)
                if np.any(broken) and not kkt_may_be_singular and coordinate_face != tuple(active):
                    coordinate_face = tuple(active)
                    continue
                if np.any(broken):
                    k = skipped[int(np.argmax(broken))]
                    row = int(candidates[k])
                    loose = _still_nonbinding(A, beta, b, active, abs_A, tol, nonbinding)
                    exchanged = basis.exchange(row, loose) if loose.size else None
                    meets = beta + float(alphas[k]) * step
                    if exchanged is None and (
                        swap_point is None or cycles.descended(swap_point, meets)
                    ):
                        exchanged = basis.exchange(row, np.arange(len(active)))
                        if exchanged is not None:
                            swap_point = meets
                    if exchanged is None and basis.rank_counts(row, rank_floor):
                        # No row may leave for it, yet the step breaks it. A binding working
                        # row has ``a_w @ step = 0``, so ``a @ step < 0`` puts it outside their
                        # span (Nocedal and Wright 2006, section 16.5), and it is added as a
                        # blocking row is, once ``matrix_rank`` counts it independent
                        # (_WorkingBasis.rank_counts). ``_raises_rank`` is a preference for
                        # well-separated rows, which an exchange keeps where one exists.
                        alpha_min = float(alphas[k])
                        blocking = row
                    if exchanged is not None:
                        alpha_min = float(alphas[k])
                        blocking = int(candidates[k])

            if tracing:
                # After selection, before `active` is mutated, so the recorded
                # working rows are the set the decision was actually made
                # against.  Off by default, so this costs one bool test.
                _emit_blocking_decision(
                    _trace_run,
                    iteration=it,
                    A=A,
                    b=b,
                    beta=beta,
                    beta_new=beta_new,
                    step=step,
                    tol=tol,
                    products=products,
                    raw_step=raw_step,
                    working_rows=tuple(active),
                    blocking=blocking,
                    alpha_min=alpha_min,
                )

            if blocking >= 0:
                beta = beta + alpha_min * step
                if exchanged is not None:
                    active.pop(exchanged)
                    basis.delete(exchanged)
                active.append(blocking)
                basis.insert(blocking)
                nonbinding.discard(blocking)
                cycles.note(active, beta, basis)
            else:
                if active and not kkt_may_be_singular and coordinate_face != tuple(active):
                    coordinate_face = tuple(active)
                    continue
                if off_face:
                    # The face is reached only through working rows that do not bind, and
                    # no row resolves the way there: they leave, as at the minimum along
                    # the step, and the binding rows' face is solved from ``beta``.
                    _release_nonbinding(A, beta, b, active, abs_A, tol, nonbinding, basis, cycles)
                    continue
                # Give an infeasible recovered face its first release. Tied
                # rows can immediately re-block in a different order, returning
                # to the same equality subproblem even after visiting other faces.
                if (
                    can_restart_from_zero
                    and used < max_iter
                    and recovered_face == tuple(active)
                    and not _is_feasible(A, beta, b, tol, abs_A=abs_A)
                ):
                    face = frozenset(active)
                    if face_candidate is None or face in infeasible_recovered_faces:
                        break
                    infeasible_recovered_faces.add(face)
                # No row resolves the step, yet it breaks one: once the face's recovery has
                # run, the step is below every row's resolution, so ``beta`` is the face's
                # minimum to working accuracy and the step test cannot see it (Gill and Wong,
                # UCSD CCoM 14-03, 2014, Definition 2.1, read on the reduced gradient). Read
                # the multipliers there, as Algorithm 16.3 does at a zero step.
                if active:
                    _, release, _ = _stationarity_certificate(
                        H_sym, g, beta, A[active], tol, keys=cycles.keys(active)
                    )
                    if release is not None:
                        active.pop(release)
                        basis.delete(release)
                        cycles.note(active, beta, basis)
                        continue
                # The full step breaks a row no blocking candidate could hold, so
                # it cannot certify: the next iteration solves the face again.
                beta = beta_new

    # The projection or its repair failed. A feasible phase-one point makes
    # the remaining iterations usable. A supplied start prevents recursion.
    if used < max_iter and can_restart_from_zero and not _is_feasible(A, beta, b, tol, abs_A=abs_A):
        retry = _solve_qp(
            H_sym,
            g,
            A,
            b,
            None,
            max_iter - used,
            tol,
            np.zeros_like(beta),
            _trace_run,
            structure,
            decomposition,
            conservative=conservative,
            departed=departed,
            dual_method=dual_method,
        )
        return replace(retry, n_iter=used + retry.n_iter)
    # A point that leaves its rows is no use to a fit; the dual method's meets them. Where zero
    # breaks a row the loop had to find a start that meets it, and may have ended without one.
    rescue = many or (dual_method and bool(np.any(b > 0.0)))
    if rescue and dual is None and not _is_feasible(A, beta, b, tol, abs_A=abs_A):
        dual = by_dual(np.arange(p))
    # Neither point is certified; if both are feasible, keep the one with the lower objective.
    if dual is not None and not (
        _is_feasible(A, beta, b, tol, abs_A=abs_A) and cycles.descended(dual.beta, beta)
    ):
        return replace(dual, n_iter=used + dual.n_iter, _budget_hits=int(used == max_iter))
    result = _result(beta, active, used, converged=False)
    result._budget_hits = int(used == max_iter)
    return result
