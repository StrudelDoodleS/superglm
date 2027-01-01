"""Versioned numerical-rank policy and retained-subspace operations."""

from __future__ import annotations

import contextvars
import hashlib
import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import partial
from typing import Any, Literal, NamedTuple

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._roundoff import EPS as _EPS
from superglm._roundoff import SMALLEST_SUBNORMAL as _ETA
from superglm._roundoff import UNIT_ROUNDOFF as _U
from superglm._roundoff import gamma_up as _gamma_up


@dataclass(frozen=True)
class RankPolicy:
    """Numerical-rank thresholds, and the version of the rule that applied them.

    ``version`` does not track the threshold VALUES.  Those are constants of
    the floating-point format, pinned in ``test_rank_policy.py``, and they have
    not moved.  It tracks the RULE, because identical thresholds do not imply
    an identical answer: the rank cutoff fixes how many directions are
    retained, and leaves open which columns represent them and whether a
    representative basis is recovered at all.

    That is the one thing a stored ``RankDecomposition`` or ``RankInfo`` cannot
    re-derive for itself, so it is the one thing the version has to carry.

    **Bump contract.**  Bump when the deficient path can return a different
    ``active_columns`` for the same input under the same thresholds.  A newly
    recorded field, a new report, or a change outside this module is NOT a
    bump: the version is a claim about the selection rule, and it can only
    honestly cover what this module decides.  Note that several
    selection-deciding constants live outside this object as module literals,
    so a bump is a claim about the rule as a whole, not about the fields here.
    **Version 3 is exactly that case, so read "have not moved" narrowly.**
    ``gram_rcond`` is still ``eps`` and still pins the normal-equation
    boundary against ``factor_rcond``, but the cutoff the Gram route APPLIES
    is now that field floored at :func:`_eigensolver_relative_bar` -- a module
    literal, not a field -- so the effective threshold moved by a factor of
    the matrix order while every value in this object stayed put.  A reader
    who takes the field for the cut will be wrong by that factor.

    The version reaches a recorded fit through
    ``training_telemetry()["rank_policy"]["version"]``.
    """

    version: int
    factor_rcond: float
    gram_rcond: float
    certification_band: float
    warning_condition: float
    severe_condition: float


# ``gamma_6`` (Higham 2002, section 3.1), the quotient's one rounding taken outward.
_GAMMA_6 = _gamma_up(6)
SHARED_RANK_POLICY = RankPolicy(
    # Version 2 -- the deficient path answers differently under version 1's
    # thresholds, in two independent ways.
    #
    # Choosing representatives by walking every prefix was replaced by reading
    # the choice off the null basis.  Where the walk could fill its set the two
    # agree exactly -- over 958 deficient blocks there was NOT ONE where both
    # returned a set and the sets differed -- but the walk tests each prefix
    # against the WHOLE matrix's cutoff, so on a small prefix it can mis-reject
    # a column, run out of candidates and return nothing.  That happened on 126
    # of those 958.  Reading the selection from the null basis makes a
    # representative candidate available where the walk left `gram_eigh`, but
    # the candidate is retained only when its principal condition stays below
    # `severe_condition` AND its smallest eigenvalue numerically clears the
    # same full-matrix cutoff that certified the rank.  The walk fails at the
    # numerical boundary, so most of those candidates deliberately remain
    # spectral.  Safe candidates still recover a coefficient representation,
    # so this is not only a cost difference.
    #
    # Which blocks those are is NOT reproducible across machines: the walk only
    # fails when a prefix eigenvalue lands near `eps * ||A||`, which is below
    # what a symmetric eigensolver resolves.  The rate is stable, the identity
    # of the blocks is not -- see the test of the same name for the measurement
    # and for how that constrains what can be asserted.
    #
    # `_conditioned_representatives` then changed which columns are chosen when
    # index order costs more conditioning than a rank-revealing choice may.  On
    # the three-column near alias it selects [0, 2] where the walk selected
    # [0, 1].
    #
    # Skipping the eager Gram subspace at certification sites is inside this
    # version and contributes no reason for it: that path returns the same
    # decomposition or none, and was accepted on byte-identical fitted output.
    #
    # Version 3 -- the Gram cutoff is floored at the eigensolver's own error
    # bar, so the rank it reports stops being a function of round-off's SIGN.
    # `_eigensolver_relative_bar` carries the derivation and the measurement;
    # what belongs HERE is why it is a version and not a patch.  It moves the
    # cutoff from `eps * max|w|` to `n * eps * max|w|`, which is a factor of
    # `n`, so a direction whose eigenvalue lands in that band is now dropped
    # where it was retained.  That changes `rank`, and hence `active_columns`,
    # for the same input under the same `gram_rcond` -- the bump contract
    # above, exactly.  `factor_rcond` and `gram_rcond` are untouched: the
    # normal-equation boundary they pin is still `lambda = sigma^2`, and the
    # floor binds only where that boundary asks for a decision the arithmetic
    # cannot supply.  See issue #356.
    # Version 4. Safe factor norms preserve columns previously erased by
    # underflow or overflow. Signed row-magnitude scaling preserves modes
    # previously lost beside epsilon-amplified zero-diagonal blocks. Both can
    # change rank or representatives for identical input without changing the
    # threshold fields, so stored decompositions must distinguish this rule.
    # Version 5. Where a caller bounds how far forming a matrix moved it and
    # can read the rows it was formed from (``decompose_symmetric_deflated``),
    # the rank is that of the exact matrix: a direction within the bound of
    # the cut is decided by its block evaluated from the rows, so an alias the
    # formation lifted over the cut is dropped and a near-null direction it
    # pushed under is kept. The thresholds are unchanged; ``rank`` and
    # ``active_columns`` change for the same model and data. A caller that
    # supplies no bound, such as every scalar ``SuperGLM`` fit, decides as under
    # version 4 and records version 5. A stored decomposition keeps the version
    # that decided it; nothing compares it with this one on load.
    version=5,
    factor_rcond=float(np.sqrt(_EPS)),
    gram_rcond=float(_EPS),
    certification_band=32.0,
    warning_condition=float(1.0 / np.sqrt(_EPS)),
    severe_condition=float(1.0 / _EPS),
)


def _eigensolver_relative_bar(order: int) -> float:
    """``p(n) eps`` -- the relative accuracy a symmetric eigensolver delivers.

    The *LAPACK Users' Guide*, 3rd ed. (SIAM 1999), sec. 4.7, bounds the
    computed eigenvalues of a symmetric ``A`` by ``|w_i - w_i_exact| <= p(n)
    eps ||A||_2`` with ``p(n)`` "a modestly growing function of n", and states
    in the same section that "large eigenvalues ... are computed to high
    relative accuracy and small ones may not be". The bound is *absolute* and
    scaled by ``||A||_2``, so nothing below it is a property of the matrix.
    We take ``p(n) = max(n, 1)`` (matching ``numpy.linalg.matrix_rank``, MATLAB's
    ``rank``, *Numerical Recipes*, 3rd ed., p. 795, SuiteSparseQR's
    ``20 (m + n) eps * max_j ||A(:,j)||_2`` in Foster & Davis, *ACM TOMS*
    40(1) Art. 7, 2013, LAPACK ``?PSTRF``'s ``n u max_k A(k,k)``, and
    ``screening/_structured.py``'s ``_penalty_root``).

    The two rcond fields pin one statistical boundary in two coordinate
    systems (``factor_rcond = sqrt(eps)`` on singular values corresponds to
    ``gram_rcond = eps`` on eigenvalues since ``lambda = sigma^2``), but the
    eigensolver noise floor scales as ``p(n) eps`` times the top magnitude in
    the current coordinates: on a factor ``sqrt(eps) sigma_max`` sits well
    above ``p(n) eps sigma_max``, whereas on a Gram ``eps lambda_max`` sits
    below ``p(n) eps lambda_max`` (the classical normal-equations precision
    loss ``kappa_2(A'A) = kappa_2(A)^2``; Golub & Van Loan, *Matrix
    Computations*, 4th ed., ch. 5).

    Beneath the floor, an eigenvalue's sign is round-off (Goulart, Nakatsukasa
    & Rontsis, arXiv:1908.01606). Cutting at ``p(n) eps ||A||_2`` makes the
    rank decision sign-independent: both signs drop inside the bar, and the
    PSD projection ``max(w, 0)`` (Higham, *Linear Algebra Appl.* 103:103-118,
    1988; Goulart et al., Lemma 2.1) applies only to genuinely resolved
    negative eigenvalues. Dropping inside the bar for Hessians (avoiding
    ``1 / w`` noise in covariances) and retaining ``|w|`` inside the same bar
    for penalties (``screening/_structured._penalty_root``, avoiding free
    filter factors) are both conservative, sign-independent readings of the
    same resolution floor ``n eps ||A||_2``.

    ``certification_band * gram_rcond = 32 eps`` equals this bar at order 32;
    this function tracks the actual matrix order. It does not bound the
    pseudo-inverse norm of a genuinely ill-conditioned direction sitting above
    the bar — callers requiring certification of the retained subspace consult
    :func:`needs_factor_certification`.
    """
    return float(max(order, 1)) * _EPS


# Largest entry magnitude for which ``M + M.T`` provably cannot overflow: the
# sum is bounded entrywise by twice this.  See ``_symmetric_part``.
_HALF_MAX = float(np.finfo(float).max) / 2.0
# This rounds down to 2**-1024, whose reciprocal still overflows. Include the
# endpoint when deciding whether to defer inverse coordinate scales.
_MIN_RECIPROCAL_SCALE = 1.0 / float(np.finfo(float).max)


def _symmetric_part(values: NDArray) -> NDArray:
    """Average binary64 transposed pairs without overflow or premature halving.

    Add before halving when both magnitudes are at most half the finite
    maximum. This preserves subnormal pairs, including an exactly symmetric
    least-subnormal diagonal. Larger pairs need the split form to keep their
    average finite. Choose per pair: a large entry elsewhere in the matrix
    must not force premature rounding of the small entries.

    The large operand halves exactly. Halving the other operand can round
    only near underflow, too far below the large operand to affect the sum.
    Non-finite values retain the usual addition semantics.
    """
    magnitude = np.abs(values)
    if float(magnitude.max(initial=0.0)) <= _HALF_MAX:
        return 0.5 * (values + values.T)
    small = (magnitude <= _HALF_MAX) & (magnitude.T <= _HALF_MAX)
    result = np.empty_like(values)
    result[small] = 0.5 * (values[small] + values.T[small])
    large = ~small
    result[large] = 0.5 * values[large] + 0.5 * values.T[large]
    return result


def _safe_column_norms(matrix: NDArray) -> NDArray:
    """Return finite column 2-norms without squaring the input magnitudes."""
    maximum = np.max(np.abs(matrix), axis=0, initial=0.0)
    scaled = np.zeros_like(matrix)
    np.divide(matrix, maximum, out=scaled, where=maximum[None, :] > 0.0)
    squared_norm = np.einsum("ij,ij->j", scaled, scaled, optimize=True)
    with np.errstate(over="ignore"):
        norms = maximum * np.sqrt(squared_norm)
    if np.any(~np.isfinite(norms)):
        raise ValueError("factor column norm is not representable")
    return norms


def diagonal_of_product(left: NDArray, right: NDArray) -> NDArray:
    """Return ``diag(left @ right)`` with an O(p²) contraction.

    Uses p² multiplications for square p-by-p matrices without forming the p-by-p product.
    """
    return np.einsum("ij,ji->i", left, right)


# Above 1e-5 (``solve_rounding``) the three decimal places ``summary()`` prints for EDF are at
# risk, so EDF is read through the penalty (below 1) or from the row factors.
_EDF_ROUNDING = 1e-5


class Influence(NamedTuple):
    """Per-coefficient EDF, optional ``edf1``, slope total and its rounding error for one fit.

    ``edf`` is ``diag(F)`` for ``F = (D + S)^+ D`` (or ``Z M Z'`` on an active constraint face
    ``Z``). ``edf1`` is Wood's alternative EDF ``diag(2F - F^2)`` (Wood 2013, sec. 2.4) when
    recorded (unpenalised fits, through-the-penalty reads and row-factor reads), or ``None`` when
    read from the formed matrices alone so inference forms it later. ``total`` is the slopes'
    total EDF stored as its own float rather than ``sum(edf)``, so rounding in per-coefficient
    shares cannot miss a whole number on unpenalised or row-factor paths and make an infinite
    AICc finite. ``rounding`` is the estimated rounding error in ``total`` (``0.0`` when no
    quadratic penalty acts or no retained direction mixes data and penalty).
    """

    edf: NDArray
    edf1: NDArray | None
    total: float
    rounding: float


def _growth(rank: int, n: int) -> float:
    """Return the worst-case rounding growth ``n + 2 * rank`` of an inverse from ``n`` rows.

    Counts roundings that can pile up in one direction: ``n`` in the sums over rows, ``rank`` in
    the elimination and ``rank`` in inverting its factor (Higham 2002, *Accuracy and Stability
    of Numerical Algorithms*, 2nd ed., secs. 3.1, 10.1 and 14.2).
    """
    return 2.0 * rank + n


def solve_rounding(inflation: float, rank: int, n: int) -> float:
    """Return the estimated rounding error in an EDF total formed from ``n`` data rows.

    ``inflation`` is the sum of variance inflation factors ``H^+_jj H_jj`` (or
    ``(H^+ S H^+)_jj H_jj`` when reading through a quadratic penalty ``S``). Returns
    ``(n + 2 * rank) * eps * (1 + inflation)``, where ``1`` covers the rounding of summing the
    total itself. Shared by :meth:`RankDecomposition.rounding` and block-solved fits.
    """
    return _growth(rank, n) * _EPS * (1.0 + inflation)


def influence_diagonals(
    decomposition: RankDecomposition,
    inverse: NDArray,
    data_gram: NDArray,
    penalty: NDArray,
    n: int,
    data_rows: Callable[[], NDArray] | None = None,
    root: Callable[[], NDArray] | None = None,
    *,
    sharp: bool = False,
) -> Influence:
    """Return EDF, optional ``edf1``, slope total and rounding error for ``F = (D + S)^+ D``.

    ``D`` is the centred data Gram (``data_gram``), ``S`` the quadratic penalty (``penalty``),
    ``n`` the number of data rows, and ``decomposition`` and ``inverse`` belong to ``H = D + S``
    in the same coordinates. Unpenalised fits return ``solved_shares()`` for both diagonals,
    ``float(decomposition.rank)`` and ``0.0`` rounding.

    Penalised fits try up to three readings:

    1. Formed matrices: reads each entry from the smaller diagonal of ``D`` and ``S`` in O(p²),
       leaving ``edf1`` as ``None`` and ``formed = decomposition.rounding(diag(H^+), n)``.
    2. Through the penalty (:func:`_influence_through_penalty`): runs when ``root`` is given,
       ``sharp`` is ``False``, no copies are solved together (``shares`` is the solved block's
       identity) and ``_EDF_ROUNDING < formed < 1``. At 1 or above, the matrices do not resolve
       ``H`` and the fit skips straight to its rows.
    3. Row factors: runs when ``data_rows`` (``R'R = D``) and ``root`` (``P'P = S``) are given
       and ``sharp`` is ``True`` or :func:`edf_needs_rows` triggers — via
       :func:`_influence_from_rows` for one solved block or :func:`influence_on_basis` in
       equilibrated coordinates for copies solved together.
    """
    shares = decomposition.solved_shares()
    if not np.any(penalty):
        return Influence(shares, shares.copy(), float(decomposition.rank), 0.0)
    edf = diagonal_of_product(inverse, data_gram)
    light = np.diag(penalty) <= np.diag(data_gram)
    edf[light] = (shares - diagonal_of_product(inverse, penalty))[light]
    formed = decomposition.rounding(np.diag(inverse), n)
    found = Influence(edf, None, float(np.sum(edf)), formed)
    solved = shares == 1.0
    together = np.count_nonzero(solved) != decomposition.rank
    if root is not None and not together and not sharp and 1.0 > formed > _EDF_ROUNDING:
        found = _influence_through_penalty(decomposition, root(), shares, n, formed)
    if data_rows is None or root is None or not (sharp or edf_needs_rows(found)):
        return found
    if together:
        basis, scale = decomposition.equilibrated_basis(), decomposition.column_scale
        unit, scale = (scale > 0.0).astype(float), np.where(scale > 0.0, scale, 1.0)
        rows = data_rows() / scale
        return influence_on_basis(rows @ basis, root() / scale, basis, unit, n, rows)
    free = solved & ~np.any(penalty, axis=0)
    return _influence_from_rows(data_rows(), root(), free, solved & ~free, decomposition.growth(n))


def edf_needs_rows(found: Influence) -> bool:
    """Return whether ``found.rounding`` exceeds ``_EDF_ROUNDING`` on a finite slope total.

    Triggers above the third decimal ``summary()`` prints regardless of row count; returns
    ``False`` when ``found.total`` is not finite so the caller rescales instead of reading rows.
    """
    return bool(np.isfinite(found.total) and found.rounding > _EDF_ROUNDING)


def _influence_through_penalty(
    decomposition: RankDecomposition,
    root: NDArray,
    whole: NDArray,
    n: int,
    formed: float,
    scale: NDArray | None = None,
    lift: sp.csr_array | None = None,
) -> Influence:
    """Return :class:`Influence` built from ``M = H^+ P'`` alone, with ``root = P`` (``P'P = S``).

    On the solved block, ``F = I - M P``, ``2F - F^2 = I - M (P M) P`` and ``H^+ S H^+ = M M'``.
    Solving ``H M = P'`` rather than multiplying ``H^+`` by ``S`` avoids cancellation where a
    coupled quadratic penalty spares a direction and keeps ``diag(M M')`` non-negative; columns
    no penalty reaches count 1. ``formed`` is the size of ``|H^+ dH|`` from the first reading,
    so first-order error holds up to ``1 / (1 - formed)`` (Higham 2002, Theorem 7.2; caller
    requires ``formed < 1``). ``whole`` is the solved block's identity diagonal in full
    coordinates, ``lift`` is the sparse face basis ``Z`` (``None`` off a face), and ``scale``
    is the column scale passed to :meth:`RankDecomposition.rounding`.
    """
    solved = decomposition.solve(root.T)
    inner = root @ solved
    rounding = decomposition.rounding(np.sum(solved * solved, axis=1), n, scale) / (1.0 - formed)
    left, right = (solved, root.T) if lift is None else (lift @ solved, lift @ root.T)
    edf = whole - np.sum(left * right, axis=1)
    edf1 = whole - np.sum((left @ inner) * right, axis=1)
    return Influence(edf, edf1, float(np.sum(edf)), rounding)


def _influence_from_rows(
    rows: NDArray, root: NDArray, free: NDArray, penalised: NDArray, growth: float
) -> Influence:
    """Return ``diag(F)``, ``diag(2F - F^2)``, ``tr(F)`` and its rounding from the row factors.

    ``free`` and ``penalised`` partition one solved block; left-out columns stay 0. An R-only
    QR puts ``free`` first so those columns score 1 and project out of the rest, leaving
    residual rows ``R``. Factoring ``[R; root[:, penalised]]`` by QR gives ``Q`` and ``T``,
    with ``F_pen = T^-1 Q_data' R`` (Wood 2011; Pya and Wood 2015, Appendix 2; Fasiolo et al.
    2020, supplement B). ``growth`` is ``RankDecomposition.growth(n)``; the rounding factor is
    built from ``H^+ P'`` of these QR factors (both free and penalised columns) and passed to
    :func:`_shared_total`.
    """
    first = int(np.count_nonzero(free))
    order = np.r_[np.flatnonzero(free), np.flatnonzero(penalised)]
    whole = np.linalg.qr(rows[:, order], mode="r")
    rest = whole[first:, first:]
    orthogonal, triangle = np.linalg.qr(np.vstack((rest, root[:, penalised])))
    influence = scipy.linalg.solve_triangular(triangle, orthogonal[: rest.shape[0]].T @ rest)
    # Entries of H^+ P' from the QR factors, so row squared norms give diag(H^+ S H^+) without
    # forming H^+.
    lost = scipy.linalg.solve_triangular(triangle, orthogonal[rest.shape[0] :].T)
    coupled = scipy.linalg.solve_triangular(whole[:first, :first], whole[:first, first:] @ lost)
    lost = np.vstack((-coupled, lost))
    scale = np.sum(whole * whole, axis=0) + np.sum(root[:, order] ** 2, axis=0)
    rounding = growth**2 * _EPS * (1.0 + float(np.sum(scale[:, None] * lost * lost)))
    edf, edf1 = free.astype(float), free.astype(float)
    edf[penalised] = np.diag(influence)
    edf1[penalised] = 2.0 * np.diag(influence) - diagonal_of_square(influence)
    return Influence(edf, edf1, *_shared_total(orthogonal, rest.shape[0], rounding, first))


def influence_on_face(
    decomposition: RankDecomposition,
    data_gram: NDArray,
    penalty: NDArray,
    face: NDArray,
    n: int,
    rows: Callable[[], NDArray],
    root: Callable[[], NDArray],
    scale: NDArray,
    *,
    sharp: bool = False,
) -> Influence:
    """Return EDF, optional ``edf1``, slope total and rounding error on an active constraint face.

    ``face`` is an orthonormal basis ``Z`` of the coefficients binding shape rules leave free.
    ``decomposition``, ``data_gram`` and ``penalty`` belong to ``Z'(D + S)Z``, ``Z'DZ`` and
    ``Z'SZ`` in face coordinates, ``n`` is the number of data rows, ``rows()`` gives ``R_Z``
    with ``R_Z' R_Z = Z' D Z``, ``root()`` gives the full-coordinate quadratic penalty root ``P``
    (``P'P = S``), and ``scale`` is ``sqrt(diag(H))`` in full coordinates.

    Zero-scale face columns count 0; only positive-scale columns ``Z_s`` enter the solve.
    Deficient faces (``rank < count(column_scale > 0)``) go straight to
    :func:`influence_on_basis`. Full-rank unpenalised faces return ``diag(Z_s Z_s')`` for both
    diagonals, ``float(decomposition.rank)`` and ``0.0`` rounding without inverting.

    Penalised full-rank faces go straight to :func:`influence_on_basis` when ``sharp`` is
    ``True`` or a row factor decided the face's rank (``method == "qr_svd"``), since the formed
    matrices did not. Otherwise sparse ``Z`` lifts the formed face matrices (reading each entry from the
    smaller projected diagonal of ``Z'DZ`` and ``Z'SZ``, leaving ``edf1`` as ``None``), with
    first-pass rounding measured against ``|Z|' scale``. If that rounding sits in
    ``(_EDF_ROUNDING, 1)``, :func:`_influence_through_penalty` re-reads via ``P Z``; if
    :func:`edf_needs_rows` still triggers, :func:`influence_on_basis` reads the rows.
    """
    solved = decomposition.column_scale > 0.0
    read = partial(influence_on_basis, basis=face, scale=scale, n=n)
    if decomposition.rank < np.count_nonzero(solved):
        return read(rows(), root())
    whole = np.sum(face * face * solved, axis=1)
    if not np.any(penalty):
        return Influence(whole, whole.copy(), float(decomposition.rank), 0.0)
    if sharp or decomposition.method == "qr_svd":
        return read(rows(), root())
    inverse, reach, lift = (
        decomposition.pseudo_inverse(),
        np.abs(face).T @ scale,
        sp.csr_array(face),
    )
    half, kept, lost = (lift @ part for part in (inverse, data_gram, penalty))
    edf = np.sum(half * kept, axis=1)
    light = np.sum(lost * face, axis=1) <= np.sum(kept * face, axis=1)
    edf[light] = (whole - np.sum(half * lost, axis=1))[light]
    formed = decomposition.rounding(np.diag(inverse), n, reach)
    found = Influence(edf, None, float(np.sum(edf)), formed)
    if 1.0 > formed > _EDF_ROUNDING:
        on_face = root() @ face
        found = _influence_through_penalty(decomposition, on_face, whole, n, formed, reach, lift)
    return read(rows(), root()) if edf_needs_rows(found) else found


def influence_on_basis(
    rows: NDArray,
    root: NDArray,
    basis: NDArray,
    scale: NDArray,
    n: int,
    whole: NDArray | None = None,
) -> Influence:
    """Return ``diag(F)``, ``diag(2F - F^2)``, ``tr(F)`` and its rounding on a basis ``Z``.

    ``basis`` is an orthonormal matrix ``Z`` (an active constraint face in solver coordinates,
    or ``RankDecomposition.equilibrated_basis()`` for copies solved together). ``rows`` is a
    factor ``R_Z`` with ``R_Z' R_Z = Z' D Z`` (``R Z`` when ``whole`` is given), ``root`` is a
    quadratic penalty root ``P`` (``P'P = S``) in ``Z``'s full coordinates, ``scale`` is the
    full-coordinate column scale there (``sqrt(diag(H))`` on a face, unit on active columns in
    equilibrated coordinates), and ``n`` is the number of data rows.

    Stacking ``B = [R_Z; P Z]`` factors ``Z'(D + S)Z`` unformed (Wood 2011; Fasiolo et al.
    2020, supplement B), giving ``edf1 = diag(2F - F^2)`` (Wood 2013, sec. 2.4). ``total`` and
    ``rounding`` come from :func:`_shared_total` on the column-normalised left basis of ``B``,
    using ``decomposition.inflation()`` against the relative reach ``(|Z|' scale) / length``
    (avoiding an inverse that can overflow under tiny working weights) times ``growth(n)``.

    When ``whole`` is ``None`` (active constraint face), ``F = Z (B^+ [R_Z; 0]) Z'``. Projecting
    rows onto ``Z`` before factoring (``grouped_projected_factor``) preserves light faces beside
    heavy rows under columnwise-stable Householder QR (Higham 2002, secs. 19.3 to 19.4); this
    omits off-face curvature coupling, which sums to zero across each coupled rule set. When
    ``whole`` is the full-width factor ``R`` (copies solved together), ``F = Z B^+ [R; 0]``
    keeps off-basis coupling through the quadratic penalty.
    """
    projected = np.vstack((rows, root @ basis))
    decomposition = decompose_factor(projected, retain_factor_solve=True)
    # With ``whole`` = R and ``rows`` = R Z, F = Z B^+ [R; 0] keeps coupling to off-basis
    # directions through the penalty; without it, F = Z M Z' stays on the face.
    read = rows if whole is None else whole
    data = np.vstack((read, np.zeros((root.shape[0], read.shape[1]))))
    influence = basis @ decomposition.solve_factor_rhs(data)
    if whole is None:
        influence = influence @ basis.T
    edf = np.diag(influence).copy()
    edf1 = 2.0 * edf - diagonal_of_square(influence)
    left = decomposition.factor_rhs_left_basis
    assert left is not None  # retained above
    # Each column of rows @ basis inherits rounding from the full-coordinate columns it mixes,
    # not its own length; dividing by length keeps the solve in equilibrated coordinates so no
    # inverse overflows under tiny working weights.
    length = decomposition.column_scale
    reach = np.divide(np.abs(basis).T @ scale, length, out=np.zeros_like(length), where=length > 0)
    rounding = decomposition.growth(n) * decomposition.rounding(decomposition.inflation(), n, reach)
    total = _shared_total(left / _safe_column_norms(left), rows.shape[0], rounding)
    return Influence(edf, edf1, *total)


def _shared_total(
    orthogonal: NDArray, data: int, rounding: float, first: int = 0
) -> tuple[float, float]:
    """Return ``tr(F)`` and its rounding error from stacked rows and quadratic penalty root.

    ``orthogonal`` has orthonormal columns spanning the retained range of the stacked rows and
    penalty root, split after ``data`` rows; ``first`` is the count of free columns added as 1
    each. The two parts' singular values are cosines and sines of the same angles (Paige and
    Saunders 1981, SIAM J. Numer. Anal. 18(3), 398-405); dividing by ``cos^2 + sin^2`` cancels
    orthonormality loss and reading the smaller share keeps wholly data or penalty directions at
    1 or 0. The error is ``0.0`` when ``mixed = sum(c^2 s^2)`` is 0, else
    ``sqrt(eps * rounding * mixed) + 2 * spacing(total)``, with ``rounding`` already multiplied
    by ``RankDecomposition.growth(n)``.
    """
    cosine, sine = np.zeros(orthogonal.shape[1]), np.zeros(orthogonal.shape[1])
    for part, values in ((orthogonal[:data], cosine), (orthogonal[data:], sine)):
        found = np.linalg.svd(part, compute_uv=False)
        values[: found.size] = found**2
    sine, whole = sine[::-1], cosine + sine[::-1]
    total = first + float(np.sum(np.where(cosine < sine, cosine / whole, 1.0 - sine / whole)))
    mixed = float(np.sum((cosine / whole) * (sine / whole)))
    if mixed == 0.0:
        return total, 0.0
    return total, float(np.sqrt(_EPS * rounding * mixed) + 2 * np.spacing(total))


def diagonal_of_square(matrix: NDArray) -> NDArray:
    """Return ``diag(matrix @ matrix)`` with an O(p²) contraction."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    return np.einsum("ij,ji->i", matrix, matrix, optimize=True)


# The observation-row factor is a tall-skinny QR, TSQR (Demmel, Grigori,
# Hoemmen & Langou, SIAM J. Sci. Comput. 34(1):A206, 2012): every leaf of rows
# is factored on its own by Householder QR (LAPACK ``dgeqrf``), and the leaf
# triangles are reduced pairwise in a fixed binary tree by the structured
# Householder QR of two stacked triangles (LAPACK ``dtpqrt`` with ``l = n``,
# the triangle-on-triangle kernel of TSQR's reduction).
#
# A leaf budgets ``_TSQR_LEAF_COPIES`` copies of its rows, so its row count is
# ``_TSQR_LEAF_BYTES / (3 * 8 * width)``: 4,293 rows at width 814.  It holds
# two while it is factored (the weighted rows, and the Fortran-order copy
# ``dgeqrf`` works in); the third is the budget from when ``numpy.linalg.qr``
# was the leaf, kept because the leaf row count, and so the tree and the
# rounding, are a function of it.  A leaf has at least ``2 * width`` rows, a
# floor reached above width 1,322, where it budgets ``48 width^2`` bytes (it
# holds ``32 width^2``), above the budget.  The leaves, and so the tree, depend only on the row count and
# the width -- never on the worker count -- so the factor is bitwise the same
# however many workers factor the leaves.
_TSQR_LEAF_BYTES = 80 << 20
_TSQR_LEAF_COPIES = 3
# Block size of the structured merge (``dtpqrt``'s ``nb``); fixed, so the merge
# arithmetic does not vary with anything but its inputs.
_TSQR_MERGE_BLOCK = 32


def tsqr_leaf_rows(width: int) -> int:
    """Rows per TSQR leaf of a ``width``-column factor, from the fixed per-leaf budget.

    At least ``2 * width``, so a leaf is tall and its triangle is ``width`` square.
    """
    width = max(int(width), 1)
    return max(2 * width, _TSQR_LEAF_BYTES // (_TSQR_LEAF_COPIES * 8 * width))


def tsqr_leaf_bytes(rows: int, width: int) -> int:
    """The working set the leaf pool charges a TSQR leaf of ``rows`` by ``width``."""
    return _TSQR_LEAF_COPIES * 8 * int(rows) * int(width)


def _tsqr_leaf(
    slot: list,
    sqrt_weights: NDArray,
    center: NDArray | None,
    center_lo: NDArray | None,
    response: NDArray | None,
) -> NDArray:
    """``R`` of one leaf's weighted, centred rows (with the weighted response appended).

    The rows are taken out of ``slot`` and released once copied, so the leaf
    holds its weighted copy and ``dgeqrf``'s Fortran-order copy, never the
    input as well.  Each entry is ``sqrt(w_i) * ((x_ij - c_j) - c_lo_j)``, formed
    exactly as the chunked factor formed it.  A slot may hold a deferred leaf
    (``centered_system.iter_grouped_design_leaves``) instead of rows: it
    writes the same entries straight into the block, on the worker that
    factors the leaf.
    """
    source = slot.pop()
    fill = getattr(source, "fill_weighted_rows", None)
    if fill is not None:
        rows, width = source.shape
        block = np.empty((rows, width + (response is not None)), dtype=np.float64)
        fill(block[:, :width], sqrt_weights, center, center_lo)
    else:
        values = np.asarray(source, dtype=np.float64)
        rows, width = values.shape
        block = np.empty((rows, width + (response is not None)), dtype=np.float64)
        design = block[:, :width]
        if center is None:
            design[...] = values
        else:
            np.subtract(values, center, out=design)
        del values
        if center_lo is not None:
            design -= center_lo
        design *= sqrt_weights[:, None]
    del source
    if response is not None:
        np.multiply(sqrt_weights, response, out=block[:, width])
    return _leaf_qr(block)


def _leaf_qr(block: NDArray) -> NDArray:
    """Compute ``R`` of ``block`` via SciPy's ``dgeqrf`` without holding the GIL.

    Calls the same LAPACK Householder QR (``dgeqrf``) as ``np.linalg.qr(..., mode="r")``,
    allowing pooled TSQR leaves to execute concurrently across worker threads with
    identical rounding and backward error bounds at every worker count.
    """
    function = _lapack_nogil("dgeqrf", 8)
    rows, width = block.shape
    if function is None or rows == 0 or width == 0:  # pragma: no cover - SciPy without the pointer
        return np.linalg.qr(block, mode="r")
    matrix = np.array(block, dtype=np.float64, order="F")
    tau = np.empty(min(rows, width))
    # m, n, lda, lwork, info: Fortran arguments by reference; lwork -1 queries
    ints = np.array([rows, width, rows, -1, 0], dtype=np.intc)
    address, size = ints.ctypes.data, ints.itemsize
    work = np.empty(1)
    for _ in range(2):
        function(
            address,
            address + size,
            matrix.ctypes.data,
            address + 2 * size,
            tau.ctypes.data,
            work.ctypes.data,
            address + 3 * size,
            address + 4 * size,
        )
        if ints[3] == -1:
            ints[3] = max(int(work[0]), width)
            work = np.empty(int(ints[3]))
    if ints[4] != 0:  # pragma: no cover - LAPACK argument contract
        raise RuntimeError(f"dgeqrf failed with info={int(ints[4])}")
    return np.triu(matrix[: min(rows, width)])


_NOGIL_LAPACK: dict[str, Callable | None] = {}


def _lapack_nogil(name: str, arguments: int) -> Callable | None:
    """SciPy's LAPACK ``name`` through its Cython LAPACK pointer, called without the GIL.

    The f2py wrappers (``scipy.linalg.lapack``) hold the GIL, so calls on
    worker threads would run one at a time; a ``ctypes.CFUNCTYPE`` call
    releases it.  Both reach the same routine in SciPy's LAPACK, so the
    result is bitwise the same.  ``None`` where the pointer is unavailable.
    """
    if name not in _NOGIL_LAPACK:
        function = None
        try:
            import ctypes

            from scipy.linalg import (
                cython_lapack,  # ty: ignore[unresolved-import] -- compiled, no stubs
            )

            api = ctypes.pythonapi
            api.PyCapsule_GetName.restype = ctypes.c_char_p
            api.PyCapsule_GetName.argtypes = [ctypes.py_object]
            api.PyCapsule_GetPointer.restype = ctypes.c_void_p
            api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
            capsule = cython_lapack.__pyx_capi__[name]
            pointer = api.PyCapsule_GetPointer(capsule, api.PyCapsule_GetName(capsule))
            if pointer:
                function = ctypes.CFUNCTYPE(None, *([ctypes.c_void_p] * arguments))(pointer)
        except Exception:  # pragma: no cover - SciPy without its Cython LAPACK
            function = None
        _NOGIL_LAPACK[name] = function
    return _NOGIL_LAPACK[name]


def _structured_merge(upper: NDArray, lower: NDArray, width: int) -> NDArray:
    """``dtpqrt`` of two ``width``-square triangles: ``R`` in the upper triangle of ``a``."""
    block = min(width, _TSQR_MERGE_BLOCK)
    function = _lapack_nogil("dtpqrt", 12)
    if function is None:  # pragma: no cover - SciPy without its Cython LAPACK
        from scipy.linalg.lapack import dtpqrt

        merged, _, _, info = dtpqrt(
            width,
            block,
            np.asfortranarray(upper),
            np.asfortranarray(lower),
            overwrite_a=1,
            overwrite_b=1,
        )
    else:
        merged = np.array(upper, dtype=np.float64, order="F")
        stacked = np.array(lower, dtype=np.float64, order="F")
        reflectors = np.empty((block, width), dtype=np.float64, order="F")
        work = np.empty(block * width, dtype=np.float64)
        # m, n, l, nb, lda, ldb, ldt, info: Fortran arguments by reference
        ints = np.array([width, width, width, block, width, width, block, 0], dtype=np.intc)
        address = ints.ctypes.data
        size = ints.itemsize
        function(
            address,
            address + size,
            address + 2 * size,
            address + 3 * size,
            merged.ctypes.data,
            address + 4 * size,
            stacked.ctypes.data,
            address + 5 * size,
            reflectors.ctypes.data,
            address + 6 * size,
            work.ctypes.data,
            address + 7 * size,
        )
        info = int(ints[7])
    if info != 0:  # pragma: no cover - LAPACK argument contract
        raise RuntimeError(f"dtpqrt failed with info={info}")
    return np.triu(merged)


def _tsqr_merge(upper: NDArray, lower: NDArray) -> NDArray:
    """``R`` of ``[upper; lower]``, two leaf or subtree factors of one width.

    Two full triangles take the structured kernel (``dtpqrt``): the same
    Householder reflectors as ``dgeqrf`` on the stacked rows, skipping the
    known zeros, in ``(2/3) n^3`` flops instead of ``(10/3) n^3``.  A
    trapezoid (fewer rows than columns: a short leaf, or a design with fewer
    rows than columns) is stacked and factored by ``dgeqrf``, which keeps the
    factor at ``min(rows, width)`` rows as the chunked factor did.
    """
    width = upper.shape[1]
    if width and upper.shape[0] == width and lower.shape[0] == width:
        return _structured_merge(upper, lower, width)
    return _leaf_qr(np.vstack((upper, lower)))


class _TSQRTree:
    """The fixed pairwise reduction tree over leaves pushed in leaf order.

    A binary counter: level ``k`` holds at most one subtree of ``2**k`` leaves
    waiting for its right sibling, so at most ``log2(leaves) + 1`` triangles
    are held.  Node ``(k + 1, j)`` is ``merge(node(k, 2j), node(k, 2j + 1))``;
    the leftover subtrees at the end are folded from the lowest level up, the
    earlier rows on top.  The tree is a function of the leaf count alone.
    """

    def __init__(self) -> None:
        self._levels: list[NDArray | None] = []
        self.leaves = 0
        self.merges = 0

    def push(self, factor: NDArray) -> None:
        self.leaves += 1
        for level in range(len(self._levels) + 1):
            if level == len(self._levels):
                self._levels.append(None)
            waiting = self._levels[level]
            if waiting is None:
                self._levels[level] = factor
                return
            self._levels[level] = None
            factor = _tsqr_merge(waiting, factor)
            self.merges += 1

    def finish(self) -> NDArray | None:
        result = None
        for waiting in self._levels:
            if waiting is None:
                continue
            if result is None:
                result = waiting
            else:
                result = _tsqr_merge(waiting, result)
                self.merges += 1
        self._levels = []
        return result


def _pooled_tsqr(leaves: Iterator, leaf_args: Callable, workers: int) -> NDArray:
    """The leaves and :class:`_TSQRTree`'s merges as tasks on one pool of ``workers``.

    Node ``(k, j)`` is leaf ``j`` at ``k = 0`` and ``merge(node(k - 1, 2j),
    node(k - 1, 2j + 1))`` above; a merge is submitted the moment both
    children are ready, and the nodes left without a sibling are folded from
    the lowest level up, the earlier rows on top: the tree the binary counter
    builds, so the factor is bitwise its factor.  At most one leaf beyond the
    workers waits, as each holds its rows; the calling thread only schedules.
    """
    nodes: dict[tuple[int, int], NDArray] = {}
    running: dict[Future, tuple[int, int]] = {}
    leaves_running = 0
    count = 0
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="superglm-tsqr") as pool:

        def submit(node: tuple[int, int], task: Callable, *args) -> None:
            # A copy of the caller's context per task carries np.errstate.
            running[pool.submit(contextvars.copy_context().run, task, *args)] = node

        try:
            item = next(leaves, None)
            while item is not None or running:
                while item is not None and leaves_running <= workers:
                    submit((0, count), _tsqr_leaf, *leaf_args(item))
                    count += 1
                    leaves_running += 1
                    item = next(leaves, None)
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    level, index = running.pop(future)
                    leaves_running -= level == 0
                    factor = future.result()
                    sibling = nodes.pop((level, index ^ 1), None)
                    if sibling is None:
                        nodes[level, index] = factor
                        continue
                    upper, lower = (sibling, factor) if index & 1 else (factor, sibling)
                    submit((level + 1, index >> 1), _tsqr_merge, upper, lower)
                    del upper, lower, sibling
                del done, factor
        finally:
            for future in running:
                future.cancel()
    result = None
    for node in sorted(nodes):
        result = nodes[node] if result is None else _tsqr_merge(nodes[node], result)
    assert result is not None  # the caller submits at least its first leaf
    return result


def _tsqr_weighted_factor(
    chunks: Iterable[tuple[int, int, Any]],
    weights: NDArray,
    *,
    center: NDArray | None,
    center_lo: NDArray | None,
    response: NDArray | None,
) -> NDArray | None:
    """``R`` of the weighted, centred rows (and response): a TSQR over ``chunks`` as leaves.

    Each chunk is one leaf; ``centered_system.iter_grouped_design_leaves``
    sizes them by :func:`tsqr_leaf_rows`.  The leaves are factored on a
    thread pool of ``_parallel.pool_workers`` workers (``n_jobs`` capped by
    the leaf count and by ``max_memory`` over the leaf working set), at most
    one leaf ahead of the workers in flight, and reduced by
    :class:`_TSQRTree`'s tree, whose merges run on the same pool
    (:func:`_pooled_tsqr`) or, at one worker, on the calling thread in leaf
    order (Hadri, Ltaief, Agullo & Dongarra, IPDPS 2010: the leaves and the
    tree's merges as one asynchronous task graph).  BLAS runs on one thread
    throughout (``pooled_blas_threads``), with or without the pool, so every
    leaf and merge is the same arithmetic at any worker count and the factor
    is bitwise identical across worker counts.

    **Accuracy.**  Householder QR of an ``m x n`` matrix is columnwise
    backward stable, ``R = Q'(A + dA)`` with ``||da_j|| <= gamma~_{mn}
    ||a_j||`` (Higham 2002, Thm 19.4; ``gamma~_k = c k u / (1 - c k u)``).
    A row of the TSQR passes through one leaf of ``L`` rows and at most
    ``ceil(log2 m)`` merges of ``2n`` rows, so the bound grows with ``L + 2n
    ceil(log2 m)`` rows where the chunked chain's grows with all ``N`` rows
    (Mori, Yamamoto & Zhang, *Japan J. Indust. Appl. Math.* 29:111, 2012,
    who show the TSQR bound is the smaller).  That ordering is what is
    proven, not a margin: at ``N = 678,007`` rows and ``n = 814`` the
    chain's ``N n u`` is 6.1e-8 and the TSQR's ``(L + 2n ceil(log2 m)) n u``
    1.6e-9, against ``decompose_factor``'s rank cut at ``sqrt(eps)`` (1.5e-8)
    relative singular value; observed errors sit near ``sqrt(k) u``.  The
    factor also feeds ``log_pdet`` and the QR-route solves directly.
    """
    from superglm._blas_threads import pooled_blas_threads
    from superglm._parallel import pool_workers

    weights = np.asarray(weights, dtype=np.float64)
    iterator = iter(chunks)
    first = next(iterator, None)
    if first is None:
        return None
    rows = max(int(first[1]) - int(first[0]), 1)
    width = int(np.shape(first[2])[1]) + (response is not None)
    n_leaves = max(1, -(-int(weights.shape[0]) // rows))
    # A deferred leaf's design may hold support tables for the whole factor
    # and form one more in each leaf (``centered_system._LeafParts``).
    workers = pool_workers(
        n_leaves,
        tsqr_leaf_bytes(rows, width) + int(getattr(first[2], "leaf_bytes", 0)),
        held=int(getattr(first[2], "held_bytes", 0)),
    )
    tree = _TSQRTree()
    leaves = itertools.chain((first,), iterator)
    del first

    def leaf_args(item):
        start, stop, values = item
        return (
            [values],
            np.sqrt(weights[start:stop]),
            center,
            center_lo,
            None if response is None else response[start:stop],
        )

    with pooled_blas_threads():
        if workers > 1:
            return _pooled_tsqr(leaves, leaf_args, workers)
        for item in leaves:
            args = leaf_args(item)
            del item
            tree.push(_tsqr_leaf(*args))
            del args
        return tree.finish()


def streamed_weighted_factor(
    chunks: Iterable[tuple[int, int, Any]],
    weights: NDArray,
    *,
    center: NDArray | None = None,
    center_lo: NDArray | None = None,
) -> NDArray:
    """Build a compact QR factor of the weighted rows, a TSQR over the chunks as leaves.

    Rows are centred as ``(x - center) - center_lo`` when the centre is an
    exact pair (``centered_system.weighted_mean_pair``).  The factor has
    ``min(rows, width)`` rows; see :func:`_tsqr_weighted_factor` for the
    reduction, its worker pool and its accuracy.
    """
    factor = _tsqr_weighted_factor(
        chunks, weights, center=center, center_lo=center_lo, response=None
    )
    if factor is None:
        return np.empty((0, 0 if center is None else len(center)))
    return np.asarray(factor)


def streamed_weighted_factor_rhs(
    chunks: Iterable[tuple[int, int, Any]],
    weights: NDArray,
    response: NDArray,
    *,
    center: NDArray | None = None,
    center_lo: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """Build a compact weighted QR factor and its consistently transformed RHS.

    Appending the response to every leaf preserves ``Q.T @ b`` without
    retaining either the observation matrix or the observation-length
    orthogonal factor.  The returned factor has at most ``p + 1`` rows.
    """
    weights = np.asarray(weights, dtype=float)
    response = np.asarray(response, dtype=float)
    if weights.ndim != 1 or response.shape != weights.shape:
        raise ValueError("weights and response must be matching vectors")
    joint_factor = _tsqr_weighted_factor(
        chunks, weights, center=center, center_lo=center_lo, response=response
    )
    if joint_factor is None:
        return np.empty((0, 0 if center is None else len(center))), np.empty(0)
    width = joint_factor.shape[1] - 1
    return np.asarray(joint_factor[:, :width]), np.asarray(joint_factor[:, width])


def _certification_required(
    *,
    method: str,
    active_width: int,
    rank: int,
    pre_truncation_condition: float,
    resolution_limited: bool,
    policy: RankPolicy,
) -> bool:
    """The certification predicate over the fields that decide it.

    ``decompose_gram`` knows all five before it builds the retained subspace,
    so the predicate is kept callable without a decomposition in hand --
    otherwise the eager path and the deferring path would each carry their own
    copy of the band, free to drift apart.
    """
    if method == "qr_svd":
        # A factor decomposition is already the authoritative certificate;
        # never stream and factor the same rows again merely because the
        # factor policy itself truncated a nonzero singular value.
        return False
    certification_condition = policy.warning_condition / np.sqrt(policy.certification_band)
    return bool(
        active_width > 0
        and (
            (rank == active_width and pre_truncation_condition >= certification_condition)
            or (rank < active_width and resolution_limited)
        )
    )


def needs_factor_certification(
    decomposition: RankDecomposition,
    *,
    policy: RankPolicy = SHARED_RANK_POLICY,
) -> bool:
    """Whether Gram geometry lies inside a band requiring factor certification.

    A certificate governs the retained subspace as well as the integer rank:
    normal equations can erase a factor-scale direction at the numerical
    boundary, or retain a different direction while reporting the same rank.
    Pairing a numerical rank with an explicit reliability flag follows Foster &
    Davis, "Algorithm 933", *ACM TOMS* 40(1) Art. 7 (2013), where the cut at
    :func:`_eigensolver_relative_bar` flags resolution-limited Grams so callers
    computing published covariances (such as ``inference/covariance.py``) can
    fall back to the observation factor.
    """
    return _certification_required(
        method=decomposition.method,
        active_width=int(np.count_nonzero(decomposition.column_scale > 0.0)),
        rank=decomposition.rank,
        pre_truncation_condition=decomposition.pre_truncation_condition,
        resolution_limited=decomposition.resolution_limited,
        policy=policy,
    )


def penalized_rank_certified(
    decomposition: RankDecomposition,
    held: int = 0,
    *,
    policy: RankPolicy = SHARED_RANK_POLICY,
) -> bool:
    """Whether a decomposition of a penalized Hessian certifies it as positive definite.

    Full rank (allowing for ``held`` directions known to be null), decided by the Gram
    outside the band that sends a Gram to its observation
    factor (``needs_factor_certification``): ``pre_truncation_condition``, the square root of
    the Jacobi-scaled Gram's condition (its Cholesky factor's condition), under
    ``warning_condition / sqrt(certification_band)``.  Or decided by that row factor, the
    authority a Gram inside the band defers to.  Which of the two a fit near the band records
    varies with the BLAS kernel, and the answer must not.  Every coefficient then has a
    finite posterior variance ``phi (X'WX + S)^-1`` (Wood, Pya and Säfken 2016, JASA 111,
    sections 2 and 3.1.2), whether or not the data alone determine it.
    """
    return bool(
        decomposition.rank == decomposition.width - held
        and not needs_factor_certification(decomposition, policy=policy)
    )


def _freeze(values: NDArray, *, dtype=float) -> NDArray:
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _frozen_factor(factor: NDArray) -> NDArray:
    """A read-only, column-major Cholesky factor: the order LAPACK solves with."""
    result = np.asfortranarray(factor, dtype=float)
    result.setflags(write=False)
    return result


def _scaled_coordinate_columns(
    values: NDArray, scale: NDArray, *, inverse: bool = True
) -> tuple[NDArray, NDArray]:
    """Apply coordinate scales for a homogeneous norm comparison.

    A common column exponent can round small entries away. Do not use this
    representation for linear actions or for constructing a column span.
    """
    mantissa, exponent = np.frexp(values)
    scale_mantissa, scale_exponent = np.frexp(scale)
    if inverse:
        mantissa = mantissa / scale_mantissa[:, None]
        exponent = exponent - scale_exponent[:, None]
    else:
        mantissa = mantissa * scale_mantissa[:, None]
        exponent = exponent + scale_exponent[:, None]
    nonzero = values != 0.0
    column_exponent = np.max(np.where(nonzero, exponent, np.iinfo(exponent.dtype).min), axis=0)
    column_exponent = np.where(np.any(nonzero, axis=0), column_exponent, 0)
    return np.ldexp(mantissa, exponent - column_exponent[None, :]), column_exponent


def _exact_array(values: NDArray) -> NDArray:
    """Represent stored floats exactly, only on the deferred tiny-factor path."""
    values = np.asarray(values)
    return np.array(
        [Fraction.from_float(float(value)) for value in values.flat], dtype=object
    ).reshape(values.shape)


def _exact_to_float(values: NDArray) -> NDArray:
    """Round a requested result once, refusing magnitude outside binary64."""
    if np.any(np.abs(values) > np.finfo(float).max):
        raise ValueError("requested result is not representable")
    return np.asarray(values, dtype=float)


def _exact_triangular_solve(triangular: NDArray, rhs: NDArray, *, lower: bool) -> NDArray:
    """Substitute over exact stored entries without rounding an intermediate."""
    result = rhs.copy()
    order = len(result)
    indices = range(order) if lower else range(order - 1, -1, -1)
    for index in indices:
        known = slice(None, index) if lower else slice(index + 1, None)
        result[index] = (result[index] - triangular[index, known] @ result[known]) / triangular[
            index, index
        ]
    return result


def _log_positive_fraction(value: Fraction) -> float:
    """Logarithm using a bounded ratio and its exact binary exponent."""
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if exponent >= 0:
        mantissa = Fraction(value.numerator, value.denominator << exponent)
    else:
        mantissa = Fraction(value.numerator << -exponent, value.denominator)
    return math.log(float(mantissa)) + exponent * math.log(2.0)


def _exact_orthogonal_columns(coordinates: NDArray) -> tuple[NDArray, float]:
    """Preserve an exceptional coordinate span before rounding its basis.

    Exact Gram-Schmidt cannot lose a direction through cancellation or
    exponent range. Normalize each residual by its largest entry before
    converting it, so the float vector is bounded and has norm at least one.
    This evaluates the stored coordinate subspace, including its existing
    decomposition error; it does not refine or change the rank decision.
    """
    basis = np.empty(coordinates.shape)
    orthogonal: list[tuple[NDArray, Fraction]] = []
    log_norms: list[float] = []
    for column in range(coordinates.shape[1]):
        residual = coordinates[:, column].copy()
        for previous, squared_norm in orthogonal:
            residual -= ((previous @ residual) / squared_norm) * previous
        maximum = max(abs(residual))
        if maximum == 0:
            raise ValueError("retained coordinate basis is not full rank")
        normalized = residual / maximum
        squared_norm = normalized @ normalized
        orthogonal.append((normalized, squared_norm))
        basis[:, column] = np.asarray(normalized, dtype=float) / math.sqrt(float(squared_norm))
        log_norms.append(2.0 * _log_positive_fraction(maximum) + math.log(float(squared_norm)))
    return basis, math.fsum(log_norms)


def null_directions_keep_to(inside: NDArray, outside: NDArray | None = None) -> bool:
    """Whether each direction of a null space lies in a set of coordinates or leaves them alone.

    ``inside`` holds those coordinates' rows of an orthonormal basis of the space and
    ``outside`` its other rows.  Their singular values are the cosines ``c`` and sines
    ``s`` of the space's principal angles to the coordinates (Bjorck & Golub, "Numerical
    methods for computing angles between linear subspaces", Math. Comp. 27, 1973), and
    ``inside @ outside.T`` has the products ``c s``: each is within ``factor_rcond`` of
    zero when every direction has ``c`` or ``s`` there, the rule ``coefficient_estimable``
    reads of one coordinate.  Without ``outside`` (a reader that keeps only some rows)
    ``s**2`` is known only as ``1 - c**2``, to the rounding of the basis, and is held to
    ``factor_rcond`` itself.
    """
    rcond = SHARED_RANK_POLICY.factor_rcond
    if outside is not None:
        return bool(np.linalg.norm(inside @ outside.T) <= rcond)
    cosines = np.linalg.svd(inside, compute_uv=False)
    return bool(np.all((cosines <= rcond) | (1.0 - cosines**2 <= rcond)))


type SharedDirections = NDArray | sp.csr_matrix


def shared_function_estimable(
    null: NDArray, marked: NDArray, shared: SharedDirections, scale: NDArray
) -> bool:
    """Can every data null split into an internal direction and a transfer on the shared span?"""
    outside = null[~marked]
    if np.linalg.norm(outside) <= SHARED_RANK_POLICY.factor_rcond:
        return True  # Every null direction lies inside the marked block.
    inside = null[marked]
    if sp.issparse(shared):
        # Each level (and each free main axis) has disjoint support. Normalize its
        # equilibrated direction to project onto the shared span in linear storage.
        basis = shared[marked].multiply(scale[marked, None]).tocsc()
        basis.eliminate_zeros()
        basis = basis[:, np.diff(basis.indptr) > 0]
        if basis.nnz:
            norms = np.hypot.reduceat(basis.data, basis.indptr[:-1])
            basis.data /= np.repeat(norms, np.diff(basis.indptr))
            inside = inside - basis @ (basis.T @ inside)
        return _null_directions_decompose(inside, outside)
    directions = np.asarray(shared)[marked] * scale[marked, None]
    if directions.size:
        left, singular, _ = np.linalg.svd(directions, full_matrices=False)
        cutoff = singular[0] * np.finfo(float).eps * max(directions.shape)
        basis = left[:, singular > cutoff]
        inside = inside - basis @ (basis.T @ inside)
    return _null_directions_decompose(inside, outside)


def _null_directions_decompose(shape: NDArray, outside: NDArray) -> bool:
    """Whether each null direction splits into one on ``~outside`` and one on ``~shape``."""
    rcond = SHARED_RANK_POLICY.factor_rcond
    nullity = shape.shape[1]
    _, sv_shape, vt_shape = (
        np.linalg.svd(shape, full_matrices=shape.shape[0] < nullity)
        if shape.shape[0]
        else (None, np.zeros(0), np.eye(nullity))
    )
    _, sv_out, vt_out = np.linalg.svd(outside, full_matrices=outside.shape[0] < nullity)
    ker_shape = vt_shape[int(np.count_nonzero(sv_shape > rcond)) :].T
    ker_out = vt_out[int(np.count_nonzero(sv_out > rcond)) :].T
    if ker_shape.shape[1] + ker_out.shape[1] < nullity:
        return False
    singular = np.linalg.svd(np.hstack((ker_shape, ker_out)), compute_uv=False)
    return bool(singular[nullity - 1] > rcond)


@dataclass(frozen=True)
class RankDecomposition:
    """The rank-revealing decomposition chosen for one design matrix."""

    policy_version: int
    method: Literal["empty", "cholesky", "pivoted_cholesky", "gram_eigh", "qr_svd"]
    column_scale: NDArray
    active_columns: NDArray
    rank: int
    pre_truncation_condition: float
    cutoff: float
    rank_truncated: bool
    used_svd_fallback: bool
    resolution_limited: bool
    log_pdet: float
    cholesky_factor: NDArray | None = None
    pivots: NDArray | None = None
    solution_basis: NDArray | None = None
    parameter_null_basis: NDArray | None = None
    estimable_functional_basis: NDArray | None = None
    structural_aliases: NDArray | None = None
    retained_values: NDArray | None = None
    factor_rhs_left_basis: NDArray | None = None
    factor_rhs_triangular: NDArray | None = None
    # Tiny factors can have finite actions but unrepresentable inverse-scale
    # bases. Keep their bounded coordinates separate until an action is asked.
    equilibrated_solution_basis: NDArray | None = None
    equilibrated_null_basis: NDArray | None = None
    # A negative eigenvalue past the eigensolver's bar that the caller's
    # formation bound explains (``decompose_gram(formation_error=...)``): the
    # matrix was taken as the semidefinite one it was formed from.
    formation_limited: bool = False
    # ``decide_data_rank``'s certificate when the observation rows decided only
    # the Gram's grey subspace (``decompose_gram_deflated``), or the formed
    # matrix's rank certificate against its formation bound
    # (``decompose_symmetric_deflated``, and ``decompose_gram`` given a
    # ``formation_bound``); ``None`` for a Gram or full-factor decomposition.
    grey_subspace: Mapping[str, float] | None = None
    # Which columns of the published bases (``retained_values`` order) were
    # evaluated from the rows (:func:`decompose_symmetric_deflated`'s kept grey
    # directions); ``None`` for every other decomposition.
    grey_columns: NDArray | None = None

    @property
    def width(self) -> int:
        return int(self.column_scale.size)

    @property
    def row_decided(self) -> bool:
        """Whether this inverts ``E diag(r) E'`` rather than the formed matrix.

        True when :func:`decompose_symmetric_deflated` read the grey block from
        the rows.  The two matrices then differ in the directions read by more
        than a stored float64 matrix resolves of their eigenvalues, so a
        consumer that pairs this inverse with a curvature pairs it with
        ``E diag(r) E'`` (``estimable_functional_basis``, ``retained_values``).
        """
        grey = self.grey_subspace or {}
        return bool(
            grey.get("rows_read")
            and not grey.get("projection_failed")
            and self.estimable_functional_basis is not None
            and self.retained_values is not None
        )

    def _solve_deferred(self, rhs: NDArray) -> NDArray:
        """Evaluate the stored Gram action with exact exceptional intermediates."""
        active = self.active_columns
        scale = _exact_array(self.column_scale[active, None])
        scaled_rhs = _exact_array(rhs[active]) / scale
        if self.cholesky_factor is not None:
            lower = _exact_array(self.cholesky_factor)
            forward = _exact_triangular_solve(lower, scaled_rhs, lower=True)
            solved = _exact_triangular_solve(lower.T, forward, lower=False)
        else:
            basis = _exact_array(self.equilibrated_solution_basis[active])
            solved = basis @ ((basis.T @ scaled_rhs) / _exact_array(self.retained_values[:, None]))
        result = np.zeros((self.width, rhs.shape[1]))
        result[active] = _exact_to_float(solved / scale)
        return result

    def solve(self, rhs: NDArray) -> NDArray:
        """``M^+ rhs``, for one right-hand side or for each column of a matrix of them."""
        rhs = np.asarray(rhs, dtype=float)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.width:
            raise ValueError("rhs width does not match decomposition")
        if self.rank == 0 or rhs.size == 0:
            return np.zeros_like(rhs)
        if self.equilibrated_solution_basis is not None:
            return self._solve_deferred(rhs.reshape(self.width, -1)).reshape(rhs.shape)
        by_row = (-1,) + (1,) * (rhs.ndim - 1)
        if self.cholesky_factor is not None:
            scale = self.column_scale[self.active_columns].reshape(by_row)
            active_solution = scipy.linalg.cho_solve(
                (self.cholesky_factor, True), rhs[self.active_columns] / scale, check_finite=False
            )
            active_solution /= scale
            result = np.zeros_like(rhs)
            result[self.active_columns] = active_solution
            return result
        if self.solution_basis is None or self.retained_values is None:
            raise RuntimeError("retained spectral basis is unavailable")
        coordinates = self.solution_basis.T @ rhs
        coordinates /= self.retained_values.reshape(by_row)
        return self.solution_basis @ coordinates

    def solve_factor_rhs(self, transformed_rhs: NDArray) -> NDArray:
        """Solve from a response transformed with the certified factor's QR.

        This path avoids re-forming normal equations at the factor-rank
        boundary.  It is available only when ``decompose_factor`` was asked to
        retain the bounded factor solve.  A matrix ``transformed_rhs`` has one
        solution per column.
        """
        if self.factor_rhs_left_basis is None:
            raise RuntimeError("factor-RHS solve was not retained")
        transformed_rhs = np.asarray(transformed_rhs, dtype=float)
        if (
            transformed_rhs.ndim not in (1, 2)
            or transformed_rhs.shape[0] != (self.factor_rhs_left_basis.shape[0])
        ):
            raise ValueError("transformed RHS length does not match the certified factor")
        shape = (self.width, *transformed_rhs.shape[1:])
        if self.rank == 0:
            return np.zeros(shape)
        if self.equilibrated_solution_basis is not None:
            projected_rhs = _exact_array(self.factor_rhs_left_basis.T) @ _exact_array(
                transformed_rhs
            )
            active = self.active_columns
            if self.cholesky_factor is not None:
                solved = _exact_triangular_solve(
                    _exact_array(self.cholesky_factor.T), projected_rhs, lower=False
                )
            else:
                solved = _exact_array(self.equilibrated_solution_basis[active]) @ projected_rhs
            scale = _exact_array(self.column_scale[active])
            result = np.zeros(shape)
            result[active] = _exact_to_float(
                solved / scale.reshape((-1,) + (1,) * (len(shape) - 1))
            )
            return result
        projected_rhs = self.factor_rhs_left_basis.T @ transformed_rhs
        if self.factor_rhs_triangular is not None:
            active_solution = scipy.linalg.solve_triangular(
                self.factor_rhs_triangular,
                projected_rhs,
                lower=False,
                check_finite=False,
            )
            result = np.zeros(shape)
            result[self.active_columns] = active_solution
            return result
        if self.solution_basis is None:
            raise RuntimeError("retained factor solution basis is unavailable")
        return self.solution_basis @ projected_rhs

    def pseudo_inverse(self) -> NDArray:
        if self.rank == 0:
            return np.zeros((self.width, self.width))
        if self.equilibrated_solution_basis is not None:
            return _symmetric_part(self._solve_deferred(np.eye(self.width)))
        if self.cholesky_factor is not None:
            # L^-T L^-1 from the triangle alone, a third of the two solves for the identity.
            potri = scipy.linalg.get_lapack_funcs("potri", (self.cholesky_factor,))
            triangle, info = potri(self.cholesky_factor, lower=1)
            if info != 0:
                raise np.linalg.LinAlgError("inverse of a singular Cholesky factor")
            triangle = np.tril(triangle)
            block = triangle + triangle.T
            block[np.diag_indices_from(block)] *= 0.5
            scale = self.column_scale[self.active_columns]
            block /= np.outer(scale, scale)
            if np.array_equal(self.active_columns, np.arange(self.width)):
                return block
            inverse = np.zeros((self.width, self.width))
            inverse[np.ix_(self.active_columns, self.active_columns)] = block
            return inverse
        if self.solution_basis is None or self.retained_values is None:
            raise RuntimeError("retained spectral basis is unavailable")
        inverse = (self.solution_basis / self.retained_values) @ self.solution_basis.T
        return _symmetric_part(inverse)

    def solved_shares(self) -> NDArray:
        """Return ``diag(M^+ M)`` without multiplying by ``M``.

        Each entry is 1 for a column solved on its own, 0 for a left-out copy, and a share
        between 0 and 1 when copies are solved together. When kept columns match ``rank``,
        the solve inverts that block directly. Otherwise each entry is the squared row norm
        of :meth:`equilibrated_basis`. Raises ``RuntimeError`` if the retained spectral
        basis is unavailable (as after :meth:`estimability_only`).
        """
        aliases = self.structural_aliases
        if aliases is not None and np.count_nonzero(~aliases) == self.rank:
            return (~aliases).astype(float)
        return np.sum(self.equilibrated_basis() ** 2, axis=1)

    def equilibrated_basis(self) -> NDArray:
        """Return the solve's retained orthonormal columns in equilibrated coordinates.

        Uses ``equilibrated_solution_basis`` when inverse scaling was deferred, or rescales
        ``solution_basis`` by ``column_scale``. Raises ``RuntimeError`` when no retained
        spectral basis is stored (for example on a full-rank Cholesky decomposition or after
        :meth:`estimability_only`).
        """
        if self.equilibrated_solution_basis is not None:
            return self.equilibrated_solution_basis
        if self.solution_basis is None:
            raise RuntimeError("retained spectral basis is unavailable")
        return self.solution_basis * self.column_scale[:, None]

    def inflation(self) -> NDArray:
        """Return ``diag(M^+)`` in equilibrated coordinates (variance inflation factors).

        Computes the diagonal from the Cholesky or spectral factor without dividing by
        ``column_scale**2``, so it stays finite when ``pseudo_inverse()`` would overflow under
        tiny working weights. Zero-scale columns return ``0.0``.
        """
        if self.cholesky_factor is not None:  # what the solve uses, also on kept copies
            active = self.active_columns
            half = scipy.linalg.solve_triangular(
                self.cholesky_factor, np.eye(active.size), lower=True
            )
            values = np.zeros(self.width)
            values[active] = np.sum(half * half, axis=0)
            return values
        return np.sum(self.equilibrated_basis() ** 2 / self.retained_values, axis=1)

    def growth(self, n: int) -> float:
        """Return the worst-case rounding growth ``n + 2 * rank`` for an inverse from ``n`` rows.

        See :func:`_growth` for the derivation (Higham 2002, secs. 3.1, 10.1 and 14.2); a column
        repeating one value on most rows comes within a factor of about 20.
        """
        return _growth(self.rank, n)

    def rounding(self, inflation: NDArray, n: int, scale: NDArray | None = None) -> float:
        """Return the estimated rounding error in an EDF total formed from ``n`` data rows.

        Calls :func:`solve_rounding` with ``sum(inflation * scale**2)``, where ``scale``
        defaults to ``column_scale``. Pass ``diag(H^+)`` or ``diag(H^+ S H^+)`` (with
        ``column_scale``, or ``|Z|' full_scale`` on a face ``Z``), or :meth:`inflation` with
        relative reach ``(|Z|' full_scale) / column_scale`` to avoid inverse overflow. Reading
        ``inflation`` directly avoids relying on LAPACK's lower-bound condition estimator.
        """
        scale = self.column_scale if scale is None else scale
        return solve_rounding(float(np.sum(inflation * scale * scale)), self.rank, n)

    def null_basis(self) -> NDArray:
        if self.parameter_null_basis is None:
            return np.zeros((self.width, 0))
        return self.parameter_null_basis.copy()

    def is_estimable(self, contrast: NDArray, determined: float = 0.0) -> bool:
        """Whether ``contrast``'s part in the null space is at most ``factor_rcond`` of its size.

        Both are measured in the equilibrated coordinates, where ``contrast`` is divided by
        the column scale.  ``determined`` is the size there of a part of the same estimate
        that lies outside these coefficients and is always determined: it adds to the size
        the null-space part is compared with, and to nothing else.
        """
        contrast = np.asarray(contrast, dtype=float)
        if contrast.shape != (self.width,):
            raise ValueError("contrast width does not match decomposition")
        scaled_columns = self.column_scale > 0.0
        if self.equilibrated_null_basis is not None:
            # Normalizing parameter-null columns changes their magnitudes.
            # Use the original bounded null coordinates and a homogeneous
            # contrast scaling, with the same estimability tolerance.
            maximum = float(np.max(np.abs(contrast), initial=0.0))
            if maximum == 0.0:
                return True
            normalized_contrast = contrast / maximum
            tolerance = SHARED_RANK_POLICY.factor_rcond * np.linalg.norm(normalized_contrast)
            if np.linalg.norm(normalized_contrast[~scaled_columns]) > tolerance:
                return False
            scaled_contrast, exponent = _scaled_coordinate_columns(
                contrast[scaled_columns, None], self.column_scale[scaled_columns]
            )
            scaled_contrast = scaled_contrast[:, 0]
            projection = scaled_contrast @ self.equilibrated_null_basis[scaled_columns]
            with np.errstate(over="ignore"):
                size = np.hypot(np.linalg.norm(scaled_contrast), np.ldexp(determined, -exponent[0]))
            tolerance = SHARED_RANK_POLICY.factor_rcond * max(float(size), np.finfo(float).tiny)
            return bool(np.linalg.norm(projection) <= tolerance)
        contrast_norm = float(np.linalg.norm(contrast))
        structural_tolerance = SHARED_RANK_POLICY.factor_rcond * max(
            contrast_norm,
            np.finfo(float).tiny,
        )
        if np.linalg.norm(contrast[~scaled_columns]) > structural_tolerance:
            return False
        null = self.null_basis()
        if null.shape[1] == 0:
            return True

        # Test orthogonality in the equilibrated dual coordinates used by the
        # rank decision.  Comparing ``contrast @ parameter_null_basis`` against
        # an unscaled absolute tolerance makes exact aliases appear estimable
        # when one design column is multiplied by a large constant.
        scaled_contrast = contrast[scaled_columns] / self.column_scale[scaled_columns]
        equilibrated_null = null[scaled_columns, :] * self.column_scale[scaled_columns, None]
        null_norms = np.linalg.norm(equilibrated_null, axis=0)
        retained_null = null_norms > np.finfo(float).eps
        if not np.any(retained_null):
            return True
        normalized_null = equilibrated_null[:, retained_null] / null_norms[retained_null]
        projection = scaled_contrast @ normalized_null
        tolerance = SHARED_RANK_POLICY.factor_rcond * max(
            float(np.hypot(np.linalg.norm(scaled_contrast), determined)),
            np.finfo(float).tiny,
        )
        return bool(np.linalg.norm(projection) <= tolerance)

    def function_estimable(self, columns: NDArray, shared: SharedDirections | None = None) -> bool:
        """Whether each design row's part on the coefficients ``columns`` marks is estimable.

        A term's function is estimable when every null direction keeps to its columns or
        to the rest (Rao 1973, p. 282; Seely & Birkes 1980).  With ``shared``, each
        null direction touching ``columns`` must split into one on those shared directions
        plus the remaining columns and one inside the remaining ``columns`` alone.
        """
        scaled = self.column_scale > 0.0
        if self.equilibrated_null_basis is not None:
            null = self.equilibrated_null_basis[scaled]
        else:
            null = self.null_basis()[scaled] * self.column_scale[scaled, None]
            norms = np.linalg.norm(null, axis=0)
            retained = norms > np.finfo(float).eps
            null = null[:, retained] / norms[retained]
        marked = np.asarray(columns, dtype=bool)[scaled]
        if shared is None:
            return null_directions_keep_to(null[marked], null[~marked])
        return shared_function_estimable(null, marked, shared[scaled], self.column_scale[scaled])

    def estimability_only(self) -> RankDecomposition:
        """This decomposition without its factor and solution bases.

        ``is_estimable`` and ``coefficient_estimable`` read only the column scale and the
        null-space bases, ``p x (p - rank)``; a reader that keeps the decisions past the
        solves keeps this, not the ``rank x rank`` factor or ``p x rank`` bases.
        """
        return replace(
            self,
            cholesky_factor=None,
            solution_basis=None,
            estimable_functional_basis=None,
            factor_rhs_left_basis=None,
            factor_rhs_triangular=None,
            equilibrated_solution_basis=None,
        )

    def coefficient_estimable(self) -> NDArray:
        """Return all unit-coordinate estimability decisions in one projection."""
        scaled_columns = self.column_scale > 0.0
        result = np.zeros(self.width, dtype=bool)
        if self.equilibrated_null_basis is not None:
            result[scaled_columns] = (
                np.linalg.norm(self.equilibrated_null_basis[scaled_columns], axis=1)
                <= SHARED_RANK_POLICY.factor_rcond
            )
            return result
        null = self.null_basis()
        if null.shape[1] == 0:
            result[scaled_columns] = True
            return result

        equilibrated_null = null[scaled_columns, :] * self.column_scale[scaled_columns, None]
        null_norms = np.linalg.norm(equilibrated_null, axis=0)
        retained_null = null_norms > np.finfo(float).eps
        if not np.any(retained_null):
            result[scaled_columns] = True
            return result
        normalized_null = equilibrated_null[:, retained_null] / null_norms[retained_null]
        result[scaled_columns] = (
            np.linalg.norm(normalized_null, axis=1) <= SHARED_RANK_POLICY.factor_rcond
        )
        return result


def face_pseudo_inverse(decomposition: RankDecomposition, face: NDArray | None) -> NDArray:
    """``Z (Z' M Z)^+ Z'`` from the decomposition of ``Z' M Z`` on a face ``Z``; ``M^+`` without one.

    ``Z`` is an orthonormal basis of the coefficients a constrained fit's
    binding rows leave free (``irls_direct._active_face_basis``): the fit is
    the equality-constrained fit on that face, whose covariance this is.
    """
    inverse = decomposition.pseudo_inverse()
    return inverse if face is None else _symmetric_part(face @ inverse @ face.T)


def weights_fingerprint(W: NDArray) -> bytes:
    """A 128-bit digest of the weights' float64 bytes (a few ms at n = 500,000)."""
    return hashlib.blake2b(np.ascontiguousarray(W, dtype=np.float64), digest_size=16).digest()


@dataclass(frozen=True)
class RankInfo:
    """Compact fitted-subspace metadata in solver coefficient coordinates."""

    policy_version: int
    coordinate_space: Literal["solver"]
    selected_columns: NDArray
    selected_group_names: Sequence[str]
    sum_w: float
    mean_x: NDArray
    intercept_edf: float
    data: RankDecomposition
    augmented: RankDecomposition
    coefficient: RankDecomposition
    feature_edf: NDArray
    group_edf: Mapping[str, float]
    objective_loss: float | None
    # The centred data Gram ``data`` was decided from, at the fit's final
    # weights, and the fingerprint of those weights. Owner: this record, from
    # the fit until the first inference (or the fit's release) takes the Gram
    # with ``take_data_gram``, which clears both. A record that
    # ``dataclasses.replace`` copies carries them along, so every reader that
    # replaces a record takes or clears the Gram. ``None`` for a record not
    # built from a dense centred system.
    data_gram: NDArray | None = field(default=None, repr=False, compare=False)
    data_gram_weights: bytes | None = field(default=None, repr=False, compare=False)
    # A constrained fit's active face: the orthonormal basis ``Z`` of the
    # coefficients its binding rows leave free, and the decompositions of
    # ``Z' H Z`` for the ``augmented`` and ``coefficient`` Hessians.  Leverage
    # and the degrees of freedom are the face fit's (``augmented_inverse``);
    # the covariance holds no row (``covariance_inverse``), and ``augmented``
    # and ``coefficient`` keep the penalized Gram's own rank decision.  ``None``
    # where no row binds.  ``face_rows`` are the binding rows themselves,
    # each scaled by a power of two (exact): none where no row binds, and
    # ``None`` for a fit without shape rows or a record from before fits kept
    # them.
    face: NDArray | None = field(default=None, repr=False, compare=False)
    face_rows: NDArray | None = field(default=None, repr=False, compare=False)
    face_augmented: RankDecomposition | None = field(default=None, repr=False, compare=False)
    face_coefficient: RankDecomposition | None = field(default=None, repr=False, compare=False)
    # Wood's alternative EDF ``diag(2F - F^2)`` (Wood 2013, sec. 2.4) when recorded alongside
    # ``feature_edf``: unpenalised fits, through-the-penalty reads (``M = H^+ P'``) and
    # row-factor reads (free or on a face), plus proximal BCD without quadratic curvature.
    # ``None`` only when read from the formed matrices alone, so inference forms it later.
    feature_edf1: NDArray | None = field(default=None, repr=False, compare=False)
    # The slopes' total EDF stored as its own float rather than ``sum(feature_edf)``, so
    # per-coefficient rounding does not add error to the total. ``None`` for proximal BCD
    # without quadratic curvature and for saved records that omit it (``total_edf`` sums
    # ``feature_edf``).
    slope_edf: float | None = field(default=None, repr=False, compare=False)
    # Rounding error carried by ``slope_edf``; ``0.0`` where nothing is penalised (whole rank)
    # and for proximal BCD without quadratic curvature or saved records that omit it.
    edf_rounding: float = field(default=0.0, repr=False, compare=False)
    # The covariance a fit publishes on a face: ``"rule_free"``, with no shape row held, which
    # every fit now records, and ``"face"``, the face fit's, for a record saved before fits did:
    # it reads this default on unpickling and keeps that covariance in every reader until refit.
    covariance_policy: Literal["face", "rule_free"] = field(default="face", compare=False)
    # Which coefficients show a standard error (``state_ops.standard_error_mask``):
    # ``"penalized"``, every one once the penalized Hessian is certified positive definite, which
    # every fit records, and ``"data"``, those the data alone determine, for a record saved
    # before fits did: ``__setstate__`` gives it that value, and every reader keeps the blanks
    # it was saved with until refit.
    standard_error_mask: Literal["data", "penalized"] = field(default="penalized", compare=False)

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update({"standard_error_mask": "data"} | state)

    def take_data_gram(self, W: NDArray) -> NDArray | None:
        """Hand the fit's data Gram to its one reader, leaving none behind.

        Returns the Gram only when ``W`` is bit for bit the weight vector the
        fit formed it at (``weights_fingerprint``, a 128-bit BLAKE2b digest);
        otherwise the reader forms its own. The design is not compared: the
        Gram belongs to the design the fit ended on, and every change to that
        design installs a new record, which starts without a Gram. Taking
        clears the Gram whether or not it is returned.
        """
        gram, held = self.data_gram, self.data_gram_weights
        if gram is None:
            return None
        object.__setattr__(self, "data_gram", None)
        object.__setattr__(self, "data_gram_weights", None)
        if gram.shape != (len(self.mean_x), len(self.mean_x)):
            return None
        return gram if held == weights_fingerprint(W) else None

    @property
    def total_edf(self) -> float:
        slopes = np.sum(self.feature_edf) if self.slope_edf is None else self.slope_edf
        return self.intercept_edf + float(slopes)

    def augmented_inverse(self) -> NDArray:
        """The centred slopes' inverse Hessian, on the active face when there is one."""
        if self.face is None or self.face_augmented is None:
            return self.augmented.pseudo_inverse()
        return face_pseudo_inverse(self.face_augmented, self.face)

    def covariance_inverse(self) -> NDArray:
        """The centred slopes' inverse Hessian with no shape row held: the covariance's.

        Which rows bind is itself estimated, so a covariance conditional on them gives
        intervals that cover too rarely (Wood 2026, "Shape constrained additive smooth
        models", Statistical Modelling 26(4), section 5.1, p. 397). The covariance is the
        one the fit would report with no row held; leverage and the degrees of freedom stay
        the face fit's (``augmented_inverse``). A record saved before fits held no row
        keeps the face fit's (``covariance_policy``).
        """
        if self.covariance_policy == "face":
            return self.augmented_inverse()
        return self.augmented.pseudo_inverse()

    def coefficient_inverse(self) -> NDArray:
        """The raw slopes' inverse Hessian, on the active face when there is one."""
        if self.face is None or self.face_coefficient is None:
            return self.coefficient.pseudo_inverse()
        return face_pseudo_inverse(self.face_coefficient, self.face)

    def is_estimable(
        self,
        contrast: NDArray,
        intercept: float = 0.0,
        design_rows: bool = False,
        shared: SharedDirections | None = None,
        group_columns: NDArray | None = None,
    ) -> bool:
        """Whether the data determine ``intercept * a + contrast @ beta``.

        ``a`` is the intercept beside the centred columns, which every fit determines, so
        its weight only adds to the size the contrast's undetermined part is compared with
        (``RankDecomposition.is_estimable``): the centred constant column has scale
        ``sqrt(sum_w)``.  With ``design_rows``, ``contrast`` marks coefficients, and the
        answer is ``RankDecomposition.function_estimable`` of the marked ones the fit
        selected.
        """
        if design_rows:
            return self.data.function_estimable(
                np.asarray(contrast, dtype=bool)[self.selected_columns],
                shared=None if shared is None else shared[self.selected_columns],
            )
        contrast = np.asarray(contrast, dtype=float)
        if contrast.shape != self.mean_x.shape:
            raise ValueError("contrast width does not match fitted coefficient space")
        unselected = np.ones(len(contrast), dtype=bool)
        unselected[self.selected_columns] = False
        tolerance = SHARED_RANK_POLICY.factor_rcond * max(1.0, float(np.linalg.norm(contrast)))
        if np.linalg.norm(contrast[unselected]) > tolerance:
            return False
        return self.data.is_estimable(
            contrast[self.selected_columns], abs(intercept) / math.sqrt(self.sum_w)
        )

    def coefficient_estimable(self) -> NDArray:
        result = np.zeros(len(self.mean_x), dtype=bool)
        result[self.selected_columns] = self.data.coefficient_estimable()
        return result


class _IndefiniteGramError(ValueError):
    """Symmetric matrix fails positive semidefiniteness under the rank policy."""


def _materially_negative_diagonal(diagonal: NDArray) -> bool:
    """Whether an entry of ``diagonal`` is below ``-100 eps`` times its largest magnitude.

    The comparison is of dimensionless diagonals: an absolute unit floor can
    turn an indefinite matrix into a structural zero merely by rescaling it.
    Dividing before testing keeps the relative allowance from underflowing.
    """
    scale_reference = float(np.max(np.abs(diagonal), initial=0.0))
    return scale_reference > 0.0 and bool(np.any(diagonal / scale_reference < -100.0 * _EPS))


def _offdiagonal_on_a_zero_diagonal(matrix: NDArray, zero_diagonal: NDArray) -> bool:
    """Whether a row of ``matrix`` that ``zero_diagonal`` flags has a nonzero off-diagonal entry.

    A semidefinite matrix has ``A_ij^2 <= A_ii A_jj`` (Cauchy-Schwarz on its
    2 x 2 principal minors), so a zero diagonal entry has a zero row.
    """
    rows = matrix[zero_diagonal]
    rows[np.arange(len(rows)), np.flatnonzero(zero_diagonal)] = 0.0
    return bool(np.any(rows != 0.0))


def _diagonal_refusal(symmetric: NDArray) -> str | None:
    """Why ``symmetric``'s diagonal is no semidefinite matrix's, as equilibration reads it, else ``None``.

    Equilibration takes a diagonal entry within ``-100 eps`` of its largest
    (``_materially_negative_diagonal``) as zero, and so refuses it when its
    row is not zero (``_offdiagonal_on_a_zero_diagonal``).
    """
    diagonal = np.diag(symmetric)
    if _materially_negative_diagonal(diagonal):
        return "matrix has a materially negative diagonal"
    if _offdiagonal_on_a_zero_diagonal(symmetric, diagonal <= 0.0):
        return "matrix has nonzero offdiagonal entry on a zero diagonal"
    return None


def _validated_symmetric(matrix: NDArray) -> NDArray:
    """The symmetric part of a square, finite ``matrix``: the matrix itself where it is symmetric."""
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("matrix must be square")
    if not np.all(np.isfinite(values)):
        raise ValueError("matrix must be finite")
    return values if np.array_equal(values, values.T) else _symmetric_part(values)


def _equilibrate_gram(
    matrix: NDArray,
    *,
    allow_indefinite: bool = False,
    none_on_refusal: bool = False,
    validated: bool = False,
) -> tuple[NDArray, NDArray, NDArray, NDArray] | None:
    """A Gram's equilibration; a refused diagonal raises, or returns ``None`` if ``none_on_refusal``.

    The symmetric matrix it returns last is ``matrix`` itself where that is symmetric, as
    ``validated`` says it is: read only.
    """
    symmetric = matrix if validated else _validated_symmetric(matrix)
    diagonal = np.diag(symmetric)
    if allow_indefinite:
        # With r_i = max_j |A_ij|, symmetry gives |A_ij| <= sqrt(r_i r_j).
        # This bounds every scaled entry by one even on a zero diagonal.
        diagonal_scale = np.max(np.abs(symmetric), axis=1, initial=0.0)
    else:
        refusal = _diagonal_refusal(symmetric)
        if refusal is not None:
            if none_on_refusal:
                return None
            raise _IndefiniteGramError(refusal)
        diagonal_scale = np.maximum(diagonal, 0.0)
    active_columns = np.flatnonzero(diagonal_scale > 0.0)
    column_scale = np.zeros(len(diagonal))
    column_scale[active_columns] = np.sqrt(diagonal_scale[active_columns])
    if active_columns.size:
        active_scale = column_scale[active_columns]
        active_matrix = (
            symmetric
            if active_columns.size == len(diagonal)
            else symmetric[np.ix_(active_columns, active_columns)]
        )
        if allow_indefinite:
            # Dividing by the smaller scale first avoids both a rounded
            # subnormal product and premature underflow in one triangle.
            # The first quotient is bounded by sqrt(min(r_i, r_j)).
            smaller_scale = np.minimum(active_scale[:, None], active_scale[None, :])
            larger_scale = np.maximum(active_scale[:, None], active_scale[None, :])
            equilibrated = (active_matrix / smaller_scale) / larger_scale
        else:
            equilibrated = np.outer(active_scale, active_scale)
            np.divide(active_matrix, equilibrated, out=equilibrated)
    else:
        equilibrated = np.zeros((0, 0))
    return equilibrated, column_scale, active_columns, symmetric


def _null_basis(
    width: int,
    active_columns: NDArray,
    active_scale: NDArray,
    discarded_vectors: NDArray,
) -> NDArray:
    """Stack the parameter-space null basis: discarded spectral, then structural.

    The **row layout** here is a load-bearing cross-module invariant, not just
    an implementation detail of this function:

    * the discarded-spectral columns are supported only on ``active_columns``,
    * the structural columns are exact unit vectors on the inactive columns,
    * so the two blocks have **disjoint row supports** and split ``null(H)``
      orthogonally.

    ``constrained_qp._null_space_mass`` depends on exactly that.  Changing the
    row supports, or mixing the two kinds of column into shared rows, silently
    breaks that consumer's split.
    """
    pieces: list[NDArray] = []
    if discarded_vectors.shape[1]:
        discarded = np.zeros((width, discarded_vectors.shape[1]))
        if np.any(active_scale <= _MIN_RECIPROCAL_SCALE):
            discarded[active_columns, :], _ = _exact_orthogonal_columns(
                _exact_array(discarded_vectors) / _exact_array(active_scale[:, None])
            )
        else:
            discarded[active_columns, :] = discarded_vectors / active_scale[:, None]
        pieces.append(discarded)
    inactive = np.setdiff1d(np.arange(width), active_columns, assume_unique=True)
    if inactive.size:
        inactive_basis = np.zeros((width, inactive.size))
        inactive_basis[inactive, np.arange(inactive.size)] = 1.0
        pieces.append(inactive_basis)
    return np.column_stack(pieces) if pieces else np.zeros((width, 0))


def _earliest_representatives(null_vectors: NDArray, rank: int) -> NDArray | None:
    """Earliest independent representatives, read off a null basis in ``O(k^2 m)``.

    Index-order greedy selection keeps column ``j`` unless it is a linear
    combination of earlier columns — equivalently, unless some null vector has
    its last nonzero at ``j``. Eliminating the null basis from the right in
    ``O(k^2 m)`` (nullity ``k``, width ``m``) yields the exact greedy selection
    without the ``O(m^4)`` cost of prefix eigendecompositions.

    Reachability is tested by basis-free null-space leverage
    ``||P_S e_j||^2 = (N N')_jj > eps`` (matching ``sqrt(eps)`` on the
    component scale) rather than individual basis components, so the choice is
    invariant to orthogonal rotations ``N Q`` of the null basis. Each rejected
    column ``c`` is deflated via a Householder reflection mapping ``Q[:, c]``
    onto the first axis and dropping it, keeping rows orthonormal and
    basis-invariant.

    Returns ``None`` when ``null_vectors`` is non-finite or fewer than ``k``
    columns can be rejected to leave ``rank``, keeping the caller's fallback.
    """
    floor = float(np.sqrt(np.finfo(float).eps)) ** 2

    def latest_reachable(leverage: NDArray) -> int | None:
        # the LATEST column the null space still reaches: the earliest-column
        # convention, decided on a quantity the basis cannot move
        reachable = np.flatnonzero(leverage > floor)
        return int(reachable[-1]) if reachable.size else None

    return _householder_null_selection(null_vectors, rank, latest_reachable)


def _householder_null_selection(
    null_vectors: NDArray, rank: int, choose: Callable[[NDArray], int | None]
) -> NDArray | None:
    """Reject one column per null direction, each the one ``choose`` picks from the null-space leverage.

    ``choose`` reads the leverage of the columns not yet rejected and returns
    the position of the one to reject among them, or ``None`` to stop.
    Rejecting column ``c`` leaves ``{v in S : v_c = 0}``: a Householder
    reflection maps ``Q[:, c]`` onto the first axis, which is dropped, so the
    rows stay orthonormal and the next leverage is the column norms.  ``None``
    when the scan cannot reject a column for every null direction.
    """
    width, nullity = null_vectors.shape
    if nullity == 0:
        return np.arange(width, dtype=int)
    basis = np.array(null_vectors.T, dtype=float)
    if not np.all(np.isfinite(basis)):
        return None

    rejected: list[int] = []
    remaining = np.ones(width, dtype=bool)
    for _step in range(nullity):
        if basis.shape[0] == 0:
            break
        columns = np.flatnonzero(remaining)
        if columns.size == 0:
            break
        position = choose(np.einsum("ij,ij->j", basis[:, columns], basis[:, columns]))
        if position is None:
            break
        chosen = int(columns[position])
        rejected.append(chosen)
        remaining[chosen] = False

        direction = basis[:, chosen].copy()
        norm = float(np.linalg.norm(direction))
        if norm <= 0.0:
            break
        direction[0] += float(np.copysign(norm, direction[0] if direction[0] != 0.0 else 1.0))
        reflector_norm = float(np.linalg.norm(direction))
        if reflector_norm > 0.0:
            direction /= reflector_norm
            basis = basis - 2.0 * np.outer(direction, direction @ basis)
        basis = basis[1:]

    if len(rejected) != nullity:
        return None
    keep = np.setdiff1d(np.arange(width), np.asarray(rejected, dtype=int))
    return keep if keep.size == rank else None


# A fallback pivot may carry this fraction of the largest null-space share
# available, measured on the ``sqrt(leverage)`` scale so the constant keeps the
# meaning it had when the rule read components directly.  See
# ``_leverage_pivot_representatives`` for why it is not 1.
_PIVOT_THRESHOLD = 0.5


def _leverage_pivot_representatives(null_vectors: NDArray, rank: int) -> NDArray | None:
    """Choose conditioned representatives using basis-invariant null-space leverage.

    Rejecting columns by null-space leverage ``diag(N @ N.T)`` (invariant to
    orthogonal rotations ``N Q``) and deflating each rejected column ``c`` with
    a Householder reflection onto ``{v in S : v_c = 0}`` keeps every step
    basis-invariant, orthonormal, and ``O(k^2 m)`` in the nullity ``k``.

    Leverage at or below ``_EPS`` is zeroed as noise. Among columns reaching
    ``(_PIVOT_THRESHOLD**2) * max(leverage)`` (``_PIVOT_THRESHOLD`` on the
    ``sqrt(leverage)`` scale), the latest is rejected, preserving index order
    where conditioning allows and breaking exact alias ties to the latest
    column. Greedy selection need not attain ``_achievable_amplification``;
    ``_conditioned_representatives`` compares this against the earliest choice.
    Returns ``None`` if ``null_vectors`` is non-finite, no column exceeds
    ``_EPS``, or fewer than ``k`` columns can be rejected to leave ``rank``.
    """

    def largest_share(leverage: NDArray) -> int | None:
        # Leverage is a diagonal of a projector, so it lives in [0, 1] and a
        # column the null space does not reach at all sits at machine dust.
        leverage[leverage <= _EPS] = 0.0
        peak = float(leverage.max(initial=0.0))
        if peak <= 0.0:
            return None
        return int(np.flatnonzero(leverage >= (_PIVOT_THRESHOLD**2) * peak)[-1])

    return _householder_null_selection(null_vectors, rank, largest_share)


def _selection_amplification(null_vectors: NDArray, keep: NDArray) -> float:
    """How much worse than the retained subspace itself a selection is.

    Split the rows of the null basis ``N`` -- orthonormal columns, so
    ``N.T @ N = I`` -- into the REJECTED rows ``N_R`` and the KEPT rows ``N_K``.
    Then ``N_R.T N_R = I - N_K.T N_K`` gives

        (N_R.T N_R)^-1 - I = (N_K N_R^-1).T (N_K N_R^-1),

    so ``1 / sigma_min(N_R)**2 == 1 + ||N_K N_R^-1||_2**2`` identically, and the
    selected block inherits

        sigma_min(X[:, keep]) >= sigma_rank(X) * sigma_min(N_R).

    The returned ``1 / sigma_min(N_R)`` is therefore the factor by which the
    CHOICE OF REPRESENTATIVES multiplies the condition number the retained
    subspace already has.  It is a property of the selection alone, which is
    why it sees what no test against the rank cutoff can: a block may sit
    comfortably above the cutoff that decided the rank -- not deficient by that
    standard, and accepted by Cholesky -- while still being the worst basis
    available for the subspace it spans.

    Verified over 400 random rank-deficient blocks: the identity holds to
    2.37e-13 relative, and the tightest observed
    ``sigma_min(X_keep) / (sigma_rank(X) * sigma_min(N_R))`` was 1.000002, so
    the bound is attained rather than merely true.
    """
    width = null_vectors.shape[0]
    rejected = np.setdiff1d(np.arange(width), keep)
    if rejected.size == 0:
        return 1.0
    spectrum = np.linalg.svd(null_vectors[rejected, :], compute_uv=False)
    smallest = float(np.min(spectrum)) if spectrum.size else 0.0
    return float("inf") if smallest <= 0.0 else 1.0 / smallest


def _achievable_amplification(width: int, nullity: int) -> float:
    """``sqrt(1 + k*(m-k))``, the amplification a rank-revealing choice reaches.

    The largest-volume ``k x k`` submatrix of a null basis with orthonormal
    columns has ``|N_K N_R^-1|`` bounded entrywise by 1 -- otherwise a swap
    would increase the volume -- so its spectral norm is at most
    ``sqrt(k*(m-k))`` and, by the identity in ``_selection_amplification``, its
    amplification is at most ``sqrt(1 + k*(m-k))``.  A selection worse than
    that is worse than one that provably exists, which makes this the natural
    place to stop trusting index order, rather than a tuned constant.
    """
    return float(np.sqrt(1.0 + float(nullity) * float(width - nullity)))


def _principal_block_condition(equilibrated: NDArray, keep: NDArray) -> float:
    """Condition of the principal block a selection actually hands to the solver.

    This is the matrix that gets factorised and then solved against, so it is
    the quantity a selection should be judged on.  ``_selection_amplification``
    bounds it from one side only, which is enough to SCREEN a selection and not
    enough to choose between two.

    Returns ``inf`` when the block will not factorise, which ranks it below any
    block that will.
    """
    block = equilibrated[np.ix_(keep, keep)]
    try:
        factor = scipy.linalg.cholesky(block, lower=True, check_finite=False)
    except (np.linalg.LinAlgError, ValueError):
        return float("inf")
    pocon = scipy.linalg.get_lapack_funcs("pocon", (factor,))
    reciprocal, info = pocon(factor, float(np.linalg.norm(block, ord=1)), uplo="L")
    if info != 0 or not np.isfinite(reciprocal) or reciprocal <= 0.0:
        return float("inf")
    return float(1.0 / reciprocal)


def _principal_block_clears_cutoff(
    equilibrated: NDArray,
    keep: NDArray,
    cutoff: float,
) -> bool:
    """Whether a representative numerically clears the full block's cutoff.

    The decomposition decides ``rank`` against one matrix-wide cutoff
    ``cutoff``.  A principal block may be locally well-conditioned and still
    lose a direction against that ORIGINAL cutoff because its own spectral
    scale is smaller.  Handing such a block to Cholesky would make the solve
    rank deficient under the policy that selected it.

    A bare Cholesky of ``B - cutoff * I`` is not a strict floating-point test:
    DPOTRF is backward stable, so it may succeed when the shifted matrix is
    semidefinite.  That happened at exact equality on a two-column public-path
    fixture, with a spurious final diagonal around ``1e-8``.

    Compute only the smallest symmetric eigenvalue and require it to clear the
    cutoff by a backward-error allowance.  Symmetric eigensolvers are
    backward stable to ``O(m * eps * ||B||)``; the factor 64 deliberately makes
    the boundary band conservative and also covers forming and slicing the
    principal block.  This is a NUMERICAL certificate, not a claim that the
    returned eigenvalue is exact.  Equality, values below the cutoff, and
    values too close to distinguish all keep the spectral representation.
    """
    if not np.isfinite(cutoff) or cutoff < 0.0:
        return False
    block = equilibrated[np.ix_(keep, keep)]
    scale = max(
        float(np.linalg.norm(block, ord=np.inf)),
        abs(cutoff),
        np.finfo(float).tiny,
    )
    allowance = 64.0 * max(1, len(keep)) * _EPS * scale
    try:
        smallest = float(
            scipy.linalg.eigvalsh(
                block,
                subset_by_index=[0, 0],
                check_finite=False,
            )[0]
        )
    except (np.linalg.LinAlgError, ValueError):
        return False
    return bool(np.isfinite(smallest) and smallest > cutoff + allowance)


def _compact_factor_qr(
    spectral_factor: NDArray,
    keep: NDArray,
) -> tuple[NDArray, NDArray] | None:
    """Return a canonical thin QR for one factor-space representative.

    ``spectral_factor = diag(s) @ Vh`` is left-orthogonally equivalent to the
    equilibrated observation factor but has at most ``width`` rows.  A QR of
    its selected columns therefore recovers the representative geometry
    without another decomposition whose error or cost scales with the
    observation count.

    QR leaves the signs of corresponding columns of ``Q`` and rows of ``R``
    arbitrary.  Canonicalise them here so ``diag(R)`` is positive.  Then
    ``R.T`` is a conventional lower Cholesky factor satisfying
    ``R.T @ R == spectral_factor[:, keep].T @ spectral_factor[:, keep]`` up to
    the backward error of this width-bounded QR.
    """
    compact = spectral_factor[:, keep]
    try:
        compact_left, upper = scipy.linalg.qr(
            compact,
            mode="economic",
            check_finite=False,
        )
    except (np.linalg.LinAlgError, ValueError):
        return None
    diagonal = np.diag(upper)
    if not np.all(np.isfinite(upper)) or np.any(diagonal == 0.0):
        return None
    row_signs = np.where(diagonal < 0.0, -1.0, 1.0)
    compact_left = compact_left * row_signs
    upper = row_signs[:, None] * upper
    return compact_left, upper


def _triangular_gram_condition(upper: NDArray) -> float:
    """Condition of the Gram represented by a compact factor's upper ``R``.

    The representative solve uses ``L = R.T``.  Estimate the condition from
    that same factor rather than forming a Gram over all observation rows.
    Only the matrix norm needs an explicit product, and its dot products have
    length ``rank <= width``.
    """
    lower = upper.T
    compact_gram = lower @ lower.T
    matrix_norm = float(np.linalg.norm(compact_gram, ord=1))
    if not np.isfinite(matrix_norm) or matrix_norm <= 0.0:
        return float("inf")
    pocon = scipy.linalg.get_lapack_funcs("pocon", (lower,))
    reciprocal, info = pocon(lower, matrix_norm, uplo="L")
    if info != 0 or not np.isfinite(reciprocal) or reciprocal <= 0.0:
        return float("inf")
    return float(1.0 / reciprocal)


def _factor_representative_clears_cutoff(
    spectral_factor: NDArray,
    keep: NDArray,
    *,
    largest_singular_value: float,
    smallest_retained_singular_value: float,
    cutoff: float,
    amplification: float,
) -> bool:
    """Certify a representative in the factor SVD's own coordinates.

    Let the authoritative computed rank-``r`` factor be

    ``F_r = U_r diag(s[:r]) Vh[:r]``

    and let ``N = Vh[r:].T`` be its null basis.  Splitting ``N`` into rows for
    the kept and rejected columns gives the identity documented by
    :func:`_selection_amplification`, hence

    ``sigma_min(F[:, keep]) >= s[r - 1] / amplification``.

    The full factor can only improve that bound: its discarded left-singular
    coordinates add a positive-semidefinite term to the selected Gram.  The
    first test below therefore stays entirely on the singular scale already
    used to compute ``cutoff`` and needs no Gram formation.

    When that bound is inconclusive, assess the candidate in a COMPACT spectral
    factor ``diag(s) @ Vh``.  It has at most ``width`` rows regardless of the
    observation count, so it cannot inherit the ``O(n * eps)`` accumulation of
    ``F.T @ F``.  The compact product is not exact either: a length-``q`` dot
    product has componentwise error bounded by ``gamma_q``.  ``q + 4`` covers
    scaling the right vectors as well as the multiply/accumulate, and the
    positive absolute product turns that into a spectral-norm formation bound.
    The ordinary principal-block certificate then adds its own eigensolver
    backward-error allowance.

    No SVD is performed here.  ``spectral_factor``, the singular values and the
    null-space amplification all come from work the deficient factor path
    already performed.
    """
    if (
        not np.isfinite(cutoff)
        or cutoff < 0.0
        or not np.isfinite(amplification)
        or amplification <= 0.0
    ):
        return False

    singular_scale = max(
        abs(largest_singular_value),
        abs(cutoff),
        np.finfo(float).tiny,
    )
    singular_allowance = 64.0 * spectral_factor.shape[1] * _EPS * singular_scale
    lower_bound = smallest_retained_singular_value / amplification
    if np.isfinite(lower_bound) and lower_bound > cutoff + singular_allowance:
        return True

    compact = spectral_factor[:, keep]
    compact_gram = compact.T @ compact
    absolute_gram = np.abs(compact).T @ np.abs(compact)
    operations = compact.shape[0] + 4
    operation_error = operations * _EPS
    if operation_error >= 0.5:
        return False
    gamma = operation_error / (1.0 - operation_error)
    formation_allowance = (gamma / (1.0 - gamma)) * float(np.linalg.norm(absolute_gram, ord=np.inf))
    if not np.isfinite(formation_allowance):
        return False
    return _principal_block_clears_cutoff(
        compact_gram,
        np.arange(len(keep), dtype=int),
        cutoff**2 + formation_allowance,
    )


def _conditioned_representatives(
    null_vectors: NDArray,
    rank: int,
    block_condition: Callable[[NDArray], float] | None = None,
    *,
    block_admissible: Callable[[NDArray, float], bool] | None = None,
    maximum_condition: float | None = None,
) -> NDArray | None:
    """Earliest representatives, unless index order costs more than it may.

    The earliest rule is a labelling convention -- it decides which of a set of
    aliased columns carries the reproducible zero -- and it is chosen blind to
    conditioning.  Where the earliest independent columns happen to be two
    near-duplicates, that convention is paid for in every downstream solve: the
    block is positive definite, Cholesky accepts it, its smallest eigenvalue is
    above the cutoff that decided the rank, and it is still the worst basis for
    its own span.

    So the convention is kept and screened by ``_selection_amplification``
    (which costs ``O(k^3)`` in the nullity and bounds
    ``sigma_min(X[:, keep]) >= sigma_rank(X) * sigma_min(N_R)``). Because
    ``sigma_max`` also varies with the column choice, exceeding
    ``_achievable_amplification`` triggers the alternative search rather than
    deciding it: when ``block_condition`` is given, the alternative is taken
    only if its actual principal-block condition is strictly smaller; otherwise
    the amplification bound decides (documented as weaker).

    ``maximum_condition`` is the absolute backstop after that relative choice.
    Picking the better of two representative blocks does not make either one
    usable: where the retained subspace itself sits near the rank boundary,
    both may be catastrophically conditioned even though Cholesky accepts
    them. In that case ``None`` tells the caller to keep the spectral
    decomposition rather than replace it with an unstable coefficient basis.
    A maximum requires ``block_condition`` (raising ``ValueError`` otherwise)
    because null-space amplification alone cannot certify one principal block.

    ``block_admissible`` is a stricter postcondition owned by the caller's
    decomposition policy.  Production uses it to require the ORIGINAL
    full-matrix rank cutoff, which a local condition cannot encode.  It
    receives the candidate and its cached null-space amplification so the
    factor path can stay in the SVD coordinates that decided its rank.  An
    inadmissible earliest candidate triggers the same existing alternative
    search; condition then chooses only among admissible candidates, so a safe
    representative is not discarded merely because an unsafe one had the
    lower local condition.
    """
    if maximum_condition is not None and block_condition is None:
        raise ValueError("maximum_condition requires a block_condition scorer")

    amplifications: dict[tuple[int, ...], float] = {}
    conditions: dict[tuple[int, ...], float] = {}
    admissibility: dict[tuple[int, ...], bool] = {}

    def amplification(keep: NDArray) -> float:
        key = tuple(int(index) for index in keep)
        if key not in amplifications:
            amplifications[key] = _selection_amplification(null_vectors, keep)
        return amplifications[key]

    def condition(keep: NDArray) -> float:
        key = tuple(int(index) for index in keep)
        if key not in conditions:
            assert block_condition is not None
            conditions[key] = float(block_condition(keep))
        return conditions[key]

    def admissible(keep: NDArray) -> bool:
        key = tuple(int(index) for index in keep)
        if key not in admissibility:
            admissibility[key] = (
                True
                if block_admissible is None
                else bool(block_admissible(keep, amplification(keep)))
            )
        return admissibility[key]

    earliest = _earliest_representatives(null_vectors, rank)
    if earliest is None:
        return None
    earliest_amplification = amplification(earliest)
    selected = earliest
    if not admissible(earliest) or earliest_amplification > _achievable_amplification(
        *null_vectors.shape
    ):
        alternative = _leverage_pivot_representatives(null_vectors, rank)
        if alternative is not None and not np.array_equal(alternative, earliest):
            candidates = [
                candidate for candidate in (earliest, alternative) if admissible(candidate)
            ]
            if not candidates:
                return None
            selected = candidates[0]
            if len(candidates) == 2:
                if block_condition is not None:
                    selected = (
                        alternative if condition(alternative) < condition(earliest) else earliest
                    )
                elif amplification(alternative) < earliest_amplification:
                    selected = alternative

    if not admissible(selected):
        return None
    if maximum_condition is not None and not condition(selected) <= maximum_condition:
        return None
    return selected


def try_decompose_verified_spd_gram(
    matrix: NDArray,
    *,
    policy: RankPolicy = SHARED_RANK_POLICY,
    residual_tol: float = 1e-6,
) -> RankDecomposition | None:
    """Return a conservative full-rank Cholesky decomposition or ``None``.

    This is a fast path for coefficient systems already expected to be
    positive definite.  It uses the shared Gram equilibration, but accepts the
    factor only when every column is structurally active and LAPACK's
    reciprocal condition estimate remains above the stricter factor-scale
    rank tolerance.  Ambiguous systems must use :func:`decompose_gram`.
    """

    if not isinstance(policy, RankPolicy):
        raise TypeError("policy must be a RankPolicy")
    if (
        isinstance(residual_tol, bool)
        or not isinstance(residual_tol, int | float)
        or not np.isfinite(residual_tol)
        or residual_tol <= 0.0
    ):
        raise ValueError("residual_tol must be finite and positive")
    try:
        equilibration = _equilibrate_gram(matrix)
    except (ValueError, np.linalg.LinAlgError):
        return None
    assert equilibration is not None  # a refusal raises unless none_on_refusal
    equilibrated, column_scale, active_columns, _ = equilibration
    width = len(column_scale)
    if width == 0 or len(active_columns) != width:
        return None
    try:
        factor = scipy.linalg.cholesky(equilibrated, lower=True, check_finite=False)
        matrix_norm = float(np.linalg.norm(equilibrated, ord=1))
        pocon = scipy.linalg.get_lapack_funcs("pocon", (factor,))
        reciprocal_condition, info = pocon(factor, matrix_norm, uplo="L")
        if (
            info != 0
            or not np.isfinite(reciprocal_condition)
            or reciprocal_condition <= policy.factor_rcond
        ):
            return None
        probe = np.arange(1.0, width + 1.0)
        solved = scipy.linalg.cho_solve((factor, True), probe, check_finite=False)
        residual = np.linalg.norm(equilibrated @ solved - probe) / max(
            np.linalg.norm(probe),
            np.finfo(float).tiny,
        )
        if not np.isfinite(residual) or residual > residual_tol:
            return None
    except (ValueError, np.linalg.LinAlgError):
        return None

    log_pdet = 2.0 * float(np.sum(np.log(np.diag(factor)))) + 2.0 * float(
        np.sum(np.log(column_scale))
    )
    null = _null_basis(
        width,
        active_columns,
        column_scale,
        np.zeros((width, 0)),
    )
    return RankDecomposition(
        policy_version=policy.version,
        method="cholesky",
        column_scale=_freeze(column_scale),
        active_columns=_freeze(active_columns, dtype=int),
        rank=width,
        pre_truncation_condition=float(np.sqrt(1.0 / reciprocal_condition)),
        cutoff=policy.gram_rcond * matrix_norm,
        rank_truncated=False,
        used_svd_fallback=False,
        resolution_limited=False,
        log_pdet=log_pdet,
        cholesky_factor=_frozen_factor(factor),
        parameter_null_basis=_freeze(null),
        structural_aliases=_freeze(np.zeros(width, dtype=bool), dtype=bool),
    )


def _scaled_subspace_logdet(coordinates: NDArray) -> float:
    """Return ``log(det(coordinates.T @ coordinates))`` across extreme row scales."""
    width = coordinates.shape[1]
    if width == 0:
        return 0.0

    # Ordinary QR/SVD only provides absolute accuracy.  DGEJSV's 'F' mode
    # applies full row and column pivoting so diagonal scaling cannot erase a
    # genuine retained direction.  Ask for the unrestricted singular-value
    # range because rank has already been decided in equilibrated coordinates.
    singular_values, _, _, scaling, _, info = scipy.linalg.lapack.dgejsv(
        np.asfortranarray(coordinates),
        joba=2,  # 'F': full-pivoting, high-relative-accuracy preprocessing
        jobu=3,  # 'N': singular values only
        jobv=3,  # 'N': singular values only
        jobr=0,  # 'N': do not truncate the requested singular-value range
    )
    if info != 0:
        raise np.linalg.LinAlgError(f"high-accuracy retained SVD failed with info={info}")
    if np.any(singular_values <= 0.0) or np.any(scaling[:2] <= 0.0):
        raise ValueError("retained coordinate basis is not full rank")
    log_scale = float(np.log(scaling[0]) - np.log(scaling[1]))
    return 2.0 * (float(np.sum(np.log(singular_values))) + width * log_scale)


def _retained_log_pdet(
    active_scale: NDArray,
    retained_vectors: NDArray,
    discarded_vectors: NDArray,
    retained_values: NDArray,
) -> float:
    """Return the retained pseudo-logdet without forming a coordinate Gram."""
    if retained_values.size == 0:
        return 0.0

    # V (retained) and N (discarded) form an orthogonal basis.  Jacobi's
    # complementary-minor identity gives
    #
    # det(V.T D^2 V) = det(D)^2 det(N.T D^-2 N).
    #
    # Evaluate whichever side has fewer columns; this is both cheaper and more
    # accurate for the common one-alias case.
    if np.any(active_scale <= _MIN_RECIPROCAL_SCALE):
        use_retained = retained_vectors.shape[1] <= discarded_vectors.shape[1]
        scale = _exact_array(active_scale[:, None])
        coordinates = (
            _exact_array(retained_vectors) * scale
            if use_retained
            else _exact_array(discarded_vectors) / scale
        )
        _, coordinate_logdet = _exact_orthogonal_columns(coordinates)
        if not use_retained:
            coordinate_logdet += 2.0 * float(np.sum(np.log(active_scale)))
        return coordinate_logdet + float(np.sum(np.log(np.abs(retained_values))))
    if retained_vectors.shape[1] <= discarded_vectors.shape[1]:
        coordinate_logdet = _scaled_subspace_logdet(active_scale[:, None] * retained_vectors)
    else:
        coordinate_logdet = 2.0 * float(np.sum(np.log(active_scale)))
        coordinate_logdet += _scaled_subspace_logdet(discarded_vectors / active_scale[:, None])
    return coordinate_logdet + float(np.sum(np.log(np.abs(retained_values))))


def _formation_slack(formation_error: NDArray, diagonal: NDArray) -> float:
    """A bound on ``||dE||_2``, the formation error in Jacobi-scaled coordinates.

    ``A`` is the matrix as computed, with diagonal ``d``, and ``A + dA`` the
    positive semidefinite matrix it was formed from; the caller bounds
    ``|dA_ij| <= sqrt(g_i g_j)`` with ``g = formation_error``.  Scaled by
    ``C = diag(sqrt(d))``, ``|dE_ij| <= sqrt(q_i q_j)`` with ``q = g / d``, so
    ``||dE||_2 <= ||dE||_F <= sum(q)``.  The scaling then rounds every entry
    three times (the product ``c_i c_j``, the quotient, the symmetrising
    sum), at most ``gamma_3 |E_ij|`` with ``|E_ij| <= sqrt((1 + q_i)(1 +
    q_j)) + sqrt(q_i q_j)``: ``2 gamma_3 (n + sum(q))`` more, inside
    ``gamma_6 (n + sum(q))``; the rounded square roots only rescale, a
    congruence, which keeps the signs (Sylvester's law of inertia).  Every
    operation below is nondecreasing in nonnegative operands, so it is
    accumulated outward one ``nextafter`` per rounding.
    """
    quotient = np.nextafter(formation_error / diagonal, np.inf)
    total = float(np.nextafter(math.fsum(quotient), np.inf))
    width = float(np.nextafter(diagonal.size + total, np.inf))
    scaling = float(np.nextafter(_GAMMA_6 * width, np.inf))
    return float(np.nextafter(total + scaling, np.inf))


def _up(value: float) -> float:
    """``value`` moved one float toward ``+inf``: one rounding of a bound, taken outward."""
    return float(np.nextafter(value, np.inf))


def _down(value: float) -> float:
    """``value`` moved one float toward ``-inf``."""
    return float(np.nextafter(value, -np.inf))


def _frobenius_up(values: NDArray) -> float:
    """An upper bound on ``||values||_F``, which bounds the spectral norm.

    Scaled by the largest magnitude first, so no square underflows or
    overflows; the scaled sum is correctly rounded (``math.fsum``), and the
    quotients, squares, square root and product add at most ``gamma_(size +
    4)``.
    """
    magnitude = np.abs(np.asarray(values, dtype=np.float64))
    largest = float(np.max(magnitude, initial=0.0))
    if largest == 0.0 or not math.isfinite(largest):
        return largest
    scaled = magnitude / largest
    norm = largest * math.sqrt(math.fsum((scaled * scaled).ravel()))
    return _up(norm * (1.0 + _gamma_up(magnitude.size + 4)))


def _formed_matrix_error(norm_one: float, width: int, formation_bound: float) -> float:
    """``e_mat``: a bound on ``||D^-1 H D^-1 - E||_2``, ``E`` the equilibrated matrix as computed.

    ``H`` is the exact symmetric matrix the formed one approximates and
    ``formation_bound >= ||D^-1 (G - H) D^-1||_2`` the caller's bound, with
    ``D`` from the exact square roots of ``diag G``; the computed square roots
    scale it by at most ``(1 - u)^-2 <= 1 + gamma_2``.  Equilibrating rounds
    each entry three times (symmetric part, product of scales, quotient), at
    most ``gamma_3 |E|`` entrywise, and ``|| |E| ||_2 <= ||E||_1`` for
    symmetric ``E``; the computed 1-norm, a sum of ``width`` nonnegative
    terms, is inflated by ``gamma_width``.
    """
    norm = _up(norm_one * (1.0 + _gamma_up(width)))
    rounding = _up(_gamma_up(3) * norm)
    formation = _up(formation_bound * (1.0 + _gamma_up(2)))
    return _up(rounding + formation)


def _shifted_cholesky_clears(equilibrated: NDArray, floor: float) -> bool:
    """Whether one Cholesky proves ``lambda_min(equilibrated) > floor``.

    Rump, "Verification of positive definiteness", *BIT* 46 (2006), 433-452,
    Corollary 2.4: if floating-point Cholesky of ``A~`` runs to completion,
    where ``A~`` agrees with ``A`` off the diagonal and ``a~_ii <= a_ii - c``
    with ``c >= ||Delta(A)||_2``, then ``A`` is positive definite, in any
    order of evaluation and under underflow. :func:`_lowered_diagonal` is
    that diagonal.
    """
    reduced = _lowered_diagonal(np.diag(equilibrated), floor)
    if reduced is None:
        return False
    lowered = np.array(equilibrated, dtype=np.float64, copy=True)
    np.fill_diagonal(lowered, reduced)
    try:
        scipy.linalg.cholesky(lowered, lower=True, check_finite=False)
    except (np.linalg.LinAlgError, ValueError):
        return False
    return True


def _lowered_diagonal(diagonal: NDArray, floor: float) -> NDArray | None:
    """The diagonal whose completed Cholesky proves ``lambda_min > floor``; None for no such proof.

    Rump's bound I (2006, section 3, from Theorem 2.3) is ``||Delta(A)||_2 <= gamma_(n+1) /
    (1 - gamma_(n+1)) tr(A) + n M eta``, ``M = 3 (2n + max a_ii)``, ``eta = 2**-1074``; his
    ``eps`` is the unit roundoff ``u``.  ``Delta`` grows with the diagonal, so for ``A =
    equilibrated - floor I`` the matrix's own trace and diagonal bound it. The lowered diagonal
    is rounded down by his Lemma 2.5, ``fl(d - phi |d|)`` with ``phi = u (1 + 2u)``.
    """
    width = len(diagonal)
    rounding = _gamma_up(width + 1)
    if not (rounding < 1.0 and math.isfinite(floor) and floor >= 0.0):
        return None
    if np.any(diagonal <= 0.0):
        return None
    ratio = _up(rounding / _down(1.0 - rounding))
    trace = _up(math.fsum(diagonal))
    largest = float(np.max(diagonal))
    underflow = _up(_up(width * _up(3.0 * _up(2.0 * width + largest))) * _ETA)
    allowance = _up(_up(ratio * trace) + underflow)
    shift = _up(floor + allowance)
    reduced = diagonal - shift
    return reduced - _U * (1.0 + 2.0 * _U) * np.abs(reduced)


def _negative_tolerance(eigenvalues: NDArray) -> float:
    """How far below zero the eigensolver's rounding puts a semidefinite matrix's eigenvalue."""
    largest = float(np.max(np.abs(eigenvalues), initial=0.0))
    return max(100.0 * _EPS, _eigensolver_relative_bar(len(eigenvalues))) * max(largest, 1.0)


def _smallest_eigenvalue_bound(factor: NDArray, floor: float) -> float:
    """A lower bound on ``lambda_min(L L')``: ``1 / ||L^-1||_F^2``, or a smaller one above ``floor``.

    ``|L^-1| <= M^-1``, ``M`` the comparison matrix of ``L`` (its diagonal, less the magnitudes
    off it), and ``M^-1 >= 0`` (Higham 2002, section 8.3). With ``e`` the ones vector,
    ``||L^-1||_F`` is then at most ``||M^-1 e||_2`` and ``||M^-T e||_2``: a triangular solve
    each, and the inverse is formed only where neither clears ``floor``.
    """
    comparison = np.abs(factor)
    np.negative(comparison, out=comparison)
    np.fill_diagonal(comparison, np.diag(factor))
    trtrs = scipy.linalg.get_lapack_funcs("trtrs", (comparison,))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for transposed in (0, 1):
            sums, info = trtrs(comparison, np.ones(len(factor)), lower=1, trans=transposed)
            bound = 1.0 / float(sums @ sums) if info == 0 else 0.0
            if bound > floor:
                return bound
    trtri = scipy.linalg.get_lapack_funcs("trtri", (factor,))
    inverse, info = trtri(factor, lower=1, unitdiag=0, overwrite_c=0)
    if info != 0:
        raise np.linalg.LinAlgError("triangular inverse failed during rank certification")
    return 1.0 / float(np.linalg.norm(inverse, ord="fro")) ** 2


def _indefinite_lift(norm_one: float, width: int) -> float:
    """The ``c`` of :func:`_cholesky_proves_indefinite` for a matrix of 1-norm ``norm_one``."""
    tolerance = max(100.0 * _EPS, _eigensolver_relative_bar(width)) * max(norm_one, 1.0)
    return 2.0 * (tolerance + 2.0 * width * _gamma_up(width + 1))


def _cholesky_proves_indefinite(equilibrated: NDArray) -> bool:
    """Whether a Cholesky that breaks down proves the refused negative eigenvalue is there.

    A Cholesky of ``A`` completes where ``lambda_min`` of ``A`` scaled to unit diagonal exceeds
    ``n gamma_(n+1) / (1 - gamma_(n+1))`` (Higham 2002, Theorem 10.7), so one of ``E + c I``
    that breaks down puts ``lambda_min(E)`` at most ``(1 + c)`` times that above ``-c``.
    ``c`` is twice the refusal's tolerance and that allowance together.
    """
    width = equilibrated.shape[0]
    lift = _indefinite_lift(float(np.linalg.norm(equilibrated, ord=1)), width)
    if not lift < 1.0:
        return False
    # Symmetric, so the transpose is the same matrix in the order LAPACK factors in place.
    lifted = np.array(equilibrated, copy=True).T
    lifted[np.diag_indices(width)] += lift
    potrf = scipy.linalg.get_lapack_funcs("potrf", (lifted,))
    return potrf(lifted, lower=1, clean=0, overwrite_a=1)[1] > 0


def _certified_full_rank(
    shortcut: RankDecomposition,
    equilibrated: NDArray,
    formation_bound: float,
    policy: RankPolicy,
) -> RankDecomposition | None:
    """``shortcut``, certified against its matrix's formation, or ``None`` where that is unproved."""
    return _certified_past_formation(
        shortcut,
        float(np.linalg.norm(equilibrated, ord=1)),
        lambda floor: _shifted_cholesky_clears(equilibrated, floor),
        formation_bound,
        policy,
    )


def _certified_past_formation(
    shortcut: RankDecomposition,
    matrix_norm: float,
    clears: Callable[[float], bool],
    formation_bound: float,
    policy: RankPolicy,
) -> RankDecomposition | None:
    """``shortcut``, certified where ``clears(floor)`` proves the smallest eigenvalue past a floor.

    The shortcut clears the cut for the matrix as formed; the exact one is up to ``e_mat``
    away, so only what Rump's shifted Cholesky proves past both is certified.
    """
    width = shortcut.rank
    error = _formed_matrix_error(matrix_norm, width, formation_bound)
    cut = max(policy.certification_band * policy.gram_rcond, _eigensolver_relative_bar(width))
    floor = _up(_up(cut * matrix_norm) + error)
    if not clears(floor):
        return None
    return replace(
        shortcut,
        grey_subspace={
            "certified": 1.0,
            "k": 0.0,
            "rows_read": 0.0,
            "retained": 0.0,
            "unresolved": 0.0,
            "indefinite": 0.0,
            "capped": 0.0,
            "projection_failed": 0.0,
            "cut": floor / matrix_norm,
            "error": error / matrix_norm,
        },
    )


def _full_rank_cholesky(
    equilibrated: NDArray,
    column_scale: NDArray,
    active_columns: NDArray,
    *,
    policy: RankPolicy,
    residual_tol: float,
    condition: float,
    cutoff: float,
    eigenvalues: NDArray,
) -> RankDecomposition | None:
    """The full-rank decomposition the eigendecomposition path publishes: the equilibrated Cholesky.

    ``None`` when the factor fails or does not solve a probe to
    ``residual_tol``; the caller then publishes the spectral form.
    """
    width = len(column_scale)
    rank = len(active_columns)
    structural_aliases = column_scale == 0.0
    try:
        factor = scipy.linalg.cholesky(equilibrated, lower=True, check_finite=False)
        probe = np.arange(1.0, len(active_columns) + 1.0)
        solved = scipy.linalg.cho_solve((factor, True), probe, check_finite=False)
        residual = np.linalg.norm(equilibrated @ solved - probe) / max(
            np.linalg.norm(probe), 1e-300
        )
        if residual <= residual_tol:
            log_pdet = 2.0 * float(np.sum(np.log(np.diag(factor)))) + 2.0 * float(
                np.sum(np.log(column_scale[active_columns]))
            )
            null = _null_basis(
                width,
                active_columns,
                column_scale[active_columns],
                np.zeros((len(active_columns), 0)),
            )
            return RankDecomposition(
                policy_version=policy.version,
                method="cholesky",
                column_scale=_freeze(column_scale),
                active_columns=_freeze(active_columns, dtype=int),
                rank=rank,
                pre_truncation_condition=condition,
                cutoff=cutoff,
                rank_truncated=rank < width,
                used_svd_fallback=False,
                resolution_limited=False,
                log_pdet=log_pdet,
                cholesky_factor=_frozen_factor(factor),
                parameter_null_basis=_freeze(null),
                structural_aliases=_freeze(structural_aliases, dtype=bool),
                retained_values=_freeze(eigenvalues),
            )
    except (np.linalg.LinAlgError, ValueError):
        pass
    return None


def _decompose_gram(
    matrix: NDArray,
    *,
    policy: RankPolicy = SHARED_RANK_POLICY,
    residual_tol: float = 1e-6,
    fallback_factor: NDArray | None = None,
    allow_indefinite: bool = False,
    omit_uncertifiable: bool = False,
    psd_by_construction: bool = False,
    formation_error: NDArray | None = None,
    spectrum: dict | None = None,
    formation_bound: float | None = None,
    shortcut_only: bool = False,
    validated: bool = False,
) -> RankDecomposition | None:
    """Equilibrate and decompose a symmetric positive-semidefinite matrix.

    ``shortcut_only`` returns ``None`` wherever the Cholesky full-rank
    shortcut does not return, before any eigendecomposition
    (:func:`decompose_symmetric_deflated`'s first step).
    ``formation_bound`` and ``validated``: see :func:`decompose_gram`.

    ``spectrum``, when given, receives the equilibrated matrix's eigenpairs
    whenever they are computed (``values``, ``vectors`` and the ``active``
    columns), for a caller that goes on to decompose the same matrix
    (:func:`decide_data_rank`).

    ``omit_uncertifiable`` is a pure optimization hint, never a semantic one:
    when it is set this may return ``None`` instead of a decomposition that
    :func:`needs_factor_certification` would have rejected anyway.  It is
    permitted to return a decomposition in that case too, so the caller still
    owns the predicate -- see :func:`decompose_gram_if_authoritative`.
    ``psd_by_construction`` (only with ``omit_uncertifiable``) returns
    ``None`` where a materially negative eigenvalue would otherwise raise:
    see :func:`decompose_gram_if_authoritative`.  ``formation_error``: see
    :func:`decompose_gram`.
    """
    # A materially negative diagonal is a negative Rayleigh quotient ``e_k' M
    # e_k``, so the same rounding of a semidefinite Gram as a negative
    # eigenvalue past the eigensolver's resolution; so is a diagonal taken as
    # zero beside a row that is not.
    equilibration = _equilibrate_gram(
        matrix,
        allow_indefinite=allow_indefinite,
        none_on_refusal=omit_uncertifiable and psd_by_construction,
        validated=validated,
    )
    if equilibration is None:
        return None
    equilibrated, column_scale, active_columns, symmetric = equilibration
    width = len(column_scale)
    structural_aliases = column_scale == 0.0
    if active_columns.size == 0:
        return RankDecomposition(
            policy_version=policy.version,
            method="empty",
            column_scale=_freeze(column_scale),
            active_columns=_freeze(active_columns, dtype=int),
            rank=0,
            pre_truncation_condition=float("inf"),
            cutoff=0.0,
            rank_truncated=width > 0,
            used_svd_fallback=False,
            resolution_limited=False,
            log_pdet=0.0,
            parameter_null_basis=_freeze(np.eye(width)),
            structural_aliases=_freeze(structural_aliases, dtype=bool),
            retained_values=_freeze(np.array([])),
        )

    factor = None
    if not allow_indefinite:
        try:
            # Column-major, so each LAPACK call reads it without a copy of its own.
            factor = np.asfortranarray(
                scipy.linalg.cholesky(equilibrated, lower=True, check_finite=False)
            )
            matrix_norm = float(np.linalg.norm(equilibrated, ord=1))
            # This shortcut returns *full* rank without running `eigh`, so its
            # threshold has to dominate the cutoff `eigh` would have applied,
            # or the two paths disagree on the same matrix.  `certification_band
            # * gram_rcond` is 32 eps and used to dominate a cutoff of eps
            # outright; against a cutoff floored at `n eps` it stops dominating
            # at width 32, so the bar is taken here too.  `matrix_norm` is the
            # 1-norm and `||A||_1 >= ||A||_2 = max|w|` for symmetric `A`, so
            # clearing this clears the spectral cutoff a fortiori.
            full_rank_floor = (
                max(
                    policy.certification_band * policy.gram_rcond,
                    _eigensolver_relative_bar(len(active_columns)),
                )
                * matrix_norm
            )
            min_eigenvalue_lower_bound = _smallest_eigenvalue_bound(factor, full_rank_floor)
            if min_eigenvalue_lower_bound > full_rank_floor:
                pocon = scipy.linalg.get_lapack_funcs("pocon", (factor,))
                reciprocal_condition, info = pocon(factor, matrix_norm, uplo="L")
                probe = np.arange(1.0, len(active_columns) + 1.0)
                solved = scipy.linalg.cho_solve((factor, True), probe, check_finite=False)
                residual = np.linalg.norm(equilibrated @ solved - probe) / max(
                    np.linalg.norm(probe), 1e-300
                )
                if residual <= residual_tol:
                    log_pdet = 2.0 * float(np.sum(np.log(np.diag(factor)))) + 2.0 * float(
                        np.sum(np.log(column_scale[active_columns]))
                    )
                    null = _null_basis(
                        width,
                        active_columns,
                        column_scale[active_columns],
                        np.zeros((len(active_columns), 0)),
                    )
                    shortcut = RankDecomposition(
                        policy_version=policy.version,
                        method="cholesky",
                        column_scale=_freeze(column_scale),
                        active_columns=_freeze(active_columns, dtype=int),
                        rank=len(active_columns),
                        pre_truncation_condition=float(
                            np.sqrt(1.0 / reciprocal_condition)
                            if info == 0
                            and np.isfinite(reciprocal_condition)
                            and reciprocal_condition > 0.0
                            else np.sqrt(matrix_norm / min_eigenvalue_lower_bound)
                        ),
                        # The same floored relative factor the spectral path
                        # cuts on, so the field means one thing whichever
                        # branch produced the decomposition.  Informational
                        # here -- this branch never truncates.
                        cutoff=max(
                            policy.gram_rcond,
                            _eigensolver_relative_bar(len(active_columns)),
                        )
                        * matrix_norm,
                        rank_truncated=len(active_columns) < width,
                        used_svd_fallback=False,
                        resolution_limited=False,
                        log_pdet=log_pdet,
                        cholesky_factor=_frozen_factor(factor),
                        parameter_null_basis=_freeze(null),
                        structural_aliases=_freeze(structural_aliases, dtype=bool),
                    )
                    if formation_bound is None:
                        return shortcut
                    certified = _certified_full_rank(
                        shortcut, equilibrated, float(formation_bound), policy
                    )
                    if certified is not None:
                        return certified
        except (np.linalg.LinAlgError, ValueError):
            pass
    if shortcut_only:
        return None
    if (
        factor is None
        and not allow_indefinite
        and formation_error is None
        and _cholesky_proves_indefinite(equilibrated)
    ):
        if omit_uncertifiable and psd_by_construction:
            return None
        raise _IndefiniteGramError(
            "matrix is materially indefinite (its equilibrated Cholesky factorization breaks down)"
        )

    eigenvalues, eigenvectors = np.linalg.eigh(equilibrated)
    if spectrum is not None:
        spectrum.update(values=eigenvalues, vectors=eigenvectors, active=active_columns)
    raw_eigenvalues = eigenvalues
    max_eigenvalue = max(float(eigenvalues[-1]), 0.0)
    max_abs_eigenvalue = float(np.max(np.abs(eigenvalues), initial=0.0))
    # Floored at the same bar as the cutoff, for the same reason: a matrix may
    # not be REFUSED as indefinite over a quantity `eigh` cannot resolve.  The
    # 100 eps constant predates the bar and is inert against it up to width
    # 100; past that the bar governs, and the direction it admits is then
    # dropped by the cutoff below, which is the coherent outcome rather than a
    # raise.  Widening only -- nothing that raised on a resolved negative
    # eigenvalue stops raising.
    #
    # It is also inert on the `allow_indefinite=True` side, which is worth
    # SHOWING rather than asserting because widening a definiteness test looks
    # like it should flip semantics.  `eigenvalues[0]` is the MINIMUM, so
    # admitting it means every negative eigenvalue satisfies `|w| <= n eps *
    # max(max_abs, 1)`; some equilibrated entry has magnitude one, so
    # `max_abs >= 1` and that factor is just `max_abs`. Every such eigenvalue
    # is therefore at or under the cutoff below and is dropped under either
    # semantics.  Nothing retained as indefinite stops being retained.
    negative_tolerance = _negative_tolerance(eigenvalues)
    materially_indefinite = bool(eigenvalues[0] < -negative_tolerance)
    # That bar is the eigensolver's alone.  A caller whose matrix is
    # semidefinite by construction also bounds how far forming it moved it
    # (``formation_error``); by Weyl's inequality a negative eigenvalue inside
    # the two together is that rounding, and the matrix is taken as the
    # semidefinite one it was formed from.  Only a matrix that raised here
    # before reaches this, so every decomposition returned before is unchanged.
    formation_limited = False
    if materially_indefinite and formation_error is not None and not allow_indefinite:
        slack = _formation_slack(
            np.asarray(formation_error, dtype=np.float64)[active_columns],
            np.diag(symmetric)[active_columns],
        )
        formation_limited = bool(
            -eigenvalues[0] <= np.nextafter(negative_tolerance + slack, np.inf)
        )
        materially_indefinite = not formation_limited
    if not allow_indefinite and materially_indefinite:
        if omit_uncertifiable and psd_by_construction:
            return None
        raise _IndefiniteGramError(
            "matrix is materially indefinite "
            f"(min equilibrated eigenvalue={eigenvalues[0]:.3e}, "
            f"scale={max_abs_eigenvalue:.3e})"
        )
    psd_semantics = not materially_indefinite
    if psd_semantics:
        # This still touches every negative eigenvalue; what it can no longer
        # do is *decide* one.  Beneath the cutoff below -- now the eigensolver's
        # bar -- clipping to `0.0` drops the direction and so does comparing
        # `|w|`, so the outcome is the same on either sign, which is the whole
        # of issue #356.  The only place the clip changes an outcome is on a
        # negative eigenvalue *above* the bar, where the negativity is resolved
        # and clipping is Higham's projection onto the PSD cone -- exactly the
        # case projection is for.  See `_eigensolver_relative_bar`.
        eigenvalues = np.maximum(eigenvalues, 0.0)
        max_abs_eigenvalue = max_eigenvalue
    # `gram_rcond` is the normal-equation boundary; the bar is what `eigh`
    # can resolve.  A cut beneath the bar does not decide rank, it decides the
    # sign of round-off -- so the boundary is FLOORED at the bar rather than
    # replaced by it, and a coarser `gram_rcond` would still win.
    cutoff = (
        max(policy.gram_rcond, _eigensolver_relative_bar(len(active_columns))) * max_abs_eigenvalue
    )
    if formation_limited:
        # The exact matrix has no negative eigenvalue, so this one's magnitude
        # is a lower bound on the formation error: within this matrix an
        # eigenvalue no larger is unresolved whichever its sign and drops on
        # both.  Across matrices the rank still follows the sign: a residue of
        # the same size that lands positive never reaches this branch and is
        # kept at the policy cutoff, as before and as every other Gram
        # decomposition keeps it.  Flooring the cutoff at the formation bound
        # for both signs would end that, but the bound is a worst case (2.5e-8
        # against a measured 5.9e-12 on the freMTPL2 fit it was derived for):
        # it would drop resolvable directions that callers without the bound,
        # the PIRLS whose system a cached trial re-solves among them, keep.
        cutoff = max(cutoff, -float(raw_eigenvalues[0]))
    retained_mask = eigenvalues > cutoff if psd_semantics else np.abs(eigenvalues) > cutoff
    rank = int(np.count_nonzero(retained_mask))
    positive = np.abs(eigenvalues[np.abs(eigenvalues) > 0.0])
    condition = (
        float(np.sqrt(max_abs_eigenvalue / np.min(positive)))
        if positive.size and max_abs_eigenvalue > 0.0
        else float("inf")
    )

    if rank == len(active_columns) and np.all(eigenvalues > 0.0):
        full = _full_rank_cholesky(
            equilibrated,
            column_scale,
            active_columns,
            policy=policy,
            residual_tol=residual_tol,
            condition=condition,
            cutoff=cutoff,
            eigenvalues=eigenvalues,
        )
        if full is not None:
            return full

    # Normal equations cannot distinguish an exact active-column alias from a
    # full-rank factor direction whose squared singular value rounded to zero.
    # Structural zero columns were removed above; every other PSD truncation
    # therefore needs observation-factor certification when one is available.
    #
    # Hoisted above the subspace construction on purpose: it reads only the
    # spectrum, and it is the last field the certification predicate needs.
    resolution_limited = bool(
        (psd_semantics and rank < len(active_columns))
        or np.any((np.abs(raw_eigenvalues) > 0.0) & ~retained_mask)
        or (fallback_factor is not None and decompose_factor(fallback_factor).rank > rank)
    )
    # Everything past this point -- two width-by-rank bases, the null basis,
    # the retained pseudo-determinant, the representative selection and its
    # Cholesky -- exists only to be read off the returned decomposition.  Both
    # returns below are reached with the ``rank``, ``width``,
    # ``pre_truncation_condition`` and ``resolution_limited`` computed above,
    # and neither reports ``qr_svd``, so the predicate settles here exactly as
    # it would on the finished object.  When it says the caller must certify
    # against the observation factor, none of that work can be read back.
    if omit_uncertifiable and _certification_required(
        method="gram_eigh",
        active_width=int(active_columns.size),
        rank=rank,
        pre_truncation_condition=condition,
        resolution_limited=resolution_limited,
        policy=policy,
    ):
        return None
    retained_vectors = eigenvectors[:, retained_mask]
    discarded_vectors = eigenvectors[:, ~retained_mask]
    solution_basis = np.zeros((width, rank))
    estimable_basis = np.zeros((width, rank))
    active_scale = column_scale[active_columns]
    solution_basis[active_columns, :] = retained_vectors / active_scale[:, None]
    estimable_basis[active_columns, :] = retained_vectors * active_scale[:, None]
    null = _null_basis(width, active_columns, active_scale, discarded_vectors)
    retained_values = eigenvalues[retained_mask]
    log_pdet = (
        2.0 * float(np.sum(np.log(active_scale))) + float(np.sum(np.log(np.abs(retained_values))))
        if rank == width
        else _retained_log_pdet(
            active_scale,
            retained_vectors,
            discarded_vectors,
            retained_values,
        )
    )
    if psd_semantics and 0 < rank < len(active_columns):
        # Choose the earliest original-coordinate representative whose
        # principal system has the certified rank. This gives exact aliases a
        # reproducible zero coefficient while estimability still uses the true
        # spectral null space above.  The selection is read off the null basis
        # this decomposition has already computed -- `_earliest_representatives`
        # documents why eliminating it from the right gives the same columns as
        # walking prefixes, without an eigendecomposition per candidate, and
        # `_conditioned_representatives` documents when index order is too
        # expensive a convention to keep.
        selected_local_array = _conditioned_representatives(
            discarded_vectors,
            rank,
            block_condition=lambda keep: _principal_block_condition(equilibrated, keep),
            block_admissible=lambda keep, _amplification: _principal_block_clears_cutoff(
                equilibrated,
                keep,
                cutoff,
            ),
            maximum_condition=policy.severe_condition,
        )
        if selected_local_array is not None:
            representative_columns = active_columns[selected_local_array]
            representative = equilibrated[np.ix_(selected_local_array, selected_local_array)]
            try:
                representative_factor = scipy.linalg.cholesky(
                    representative, lower=True, check_finite=False
                )
                representative_basis = np.zeros((width, rank))
                representative_basis[representative_columns, np.arange(rank)] = (
                    1.0 / column_scale[representative_columns]
                )
                representative_aliases = np.ones(width, dtype=bool)
                representative_aliases[representative_columns] = False
                return RankDecomposition(
                    policy_version=policy.version,
                    method="pivoted_cholesky",
                    column_scale=_freeze(column_scale),
                    active_columns=_freeze(representative_columns, dtype=int),
                    rank=rank,
                    pre_truncation_condition=condition,
                    cutoff=cutoff,
                    rank_truncated=True,
                    used_svd_fallback=False,
                    resolution_limited=resolution_limited,
                    log_pdet=log_pdet,
                    cholesky_factor=_frozen_factor(representative_factor),
                    pivots=_freeze(representative_columns, dtype=int),
                    solution_basis=_freeze(representative_basis),
                    parameter_null_basis=_freeze(null),
                    estimable_functional_basis=_freeze(estimable_basis),
                    structural_aliases=_freeze(representative_aliases, dtype=bool),
                    retained_values=_freeze(retained_values),
                    formation_limited=formation_limited,
                )
            except (np.linalg.LinAlgError, ValueError):
                pass
    return RankDecomposition(
        policy_version=policy.version,
        method="gram_eigh",
        column_scale=_freeze(column_scale),
        active_columns=_freeze(active_columns, dtype=int),
        rank=rank,
        pre_truncation_condition=condition,
        cutoff=cutoff,
        rank_truncated=rank < width,
        used_svd_fallback=False,
        resolution_limited=resolution_limited,
        log_pdet=log_pdet,
        solution_basis=_freeze(solution_basis),
        parameter_null_basis=_freeze(null),
        estimable_functional_basis=_freeze(estimable_basis),
        structural_aliases=_freeze(structural_aliases, dtype=bool),
        retained_values=_freeze(retained_values),
        formation_limited=formation_limited,
    )


def decompose_gram(
    matrix: NDArray,
    *,
    policy: RankPolicy = SHARED_RANK_POLICY,
    residual_tol: float = 1e-6,
    fallback_factor: NDArray | None = None,
    allow_indefinite: bool = False,
    formation_error: NDArray | None = None,
    formation_bound: float | None = None,
    validated: bool = False,
) -> RankDecomposition:
    """Equilibrate and decompose a symmetric positive-semidefinite matrix.

    A matrix whose smallest equilibrated eigenvalue is negative past the
    eigensolver's bar raises as materially indefinite.  ``formation_error``
    widens that bar for a matrix that is semidefinite by construction and
    rounded in its formation: ``g`` with ``|dA_ij| <= sqrt(g_i g_j)`` between
    the matrix given and the semidefinite one it was formed from, a
    componentwise bound in the form Higham (2002), eq. 3.13, gives a formed
    product.  A negative eigenvalue within the eigensolver's bar plus that
    bound (``_formation_slack``) is then rounding: the matrix is decomposed as
    semidefinite, every eigenvalue no larger in magnitude than that negative
    one is dropped, and the result carries ``formation_limited``.  Past the
    widened bar it still raises.  The bound decides only refusals: a matrix
    whose residues all land positive, or inside the eigensolver's bar, is
    decomposed exactly as without it.

    ``formation_bound``, a scalar and a different bound, is
    ``>= ||D^-1 (A - H) D^-1||_2`` with ``D = diag(sqrt(diag A))``: the
    distance, Jacobi-scaled, from the matrix given to the exact one ``H`` it
    was formed from.  It decides only the Cholesky full-rank shortcut, which
    then also needs one Cholesky of the matrix lowered by the cut, that
    bound's ``e_mat`` (``_formed_matrix_error``) and Rump's backward-error
    allowance (``_shifted_cholesky_clears``) to complete, proving that ``H``
    clears the cut.  Then the result is the shortcut's, carrying
    ``grey_subspace = {"certified": 1.0, "k": 0.0, ...}``; otherwise the
    eigendecomposition decides, as it does for a matrix the shortcut does not
    take.  Omitted, every result is bit for bit what it was before the
    keyword existed.

    ``validated`` says ``matrix`` is already square, finite, float64 and
    exactly symmetric, as a caller that formed it knows, and is not checked.
    """
    decomposition = _decompose_gram(
        matrix,
        policy=policy,
        residual_tol=residual_tol,
        fallback_factor=fallback_factor,
        allow_indefinite=allow_indefinite,
        formation_error=formation_error,
        formation_bound=formation_bound,
        validated=validated,
    )
    if decomposition is None:  # pragma: no cover - omit_uncertifiable defaults off
        raise RuntimeError("gram decomposition omitted its subspace without being asked to")
    return decomposition


def _block_is_semidefinite(block: NDArray) -> bool:
    """Whether :func:`decompose_gram` takes a symmetric ``block``, without decomposing it."""
    equilibration = _equilibrate_gram(block, none_on_refusal=True, validated=True)
    if equilibration is None:
        return False
    eigenvalues = np.linalg.eigvalsh(equilibration[0])
    return bool(eigenvalues[0] >= -_negative_tolerance(eigenvalues))


def require_semidefinite_gram(matrix: NDArray) -> None:
    """Raise the ``ValueError`` :func:`decompose_gram` raises where it refuses a symmetric ``matrix``.

    A block-diagonal matrix is read block by block. A block's refusal is no laxer than the
    whole's (its order and largest eigenvalue are no larger, and they set the tolerance), so
    blocks that all pass settle it, and one that does not leaves it to the whole matrix.
    """
    width = matrix.shape[0]
    nonzero = matrix != 0.0
    last = np.where(nonzero.any(axis=1), width - 1 - np.argmax(nonzero[:, ::-1], axis=1), 0)
    stops = np.flatnonzero(np.maximum.accumulate(last) <= np.arange(width)) + 1
    starts = np.concatenate(([0], stops[:-1])).astype(int)
    single = stops - starts == 1
    if (
        len(stops) > 1
        and np.all(np.diag(matrix)[starts[single]] >= 0.0)
        and all(
            _block_is_semidefinite(matrix[start:stop, start:stop])
            for start, stop in zip(starts[~single], stops[~single], strict=True)
        )
    ):
        return
    decompose_gram(matrix)


def decompose_gram_if_authoritative(
    matrix: NDArray,
    *,
    policy: RankPolicy = SHARED_RANK_POLICY,
    residual_tol: float = 1e-6,
    fallback_factor: NDArray | None = None,
    psd_by_construction: bool = False,
    spectrum: dict | None = None,
) -> RankDecomposition | None:
    """The Gram decomposition when it is authoritative, else ``None``.

    ``None`` means exactly what ``needs_factor_certification`` means on the
    eager result: this Gram cannot certify its own retained subspace, and the
    caller must go to the observation factor.  Callers that do nothing else in
    that case should prefer this to ``decompose_gram`` plus the predicate,
    because a Gram that is about to be superseded never builds the retained
    subspace, the null basis, the representative Cholesky or the retained
    pseudo-determinant that only the superseded object could have exposed.

    The predicate below is the authority, so the contract holds whatever the
    hint inside chooses to skip: the eager and deferring paths agree on every
    field that decides it, and a spared decomposition is one no caller in this
    shape could have read.

    ``psd_by_construction`` says ``matrix`` is a computed Gram ``X'WX`` of
    rows whose weights are all nonnegative: positive semidefinite in exact
    arithmetic, and within ``gamma_n |X|'W|X|`` of that matrix as computed
    (Higham 2002, section 3.5), which in Jacobi-scaled coordinates can exceed
    the eigensolver's resolution that the indefiniteness test is set at.  A
    negative eigenvalue beyond that resolution is then the rounding of the
    Gram's formation, not curvature, and it falls where a near-null of the
    data sits: the Gram cannot certify its own spectrum there, so this
    returns ``None`` (the caller goes to its observation factor) instead of
    refusing the matrix as indefinite.  So does a materially negative
    diagonal, a negative Rayleigh quotient, and a diagonal at or just below
    zero beside a nonzero entry in its row, which no semidefinite matrix has
    (Cauchy-Schwarz): a projection ``Z'MZ`` of such a Gram that cancels its
    heavy rows can round either one.  Measured: an
    fs data Gram whose exact null came out at -1.17e-13 on macOS ARM64
    (Accelerate) against a resolution of 8.9e-14, at most -8.7e-15 on
    OpenBLAS; ``gamma_n`` at its 4000 rows is 4.4e-13.  Without the flag a
    materially negative eigenvalue or either diagonal still raises: signed
    (observed) rows make it real.
    """
    decomposition = _decompose_gram(
        matrix,
        policy=policy,
        residual_tol=residual_tol,
        fallback_factor=fallback_factor,
        omit_uncertifiable=True,
        psd_by_construction=psd_by_construction,
        spectrum=spectrum,
    )
    if decomposition is None or needs_factor_certification(decomposition, policy=policy):
        return None
    return decomposition


# Grey-subspace certification (``decompose_gram_deflated``): the split is
# searched from the first eigenvalue past ``_GREY_FLOOR`` times the Gram's
# error bound up to ``_GREY_CEILING`` of the largest, and taken at the first
# spacing of ``_GREY_GAP`` error bounds.
_GREY_FLOOR = 4.0
_GREY_CEILING = 1e-4
_GREY_GAP = 8.0


def decompose_gram_deflated(
    gram: NDArray,
    project: Callable[[NDArray], tuple[NDArray, NDArray, int, NDArray] | None],
    *,
    rows: int,
    structural: Sequence[tuple[slice, NDArray, float]] = (),
    policy: RankPolicy = SHARED_RANK_POLICY,
    spectrum: dict | None = None,
    floor: float = 0.0,
) -> tuple[RankDecomposition | None, dict[str, float]]:
    """The factor-route decision from the formed Gram plus one pass over the rows on its grey subspace.

    **The problem.**  The data rank is the numerical rank of the weighted,
    centred design ``A`` (``n x p``) at ``factor_rcond`` on its
    Jacobi-equilibrated singular values.  The Gram ``A'A`` is formed already,
    but its eigenvalues are resolved only to its error bound ``e`` (the
    eigensolver's ``n_a eps lambda_max``, *LAPACK Users' Guide* sec. 4.7, plus
    the formation error ``gamma_n |A|'|A|``, Higham 2002 sec. 3.5, at most
    ``gamma_n n_a`` after equilibration), which is above the boundary ``eps
    lambda_max`` itself.  The factor route answers at the resolution of a row
    QR (``u ||A||``) by a TSQR of every row, ``2 n p^2`` flops.

    **The method: deflation onto the grey subspace, with a Rayleigh-Ritz
    certificate.**  Let ``V = [V1 V2]`` be the Gram's eigenvectors, ``V2`` the
    ``k`` below a split ``w_k``.  In those coordinates ``A'A`` is
    ``[[H1, E], [E', H2]]``: ``H1 = V1'A'AV1`` has eigenvalues at least ``L1 =
    w_k - e`` (Weyl), ``H2 = B'B`` with ``B = A V2`` is factored by a TSQR of
    the ``n x k`` block (``project``; row-QR resolution, ``n T k + 2 n k^2``),
    and ``E = V1'A'B`` is formed from ``A'B``, the same pass's cross product.
    By Li & Li (*Linear Algebra Appl.* 395, 2005, 183-190; the authors'
    corrected version is arXiv 2508.08203, 2025) each
    eigenvalue of the full matrix lies within ``2||E||^2 / (eta + sqrt(eta^2 +
    4 ||E||^2))`` of the block-diagonal matrix's, ``eta = L1 - ||H2||`` the
    gap between the blocks; ``E`` is small because ``V2`` is an invariant
    subspace of a matrix within ``e`` of ``A'A``, and the shift is quadratic
    in it.  So the grey block's singular values decide the rank at row-QR
    resolution whenever every one of them clears the cut by more than the
    shift, the certificate checked here; the directions above the split clear
    it by construction.  ``E`` is bounded with its own rounding, ``gamma_m
    sqrt(n_a) ||B||_F`` (``project`` counts ``m``), scaled up where the
    projection added a column's centre after its product.  The decomposition is then
    :func:`decompose_factor` of the surrogate factor ``[Lambda1^(1/2) V1' +
    Lambda1^(-1/2) E V2'; R2 V2'] D``, so the representatives, the null basis
    and every other field follow the factor route's own rules.  It is block
    upper triangular in ``V`` coordinates, ``diag(Lambda1^(1/2), R2) [[I,
    K], [0, I]]`` with ``K = Lambda1^(-1) E``: its null vectors are ``V2 n -
    V1 K n`` (``R2 n = 0``), the first-order invariant subspace of the full
    matrix (Stewart, *SIAM Rev.* 15, 1973; Stewart & Sun, *Matrix
    Perturbation Theory*, 1990, ch. V), not ``V2 n``, which misses the
    exact null by up to ``||E|| / gap`` (Davis & Kahan, *SIAM J. Numer.
    Anal.* 7, 1970), the order of the estimability tolerance.  What remains
    is ``(H1 - Lambda1) Lambda1^(-1) E``, smaller by ``e / w_k`` (at most a
    quarter at the floor, 0.01 to 0.04 on the freMTPL2 books), and the grey
    block's own shift ``E' K``, which turns its null directions within it by
    ``||E|| ||K||`` over their spacing; a deflated structural null, whose
    residual is at its own rounding, turns the null basis by at most that
    over the weakest retained singular value.  None is certified against the
    estimability tolerance; nor is the full factor's null basis, whose own
    error bound on the books exceeds the 7e-11 to 1.2e-10 by which its
    nearest flag clears that tolerance.  The surrogate's singular values are
    the block-diagonal ones within a factor ``1 +- ||K||`` (``sigma_i(DL) /
    sigma_i(D)`` lies in ``[sigma_min(L), sigma_max(L)]``), which the
    certificate's margin carries.

    ``spectrum`` holds the equilibrated Gram's eigenpairs where
    :func:`decompose_gram_if_authoritative` has just computed them; with no
    structural null to deflate, the eigenproblem here is that one, so they
    are read rather than computed again.  The two equilibrations round
    differently (``G / (d_i d_j)`` there, ``G / d_i / d_j`` here), by a few
    units in the last place of each entry, inside the formation bound the
    error ``e`` below already carries.

    An eigenvector with eigenvalue ``w`` kept above the split can rotate the
    null basis by order ``u * lambda_max / w``; setting ``floor`` pulls every
    direction below ``floor * lambda_max`` into the grey subspace (and assembles
    the surrogate SVD from the split blocks instead of running a dense SVD).
    ``project`` may return ``None`` when the caller's route does not apply.

    Returns ``(None, info)`` whenever the certificate fails (no split, no gap,
    a grey singular value within the shift of the cut): the caller then runs
    the full factor, so this changes cost, never a certified decision.  A
    shifted CholeskyQR3 (Fukaya, Kannan, Nakatsukasa, Yamamoto & Yanagisawa,
    *SIAM J. Sci. Comput.* 42(1), 2020) would also give a row-resolution
    factor, but in three ``O(n p^2)`` passes and for full column rank only.
    """
    info: dict[str, float] = {"certified": 0.0}
    gram = np.asarray(gram, dtype=np.float64)
    diagonal = np.diag(gram)
    # A negative diagonal, or a zero one beside a nonzero row, is no
    # semidefinite Gram's (Cauchy-Schwarz): the rows decide.
    if (
        not np.all(np.isfinite(gram))
        or np.any(diagonal < 0.0)
        or _offdiagonal_on_a_zero_diagonal(gram, diagonal == 0.0)
    ):
        return None, info
    scale = np.sqrt(diagonal)
    active = np.flatnonzero(scale > 0.0)
    n_active = int(active.size)
    if n_active < 2:
        return None, info
    d = scale[active]
    equilibrated = _symmetric_part(gram[np.ix_(active, active)] / d[:, None] / d[None, :])
    # Structural nulls (``structural``: ``A N_g = 0`` read off a group's
    # occupied support rows, ``||A N_g||_F <= bound``) leave the eigenproblem
    # before any arithmetic on the rows: Z spans them in equilibrated
    # coordinates, orthonormal by group, and the Gram is decomposed on Z's
    # complement.  ``||A_eq Z||_2 <= residual``, so by Weyl's inequality for
    # singular values the decision moves by at most ``residual``.
    position = np.full(gram.shape[0], -1)
    position[active] = np.arange(n_active)
    blocks, residual_squared = [], 0.0
    for columns, null, bound in structural:
        local = position[columns]
        if null.shape[1] == 0 or np.any(local < 0):
            continue
        block = np.zeros((n_active, null.shape[1]))
        block[local] = null * d[local, None]
        orthonormal, triangle = np.linalg.qr(block[local])
        smallest = float(np.linalg.svd(triangle, compute_uv=False)[-1])
        if not smallest > 0.0:
            continue
        block[local] = orthonormal
        blocks.append(block)
        residual_squared += (bound / smallest) ** 2
    structural_null = np.hstack(blocks) if blocks else np.zeros((n_active, 0))
    residual = float(np.nextafter(math.sqrt(residual_squared) * (1.0 + _gamma_up(8)), np.inf))
    if structural_null.shape[1]:
        complement = np.linalg.qr(structural_null, mode="complete")[0][
            :, structural_null.shape[1] :
        ]
        values, rotation = np.linalg.eigh(_symmetric_part(complement.T @ equilibrated @ complement))
        vectors = complement @ rotation
    elif spectrum and np.array_equal(spectrum["active"], active):
        values, vectors = spectrum["values"], spectrum["vectors"]
    else:
        values, vectors = np.linalg.eigh(equilibrated)
    largest = float(values[-1])
    if not (largest > 0.0 and math.isfinite(largest)):
        return None, info
    # The computed Gram's spectral error, equilibrated: the eigensolver's bar
    # and the formation bound gamma_n |A|'|A|, whose entries are at most
    # gamma_n after Jacobi scaling (Cauchy-Schwarz), so ||dG||_2 <= gamma_n n_a.
    error = float(
        np.nextafter(
            _eigensolver_relative_bar(n_active + 1) * largest + _gamma_up(rows + 2) * n_active,
            np.inf,
        )
    )
    # Every direction below the floor is grey; the split is searched from the
    # first eigenvalue above it up to the ceiling (that first one at least).
    lowest = max(_GREY_FLOOR * error, floor * largest)
    first = int(np.searchsorted(values, lowest, side="left"))
    if first >= values.size:
        return None, info
    if first == 0:
        # Every direction off the structural nulls clears the floor, and so
        # the cut: there is no grey subspace, and the rows are not read.
        split = 0
    else:
        last = max(first, int(np.searchsorted(values, _GREY_CEILING * largest, side="right")) - 1)
        candidates = np.arange(first, min(last, values.size - 1) + 1)
        # The gap the certificate needs is absolute, ``w_k - w_(k-1)`` past
        # twice the Gram's error, so the split takes the first spacing of
        # ``_GREY_GAP`` errors, else the widest spacing under the ceiling.
        spacing = values[candidates] - values[candidates - 1]
        wide = np.flatnonzero(spacing >= _GREY_GAP * error)
        split = int(candidates[wide[0]] if wide.size else candidates[int(np.argmax(spacing))])
    grey = vectors[:, :split]
    if split:
        basis = np.zeros((gram.shape[0], split))
        basis[active] = grey / d[:, None]
        projected = project(basis)
        if projected is None:
            return None, info
        factor, cross, roundings, magnitudes = projected
        factor = np.asarray(factor, dtype=np.float64)
        if factor.shape[0] < split:
            # Fewer rows than grey directions: the factor's missing rows are zero.
            factor = np.vstack((factor, np.zeros((split - factor.shape[0], split))))
        # The cross product's rows are bounded by |A|'|B|, a column's weighted
        # norm times ||B||: d itself where rows were centred first, the
        # projection's (|x| + |c|) norm where they were not.
        inflation = max(1.0, float(np.max(np.asarray(magnitudes)[active] / d, initial=0.0)))
        singular = np.linalg.svd(factor, compute_uv=False) if factor.size else np.zeros(0)
        if singular.size < split:
            singular = np.concatenate((singular, np.zeros(split - singular.size)))
        coupling = vectors[:, split:].T @ (np.asarray(cross)[active] / d[:, None])
        coupling_norm = float(
            np.nextafter(
                float(np.linalg.norm(coupling, 2))
                + _gamma_up(roundings + n_active)
                * inflation
                * math.sqrt(n_active)
                * float(np.linalg.norm(factor))
                + _gamma_up(n_active) * math.sqrt(largest) * float(np.linalg.norm(factor)),
                np.inf,
            )
        )
        grey_top = float(singular[0]) ** 2 * (1.0 + _gamma_up(2 * split))
    else:
        factor, singular = np.zeros((0, 0)), np.zeros(0)
        coupling, coupling_norm, inflation, grey_top = np.zeros((values.size, 0)), 0.0, 1.0, 0.0
    gap = float(values[split]) - error - grey_top
    info.update(
        k=float(split),
        split_low=float(values[split - 1]) / largest if split else 0.0,
        split_high=float(values[split]) / largest,
        gap=gap / largest,
        coupling=coupling_norm / largest,
        error=error / largest,
        inflation=inflation,
    )
    if not gap > 0.0:
        return None, info
    shift = 2.0 * coupling_norm**2 / (gap + math.sqrt(gap * gap + 4.0 * coupling_norm**2))
    shift = float(np.nextafter(shift, np.inf))
    boundary = policy.factor_rcond**2
    cut_low, cut_high = boundary * (largest - error), boundary * (largest + error)
    squared = singular**2
    margin = np.minimum(np.abs(squared - cut_low), np.abs(squared - cut_high))
    straddles = (squared >= cut_low) & (squared <= cut_high)
    # The surrogate's correction ``K``: each of its singular values, and so
    # its largest, within a factor ``1 +- kappa`` of the block-diagonal ones.
    kappa = float(np.nextafter(coupling_norm / float(values[split]), np.inf))
    drift = ((1.0 + kappa) / (1.0 - kappa)) ** 2 - 1.0 if kappa < 0.5 else float("inf")
    # Weyl for the structural block: each singular value moves by at most
    # ``residual``, so its square by ``residual (2 sigma + residual)``.
    moved = residual * (2.0 * np.sqrt(np.maximum(squared, cut_high)) + residual)
    moved = moved + drift * np.maximum(squared, cut_high)
    slack = np.where(straddles, -np.inf, margin - moved)
    nearest = float(np.min(slack)) if slack.size else float("inf")
    info.update(
        shift=shift / largest,
        margin=nearest / largest,
        rotation=coupling_norm / gap,
        kappa=kappa,
        structural=float(structural_null.shape[1]),
        structural_residual=residual / math.sqrt(largest),
    )
    if not (nearest > shift and residual * residual < cut_low):
        return None, info
    # The structural nulls are the surrogate's missing rows: zero there.
    root = np.sqrt(values[split:])[:, None]
    surrogate = np.zeros((values.size, gram.shape[0]))
    surrogate[:, active] = (
        np.vstack(
            (
                root * vectors[:, split:].T + (coupling / root) @ grey.T,
                factor @ grey.T,
            )
        )
        * d[None, :]
    )
    info["certified"] = 1.0
    svd = None
    if floor:
        # Assemble the surrogate's right singular vectors from the split blocks without a
        # dense SVD: V1 + V2 K' and V2 - V1 K are orthogonal and unit-norm to O(||K||^2),
        # with S_eq (V2 - V1 K) = [0; R2], so R2's SVD rotates the grey block (no left vectors).
        above, turn = vectors[:, split:], coupling / values[split:, None]
        _, low, right = np.linalg.svd(factor)
        turned = np.hstack((above + grey @ turn.T, (grey - above @ turn) @ right.T))
        sizes = np.r_[np.sqrt(values[split:]), low]
        order = np.argsort(-sizes)
        svd = None, sizes[order], turned[:, order].T
    decomposition = decompose_factor(surrogate, policy=policy, svd=svd)
    return replace(decomposition, grey_subspace=dict(info)), info


def decide_data_rank(
    gram: NDArray,
    factor_decomposition: Callable[[], RankDecomposition],
    *,
    project: Callable[[NDArray], tuple[NDArray, NDArray, int, NDArray]] | None = None,
    structural: Callable[[], Sequence[tuple[slice, NDArray, float]]] | None = None,
    rows: int = 0,
    psd_by_construction: bool = False,
    certify: bool = False,
    policy: RankPolicy = SHARED_RANK_POLICY,
) -> RankDecomposition:
    """The published data-subspace rank, at the factor route's resolution, without a full row factor when it can.

    ``gram`` is a fit's centred data Gram ``X_c'WX_c``, already formed,
    ``factor_decomposition`` returns :func:`decompose_factor` of the
    observation factor of the same rows (a TSQR over every row, ``O(n
    p^2)``), and ``project`` the grey-subspace pass that
    :func:`decompose_gram_deflated` reads.  The order is the Gram when it
    certifies itself (:func:`decompose_gram_if_authoritative`), then the
    grey-subspace certificate, then the full factor, which runs only when that
    certificate fails.  ``certify`` skips the grey-subspace certificate, so a
    Gram that cannot certify itself goes straight to the full factor: a caller
    that already holds it (an unpenalized fit, whose Hessian is this Gram)
    pays nothing for it.
    """
    spectrum: dict = {}
    decomposition = decompose_gram_if_authoritative(
        gram, policy=policy, psd_by_construction=psd_by_construction, spectrum=spectrum
    )
    if decomposition is not None:
        return decomposition
    if not certify and project is not None:
        deflated, _ = decompose_gram_deflated(
            gram,
            project,
            rows=rows,
            structural=structural() if structural else (),
            policy=policy,
            spectrum=spectrum,
        )
        if deflated is not None:
            return deflated
    return factor_decomposition()


# ``decompose_symmetric_deflated`` reads the rows for at most this many grey
# directions; past it the formed decision stands, flagged ``resolution_limited``.
_SYMMETRIC_GREY_CAP = 32


class SymmetricGreyProjection(NamedTuple):
    """What ``project`` returns to :func:`decompose_symmetric_deflated` for a basis ``B``.

    ``block`` is ``B' H B`` (``k x k``) and ``cross`` is ``H B`` (``p x k``),
    both evaluated from the rows; ``|block - B' H B| <= block_bound`` and
    ``|cross - H B| <= cross_bound`` entrywise, in exact arithmetic.  A bound
    is any nonnegative array (or scalar) that broadcasts to its value's
    shape; ``inf`` means unbounded and leaves the affected directions
    unresolved.
    """

    block: NDArray
    cross: NDArray
    block_bound: NDArray | float
    cross_bound: NDArray | float


def _li_li_shift(coupling: float, gap: float) -> float:
    """``2 c^2 / (gap + sqrt(gap^2 + 4 c^2))`` rounded up; ``inf`` without a positive gap.

    Evaluated as ``2 c / (r + sqrt(r^2 + 4))`` with ``r = gap / c``, so no
    square overflows; past ``r = 1e150`` it is bounded by ``c / r``.
    """
    if coupling == 0.0:
        return 0.0
    if not (gap > 0.0 and math.isfinite(coupling)):
        return math.inf
    ratio = gap / coupling
    if ratio >= 1e150:
        return _up(coupling / ratio * (1.0 + _gamma_up(2)))
    return _up(2.0 * coupling / (ratio + math.sqrt(ratio * ratio + 4.0)) * (1.0 + _gamma_up(8)))


def decompose_symmetric_deflated(
    matrix: NDArray,
    project: Callable[[NDArray], SymmetricGreyProjection | tuple],
    *,
    formation_bound: float,
    policy: RankPolicy = SHARED_RANK_POLICY,
    residual_tol: float = 1e-6,
    max_grey: int = _SYMMETRIC_GREY_CAP,
    spectrum: dict | None = None,
    formed: RankDecomposition | None = None,
) -> RankDecomposition:
    """The rank of the exact matrix a formed symmetric one approximates, reading rows only on its grey subspace.

    **The problem.**  ``matrix`` is ``G``, the formed value of ``H = sum_r
    X_r' C_r X_r + S`` (rows ``X_r``, per-row weights ``C_r`` that may be
    signed or ``K x K`` and indefinite row by row, penalty ``S``; under an
    active face, the reduced ``N' H N``).  :func:`decompose_gram` keeps the
    eigenvalues ``w_i`` of ``E = D^-1 G D^-1``, ``D = diag(sqrt(diag G))``,
    above ``tau = max(gram_rcond, n_a eps) max(w)``, and so decides ``G``.
    ``formation_bound >= ||D^-1 (G - H) D^-1||_2`` is the caller's bound on
    how far forming moved it (Higham 2002, eq. 3.13), and it can exceed
    ``tau``.  This decides the eigenvalues of ``D^-1 H D^-1`` above the same
    ``tau``.  Errors in evaluating ``C_r`` themselves are outside it: ``H`` is
    the exact sum of the computed rows, weights and penalty.

    **The method**: Weyl outside a band, and inside it a Rayleigh-Ritz block
    evaluated from the rows with Li & Li's quadratic residual bound; it is
    the symmetric sibling of :func:`decompose_gram_deflated`, whose grey
    block is a factor of rows that a signed ``C_r`` does not have.

    1. ``e = (n_a + 1) eps ||E|| + gamma_3 ||E||_1 + formation_bound (1 +
       gamma_2)`` bounds ``|lambda_i(D^-1 H D^-1) - w_i|`` (Weyl: the
       eigensolver's bar, *LAPACK Users' Guide* sec. 4.7 with ``p(n) = n``;
       the equilibration's roundings; the formation).  Rank ``n_a`` is
       certified without reading a row when the Cholesky shortcut's shifted
       factor proves it (Rump 2006, Cor. 2.4; :func:`decompose_gram` with
       ``formation_bound``) or when ``w_1 > tau + e``.
    2. Otherwise the grey set is the ``k`` eigenvectors with ``w_i <= tau +
       e``, extended upward to the first spacing of ``_GREY_GAP e``.  Past
       ``max_grey`` the formed decision (:func:`decompose_gram`) is returned,
       flagged ``resolution_limited`` with ``grey_subspace["capped"] = 1``.
    3. ``project`` evaluates the grey block and its cross term from the rows,
       once (contract below).
    4. In the computed eigenbasis ``V = [V_g, V_r]`` the exact matrix is ``M =
       [[H2, Z'], [Z, H1]]``: ``H2`` within ``e_H2`` of the row block, ``Z =
       V_r' D^-1 H B`` within ``e_Z`` of the cross term's, and ``H1`` within
       ``e_top = (1 + w)^2 e + w (2 + w) ||E||`` of ``diag(w_r)``, ``w = n_a
       eps`` the eigenvectors' distance from an orthogonal matrix.  Li & Li
       (*Linear Algebra Appl.* 395, 2005, 183-190, Thm 2; corrected version
       arXiv 2508.08203) put every eigenvalue of ``M`` within ``shift = 2
       ||Z||^2 / (eta + sqrt(eta^2 + 4 ||Z||^2))`` of the block-diagonal
       matrix's, ``eta = (w_(k+1) - e_top) - (mu_max + e_H2)``, ``mu`` the
       row block's eigenvalues; they need symmetry only, not definiteness.
       ``V`` is not orthogonal, so Ostrowski's theorem scales the eigenvalues
       of ``M`` to those of ``D^-1 H D^-1`` by ``1 +- omega``, ``omega = (2
       n_a + k + 1) eps >= ||V'V - I||`` (``B``'s own rounding included).
       ``mu_j`` is retained when ``mu_j - e_H2 - shift > tau (1 + omega)``
       and dropped when ``mu_j + e_H2 + shift < tau (1 - omega)``; the top
       block is retained when ``w_(k+1) - e_top - shift > tau (1 + omega)``.
       Anything else is unresolved, and then every grey direction is decided
       by its row estimate ``sigma_j`` (step 5) against ``tau``, flagged
       ``resolution_limited`` with ``grey_subspace["certified"] = 0``: the
       rank is disclosed as uncertain, never refused.  A direction whose
       upper bound is below ``-max(100 eps, n_a eps) ||E||`` is a resolved
       negative eigenvalue of ``H`` (counted in ``"indefinite"``; dropped,
       as the semidefinite reading of :func:`decompose_gram` drops it).
    5. The decomposition is published in that basis, never by recomposing
       ``V M V'``, which puts ``u ||E||`` back on the grey block.  With
       ``Z_hat`` the computed cross term and ``K = diag(w_r)^-1 Z_hat``, the
       computed block matrix is exactly ``F' diag(Sigma, w_r) F`` with ``F =
       [[Y', 0], [K, I]]``, where ``Y Sigma Y'`` is the Schur complement
       ``H2_hat - Z_hat' K`` (``k x k``, evaluated at the grey block's own
       scale).  ``Sigma`` are the grey row estimates; the inverse basis is
       ``[(V_g - V_r K) Y, V_r]``, the factor (estimable-functional) basis
       ``[V_g Y, V_r + V_g K']``, and a dropped column ``(V_g - V_r K) y_j``
       is an exact null vector of the computed matrix, the first-order
       invariant subspace of :func:`decompose_gram_deflated` made exact.

    **The ``project`` contract.**  ``project(B)`` is called at most once,
    with ``B`` a ``(p, k)`` float64 array in ``matrix``'s coordinates (one
    row per column of ``matrix``; under a face, the reduced coordinates), zero
    on columns whose diagonal is zero: ``B = D^-1 V_g``.  Treat ``B`` as
    exact.  It returns a :class:`SymmetricGreyProjection` (or the same four
    arrays as a tuple), each from the rows and not from ``matrix``:

    * ``block`` ``(k, k)``: ``B' H B``.  Form ``T = X B`` per row chunk FIRST
      and then ``T' C T`` (plus ``B' S B``): along a null direction ``T`` is
      itself near zero, so this resolves at ``u ||X v||``.  ``B' (H B)`` from
      ``cross`` would resolve only at the formed matrix's ``u ||H||``.
    * ``cross`` ``(p, k)``: ``H B = X' (C T) + S B`` from the same ``T``.
    * ``block_bound``, ``cross_bound``: entrywise bounds on the error of each,
      in exact arithmetic on the same rows, weights and penalty.  With
      ``|fl(T) - X B| <= Delta = gamma_q |X| |B|`` (``q`` the terms in one
      row's product), Higham (2002) eq. 3.13 gives for one channel ``(k,
      l)`` summed over ``n`` rows in any order ``gamma_(n+2) |T_k|' |c_kl|
      |T_l| + (1 + gamma_(n+2)) (Delta_k' |c_kl| |T_l| + |T_k|' |c_kl|
      Delta_l + Delta_k' |c_kl| Delta_l)``, both orders for ``k != l``, plus
      ``gamma_(2p) |B|' |S| |B|``; ``cross`` likewise with ``|X_k|'`` in place
      of ``|T_k|'``.  A face's lifting ``N B`` and reduction ``N' (.)`` add
      their own products' terms.  Count each kernel's roundings.

    Returns a :class:`RankDecomposition` that every consumer reads as it
    reads :func:`decompose_gram`'s: ``rank``, ``pseudo_inverse``, ``solve``,
    ``log_pdet`` (the pseudo-determinant of the published factor), the null
    basis, estimability and representatives.  Full rank after a row pass is
    ``"gram_eigh"``.  A deficient rank takes representatives from the
    corrected null basis by :func:`decompose_gram`'s rule and screens
    (``"pivoted_cholesky"``, else ``"gram_eigh"``), but publishes the
    representative inverse from the eigenbasis, ``P S Lambda^-1 S' P'`` with
    ``P = I - N N_J^-1 e_J'`` (which zeroes the rejected coordinates along
    the null space ``N``; equal to the inverse of the representative block
    for any generalized inverse), so ``cholesky_factor`` is ``None`` and the
    inverse is carried by ``solution_basis`` and ``retained_values``.
    ``grey_subspace`` records the decision: ``certified``, ``k``,
    ``rows_read``, ``retained`` (grey directions kept), ``unresolved``,
    ``indefinite``, ``capped`` and ``projection_failed`` (0 or 1), and,
    relative to the largest eigenvalue, ``cut``, ``error`` (``e``) and,
    once rows are read, ``block_error``, ``coupling``, ``gap`` and
    ``shift``.  (The shortcut's ``cut`` and ``error`` are relative to the
    1-norm, and its ``cut`` is the floor it proved.)  A projection that is
    not finite keeps the formed decision, flagged like ``capped``.  A matrix
    with no positive diagonal is returned as :func:`decompose_gram` returns
    it, without a certificate.

    ``spectrum`` holds the equilibrated matrix's eigenpairs where
    :func:`decompose_gram_if_authoritative` (or ``_decompose_gram``) computed
    them for the same matrix; they are read rather than computed again, and
    filled when empty.  ``formed`` is the decomposition :func:`decompose_gram`
    gave the same matrix under the same policy, where the caller has it: its
    Cholesky shortcut is then certified rather than computed again, and one
    that is not the shortcut says that route does not decide.  The matrix is
    then not checked again (``validated``, :func:`decompose_gram`).
    The same refusals as :func:`decompose_gram` raise
    (a diagonal no semidefinite matrix has; a negative eigenvalue past the
    eigensolver's bar plus ``e``).
    """
    bound = float(formation_bound)
    if not bound >= 0.0:
        raise ValueError("formation_bound must be nonnegative")
    if isinstance(max_grey, bool) or not isinstance(max_grey, int) or max_grey < 0:
        raise ValueError("max_grey must be a nonnegative integer")
    if formed is None:
        shortcut = _decompose_gram(
            matrix,
            policy=policy,
            residual_tol=residual_tol,
            formation_bound=bound,
            shortcut_only=True,
        )
        if shortcut is not None:
            return shortcut
    equilibration = _equilibrate_gram(matrix, validated=formed is not None)
    assert equilibration is not None  # the formed decomposition raised on any refusal
    equilibrated, column_scale, active_columns, _ = equilibration
    if formed is not None and formed.method == "empty":
        return formed
    # The eigendecomposition's own full-rank factor carries its eigenvalues.
    if formed is not None and formed.method == "cholesky" and formed.retained_values is None:
        shortcut = _certified_full_rank(formed, equilibrated, bound, policy)
        if shortcut is not None:
            return shortcut
    width, n_active = int(column_scale.size), int(active_columns.size)
    if spectrum and "active" in spectrum and np.array_equal(spectrum["active"], active_columns):
        values, vectors = spectrum["values"], spectrum["vectors"]
    else:
        values, vectors = np.linalg.eigh(equilibrated)
        if spectrum is not None:
            spectrum.update(values=values, vectors=vectors, active=active_columns)
    largest = max(float(values[-1]), 0.0)
    max_abs = float(np.max(np.abs(values)))
    reference = largest if largest > 0.0 else 1.0
    cutoff = max(policy.gram_rcond, _eigensolver_relative_bar(n_active)) * largest
    eigensolver = _up(_eigensolver_relative_bar(n_active + 1) * max_abs)
    error = _up(
        eigensolver
        + _formed_matrix_error(float(np.linalg.norm(equilibrated, ord=1)), n_active, bound)
    )
    negative_tolerance = max(100.0 * _EPS, _eigensolver_relative_bar(n_active)) * max(max_abs, 1.0)
    if values[0] < -_up(negative_tolerance + error):
        raise _IndefiniteGramError(
            "matrix is materially indefinite "
            f"(min equilibrated eigenvalue={values[0]:.3e}, scale={max_abs:.3e})"
        )
    info = {
        "certified": 0.0,
        "k": 0.0,
        "rows_read": 0.0,
        "retained": 0.0,
        "unresolved": 0.0,
        "indefinite": 0.0,
        "capped": 0.0,
        "projection_failed": 0.0,
        "cut": cutoff / reference,
        "error": error / reference,
    }

    def formed_decision() -> RankDecomposition:
        formed = decompose_gram(matrix, policy=policy, residual_tol=residual_tol)
        return replace(formed, resolution_limited=True, grey_subspace=dict(info))

    grey = int(np.searchsorted(values, _up(cutoff + error), side="right"))
    if grey == 0:
        # Every eigenvalue clears the cut by more than the error: full rank.
        info["certified"] = 1.0
        full = _full_rank_cholesky(
            equilibrated,
            column_scale,
            active_columns,
            policy=policy,
            residual_tol=residual_tol,
            condition=float(np.sqrt(max_abs / float(values[0]))),
            cutoff=cutoff,
            eigenvalues=values,
        )
        if full is not None:
            return replace(full, grey_subspace=dict(info))
    while 0 < grey < n_active and values[grey] - values[grey - 1] < _GREY_GAP * error:
        grey += 1
    info["k"] = float(grey)
    if grey > max_grey:
        info["capped"] = 1.0
        return formed_decision()

    active_scale = column_scale[active_columns]
    top_values, top = values[grey:], vectors[:, grey:]
    certified = grey == 0
    kept = np.zeros(0, dtype=bool)
    sigma, rotation = np.zeros(0), np.zeros((0, 0))
    correction = np.zeros((n_active - grey, 0))
    if grey:
        basis = np.zeros((width, grey))
        basis[active_columns] = vectors[:, :grey] / active_scale[:, None]
        block, cross, block_bound, cross_bound = project(basis)
        info["rows_read"] = 1.0
        block = np.asarray(block, dtype=np.float64)
        cross = np.asarray(cross, dtype=np.float64)
        if block.shape != (grey, grey) or cross.shape != (width, grey):
            raise ValueError("project returned a block or cross term of the wrong shape")
        block_bound = np.broadcast_to(np.asarray(block_bound, dtype=np.float64), block.shape)
        cross_bound = np.broadcast_to(np.asarray(cross_bound, dtype=np.float64), cross.shape)
        if not (
            np.all(np.isfinite(block))
            and np.all(np.isfinite(cross))
            and not np.any(np.isnan(block_bound))
            and not np.any(np.isnan(cross_bound))
        ):
            info["projection_failed"] = 1.0
            return formed_decision()
        if np.any(block_bound < 0.0) or np.any(cross_bound < 0.0):
            raise ValueError("project's error bounds must be nonnegative")

        symmetric_block = _symmetric_part(block)
        mu = np.linalg.eigvalsh(symmetric_block)
        block_norm = _frobenius_up(symmetric_block)
        block_error = _up(
            _up(_frobenius_up(0.5 * (block_bound + block_bound.T)) + _up(_gamma_up(2) * block_norm))
            + _up(_eigensolver_relative_bar(grey + 1) * block_norm)
        )
        scaled_cross = cross[active_columns] / active_scale[:, None]
        coupling = top.T @ scaled_cross
        scaled_bound = cross_bound[active_columns]
        if np.all(np.isfinite(scaled_bound)):
            terms = scaled_bound / active_scale[:, None] + _gamma_up(n_active + 1) * np.abs(
                scaled_cross
            )
            coupling_error = _up(
                _frobenius_up(np.abs(top).T @ terms) * (1.0 + _gamma_up(n_active + 2))
            )
        else:
            coupling_error = math.inf
        coupling_norm = _up(_frobenius_up(coupling) + coupling_error)

        orthogonality = _eigensolver_relative_bar(n_active)
        top_error = _up(
            _up(_up((1.0 + orthogonality) ** 2) * error)
            + _up(orthogonality * (2.0 + orthogonality) * max_abs)
        )
        ostrowski = _eigensolver_relative_bar(2 * n_active + grey + 1)
        cut_high = _up(cutoff * _up(1.0 + ostrowski))
        cut_low = _down(cutoff * _down(1.0 - ostrowski))
        if grey < n_active:
            top_low = _down(float(top_values[0]) - top_error)
            gap = _down(top_low - _up(float(mu[-1]) + block_error))
        else:
            top_low = gap = math.inf
        shift = _li_li_shift(coupling_norm, gap)
        margin = _up(block_error + shift)
        low = np.nextafter(mu - margin, -np.inf)
        high = np.nextafter(mu + margin, np.inf)
        retained, dropped = low > cut_high, high < cut_low
        unresolved = ~(retained | dropped)
        certified = bool(
            (grey == n_active or _down(top_low - shift) > cut_high) and not np.any(unresolved)
        )

        # The Schur complement of the top block, at the grey block's scale.
        correction = coupling / top_values[:, None]
        sigma, rotation = np.linalg.eigh(_symmetric_part(symmetric_block - coupling.T @ correction))
        kept = np.zeros(grey, dtype=bool)
        count = int(np.count_nonzero(retained))
        if count:
            kept[grey - count :] = True
        if certified and count and not sigma[grey - count] > 0.0:
            certified = False
        if not certified:
            kept = sigma > cutoff
        info.update(
            certified=float(certified),
            retained=float(np.count_nonzero(kept)),
            unresolved=float(np.count_nonzero(unresolved)),
            indefinite=float(np.count_nonzero(high < -negative_tolerance)),
            block_error=block_error / reference,
            coupling=coupling_norm / reference,
            gap=gap / reference,
            shift=shift / reference,
        )

    rotated = vectors[:, :grey] @ rotation
    corrected = rotated - top @ (correction @ rotation)
    inverse_vectors = np.hstack((corrected[:, kept], top))
    factor_top = top + vectors[:, :grey] @ correction.T if grey else top
    factor_vectors = np.hstack((rotated[:, kept], factor_top))
    retained_values = np.concatenate((sigma[kept], top_values))
    from_rows = np.arange(retained_values.size) < np.count_nonzero(kept)
    order = np.argsort(retained_values, kind="stable")
    inverse_vectors, factor_vectors = inverse_vectors[:, order], factor_vectors[:, order]
    retained_values, from_rows = retained_values[order], from_rows[order]
    discarded = corrected[:, ~kept]
    if discarded.shape[1]:
        discarded = np.linalg.qr(discarded)[0]
    rank = int(retained_values.size)
    every = np.abs(np.concatenate((sigma, top_values)))
    positive = every[every > 0.0]
    condition = float(np.sqrt(max_abs / np.min(positive))) if positive.size else float("inf")
    estimable_basis = np.zeros((width, rank))
    estimable_basis[active_columns] = factor_vectors * active_scale[:, None]
    solution_basis = np.zeros((width, rank))
    solution_basis[active_columns] = inverse_vectors / active_scale[:, None]
    if rank == width:
        # The factor is the unit-triangular block factor of an orthogonal basis.
        log_pdet = 2.0 * float(np.sum(np.log(active_scale)))
        log_pdet += float(np.sum(np.log(retained_values)))
    else:
        # A dropped grey column leaves F orthogonal to the null basis but not
        # orthonormal, so pdet(D F diag(r) F' D) = det(diag(r)) det(R)^2
        # det(Q' D^2 Q) with F = Q R, and Q completes the null basis.
        orthonormal, triangle = np.linalg.qr(factor_vectors)
        log_pdet = _retained_log_pdet(active_scale, orthonormal, discarded, retained_values)
        log_pdet += 2.0 * float(np.sum(np.log(np.abs(np.diag(triangle)))))
    null_basis = _freeze(_null_basis(width, active_columns, active_scale, discarded))

    def decided(
        method: Literal["pivoted_cholesky", "gram_eigh"],
        active: NDArray,
        solution: NDArray,
        aliases: NDArray,
        pivots: NDArray | None = None,
    ) -> RankDecomposition:
        return RankDecomposition(
            method=method,
            active_columns=_freeze(active, dtype=int),
            pivots=None if pivots is None else _freeze(pivots, dtype=int),
            solution_basis=_freeze(solution),
            structural_aliases=_freeze(aliases, dtype=bool),
            policy_version=policy.version,
            column_scale=_freeze(column_scale),
            rank=rank,
            pre_truncation_condition=condition,
            cutoff=cutoff,
            rank_truncated=rank < width,
            used_svd_fallback=False,
            resolution_limited=not certified,
            log_pdet=log_pdet,
            parameter_null_basis=null_basis,
            estimable_functional_basis=_freeze(estimable_basis),
            retained_values=_freeze(retained_values),
            grey_subspace=dict(info),
            grey_columns=_freeze(from_rows, dtype=bool) if grey else None,
        )

    if 0 < rank < n_active:
        selected = _conditioned_representatives(
            discarded,
            rank,
            block_condition=lambda keep: _principal_block_condition(equilibrated, keep),
            block_admissible=lambda keep, _amplification: _principal_block_clears_cutoff(
                equilibrated, keep, cutoff
            ),
            maximum_condition=policy.severe_condition,
        )
        if selected is not None:
            rejected = np.setdiff1d(np.arange(n_active), selected)
            try:
                along_null = np.linalg.solve(discarded[rejected], inverse_vectors[rejected])
            except np.linalg.LinAlgError:
                along_null = None
            if along_null is not None:
                representative = inverse_vectors - discarded @ along_null
                representative[rejected] = 0.0
                representative_columns = active_columns[selected]
                representative_basis = np.zeros((width, rank))
                representative_basis[active_columns] = representative / active_scale[:, None]
                aliases = np.ones(width, dtype=bool)
                aliases[representative_columns] = False
                return decided(
                    "pivoted_cholesky",
                    representative_columns,
                    representative_basis,
                    aliases,
                    pivots=representative_columns,
                )
    return decided("gram_eigh", active_columns, solution_basis, column_scale == 0.0)


def decompose_symmetric(
    matrix: NDArray,
    *,
    policy: RankPolicy = SHARED_RANK_POLICY,
    residual_tol: float = 1e-6,
) -> RankDecomposition:
    """Decompose symmetric full-Newton curvature that may be indefinite."""
    return decompose_gram(
        matrix,
        policy=policy,
        residual_tol=residual_tol,
        allow_indefinite=True,
    )


def error_scaled_floor(column_error: NDArray, policy: RankPolicy = SHARED_RANK_POLICY) -> NDArray:
    """The scale at which each column's error bound is ``factor_rcond / sqrt(k)``, k of them nonzero.

    Scaled by at least this, the errors' Frobenius norm, and so the scaled
    factor's distance from the exact one, is at most ``factor_rcond``: a
    singular value within it may be rounding (Golub, Klema & Stewart 1976).
    """
    return math.sqrt(np.count_nonzero(column_error)) * column_error / policy.factor_rcond


def decompose_factor(
    factor: NDArray,
    *,
    policy: RankPolicy = SHARED_RANK_POLICY,
    retain_factor_solve: bool = False,
    column_error: NDArray | None = None,
    svd: tuple | None = None,
) -> RankDecomposition:
    """Decompose a weighted/augmented factor using the factor-space rule.

    Each column is scaled to unit norm, which assumes its error is ``u`` of
    that norm. ``column_error`` bounds a column's error where it is not: a
    column formed by cancellation rounds in proportion to its terms. Such a
    column is scaled by at least ``error_scaled_floor``, scaling the errors
    alike (Stewart 1984), and the cut stays at least ``factor_rcond``.
    When provided, ``svd`` supplies a precomputed ``(U, s, Vh)`` of the
    column-equilibrated active factor (``U`` may be ``None`` if
    ``retain_factor_solve`` is false).
    """
    factor = np.asarray(factor, dtype=float)
    if factor.ndim != 2 or not np.all(np.isfinite(factor)):
        raise ValueError("factor must be a finite matrix")
    width = factor.shape[1]
    column_scale = _safe_column_norms(factor)
    active_columns = np.flatnonzero(column_scale > 0.0)
    if active_columns.size == 0:
        decomposition = decompose_gram(np.zeros((width, width)), policy=policy)
        if retain_factor_solve:
            decomposition = replace(
                decomposition,
                factor_rhs_left_basis=_freeze(np.zeros((factor.shape[0], 0))),
            )
        return decomposition
    floored = False
    if column_error is not None:
        floor = error_scaled_floor(column_error, policy)[active_columns]
        floored = bool(np.any(floor > column_scale[active_columns]))
        if floored:
            column_scale[active_columns] = np.maximum(column_scale[active_columns], floor)
    active_scale = column_scale[active_columns]
    equilibrated = factor[:, active_columns] / active_scale
    # A tall observation factor needs only its thin left singular vectors;
    # requesting a full U would allocate O(n²) memory.  A wide factor still
    # needs full right vectors so exact row-rank null directions are retained.
    full_matrices = equilibrated.shape[0] < equilibrated.shape[1]
    left_vectors, singular_values, Vh = svd or np.linalg.svd(
        equilibrated,
        full_matrices=full_matrices,
    )
    cutoff = policy.factor_rcond * (max(singular_values[0], 1.0) if floored else singular_values[0])
    retained_mask = singular_values > cutoff
    rank = int(np.count_nonzero(retained_mask))
    retained_vectors = Vh[: len(singular_values), :].T[:, retained_mask]
    discarded_vectors = Vh.T[:, rank:]
    defer_inverse_scale = bool(np.any(active_scale <= _MIN_RECIPROCAL_SCALE))
    solution_basis = None if defer_inverse_scale else np.zeros((width, rank))
    equilibrated_solution_basis = None
    equilibrated_null_basis = None
    if defer_inverse_scale:
        equilibrated_solution_basis = np.zeros((width, rank))
        equilibrated_solution_basis[active_columns] = retained_vectors
        equilibrated_null_basis = np.zeros((width, discarded_vectors.shape[1]))
        equilibrated_null_basis[active_columns] = discarded_vectors
    else:
        solution_basis[active_columns, :] = retained_vectors / active_scale[:, None]
    estimable_basis = np.zeros((width, rank))
    estimable_basis[active_columns, :] = retained_vectors * active_scale[:, None]
    null = _null_basis(width, active_columns, active_scale, discarded_vectors)
    retained_values = singular_values[retained_mask] ** 2
    factor_rhs_left_basis = None
    if retain_factor_solve:
        retained_left = left_vectors[:, : len(singular_values)][:, retained_mask]
        factor_rhs_left_basis = retained_left / singular_values[retained_mask]
    log_pdet = (
        2.0 * float(np.sum(np.log(active_scale))) + float(np.sum(np.log(np.abs(retained_values))))
        if rank == width
        else _retained_log_pdet(
            active_scale,
            retained_vectors,
            discarded_vectors,
            retained_values,
        )
    )
    condition = (
        float(singular_values[0] / singular_values[-1])
        if singular_values[-1] > 0.0
        else float("inf")
    )
    if 0 < rank < len(active_columns):
        # Same certified representative choice as the Gram path, off the right
        # singular vectors that span this factor's null space.  Rank
        # admissibility, condition scoring and the stored solve MUST all stay
        # in these spectral coordinates.  Forming
        # ``equilibrated.T @ equilibrated`` accumulates over the observation
        # count: it can move a direction across the cutoff, corrupt the
        # condition comparison, and leave the result solving a different
        # matrix from the factor whose SVD certified it.
        spectral_factor = singular_values[:, None] * Vh[: len(singular_values), :]
        candidate_qr: dict[tuple[int, ...], tuple[NDArray, NDArray] | None] = {}

        def compact_qr(keep: NDArray) -> tuple[NDArray, NDArray] | None:
            key = tuple(int(index) for index in keep)
            if key not in candidate_qr:
                candidate_qr[key] = _compact_factor_qr(spectral_factor, keep)
            return candidate_qr[key]

        def compact_condition(keep: NDArray) -> float:
            geometry = compact_qr(keep)
            return float("inf") if geometry is None else _triangular_gram_condition(geometry[1])

        selected_local_array = _conditioned_representatives(
            discarded_vectors,
            rank,
            block_condition=compact_condition,
            block_admissible=lambda keep, amplification: _factor_representative_clears_cutoff(
                spectral_factor,
                keep,
                largest_singular_value=float(singular_values[0]),
                smallest_retained_singular_value=float(singular_values[rank - 1]),
                cutoff=float(cutoff),
                amplification=amplification,
            ),
            maximum_condition=policy.severe_condition,
        )
        if selected_local_array is not None:
            representative_columns = active_columns[selected_local_array]
            representative_geometry = compact_qr(selected_local_array)
            if representative_geometry is not None:
                compact_left, representative_upper = representative_geometry
                representative_factor = representative_upper.T
                representative_basis = None
                if defer_inverse_scale:
                    equilibrated_solution_basis = np.zeros((width, rank))
                    equilibrated_solution_basis[representative_columns, np.arange(rank)] = 1.0
                else:
                    representative_basis = np.zeros((width, rank))
                    representative_basis[representative_columns, np.arange(rank)] = (
                        1.0 / column_scale[representative_columns]
                    )
                representative_aliases = np.ones(width, dtype=bool)
                representative_aliases[representative_columns] = False
                representative_rhs_left_basis = None
                representative_rhs_triangular = None
                if retain_factor_solve:
                    representative_rhs_left_basis = (
                        left_vectors[:, : len(singular_values)] @ compact_left
                    )
                    if not defer_inverse_scale:
                        representative_rhs_triangular = (
                            representative_upper * column_scale[representative_columns][None, :]
                        )
                return RankDecomposition(
                    policy_version=policy.version,
                    method="qr_svd",
                    column_scale=_freeze(column_scale),
                    active_columns=_freeze(representative_columns, dtype=int),
                    rank=rank,
                    pre_truncation_condition=condition,
                    cutoff=cutoff,
                    rank_truncated=True,
                    used_svd_fallback=True,
                    resolution_limited=bool(np.any((singular_values > 0.0) & ~retained_mask)),
                    log_pdet=log_pdet,
                    cholesky_factor=_frozen_factor(representative_factor),
                    pivots=_freeze(representative_columns, dtype=int),
                    solution_basis=(
                        None if representative_basis is None else _freeze(representative_basis)
                    ),
                    parameter_null_basis=_freeze(null),
                    estimable_functional_basis=_freeze(estimable_basis),
                    structural_aliases=_freeze(representative_aliases, dtype=bool),
                    retained_values=_freeze(retained_values),
                    factor_rhs_left_basis=(
                        None
                        if representative_rhs_left_basis is None
                        else _freeze(representative_rhs_left_basis)
                    ),
                    factor_rhs_triangular=(
                        None
                        if representative_rhs_triangular is None
                        else _freeze(representative_rhs_triangular)
                    ),
                    equilibrated_solution_basis=(
                        None
                        if equilibrated_solution_basis is None
                        else _freeze(equilibrated_solution_basis)
                    ),
                    equilibrated_null_basis=(
                        None
                        if equilibrated_null_basis is None
                        else _freeze(equilibrated_null_basis)
                    ),
                )
    return RankDecomposition(
        policy_version=policy.version,
        method="qr_svd",
        column_scale=_freeze(column_scale),
        active_columns=_freeze(active_columns, dtype=int),
        rank=rank,
        pre_truncation_condition=condition,
        cutoff=cutoff,
        rank_truncated=rank < width,
        used_svd_fallback=True,
        resolution_limited=bool(np.any((singular_values > 0.0) & ~retained_mask)),
        log_pdet=log_pdet,
        solution_basis=None if solution_basis is None else _freeze(solution_basis),
        parameter_null_basis=_freeze(null),
        estimable_functional_basis=_freeze(estimable_basis),
        structural_aliases=_freeze(column_scale == 0.0, dtype=bool),
        retained_values=_freeze(retained_values),
        factor_rhs_left_basis=(
            None if factor_rhs_left_basis is None else _freeze(factor_rhs_left_basis)
        ),
        equilibrated_solution_basis=(
            None if equilibrated_solution_basis is None else _freeze(equilibrated_solution_basis)
        ),
        equilibrated_null_basis=(
            None if equilibrated_null_basis is None else _freeze(equilibrated_null_basis)
        ),
    )


def selected_group_name_set(result, groups: Sequence, *, penalty=None) -> set[str]:
    """Return explicit solver selection, with a legacy coefficient fallback.

    Legacy results predate explicit rank/selection metadata.  When the fitted
    penalty is available, preserve every group that was not subject to a
    positive nonsmooth penalty; a valid zero estimate is not deselection.
    """
    if getattr(result, "rank_info", None) is not None:
        return set(result.rank_info.selected_group_names)
    if penalty is not None:
        from superglm.penalties.base import penalty_can_zero_groups, penalty_targets_group

        can_zero_groups = penalty_can_zero_groups(penalty)
        return {
            group.name
            for group in groups
            if not can_zero_groups
            or not penalty_targets_group(penalty, group)
            or np.linalg.norm(result.beta[group.sl]) > 1e-12
        }
    return {group.name for group in groups if np.linalg.norm(result.beta[group.sl]) > 1e-12}
