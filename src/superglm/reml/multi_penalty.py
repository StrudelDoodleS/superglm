"""Finite penalty geometry on fixed, balanced component support.

Wood (2011), section 3.1 and Appendix B, gives the separation principle and
trace derivatives. This independent root implementation corrects its
preconditioner against frozen component roots and bounds the fresh actions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm._roundoff import EPS as _EPS
from superglm._roundoff import SMALLEST_SUBNORMAL as _SMALLEST_SUBNORMAL
from superglm._roundoff import UNIT_ROUNDOFF as _UNIT_ROUNDOFF
from superglm.reml._compensated import _dot2_selected, _dot2_value, _native_operand
from superglm.reml.penalty_support import (
    PenaltyNumericalError,
    _finite_double,
    _penalty_support,
    _penalty_support_from_roots,
    _PenaltySupport,
    _readonly,
)
from superglm.solvers.rank import SHARED_RANK_POLICY

# A work threshold, not an accuracy threshold: tiny reductions reuse the
# scalar recurrence without loading Numba's native runtime on a small fit.
_DOT2_NATIVE_MIN_WORK = 256
# Entries refined per Dot2 batch: about 5 MiB of indices, values, bounds and
# magnitudes, independent of the product's width.
_DOT2_BATCH_ENTRIES = 1 << 16
# Relative accuracy a certified geometry must reach to be returned once its
# corrections cannot reach the gamma_k goal: half the float64 digits of each
# log-volume term, derivative and Hessian entry. The goal has no conditioning
# factor, and the reference correction's own conditioning (its duality and
# whitening defects) can leave a bound some thousand u above it; this allows
# a factor of u**-1/2. Wood, Pya and Saefken (2016, sec. 3.1.1 and
# Supplementary Appendix C.1) state the aim of the Wood (2011) Appendix B
# transform as freedom from catastrophic cancellation between dominant and
# subdominant components, with no certificate; GLM REML's plain evaluator
# (``penalty_blocks``) works so. A result short of its goal records the
# shortfall as its certificate's ``accuracy_excess``, and the objective judges
# such a log|S| bound by its own comparison slack (``_admit_penalty_logdet``).
# The same admission covers the finite coefficient and active-support volumes
# (``penalty_algebra``). The SSP coordinate volume is certified once, when a
# context is built, and a miss there selects another construction.
_ADMISSION_RELATIVE = math.sqrt(_UNIT_ROUNDOFF)


@dataclass(frozen=True)
class _PenaltyCertificate:
    whitening_error: float
    duality_error: float
    logdet_error: float
    gradient_error: NDArray
    hessian_error: NDArray
    root_error: NDArray
    inverse_error: NDArray
    resolution_limited: bool
    # Largest ratio of a bound to its gamma_k goal; 0 when every bound meets it.
    accuracy_excess: float = 0.0


@dataclass(frozen=True)
class _PenaltySummaryCertificate:
    whitening_error: float
    duality_error: float
    logdet_error: float
    gradient_error: NDArray
    hessian_error: NDArray
    resolution_limited: bool
    # Largest ratio of a bound to its gamma_k goal; 0 when every bound meets it.
    accuracy_excess: float = 0.0


@dataclass(frozen=True)
class _PenaltySummary:
    """Admitted determinant and derivatives, without root or inverse outputs."""

    logdet_s_plus: float
    rank: int
    gradient: NDArray
    hessian: NDArray
    _support: _PenaltySupport
    _certificate: _PenaltySummaryCertificate
    _input_lambdas: NDArray
    _correction_count: int


class _UnrepresentablePenaltyInverseError(PenaltyNumericalError):
    """Required dense penalty inverse is not representable in float64."""


class _AccuracyGoalMissedError(PenaltyNumericalError):
    """A certified geometry whose bounds exceed the gamma_k goal but meet admission.

    Raised so that a caller with another construction (the native candidate,
    the separated candidate, the direct-sum identity) still tries it first;
    ``result`` is returned only when no construction reaches the goal.
    ``excess`` is the largest ratio of a bound to its goal.
    """

    def __init__(self, result, excess: float) -> None:
        super().__init__("reference root geometry cannot meet the accuracy contract")
        self.result = result
        self.excess = excess


@dataclass(frozen=True)
class _GeometryAttempt:
    """A certified attempt kept in case none reaches the gamma_k goal."""

    excess: float
    E: NDArray
    J: NDArray
    logdet: float
    eta: float
    duality: float
    action: tuple[NDArray, ...]
    gradient: NDArray
    hessian: NDArray
    gradient_error: NDArray
    hessian_error: NDArray
    log_error: float


@dataclass(frozen=True)
class _ProductEvidence:
    operands: tuple[NDArray, NDArray]
    product: NDArray
    magnitude: NDArray


@dataclass(frozen=True)
class _DualityEvidence:
    operands: tuple[NDArray, NDArray]
    product: NDArray
    error: NDArray


@dataclass(frozen=True)
class _StoredFactorEvidence:
    """The QR factor and old-action bounds behind one set of stored factors."""

    upper: NDArray
    action_bounds: tuple[NDArray, ...]


@dataclass(frozen=True)
class _BasisGramEvidence:
    owner: int
    basis: NDArray
    snapshot: NDArray
    arithmetic: tuple
    gram: NDArray
    error: NDArray


@dataclass(frozen=True)
class _DirectSumUnitEvidence:
    owner: int
    separation: float
    basis: NDArray
    basis_snapshot: NDArray
    roots: tuple[NDArray, ...]
    root_snapshots: tuple[NDArray, ...]
    error_bounds: tuple[NDArray, ...]
    error_snapshots: tuple[NDArray, ...]
    arithmetic: tuple
    logdet_s_plus: float
    whitening_error: float
    duality_error: float
    logdet_error: float
    resolution_limited: bool
    correction_count: int


def _evidence_copy(value: NDArray) -> NDArray:
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


def _same_operands(operands: tuple[NDArray, NDArray], left: NDArray, right: NDArray) -> bool:
    return np.array_equal(operands[0], left) and np.array_equal(operands[1], right)


@dataclass
class SimilarityTransformResult:
    """One selected PSD penalty's determinant, root and inverse geometry."""

    logdet_s_plus: float
    S_pinv_plus: NDArray
    Q_plus: NDArray
    Q_zero: NDArray
    E_sqrt: NDArray
    rank: int
    _certificate: _PenaltyCertificate | None = None
    _component_factors: tuple[NDArray, ...] | None = None
    _support: _PenaltySupport | None = None
    _input_matrices: tuple[NDArray, ...] | None = None
    _input_lambdas: NDArray | None = None
    _correction_count: int = 0
    _gradient: NDArray | None = None
    _hessian: NDArray | None = None

    @property
    def Q_full(self) -> NDArray:
        return np.hstack([self.Q_plus, self.Q_zero])


def _gamma(count: int, unit: float = _EPS / 2) -> float:
    product = np.float64(count) * np.float64(unit)
    if product >= 1:
        raise PenaltyNumericalError("arithmetic error bound is unresolved")
    bound = product / (1 - product) / (1 - 3 * _UNIT_ROUNDOFF)
    return float(np.nextafter(float(bound), np.inf))


def _upper(value: NDArray | float) -> NDArray:
    with np.errstate(over="ignore"):
        result = np.asarray(np.maximum(value, 0), dtype=np.float64)
        result = np.nextafter(result, np.inf)
    return _finite_double(result, "arithmetic error bound")


def _norm_upper(value: NDArray) -> float:
    absolute = np.abs(np.asarray(value, dtype=np.float64))
    maximum = np.max(absolute, initial=0.0)
    if maximum == 0:
        return 0.0
    norm = maximum * np.sqrt(np.sum((absolute / maximum) ** 2, dtype=np.float64))
    return float(_upper(norm / (1 - _gamma(3 * absolute.size + 2, _UNIT_ROUNDOFF))))


def _positive_product(left: NDArray, right: NDArray) -> NDArray:
    """Upper bound for a nonnegative dot, including its own rounding.

    Native GEMM's componentwise gamma bound applies in the normal range.
    The remaining exponents use explicit gradual-underflow allowances.
    """
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    count = left.shape[-1]
    if left.ndim == right.ndim == 2 and left.shape[1] == right.shape[0]:
        maximum_left = np.max(left, initial=0.0)
        maximum_right = np.max(right, initial=0.0)
        if (
            np.isfinite(maximum_left)
            and np.isfinite(maximum_right)
            and np.min(left, initial=0.0) >= 0
            and np.min(right, initial=0.0) >= 0
        ):
            shape = (left.shape[0], right.shape[1])
            if maximum_left == 0 or maximum_right == 0:
                return np.zeros(shape)
            maximum_exponent = (
                math.frexp(float(maximum_left))[1]
                + math.frexp(float(maximum_right))[1]
                + (count - 1).bit_length()
            )
            # Every exact dot is strictly below 2**maximum_exponent.
            # Exponents avoid forming a product below the subnormal range.
            if maximum_exponent <= np.finfo(float).minexp - np.finfo(float).nmant:
                return np.full(shape, np.nextafter(0.0, 1.0))
            # Both operands are already finite, nonnegative binary64.
            # Reuse their maxima instead of rescanning/casting them.
            a_nonzero, b_nonzero = left[left > 0], right[right > 0]
            minimum_left, minimum_right = np.min(a_nonzero), np.min(b_nonzero)
            if minimum_left >= np.finfo(float).tiny and minimum_right >= np.finfo(float).tiny:
                minimum_exponent = (
                    math.frexp(float(minimum_left))[1] + math.frexp(float(minimum_right))[1]
                )
                # frexp mantissas are in [1/2, 1). These integer tests keep
                # every nonzero product normal and the positive sum finite.
                if minimum_exponent >= -1020 and maximum_exponent <= 1021:
                    return _positive_native_product(left, right)
    with np.errstate(over="ignore", invalid="ignore"):
        value = left @ right
    value = (value + (2 * count + 1) * _SMALLEST_SUBNORMAL) / (
        1 - _gamma(2 * count + 1, _UNIT_ROUNDOFF)
    )
    return _upper(value)


def _native_product(left: NDArray, right: NDArray) -> NDArray:
    """Native binary64 product; the enclosing caller supplies the error bound."""
    return np.asarray(left, dtype=np.float64) @ np.asarray(right, dtype=np.float64)


def _matmul_enclosed(
    left: NDArray, right: NDArray, *, _evidence: list[_ProductEvidence] | None = None
) -> tuple[NDArray, NDArray]:
    left_value, right_value = (
        np.asarray(left, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
    )
    magnitude = _positive_product(np.abs(left_value), np.abs(right_value))
    product_value = _native_product(left_value, right_value)
    result = _finite_double(product_value, "penalty factor product")
    # A length-k dot has at most k rounding factors per term, even though
    # it executes k products and k-1 additions. The positive magnitude bound
    # also proves that its partial sums cannot overflow. Gradual underflow
    # adds at most one minimum subnormal per executed operation.
    count = left.shape[-1]
    error = _gamma(count) * magnitude + (2 * count + 1) * _SMALLEST_SUBNORMAL
    error = _upper(error / (1 - _gamma(3)))
    if _evidence is not None:
        _evidence.append(
            _ProductEvidence(
                (_evidence_copy(left_value), _evidence_copy(right_value)),
                _evidence_copy(product_value),
                _evidence_copy(magnitude),
            )
        )
    return result, error


def _root_error_product(left: NDArray, right: NDArray) -> NDArray:
    """Reuse identical tiny error rows within the enclosed positive product."""
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if (
        left.ndim == right.ndim == 2
        and left.shape[0] > 1
        and left.shape[1] == right.shape[0]
        and np.all(np.isfinite(left))
        and np.all(left >= 0)
        and np.all(left <= np.finfo(float).tiny / 2)
        and np.all(left == left[:1])
    ):
        # These operands cannot pass the normal-range gate. Reusing one row
        # retains the inner dimension and every gradual-underflow allowance.
        row = _positive_product(left[:1], right)
        return np.repeat(row, left.shape[0], axis=0)
    return _positive_product(left, right)


def _basis_gram(support: _PenaltySupport, basis: NDArray) -> tuple[NDArray, NDArray]:
    """Memoize the unchanged support Gram, retaining its original enclosure."""
    if basis is not support.Q_plus:
        return _matmul_enclosed(basis.T, basis)
    arithmetic = (
        _EPS,
        _UNIT_ROUNDOFF,
        _SMALLEST_SUBNORMAL,
        _matmul_enclosed,
        _native_product,
        _positive_product,
        _gamma,
        _upper,
        _finite_double,
    )
    cached = support._basis_gram_evidence
    if (
        isinstance(cached, _BasisGramEvidence)
        and cached.owner == id(support)
        and cached.basis is basis
        and cached.arithmetic == arithmetic
        and np.array_equal(cached.snapshot, basis)
    ):
        return cached.gram, cached.error
    gram, error = _matmul_enclosed(basis.T, basis)
    evidence = _BasisGramEvidence(
        id(support),
        basis,
        _evidence_copy(basis),
        arithmetic,
        _evidence_copy(gram),
        _evidence_copy(error),
    )
    object.__setattr__(support, "_basis_gram_evidence", evidence)
    return evidence.gram, evidence.error


def _inverse_gram_enclosed(inverse_root: NDArray, eta: float) -> tuple[NDArray, NDArray]:
    """Materialize the inverse after admission using a bounded native Gram.

    Native GEMM has a componentwise gamma bound for the stored float64 J.
    The spectral metric uncertainty couples arbitrary rows of J, so its
    entrywise bound uses the outer product of upper bounds on their norms.
    """
    J = np.asarray(inverse_root, dtype=np.float64)
    rank = J.shape[1]
    nonzero = np.abs(J[J != 0])
    normal = np.all(np.isfinite(J)) and (
        not nonzero.size
        or (
            np.min(nonzero) >= np.nextafter(np.sqrt(np.finfo(float).tiny), np.inf)
            and np.max(nonzero) <= np.sqrt(np.finfo(float).max / (4 * max(rank, 1)))
        )
    )
    if not normal:
        inverse, product_rounding = _matmul_enclosed(J, J.T)
        rounding = product_rounding
        row_squares = _upper(np.diag(inverse) + np.diag(rounding))
    else:
        magnitude = _positive_native_product(np.abs(J), np.abs(J.T))
        inverse = J @ J.T
        gamma = _gamma(2 * rank + 1)
        rounding = gamma * magnitude
        # Signed partial sums may underflow despite the normal-product gate.
        rounding += (2 * rank + 1) * _SMALLEST_SUBNORMAL / (1 - gamma)
        row_squares = _upper(np.diag(magnitude))
    row_norms = _upper(np.sqrt(row_squares) / (1 - _gamma(4, _UNIT_ROUNDOFF)))
    row_products = _positive_product(row_norms[:, None], row_norms[None, :])
    error = rounding + np.float64(eta) / (1 - np.float64(eta)) * row_products
    return inverse, _upper((error + 32 * _SMALLEST_SUBNORMAL) / (1 - _gamma(32, _UNIT_ROUNDOFF)))


def _trace_bound(value: NDArray, error: NDArray) -> float:
    diagonal = np.diag(value)
    trace = np.sum(diagonal, dtype=np.float64)
    bound = np.sum(np.diag(error), dtype=np.float64)
    bound += _gamma(2 * len(diagonal) + 1, _UNIT_ROUNDOFF) * np.sum(np.abs(diagonal))
    return float(_upper((abs(trace) + bound) / (1 - _gamma(4 * len(diagonal) + 4, _UNIT_ROUNDOFF))))


def _logdet_defect_bound(product: NDArray, error: NDArray) -> float:
    """Trace-series bound, retaining cancellation-free second-order terms."""
    defect = product - np.eye(len(product))
    error = _upper((error + _gamma(1) * np.abs(defect) + _SMALLEST_SUBNORMAL) / (1 - _gamma(3)))
    radius = float(_upper(_norm_upper(defect) + _norm_upper(error)))
    if radius >= 1:
        return np.inf
    # tr(log(I+D)) = tr(D) + remainder. For k >= 2,
    # |tr(D**k)| <= ||D||_F**2 * ||D||_2**(k-2).
    return float(
        _upper((_trace_bound(defect, error) + radius**2 / (2 * (1 - radius))) / (1 - _gamma(6)))
    )


def _materialization_logdet_bound(
    left: NDArray,
    right: NDArray,
    product: NDArray,
    inverse: NDArray,
    input_bound: NDArray | None = None,
    *,
    _product_evidence: _ProductEvidence | None = None,
    _duality_evidence: list[_DualityEvidence] | None = None,
) -> float:
    """Enclose the determinant effect of an observed, signed product residual."""
    if _product_evidence is not None and _same_operands(_product_evidence.operands, left, right):
        product_value = _product_evidence.product
        magnitude = _product_evidence.magnitude
    else:
        product_value = np.asarray(left, dtype=np.float64) @ np.asarray(right, dtype=np.float64)
        magnitude = _positive_product(np.abs(left), np.abs(right))
    residual = product_value - product
    uncertain = _gamma(left.shape[-1]) * magnitude
    uncertain += (2 * left.shape[-1] + 1) * _SMALLEST_SUBNORMAL
    uncertain += _gamma(1) * np.abs(residual) + _SMALLEST_SUBNORMAL
    if input_bound is not None:
        uncertain += input_bound
    uncertain = _upper(uncertain / (1 - _gamma(6)))
    action, error = _matmul_enclosed(residual, inverse)
    error = _upper(error + _positive_product(_upper(uncertain), np.abs(inverse)))
    dual, dual_error = _matmul_enclosed(product, inverse)
    if _duality_evidence is not None:
        _duality_evidence.append(
            _DualityEvidence(
                (_evidence_copy(product), _evidence_copy(inverse)),
                _evidence_copy(dual),
                _evidence_copy(dual_error),
            )
        )
    defect = dual - np.eye(len(dual))
    defect_error = _upper(
        (dual_error + _gamma(1) * np.abs(defect) + _SMALLEST_SUBNORMAL) / (1 - _gamma(3))
    )
    duality = float(_upper(_norm_upper(defect) + _norm_upper(defect_error)))
    norm = float(_upper(_norm_upper(action) + _norm_upper(error)))
    if duality >= 1 or norm >= 1 - duality:
        return np.inf
    relative = float(_upper(norm / (1 - duality) / (1 - _gamma(2))))
    if relative >= 1:
        return np.inf
    return float(
        _upper(
            (
                _trace_bound(action, error)
                + norm * duality / (1 - duality)
                + relative**2 / (2 * (1 - relative))
                + 8 * _SMALLEST_SUBNORMAL
            )
            / (1 - _gamma(8))
        )
    )


def _certified_congruence(basis: NDArray, matrix: NDArray) -> tuple[NDArray, NDArray]:
    """``B' S B`` for the symmetric part ``S`` of ``W``, and an upward enclosure of its error.

    A quadratic form sees only ``S``; forming it costs at most one rounding,
    ``|S^ - S| <= u |S^| / (1 - u)``, carried through ``|B|' . |B|``. Each product comes from
    ``_matmul_enclosed`` sharpened entrywise by Dot2 (``_refine_product``; Ogita, Rump and Oishi
    2005), the first product's enclosure carried through the second:
    ``|T^ B^ - S B| <= E_M + E_T |B|``, ``T^ = fl(B' S)``. Plain products would leave
    ``gamma_{2n} |B|' |S| |B|``, more than a skewed spline penalty's tail eigenvalue. One
    computed triangle is mirrored under the larger of the two mirrored enclosures.
    """
    basis = np.asarray(basis, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)
    symmetric = matrix if np.array_equal(matrix, matrix.T) else 0.5 * (matrix + matrix.T)
    left = np.ascontiguousarray(basis.T)
    first, first_error = _matmul_enclosed(left, symmetric)
    _refine_product(left, symmetric, first, first_error)
    product, error = _matmul_enclosed(first, basis)
    _refine_product(first, basis, product, error)
    radius = error + _positive_product(first_error, np.abs(basis))
    if symmetric is not matrix:
        rounding = _upper(_UNIT_ROUNDOFF * np.abs(symmetric) / (1 - _UNIT_ROUNDOFF))
        radius = radius + _positive_product(
            _positive_product(np.abs(left), rounding), np.abs(basis)
        )
    radius = _upper(radius / (1 - _gamma(2)))
    radius = np.maximum(radius, radius.T)
    product = np.triu(product) + np.triu(product, 1).T
    return product, radius


def _certifies_positive_definite(matrix: NDArray, radius: NDArray) -> bool:
    """Whether every symmetric ``X`` with ``|X - matrix| <= radius`` is positive definite.

    Rump, *Verification of positive definiteness*, BIT 46 (2006), Corollary 2.7
    with bound I of section 3: with ``c >= gamma_{k+1} (1 - gamma_{k+1})^-1
    tr(A) + k M eta`` (``M = 3 (2k + max a_ii)``, ``eta`` the smallest
    subnormal) and ``r >= ||radius||_2``, a floating-point Cholesky of ``A``
    with its diagonal lowered by ``c + r`` (Lemma 2.5's rounding) that runs to
    completion proves it. The analysis holds for any order of the inner sums,
    so the substitution below may use any dot product; it is unblocked so no
    other algorithm's rounding enters.
    """
    a = np.asarray(matrix, dtype=np.float64)
    k = a.shape[0]
    diagonal = np.diag(a)
    if k == 0:
        return True
    if not np.all(np.isfinite(a)) or np.any(diagonal < 0) or np.any(a != a.T):
        return False
    gamma = _gamma(k + 1)
    eta = np.nextafter(0.0, 1.0)
    trace = float(_upper(np.sum(diagonal) / (1 - _gamma(k))))
    shift = float(
        _upper(
            gamma / (1 - gamma) * trace / (1 - _gamma(2))
            + k * 3 * (2 * k + float(np.max(diagonal))) * eta
            + _norm_upper(radius)
        )
    )
    phi = _UNIT_ROUNDOFF * (1 + 2 * _UNIT_ROUNDOFF)
    lowered = diagonal - shift
    reduced = a.copy()
    reduced[np.diag_indices(k)] = lowered - phi * np.abs(lowered)
    factor = np.zeros_like(reduced)
    for j in range(k):
        column = factor[:j, j]
        pivot = reduced[j, j] - column @ column
        if not pivot > 0:
            return False
        factor[j, j] = np.sqrt(pivot)
        factor[j, j + 1 :] = (reduced[j, j + 1 :] - column @ factor[:j, j + 1 :]) / factor[j, j]
    return bool(np.all(np.isfinite(factor)))


def _certifies_rank_at_least(matrix: NDArray, rank: int, vectors: NDArray | None = None) -> bool:
    """Whether symmetric ``matrix`` certifiably has at least ``rank`` positive eigenvalues.

    For any ``V`` of ``rank`` columns with ``V' W V`` positive definite, ``W``
    is positive on the ``rank``-dimensional range of ``V`` and so has that
    many positive eigenvalues (Courant-Fischer; ``V`` need not be
    orthonormal). ``V`` is the computed leading eigenvectors (``vectors``
    from ``eigh``, ascending, when the caller has them); the congruence is
    certified with its formation error by Rump's test.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if not 0 < rank <= matrix.shape[0]:
        return False
    if vectors is None:
        vectors = np.linalg.eigh(matrix)[1]
    product, radius = _certified_congruence(vectors[:, -rank:], matrix)
    return _certifies_positive_definite(product, radius)


def _weights(lambdas: NDArray, count: int) -> NDArray:
    source = np.asarray(lambdas)
    if np.iscomplexobj(source):
        raise ValueError("smoothing parameters must be finite and non-negative")
    values = np.asarray(source, dtype=np.float64)
    if values.shape != (count,) or np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError(
            "smoothing parameters must be finite and non-negative with one per component"
        )
    return values


def _separation_parameter(eps_rank: float | None) -> float:
    value = _EPS ** (1 / 3) if eps_rank is None else float(eps_rank)
    if not np.isfinite(value) or not 0 < value < 1:
        raise ValueError("eps_rank must be finite and strictly between zero and one")
    return value


def similarity_transform_logdet(
    penalty_matrices: list[NDArray],
    lambdas: NDArray,
    eps_rank: float | None = None,
) -> SimilarityTransformResult:
    """Evaluate a finite PSD sum without a positive-weight rank decision.

    eps_rank controls separation only. Exact-zero weights are inactive.
    Numerical inability to retain support or materialize a required output
    raises PenaltyNumericalError rather than reducing rank.
    """
    if not penalty_matrices:
        raise ValueError("at least one penalty matrix is required")
    values = _weights(lambdas, len(penalty_matrices))
    support = _penalty_support(penalty_matrices)
    result = _evaluate_penalty_support(support, values, _separation_parameter(eps_rank))
    result._input_matrices = tuple(_readonly(matrix) for matrix in penalty_matrices)
    return result


def _reference_root_actions(
    roots: Sequence[NDArray],
    lambdas: NDArray,
    inverse_root: NDArray,
    *,
    _refine: bool = True,
) -> tuple[tuple[NDArray, ...], tuple[NDArray, ...]]:
    """Fresh reference actions with componentwise arithmetic bounds.

    Every product and its bound use binary64, with selective scalar Dot2
    refinement when the native product cannot meet the admission budget.
    """
    values = _weights(lambdas, len(roots))
    J = np.asarray(inverse_root, dtype=np.float64)
    actions, bounds = [], []
    rows, rank = sum(len(root) for root in roots), J.shape[1]
    budget = _gamma(8 * (rows + J.shape[0] + rank + len(roots) + 1))
    dot_budget = budget / (8 * max(rank, 1) * math.sqrt(max(rows, 1)))
    for root, weight in zip(roots, values, strict=True):
        H = np.sqrt(weight) * np.asarray(root, dtype=np.float64)
        magnitude = _positive_product(np.abs(H), np.abs(J))
        product_value = _native_product(H, J)
        action = _finite_double(product_value, "reference root action")
        error = _gamma(2 * root.shape[1] + 4, _UNIT_ROUNDOFF) * magnitude
        # Scaling a root entry can underflow before its multiplication by J.
        # That absolute error must follow the action through J.
        scaling_underflow = np.where((root != 0) & (weight != 0), _SMALLEST_SUBNORMAL, 0.0)
        error += _positive_product(scaling_underflow, np.abs(J))
        error += (2 * root.shape[1] + 4) * _SMALLEST_SUBNORMAL
        selected = np.argwhere(error > dot_budget) if _refine else np.empty((0, 2), dtype=int)
        if len(selected):
            try:
                # The scalar Dot2 enclosure needs |root| @ |J|, not the
                # rounded weighted H magnitude. Build it once per component.
                # All reuse ends here: a changed root, weight or J recomputes.
                dot_magnitude = _positive_product(np.abs(root), np.abs(J))
                dots, dot_error, success = _dot2_entries(root, J, selected, dot_magnitude)
                row, column = selected.T
                scale = np.sqrt(weight)
                scale_error = _gamma(1, _UNIT_ROUNDOFF) * abs(scale) + _SMALLEST_SUBNORMAL
                scaled = scale * dots
                refined = _finite_double(scaled, "compensated root action")
                refined_error = (
                    abs(scale) * dot_error
                    + scale_error * (np.abs(dots) + dot_error)
                    + _gamma(1, _UNIT_ROUNDOFF) * np.abs(scaled)
                    + 2 * _SMALLEST_SUBNORMAL
                )
                refined_error = _upper(refined_error / (1 - _gamma(12, _UNIT_ROUNDOFF)))
                use = success & (refined_error < error[row, column])
                action[row[use], column[use]] = refined[use]
                error[row[use], column[use]] = refined_error[use]
                selected = selected[~use]
            except PenaltyNumericalError:
                # A batch magnitude or scaled bound can exceed the range
                # even when individual selected entries remain refinable.
                pass
        for row, column in selected:
            try:
                dot, dot_error = _compensated_dot(root[row], J[:, column])
                scale = np.sqrt(weight)
                scale_error = _gamma(1, _UNIT_ROUNDOFF) * abs(scale) + _SMALLEST_SUBNORMAL
                scaled = scale * np.float64(dot)
                refined = float(_finite_double(scaled, "compensated root action"))
                refined_error = (
                    abs(scale) * dot_error
                    + scale_error * (abs(dot) + dot_error)
                    + _gamma(1, _UNIT_ROUNDOFF) * abs(scaled)
                    + 2 * _SMALLEST_SUBNORMAL
                )
                refined_error = float(_upper(refined_error / (1 - _gamma(12, _UNIT_ROUNDOFF))))
            except PenaltyNumericalError:
                continue
            if refined_error < error[row, column]:
                action[row, column] = refined
                error[row, column] = refined_error
        actions.append(action)
        bounds.append(_upper(error / (1 - _gamma(8))))
    return tuple(actions), tuple(bounds)


def _two_product_error(left: float, right: float, product: float) -> float:
    fma = getattr(math, "fma", None)
    if fma is not None:
        return fma(left, right, -product)
    # Ogita, Rump and Oishi (2005), Algorithm 3.3; Python 3.12 fallback.
    splitter = float(2**27 + 1)
    a, b = splitter * left, splitter * right
    if not math.isfinite(a) or not math.isfinite(b):
        raise PenaltyNumericalError("compensated product requires exponent scaling")
    left_high, right_high = a - (a - left), b - (b - right)
    left_low, right_low = left - left_high, right - right_high
    return left_low * right_low - (
        ((product - left_high * right_high) - left_low * right_high) - left_high * right_low
    )


def _python_dot2_value(x: NDArray, y: NDArray) -> float:
    """The value recurrence shared by scalar and tiny-batch Dot2 refinement."""
    if not len(x):
        return 0.0
    product = float(x[0]) * float(y[0])
    correction = _two_product_error(float(x[0]), float(y[0]), product)
    for a, b in zip(x[1:], y[1:], strict=True):
        a, b = float(a), float(b)
        term = a * b
        term_error = _two_product_error(a, b, term)
        updated = product + term
        recovered = updated - product
        addition_error = (product - (updated - recovered)) + (term - recovered)
        correction += addition_error + term_error
        product = updated
    return product + correction


def _compensated_dot(left: NDArray, right: NDArray) -> tuple[float, float]:
    """Dot2 with its computed-value enclosure, not a rounding heuristic.

    Ogita, Rump and Oishi (2005), Algorithms 3.1/3.3/3.5 and 5.3,
    Proposition 5.5, with gradual-underflow allowances for each operation.
    """
    if not len(left):
        return 0.0, 0.0
    x = _finite_double(left, "compensated operand")
    y = _finite_double(right, "compensated operand")
    magnitude = float(_positive_product(np.abs(x)[None, :], np.abs(y)[:, None])[0, 0])
    value, compiled = (
        _dot2_value(_native_operand(x), _native_operand(y))
        if len(x) >= _DOT2_NATIVE_MIN_WORK
        else (0.0, False)
    )
    if not compiled:
        value = _python_dot2_value(x, y)
    if not math.isfinite(value):
        raise PenaltyNumericalError("compensated dot is not representable")
    unit = _UNIT_ROUNDOFF
    count = len(x)
    error = (
        unit * abs(value)
        + np.float64(_gamma(count)) ** 2 * magnitude
        + 5 * count * _SMALLEST_SUBNORMAL
    ) / (1 - unit)
    return value, float(_upper(error / (1 - _gamma(12, _UNIT_ROUNDOFF))))


def _dot2_entries(
    left: NDArray,
    right: NDArray,
    selected: NDArray,
    magnitude: NDArray,
    native_right_t: NDArray | None = None,
) -> tuple[NDArray, NDArray, NDArray]:
    """``_compensated_dot`` of the selected ``left @ right`` entries, batched.

    Each value is the scalar recurrence's value. Each enclosure is its formula,
    with ``magnitude`` enclosing ``|left| @ |right|`` for all entries at once.
    Entries flagged False need the scalar ``_compensated_dot`` range fallback.
    ``native_right_t`` is ``right`` transposed as the native kernel takes it,
    for a caller that passes the same ``right`` block after block.
    """
    if len(selected) * left.shape[1] >= _DOT2_NATIVE_MIN_WORK:
        if native_right_t is None:
            native_right_t = _native_operand(np.transpose(right))
        dots, success = _dot2_selected(
            _native_operand(left),
            native_right_t,
            np.ascontiguousarray(selected, dtype=np.int64),
        )
    else:
        # Keep shared enclosures for tiny batches without paying
        # native-kernel startup or revalidating every scalar dot.
        dots = np.array([_python_dot2_value(left[r], right[:, c]) for r, c in selected])
        success = np.isfinite(dots)
    row, column = selected.T
    unit, inner = _UNIT_ROUNDOFF, left.shape[1]
    dot_error = (
        unit * np.abs(dots)
        + np.float64(_gamma(inner)) ** 2 * magnitude[row, column]
        + 5 * inner * _SMALLEST_SUBNORMAL
    ) / (1 - unit)
    return dots, _upper(dot_error / (1 - _gamma(12, _UNIT_ROUNDOFF))), success


def _refine_product(left: NDArray, right: NDArray, value: NDArray, error: NDArray) -> None:
    """Adopt every ``left @ right`` Dot2 entry whose enclosure is sharper, in place.

    Replaces an entry-by-entry ``_compensated_dot`` loop with the same values
    and exceptions. Only the shared ``|left| @ |right|`` bound's rounding differs.
    Output rows are refined in blocks of at most ``_DOT2_BATCH_ENTRIES``
    entries, so the batch's index, value, bound and magnitude arrays stay
    bounded however wide the product is, as the loop's scalar state was.
    """
    n_rows, n_cols = value.shape
    block_rows = max(1, _DOT2_BATCH_ENTRIES // max(n_cols, 1))
    # Normalised once: each block then views the same native operands, the
    # transpose included (the native kernel reads ``right`` by columns).
    absolute_right, native_right = np.abs(right), _native_operand(right)
    native_right_t = _native_operand(np.transpose(native_right))
    for start in range(0, n_rows, block_rows):
        block = left[start : start + block_rows]
        selected = np.argwhere(np.ones((block.shape[0], n_cols), dtype=bool))
        try:
            magnitude = _positive_product(np.abs(block), absolute_right)
            dots, bounds, success = _dot2_entries(
                block, native_right, selected, magnitude, native_right_t
            )
        except PenaltyNumericalError:
            # The scalar loop below reproduces the entry that cannot be enclosed.
            dots = bounds = np.zeros(len(selected))
            success = np.zeros(len(selected), dtype=bool)
        row, column = selected.T
        row = row + start
        use = success & (bounds < error[row, column])
        value[row[use], column[use]] = dots[use]
        error[row[use], column[use]] = bounds[use]
        for r, c in zip(row[~success], column[~success], strict=True):
            corrected, bound = _compensated_dot(left[r], right[:, c])
            if bound < error[r, c]:
                value[r, c], error[r, c] = corrected, bound


def _squared_norm_enclosed(value: NDArray, error: NDArray) -> tuple[float, float]:
    """A Dot2 squared norm, plus entrywise input perturbations.

    All callers pass admitted near-isometric factors or their cross products,
    so their entries and squared norms are in the float64 exponent range.
    The positive dot bounds 2*|value|*error + error**2 without squaring tiny
    bounds before their contribution has been enclosed.
    """
    flat, uncertainty = np.ravel(value), np.ravel(error)
    result, arithmetic = _compensated_dot(flat, flat)
    perturbation = _positive_product(
        _upper(2 * np.abs(flat) + uncertainty)[None, :], uncertainty[:, None]
    )[0, 0]
    return result, float(_upper(arithmetic + perturbation))


def _reference_correct_once(
    roots: Sequence[NDArray],
    lambdas: NDArray,
    E: NDArray,
    J: NDArray,
    logdet: float,
    *,
    _evidence: list | None = None,
    _refine: bool = True,
) -> tuple[NDArray, NDArray, float, tuple[NDArray, ...]]:
    actions, action_bounds = _reference_root_actions(roots, lambdas, J, _refine=_refine)
    stacked = np.vstack(actions)
    upper = scipy.linalg.qr(stacked, mode="r", check_finite=False)[0][: J.shape[1]]
    if upper.shape != (J.shape[1], J.shape[1]) or np.any(np.diag(upper) == 0):
        raise PenaltyNumericalError("reference QR cannot retain the fixed support")
    product_evidence = [] if _evidence is not None else None
    new_E, root_error = _matmul_enclosed(upper, E, _evidence=product_evidence)
    new_J = _triangular_solve(upper.T, J.T).T
    _finite_double(new_J, "corrected inverse root")
    terms = [2 * math.log(abs(v)) for v in np.diag(upper)]
    new_logdet = math.fsum([logdet, *terms])
    # The same substitution as new_J, so Higham's Theorem 8.5 bounds both
    # residuals in _stored_factor_bound.
    solved = _triangular_solve(upper.T, stacked.T).T
    offsets = np.cumsum([len(action) for action in actions])[:-1]
    factors = tuple(np.split(solved, offsets))
    if _evidence is not None:
        duality_evidence = []
        materialization = _materialization_logdet_bound(
            upper,
            E,
            new_E,
            new_J,
            _product_evidence=product_evidence[0],
            _duality_evidence=duality_evidence,
        )
        _evidence.append(
            (
                root_error,
                math.fsum(map(abs, terms)),
                _gamma(4 * len(terms) + 2) * (abs(logdet) + math.fsum(map(abs, terms))),
                materialization,
                duality_evidence[0],
                _StoredFactorEvidence(upper, action_bounds),
            )
        )
    return new_E, new_J, new_logdet, factors


def _stored_factor_bound(
    roots: Sequence[NDArray],
    lambdas: NDArray,
    inverse_root: NDArray,
    factors: Sequence[NDArray],
    evidence: _StoredFactorEvidence,
) -> float:
    """Bound ``||H_k J - F_k||_F`` summed over components, or 0 when unresolved.

    With ``H_k = sqrt(lambda_k) R_k``, the correction's ``A_k`` (within ``B_k`` of ``H_k J_old``),
    its QR factor ``U``, ``F_k U = A_k``, ``J U = J_old``, ``P = J_old - J U`` and
    ``Q_k = A_k - F_k U``, exactly ``H_k J - F_k = ((H_k J_old - A_k) - H_k P + Q_k) U^{-1}``.
    Higham (2002, Thm 8.5) row by row gives ``|P| <= gamma_r |J| |U|`` and
    ``|Q_k| <= gamma_r |F_k| |U|`` for rank ``r``, plus half a subnormal per product and quotient
    under gradual underflow; ``H_k P``, the rounded ``J``'s representation error, is met in full
    by any reference. With ``D = sign(diag U)``, ``||U^{-1}||_2 <= 1 / (1 - ||I - D U||_F)``
    (Golub and Van Loan, 4th ed., Lemma 2.3.3); without that bound nothing is charged.
    """
    upper = evidence.upper
    rank = len(upper)
    signs = np.sign(np.diag(upper))
    defect = _upper(_norm_upper(signs[:, None] * upper - np.eye(rank)) / (1 - _gamma(1)))
    if not defect < 1:
        return 0.0
    inverse_norm = float(_upper(1 / (1 - defect) / (1 - _gamma(3))))
    absolute_upper = np.abs(upper)
    underflow = (rank + 1 + float(np.max(np.abs(np.diag(upper))))) * _SMALLEST_SUBNORMAL
    solve = _gamma(rank)

    def residual(solution: NDArray) -> NDArray:
        magnitude = _positive_product(np.abs(solution), absolute_upper)
        return _upper((solve * magnitude + underflow) / (1 - _gamma(3)))

    representation = residual(inverse_root)
    terms = [
        _norm_upper(bound)
        + _norm_upper(
            _positive_product(
                _upper((np.sqrt(weight) * np.abs(root) + _SMALLEST_SUBNORMAL) / (1 - _gamma(3))),
                representation,
            )
        )
        + _norm_upper(residual(factor))
        for root, weight, factor, bound in zip(
            roots, lambdas, factors, evidence.action_bounds, strict=True
        )
        if len(root)
    ]
    return float(_upper(inverse_norm * math.fsum(terms) / (1 - _gamma(len(terms) + 2))))


def _triangular_solve(matrix: NDArray, rhs: NDArray) -> NDArray:
    """Substitution with a scaled RHS, without a reciprocal coordinate basis."""
    A = np.asarray(matrix, dtype=np.float64)
    result = np.array(rhs, dtype=np.float64, copy=True)
    for i in range(len(A)):
        if A[i, i] == 0:
            raise PenaltyNumericalError("singular coordinate triangular factor")
        result[i] = (result[i] - A[i, :i] @ result[:i]) / A[i, i]
    if not np.all(np.isfinite(result)):
        raise PenaltyNumericalError("coordinate inverse action is not representable")
    return result


def _candidate_product(left: NDArray, right: NDArray) -> NDArray | None:
    """Choose a coordinate proposal; reference certificates remain separate."""
    for operand in (left, right):
        absolute = np.abs(operand)
        if not np.all(np.isfinite(absolute)) or np.any(
            (absolute != 0) & ((absolute < 2.0**-128) | (absolute > 2.0**128))
        ):
            return None
    # Normal binary64 operands/products and any addressable inner dimension
    # fit safely in this envelope. Accuracy here only changes the proposed C.
    return left @ right


def _direct_candidate(
    support: _PenaltySupport,
    values: NDArray,
    separation: float,
    *,
    _native_candidate: bool = False,
) -> tuple[NDArray, NDArray, float, float, float] | None:
    """Native full-rank QR after safe column scaling, when well conditioned."""
    rank, width = support.rank, support.Q_plus.shape[0]
    basis = np.eye(width) if rank == width else support.Q_plus
    stack = np.vstack(
        [np.sqrt(value) * root for root, value in zip(support.component_roots, values, strict=True)]
    )
    weighted = _candidate_product(stack, basis) if _native_candidate else None
    if weighted is None:
        # Packed copy: Q_plus is a strided slice and matmul rounding depends on layout.
        weighted = _native_product(stack, basis.copy(order="K"))
    maxima = np.max(np.abs(weighted), axis=0)
    if np.any(maxima == 0):
        return None
    scales = maxima * np.sqrt(np.sum((weighted / maxima) ** 2, axis=0))
    normalized = _finite_double(weighted / scales, "scaled reference roots")
    upper = scipy.linalg.qr(normalized, mode="r", check_finite=False)[0][:rank]
    if np.any(np.diag(upper) == 0):
        return None
    inverse = scipy.linalg.solve_triangular(upper, np.eye(rank), check_finite=False)
    condition = np.linalg.norm(upper, ord=np.inf) * np.linalg.norm(inverse, ord=np.inf)
    if not np.isfinite(condition) or condition * min(separation, _EPS * rank) >= 1:
        return None
    compact = upper * scales
    product_evidence = []
    E, E_error = _matmul_enclosed(compact, basis.T, _evidence=product_evidence)
    magnitude = product_evidence[0].magnitude
    E_error = _upper(E_error + _gamma(1, _UNIT_ROUNDOFF) * magnitude)
    inverse = _triangular_solve(upper[::-1, ::-1], np.eye(rank)[::-1])[::-1]
    J = basis @ (inverse / scales[:, None])
    _finite_double(J, "candidate inverse root")
    terms = [
        *(2 * float(np.log(v)) for v in scales),
        *(2 * math.log(abs(v)) for v in np.diag(upper)),
    ]
    volume_scale = rank + math.fsum(map(abs, terms))
    gram, gram_error = _basis_gram(support, basis)
    # det((C B.T)(C B.T).T) = det(C)**2 det(B.T B): one basis-volume charge.
    basis_log_error = _logdet_defect_bound(gram, gram_error)
    materialization = _materialization_logdet_bound(
        compact,
        basis.T,
        E,
        J,
        _gamma(1, _UNIT_ROUNDOFF) * magnitude,
        _product_evidence=product_evidence[0],
    )
    if not np.isfinite(basis_log_error) or not np.isfinite(materialization):
        return None
    log_error = _gamma(4 * len(terms) + 4) * volume_scale + basis_log_error + 2 * materialization
    return E, J, math.fsum(terms), log_error, volume_scale


def _separated_candidate(
    support: _PenaltySupport,
    values: NDArray,
    separation: float,
    *,
    _native_candidate: bool = False,
) -> tuple[NDArray, NDArray, float, float, float]:
    """Independent root rows precondition the unchanged reference sum."""
    direct = (
        _direct_candidate(support, values, separation, _native_candidate=True)
        if _native_candidate
        else _direct_candidate(support, values, separation)
    )
    if direct is not None:
        return direct
    if _native_candidate:
        raise PenaltyNumericalError("native proposal cannot span the fixed penalty support")
    rank = support.rank
    candidates = []
    for owner, coordinates in enumerate(support.balanced_coordinates):
        if values[owner] == 0:
            continue
        log_scale = math.log(values[owner]) / 2 + support.root_log_scales[owner]
        for row in coordinates:
            norm = float(np.linalg.norm(row))
            if norm:
                candidates.append((log_scale + math.log(norm), log_scale, row))
    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen, logs = [], []
    rotation = np.zeros((rank, rank))
    for threshold in (
        max(separation, SHARED_RANK_POLICY.factor_rcond),
        SHARED_RANK_POLICY.factor_rcond,
    ):
        chosen, logs = [], []
        for _, log_scale, row in candidates:
            residual = row.copy()
            previous = rotation[:, : len(chosen)]
            for _ in range(2):
                residual -= previous @ (previous.T @ residual)
            norm = float(np.linalg.norm(residual))
            if norm <= threshold * float(np.linalg.norm(row)):
                continue
            rotation[:, len(chosen)] = residual / norm
            chosen.append(row)
            logs.append(log_scale)
            if len(chosen) == rank:
                break
        if len(chosen) == rank:
            break
    if len(chosen) != rank:
        raise PenaltyNumericalError("candidate cannot span the fixed penalty support")
    coordinates = np.asarray(chosen, dtype=np.float64) @ rotation
    # These are candidate zeros only. Omitted components and entries remain
    # present in every reference correction and fresh certificate.
    coordinates[np.triu_indices(rank, 1)] = 0
    weighted = np.exp(np.asarray(logs, dtype=np.float64))[:, None] * coordinates
    maxima = np.max(np.abs(weighted), axis=0)
    scales = maxima * np.sqrt(np.sum((weighted / maxima) ** 2, axis=0))
    normalized = _finite_double(weighted / scales, "scaled candidate roots")
    upper = scipy.linalg.qr(normalized, mode="r", check_finite=False)[0][:rank]
    if np.any(np.diag(upper) == 0):
        raise PenaltyNumericalError("zero candidate pivot on fixed penalty support")
    compact = (upper * scales) @ rotation.T @ support.coordinate_triangular.T
    E, E_error = _matmul_enclosed(compact, support.Q_plus.T)
    rhs = _triangular_solve(upper[::-1, ::-1], np.eye(rank)[::-1])[::-1]
    rhs = rotation @ (rhs / scales[:, None])
    solved = _triangular_solve(support.coordinate_triangular.T, rhs)
    J = support.Q_plus @ solved
    _finite_double(J, "candidate inverse root")
    terms = [
        *(2 * math.log(abs(v)) for v in np.diag(support.coordinate_triangular)),
        *(2 * float(np.log(v)) for v in scales),
        *(2 * math.log(abs(v)) for v in np.diag(upper)),
    ]
    volume_scale = rank + math.fsum(map(abs, terms))
    logdet = math.fsum(terms)
    sign, volume = np.linalg.slogdet(support.Q_plus.T @ support.Q_plus)
    if sign <= 0:
        raise PenaltyNumericalError("invalid support coordinate volume")
    logdet += volume
    product_error = _norm_upper(_positive_product(E_error, np.abs(J)))
    log_error = _gamma(4 * len(terms) + 4) * volume_scale
    log_error += 2 * rank * product_error + _gamma(4 * rank + 4) * rank
    return E, J, logdet, log_error, volume_scale


def _whitening_certificate(
    actions: Sequence[NDArray],
    action_bounds: Sequence[NDArray],
    E: NDArray,
    J: NDArray,
    *,
    _duality: float | None = None,
    _evidence: list | None = None,
) -> tuple[float, float]:
    Z, B = np.vstack(actions), np.vstack(action_bounds)
    gram, multiplication_bound = _matmul_enclosed(Z.T, Z)
    error = multiplication_bound
    error += _positive_product(np.abs(Z.T), B)
    error += _positive_product(B.T, np.abs(Z))
    error += _positive_product(B.T, B)
    error = _upper(error / (1 - _gamma(4)))
    if _evidence is not None:
        _evidence.append((gram, error))
    defect = gram - np.eye(J.shape[1])
    defect_error = _upper(
        (error + _gamma(1) * np.abs(defect) + _SMALLEST_SUBNORMAL) / (1 - _gamma(3))
    )
    eta = _norm_upper(defect) + _norm_upper(defect_error)
    if _duality is None:
        product, product_bound = _matmul_enclosed(E, J)
        duality = _norm_upper(product - np.eye(J.shape[1]))
        duality += _norm_upper(product_bound)
        _duality = float(np.nextafter(duality, np.inf))
    return float(np.nextafter(eta, np.inf)), _duality


def _cross_value(left: NDArray, right: NDArray) -> tuple[float, NDArray, NDArray]:
    product, bound = _matmul_enclosed(left, right.T)
    value, _ = _compensated_dot(product.ravel(), product.ravel())
    return value, product, bound


def _positive_native_product(left: NDArray, right: NDArray) -> NDArray:
    count = left.shape[-1]
    value = left @ right
    allowance = _gamma(2 * count + 4)
    underflow = (2 * count + 1) * np.nextafter(0.0, 1.0)
    return _upper((value + underflow) / (1 - allowance))


def _component_gram(factor: NDArray, bound: NDArray) -> tuple[NDArray, NDArray]:
    gram = factor.T @ factor
    arithmetic = _gamma(2 * len(factor) + 1) * _positive_native_product(
        np.abs(factor.T), np.abs(factor)
    )
    error = (
        arithmetic
        + _positive_native_product(np.abs(factor.T), bound)
        + _positive_native_product(bound.T, np.abs(factor))
        + _positive_native_product(bound.T, bound)
    )
    return gram, _upper(error / (1 - _gamma(6)))


def _gram_cross(
    left: tuple[NDArray, NDArray], right: tuple[NDArray, NDArray], dimension: int
) -> tuple[float, float] | None:
    """Use a cheap Gram contraction only when cancellation is resolved."""
    A, A_error = left
    B, B_error = right
    value, error = _compensated_dot(A.ravel(), B.ravel())
    error += np.sum(np.abs(A) * B_error + A_error * np.abs(B) + A_error * B_error)
    error += 3 * A.size * _SMALLEST_SUBNORMAL  # Three perturbation products per entry.
    error = float(_upper(error / (1 - _gamma(6 * A.size + 4, _UNIT_ROUNDOFF))))
    if value <= 0 or error > _gamma(8 * dimension) * value:
        return None
    return value, error


def _derivative_values(
    factors: Sequence[NDArray], bounds: Sequence[NDArray], eta: float
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    count = len(factors)
    row_counts = np.array([len(factor) for factor in factors], dtype=float)
    if count and 0 <= eta < 1 and row_counts.sum() == factors[0].shape[1]:
        # The caller's fresh whitening certificate establishes full row rank.
        # With N=r, det+(F.T D**2 F)=det(F F.T)*det(D)**2, so log-weight
        # derivatives are exact row counts even for nonorthogonal components.
        return row_counts, np.zeros((count, count)), np.zeros(count), np.zeros((count, count))
    gradient, gradient_error, trace_bounds, frobenius = np.zeros((4, count))
    d = float(_upper(eta / (1 - eta) / (1 - _gamma(2))))
    for i, (factor, bound) in enumerate(zip(factors, bounds, strict=True)):
        value, arithmetic = _squared_norm_enclosed(factor, bound)
        gradient[i], trace_bounds[i] = value, arithmetic
        trace_upper = float(_upper(value + arithmetic))
        # C_i = Z_i.T Z_i <= G = sum C_i and ||G-I||_F <= eta.
        # Thus ||C_i||_F**2 <= (1+eta) tr(C_i), also <= tr(C_i)**2.
        # Cauchy-Schwarz gives |tr((G^-1-I) C_i)| <= d ||C_i||_F.
        frobenius[i] = min(
            trace_upper,
            float(_upper(math.sqrt((1 + eta) * trace_upper) / (1 - _gamma(4)))),
        )
        gradient_error[i] = float(_upper((arithmetic + d * frobenius[i]) / (1 - _gamma(3))))
    hessian = np.zeros((count, count))
    hessian_error = np.zeros_like(hessian)
    grams = tuple(
        _component_gram(factor, bound) for factor, bound in zip(factors, bounds, strict=True)
    )
    # Expanding tr(G^-1 C_i G^-1 C_j) around I gives two linear
    # perturbations and one quadratic term, each bounded by Frobenius norms.
    metric = float(_upper((2 * d + d * d) / (1 - _gamma(3))))
    for i in range(count):
        for j in range(i + 1, count):
            fast = _gram_cross(
                grams[i], grams[j], factors[i].shape[1] + len(factors[i]) + len(factors[j]) + 1
            )
            if fast is not None:
                cross, arithmetic = fast
            else:
                product, product_bound = _matmul_enclosed(factors[i], factors[j].T)
                product_bound = _upper(
                    (
                        product_bound
                        + _positive_product(np.abs(factors[i]), bounds[j].T)
                        + _positive_product(bounds[i], np.abs(factors[j].T))
                        + _positive_product(bounds[i], bounds[j].T)
                    )
                    / (1 - _gamma(4))
                )
                cross, arithmetic = _squared_norm_enclosed(product, product_bound)
            error = float(
                _upper((arithmetic + metric * frobenius[i] * frobenius[j]) / (1 - _gamma(4)))
            )
            hessian[i, j] = hessian[j, i] = -cross
            hessian_error[i, j] = hessian_error[j, i] = error
    for i in range(count):
        hessian[i, i] = -math.fsum(hessian[i])
        hessian_error[i, i] = float(
            _upper(math.fsum(hessian_error[i]) + _gamma(count + 1) * hessian[i, i])
        )
    return gradient, hessian, gradient_error, hessian_error


def _evaluate_penalty_support(
    support: _PenaltySupport, lambdas: NDArray, eps_rank: float | None = None
) -> SimilarityTransformResult:
    try:
        result = _evaluate_penalty_geometry(support, lambdas, eps_rank, summary_only=False)
    except _AccuracyGoalMissedError as missed:
        result = missed.result
    return cast(SimilarityTransformResult, result)


def _evaluate_penalty_summary(
    support: _PenaltySupport, lambdas: NDArray, eps_rank: float | None = None
) -> _PenaltySummary:
    """Admit the same geometry while omitting unused dense output matrices."""
    values = _weights(lambdas, len(support.component_roots))
    direct_sum = _direct_sum_summary(support, values, eps_rank)
    if direct_sum is not None:
        return direct_sum
    # Certified results that missed only the gamma_k goal, kept in case no
    # construction below reaches it; the smallest excess is returned.
    missed: list[_AccuracyGoalMissedError] = []
    if support.rank >= 128 and np.all(values > 0):
        previous_basis = support._basis_gram_evidence
        try:
            return cast(
                _PenaltySummary,
                _evaluate_penalty_geometry(
                    support, values, eps_rank, summary_only=True, _native_candidate=True
                ),
            )
        except PenaltyNumericalError as exc:
            if isinstance(exc, _AccuracyGoalMissedError):
                missed.append(exc)
            # Every factor, correction and error ledger below starts again
            # from the original proposal. No failed candidate state transfers.
            object.__setattr__(support, "_basis_gram_evidence", previous_basis)
    try:
        return cast(
            _PenaltySummary,
            _evaluate_penalty_geometry(support, values, eps_rank, summary_only=True),
        )
    except PenaltyNumericalError as exc:
        if len(support.component_roots) == 1 and not np.all(values == 1.0):
            fallback = _direct_sum_summary(support, values, eps_rank, allow_single=True)
            if fallback is not None:
                return fallback
        if isinstance(exc, _AccuracyGoalMissedError):
            missed.append(exc)
        if missed:
            return cast(_PenaltySummary, min(missed, key=lambda item: item.excess).result)
        raise


def _direct_sum_summary(
    support: _PenaltySupport,
    values: NDArray,
    eps_rank: float | None,
    *,
    allow_single: bool = False,
) -> _PenaltySummary | None:
    """The affine log-lambda identity for proved direct sums (and single-component fallback).

    When roots ``R_k`` (``r_k`` independent rows each) stack to the support rank, ``R Q`` is
    square for the support basis ``Q`` and ``log|Q' S(lambda) Q| = sum_k r_k log(lambda_k)
    + log|Q' S(1) Q|`` with exact derivatives ``r_k``, zero Hessian (Wood and Fasiolo 2017,
    sec. 2), and certified unit-weight error evidence cached on ``support``. Returns ``None``
    when the identity does not apply or the unit-weight geometry refuses.
    """
    if not isinstance(support, _PenaltySupport):
        return None
    roots = support.component_roots
    min_roots = 1 if allow_single else 2
    if (
        len(roots) < min_roots
        or not np.all(values > 0)
        or any(len(root) == 0 for root in roots)
        or sum(len(root) for root in roots) != support.rank
    ):
        return None
    separation = _separation_parameter(eps_rank)
    error_bounds = support.component_root_error_bounds
    arithmetic = (
        _EPS,
        _UNIT_ROUNDOFF,
        _SMALLEST_SUBNORMAL,
        _evaluate_penalty_geometry,
        _basis_gram,
        _root_error_product,
        _matmul_enclosed,
        _native_product,
        _positive_product,
        _gamma,
        _upper,
        _finite_double,
    )
    cached = support._direct_sum_unit_evidence
    if (
        isinstance(cached, _DirectSumUnitEvidence)
        and cached.owner == id(support)
        and cached.separation == separation
        and cached.arithmetic == arithmetic
        and cached.basis is support.Q_plus
        and len(cached.roots) == len(roots)
        and all(left is right for left, right in zip(cached.roots, roots, strict=True))
        and len(cached.error_bounds) == len(error_bounds)
        and all(
            left is right for left, right in zip(cached.error_bounds, error_bounds, strict=True)
        )
        and np.array_equal(cached.basis_snapshot, support.Q_plus)
        and all(
            np.array_equal(snap, root)
            for snap, root in zip(cached.root_snapshots, roots, strict=True)
        )
        and all(
            np.array_equal(snap, bound)
            for snap, bound in zip(cached.error_snapshots, error_bounds, strict=True)
        )
    ):
        unit_logdet = cached.logdet_s_plus
        unit_whitening = cached.whitening_error
        unit_duality = cached.duality_error
        unit_logdet_error = cached.logdet_error
        unit_resolution_limited = cached.resolution_limited
        unit_correction_count = cached.correction_count
        unit_support = support
    else:
        try:
            unit = cast(
                _PenaltySummary,
                _evaluate_penalty_geometry(
                    support, np.ones(len(roots)), eps_rank, summary_only=True
                ),
            )
        except PenaltyNumericalError:
            return None
        unit_logdet = unit.logdet_s_plus
        unit_whitening = unit._certificate.whitening_error
        unit_duality = unit._certificate.duality_error
        unit_logdet_error = unit._certificate.logdet_error
        unit_resolution_limited = unit._certificate.resolution_limited
        unit_correction_count = unit._correction_count
        unit_support = unit._support
        if unit_support is support:
            evidence = _DirectSumUnitEvidence(
                id(support),
                separation,
                support.Q_plus,
                _evidence_copy(support.Q_plus),
                roots,
                tuple(_evidence_copy(root) for root in roots),
                error_bounds,
                tuple(_evidence_copy(bound) for bound in error_bounds),
                arithmetic,
                unit_logdet,
                unit_whitening,
                unit_duality,
                unit_logdet_error,
                unit_resolution_limited,
                unit_correction_count,
            )
            object.__setattr__(support, "_direct_sum_unit_evidence", evidence)
    ranks = np.array([len(root) for root in roots], dtype=np.float64)
    if np.all(values == 1.0):
        logdet = unit_logdet
        logdet_error = unit_logdet_error
    else:
        terms = [
            unit_logdet,
            *(float(rank * math.log(v)) for rank, v in zip(ranks, values, strict=True)),
        ]
        logdet = math.fsum(terms)
        # Each log carries at most one ulp (2u), its integer multiple one more
        # rounding, and the correctly rounded fsum one; gamma(4) covers them.
        logdet_error = float(
            _upper(
                unit_logdet_error
                + _gamma(4) * math.fsum(abs(term) for term in terms)
                + _UNIT_ROUNDOFF * abs(logdet)
            )
        )
    if not (math.isfinite(logdet) and math.isfinite(logdet_error)):
        return None
    count = len(roots)
    gradient, hessian = _readonly(ranks), _readonly(np.zeros((count, count)))
    return _PenaltySummary(
        logdet,
        support.rank,
        gradient,
        hessian,
        unit_support,
        _PenaltySummaryCertificate(
            unit_whitening,
            unit_duality,
            logdet_error,
            _readonly(np.zeros(count)),
            _readonly(np.zeros((count, count))),
            unit_resolution_limited,
        ),
        _readonly(values),
        unit_correction_count,
    )


def _evaluate_penalty_geometry(
    support: _PenaltySupport,
    lambdas: NDArray,
    eps_rank: float | None,
    *,
    summary_only: bool,
    _native_candidate: bool = False,
) -> SimilarityTransformResult | _PenaltySummary:
    values = _weights(lambdas, len(support.component_roots))
    separation = _separation_parameter(eps_rank)
    count, width = len(values), support.Q_plus.shape[0]
    if np.any(values == 0):
        active_support = _penalty_support_from_roots(
            [
                root if value > 0 else np.empty((0, width))
                for root, value in zip(support.component_roots, values, strict=True)
            ],
            resolution_limited=support.component_resolution_limited,
            input_error_bounds=[
                bound if value > 0 else np.empty((0, width))
                for bound, value in zip(support.component_root_error_bounds, values, strict=True)
            ],
        )
        support = replace(
            active_support,
            component_reconstruction_bounds=support.component_reconstruction_bounds,
            support_projection_bounds=tuple(
                _readonly(_upper(previous + current)) if value > 0 else current
                for previous, current, value in zip(
                    support.support_projection_bounds,
                    active_support.support_projection_bounds,
                    values,
                    strict=True,
                )
            ),
        )
    rank = support.rank
    if rank == 0:
        if summary_only:
            gradient, hessian = _readonly(np.zeros(count)), _readonly(np.zeros((count, count)))
            return _PenaltySummary(
                0.0,
                0,
                gradient,
                hessian,
                support,
                _PenaltySummaryCertificate(
                    0.0,
                    0.0,
                    0.0,
                    gradient,
                    hessian,
                    any(support.component_resolution_limited),
                ),
                _readonly(values),
                0,
            )
        zero = np.zeros((width, width))
        certificate = _PenaltyCertificate(
            0.0,
            0.0,
            0.0,
            _readonly(np.zeros(count)),
            _readonly(np.zeros((count, count))),
            _readonly(zero),
            _readonly(zero),
            any(support.component_resolution_limited),
        )
        return SimilarityTransformResult(
            0.0,
            zero.copy(),
            support.Q_plus,
            support.Q_zero,
            zero.copy(),
            0,
            certificate,
            tuple(_readonly(np.empty((0, 0))) for _ in values),
            support,
            None,
            _readonly(values),
            0,
        )
    E, J, logdet, factor_log_error, volume_scale = (
        _separated_candidate(support, values, separation, _native_candidate=True)
        if _native_candidate
        else _separated_candidate(support, values, separation)
    )
    rows = sum(len(root) for root in support.component_roots)
    target = _gamma(8 * (rows + width + rank + count + 1))
    correction_count = 0
    # The attempt nearest the goal among those meeting admission, and its excess.
    best: _GeometryAttempt | None = None
    excess = 0.0
    for correction_index in range(2):
        evidence = []
        E, J, logdet, cached = _reference_correct_once(
            support.component_roots,
            values,
            E,
            J,
            logdet,
            _evidence=evidence,
            _refine=correction_index > 0,
        )
        correction_count += 1
        materialization_error, added_volume, added_log_error = evidence[0][:3]
        volume_scale += added_volume
        factor_log_error += added_log_error
        # Geometry evidence belongs to this QR update. Refreshing only the
        # reference actions below must neither omit nor charge it twice.
        if len(evidence[0]) > 3:
            factor_log_error += 2 * evidence[0][3]
        retained_dual = evidence[0][4] if len(evidence[0]) > 4 else None
        if retained_dual is not None and _same_operands(retained_dual.operands, E, J):
            dual, dual_error = retained_dual.product, retained_dual.error
        else:
            dual, dual_error = _matmul_enclosed(E, J)
        duality = _norm_upper(dual - np.eye(rank))
        duality = float(np.nextafter(duality + _norm_upper(dual_error), np.inf))
        if duality >= 1:
            continue
        update_error = _norm_upper(_positive_product(materialization_error, np.abs(J))) / (
            1 - duality
        )
        if update_error >= 1:
            continue
        if len(evidence[0]) <= 3:
            factor_log_error -= 2 * rank * math.log1p(-update_error)
        dual_log_error = 2 * _logdet_defect_bound(dual, dual_error)
        accepted = False
        for refine in (False, True) if correction_index == 0 else (True,):
            action, arithmetic_bounds = _reference_root_actions(
                support.component_roots, values, J, _refine=refine
            )
            bounds = tuple(
                _upper(
                    bound
                    + _root_error_product(
                        _upper((np.sqrt(value) * error + _SMALLEST_SUBNORMAL) / (1 - _gamma(3))),
                        np.abs(J),
                    )
                )
                for bound, error, value in zip(
                    arithmetic_bounds, support.component_root_error_bounds, values, strict=True
                )
            )
            whitening_evidence = []
            eta, _ = _whitening_certificate(
                action, bounds, E, J, _duality=duality, _evidence=whitening_evidence
            )
            if eta >= 1:
                continue
            discrepancy = max(
                (_norm_upper(a - b) for a, b in zip(action, cached, strict=True)), default=0.0
            )
            cache_allowance = target * rank + math.fsum(_norm_upper(b) for b in bounds)
            if discrepancy > cache_allowance:
                # A first-pass disagreement only asks for a refined second
                # correction. Refusing after it must also charge the stored
                # factors' own arithmetic and the rounded J's representation.
                if correction_index == 0:
                    break
                stored = evidence[0][5] if len(evidence[0]) > 5 else None
                charged = (
                    0.0
                    if stored is None
                    else _stored_factor_bound(support.component_roots, values, J, cached, stored)
                )
                if discrepancy > float(_upper(cache_allowance + charged)):
                    raise PenaltyNumericalError(
                        "stored derivative factor disagrees with reference action accuracy certificate"
                    )
            gradient, hessian, g_error, h_error = _derivative_values(action, bounds, eta)
            log_error = (
                factor_log_error + _logdet_defect_bound(*whitening_evidence[0]) + dual_log_error
            )
            g_max = np.max(g_error, initial=0)
            h_max = np.max(h_error, initial=0)
            if (
                g_max <= target * rank
                and h_max <= target * rank**2
                and log_error <= target * volume_scale
            ):
                accepted = True
                break
            if (
                g_max <= _ADMISSION_RELATIVE * rank
                and h_max <= _ADMISSION_RELATIVE * rank**2
                and log_error <= _ADMISSION_RELATIVE * volume_scale
            ):
                ratio = max(
                    g_max / (target * rank),
                    h_max / (target * rank**2),
                    log_error / (target * volume_scale),
                )
                if best is None or ratio < best.excess:
                    best = _GeometryAttempt(
                        float(ratio),
                        E,
                        J,
                        float(logdet),
                        eta,
                        duality,
                        action,
                        gradient,
                        hessian,
                        g_error,
                        h_error,
                        float(log_error),
                    )
        if accepted:
            break
    else:
        if best is None:
            raise PenaltyNumericalError("reference root geometry cannot meet the accuracy contract")
        excess, E, J, logdet = best.excess, best.E, best.J, best.logdet
        eta, duality, action = best.eta, best.duality, best.action
        gradient, hessian, log_error = best.gradient, best.hessian, best.log_error
        g_error, h_error = best.gradient_error, best.hessian_error
    if summary_only:
        summary = _PenaltySummary(
            float(logdet),
            rank,
            _readonly(gradient),
            _readonly(hessian),
            support,
            _PenaltySummaryCertificate(
                eta,
                duality,
                float(_upper(log_error)),
                _readonly(g_error),
                _readonly(h_error),
                any(support.component_resolution_limited),
                excess,
            ),
            _readonly(values),
            correction_count,
        )
        if excess:
            raise _AccuracyGoalMissedError(summary, excess)
        return summary
    try:
        inverse, inverse_error = _inverse_gram_enclosed(J, eta)
    except PenaltyNumericalError as exc:
        raise _UnrepresentablePenaltyInverseError(
            "required dense penalty inverse is not representable"
        ) from exc
    if np.any((np.diag(inverse) == 0) & np.any(J != 0, axis=1)):
        raise _UnrepresentablePenaltyInverseError(
            "required dense penalty inverse is not representable"
        )
    # The exact Gram is symmetric. Copying one computed triangle and its
    # enclosure makes it symmetric without another rounding/underflow step.
    upper = np.triu_indices(width, k=1)
    lower = (upper[1], upper[0])
    inverse[lower] = inverse[upper]
    inverse_error[lower] = inverse_error[upper]
    root = np.zeros((width, width))
    root[:rank] = E
    root_error = np.zeros_like(root)
    # An equivalent reference root is G**(1/2) (EJ)**(-1) E. Bound its
    # distance from the returned E, including both measured defects.
    root_relative = (eta / (1 + math.sqrt(1 - eta)) + duality) / (1 - duality)
    column_norm = np.array([_norm_upper(column) for column in E.T])
    root_error[:rank] = _upper(
        root_relative * column_norm / (1 - _gamma(4 * rank + 12, _UNIT_ROUNDOFF))
    )
    certificate = _PenaltyCertificate(
        eta,
        duality,
        float(_upper(log_error)),
        _readonly(g_error),
        _readonly(h_error),
        _readonly(root_error),
        _readonly(inverse_error),
        any(support.component_resolution_limited),
        excess,
    )
    result = SimilarityTransformResult(
        float(logdet),
        inverse,
        support.Q_plus,
        support.Q_zero,
        root,
        rank,
        certificate,
        tuple(_readonly(item) for item in action),
        support,
        None,
        _readonly(values),
        correction_count,
        _readonly(gradient),
        _readonly(hessian),
    )
    if excess:
        raise _AccuracyGoalMissedError(result, excess)
    return result


def _derivative_result(result, penalty_matrices, lambdas) -> SimilarityTransformResult:
    values = _weights(lambdas, len(penalty_matrices))
    if result._component_factors is None:
        return similarity_transform_logdet(penalty_matrices, values)
    if result._input_lambdas is None or not np.array_equal(values, result._input_lambdas):
        raise ValueError("derivative weights do not match the retained penalty geometry")
    if result._input_matrices is not None and (
        len(penalty_matrices) != len(result._input_matrices)
        or any(
            not np.array_equal(a, b)
            for a, b in zip(penalty_matrices, result._input_matrices, strict=True)
        )
    ):
        raise ValueError("derivative components do not match the retained penalty geometry")
    if result._input_matrices is None and result._support is not None:
        if any(
            not np.array_equal(a, b)
            for a, b in zip(penalty_matrices, result._support.component_roots, strict=True)
        ):
            raise ValueError("derivative roots do not match the retained penalty geometry")
    return result


def logdet_s_gradient(result, penalty_matrices: list[NDArray], lambdas: NDArray) -> NDArray:
    """Gradient in log weights from bounded reference component factors.

    Private root-entry results accept the ordered frozen roots as the second
    argument, avoiding a Gram construction solely to check provenance.
    """
    result = _derivative_result(result, penalty_matrices, lambdas)
    if result._gradient is not None:
        return result._gradient.copy()
    return np.array(
        [float(np.sum(factor**2, dtype=np.float64)) for factor in result._component_factors]
    )


def logdet_s_hessian(result, penalty_matrices: list[NDArray], lambdas: NDArray) -> NDArray:
    """Hessian in log weights; inactive rows and columns are zero."""
    result = _derivative_result(result, penalty_matrices, lambdas)
    if result._hessian is not None:
        return result._hessian.copy()
    factors = result._component_factors
    count = len(factors)
    hessian = np.zeros((count, count))
    for i in range(count):
        for j in range(i + 1, count):
            cross, _, _ = _cross_value(factors[i], factors[j])
            hessian[i, j] = hessian[j, i] = -cross
    for i in range(count):
        hessian[i, i] = -math.fsum(hessian[i])
    return hessian
