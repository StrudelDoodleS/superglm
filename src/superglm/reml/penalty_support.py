"""Unweighted PSD representatives and balanced common penalty support.

Component balancing follows Wood (2011), section 3.1 and Appendix B. The
factor-space construction and retained input evidence do not use smoothing
magnitudes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm._roundoff import EPS as _EPS
from superglm._roundoff import SMALLEST_SUBNORMAL, UNIT_ROUNDOFF
from superglm.solvers.rank import SHARED_RANK_POLICY, _IndefiniteGramError, decompose_gram


class PenaltyNumericalError(np.linalg.LinAlgError):
    """Finite penalty geometry could not meet its numerical contract."""


class _InvalidPenaltyGeometryError(ValueError):
    """Penalty matrix is not symmetric positive semidefinite."""


def _readonly(value: NDArray) -> NDArray:
    result = np.array(value, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def _finite_double(value: NDArray, name: str) -> NDArray:
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise PenaltyNumericalError(f"{name} is not representable")
    return result


@dataclass(frozen=True)
class _PenaltySupport:
    component_roots: tuple[NDArray, ...]
    balanced_coordinates: tuple[NDArray, ...]
    root_log_scales: NDArray
    coordinate_map: NDArray
    coordinate_triangular: NDArray
    Q_plus: NDArray
    Q_zero: NDArray
    component_resolution_limited: tuple[bool, ...]
    component_reconstruction_bounds: tuple[NDArray, ...]
    support_projection_bounds: tuple[NDArray, ...]
    component_root_error_bounds: tuple[NDArray, ...]
    _basis_gram_evidence: object | None = field(default=None, init=False, repr=False, compare=False)
    _direct_sum_unit_evidence: object | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def rank(self) -> int:
        return self.Q_plus.shape[1]

    def __getstate__(self) -> dict[str, object]:
        # Derived evidence binds live array/callable identities and precision.
        # Reconstructed or copied support must acquire its own evidence.
        state = self.__dict__.copy()
        state["_basis_gram_evidence"] = None
        state["_direct_sum_unit_evidence"] = None
        return state


def _validated_matrix(matrix: NDArray) -> NDArray:
    source = np.asarray(matrix)
    if np.iscomplexobj(source):
        raise ValueError("penalty matrices must be real")
    values = np.asarray(source, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("penalty matrices must be square")
    if not np.all(np.isfinite(values)):
        raise ValueError("penalty matrices must be finite")
    scale = float(np.max(np.abs(values), initial=0.0))
    if scale:
        normalized = values / scale
        allowance = 4 * max(len(values), 1) * _EPS
        if np.max(np.abs(normalized - normalized.T), initial=0) > allowance:
            raise _InvalidPenaltyGeometryError("penalty matrices must be symmetric")
        if np.min(np.diag(normalized), initial=0) < -allowance:
            raise _InvalidPenaltyGeometryError("penalty matrices must be positive semidefinite")
    # Equal entries need no arithmetic: halving a subnormal before adding it
    # back can erase or change an exactly symmetric input. For unequal pairs,
    # sum first when safe; the other branch cannot overflow its partial sum.
    symmetric = values.copy()
    rows, columns = np.triu_indices(len(values), k=1)
    left, right = values[rows, columns], values[columns, rows]
    different = left != right
    safe_sum = np.maximum(np.abs(left), np.abs(right)) <= np.finfo(float).max / 2
    average = left.copy()
    small = different & safe_sum
    large = different & ~safe_sum
    average[small] = (left[small] + right[small]) * 0.5
    average[large] = left[large] * 0.5 + right[large] * 0.5
    symmetric[rows, columns] = symmetric[columns, rows] = average
    return symmetric


def _gapped_rank_mask(retained: NDArray, rcond: float) -> NDArray:
    """Keep the eigenvalues above ``rcond * max``, refusing a cut without a gap.

    The Gram cut sits at the eigensolver's resolution ``p(n) eps ||A||_2`` (LAPACK Users' Guide,
    3rd ed., sec. 4.7), the scale of a product-formed penalty's round-off in its null space, so
    a floor cut would decide that round-off's sign per BLAS build. A numerical rank is
    well-determined only inside a spectral gap (Golub, Klema and Stewart 1976; Golub and Van
    Loan, 4th ed., sec. 5.4.1): no retained eigenvalue may lie within ``certification_band`` of
    the cut, else ``PenaltyNumericalError`` asks the caller for its own fallback.
    """
    from superglm.solvers.rank import SHARED_RANK_POLICY

    band = SHARED_RANK_POLICY.certification_band
    cut = rcond * float(np.max(retained))
    if np.any((retained > cut / band) & (retained <= cut * band)):
        raise PenaltyNumericalError("penalty spectrum has no gap at the requested rank cut")
    return retained > cut


def _component_root(
    matrix: NDArray, *, rcond: float | None = None
) -> tuple[NDArray, bool, NDArray]:
    """Root of the full selected PSD representative, plus Gram evidence.

    ``rcond`` additionally drops retained eigen-directions at or below
    ``rcond`` times the largest, where the spectrum has a gap there
    (``_gapped_rank_mask``). The reconstruction bound then covers them.
    """
    values = _validated_matrix(matrix)
    try:
        d = decompose_gram(values, allow_indefinite=False, fallback_factor=None)
    except _IndefiniteGramError as exc:
        raise _InvalidPenaltyGeometryError(
            "penalty matrices must be positive semidefinite"
        ) from exc
    if d.rank == 0:
        root = np.empty((0, d.width))
    elif d.method == "cholesky":
        root = np.zeros((d.rank, d.width))
        root[:, d.active_columns] = d.cholesky_factor.T * d.column_scale[d.active_columns]
    elif d.method in {"gram_eigh", "pivoted_cholesky"}:
        retained = d.retained_values
        if retained is None or not np.all(np.isfinite(retained)) or np.any(retained <= 0):
            raise PenaltyNumericalError("invalid retained component spectrum")
        basis = d.estimable_functional_basis
        if rcond is not None:
            keep = _gapped_rank_mask(retained, rcond)
            retained, basis = retained[keep], basis[:, keep]
        root = np.sqrt(retained)[:, None] * basis.T
    else:
        raise PenaltyNumericalError("unsupported component root representation")
    root = _finite_double(root, "component root")
    return (
        _readonly(root),
        bool(d.resolution_limited),
        _reconstruction_bound(values, root, d.column_scale),
    )


def _reconstruction_bound(values: NDArray, root: NDArray, diagonal_scale: NDArray) -> NDArray:
    """Componentwise reconstruction evidence in the Gram's equilibrated coordinates."""
    scale = np.where(diagonal_scale > 0, diagonal_scale, 1.0)
    equilibrated = values / scale[:, None] / scale[None, :]
    scaled_root = root / scale
    represented = scaled_root.T @ scaled_root
    bound = np.abs(equilibrated - represented)
    bound += (
        4
        * max(values.shape[0], len(root), 1)
        * _EPS
        * (np.abs(scaled_root).T @ np.abs(scaled_root))
    )
    return _readonly(_finite_double(bound, "root bound"))


def _penalty_support(
    penalty_matrices: Sequence[NDArray],
    *,
    rcond: float | None = None,
    roots: Sequence[NDArray] | None = None,
) -> _PenaltySupport:
    if not penalty_matrices:
        raise ValueError("at least one penalty matrix is required")
    if roots is not None:
        extracted = tuple(
            (root, False, _reconstruction_bound(matrix, root, np.sqrt(np.diag(matrix))))
            for matrix, root in zip(penalty_matrices, roots, strict=True)
        )
    else:
        extracted = tuple(_component_root(matrix, rcond=rcond) for matrix in penalty_matrices)
    if len({root.shape[1] for root, _, _ in extracted}) != 1:
        raise ValueError("penalty matrices must have a common shape")
    support = _penalty_support_from_roots(
        [root for root, _, _ in extracted],
        resolution_limited=[limited for _, limited, _ in extracted],
        input_error_bounds=[np.zeros_like(root) for root, _, _ in extracted],
    )
    return replace(
        support, component_reconstruction_bounds=tuple(bound for _, _, bound in extracted)
    )


def _penalty_support_from_roots(
    component_roots: Sequence[NDArray],
    *,
    resolution_limited: Sequence[bool],
    input_error_bounds: Sequence[NDArray],
) -> _PenaltySupport:
    """Select unweighted support from roots with componentwise root errors.

    Each input error bound has the same shape as its root. Gram reconstruction
    evidence from matrix decomposition is a separate ledger, not a root error.
    """
    if any(np.iscomplexobj(root) for root in component_roots):
        raise ValueError("component roots must be real")
    roots = tuple(np.asarray(root, dtype=np.float64) for root in component_roots)
    if not roots or any(root.ndim != 2 or not np.all(np.isfinite(root)) for root in roots):
        raise ValueError("component roots must be nonempty finite matrices")
    width = roots[0].shape[1]
    if any(root.shape[1] != width for root in roots):
        raise ValueError("component roots must have a common width")
    if len(resolution_limited) != len(roots) or len(input_error_bounds) != len(roots):
        raise ValueError("one resolution flag and error bound per component are required")
    root_errors = tuple(np.asarray(bound, dtype=np.float64) for bound in input_error_bounds)
    if any(
        bound.shape != root.shape or not np.all(np.isfinite(bound)) or np.any(bound < 0)
        for bound, root in zip(root_errors, roots, strict=True)
    ):
        raise ValueError("root error bounds must match roots and be finite and non-negative")
    log_scales, balanced = [], []
    for root in roots:
        maximum = np.max(np.abs(root), initial=0.0)
        if maximum > 0:
            normalized_root = root / maximum
            norm = np.sqrt(np.sum(normalized_root**2))
            # The Frobenius scale may overflow although every root entry and
            # the weighted geometry are finite. Only its logarithm is stored.
            log_scales.append(np.log(maximum) + np.log(norm))
            balanced.append(normalized_root / norm)
        else:
            log_scales.append(0.0)
            balanced.append(root.copy())
    stacked = np.vstack(balanced)
    column_max = np.max(np.abs(stacked), axis=0, initial=0.0)
    present = np.any(np.vstack(roots) != 0, axis=0)
    if np.any(present & (column_max == 0)) or not np.all(np.isfinite(column_max)):
        # The former wider arithmetic also refused a support coordinate map
        # below binary64 range. Refuse here before its vanished columns can
        # incorrectly become a smaller selected support.
        raise PenaltyNumericalError("balanced support coordinates are not representable")
    normalized = np.zeros_like(stacked)
    np.divide(stacked, column_max, out=normalized, where=column_max > 0)
    column_scale = column_max * np.sqrt(np.sum(normalized * normalized, axis=0))
    active = np.flatnonzero(column_scale > 0)
    if not len(active):
        return _PenaltySupport(
            tuple(_readonly(root) for root in roots),
            tuple(_readonly(np.empty((len(root), 0))) for root in roots),
            _readonly(np.zeros(len(roots))),
            _readonly(np.empty((width, 0))),
            _readonly(np.empty((0, 0))),
            _readonly(np.empty((width, 0))),
            _readonly(np.eye(width)),
            tuple(bool(value) for value in resolution_limited),
            tuple(_readonly(np.zeros((width, width))) for _ in roots),
            tuple(_readonly(np.zeros_like(root)) for root in roots),
            tuple(_readonly(bound) for bound in root_errors),
        )
    factor = _finite_double(stacked[:, active] / column_scale[active], "balanced support factor")
    _, singular, vh = scipy.linalg.svd(factor, full_matrices=False, check_finite=False)
    cutoff = SHARED_RANK_POLICY.factor_rcond * singular[0]
    rank = int(np.count_nonzero(singular > cutoff))
    vectors = vh[:rank].T
    mapped = np.zeros((width, rank), dtype=np.float64)
    mapped[active] = column_scale[active, None] * vectors
    coordinate_map = _finite_double(mapped, "support coordinate map")
    # A coordinate no root reaches lies outside the support exactly: the QR
    # runs on the reached rows, so the support basis keeps exact zeros there
    # and a term's exact null coordinates stay unpenalised through the map.
    reached_q, full_t = scipy.linalg.qr(coordinate_map[active], mode="full", check_finite=False)
    full_q = np.zeros((width, width))
    full_q[active, : len(active)] = reached_q
    full_q[np.flatnonzero(column_scale == 0), len(active) :] = np.eye(width - len(active))
    triangular = full_t[:rank]
    if np.any(np.diag(triangular) == 0):
        raise PenaltyNumericalError("singular support coordinate map")
    plus, zero = full_q[:, :rank], full_q[:, rank:]
    coordinates = tuple(
        _finite_double(item[:, active] / column_scale[active] @ vectors, "component coordinates")
        for item in balanced
    )
    selected, projection_bounds, selected_errors = [], [], []
    common_limited = rank < min(factor.shape)
    for root, error in zip(roots, root_errors, strict=True):
        if rank == width:
            projected = root.copy()
            selected_error = error
        else:
            # Packed copies, not casts: ``plus`` is a strided column slice, and
            # the matmul kernel, hence the rounded projection, depends on layout.
            projected = _finite_double(
                (root.copy(order="K") @ plus.copy(order="K")) @ plus.T.copy(order="K"),
                "support projection",
            )
            # Both nonnegative products include their own rounding; a final
            # nextafter alone cannot enclose a rounded positive matrix dot.
            intermediate = error.copy(order="K") @ np.abs(plus)
            allowance = (2 * width + 4) * UNIT_ROUNDOFF
            intermediate = (intermediate + (2 * width + 1) * SMALLEST_SUBNORMAL) / (1 - allowance)
            projected_error = intermediate @ np.abs(plus.T)
            allowance = (2 * rank + 4) * UNIT_ROUNDOFF
            selected_error = _finite_double(
                (projected_error + (2 * rank + 1) * SMALLEST_SUBNORMAL) / (1 - allowance),
                "projected root error",
            )
        projection_bounds.append(np.abs(projected - root))
        selected.append(_readonly(projected))
        selected_errors.append(_readonly(np.nextafter(selected_error, np.inf)))
    residual = factor - (factor @ vectors) @ vectors.T
    if np.linalg.norm(residual, ord="fro") > (
        np.sqrt(min(factor.shape)) * cutoff
        + 8 * max(factor.shape) * _EPS * np.linalg.norm(factor, ord="fro")
    ):
        raise PenaltyNumericalError("inconsistent balanced penalty support")
    return _PenaltySupport(
        tuple(selected),
        tuple(_readonly(value) for value in coordinates),
        _readonly(np.asarray(log_scales, dtype=np.float64)),
        _readonly(coordinate_map),
        _readonly(triangular),
        _readonly(plus),
        _readonly(zero),
        tuple(bool(flag) or common_limited for flag in resolution_limited),
        tuple(_readonly(np.zeros((width, width))) for _ in roots),
        tuple(_readonly(_finite_double(bound, "projection bound")) for bound in projection_bounds),
        tuple(selected_errors),
    )
