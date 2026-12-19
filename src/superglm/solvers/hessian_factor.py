"""Private Hessian factor protocol and dense reference adapter."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from superglm.factor_smooth_geometry import sum_to_zero_penalty
from superglm.types import PenaltyComponent

if TYPE_CHECKING:
    from superglm.solvers._structured.factors import DerivativeDirection
    from superglm.solvers._structured.operators import (
        CompactSymmetricOperator,
    )


def _component_bounds(component: PenaltyComponent, size: int) -> tuple[int, int]:
    """Return validated contiguous ``(start, stop)`` bounds for one penalty component."""
    start, stop, step = component.group_sl.indices(size)
    if step != 1:
        raise ValueError(f"Penalty component {component.name!r} must use a unit-step slice.")
    return start, max(start, stop)


def _component_indices(component: PenaltyComponent, size: int) -> NDArray[np.intp]:
    """Return validated global coefficient indices for one penalty component."""
    start, stop = _component_bounds(component, size)
    return np.arange(start, stop, dtype=np.intp)


def _is_valid_int(value: object) -> bool:
    """Return whether ``value`` is a non-boolean integer."""
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def _repeated_penalty_geometry(
    component: PenaltyComponent,
    group_width: int | None = None,
) -> tuple[int, int]:
    """Return and validate ``(repeat_count, local_width)`` metadata."""
    if component.penalty_kind != "repeated":
        raise ValueError(f"Penalty component {component.name!r} is not repeated.")
    raw_block_width = component.block_width
    if (
        raw_block_width is None
        or not _is_valid_int(component.repeat_count)
        or not _is_valid_int(raw_block_width)
    ):
        raise ValueError(f"Repeated penalty component {component.name!r} has invalid geometry.")
    repeat_count = int(component.repeat_count)
    block_width = int(raw_block_width)
    if repeat_count < 1 or block_width < 1:
        raise ValueError(f"Repeated penalty component {component.name!r} has invalid geometry.")
    width = (
        component.group_sl.stop - component.group_sl.start
        if group_width is None
        else int(group_width)
    )
    if repeat_count * block_width != width:
        raise ValueError(
            f"Repeated penalty component {component.name!r} geometry "
            f"{repeat_count} x {block_width} does not match group width {width}."
        )
    return repeat_count, block_width


def _sum_to_zero_penalty_geometry(
    component: PenaltyComponent,
    group_width: int | None = None,
) -> tuple[int, int]:
    """Return and validate ``(raw_level_count, local_width)`` metadata."""
    if component.penalty_kind != "sum_to_zero":
        raise ValueError(f"Penalty component {component.name!r} is not sum-to-zero.")
    raw_block_width = component.block_width
    if (
        raw_block_width is None
        or not _is_valid_int(component.repeat_count)
        or not _is_valid_int(raw_block_width)
    ):
        raise ValueError(f"Sum-to-zero penalty component {component.name!r} has invalid geometry.")
    n_levels = int(component.repeat_count)
    block_width = int(raw_block_width)
    if n_levels < 2 or block_width < 1:
        raise ValueError(f"Sum-to-zero penalty component {component.name!r} has invalid geometry.")
    width = (
        component.group_sl.stop - component.group_sl.start
        if group_width is None
        else int(group_width)
    )
    if (n_levels - 1) * block_width != width:
        raise ValueError(
            f"Sum-to-zero penalty component {component.name!r} geometry "
            f"({n_levels} - 1) x {block_width} does not match group width {width}."
        )
    return n_levels, block_width


def _validated_component_omega(
    component: PenaltyComponent,
    omega: NDArray,
    group_width: int,
) -> tuple[NDArray[np.float64], tuple[int, int] | None]:
    """Validate ``omega`` shape against ``component`` geometry without expanding it."""
    if component.penalty_kind == "identity":
        raise ValueError("Implicit identity penalties do not have a dense matrix.")
    values = np.asarray(omega, dtype=np.float64)
    if component.penalty_kind == "sum_to_zero":
        n_levels, block_width = _sum_to_zero_penalty_geometry(component, group_width)
        expected_shape = (block_width, block_width)
        if values.shape != expected_shape:
            raise ValueError(
                f"Sum-to-zero penalty component {component.name!r} has local shape "
                f"{values.shape}; expected {expected_shape}."
            )
        return values, (n_levels, block_width)
    if component.penalty_kind == "repeated":
        repeat_count, block_width = _repeated_penalty_geometry(component, group_width)
        expected_shape = (block_width, block_width)
        if values.shape != expected_shape:
            raise ValueError(
                f"Repeated penalty component {component.name!r} has local shape "
                f"{values.shape}; expected {expected_shape}."
            )
        return values, (repeat_count, block_width)
    if component.penalty_kind != "dense":
        raise ValueError(
            f"Unsupported penalty kind {component.penalty_kind!r} for {component.name!r}."
        )
    if values.shape != (group_width, group_width):
        raise ValueError(
            f"Dense penalty component {component.name!r} has shape {values.shape}; "
            f"expected ({group_width}, {group_width})."
        )
    return values, None


def _expanded_component_omega(
    component: PenaltyComponent,
    omega: NDArray,
    group_width: int,
) -> NDArray:
    """Expand one compact solver-space penalty to its coefficient block."""
    values, geometry = _validated_component_omega(component, omega, group_width)
    if component.penalty_kind == "sum_to_zero":
        assert geometry is not None
        return sum_to_zero_penalty(values, geometry[0])
    if component.penalty_kind == "repeated":
        assert geometry is not None
        return np.kron(np.eye(geometry[0], dtype=np.float64), values)
    return values


def _component_trace_with_omega(
    component: PenaltyComponent,
    inverse_block: NDArray,
    omega: NDArray,
    group_width: int,
) -> float:
    """Return ``trace(inverse_block @ Omega)`` without materialising compact penalties."""
    inverse = np.asarray(inverse_block, dtype=np.float64)
    values, geometry = _validated_component_omega(component, omega, group_width)
    if inverse.ndim != 2 or inverse.shape != (group_width, group_width):
        raise ValueError(
            f"Penalty component {component.name!r} trace requires a "
            f"({group_width}, {group_width}) inverse block; got {inverse.shape}."
        )
    if component.penalty_kind == "sum_to_zero":
        assert geometry is not None
        n_levels, block_width = geometry
        # For C = [I; -1], C.T @ C = I + 1 1.T so tr(B ((C.T @ C) kron W)) contracts
        # the diagonal-level sum plus the all-level sum against W.
        blocks = inverse.reshape(n_levels - 1, block_width, n_levels - 1, block_width)
        with np.errstate(over="ignore", invalid="ignore"):
            contracted = np.diagonal(blocks, axis1=0, axis2=2).sum(axis=-1) + blocks.sum(
                axis=(0, 2)
            )
            result = float(np.einsum("ij,ji->", contracted, values))
        if not np.isfinite(result) and np.all(np.isfinite(inverse)) and np.all(np.isfinite(values)):
            # Fall back to contracting each block against W before level sums so huge
            # unpenalised directions do not overflow to inf and multiply by zero -> NaN.
            level_traces = np.einsum("aibj,ji->ab", blocks, values)
            return float(np.trace(level_traces) + np.sum(level_traces))
        return result
    if component.penalty_kind == "repeated":
        assert geometry is not None
        repeat_count, block_width = geometry
        blocks = inverse.reshape(repeat_count, block_width, repeat_count, block_width)
        diag_blocks = np.diagonal(blocks, axis1=0, axis2=2)
        with np.errstate(over="ignore", invalid="ignore"):
            contracted = diag_blocks.sum(axis=-1)
            result = float(np.einsum("ij,ji->", contracted, values))
        if not np.isfinite(result) and np.all(np.isfinite(inverse)) and np.all(np.isfinite(values)):
            return float(np.einsum("ijk,ji->k", diag_blocks, values).sum())
        return result
    return float(np.einsum("ij,ji->", inverse, values))


def _right_multiply_component_omega(
    left_matrix: NDArray,
    component: PenaltyComponent,
    omega: NDArray,
    group_width: int,
) -> NDArray:
    """Return ``left_matrix @ Omega`` without materialising compact penalties."""
    matrix = np.asarray(left_matrix, dtype=np.float64)
    values, geometry = _validated_component_omega(component, omega, group_width)
    if matrix.ndim != 2 or matrix.shape[1] != group_width:
        raise ValueError(
            f"Penalty component {component.name!r} right product requires shape "
            f"(n, {group_width}); got {matrix.shape}."
        )
    if component.penalty_kind == "sum_to_zero":
        assert geometry is not None
        n_levels, block_width = geometry
        blocks = matrix.reshape(matrix.shape[0], n_levels - 1, block_width)
        # Apply C.T @ C = I + 1 1.T before multiplying by W so small products do not
        # underflow before the contrast sum; fall back if level sums overflow finite inputs.
        with np.errstate(over="ignore", invalid="ignore"):
            summed = blocks + blocks.sum(axis=1, keepdims=True)
        if np.all(np.isfinite(summed)):
            return (summed @ values).reshape(matrix.shape[0], group_width)
        product = blocks @ values
        return (product + product.sum(axis=1, keepdims=True)).reshape(matrix.shape[0], group_width)
    if component.penalty_kind == "repeated":
        assert geometry is not None
        repeat_count, block_width = geometry
        return (matrix.reshape(matrix.shape[0], repeat_count, block_width) @ values).reshape(
            matrix.shape[0], group_width
        )
    return matrix @ values


def _component_local_omega(component: PenaltyComponent) -> NDArray[np.float64]:
    """Return the validated float64 solver-space penalty block for a non-identity component."""
    if component.penalty_kind == "identity":
        raise ValueError("Implicit identity penalties do not have a dense matrix.")
    if component.omega_ssp is None:
        raise ValueError(f"Dense penalty component {component.name!r} has no solver-space matrix.")
    return np.asarray(component.omega_ssp, dtype=np.float64)


def _component_omega(component: PenaltyComponent, size: int) -> NDArray:
    """Return a dense penalty block when the component is not implicit identity."""
    start, stop = _component_bounds(component, size)
    return _expanded_component_omega(
        component,
        _component_local_omega(component),
        stop - start,
    )


@runtime_checkable
class HessianFactor(Protocol):
    """Operations REML and inference require from a penalized Hessian."""

    shape: tuple[int, int]
    backend: str

    def solve(self, rhs: NDArray) -> NDArray: ...

    def logdet(self) -> float: ...

    def selected_inverse_block(self, indices: NDArray) -> NDArray: ...

    def selected_inverse_diagonal(self, indices: NDArray) -> NDArray: ...

    def trace_inverse_penalty(self, component: PenaltyComponent) -> float: ...

    def penalty_cross_trace(
        self,
        left: PenaltyComponent,
        right: PenaltyComponent,
        left_scale: float,
        right_scale: float,
    ) -> float: ...

    def trace_inverse_operator(self, operator: CompactSymmetricOperator) -> float: ...

    def inverse_operator_diagonal(
        self,
        operator: CompactSymmetricOperator,
    ) -> NDArray: ...

    def inverse_operator_square_diagonal(
        self,
        operator: CompactSymmetricOperator,
    ) -> NDArray: ...

    def operator_cross_trace(
        self,
        left: CompactSymmetricOperator,
        right: CompactSymmetricOperator,
    ) -> float: ...

    def penalty_operator_cross_trace(
        self,
        component: PenaltyComponent,
        scale: float,
        operator: CompactSymmetricOperator,
    ) -> float: ...


@runtime_checkable
class DerivativeCrossTraceFactor(Protocol):
    """Optional: every REML Hessian cross trace from one call.

    ``derivative_cross_traces`` returns ``trace(H^-1 O_i H^-1 O_j)`` for all
    pairs of directions ``O = scale * Omega + dH``, by whichever algorithm
    suits the factor's own structure.
    """

    def derivative_cross_traces(self, directions: Sequence[DerivativeDirection]) -> NDArray: ...


class DenseHessianFactor:
    """Reference factor backed by the current dense inverse."""

    backend = "dense"

    def __init__(self, *, inverse: NDArray, log_det: float):
        self.inverse = np.asarray(inverse, dtype=np.float64)
        if self.inverse.ndim != 2 or self.inverse.shape[0] != self.inverse.shape[1]:
            raise ValueError("inverse must be a square matrix.")
        self.shape = self.inverse.shape
        self._log_det = float(log_det)

    def solve(self, rhs: NDArray) -> NDArray:
        values = np.asarray(rhs, dtype=np.float64)
        if values.ndim not in (1, 2) or values.shape[0] != self.shape[0]:
            raise ValueError(f"rhs must have shape ({self.shape[0]},) or ({self.shape[0]}, m).")
        return self.inverse @ values

    def logdet(self) -> float:
        return self._log_det

    def selected_inverse_block(self, indices: NDArray) -> NDArray:
        selected = np.asarray(indices, dtype=np.intp)
        return self.inverse[np.ix_(selected, selected)]

    def selected_inverse_diagonal(self, indices: NDArray) -> NDArray:
        selected = np.asarray(indices, dtype=np.intp)
        return np.diag(self.inverse)[selected]

    def trace_inverse_penalty(self, component: PenaltyComponent) -> float:
        """Return ``trace(H^-1 Omega)`` using the existing dense inverse."""
        start, stop = _component_bounds(component, self.shape[0])
        inverse_block = self.inverse[start:stop, start:stop]
        if component.penalty_kind == "identity":
            return float(np.trace(inverse_block))
        return _component_trace_with_omega(
            component,
            inverse_block,
            _component_local_omega(component),
            stop - start,
        )

    def penalty_cross_trace(
        self,
        left: PenaltyComponent,
        right: PenaltyComponent,
        left_scale: float,
        right_scale: float,
    ) -> float:
        """Return the scaled REML Hessian trace for two penalty components."""
        left_start, left_stop = _component_bounds(left, self.shape[0])
        right_start, right_stop = _component_bounds(right, self.shape[0])
        right_left = self.inverse[right_start:right_stop, left_start:left_stop]
        left_right = self.inverse[left_start:left_stop, right_start:right_stop]
        if left.penalty_kind != "identity":
            right_left = _right_multiply_component_omega(
                right_left,
                left,
                _component_local_omega(left),
                left_stop - left_start,
            )
        if right.penalty_kind != "identity":
            left_right = _right_multiply_component_omega(
                left_right,
                right,
                _component_local_omega(right),
                right_stop - right_start,
            )
        return float(left_scale * right_scale * np.einsum("ij,ji->", right_left, left_right))

    def trace_inverse_operator(self, operator: CompactSymmetricOperator) -> float:
        """Return ``trace(H^-1 O)`` from a compact symmetric operator."""
        if operator.shape != self.shape:
            raise ValueError("Operator and factor dimensions must match.")
        from superglm.solvers._structured.operators import (
            materialize_compact_operator,
        )

        return float(np.trace(self.inverse @ materialize_compact_operator(operator)))

    def inverse_operator_diagonal(
        self,
        operator: CompactSymmetricOperator,
    ) -> NDArray:
        """Return ``diag(H^-1 O)`` from a compact symmetric operator."""
        if operator.shape != self.shape:
            raise ValueError("Operator and factor dimensions must match.")
        from superglm.solvers._structured.operators import (
            materialize_compact_operator,
        )

        return np.diag(self.inverse @ materialize_compact_operator(operator)).copy()

    def inverse_operator_square_diagonal(
        self,
        operator: CompactSymmetricOperator,
    ) -> NDArray:
        """Return ``diag((H^-1 O)^2)`` for a dense-reference factor."""
        if operator.shape != self.shape:
            raise ValueError("Operator and factor dimensions must match.")
        from superglm.solvers._structured.operators import (
            materialize_compact_operator,
        )

        product = self.inverse @ materialize_compact_operator(operator)
        return np.diag(product @ product).copy()

    def operator_cross_trace(
        self,
        left: CompactSymmetricOperator,
        right: CompactSymmetricOperator,
    ) -> float:
        """Return ``trace(H^-1 O_left H^-1 O_right)``."""
        from superglm.solvers._structured.operators import (
            materialize_compact_operator,
        )

        left_matrix = materialize_compact_operator(left)
        right_matrix = materialize_compact_operator(right)
        return float(np.trace(self.inverse @ left_matrix @ self.inverse @ right_matrix))

    def penalty_operator_cross_trace(
        self,
        component: PenaltyComponent,
        scale: float,
        operator: CompactSymmetricOperator,
    ) -> float:
        """Return ``trace(H^-1 lambda*Omega H^-1 O)``."""
        from superglm.solvers._structured.operators import (
            materialize_compact_operator,
        )

        penalty = np.zeros(self.shape)
        indices = _component_indices(component, self.shape[0])
        if component.penalty_kind == "identity":
            penalty[indices, indices] = scale
        else:
            penalty[np.ix_(indices, indices)] = scale * _component_omega(
                component,
                self.shape[0],
            )
        matrix = materialize_compact_operator(operator)
        return float(np.trace(self.inverse @ penalty @ self.inverse @ matrix))


def as_hessian_factor(
    inverse_or_factor: NDArray | HessianFactor,
    *,
    log_det: float = float("nan"),
) -> HessianFactor:
    """Normalize a dense inverse or compact factor to one protocol."""
    if isinstance(inverse_or_factor, HessianFactor):
        return inverse_or_factor
    return DenseHessianFactor(
        inverse=np.asarray(inverse_or_factor, dtype=np.float64),
        log_det=log_det,
    )
