"""Dense and grouped assembly for joint distributional geometry."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from numpy.typing import NDArray

from superglm._group_matrix._block_queue import BlockTask, run_block_tasks, score_cost
from superglm._group_matrix._group_matrix_algebra import (
    PassFactors,
    PassTables,
    _active_basis_bounds,
    _active_support_rows,
    _block_pair_factor_exp,
    _BlockWeightCache,
    _cross_gram,
    _has_nonfinite,
    _is_native_float64,
    _operand_exponent_bounds,
    _pass_table,
    _support_table_bounds,
)
from superglm._group_matrix._group_matrix_core import DenseGroupMatrix, OrdinaryPanelGroupMatrix
from superglm._parallel import pooled_row_blocks
from superglm.distributional.layout import StackedLayout
from superglm.distributional.predictor import PredictorExecutionPlan
from superglm.distributional.solver._formation import (
    CurvatureFormation,
    dense_formation,
    repays_pool,
)
from superglm.distributional.solver._joint_tables import JointTablePlan, JointTables
from superglm.distributional.solver._ordinary_packing import PredictorPanel
from superglm.distributional.solver.packing import packed_pairs
from superglm.solvers._structured.arrow import Arrow, ArrowSum, Matrix, add_block
from superglm.solvers.rank import _symmetric_part

# A dense Gram's row block. Fixed, so the partition and its rounding do not depend
# on the workers.
_GRAM_BLOCK_ROWS = 2048
# The most blocks a channel splits into, which bounds the additions its sum makes.
_GRAM_MAX_BLOCKS = 64
# Multiply-adds below which a dense channel stays one general product (under a ms).
_GRAM_POOL_COST = 1 << 24
# The row block of a dense predictor's or score's product. Fixed, as the score's rounding
# follows the cut; rows that fill one block or less, or a matrix too small to repay the pool,
# take one product on the calling thread.
_PRODUCT_BLOCK_ROWS = 2**14


def _readonly(values: NDArray) -> NDArray[np.float64]:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class DenseJointGeometry:
    """Score and data/penalized curvature in the global coefficient layout.

    The three matrices are arrays, or arrows (:class:`Arrow`) where the penalty is one.
    ``formation`` holds the data curvature's formation statistics when the
    assembly recorded them, for the terminal rank certificate. A dense assembly
    defers them as a callable that :meth:`formed` runs on first use, so only
    the geometry the certificate reads pays for them.
    """

    score_data: NDArray[np.float64]
    score_penalized: NDArray[np.float64]
    data_curvature: Matrix
    penalty: Matrix
    penalized_curvature: Matrix
    formation: CurvatureFormation | Callable[[], CurvatureFormation] | None = field(
        default=None, compare=False, repr=False
    )

    @classmethod
    def taking(
        cls,
        *,
        score_data: NDArray[np.float64],
        score_penalized: NDArray[np.float64],
        data_curvature: Matrix,
        penalty: Matrix,
        formation: CurvatureFormation | Callable[[], CurvatureFormation] | None = None,
    ) -> DenseJointGeometry:
        """A geometry that takes over its assembly's own arrays, neither copied nor checked again.

        The caller has established what the constructor checks: ``data_curvature`` and
        ``penalty`` are exactly symmetric, and no one else writes to any of the arrays.
        """
        geometry = object.__new__(cls)
        for name, values in (
            ("score_data", score_data),
            ("score_penalized", score_penalized),
            ("data_curvature", data_curvature),
            ("penalty", penalty),
            ("penalized_curvature", data_curvature + penalty),
        ):
            if isinstance(values, np.ndarray):
                values.setflags(write=False)
            object.__setattr__(geometry, name, values)
        object.__setattr__(geometry, "formation", formation)
        return geometry

    def formed(self) -> CurvatureFormation | None:
        """The formation statistics, formed on first use if the assembly deferred them."""
        if callable(self.formation):
            object.__setattr__(self, "formation", self.formation())
        return self.formation

    def __post_init__(self) -> None:
        score_data = _readonly(self.score_data)
        score_penalized = _readonly(self.score_penalized)
        data_curvature = _readonly(self.data_curvature)
        penalty = _readonly(self.penalty)
        penalized = _readonly(self.penalized_curvature)
        width = len(score_data)
        if score_data.shape != (width,) or score_penalized.shape != (width,):
            raise ValueError("joint score arrays must be vectors")
        expected = (width, width)
        if any(matrix.shape != expected for matrix in (data_curvature, penalty, penalized)):
            raise ValueError("joint curvature arrays must share the score dimension")
        if not np.array_equal(data_curvature, data_curvature.T):
            raise ValueError("data curvature must be symmetric")
        if not np.array_equal(penalty, penalty.T):
            raise ValueError("penalty must be symmetric")
        if not np.array_equal(penalized, data_curvature + penalty):
            raise ValueError("penalized curvature must equal data curvature plus penalty")
        object.__setattr__(self, "score_data", score_data)
        object.__setattr__(self, "score_penalized", score_penalized)
        object.__setattr__(self, "data_curvature", data_curvature)
        object.__setattr__(self, "penalty", penalty)
        object.__setattr__(self, "penalized_curvature", penalized)


def with_formation(geometry, formation: CurvatureFormation | None):
    """Return a just-published ``geometry`` carrying ``formation``.

    The arrays are already validated and read-only, so they are not copied.
    Anything other than a ``DenseJointGeometry`` passes through unchanged.
    """
    if formation is not None and isinstance(geometry, DenseJointGeometry):
        object.__setattr__(geometry, "formation", formation)
    return geometry


def dense_predictor_matrices(layout: StackedLayout) -> tuple[NDArray[np.float64], ...]:
    """Return the dense design matrix of every predictor in a stacked layout."""

    if not isinstance(layout, StackedLayout):
        raise TypeError("layout must be a StackedLayout")
    if not layout.predictors:
        raise ValueError("layout must contain at least one predictor")
    n_observations = layout.predictors[0].design.n
    matrices: list[NDArray[np.float64]] = []
    for state in layout.predictors:
        if state.design.n != n_observations or state.offset.shape != (n_observations,):
            raise ValueError("predictor row counts and offsets must agree")
        if not np.all(np.isfinite(state.offset)):
            raise ValueError(f"offset for predictor {state.name!r} must be finite")
        slope_width = state.design.p
        block_width = state.coefficient_slice.stop - state.coefficient_slice.start
        intercept_width = int(state.intercept_index is not None)
        if block_width != intercept_width + slope_width:
            raise ValueError(f"coefficient slice does not match predictor {state.name!r} design")
        if state.intercept_index is not None:
            if state.intercept_index != state.coefficient_slice.start:
                raise ValueError("predictor intercept must be first in its coefficient slice")
        slopes = (
            np.zeros((n_observations, 0), dtype=np.float64)
            if slope_width == 0
            else np.asarray(state.design.toarray(), dtype=np.float64)
        )
        if slopes.shape != (n_observations, slope_width) or not np.all(np.isfinite(slopes)):
            raise ValueError(f"dense design for predictor {state.name!r} has invalid state")
        if state.intercept_index is not None:
            # column_stack owns fresh float64 storage, so freezing it needs no
            # further full-design copy. Keep the defensive copy for slopes alone.
            matrix = np.column_stack((np.ones(n_observations), slopes))
            if type(slopes) is np.ndarray and type(matrix) is np.ndarray and matrix.flags.owndata:
                matrix.setflags(write=False)
            else:
                matrix = _readonly(matrix)
        else:
            matrix = _readonly(slopes)
        matrices.append(matrix)
    return tuple(matrices)


def _validated_coefficients(
    coefficients: NDArray,
    layout: StackedLayout,
) -> NDArray[np.float64]:
    try:
        values = np.asarray(coefficients, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "coefficients must be a finite vector with the global layout shape"
        ) from exc
    if values.shape != (layout.n_coefficients,) or not np.all(np.isfinite(values)):
        raise ValueError("coefficients must be a finite vector with the global layout shape")
    return values


def _fill_predictor(out: NDArray, matrix: NDArray, coefficients: NDArray, offset: NDArray) -> None:
    """Write ``matrix @ coefficients + offset`` into ``out``, a row block at a time on the pool."""

    def fill(start: int, stop: int) -> None:
        out[start:stop] = np.dot(matrix[start:stop], coefficients) + offset[start:stop]

    if len(out) <= _PRODUCT_BLOCK_ROWS or not repays_pool(matrix):
        fill(0, len(out))
    else:
        block_bytes = 8 * _PRODUCT_BLOCK_ROWS
        pooled_row_blocks(fill, len(out), _PRODUCT_BLOCK_ROWS, item_bytes=block_bytes)


def _score_product(matrix: NDArray, score: NDArray) -> NDArray[np.float64]:
    """``matrix.T @ score``, its row blocks' products formed on the pool and summed in row order."""

    def product(start: int, stop: int) -> NDArray:
        return np.dot(matrix[start:stop].T, score[start:stop])

    if len(score) <= _PRODUCT_BLOCK_ROWS or not repays_pool(matrix):
        return product(0, len(score))
    return np.add.reduce(pooled_row_blocks(product, len(score), _PRODUCT_BLOCK_ROWS))


def _evaluate_predictors_from_matrices(
    layout: StackedLayout,
    coefficients: NDArray,
    matrices: tuple[NDArray[np.float64], ...],
) -> NDArray[np.float64]:
    """Evaluate predictors from matrices already validated for this layout."""
    values = _validated_coefficients(coefficients, layout)
    if len(matrices) != len(layout.predictors):
        raise ValueError("one dense matrix is required per layout predictor")
    n_observations = matrices[0].shape[0]
    eta = np.empty((n_observations, len(matrices)), dtype=np.float64)
    for parameter_index, (state, matrix) in enumerate(
        zip(layout.predictors, matrices, strict=True)
    ):
        expected_shape = (
            n_observations,
            state.coefficient_slice.stop - state.coefficient_slice.start,
        )
        if matrix.shape != expected_shape:
            raise ValueError(
                f"dense matrix for predictor {state.name!r} has shape {matrix.shape}; "
                f"expected {expected_shape}"
            )
        _fill_predictor(
            eta[:, parameter_index], matrix, values[state.coefficient_slice], state.offset
        )
    eta.setflags(write=False)
    return eta


def _validated_channels(
    score_eta: NDArray,
    curvature_packed: NDArray,
    *,
    n_observations: int,
    k_parameters: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    try:
        score = np.asarray(score_eta, dtype=np.float64)
        curvature = np.asarray(curvature_packed, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("score and curvature channels must be finite numeric arrays") from exc
    expected_score = (n_observations, k_parameters)
    expected_curvature = (n_observations, k_parameters * (k_parameters + 1) // 2)
    if score.shape != expected_score:
        raise ValueError(f"score_eta must have shape {expected_score}; got {score.shape}")
    if curvature.shape != expected_curvature:
        raise ValueError(
            f"curvature_packed must have shape {expected_curvature}; got {curvature.shape}"
        )
    if not np.all(np.isfinite(score)) or not np.all(np.isfinite(curvature)):
        raise ValueError("score and curvature channels must contain only finite values")
    return score, curvature


def validated_dense_penalty(penalty: NDArray, width: int) -> NDArray[np.float64]:
    """Return ``penalty`` as a new finite symmetric matrix of the global layout width."""

    try:
        values = np.asarray(penalty, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("penalty must be a finite symmetric matrix") from exc
    if values.shape != (width, width):
        raise ValueError(
            f"penalty shape {values.shape} does not match global layout {(width, width)}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("penalty must contain only finite values")
    if np.array_equal(values, values.T):
        return values.copy()  # its own symmetric part
    tolerance = 1.0e-12 * max(1.0, float(np.linalg.norm(values, ord=np.inf)))
    if not np.allclose(values, values.T, rtol=0.0, atol=tolerance):
        raise ValueError("penalty must be symmetric")
    return _symmetric_part(values)


def _gram_rows(left: NDArray, right: NDArray, weights: NDArray, start: int, stop: int) -> NDArray:
    """``left' diag(weights) right`` over one row block.

    A diagonal block of nonnegative weights is the crossproduct of its root-weighted
    rows, which BLAS ``syrk`` forms in about two thirds of a general product's time.
    """
    rows, row_weights = left[start:stop], weights[start:stop]
    if left is right and row_weights.min() >= 0.0:
        scaled = np.sqrt(row_weights)[:, None] * rows
        return np.dot(scaled.T, scaled)
    return np.dot(rows.T, row_weights[:, None] * right[start:stop])


def _gram_channel_tasks(left: NDArray, right: NDArray, weights: NDArray, block_rows: int):
    """One channel's row-block tasks and its ``finish``, the blocks' sum in row order.

    A channel below ``_GRAM_POOL_COST`` is one general product and has no tasks. A
    placed block joins a running total as soon as the blocks before it have, so the
    channel holds its total and only the blocks that finished out of order.
    """
    n_rows = weights.shape[0]
    cells = left.shape[1] * right.shape[1]
    if n_rows <= block_rows or n_rows * cells < _GRAM_POOL_COST:
        whole = np.dot(left.T, weights[:, None] * right)
        return [], lambda: whole
    spans = [(start, min(start + block_rows, n_rows)) for start in range(0, n_rows, block_rows)]
    parts: list[NDArray | None] = [None] * len(spans)
    lock = threading.Lock()
    total: NDArray | None = None
    added = 0

    def place(slot: int, block: NDArray) -> None:
        nonlocal total, added
        with lock:
            parts[slot] = block
            while added < len(parts) and (ready := parts[added]) is not None:
                parts[added] = None
                added += 1
                if total is None:
                    total = ready
                else:
                    total += ready

    def finish() -> NDArray:
        assert total is not None and added == len(parts)
        return total

    tasks = [
        BlockTask(
            index=0,
            cost=float((stop - start) * cells),
            nbytes=8 * ((stop - start) * right.shape[1] + cells),
            run=lambda _cache, _profile, a=start, b=stop: _gram_rows(left, right, weights, a, b),
            place=partial(place, slot),
        )
        for slot, (start, stop) in enumerate(spans)
    ]
    return tasks, finish


def _dense_channel_blocks(
    matrices: tuple[NDArray[np.float64], ...],
    curvature: NDArray,
    channels: list[tuple[int, int]],
) -> list[NDArray]:
    """Every channel's ``X_l' diag(w) X_r``, a wide channel's over fixed row blocks on the pool.

    The partition depends only on the row count, each block runs on one BLAS thread
    and the blocks are summed in row order, so the result is the same at every
    worker count (Li and Wood 2020, sec. 4).
    """
    n_rows = curvature.shape[0]
    block_rows = max(_GRAM_BLOCK_ROWS, -(-n_rows // _GRAM_MAX_BLOCKS))
    tasks: list[BlockTask] = []
    finishers = []
    for channel_index, (left_index, right_index) in enumerate(channels):
        channel_tasks, finish = _gram_channel_tasks(
            matrices[left_index], matrices[right_index], curvature[:, channel_index], block_rows
        )
        for task in channel_tasks:
            task.index = len(tasks)
            tasks.append(task)
        finishers.append(finish)
    if tasks:
        run_block_tasks(tasks, _BlockWeightCache(), None, dispatch_bound=True)
    return [finish() for finish in finishers]


def _assemble_dense_geometry_from_matrices(
    layout: StackedLayout,
    matrices: tuple[NDArray[np.float64], ...],
    score_eta: NDArray,
    curvature_packed: NDArray,
    *,
    penalty: NDArray,
    coefficients: NDArray,
    validated_penalty: bool = False,
) -> DenseJointGeometry:
    """Assemble the dense reference from predictor matrices retained by a caller.

    ``validated_penalty`` says ``penalty`` is already :func:`validated_dense_penalty`'s
    output, as a solver context's is.
    """
    coefficient_values = _validated_coefficients(coefficients, layout)
    n_observations = matrices[0].shape[0]
    k_parameters = len(matrices)
    score, curvature = _validated_channels(
        score_eta,
        curvature_packed,
        n_observations=n_observations,
        k_parameters=k_parameters,
    )
    penalty_matrix = (
        penalty if validated_penalty else validated_dense_penalty(penalty, layout.n_coefficients)
    )

    score_data = np.zeros(layout.n_coefficients, dtype=np.float64)
    data_curvature = np.zeros(
        (layout.n_coefficients, layout.n_coefficients),
        dtype=np.float64,
    )
    for state, matrix in zip(layout.predictors, matrices, strict=True):
        score_data[state.coefficient_slice] = _score_product(
            matrix, score[:, state.parameter_index]
        )

    channels = packed_pairs(k_parameters)
    blocks = _dense_channel_blocks(matrices, curvature, channels)
    for (left_index, right_index), block in zip(channels, blocks, strict=True):
        left_state = layout.predictors[left_index]
        right_state = layout.predictors[right_index]
        data_curvature[left_state.coefficient_slice, right_state.coefficient_slice] = block
        if left_index != right_index:
            data_curvature[right_state.coefficient_slice, left_state.coefficient_slice] = block.T

    return DenseJointGeometry.taking(
        score_data=score_data,
        score_penalized=score_data - np.dot(penalty_matrix, coefficient_values),
        data_curvature=_symmetric_part(data_curvature),
        penalty=penalty_matrix,
        formation=partial(dense_formation, layout, matrices, curvature),
    )


def _grouped_predictor_plans(
    layout: StackedLayout,
) -> tuple[PredictorExecutionPlan, ...]:
    if not isinstance(layout, StackedLayout):
        raise TypeError("layout must be a StackedLayout")
    if not layout.predictors:
        raise ValueError("layout must contain at least one predictor")
    n_observations = layout.predictors[0].design.n
    plans: list[PredictorExecutionPlan] = []
    for state in layout.predictors:
        if state.design.n != n_observations or state.offset.shape != (n_observations,):
            raise ValueError("predictor row counts and offsets must agree")
        if not np.all(np.isfinite(state.offset)):
            raise ValueError(f"offset for predictor {state.name!r} must be finite")
        intercept = state.intercept_index is not None
        block_width = state.coefficient_slice.stop - state.coefficient_slice.start
        if block_width != int(intercept) + state.design.p:
            raise ValueError(f"coefficient slice does not match predictor {state.name!r} design")
        if intercept and state.intercept_index != state.coefficient_slice.start:
            raise ValueError("predictor intercept must be first in its coefficient slice")
        plans.append(PredictorExecutionPlan(state.design, intercept))
    return tuple(plans)


def _panel_column_upper(plan: PredictorExecutionPlan, panel: PredictorPanel) -> int:
    """Entry magnitude exponent upper bound across packed panel columns (-1 if unsafe)."""
    rest = set(panel.rest)
    upper = 1 if plan.intercept else 0
    for index, group in enumerate(plan.design.group_matrices):
        if index in rest:
            continue
        if isinstance(group, DenseGroupMatrix):
            if not _is_native_float64(group.M):
                return -1
            lo, hi = _operand_exponent_bounds(group.M)
            if _has_nonfinite(group.M, lo, hi):
                return -1
            upper = max(upper, max(0, hi))
        else:
            upper = max(upper, 1)
    return upper


def _accumulation_groups(plan: PredictorExecutionPlan, panel: PredictorPanel | None) -> list:
    """A predictor's groups in accumulation order: its panel (a placeholder) first, if any."""
    if panel is None:
        return list(plan.design.group_matrices)
    placeholder = OrdinaryPanelGroupMatrix(
        np.broadcast_to(np.float64(0.0), (plan.design.n, panel.width)),
        column_upper_bound=_panel_column_upper(plan, panel),
    )
    return [placeholder, *(plan.design.group_matrices[i] for i in panel.rest)]


def _group_factor_exps(group) -> tuple[bool, int, int, int]:
    """``(can_project, proj_exp, b_signed_hi, s_signed_hi)`` for one group (<= 64 KiB scratch)."""
    if hasattr(group, "B_unique") and hasattr(group, "R_inv"):
        if _is_native_float64(group.B_unique) and _is_native_float64(group.R_inv):
            bounds = _support_table_bounds(group)
            if bounds is not None:
                return bounds
            B = group.B_unique
            R = group.R_inv
            active = _active_support_rows(group, B.shape[0])
            _, b_hi, b_nz = _active_basis_bounds(B, active)
            r_lo, r_hi = _operand_exponent_bounds(R)
            if not b_nz or (r_lo == 0 and r_hi == 0):
                return True, 0, 0, 0
            k_bits = (max(1, B.shape[1]) - 1).bit_length()
            b_signed = b_hi
            s_signed = b_hi + r_hi + k_bits
            raw = max(0, b_hi) + max(0, r_hi) + k_bits
            return False, raw, b_signed, s_signed
        return True, 0, 0, 0
    if isinstance(group, OrdinaryPanelGroupMatrix) and group._column_upper_bound is not None:
        u = max(0, group._column_upper_bound)
        return True, u, u, u
    if isinstance(group, DenseGroupMatrix):
        if _is_native_float64(group.M):
            _lo, hi = _operand_exponent_bounds(group.M)
            u = max(0, hi)
            return True, u, u, u
        return True, 0, 0, 0
    if hasattr(group, "B") and hasattr(group, "R_inv"):
        data = getattr(group.B, "data", None)
        if _is_native_float64(data) and _is_native_float64(group.R_inv):
            b_hi = _operand_exponent_bounds(data.reshape(-1, 1))[1] if data.size else 0
            _, r_hi = _operand_exponent_bounds(group.R_inv)
            k_bits = (max(1, group.R_inv.shape[0]) - 1).bit_length()
            u = max(0, b_hi) + max(0, r_hi) + k_bits
            return False, u, b_hi, b_hi + r_hi + k_bits
        return True, 0, 0, 0
    return True, 1, 1, 1


def _pair_upper_exp(a: tuple[bool, int, int, int], b: tuple[bool, int, int, int]) -> int:
    """Upper intermediate exponent across projected and raw chains of a group pair."""
    if a[0] and b[0]:
        return max(0, a[1] + b[1])
    return max(
        0,
        a[1] + b[1],
        a[2],
        b[2],
        a[2] + b[2],
        a[3] + b[2],
        a[2] + b[3],
        a[3] + b[3],
    )


def layout_pair_factor_exps(
    layout: StackedLayout, panels: tuple[PredictorPanel | None, ...]
) -> dict[tuple[int, int, int], int]:
    """Cross-pair factor intermediate exponent for each ``(channel, left, right)`` pair."""
    plans = _grouped_predictor_plans(layout)
    groups = [_accumulation_groups(plan, panel) for plan, panel in zip(plans, panels, strict=True)]
    exps = [[_group_factor_exps(g) for g in pred_groups] for pred_groups in groups]
    pair_exps: dict[tuple[int, int, int], int] = {}
    for channel, (left, right) in enumerate(packed_pairs(len(plans))):
        for i, a in enumerate(exps[left]):
            gm_i = groups[left][i]
            start_j = i + 1 if left == right else 0
            for j in range(start_j, len(exps[right])):
                gm_j = groups[right][j]
                equilibrated = _block_pair_factor_exp(gm_i, gm_j)
                pair_exps[(channel, i, j)] = (
                    _pair_upper_exp(a, exps[right][j]) if equilibrated is None else equilibrated
                )
    return pair_exps


def _channel_group_pairs(pairs, groups):
    """``((channel, i, j), X_i, X_j)`` for every group pair of every curvature channel."""
    for channel, (left, right) in enumerate(pairs):
        for i, gm_i in enumerate(groups[left]):
            for j, gm_j in enumerate(groups[right]):
                if left != right or i < j:
                    yield (channel, i, j), gm_i, gm_j


def pass_table_bytes(layout: StackedLayout, panels: tuple[PredictorPanel | None, ...]) -> int:
    """The bytes a chunked assembly's pass tables keep when every pair's table is admitted."""
    plans = _grouped_predictor_plans(layout)
    groups = [_accumulation_groups(plan, panel) for plan, panel in zip(plans, panels, strict=True)]
    return sum(
        table[0]
        for _key, gm_i, gm_j in _channel_group_pairs(packed_pairs(len(plans)), groups)
        if (table := _pass_table(gm_i, gm_j)) is not None
    )


def grouped_curvature(
    layout: StackedLayout, channels: NDArray, *, factors: PassFactors | None = None
) -> NDArray[np.float64]:
    """``sum_r X_r' C_r X_r`` for packed row channels ``(K(K+1)/2, n)`` of any sign, as one block."""
    width = layout.n_coefficients
    accumulator = GroupedGeometryAccumulator(
        layout,
        penalty=np.zeros((width, width), dtype=np.float64),
        coefficients=np.zeros(width, dtype=np.float64),
        factors=factors,
    )
    accumulator.add_block(_grouped_predictor_plans(layout), None, channels)
    return accumulator._curvature


class GroupedGeometryAccumulator:
    """Accumulate row-block score and curvature into coefficient space.

    Every moments call of the assembly shares one :class:`PassFactors`, so a
    support is projected once rather than once per row block and channel;
    ``factors`` is the caller's, shared by its assemblies, else the assembly's
    own, released when the geometry is published. ``validated_penalty`` says
    ``penalty`` is already :func:`validated_dense_penalty`'s output. ``tables`` keeps
    the by-bin aggregates of the blocks it admits across row blocks and
    contracts each once (:meth:`release_tables`); its pairs are admitted here,
    in the serial order, so the blocks of :meth:`add_block` may run on a pool.
    """

    def __init__(
        self,
        layout: StackedLayout,
        *,
        penalty: Matrix,
        coefficients: NDArray,
        tables: PassTables | None = None,
        panels: tuple[PredictorPanel | None, ...] | None = None,
        factors: PassFactors | None = None,
        joint: JointTablePlan | None = None,
        validated_penalty: bool = False,
    ) -> None:
        reference_plans = _grouped_predictor_plans(layout)
        self._layout = layout
        self._coefficient_values = _validated_coefficients(coefficients, layout)
        self._penalty = (
            penalty
            if validated_penalty
            else validated_dense_penalty(penalty, layout.n_coefficients)
        )
        self._pairs = packed_pairs(len(reference_plans))
        self._expected_widths = tuple(plan.width for plan in reference_plans)
        self._score = np.zeros(layout.n_coefficients, dtype=np.float64)
        # Kept as the penalty is.
        self._curvature: Matrix = (
            ArrowSum(layout.n_coefficients, self._penalty.levels)
            if isinstance(self._penalty, Arrow)
            else np.zeros((layout.n_coefficients, layout.n_coefficients), dtype=np.float64)
        )
        self._channel_chunks = np.zeros(len(self._pairs), dtype=np.intp)
        self._score_chunks = 0
        self._finished = False
        self._factors: PassFactors | None = PassFactors() if factors is None else factors
        self._tables = tables
        self._joint = None if joint is None else JointTables(joint, factors)
        # A predictor with a panel (``predictor_panels``) is accumulated in its
        # packed column order, the panel's columns first, and ``finish``
        # permutes the result back: ``order[c]`` is packed column c's coefficient.
        groups, columns, order = [], [], []
        for state, plan, panel in zip(
            layout.predictors,
            reference_plans,
            (None,) * len(reference_plans) if panels is None else panels,
            strict=True,
        ):
            start = state.coefficient_slice.start
            design_groups = _accumulation_groups(plan, panel)
            if panel is None:
                cursor = start + int(plan.intercept)
                order.extend(range(start, state.coefficient_slice.stop))
            else:
                cursor = start
                order.extend(start + panel.order)
            spans = []
            for group in design_groups:
                spans.append(slice(cursor, cursor + group.shape[1]))
                cursor += group.shape[1]
            groups.append(design_groups)
            columns.append(tuple(spans))
        # Each predictor's group columns in accumulation order, for pass tables.
        self._group_columns = tuple(columns)
        self._order = (
            None if panels is None or all(p is None for p in panels) else np.asarray(order)
        )
        if tables is not None:
            for key, gm_i, gm_j in _channel_group_pairs(self._pairs, groups):
                tables.reserve(key, gm_i, gm_j)

    def _validated_plans(
        self,
        plans: tuple[PredictorExecutionPlan, ...],
    ) -> tuple[PredictorExecutionPlan, ...]:
        if self._finished:
            raise RuntimeError("geometry accumulator is already finished")
        plan_tuple = tuple(plans)
        if len(plan_tuple) != len(self._layout.predictors) or any(
            not isinstance(plan, PredictorExecutionPlan) for plan in plan_tuple
        ):
            raise ValueError("one predictor execution plan is required per layout predictor")
        row_counts = {plan.design.n for plan in plan_tuple}
        if len(row_counts) != 1 or next(iter(row_counts)) < 1:
            raise ValueError("chunk predictor plans must share a positive row count")
        if tuple(plan.width for plan in plan_tuple) != self._expected_widths:
            raise ValueError("chunk predictor plan widths must match the global layout")
        return plan_tuple

    def add_score(
        self,
        plans: tuple[PredictorExecutionPlan, ...],
        score_eta: NDArray,
    ) -> None:
        """Accumulate all predictor score channels for one row block."""
        plan_tuple = self._validated_plans(plans)
        self._place_score(
            self._score_products(plan_tuple, self._validated_score(plan_tuple, score_eta))
        )

    def _validated_score(self, plan_tuple, score_eta: NDArray) -> NDArray:
        try:
            score = np.asarray(score_eta, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("chunk score must be a finite row-by-parameter array") from exc
        expected = (plan_tuple[0].design.n, len(plan_tuple))
        if score.shape != expected or not np.all(np.isfinite(score)):
            raise ValueError(f"chunk score must be finite with shape {expected}")
        return score

    def _score_products(self, plan_tuple, score: NDArray) -> list[NDArray]:
        return [
            plan.score(score[:, state.parameter_index])
            for state, plan in zip(self._layout.predictors, plan_tuple, strict=True)
        ]

    def _place_score(self, products: list[NDArray]) -> None:
        for state, product in zip(self._layout.predictors, products, strict=True):
            self._score[state.coefficient_slice] += product
        self._score_chunks += 1

    def add_curvature_channel(
        self,
        plans: tuple[PredictorExecutionPlan, ...],
        channel_index: int,
        weights: NDArray,
    ) -> None:
        """Accumulate one canonical packed curvature channel for one row block."""
        plan_tuple = self._validated_plans(plans)
        if (
            isinstance(channel_index, bool)
            or not isinstance(channel_index, int)
            or not 0 <= channel_index < len(self._pairs)
        ):
            raise ValueError("channel_index lies outside canonical packed order")
        try:
            weight_values = np.asarray(weights, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("chunk curvature channel must be a finite row vector") from exc
        expected = (plan_tuple[0].design.n,)
        if weight_values.shape != expected or not np.all(np.isfinite(weight_values)):
            raise ValueError(f"chunk curvature channel must be finite with shape {expected}")

        if self._tables is not None:
            raise RuntimeError("an accumulator with pass tables adds whole blocks (add_block)")
        left_index, right_index = self._pairs[channel_index]
        if left_index == right_index:
            block = plan_tuple[left_index].diagonal_moment(weight_values, _factors=self._factors)
        else:
            block = plan_tuple[left_index].cross_moment(
                plan_tuple[right_index], weight_values, _factors=self._factors
            )
        self._place_channel(channel_index, block)

    def add_block(
        self,
        plans: tuple[PredictorExecutionPlan, ...],
        score_eta: NDArray | None,
        curvature: NDArray,
        *,
        beside: BlockTask | None = None,
        skip_pairs: frozenset[tuple[int, int, int]] = frozenset(),
    ) -> None:
        """Accumulate one row block's score and every curvature channel.

        ``curvature`` holds one row vector per canonical packed channel. The
        group-pair blocks of every channel, the block's score products and
        ``beside`` (another product of the caller's over the block's rows) run
        as one queue (``run_block_tasks``), on the pool when their work
        warrants it; each channel's block is the one
        :meth:`add_curvature_channel` adds. ``score_eta`` None adds no score.
        Pairs in ``skip_pairs`` are omitted so the caller can contract them on
        smaller row pieces without splitting safe pairs in the same channel.
        """
        plan_tuple = self._validated_plans(plans)
        score = None if score_eta is None else self._validated_score(plan_tuple, score_eta)
        channels = np.asarray(curvature, dtype=np.float64)
        expected = (len(self._pairs), plan_tuple[0].design.n)
        if channels.shape != expected or not np.all(np.isfinite(channels)):
            raise ValueError(f"chunk curvature channels must be finite with shape {expected}")
        tasks: list = []
        finishers = []
        for channel_index, (left_index, right_index) in enumerate(self._pairs):
            weights = channels[channel_index]
            if left_index == right_index:
                channel_tasks, finish = plan_tuple[left_index].diagonal_tasks(
                    weights, channel=channel_index
                )
            else:
                channel_tasks, finish = plan_tuple[left_index].cross_tasks(
                    plan_tuple[right_index], weights, channel=channel_index
                )
            for task in channel_tasks:
                task.index = len(tasks)
                tasks.append(task)
            finishers.append(finish)
        n_rows = plan_tuple[0].design.n
        side = [] if beside is None else [beside]
        if score is not None:
            side.append(
                BlockTask(
                    index=0,
                    cost=sum(
                        n_rows * int(plan.intercept)
                        + sum(score_cost(group, n_rows) for group in plan.design.group_matrices)
                        for plan in plan_tuple
                    ),
                    nbytes=8 * n_rows,
                    run=lambda _cache, _profile: self._score_products(plan_tuple, score),
                    place=self._place_score,
                )
            )
        for task in side:
            task.index = len(tasks)
            tasks.append(task)
        base_add = None if self._tables is None else self._tables.add
        if skip_pairs:

            def add_table(key, gm_i, gm_j, W, cache) -> bool:
                if key in skip_pairs:
                    return True
                return False if base_add is None else base_add(key, gm_i, gm_j, W, cache)

        else:
            add_table = base_add
        run_block_tasks(
            tasks,
            _BlockWeightCache(None, self._factors, add_table),
            None,
            dispatch_bound=True,
            row_visits=True,
        )
        for channel_index, finish in enumerate(finishers):
            block = finish()
            if skip_pairs:
                left_index, right_index = self._pairs[channel_index]
                skipped = [(lg, rg) for ch, lg, rg in skip_pairs if ch == channel_index]
                if skipped:
                    if not block.flags.writeable:
                        block = block.copy()
                    left_base = self._layout.predictors[left_index].coefficient_slice.start
                    right_base = self._layout.predictors[right_index].coefficient_slice.start
                    for lg, rg in skipped:
                        ls = self._group_columns[left_index][lg]
                        rs = self._group_columns[right_index][rg]
                        r_loc = slice(ls.start - left_base, ls.stop - left_base)
                        c_loc = slice(rs.start - right_base, rs.stop - right_base)
                        block[r_loc, c_loc] = 0.0
                        if left_index == right_index:
                            block[c_loc, r_loc] = 0.0
            self._place_channel(channel_index, block)

    def add_pair_block(
        self,
        plans: tuple[PredictorExecutionPlan, ...],
        key: tuple[int, int, int],
        weights: NDArray,
    ) -> None:
        """Contract one cross-group pair ``(channel, left, right)`` on a row piece."""
        channel_index, left_group, right_group = key
        left_index, right_index = self._pairs[channel_index]
        gm_i = plans[left_index].design.group_matrices[left_group]
        gm_j = plans[right_index].design.group_matrices[right_group]
        block = _cross_gram(
            gm_i,
            gm_j,
            np.asarray(weights, dtype=np.float64),
            _BlockWeightCache(None, self._factors),
        )
        rows = self._group_columns[left_index][left_group]
        columns = self._group_columns[right_index][right_group]
        add_block(self._curvature, rows, columns, block)

    def add_joint_rows(self, start: int, stop: int, stack: NDArray) -> None:
        """Add rows ``[start, stop)`` to the joint tables; ``stack``'s columns hold their channels.

        A pair's channels take one row pass and the blocks are read once, when
        the geometry is published.
        """
        assert self._joint is not None
        self._joint.add_rows(start, stop, stack)
        self.note_joint_rows()

    def note_joint_rows(self) -> None:
        """Count rows the joint tables have taken, however they reached them."""
        self._channel_chunks += 1
        self._score_chunks += 1

    @property
    def joint_tables(self) -> JointTables | None:
        return self._joint

    def _read_joint_tables(self) -> None:
        joint, self._joint = self._joint, None
        if joint is None:
            return
        run_block_tasks(
            joint.contract_tasks(self._score, self._curvature),
            _BlockWeightCache(None, self._factors),
            None,
            dispatch_bound=True,
        )
        joint.release()

    def _place_channel(self, channel_index: int, block: NDArray) -> None:
        left_index, right_index = self._pairs[channel_index]
        left_state = self._layout.predictors[left_index]
        right_state = self._layout.predictors[right_index]
        add_block(
            self._curvature, left_state.coefficient_slice, right_state.coefficient_slice, block
        )
        self._channel_chunks[channel_index] += 1

    def release_tables(
        self, predicate: Callable[[tuple[int, ...], int], bool] | None = None
    ) -> None:
        """Contract the pass tables into the curvature; later blocks contract their own.

        One queue over the pairs. A pair's part of the curvature holds nothing
        else, so the result does not depend on the workers or their order. When
        ``predicate`` is supplied, only pairs where ``predicate(key, factor_exp)``
        holds are released; safe pairs remain in the pass tables.
        """
        tables = self._tables
        if tables is None:
            return
        if predicate is None:
            self._tables = None
            drained = tables.drain()
        else:
            drained = tables.drain_exceeding(predicate)
            if tables.empty:
                self._tables = None
        if not drained:
            return
        tasks = [self._table_task(index, *entry) for index, entry in enumerate(drained)]
        run_block_tasks(tasks, _BlockWeightCache(None, self._factors), None, dispatch_bound=True)

    def _table_task(self, index: int, key, table: NDArray, contract, width: int) -> BlockTask:
        channel_index, left, right = key
        left_index, right_index = self._pairs[channel_index]
        rows = self._group_columns[left_index][left]
        columns = self._group_columns[right_index][right]

        def place(block: NDArray) -> None:
            self._curvature[rows, columns] += block
            self._curvature[columns, rows] += block.T

        return BlockTask(
            index=index,
            cost=float(table.size * width),
            nbytes=table.nbytes,
            run=lambda cache, _profile: contract(table, cache),
            place=place,
        )

    def finish(self) -> DenseJointGeometry:
        """Validate complete channel coverage and publish immutable geometry."""
        if self._finished:
            raise RuntimeError("geometry accumulator is already finished")
        if self._score_chunks < 1 or np.any(self._channel_chunks != self._score_chunks):
            raise RuntimeError("every score chunk must contribute every curvature channel")
        self.release_tables()
        self._read_joint_tables()
        self._finished = True
        self._factors = None
        if self._order is not None:
            score = np.empty_like(self._score)
            score[self._order] = self._score
            curvature = np.empty_like(self._curvature)
            curvature[np.ix_(self._order, self._order)] = self._curvature
            self._score, self._curvature = score, curvature
        if isinstance(self._curvature, ArrowSum):
            self._curvature = self._curvature.arrow()
        elif not np.array_equal(self._curvature, self._curvature.T):
            raise RuntimeError("grouped data curvature lost exact symmetry")

        return DenseJointGeometry.taking(
            score_data=self._score,
            score_penalized=self._score - self._penalty @ self._coefficient_values,
            data_curvature=self._curvature,
            penalty=self._penalty,
        )


def assemble_grouped_geometry(
    layout: StackedLayout,
    score_eta: NDArray,
    curvature_packed: NDArray,
    *,
    penalty: NDArray,
    coefficients: NDArray,
) -> DenseJointGeometry:
    """Assemble joint geometry through symmetric and rectangular group plans."""
    plans = _grouped_predictor_plans(layout)
    n_observations = plans[0].design.n
    k_parameters = len(plans)
    score, curvature = _validated_channels(
        score_eta,
        curvature_packed,
        n_observations=n_observations,
        k_parameters=k_parameters,
    )
    accumulator = GroupedGeometryAccumulator(
        layout,
        penalty=penalty,
        coefficients=coefficients,
    )
    accumulator.add_score(plans, score)
    for channel_index in range(curvature.shape[1]):
        accumulator.add_curvature_channel(
            plans,
            channel_index,
            curvature[:, channel_index],
        )
    return accumulator.finish()
