"""Exact gradient and Hessian of the negative LAML in log smoothing parameters.

Wood, Pya and Säfken (2016) §3.1.3–3.2, with the third and fourth derivatives
of the row log-likelihood along the K parameter directions taken from the
family's analytic curvature directions where it has them, otherwise by finite
differences of the packed row curvature (``endpoint_direction``). ``F(rho)``
is ``joint_laplace_objective`` at the fit's penalised curvature
``H = -grad^2 l(beta_hat) + S``, through which the implicit derivative of the
mode goes; a fit whose terminal curvature fell back to Fisher is refused by
default. ``curvature="terminal"`` differentiates the accepted substitute
instead (expected information, or each row block projected onto the
semidefinite cone; Wood, Pya and Säfken 2016 §3.3.1, Wood and Fasiolo 2017 §3),
a first-order approximation to the true derivative.

On a binned layout (``binned_rows.binned_layout``) the passes form no design
rows, whatever matrices the caller gave: leverages and predictor directions read
per-term tables formed once per pass (``BinnedRows``), ``X' v`` is the layout's
own score product and each ``X' V X`` is one Gram of its row channels, so every
caller at one fit sums in the same order.
"""

from __future__ import annotations

import itertools
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

import superglm.distributional.kernels._curvature_direction as curvature_kernels
from superglm._group_matrix._group_matrix_algebra import PassFactors
from superglm._group_matrix._lookup_tables import _add_direction_forms, _row_dots
from superglm._parallel import (
    parallel_config,
    pooled_for,
    pooled_row_blocks,
    resolve_max_memory,
    section_threads,
)
from superglm._row_arrays import row_array
from superglm.distributional._row_design import (
    BoundedPredictorMatrix,
    PredictorMatrix,
    bounded_predictor_matrices,
    matrix_row_chunk,
)
from superglm.distributional.family import (
    CertifiedCurvatureDirectionalFamily,
    CertifiedCurvatureSecondDirectionalFamily,
    DistributionalFamily,
    ExpectedInformationFamily,
    FamilyLikelihoodPlan,
    PredictorCurvatureDirectionalFamily,
    PredictorCurvatureSecondDirectionalFamily,
    plan_observation,
)
from superglm.distributional.layout import SCALE_POWERS, StackedLayout, predictor_values
from superglm.distributional.results.endpoint_evidence import ANALYTIC_DIRECTION_AUTHORITY
from superglm.distributional.results.solver import DenseSolverResult
from superglm.distributional.smoothing.counter_curvature import (
    CounterCurvature,
    counter_curvature,
    of_a_search,
)
from superglm.distributional.smoothing.endpoint_direction import (
    DEFAULT_STEP,
    FINITE_DIFFERENCE_AUTHORITY,
    _curvature_packed,
    _first_difference,
    _second_difference,
    _theta_from_eta,
    _unit_directions,
    analytic_curvature_direction,
    analytic_curvature_second_direction,
    curvature_direction_state,
)
from superglm.distributional.smoothing.endpoint_laml import (
    EndpointLaplaceError,
    _AxisRows,
    _DirectionRows,
    _EndpointRows,
    _projected_finite_penalty_evaluation,
)
from superglm.distributional.smoothing.face_efs import projected_component_states
from superglm.distributional.smoothing.held import (
    HeldStep,
    bent_link,
    determinant_inverse,
    held_response,
    held_step,
)
from superglm.distributional.smoothing.objective import _component_states, _estimated_names
from superglm.distributional.smoothing.penalty_face import PenaltyFace
from superglm.distributional.solver._likelihood_cache import _BUILTIN_FAMILIES
from superglm.distributional.solver.assembly import _grouped_predictor_plans, grouped_curvature
from superglm.distributional.solver.binned_rows import (
    CROSS_KERNELS,
    LEVERAGE_KERNELS,
    BinnedRows,
    binned_rows,
)
from superglm.distributional.solver.chunks import joint_curvature
from superglm.distributional.solver.derivatives import (
    nearest_semidefinite_curvature,
    transform_natural_derivatives,
    transform_natural_information,
)
from superglm.distributional.solver.packing import packed_pairs
from superglm.distributional.weights import UnsupportedLikelihoodContractError
from superglm.reml.efs_update import EFSComponentState
from superglm.reml.penalty_algebra import (
    _compute_penalty_logdet_evaluation,
    _PenaltyLogdetEvaluation,
)
from superglm.solvers._structured.arrow import (
    Arrow,
    ArrowSum,
    Matrix,
    add_block,
    kept,
    levels_of,
)
from superglm.types import LambdaPolicy

_PackedRows = Callable[[NDArray[np.float64]], NDArray[np.float64]]
_Stencil = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
#: Rows per chunk of the row-chunked assemblies (scratch of ``chunk * m * P_r`` doubles).
_ROW_CHUNK = 4096
#: Most bytes of row-chunk addends the Hessian pass holds before reducing them in order.
_HELD_ADDEND_BYTES = 16 << 20
#: Scratch byte budget for one chunked trace or cross-product contraction in the Hessian pass.
_PRODUCT_BYTES = 16 << 20
#: A family's row block holds its state and intermediates beside its result: up to this
#: many times the result's bytes, its working set on the crew.
_FAMILY_SCRATCH = 10
#: Most of a family's row blocks evaluated at once. Its array code holds the GIL between
#: NumPy calls, so past a few lanes the blocks wait on one another rather than run, and
#: each lane holds a block's scratch.
_FAMILY_LANES = 4
#: Rows per task of a family's compiled third-derivative rows. Fixed, so the partition does
#: not depend on the workers; small, because a positive row's series costs many zero rows.
_THIRD_ROW_BLOCK = 1 << 12
#: Rows per task of the passes' row-wise leverage terms (``_row_contractions``,
#: ``_second_contractions``).
_CONTRACTION_ROWS = 1 << 15
#: Which terminal curvature ``laml_derivatives`` differentiates: always the
#: observed one, or whatever the fit accepted (see the module docstring).
LamlCurvature = Literal["observed", "terminal"]
#: Accepted terminal curvatures other than the observed one whose rows can be
#: re-evaluated at a perturbed predictor state.
_SUBSTITUTE_SOURCES = ("fisher", "nearest_semidefinite")


class LamlDerivativeError(RuntimeError):
    """The derivatives cannot be formed at this fit."""


def _readonly(values: NDArray, *, name: str, shape: tuple[int, ...]) -> NDArray[np.float64]:
    array = np.array(values, dtype=np.float64, copy=True)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, not {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class LamlDerivatives:
    """Gradient and Hessian of the negative LAML in log lambda at one fit.

    ``hessian`` and ``hessian_certificate`` are ``None`` for a gradient-only
    call. ``fs_gradient`` holds the three Fellner–Schall terms alone: the
    partial derivative in log lambda at the fit's coefficients held fixed.
    ``gradient`` adds the mode's response to lambda through the penalised score
    and the log-determinant, so it stays accurate at a fit that only meets the
    inner tolerance (a warm start that needed no step).
    ``penalty_hessian`` drops the likelihood's third and fourth derivatives
    (exact for a Gaussian identity link); a gradient-only pass judges its stop
    with it. ``evaluations`` counts this call's packed-curvature evaluations.
    When the layout holds coefficients (``smoothing.held``), ``held`` carries their
    Newton step, ``hessian`` is profiled over them via Schur complement, and
    ``response`` gives the total coefficient derivative ``dbeta/drho`` by column.
    ``counter`` is the largest fraction of a limited parameter's penalty curvature offset by
    counter-curved data (``0.0`` when none; see ``smoothing.counter_curvature``).
    """

    names: tuple[str, ...]
    gradient: NDArray[np.float64]
    hessian: NDArray[np.float64] | None
    gradient_certificate: NDArray[np.float64]
    hessian_certificate: NDArray[np.float64] | None
    fs_gradient: NDArray[np.float64]
    penalty_hessian: NDArray[np.float64]
    third_derivative_authority: str
    evaluations: int
    provenance: tuple[object, ...]
    held: HeldStep | None = None
    response: NDArray[np.float64] | None = None
    counter: float = 0.0

    def __post_init__(self) -> None:
        names = tuple(self.names)
        if (not names and self.held is None) or any(
            not isinstance(name, str) or not name for name in names
        ):
            raise ValueError("names must be a non-empty tuple of component names")
        if len(set(names)) != len(names):
            raise ValueError("names must be unique")
        count = len(names)
        gradient = _readonly(self.gradient, name="gradient", shape=(count,))
        fs_gradient = _readonly(self.fs_gradient, name="fs_gradient", shape=(count,))
        penalty_hessian = _readonly(
            self.penalty_hessian, name="penalty_hessian", shape=(count, count)
        )
        if not np.array_equal(penalty_hessian, penalty_hessian.T):
            raise ValueError("penalty_hessian must be symmetric")
        gradient_certificate = _readonly(
            self.gradient_certificate, name="gradient_certificate", shape=(count,)
        )
        if np.any(gradient_certificate < 0.0):
            raise ValueError("gradient_certificate must be non-negative")
        if (self.hessian is None) != (self.hessian_certificate is None):
            raise ValueError("hessian and hessian_certificate must be present together")
        hessian = None
        hessian_certificate = None
        if self.hessian is not None:
            hessian = _readonly(self.hessian, name="hessian", shape=(count, count))
            if not np.array_equal(hessian, hessian.T):
                raise ValueError("hessian must be symmetric")
            assert self.hessian_certificate is not None
            hessian_certificate = _readonly(
                self.hessian_certificate, name="hessian_certificate", shape=(count, count)
            )
            if np.any(hessian_certificate < 0.0):
                raise ValueError("hessian_certificate must be non-negative")
        if self.third_derivative_authority not in (
            ANALYTIC_DIRECTION_AUTHORITY,
            FINITE_DIFFERENCE_AUTHORITY,
        ):
            raise ValueError("unknown third-derivative authority")
        if (
            isinstance(self.evaluations, bool)
            or not isinstance(self.evaluations, int)
            or self.evaluations < 0
        ):
            raise ValueError("evaluations must be a non-negative integer")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "fs_gradient", fs_gradient)
        object.__setattr__(self, "penalty_hessian", penalty_hessian)
        object.__setattr__(self, "gradient_certificate", gradient_certificate)
        object.__setattr__(self, "hessian", hessian)
        object.__setattr__(self, "hessian_certificate", hessian_certificate)
        object.__setattr__(self, "provenance", tuple(self.provenance))


def _validated_matrices(
    layout: StackedLayout,
    dense_matrices: Sequence[PredictorMatrix],
    n_observations: int,
    *,
    read: bool = True,
) -> tuple[PredictorMatrix, ...]:
    """The caller's matrices, their shapes checked, and their values where the pass reads them.

    ``read`` false: a binned layout's pass reads its own tables (``BinnedRows`` checks
    those), so the matrices' values are not scanned.
    """
    matrices = tuple(
        matrix
        if isinstance(matrix, BoundedPredictorMatrix)
        else np.asarray(matrix, dtype=np.float64)
        for matrix in dense_matrices
    )
    if len(matrices) != len(layout.predictors):
        raise ValueError("one dense predictor matrix per predictor is required")
    for state, matrix in zip(layout.predictors, matrices, strict=True):
        width = state.coefficient_slice.stop - state.coefficient_slice.start
        if matrix.shape != (n_observations, width) or (
            read
            and not isinstance(matrix, BoundedPredictorMatrix)
            and not np.all(np.isfinite(matrix))
        ):
            raise ValueError(f"dense matrix for predictor {state.name!r} has invalid shape")
    return matrices


def _finite_rows(values: NDArray[np.float64]) -> bool:
    """Whether every entry is finite, read a block of rows at a time on the fit's crew."""
    return all(
        pooled_row_blocks(
            lambda start, stop: bool(np.all(np.isfinite(values[start:stop]))),
            len(values),
            _CONTRACTION_ROWS,
        )
    )


def _stencil(
    rows: _PackedRows,
    eta: NDArray[np.float64],
    unit: NDArray[np.float64],
    step: float,
) -> _Stencil:
    """Packed rows at ``eta +- step*u`` and ``eta +- step/2*u`` (four evaluations)."""
    plus = rows(eta + step * unit)
    minus = rows(eta - step * unit)
    half = 0.5 * step
    return plus, minus, rows(eta + half * unit), rows(eta - half * unit)


def _first_derivatives(
    rows: _PackedRows,
    eta: NDArray[np.float64],
    step: float,
    *,
    analytic_first: _AnalyticFirst | None,
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]], list[_Stencil | None], int]:
    """First derivatives of the packed rows along the parameter axes.

    Returns ``(D1, C1, stencils, evaluations)``; ``stencils[q]`` is the
    four-point axis stencil the second-derivative stage reuses (``None`` for
    an analytic derivative, whose certificate is the family's).
    """
    n_observations, k_parameters = eta.shape
    first: list[NDArray[np.float64]] = []
    first_certificate: list[NDArray[np.float64]] = []
    stencils: list[_Stencil | None] = []
    evaluations = 0
    for q in range(k_parameters):
        stencil: _Stencil | None = None
        if analytic_first is not None:
            values, certificate = analytic_first.axes[q]
        else:
            unit = np.zeros((n_observations, k_parameters), dtype=np.float64)
            unit[:, q] = 1.0
            stencil = _stencil(rows, eta, unit, step)
            evaluations += 4
            values, certificate = _first_difference(stencil, step)
        first.append(values)
        first_certificate.append(certificate)
        stencils.append(stencil)
    if not all(_finite_rows(values) for values in first):
        raise LamlDerivativeError("a derivative of the packed row curvature is not finite")
    return first, first_certificate, stencils, evaluations


def _second_derivatives(
    rows: _PackedRows,
    eta: NDArray[np.float64],
    step: float,
    stencils: Sequence[_Stencil | None],
) -> tuple[
    dict[tuple[int, int], NDArray[np.float64]],
    dict[tuple[int, int], NDArray[np.float64]],
    int,
]:
    """Second derivatives of the packed rows along the axes and the mixed pairs.

    Returns ``(D2, C2, evaluations)`` for pairs ``q <= r``. Diagonal pairs use
    the five-point axis stencil; a mixed pair uses polarisation
    ``(D[e_q + e_r] - D[e_q] - D[e_r]) / 2`` on one extra stencil, with half
    the three certificates' sum: ``1 + 4K + 4K(K - 1)/2`` evaluations in all.
    """
    n_observations, k_parameters = eta.shape
    center = rows(eta)
    evaluations = 1
    second: dict[tuple[int, int], NDArray[np.float64]] = {}
    second_certificate: dict[tuple[int, int], NDArray[np.float64]] = {}
    for q in range(k_parameters):
        stencil = stencils[q]
        if stencil is None:
            unit = np.zeros((n_observations, k_parameters), dtype=np.float64)
            unit[:, q] = 1.0
            stencil = _stencil(rows, eta, unit, step)
            evaluations += 4
        second[(q, q)], second_certificate[(q, q)] = _second_difference(center, stencil, step)
    for q in range(k_parameters):
        for r in range(q + 1, k_parameters):
            direction = np.zeros((n_observations, k_parameters), dtype=np.float64)
            direction[:, q] = 1.0
            direction[:, r] = 1.0
            norms, unit = _unit_directions(direction)
            stencil = _stencil(rows, eta, unit, step)
            evaluations += 4
            values, certificate = _second_difference(center, stencil, step)
            scale = (norms * norms)[:, None]
            second[(q, r)] = (values * scale - second[(q, q)] - second[(r, r)]) / 2.0
            second_certificate[(q, r)] = (
                certificate * scale + second_certificate[(q, q)] + second_certificate[(r, r)]
            ) / 2.0
    if not all(_finite_rows(values) for values in second.values()):
        raise LamlDerivativeError("a derivative of the packed row curvature is not finite")
    return second, second_certificate, evaluations


def _cross_all(
    matrices: tuple[PredictorMatrix, ...],
    slices: tuple[slice, ...],
    packed: NDArray[np.float64],
    width: int,
    *,
    chunk: int = _ROW_CHUNK,
) -> NDArray[np.float64]:
    """``X^T diag-blocks(packed[:, k, :]) X`` for every ``k`` at once, as ``(m, P, P)``.

    ``packed`` is ``(n, m, K(K+1)/2)``. Each channel is one GEMM per row chunk,
    with at most ``chunk * m * P_r`` doubles of scratch.
    """
    n_observations, count, channels = packed.shape
    pairs = packed_pairs(len(matrices))
    if channels != len(pairs):
        raise ValueError("packed weights must carry one channel per parameter pair")
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    chunk = matrix_row_chunk(matrices, chunk)
    result = np.zeros((count, width, width), dtype=np.float64)
    for channel, (left, right) in enumerate(pairs):
        left_matrix = matrices[left]
        right_matrix = matrices[right]
        width_left = left_matrix.shape[1]
        width_right = right_matrix.shape[1]
        accumulator = np.zeros((width_left, count * width_right), dtype=np.float64)
        for start in range(0, n_observations, chunk):
            rows = slice(start, min(start + chunk, n_observations))
            weighted = (
                packed[rows, :, channel][:, :, None] * right_matrix[rows][:, None, :]
            ).reshape(rows.stop - rows.start, count * width_right)
            accumulator += left_matrix[rows].T @ weighted
        block = np.moveaxis(accumulator.reshape(width_left, count, width_right), 1, 0)
        result[:, slices[left], slices[right]] += block
        if left != right:
            result[:, slices[right], slices[left]] += np.transpose(block, (0, 2, 1))
    return 0.5 * (result + np.transpose(result, (0, 2, 1)))


class _TableRows:
    """One predictor's rows from a pass's bin tables, sliced as a bounded matrix is.

    ``BinnedRows`` forms ``S = B R`` once; rows are gathers from it. The chunk is
    the fit's own row budget.
    """

    def __init__(self, tables: BinnedRows, q: int, width: int, chunk_size: int) -> None:
        self._tables, self._q = tables, q
        self.shape = (tables.n, width)
        self.chunk_size = chunk_size

    def __getitem__(self, rows: slice) -> NDArray[np.float64]:
        start, stop, _ = rows.indices(self.shape[0])
        return self._tables.rows(self._q, start, stop)


def _binned_crosses(
    layout: StackedLayout,
    tables: BinnedRows,
    first: list[NDArray[np.float64]],
    directions: NDArray[np.float64],
    slices: tuple[slice, ...],
    beside: Callable[..., object] | None = None,
    stacked: NDArray[np.float64] | None = None,
    levels: tuple[slice, ...] = (),
) -> tuple[NDArray[np.float64] | list[Matrix], NDArray[np.float64] | None, object]:
    """``X' V_k X`` as ``(m, P, P)``, ``V_k = sum_q (X_q beta_k) D1_q``, all directions per sweep.

    ``BinnedRows.cross_jobs`` reads each term pair's index columns once for a set of
    directions, the sets sized to keep their predictor directions within a quarter of
    ``max_memory``. Where it declines, each direction is one Gram on the group route, sharing
    one set of pass factors. Also returns the predictor directions ``X_q beta_k`` as
    ``(K, n, m)`` when one set holds every direction (else None), for the Hessian pass's row
    loop, and the value of ``beside(section)``, the family's evaluation, which runs the first
    set's jobs beside its own (``_beside``), or alone without ``section`` where no set has
    jobs. ``stacked`` is ``first`` as one C-ordered ``(K, n, c)`` float64 array where the caller
    holds one. With large effects' ``levels``, each Gram is an arrow, formed by itself.
    """
    width = layout.n_coefficients
    count = directions.shape[1]
    n_observations, n_channels = first[0].shape
    batch = max(1, min(count, resolve_max_memory() // 4 // (8 * n_observations * len(first))))
    factors = PassFactors()

    def row_weights(
        k: int, eta: NDArray[np.float64] | None = None, local: int = 0
    ) -> NDArray[np.float64]:
        """Direction ``k``'s ``V_k``, packed."""
        weights = np.zeros((n_channels, n_observations), dtype=np.float64)
        for q, derivative in enumerate(first):
            if eta is not None:
                column = eta[q, :, local : local + 1]
                with np.errstate(over="ignore", invalid="ignore"):
                    weights += (derivative * column).T
            else:
                rows = tables.row_products(q, directions[slices[q], k : k + 1])
                with np.errstate(over="ignore", invalid="ignore"):
                    weights += derivative.T * rows(slice(0, n_observations))[:, 0]
        if not np.all(np.isfinite(weights)):
            raise LamlDerivativeError("a row weight of the Hessian's crossproduct is not finite")
        return weights

    kept_levels: NDArray[np.float64] | None = None
    if levels:
        arrows: list[Matrix] = []
        ok = True
        for start in range(0, count, batch):
            stop = min(start + batch, count)
            eta = tables.direction_rows(directions[:, start:stop], slices)
            if stop - start == count:
                kept_levels = eta
            for k in range(start, stop):
                arrow = joint_curvature(layout, row_weights(k, eta, k - start), levels, factors)
                if arrow is None:
                    ok = False
                    break
                arrows.append(arrow)
            eta = None
            if not ok:
                break
        if ok:
            return arrows, kept_levels, None if beside is None else beside()
    crosses = np.zeros((count, width, width), dtype=np.float64)
    if stacked is None:
        stacked = np.ascontiguousarray(np.stack(first), dtype=np.float64)

    def grouped(
        k: int, eta: NDArray[np.float64] | None = None, local: int = 0
    ) -> NDArray[np.float64]:
        """Direction ``k``'s ``X' V_k X`` on the group route."""
        return grouped_curvature(layout, row_weights(k, eta, local), factors=factors)

    kept, value, pending = None, None, beside
    for start in range(0, count, batch):
        stop = min(start + batch, count)
        eta = (
            kept_levels
            if kept_levels is not None and start == 0 and stop == count
            else tables.direction_rows(directions[:, start:stop], slices)
        )
        out = crosses[start:stop]
        section = None if eta is None else tables.cross_jobs(stacked, eta, slices, width, out)
        block = None
        if section is not None:
            jobs, finish, job_bytes = section
            if pending is None:
                pooled_for(_call, jobs, job_bytes, kernels=CROSS_KERNELS)
            else:
                value, pending = pending(_Section(jobs, job_bytes, CROSS_KERNELS)), None
            block = finish()
        if block is None:
            for k in range(start, stop):
                crosses[k] = grouped(k, eta, k - start)
        if stop - start == count:
            kept = eta
        eta = None
    if pending is not None:
        value = pending()
    return crosses, kept, value


def _call(job: Callable[[], object]) -> object:
    return job()


@dataclass(frozen=True)
class _Section:
    """Jobs a pass runs on the fit's crew beside its family's evaluation (``_beside``).

    ``job_bytes`` is one job's working set and ``kernels`` the compiled kernels every
    job calls (``pooled_for``).
    """

    jobs: list
    job_bytes: int = 1 << 12
    kernels: tuple = ()


_NO_SECTION = _Section([])


class _ChunkRefusedError(Exception):
    """A row chunk the family refuses, which sends the whole pass to finite differences."""


@dataclass(frozen=True)
class _RowWork:
    """A family's evaluation over row chunks, as ``lanes`` that take the chunks in order.

    A chunk writes only its own rows of outputs the chunks share, so any lane may take it
    on any thread; ``join()`` returns the evaluation once every lane has ended.
    ``chunk_bytes`` is one lane's working set, a chunk's.
    """

    lanes: list[Callable[[], None]]
    chunk_bytes: int
    join: Callable[[], object]


def _row_work(
    count: int, evaluate: Callable[[int], None], finish: Callable[[], object], chunk_bytes: int
) -> _RowWork:
    """``evaluate(i)`` for chunks ``0 .. count - 1`` on lanes, decided as the loop over them in order.

    That loop stops at its first chunk that raises: :class:`_ChunkRefusedError` makes the
    evaluation ``None`` and anything else propagates; without one it is ``finish()``. The
    lanes claim chunks in order from one counter, keep what a chunk raised, and claim none
    past a chunk that raised, so every chunk before the first failure in chunk order has
    run and succeeded, and ``join`` reaches that failure first whichever lane ran which.
    """
    outcomes: list[Exception | None] = [None] * count
    failed = [count]  # the first chunk known to have raised
    claimed = [0]
    lock = threading.Lock()

    def lane() -> None:
        while True:
            with lock:
                index = claimed[0]
                claimed[0] = index + 1
                if index >= count or index > failed[0]:
                    return
            try:
                evaluate(index)
            except Exception as exc:  # decided in chunk order by join
                outcomes[index] = exc
                with lock:
                    failed[0] = min(failed[0], index)

    def join() -> object:
        for outcome in outcomes:
            if isinstance(outcome, _ChunkRefusedError):
                return None
            if outcome is not None:
                raise outcome
        return finish()

    return _RowWork([lane] * min(_FAMILY_LANES, count), chunk_bytes, join)


def _at_one_level(task: Callable[[], object]) -> object:
    """``task()`` with every pooled section it starts run on its own thread, one parallelism level."""
    with parallel_config(n_jobs=1):
        return task()


def _own_links(links: Sequence[object]) -> bool:
    """Whether every link is one of the package's own classes, safe to call on any thread."""
    return all(type(link).__module__.partition(".")[0] == "superglm" for link in links)


def _beside(
    family: DistributionalFamily | None,
    work: _RowWork | None,
    section: _Section,
    links: Sequence[object] = (),
) -> object:
    """``work``'s evaluation of ``family``'s rows, with ``section``'s jobs run on the fit's crew.

    A built-in family's lanes, under the package's own ``links``, are items of the jobs'
    section; several lanes each run at one parallelism level (a chunk's kernels keep their
    row blocks on its lane's thread), a single lane leaves its kernels their own. Any other
    family's or link's chunks run first on the calling thread, in order: those callbacks
    never promised to be thread-safe. Jobs and chunks write only their own outputs, so
    neither the crew's order nor the route changes a bit. The pool runs items alone while a
    declared kernel is not loaded (``pooled_for``): a job leads to load it, and a section
    without jobs declares none. ``work`` None runs the jobs alone.
    """
    jobs, job_bytes = section.jobs, section.job_bytes
    kernels = section.kernels if jobs else ()
    if work is None:
        pooled_for(_call, jobs, job_bytes, kernels=kernels)
        return None
    if type(family) in _BUILTIN_FAMILIES and _own_links(links):
        lanes = work.lanes
        if len(lanes) > 1:
            lanes = [partial(_at_one_level, lane) for lane in lanes]
        lead = 1 if jobs and not all(kernel.signatures for kernel in kernels) else 0
        items = [*jobs[:lead], *lanes, *jobs[lead:]]
        pooled_for(_call, items, max(job_bytes, work.chunk_bytes), kernels=kernels, long_items=True)
        return work.join()
    for lane in work.lanes:
        lane()
    value = work.join()
    pooled_for(_call, jobs, job_bytes, kernels=kernels)
    return value


def _absolute_contraction(
    tables: BinnedRows,
    directions: NDArray[np.float64],
    row_weights: NDArray[np.float64] | None,
    slices: tuple[slice, ...],
    chunk: int,
) -> NDArray[np.float64]:
    """``sum_q |X_q directions|' row_weights[:, q]``; no row is read of a predictor whose weights
    are all zero, nor any without weights.

    A predictor's span of whole row chunks is a task on the fit's crew, which forms each
    chunk's sum as one loop over the chunks forms it; the sums join the total in predictor
    and row order, so the bits do not depend on the workers. The sums a window of spans holds
    stay within ``_HELD_ADDEND_BYTES``, however many directions and rows there are.
    """
    width = directions.shape[1]
    total = np.zeros(width, dtype=np.float64)
    if row_weights is None:
        return total
    read = [q for q in range(len(slices)) if np.any(row_weights[:, q])]
    products = {q: tables.row_products(q, directions[slices[q]]) for q in read}
    span_rows = min(_CONTRACTION_ROWS, _HELD_ADDEND_BYTES // (8 * max(1, width)))
    span = chunk * max(1, span_rows // chunk)
    items = [(q, start) for q in read for start in range(0, tables.n, span)]

    def contract(item: tuple[int, int]) -> list[NDArray[np.float64]]:
        q, start = item
        stop = min(start + span, tables.n)
        sums = []
        for first in range(start, stop, chunk):
            rows = slice(first, min(first + chunk, stop))
            local = products[q](rows)
            sums.append(np.dot(np.abs(local, out=local).T, row_weights[rows, q]))
        return sums

    held = 8 * max(1, width) * (span // chunk)
    window = max(2 * section_threads(), _HELD_ADDEND_BYTES // held)
    for group in itertools.batched(items, window):
        for sums in pooled_for(contract, list(group), 16 * chunk * max(1, width)):
            for part in sums:
                total += part
    return total


def _nonzero(values: NDArray[np.float64]) -> bool:
    """``np.any(values)``, reading one entry where every entry is one broadcast value."""
    if values.size and not any(values.strides):
        return bool(values.flat[0])
    return bool(np.any(values))


def _row_contractions(
    leverages: NDArray[np.float64],
    weights: NDArray[np.float64],
    first: Sequence[NDArray[np.float64]],
    first_certificate: Sequence[NDArray[np.float64]] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Each row's ``(<D1_q[i], G_i>_w, <C1_q[i], |G_i|>_w)`` in column ``q`` of two ``(n, K)``
    arrays, ``G_i`` its packed leverage blocks; None for the second without ``first_certificate``.

    Blocks of ``_CONTRACTION_ROWS`` rows are tasks on the fit's crew, each writing only its
    rows; a row's terms read that row alone, so the blocks give the bits one expression over
    every row gives. Each column is contiguous, as the sums over it read it.
    """
    n_observations, k_parameters = len(leverages), len(first)
    first_leverage = row_array(k_parameters, n_observations).T
    certificate_leverage = (
        None if first_certificate is None else row_array(k_parameters, n_observations).T
    )

    def block(start: int) -> None:
        rows = slice(start, min(start + _CONTRACTION_ROWS, n_observations))
        local = leverages[rows] * weights
        for q in range(k_parameters):
            first_leverage[rows, q] = np.sum(local * first[q][rows], axis=1)
        if first_certificate is None or certificate_leverage is None:
            return
        np.abs(local, out=local)
        for q in range(k_parameters):
            certificate_leverage[rows, q] = np.sum(local * first_certificate[q][rows], axis=1)

    starts = list(range(0, n_observations, _CONTRACTION_ROWS))
    pooled_for(block, starts, 32 * _CONTRACTION_ROWS * leverages.shape[1])
    return first_leverage, certificate_leverage


def _second_contractions(
    p: _GradientPass,
    second: Mapping[tuple[int, int], NDArray[np.float64]],
    second_certificate: Mapping[tuple[int, int], NDArray[np.float64]],
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64] | None, float]:
    """Each row's terms of the second derivatives' contractions, with ``G_i`` its leverage blocks.

    ``(Q, C, N, s)``: ``Q[qr, i] = <D2_qr[i], G_i>_w`` for each packed pair, ``C[qr, i] =
    <C2_qr[i], |G_i|>_w``, ``N[q, i] = tr(G_i) <C1_q[i], w>`` and ``s = sum_i sqrt(tr G_i)
    <|G_i w|, ||D1[i]||>``. Certificates that are zero on every row (a closed form's) leave
    ``C`` None, or ``N`` None and ``s`` zero. Blocks of ``_CONTRACTION_ROWS`` rows are tasks on
    the fit's crew, each writing only its rows.
    """
    n_observations, k_parameters = p.eta.shape
    pairs = packed_pairs(k_parameters)
    diagonal = [channel for channel, (left, right) in enumerate(pairs) if left == right]
    second_rows = row_array(len(pairs), n_observations)
    second_certified = any(_nonzero(second_certificate[pair]) for pair in pairs)
    error_rows = row_array(len(pairs), n_observations) if second_certified else None
    first_certified = p.certificate_leverage is not None
    norm_rows = row_array(k_parameters, n_observations) if first_certified else None
    shares = row_array(n_observations if first_certified else 0)

    def block(start: int) -> None:
        rows = slice(start, min(start + _CONTRACTION_ROWS, n_observations))
        weighted = p.leverages[rows] * p.weights
        for at, pair in enumerate(pairs):
            _row_dots(weighted, second[pair][rows], second_rows[at, rows])
        if error_rows is None and norm_rows is None:
            return
        # Adjusted row leverage traces can be negative after subtracting counter-curved directions.
        trace = np.abs(np.sum(weighted[:, diagonal], axis=1))
        absolute = np.abs(weighted, out=weighted)
        if error_rows is not None:
            for at, pair in enumerate(pairs):
                _row_dots(absolute, second_certificate[pair][rows], error_rows[at, rows])
        if norm_rows is None:
            return
        for q in range(k_parameters):
            norm_rows[q, rows] = np.dot(p.first_certificate[q][rows], p.weights) * trace
        size = np.sqrt(sum(p.first[q][rows] * p.first[q][rows] for q in range(k_parameters)))
        _row_dots(absolute, size, shares[rows])
        shares[rows] *= np.sqrt(trace)

    starts = list(range(0, n_observations, _CONTRACTION_ROWS))
    pooled_for(block, starts, 32 * _CONTRACTION_ROWS * len(pairs))
    return second_rows, error_rows, norm_rows, float(np.sum(shares))


def _leverage_blocks(
    matrices: tuple[PredictorMatrix, ...],
    slices: tuple[slice, ...],
    inverse: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``G_i = X_i H^-1 X_i^T`` for every row from the rows, packed ``(n, K(K+1)/2)``.

    A binned layout reads its tables instead (``BinnedRows.leverage_jobs``) unless they decline.
    """
    k_parameters = len(matrices)
    pairs = packed_pairs(k_parameters)
    blocks = row_array(matrices[0].shape[0], len(pairs))
    chunk = matrix_row_chunk(matrices, _ROW_CHUNK)
    for start in range(0, len(blocks), chunk):
        rows = slice(start, min(start + chunk, len(blocks)))
        local = tuple(matrix[rows] for matrix in matrices)
        for channel, (left, right) in enumerate(pairs):
            product = local[left] @ inverse[slices[left], slices[right]]
            blocks[rows, channel] = np.einsum("ij,ij->i", product, local[right])
    return blocks


def _take_curved(
    blocks: NDArray[np.float64],
    matrices: tuple[Any, ...],
    slices: tuple[slice, ...],
    curved: CounterCurvature,
) -> None:
    """Subtract ``curved.taken``-weighted ``X_i w w' X_i^T`` from packed row leverages in place."""
    chunk = matrix_row_chunk(matrices, _ROW_CHUNK)
    for start in range(0, len(blocks), chunk):
        rows = slice(start, min(start + chunk, len(blocks)))
        along = [
            matrix[rows] @ curved.bent[own] for matrix, own in zip(matrices, slices, strict=True)
        ]
        for channel, (left, right) in enumerate(packed_pairs(len(matrices))):
            blocks[rows, channel] -= (along[left] * along[right]) @ curved.taken


def _packed_weights(k_parameters: int) -> NDArray[np.float64]:
    return np.array(
        [1.0 if left == right else 2.0 for left, right in packed_pairs(k_parameters)],
        dtype=np.float64,
    )


def _rank_hessian(
    layout: StackedLayout,
    lambdas: Mapping[str, float],
    face: PenaltyFace | None,
    *,
    evaluation: _PenaltyLogdetEvaluation | None = None,
) -> dict[tuple[str, str], float]:
    """``d^2 log|S_lambda|_+ / d rho_i d rho_j`` for every pair in one penalty group."""
    if evaluation is None:
        evaluation = (
            _compute_penalty_logdet_evaluation(dict(lambdas), list(layout.penalties))
            if face is None
            else _projected_finite_penalty_evaluation(layout=layout, lambdas=lambdas, face=face)
        )
    return evaluation.hessian


def _penalty_apply(
    component: EFSComponentState, vector: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``S_k v`` in full coordinates: the component's block applied to its slice."""
    result = np.zeros_like(vector)
    block = component.coefficient_slice
    result[block] = component.apply(vector[block])
    return result


def _with_penalty(cross: Arrow, component: EFSComponentState) -> Arrow:
    """``cross + lambda S`` for the component's penalty."""
    penalty = ArrowSum(len(cross), cross.levels)
    block = component.coefficient_slice
    own = component.penalty if component.diagonal is None else component.diagonal
    add_block(penalty, block, block, component.lambda_value * own)
    return cross + penalty.arrow()


def _penalty_traces(
    inverse: Matrix, estimated: Sequence[EFSComponentState]
) -> tuple[list[float], list[list[float]]]:
    """``tr(H^-1 S_k)`` of each component, and ``tr(H^-1 S_l H^-1 S_k)`` of each pair."""
    slices = [component.coefficient_slice for component in estimated]
    count = range(len(estimated))
    # An arrow's inverse is not read over its levels, whose penalties are identities: the
    # components that are theirs, and which effect's each is.
    levels = levels_of(inverse)
    whole = {k: levels.index(at) for k, at in enumerate(slices) if at in levels}

    def penalised(k: int, ell: int) -> NDArray[np.float64]:
        """``(H^-1)_kl S_l``."""
        block = inverse[slices[k], slices[ell]]
        return block if ell in whole else block @ estimated[ell].penalty

    # Every ordered pair's once: the pair (k, l) reads its own and (l, k)'s.
    blocks = {
        pair: penalised(*pair)
        for pair in itertools.product(count, count)
        if not (pair[0] in whole and pair[1] in whole)
    }

    def product_trace(k: int, ell: int) -> float:
        if (k, ell) not in blocks:
            return inverse.level_squares(whole[k], whole[ell])
        return float(np.sum(blocks[k, ell] * blocks[ell, k].T, dtype=np.float64))

    traces = [
        np.sum(inverse.diagonal()[at] if k in whole else inverse[at, at] * estimated[k].penalty)
        for k, at in enumerate(slices)
    ]
    return list(map(float, traces)), [[product_trace(k, ell) for ell in count] for k in count]


_CertifiedRows = tuple[NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True)
class _AnalyticFirst:
    """A family's analytic derivatives along every parameter axis.

    ``axes[q]`` is ``(values, certificate)`` along ``e_q``: the slice
    ``-l[:, :, q]`` of the row's third-derivative tensor in the predictors.
    All axes are evaluated first, so one refused axis sends the whole pass to
    differences. ``state`` is the family's row state at the pass's ``eta``
    (``curvature_direction_state``), which its second directions there read too.
    ``stacked`` is the array whose planes are the axes' values, where the row blocks
    wrote them into one writable C-ordered ``(K, n, c)`` array, else None.
    """

    axes: tuple[_CertifiedRows, ...]
    state: object | None = None
    stacked: NDArray[np.float64] | None = None


def _no_error(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """A closed form's certificate: zero on every row, a read-only view holding no memory."""
    return np.broadcast_to(np.float64(0.0), values.shape)


# What a family raises to refuse its analytic directions, wherever it raises it.
_REFUSALS = (
    TypeError,
    ValueError,
    FloatingPointError,
    OverflowError,
    UnsupportedLikelihoodContractError,
    LamlDerivativeError,
)


def _compiled_third_rows(
    family: DistributionalFamily, y: NDArray, links: tuple, likelihood_plan: FamilyLikelihoodPlan
) -> object | None:
    """The family's compiled third-derivative rows for these links, or None.

    Only a built-in family's own class, checked before its hook is read: a subclass may
    override the derivatives they compute.
    """
    if type(family) not in _BUILTIN_FAMILIES:
        return None
    hook = getattr(family, "predictor_third_rows", None)
    return None if hook is None else hook(y, likelihood_plan, links)


def _compiled_first_derivative(
    rows, eta: NDArray[np.float64], section: _Section
) -> _AnalyticFirst | None:
    """Every axis's derivative from the family's compiled rows, or None where a row declines.

    Blocks of ``_THIRD_ROW_BLOCK`` rows are items of ``section``'s pool beside its jobs; the
    jobs run exactly once whatever the rows do. A refusal (``_REFUSALS``) raised while the
    rows are prepared or a block evaluated declines, as a row does. Each block writes only
    its own rows, and a row's values read that row alone, so the bits do not depend on the
    workers. The one entry a row holds to an error bound, ``rows.certified``'s (axis,
    channel), writes its certificate there.
    """
    n_observations, k_parameters = eta.shape
    channels = k_parameters * (k_parameters + 1) // 2
    values = row_array(k_parameters, n_observations, channels)
    certificates = [_no_error(values[q]) for q in range(k_parameters)]
    planes = row_array(channels, n_observations if rows.certified is not None else 0)
    error = None
    if rows.certified is not None:
        axis, channel = rows.certified
        certificates[axis], error = planes.T, planes[channel]
    try:
        evaluate = rows.blocks(eta, values, error)
    except _REFUSALS:
        _beside(None, None, section)
        return None
    declined = [False]

    def block(start: int) -> None:
        if declined[0]:
            return
        stop = min(start + _THIRD_ROW_BLOCK, n_observations)
        planes[:, start:stop] = 0.0
        try:
            completed = evaluate(start, stop)
        except _REFUSALS:
            completed = False
        if not completed:
            declined[0] = True

    blocks = [partial(block, start) for start in range(0, n_observations, _THIRD_ROW_BLOCK)]
    # The first block leads, so that it loads its kernel before the crew starts. The pool
    # waits on a declared kernel until an item loads it, so a section's kernels are declared
    # only where it has jobs to call them.
    items = [*blocks[:1], *section.jobs, *blocks[1:]]
    kernels = (*(section.kernels if section.jobs else ()), *rows.kernels)
    pooled_for(_call, items, max(section.job_bytes, 1 << 12), kernels=kernels)
    if declined[0]:
        return None
    return _AnalyticFirst(
        axes=tuple((values[q], certificates[q]) for q in range(k_parameters)), stacked=values
    )


def _analytic_first_derivative(
    family: DistributionalFamily,
    y: NDArray,
    eta: NDArray[np.float64],
    links: tuple,
    likelihood_plan: FamilyLikelihoodPlan,
    n_observations: int,
    k_parameters: int,
    *,
    section: _Section = _NO_SECTION,
    differenced: tuple[type[Exception], ...] = _REFUSALS,
) -> _AnalyticFirst | None:
    """The family's analytic directional derivative of the observed curvature, if usable.

    A family's compiled third-derivative rows (``predictor_third_rows``) are taken first,
    on the fit's crew; where they decline, the route below decides. ``None`` when the
    family does not implement the protocol or refuses these links (NB2 and GammaLS accept
    only their log links) or a row (a two-piece row on its join) with one of
    ``differenced``; the caller then differences, and any other error propagates. A family
    with ``stacked_curvature_directions`` takes the ``K`` axes stacked, so its state is
    evaluated once per pass rather than once per axis, over blocks of ``STACKED_ROW_CHUNK``
    rows, which bound its ``K``-fold scratch. The blocks run on the fit's crew with
    ``section``'s jobs (``_beside``), each writing its own rows.
    """
    if not isinstance(
        family, (PredictorCurvatureDirectionalFamily, CertifiedCurvatureDirectionalFamily)
    ):
        _beside(family, None, section)
        return None
    try:
        third_rows = _compiled_third_rows(family, y, links, likelihood_plan)
    except _REFUSALS:
        third_rows = None
    if third_rows is not None:
        compiled = _compiled_first_derivative(third_rows, eta, section)
        if compiled is not None:
            return compiled
        section = _NO_SECTION  # its jobs ran beside the rows that declined
    channels = k_parameters * (k_parameters + 1) // 2

    def derivative(
        y_rows: NDArray,
        eta_rows: NDArray[np.float64],
        unit: NDArray[np.float64],
        plan_rows: FamilyLikelihoodPlan,
        state: object | None = None,
    ) -> _CertifiedRows:
        analytic = analytic_curvature_direction(
            family, y_rows, eta_rows, unit, links, plan_rows, state=state
        )
        if analytic is None:
            raise UnsupportedLikelihoodContractError("the family refused these links")
        expected = (*unit.shape[:-1], channels)
        values, certificate = analytic
        if values.shape != expected or not np.all(np.isfinite(values)):
            raise LamlDerivativeError("family returned an invalid curvature direction")
        if certificate is None:
            return values, _no_error(values)
        if (
            certificate.shape != expected
            or not np.all(np.isfinite(certificate))
            or np.any(certificate < 0.0)
        ):
            raise LamlDerivativeError("family returned an invalid curvature-direction certificate")
        return values, certificate

    def axis_units(rows: int) -> NDArray[np.float64]:
        units = np.zeros((k_parameters, rows, k_parameters), dtype=np.float64)
        for q in range(k_parameters):
            units[q, :, q] = 1.0
        return units

    # What the blocks share beside ``values``: a whole evaluation's axes and state, or the
    # certificate the first block with an error allocates.
    held: dict[str, object] = {}

    def refusing(evaluate: Callable[[int], None]) -> Callable[[int], None]:
        def refused(index: int) -> None:
            try:
                evaluate(index)
            except differenced as exc:
                raise _ChunkRefusedError from exc

        return refused

    try:
        stacked = getattr(family, "stacked_curvature_directions", False) is True
    except _REFUSALS:
        _beside(family, None, section)
        return None
    chunk = min(curvature_kernels.STACKED_ROW_CHUNK, n_observations)
    if not stacked or chunk == n_observations:

        def whole(_index: int) -> None:
            """Every row at once: one block, or one call per axis."""
            if stacked:
                # One block of rows: the family's state at eta serves both passes' directions.
                state = curvature_direction_state(family, y, eta, links, likelihood_plan)
                values, certificate = derivative(y, eta, axis_units(chunk), likelihood_plan, state)
                held["axes"] = [(values[q], certificate[q]) for q in range(k_parameters)]
                held["state"] = state
                return
            axes = []
            for q in range(k_parameters):
                unit = np.zeros((n_observations, k_parameters), dtype=np.float64)
                unit[:, q] = 1.0
                axes.append(derivative(y, eta, unit, likelihood_plan))
            held["axes"] = axes

        work = _row_work(
            1,
            refusing(whole),
            lambda: _AnalyticFirst(
                axes=tuple(cast("list[_CertifiedRows]", held["axes"])), state=held.get("state")
            ),
            8 * k_parameters * n_observations * channels * _FAMILY_SCRATCH,
        )
        return cast("_AnalyticFirst | None", _beside(family, work, section, links))

    values = row_array(k_parameters, n_observations, channels)
    starts = list(range(0, n_observations, chunk))
    units = axis_units(chunk)
    lock = threading.Lock()

    def block(index: int) -> None:
        start = starts[index]
        stop = min(start + chunk, n_observations)
        plan_rows = likelihood_plan.take(np.arange(start, stop, dtype=np.intp))
        values[:, start:stop], row_certificate = derivative(
            y[start:stop],
            eta[start:stop],
            units if stop - start == chunk else axis_units(stop - start),
            plan_rows,
        )
        if np.any(row_certificate):
            with lock:  # the first block with an error allocates the whole certificate
                if "certificate" not in held:
                    held["certificate"] = row_array(*values.shape)
                    cast(NDArray[np.float64], held["certificate"])[:] = 0.0
            cast(NDArray[np.float64], held["certificate"])[:, start:stop] = row_certificate

    def finish() -> _AnalyticFirst:
        certificate = cast(NDArray[np.float64], held.get("certificate", _no_error(values)))
        return _AnalyticFirst(
            axes=tuple((values[q], certificate[q]) for q in range(k_parameters)), stacked=values
        )

    work = _row_work(
        len(starts),
        refusing(block),
        finish,
        8 * k_parameters * chunk * channels * _FAMILY_SCRATCH,
    )
    return cast("_AnalyticFirst | None", _beside(family, work, section, links))


def _compiled_fourth_rows(
    family: DistributionalFamily, y: NDArray, links: tuple, likelihood_plan: FamilyLikelihoodPlan
) -> object | None:
    """The family's compiled fourth-derivative rows for these links, or None.

    Only a built-in family's own class, checked before its hook is read: a subclass may
    override the derivatives they compute.
    """
    if type(family) not in _BUILTIN_FAMILIES:
        return None
    hook = getattr(family, "predictor_fourth_rows", None)
    return None if hook is None else hook(y, likelihood_plan, links)


def _compiled_second_derivative(
    rows, eta: NDArray[np.float64], section: _Section
) -> (
    tuple[
        dict[tuple[int, int], NDArray[np.float64]],
        dict[tuple[int, int], NDArray[np.float64]],
    ]
    | None
):
    """Every axis pair's second derivative from compiled rows, or None where a row declines.

    Mirrors :func:`_compiled_first_derivative`: blocks of ``_THIRD_ROW_BLOCK`` rows run beside
    ``section``'s jobs on the fit's crew, and each row writes only its own outputs.
    """
    n_observations, k_parameters = eta.shape
    pairs = [(q, r) for q in range(k_parameters) for r in range(q, k_parameters)]
    channels = len(pairs)
    values = row_array(channels, n_observations, channels)
    certificates = [_no_error(values[index]) for index in range(channels)]
    certified = getattr(rows, "fourth_certified", None)
    planes = row_array(channels, n_observations if certified is not None else 0)
    error = None
    if certified is not None:
        pair_index, channel = certified
        certificates[pair_index], error = planes.T, planes[channel]
    try:
        evaluate = rows.fourth_blocks(eta, values, error)
    except _REFUSALS:
        _beside(None, None, section)
        return None
    declined = [False]

    def block(start: int) -> None:
        if declined[0]:
            return
        stop = min(start + _THIRD_ROW_BLOCK, n_observations)
        planes[:, start:stop] = 0.0
        try:
            completed = evaluate(start, stop)
        except _REFUSALS:
            completed = False
        if not completed:
            declined[0] = True

    blocks = [partial(block, start) for start in range(0, n_observations, _THIRD_ROW_BLOCK)]
    items = [*blocks[:1], *section.jobs, *blocks[1:]]
    kernels = (*(section.kernels if section.jobs else ()), *rows.fourth_kernels)
    pooled_for(_call, items, max(section.job_bytes, 1 << 12), kernels=kernels)
    if declined[0]:
        return None
    return (
        {pair: values[index] for index, pair in enumerate(pairs)},
        {pair: certificates[index] for index, pair in enumerate(pairs)},
    )


def _analytic_second_derivatives(
    family: DistributionalFamily,
    y: NDArray,
    eta: NDArray[np.float64],
    links: tuple,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    step: float,
    state: object | None = None,
    section: _Section = _NO_SECTION,
) -> (
    tuple[
        dict[tuple[int, int], NDArray[np.float64]],
        dict[tuple[int, int], NDArray[np.float64]],
    ]
    | None
):
    """The family's analytic second derivatives of the curvature along every axis pair.

    Stacked over the ``K(K+1)/2`` pairs, a family with
    ``stacked_curvature_directions`` in blocks of ``STACKED_ROW_CHUNK`` rows so
    that its scratch is bounded by the block; ``step`` is the differenced pass's
    step, used as a near-kink certificate's reach. ``state`` is the family's row
    state at ``eta`` from the gradient pass, read where one block holds every row.
    The blocks run on the fit's crew with ``section``'s jobs (``_beside``); each
    writes its own rows of the result. Returns ``(D2, C2)`` like
    :func:`_second_derivatives`, or ``None`` (the caller then differences) when the
    family cannot supply them.
    """
    if not isinstance(
        family,
        (PredictorCurvatureSecondDirectionalFamily, CertifiedCurvatureSecondDirectionalFamily),
    ):
        _beside(family, None, section)
        return None
    try:
        fourth_rows = _compiled_fourth_rows(family, y, links, likelihood_plan)
    except _REFUSALS:
        fourth_rows = None
    if fourth_rows is not None:
        compiled = _compiled_second_derivative(fourth_rows, eta, section)
        if compiled is not None:
            return compiled
        section = _NO_SECTION  # its jobs ran beside the rows that declined
    n_observations, k_parameters = eta.shape
    pairs = [(q, r) for q in range(k_parameters) for r in range(q, k_parameters)]
    # Axis pairs are the same on every row, so they broadcast over the rows.
    first = np.zeros((len(pairs), 1, k_parameters), dtype=np.float64)
    second = np.zeros_like(first)
    for index, (q, r) in enumerate(pairs):
        first[index, 0, q] = 1.0
        second[index, 0, r] = 1.0
    stacked = getattr(family, "stacked_curvature_directions", False) is True
    chunk = min(curvature_kernels.STACKED_ROW_CHUNK, n_observations) if stacked else n_observations
    channels = k_parameters * (k_parameters + 1) // 2
    values = row_array(len(pairs), n_observations, channels)
    starts = list(range(0, n_observations, chunk))
    whole = chunk == n_observations
    held: dict[str, NDArray[np.float64]] = {}
    lock = threading.Lock()

    def block(index: int) -> None:
        start = starts[index]
        stop = min(start + chunk, n_observations)
        plan_rows = (
            likelihood_plan
            if whole
            else likelihood_plan.take(np.arange(start, stop, dtype=np.intp))
        )
        try:
            analytic = analytic_curvature_second_direction(
                family,
                y if whole else y[start:stop],
                eta if whole else eta[start:stop],
                first,
                second,
                links,
                plan_rows,
                step=step,
                state=state if whole else None,
            )
        except (TypeError, ValueError, FloatingPointError, OverflowError) as exc:
            raise _ChunkRefusedError from exc
        if analytic is None:
            raise _ChunkRefusedError
        row_values, row_certificate = analytic
        expected = (len(pairs), stop - start, channels)
        if row_values.shape != expected or not np.all(np.isfinite(row_values)):
            raise _ChunkRefusedError
        values[:, start:stop] = row_values
        if row_certificate is None:
            return
        if (
            row_certificate.shape != expected
            or not np.all(np.isfinite(row_certificate))
            or np.any(row_certificate < 0.0)
        ):
            raise _ChunkRefusedError
        with lock:  # the first block with a certificate allocates the whole one
            if "certificate" not in held:
                held["certificate"] = row_array(*values.shape)
                held["certificate"][:] = 0.0
        held["certificate"][:, start:stop] = row_certificate

    def finish() -> tuple[dict, dict]:
        certificate = held.get("certificate", _no_error(values))
        return (
            {pair: values[index] for index, pair in enumerate(pairs)},
            {pair: certificate[index] for index, pair in enumerate(pairs)},
        )

    work = _row_work(
        len(starts), block, finish, 8 * len(pairs) * chunk * channels * _FAMILY_SCRATCH
    )
    return cast("tuple[dict, dict] | None", _beside(family, work, section, links))


def _substitute_rows(
    family: DistributionalFamily,
    y: NDArray,
    links: tuple,
    likelihood_plan: FamilyLikelihoodPlan,
    source: str,
) -> _PackedRows:
    """Packed rows of an accepted substitute curvature, as a function of ``eta``.

    The same rows the coefficient solver assembled at its terminal state:
    the expected information through the inverse links, or each observed row
    block projected onto the semidefinite cone.
    """
    if source == "nearest_semidefinite":

        def projected(values: NDArray[np.float64]) -> NDArray[np.float64]:
            return nearest_semidefinite_curvature(
                _curvature_packed(family, y, values, links, likelihood_plan)
            )

        return projected
    fisher_family = cast(ExpectedInformationFamily, family)

    def information(values: NDArray[np.float64]) -> NDArray[np.float64]:
        natural = fisher_family.expected_information_natural(
            _theta_from_eta(values, links), likelihood_plan
        )
        return np.asarray(transform_natural_information(natural, values, links), dtype=np.float64)

    return information


@dataclass
class _RowPass:
    """One pass over a fit's rows: its third derivatives, contracted with the row leverages.

    With ``G_i`` the row leverage blocks (``leverages``) and ``w`` the packed weights:
    ``first_leverage[:, q]`` is ``P_q[i] = <D1_q[i], G_i>_w`` and ``certificate_leverage[:, q]``
    is ``<C1_q[i], |G_i|>_w``, None where every row's is zero. Along a coefficient direction
    ``d`` the curvature's log-determinant changes by ``sum_i sum_q (X_q d)[i] P_q[i]``, to
    within the same sum of ``|X_q d|`` and the certificate leverage.
    """

    layout: StackedLayout
    tables: BinnedRows | None
    eta: NDArray[np.float64]
    links: tuple
    matrices: tuple[PredictorMatrix, ...]
    slices: tuple[slice, ...]
    inverse: Matrix
    rows: _PackedRows
    # The rows are a substitute curvature, which no family derivative describes.
    substitute: bool
    authority: str
    evaluations: int
    first: list[NDArray[np.float64]]
    first_certificate: list[NDArray[np.float64]]
    stencils: list[_Stencil | None]
    # The family's row state at ``eta`` its first directions read (None without one).
    family_state: object | None
    # ``first`` as the planes of one C-ordered (K, n, c) array, where the family's row
    # blocks wrote them there (None otherwise).
    stacked_first: NDArray[np.float64] | None
    weights: NDArray[np.float64]
    leverages: NDArray[np.float64]
    first_leverage: NDArray[np.float64]
    certificate_leverage: NDArray[np.float64] | None

    def endpoint_rows(self) -> _EndpointRows:
        """What an endpoint derivative at this fit reads of the pass."""
        return _AxisRows(self.first_leverage, self.certificate_leverage)


@dataclass
class _GradientPass(_RowPass):
    """Everything one gradient pass computed, for a Hessian pass at the same fit.

    ``third_vector`` is ``sum_q X_q' P_q``, the row pass's first leverages in coefficients.
    """

    family: DistributionalFamily
    likelihood_plan: FamilyLikelihoodPlan
    fit: DenseSolverResult
    y: NDArray
    lambdas: dict[str, float]
    step: float
    source_matrices: tuple[object, ...]
    estimated: tuple[EFSComponentState, ...]
    rank_hessian: dict[tuple[str, str], float]
    penalty_hessian_error: NDArray[np.float64]
    width: int
    beta: NDArray[np.float64]
    lambda_values: NDArray[np.float64]
    penalty_beta: list[NDArray[np.float64]]
    quadratic: NDArray[np.float64]
    trace: NDArray[np.float64]
    beta_k: list[NDArray[np.float64]]
    coefficient_directions: NDArray[np.float64]
    third_vector: NDArray[np.float64]
    held_curvature: NDArray[np.float64]
    held_coupling: NDArray[np.float64]
    curved: CounterCurvature | None
    result: LamlDerivatives

    def matches(
        self,
        family: DistributionalFamily,
        layout: StackedLayout,
        likelihood_plan: FamilyLikelihoodPlan,
        fit: DenseSolverResult,
        lambdas: Mapping[str, float],
        step: float,
        dense_matrices: Sequence[PredictorMatrix],
    ) -> bool:
        return (
            self.family is family
            # ``held_scales`` sets which held columns were differentiated along (``estimated``).
            and self.layout.held_scales == layout.held_scales
            and self.likelihood_plan is likelihood_plan
            and self.fit is fit
            and self.lambdas == dict(lambdas)
            and self.step == step
            and len(self.source_matrices) == len(dense_matrices)
            and all(
                held is given
                for held, given in zip(self.source_matrices, dense_matrices, strict=True)
            )
        )


@dataclass(frozen=True, eq=False)
class LamlPassInputs:
    """A gradient pass's penalty geometry and covariance at one fit, formed once for its readers.

    The penalty log-determinant evaluation, the component states read from it and the fit's
    pseudo-inverse (read-only). Owner: the caller that formed it (:func:`laml_pass_inputs`),
    for that fit's evidence and derivative passes; it serves only the same layout and fit
    objects at equal lambdas without a coefficient face, and any other pass forms its own.
    """

    layout: StackedLayout
    fit: DenseSolverResult
    lambdas: dict[str, float]
    evaluation: _PenaltyLogdetEvaluation
    components: tuple[EFSComponentState, ...]
    inverse: Matrix

    def serves(
        self, layout: StackedLayout, fit: DenseSolverResult, lambdas: Mapping[str, float]
    ) -> bool:
        return (
            self.layout is layout
            and self.fit is fit
            and fit.coefficient_face is None
            and self.lambdas == dict(lambdas)
        )


def laml_pass_inputs(
    layout: StackedLayout, lambdas: Mapping[str, float], fit: DenseSolverResult
) -> LamlPassInputs | None:
    """:class:`LamlPassInputs` at ``fit``; None on a coefficient face or an uncertified penalty."""
    from superglm.reml.penalty_support import PenaltyNumericalError

    if fit.coefficient_face is not None:
        return None
    try:
        evaluation = _compute_penalty_logdet_evaluation(dict(lambdas), list(layout.penalties))
    except PenaltyNumericalError:
        return None
    inverse: Matrix = determinant_inverse(layout, fit)
    if isinstance(inverse, np.ndarray):
        inverse.setflags(write=False)
    return LamlPassInputs(
        layout,
        fit,
        dict(lambdas),
        evaluation,
        _component_states(layout, lambdas, evaluation=evaluation),
        inverse,
    )


class LamlDerivativeWorkspace:
    """Carries a gradient pass's stencils and leverage blocks to a Hessian pass at the same fit.

    Pass the same instance as ``reuse=`` to a gradient-only and then a Hessian
    call at the same fit, lambdas, step, matrices and ``held_scales``; anything else is
    recomputed. Held arrays are ``O(n K^2)``; ``clear`` releases them.
    """

    __slots__ = ("_pass",)

    def __init__(self) -> None:
        self._pass: _GradientPass | None = None

    def clear(self) -> None:
        self._pass = None

    def endpoint_rows(self, fit: DenseSolverResult) -> _EndpointRows | None:
        """The held pass's rows at ``fit``, for the endpoint derivatives of the face it is on.

        None where :func:`_endpoint_rows` would not form the same: another fit, or a pass
        that differenced its rows, which a family's failed directions also send it to.
        """
        held = self._pass
        if (
            held is None
            or held.fit is not fit
            or fit.coefficient_face is None
            or held.authority != ANALYTIC_DIRECTION_AUTHORITY
        ):
            return None
        return held.endpoint_rows()


@dataclass(frozen=True)
class _RowReading:
    """A fit's rows as first read: their leverages, and the family's own third derivatives."""

    layout: StackedLayout
    tables: BinnedRows | None
    eta: NDArray[np.float64]
    links: tuple
    matrices: tuple[PredictorMatrix, ...]
    slices: tuple[slice, ...]
    inverse: Matrix
    rows: _PackedRows
    substitute: bool
    leverages: NDArray[np.float64]
    # None where the family has none at these links and rows.
    analytic: _AnalyticFirst | None


def _read_rows(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    fit: DenseSolverResult,
    inverse: Matrix,
    curved: CounterCurvature | None,
    dense_matrices: Sequence[PredictorMatrix],
    tables: BinnedRows | None,
    differenced: tuple[type[Exception], ...] = _REFUSALS,
) -> _RowReading:
    """Return row derivatives of ``fit`` and packed leverages of ``inverse``, less ``curved`` adjustments.

    ``differenced`` lists family directional-derivative exceptions that trigger finite-difference fallback.
    """
    source = fit.terminal_curvature.actual_source
    substitute = source != "observed"
    eta = np.asarray(fit.eta, dtype=np.float64)
    n_observations, k_parameters = eta.shape
    if tables is None or tables.layout is not layout:
        tables = binned_rows(layout)
    matrices = _validated_matrices(layout, dense_matrices, n_observations, read=tables is None)
    if tables is not None:
        # Chunk by the fit's own row budget, as its bounded matrices and the
        # corrected-covariance replay do, so memory stays bounded and every caller
        # at this fit sums in the same order.
        chunk_size = min(_ROW_CHUNK, fit.resolved_chunk_size or _ROW_CHUNK)
        matrices = tuple(
            _TableRows(
                tables, q, state.coefficient_slice.stop - state.coefficient_slice.start, chunk_size
            )
            for q, state in enumerate(layout.predictors)
        )
    slices = tuple(state.coefficient_slice for state in layout.predictors)
    links = tuple(state.link for state in layout.predictors)

    def observed_rows(values: NDArray[np.float64]) -> NDArray[np.float64]:
        return _curvature_packed(family, y, values, links, likelihood_plan)

    curvature_rows = (
        _substitute_rows(family, y, links, likelihood_plan, source) if substitute else observed_rows
    )

    # The leverages read nothing of the family's derivatives, so the family's evaluation
    # runs beside the leverage gathers' jobs.
    section = None if tables is None else tables.leverage_jobs(inverse, slices)
    jobs, leverages = ([], None) if section is None else section
    beside = _Section(jobs, 1 << 12, LEVERAGE_KERNELS)
    # A family's analytic directions differentiate its observed curvature only.
    analytic_first = cast(
        "_AnalyticFirst | None",
        _beside(family, None, beside)
        if substitute
        else _analytic_first_derivative(
            family,
            y,
            eta,
            links,
            likelihood_plan,
            n_observations,
            k_parameters,
            section=beside,
            differenced=differenced,
        ),
    )
    if leverages is None:
        leverages = _leverage_blocks(matrices, slices, np.asarray(inverse))
    if curved is not None:
        _take_curved(leverages, matrices, slices, curved)
    return _RowReading(
        layout=layout,
        tables=tables,
        eta=eta,
        links=links,
        matrices=matrices,
        slices=slices,
        inverse=inverse,
        rows=curvature_rows,
        substitute=substitute,
        leverages=leverages,
        analytic=analytic_first,
    )


def _row_pass(reading: _RowReading, step: float) -> _RowPass:
    """``reading``'s third derivatives, differenced where the family has none, contracted."""
    analytic_first, eta = reading.analytic, reading.eta
    k_parameters = eta.shape[1]
    try:
        first, first_certificate, stencils, evaluations = _first_derivatives(
            reading.rows, eta, step, analytic_first=analytic_first
        )
    except (ValueError, FloatingPointError, OverflowError) as exc:
        raise LamlDerivativeError("the row curvature could not be differentiated") from exc
    authority = (
        ANALYTIC_DIRECTION_AUTHORITY if analytic_first is not None else FINITE_DIFFERENCE_AUTHORITY
    )

    weights = _packed_weights(k_parameters)
    # A certificate that is zero on every row (a closed form's) contracts to exact zeros
    # wherever the leverages are finite, and the callers refuse non-finite ones.
    first_certified = any(_nonzero(certificate) for certificate in first_certificate)
    first_leverage, certificate_leverage = _row_contractions(
        reading.leverages,
        weights,
        first,
        first_certificate if first_certified else None,
    )
    return _RowPass(
        layout=reading.layout,
        tables=reading.tables,
        eta=eta,
        links=reading.links,
        matrices=reading.matrices,
        slices=reading.slices,
        inverse=reading.inverse,
        rows=reading.rows,
        substitute=reading.substitute,
        authority=authority,
        evaluations=evaluations,
        first=first,
        first_certificate=first_certificate,
        stencils=stencils,
        family_state=None if analytic_first is None else analytic_first.state,
        stacked_first=None if analytic_first is None else analytic_first.stacked,
        weights=weights,
        leverages=reading.leverages,
        first_leverage=first_leverage,
        certificate_leverage=certificate_leverage,
    )


def _fit_rows(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    fit: DenseSolverResult,
    tables: BinnedRows | None = None,
) -> _RowReading:
    """Read row derivatives of ``fit`` outside a search using its determinant inverse in bounded chunks."""
    chunk = min(_ROW_CHUNK, fit.resolved_chunk_size or _ROW_CHUNK)
    inverse = determinant_inverse(layout, fit)
    return _read_rows(
        family,
        layout,
        y,
        likelihood_plan,
        fit=fit,
        inverse=inverse,
        curved=counter_curvature(layout, fit, inverse),
        dense_matrices=bounded_predictor_matrices(layout, chunk_size=chunk),
        tables=tables,
        differenced=(UnsupportedLikelihoodContractError,),
    )


def _endpoint_rows(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    fit: DenseSolverResult,
    tables: BinnedRows | None = None,
) -> _EndpointRows:
    """The rows every endpoint derivative at the face fit ``fit`` reads, from one pass over them.

    A family without its own derivative along every predictor, at these links and rows,
    takes each component's direction instead: that direction may leave alone the predictor
    of a row the family refuses to move. Any error refuses the endpoint.
    """
    try:
        reading = _fit_rows(family, layout, y, likelihood_plan, fit, tables)
        if reading.analytic is not None:
            return _row_pass(reading, DEFAULT_STEP).endpoint_rows()
        weighted = reading.leverages * _packed_weights(reading.eta.shape[1])
        return _DirectionRows(family, y, reading.eta, reading.links, likelihood_plan, weighted)
    except _REFUSALS as exc:
        raise EndpointLaplaceError(
            "family could not evaluate the endpoint curvature direction"
        ) from exc


def determinant_shares(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    fit: DenseSolverResult,
) -> NDArray[np.float64]:
    """Return each row's contribution to the link-scale gradient of ``0.5 * log|H_bb|``.

    Subtracting this share from a row's raw log-likelihood score on a held
    parameter yields its LAML criterion score (for a single Gaussian ``scale``,
    the share is minus the row's leverage in the mean). The second term adds
    each row's observed curvature times the shift that the determinant induces
    in the integrated coefficients, which vanishes for a Gaussian model.
    """
    rows_pass = _row_pass(_fit_rows(family, layout, y, likelihood_plan, fit), DEFAULT_STEP)
    shares, curvature = 0.5 * rows_pass.first_leverage, rows_pass.rows(rows_pass.eta)
    pull = [plan.score(shares[:, q]) for q, plan in enumerate(_grouped_predictor_plans(layout))]
    follows = -(rows_pass.inverse @ np.concatenate(pull))
    moved = [
        predictor_values(state, follows[state.coefficient_slice]) for state in layout.predictors
    ]
    for at, pair in enumerate(packed_pairs(len(moved))):
        for q, other in {pair, pair[::-1]}:
            shares[:, q] += curvature[:, at] * moved[other]
    return shares


def _noise_in_level(
    family: DistributionalFamily,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    rows_pass: _RowPass,
    directions: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the mean-zero score-noise part of ``directions`` in the level predictor.

    Because a power of the scale divides the level's information, cross-curvature
    with a scale carries that power times the level's score (zero in expectation).
    The remainder is the deterministic coupling: zero when level and scale are
    orthogonal (Cox and Reid 1987) on complete rows, nonzero when the mean depends
    on the scale or rows are truncated or censored.
    """
    layout, first = rows_pass.layout, rows_pass.slices[0]
    moves = directions * layout.of_scale
    noise = np.zeros_like(moves)
    if getattr(family, "orthogonal_scale", False) and plan_observation(likelihood_plan).is_complete:
        noise[first] = moves[first]
        return noise
    eta, links = rows_pass.eta, rows_pass.links
    theta = _theta_from_eta(eta, links)
    natural = family.evaluate_natural(y, theta, likelihood_plan, derivative_order=2)
    score = transform_natural_derivatives(natural, eta, links, theta=theta).score_eta[:, 0]
    plans = _grouped_predictor_plans(layout)
    for q, parameter in enumerate(family.parameters[1:], start=1):
        if power := SCALE_POWERS.get(parameter.role):
            weights = power * score * links[q].deriv_inverse(eta[:, q]) / theta[:, q]
            noise[first] += plans[0].cross_moment(plans[q], weights) @ moves[rows_pass.slices[q]]
    noise[first] = -(rows_pass.inverse @ noise)[first]
    return noise


def _gradient_pass(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    lambdas: Mapping[str, float],
    fit: DenseSolverResult,
    dense_matrices: Sequence[PredictorMatrix],
    step: float,
    tables: BinnedRows | None = None,
    inputs: LamlPassInputs | None = None,
) -> _GradientPass:
    from superglm.reml.penalty_support import PenaltyNumericalError

    face = fit.coefficient_face
    if inputs is not None and not inputs.serves(layout, fit, lambdas):
        inputs = None
    try:
        penalty_evaluation = (
            inputs.evaluation
            if inputs is not None
            else _compute_penalty_logdet_evaluation(dict(lambdas), list(layout.penalties))
            if face is None
            else _projected_finite_penalty_evaluation(layout=layout, lambdas=lambdas, face=face)
        )
    except PenaltyNumericalError as exc:
        raise LamlDerivativeError("finite penalty geometry could not be certified") from exc
    except EndpointLaplaceError as exc:
        if not isinstance(exc.__cause__, PenaltyNumericalError):
            raise
        raise LamlDerivativeError(
            "finite penalty geometry could not be certified on the face"
        ) from exc
    components = (
        inputs.components
        if inputs is not None
        else _component_states(layout, lambdas, evaluation=penalty_evaluation)
        if face is None
        else projected_component_states(
            layout=layout, lambdas=lambdas, face=face, evaluation=penalty_evaluation
        )
    )
    names = _estimated_names(components)
    if not names and not layout.held:
        raise LamlDerivativeError("no estimated smoothing component to differentiate")
    free = len(names)
    estimated = tuple(component for component in components if component.name in set(names))
    # Append non-scale held coefficients as unpenalised directions alongside estimated smoothing
    # components; held scales use averaged second derivatives (see ``smoothing.held``).
    estimated += tuple(
        EFSComponentState(
            f"held:{at}", slice(at, at + 1), np.zeros((1, 1)), 0.0, 0.0, LambdaPolicy.fixed(0.0)
        )
        for at in layout.held
        if at not in layout.held_scales
    )
    rank_hessian = _rank_hessian(layout, lambdas, face, evaluation=penalty_evaluation)
    penalty_hessian_error = np.array(
        [
            [
                penalty_evaluation.hessian_error.get((left.name, right.name), 0.0)
                for right in estimated
            ]
            for left in estimated
        ]
    )

    width = layout.n_coefficients
    beta = np.asarray(fit.coefficients, dtype=np.float64)
    if beta.shape != (width,):
        raise ValueError("fit coefficients do not match the layout width")
    inverse: Matrix = inputs.inverse if inputs is not None else determinant_inverse(layout, fit)
    curved = of_a_search(layout, fit, inverse)
    reading = _read_rows(
        family,
        layout,
        y,
        likelihood_plan,
        fit=fit,
        inverse=inverse,
        curved=curved,
        dense_matrices=dense_matrices,
        tables=tables,
    )
    rows_pass = _row_pass(reading, step)

    count = len(estimated)
    lambda_values = np.array([component.lambda_value for component in estimated])
    ranks = np.array([component.rank for component in estimated])
    penalty_beta = [_penalty_apply(component, beta) for component in estimated]
    quadratic = np.array(
        [
            lambda_values[k]
            * float(
                beta[component.coefficient_slice] @ penalty_beta[k][component.coefficient_slice]
            )
            for k, component in enumerate(estimated)
        ]
    )
    inverse_traces, product_traces = _penalty_traces(inverse, estimated)
    if curved is not None:
        inverse_traces = [
            own + curved.trace_gain(component)
            for own, component in zip(inverse_traces, estimated, strict=True)
        ]
    trace = np.array([lambda_values[k] * inverse_traces[k] for k in range(count)])
    beta_k = [-(inverse @ (lambda_values[k] * penalty_beta[k])) for k in range(free)]
    held_directions, held_score, held_curvature = held_response(layout, fit, inverse)
    beta_k += list(held_directions.T[~layout.of_scale])
    coefficient_directions = np.column_stack([np.zeros((width, 0)), *beta_k])
    # The third-derivative term of g_k is beta_k . v with v = sum_q X_q' P_q, P_q the
    # first leverage; its certificate is sum_q sum_i |eta_k[i, q]| N_q[i], N_q the
    # certificate leverage <C1_q, |G|>_w.
    matrices, slices, tables = rows_pass.matrices, rows_pass.slices, rows_pass.tables
    first_leverage, certificate_leverage = (
        rows_pass.first_leverage,
        rows_pass.certificate_leverage,
    )
    n_observations, k_parameters = first_leverage.shape
    third_vector = np.zeros(width, dtype=np.float64)
    gradient_certificate = np.zeros(count, dtype=np.float64)
    chunk = matrix_row_chunk(matrices, _ROW_CHUNK)
    if tables is None:
        for start in range(0, n_observations, chunk):
            rows = slice(start, min(start + chunk, n_observations))
            for q in range(k_parameters):
                matrix = matrices[q][rows]
                third_vector[slices[q]] += matrix.T @ first_leverage[rows, q]
                if certificate_leverage is not None:
                    directions = matrix @ coefficient_directions[slices[q]]
                    gradient_certificate += np.abs(directions).T @ certificate_leverage[rows, q]
    else:
        if not np.all(np.isfinite(first_leverage)):
            raise LamlDerivativeError("a row contraction of the third derivative is not finite")
        for q, plan in enumerate(_grouped_predictor_plans(layout)):
            third_vector[slices[q]] = plan.score(first_leverage[:, q])
        gradient_certificate = _absolute_contraction(
            tables, coefficient_directions, certificate_leverage, slices, chunk
        )
    fs_gradient = 0.5 * quadratic + 0.5 * trace - 0.5 * ranks
    # g_k = dF/drho_k + (S beta - grad l + v/2)' beta_k. The fit's penalised score
    # grad l - S beta (``terminal_score``) is zero only at the exact mode; keeping it
    # cancels the quadratic form's first-order change with beta, so a fit within the
    # inner tolerance leaves an error of second order there (Ablin, Peyré and Moreau
    # 2020; Ye et al. 2024, Prop. 3). ``beta_k`` lies in the fitted subspace (the
    # face's, the retained rank's), so only the score the fit retains enters. Like the
    # other closed-form terms it adds nothing to the certificate, which bounds the
    # finite-difference and penalty-geometry errors.
    score_term = -(fit.terminal_score @ coefficient_directions)
    gradient = fs_gradient + 0.5 * (third_vector @ coefficient_directions) + score_term
    held_gradient = 0.5 * (third_vector @ held_directions) - held_score
    gradient_certificate *= 0.5
    gradient_certificate += 0.5 * np.asarray(
        [penalty_evaluation.gradient_error.get(component.name, 0.0) for component in estimated]
    )
    # Every term of h_kl that needs no third or fourth likelihood derivative:
    #   1/2 delta_kl lambda_k (beta'S_k beta + tr(H^-1 S_k)) + lambda_k beta'S_k beta_l
    #   - 1/2 lambda_k lambda_l tr(H^-1 S_l H^-1 S_k) - 1/2 d^2 log|S|_+ / d rho_k d rho_l
    penalty_hessian = np.empty((count, count))
    for k, component_k in enumerate(estimated):
        for ell, component_l in enumerate(estimated):
            same = k == ell
            penalty_hessian[k, ell] = (
                (0.5 * quadratic[k] if same else 0.0)
                + lambda_values[k] * float(penalty_beta[k] @ beta_k[ell])
                + (0.5 * trace[k] if same else 0.0)
                - 0.5 * lambda_values[k] * lambda_values[ell] * product_traces[k][ell]
                - 0.5 * rank_hessian.get((component_k.name, component_l.name), 0.0)
            )
    penalty_hessian = 0.5 * (penalty_hessian + penalty_hessian.T)
    held, held_coupling = None, np.zeros((free, len(layout.held)))
    # Non-scale held columns: half the penalty pull (matching average information under score noise).
    held_coupling[:, ~layout.of_scale] = penalty_hessian[:free, free:]
    if layout.held_scales:
        noise = _noise_in_level(family, y, likelihood_plan, rows_pass, held_directions)
        taken = noise.T @ (fit.terminal_data_curvature @ noise + fit.penalty @ noise)
        held_curvature = held_curvature + 0.25 * (taken + taken.T)
        held_curvature += bent_link(layout, held_directions, 0.5 * first_leverage, rows_pass.eta)
        pulled = held_directions - 0.5 * noise
        for k in range(free):
            held_coupling[k] += layout.of_scale * (lambda_values[k] * penalty_beta[k] @ pulled)
    if layout.held:
        follows = coefficient_directions[:, :free]
        held = held_step(
            layout, held_directions, held_gradient, held_curvature, held_coupling, follows
        )

    rank = kept(fit, "terminal_rank")
    provenance: tuple[object, ...] = (
        rank.method,
        int(rank.rank),
        fit.terminal_curvature.actual_source,
        () if face is None else tuple(face.component_names),
    )
    result = LamlDerivatives(
        names=names,
        gradient=gradient[:free],
        hessian=None,
        gradient_certificate=gradient_certificate[:free],
        hessian_certificate=None,
        fs_gradient=fs_gradient[:free],
        penalty_hessian=penalty_hessian[:free, :free],
        third_derivative_authority=rows_pass.authority,
        evaluations=rows_pass.evaluations,
        provenance=provenance,
        held=held,
        counter=0.0 if curved is None else 1.0 - 1.0 / float(curved.shares[-1]),
    )
    return _GradientPass(
        **vars(rows_pass),
        family=family,
        likelihood_plan=likelihood_plan,
        fit=fit,
        y=y,
        lambdas=dict(lambdas),
        step=step,
        source_matrices=tuple(dense_matrices),
        estimated=estimated,
        rank_hessian=rank_hessian,
        penalty_hessian_error=penalty_hessian_error,
        width=width,
        beta=beta,
        lambda_values=lambda_values,
        penalty_beta=penalty_beta,
        quadratic=quadratic,
        trace=trace,
        beta_k=beta_k,
        coefficient_directions=coefficient_directions,
        third_vector=third_vector,
        held_curvature=held_curvature,
        held_coupling=held_coupling,
        curved=curved,
        result=result,
    )


def _product_traces(left: NDArray[np.float64], right: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``(len(left), len(right))`` pairwise traces ``tr(left[i] @ right[j])`` in bounded row slabs."""
    width = left.shape[1]
    traces = np.zeros((len(left), len(right)), dtype=np.float64)
    step = max(1, _PRODUCT_BYTES // (8 * width * max(len(left), len(right))))
    for start in range(0, width, step):
        rows = slice(start, start + step)
        turned = np.transpose(left[:, :, rows], (0, 2, 1)).reshape(len(left), -1)
        traces += turned @ right[:, rows].reshape(len(right), -1).T
    return traces


def _hessian_pass(gradient_pass: _GradientPass, *, reused: bool) -> LamlDerivatives:
    """Compute the LAML Hessian on top of a gradient pass; ``reused`` flags cached stencils.

    Fourth derivatives come from the family's analytic second curvature direction when
    available, else from second differences. The certificate bounds error in the ``H``
    metric so row leverage survives (derivation below); every quantity is one row pass
    or ``O(m P^3)``. Holds one ``(m, P, P)`` direction stack when it fits within a quarter
    of ``max_memory``; otherwise streams directions in runs and recomputes later blocks
    beside each run, trading extra arithmetic for bounded memory.
    """
    p = gradient_pass
    count, width = len(p.estimated), p.width
    levels = levels_of(p.inverse) if p.tables is not None else ()
    room = resolve_max_memory() // 4 // (8 * width * width)
    # Split the memory allowance 4:1 between the held run and the secondary block paired beside it.
    run = count if levels or count <= room else max(1, 4 * room // 5)

    def family_second(section: _Section = _NO_SECTION):
        if p.substitute:
            return _beside(p.family, None, section)
        return _analytic_second_derivatives(
            p.family,
            p.y,
            p.eta,
            p.links,
            p.likelihood_plan,
            step=p.step,
            state=p.family_state,
            section=section,
        )

    # The family's fourth derivatives and the binned cross-products read nothing of
    # each other, so the family's evaluation runs beside the cross-products' jobs.
    kept = None
    if p.tables is None:
        analytic_second = family_second()
    else:
        crosses, kept, analytic_second = _binned_crosses(
            p.layout,
            p.tables,
            p.first,
            p.coefficient_directions[:, :run],
            p.slices,
            family_second,
            p.stacked_first,
            levels,
        )
        kept = kept if run == count else None
    if analytic_second is not None:
        second, second_certificate = analytic_second
        evaluations = 0
    else:
        try:
            second, second_certificate, evaluations = _second_derivatives(
                p.rows, p.eta, p.step, p.stencils
            )
        except (ValueError, FloatingPointError, OverflowError) as exc:
            raise LamlDerivativeError("the row curvature could not be differentiated") from exc
    if not reused:
        evaluations += p.result.evaluations
    n_observations, k_parameters = p.eta.shape
    estimated = p.estimated
    matrices, slices, beta = p.matrices, p.slices, p.beta
    # Each direction's matrix is an arrow, or else the inverse is multiplied out in full.
    by_blocks = p.tables is not None and isinstance(crosses, list)
    inverse = p.inverse if by_blocks else np.asarray(p.inverse)
    lambda_values, penalty_beta, quadratic, trace = (
        p.lambda_values,
        p.penalty_beta,
        p.quadratic,
        p.trace,
    )
    beta_k, first = p.beta_k, p.first
    third_vector, certificate_leverage = p.third_vector, p.certificate_leverage
    channels = p.leverages.shape[1]

    # Predictor directions and derivative row weights depend on the number of smoothing
    # components. The dense route keeps both to a bounded row chunk; the binned route reads
    # the directions its cross-products kept, whose direction sets bound them.
    hessian_error_norm = np.zeros(count, dtype=np.float64)
    fourth_trace = np.zeros((count, count), dtype=np.float64)
    fourth_certificate = np.zeros((count, count), dtype=np.float64)
    chunk = matrix_row_chunk(matrices, _ROW_CHUNK)
    starts = list(range(0, n_observations, chunk))
    second_rows, error_rows, norm_rows, drift_base = _second_contractions(
        p, second, second_certificate
    )

    def chunk_terms(rows: slice, directions: NDArray[np.float64], base: int = 0) -> list:
        """One row chunk's addends of the three sums above; ``directions``' row 0 is ``base``."""

        def form(weights: NDArray[np.float64], absolute: bool) -> NDArray[np.float64]:
            out = np.zeros((count, count), dtype=np.float64)
            _add_direction_forms(rows.start, rows.stop, directions, base, weights, absolute, out)
            return out

        terms = [form(second_rows, False), None if error_rows is None else form(error_rows, True)]
        if norm_rows is not None:
            local = np.abs(directions[:, rows.start - base : rows.stop - base])
            terms += [np.dot(local[q].T, norm_rows[q, rows]) for q in range(k_parameters)]
        return terms

    def add(terms: list) -> None:
        nonlocal hessian_error_norm, fourth_trace, fourth_certificate
        trace_part, error_part, *norm_parts = terms
        fourth_trace += trace_part
        if error_part is not None:
            fourth_certificate += error_part
        for part in norm_parts:
            hessian_error_norm += part

    def formed(low: int, high: int) -> NDArray[np.float64]:
        """Form ``X' V_k X`` for directions ``[low, high)``.

        On the first dense run (``low == 0``), also accumulates the three fourth-derivative sums.
        """
        if p.tables is not None:
            some = p.coefficient_directions[:, low:high]
            result = _binned_crosses(p.layout, p.tables, first, some, slices, None, p.stacked_first)
            return cast(NDArray, result[0])
        result = np.zeros((high - low, width, width), dtype=np.float64)
        widest = max(block.stop - block.start for block in slices)
        step = max(1, _PRODUCT_BYTES // (8 * max(chunk, width) * widest))
        for start in starts:
            rows = slice(start, min(start + chunk, n_observations))
            local = tuple(matrix[rows] for matrix in matrices)
            directions = [
                local[q] @ p.coefficient_directions[slices[q], low : high if low else count]
                for q in range(k_parameters)
            ]
            packed = np.zeros((rows.stop - rows.start, high - low, channels), dtype=np.float64)
            for q in range(k_parameters):
                packed += directions[q][:, : high - low, None] * first[q][rows, None, :]
            for at in range(0, high - low, step):
                some = slice(at, at + step)
                result[some] += _cross_all(local, slices, packed[:, some], width)
            if low == 0:
                add(chunk_terms(rows, np.stack(directions), start))
        return result

    if p.tables is None:
        crosses = formed(0, run)
    else:
        row_products = [
            p.tables.row_products(q, p.coefficient_directions[slices[q]])
            for q in range(k_parameters)
            if kept is None
        ]

        # Each chunk is a task on the fit's crew; its addends join the sums in chunk order,
        # as the serial loop adds them, so the bits do not depend on the workers.
        def chunk_task(start: int) -> list[NDArray]:
            rows = slice(start, min(start + chunk, n_observations))
            if kept is None:
                return chunk_terms(
                    rows, np.stack([products(rows) for products in row_products]), start
                )
            return chunk_terms(rows, kept)

        # The crew holds a window's addends until the reduction reaches them, so windows of
        # chunks keep what is held within _HELD_ADDEND_BYTES however many chunks there are.
        scratch = 8 * chunk * 4 * k_parameters * count
        held = 8 * (2 * count * count + k_parameters * count + 16)
        window = max(2 * section_threads(), _HELD_ADDEND_BYTES // held)
        for group in itertools.batched(starts, window):
            for terms in pooled_for(chunk_task, list(group), scratch):
                add(terms)

    # Certificate in the H metric (Y_i = X_i H^-1/2, ||Y_i||_F^2 = tr G_i):
    # e_k = sum_i tr(G_i) <C_k[i], w> >= ||H^-1/2 delta H_k H^-1/2||_2, and
    # |tr(H^-1 H_l H^-1 delta H_k)| <= ||H^-1/2 H_l H^-1/2||_2 e_k. Both bounds below
    # scale e, so where e is zero (a closed form's rows) neither norm is formed.
    measured = bool(np.any(hessian_error_norm))
    if measured and not by_blocks:
        values, vectors = np.linalg.eigh(inverse)
        root = (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.T

    # Store H_k @ beta_j (j <= k) and each direction's H-metric norm when H_k is first formed.
    images: dict[int, NDArray[np.float64]] = {}
    turned = np.zeros((width, 0)) if p.curved is None else p.curved.bent
    turns: dict[int, NDArray[np.float64]] = {}
    relative_norm = np.zeros(count, dtype=np.float64)

    def solved(block: NDArray[np.float64], low: int) -> NDArray[np.float64]:
        """Overwrite ``block`` in place with ``H^-1 H_k`` for ``k`` in ``[low, low + len(block))``.

        Adds ``lambda_k S_k`` to each ``X' V_k X`` (``V_k[i] = sum_q eta_k[i, q] D1_q[i]``),
        records ``images[k]`` and ``relative_norm[k]`` on first visit, and dispatches one task per direction.
        """

        def direction(k: int) -> None:
            hessian, own = block[k - low], estimated[k].coefficient_slice
            hessian[own, own] += lambda_values[k] * estimated[k].penalty
            if k not in images:
                images[k] = np.column_stack([np.dot(hessian, v) for v in beta_k[: k + 1]])
                turns[k] = np.dot(hessian, turned)
                if measured:
                    spectrum = np.linalg.eigvalsh(np.dot(np.dot(root, hessian), root))
                    relative_norm[k] = np.max(np.abs(spectrum), initial=0.0)
            hessian[:] = np.dot(inverse, hessian)

        directions = list(range(low, low + len(block)))
        pooled_for(direction, directions, 8 * 5 * width * width, long_items=True)
        return block

    if by_blocks:
        hessians = [
            _with_penalty(cross, component)
            for cross, component in zip(crosses, estimated, strict=True)
        ]
        product_trace = inverse.product_traces(hessians)
        for k, hessian in enumerate(hessians):
            images[k] = np.column_stack([hessian @ vector for vector in beta_k[: k + 1]])
            turns[k] = hessian @ turned
            relative_norm[k] = inverse.relative_norm(hessian) if measured else 0.0
    else:
        product_trace = np.zeros((count, count), dtype=np.float64)
        step = max(1, run // 4)
        for start in range(0, count, run):
            stop = min(start + run, count)
            held = solved(formed(start, stop) if start else cast(NDArray, crosses), start)
            crosses = None
            product_trace[start:stop, start:stop] = _product_traces(held, held)
            for low in range(stop, count, step):
                high = min(low + step, count)
                beside = _product_traces(solved(formed(low, high), low), held)
                product_trace[low:high, start:stop] = beside
            del held
    if p.curved is not None:
        product_trace -= 2.0 * p.curved.hessian_gain(
            p.inverse, [turns[k] for k in range(count)], estimated
        )
    # eta_kl drift through H_l's error: ||X_i delta beta_kl|| <= sqrt(tr G_i) e_l
    # ||H^1/2 beta_k||, with ||H^1/2 beta_k||^2 = -lambda_k (S_k beta) . beta_k; the rows'
    # share of it, sum_i sqrt(tr G_i) <|G_i w|, ||D1[i]||>, is ``drift_base``.
    if not measured:
        drift_base = 0.0
    direction_h_norm = np.sqrt(
        np.maximum(
            [-lambda_values[k] * float(penalty_beta[k] @ beta_k[k]) for k in range(count)], 0.0
        )
    )

    # Fourth-derivative contractions for every pair at once: sum_i <V_kl[i], G_i>_w
    # = beta_kl . v (v = sum_q X_q' P_q) + sum_qr eta_k Q_qr eta_l, with
    # Q_qr[i] = <D2_qr[i], G_i>_w; the certificate splits the same way in |.|.

    # beta_kl for k <= ell (symmetric in the pair: one solve each, mirrored), then
    # the exact contraction of |eta_kl| against C1 in row chunks.
    pairs = [(k, ell) for k in range(count) for ell in range(k, count)]
    right_hand_sides = np.empty((width, len(pairs)), dtype=np.float64)
    for index, (k, ell) in enumerate(pairs):
        component = estimated[k]
        right_hand_side = images[ell][:, k] + lambda_values[k] * _penalty_apply(
            component, beta_k[ell]
        )
        if k == ell:
            right_hand_side = right_hand_side + lambda_values[k] * penalty_beta[k]
        right_hand_sides[:, index] = right_hand_side
    pair_directions = -(inverse @ right_hand_sides)
    third_values = third_vector @ pair_directions
    if p.tables is not None:
        third_certificate = _absolute_contraction(
            p.tables, pair_directions, certificate_leverage, slices, chunk
        )
    else:
        third_certificate = np.zeros(len(pairs), dtype=np.float64)
    if p.tables is None and certificate_leverage is not None:
        for start in starts:
            rows = slice(start, min(start + chunk, n_observations))
            for q in range(k_parameters):
                third_certificate += (
                    np.abs(matrices[q][rows] @ pair_directions[slices[q]]).T
                    @ certificate_leverage[rows, q]
                )
    hessian = np.empty((count, count))
    hessian_certificate = np.empty((count, count))
    for index, (k, ell) in enumerate(pairs):
        component = estimated[k]
        block = component.coefficient_slice
        same = k == ell
        value = (
            (0.5 * quadratic[k] if same else 0.0)
            + lambda_values[k] * float(beta[block] @ component.apply(beta_k[ell][block]))
            + 0.5
            * ((trace[k] if same else 0.0) + float(third_values[index]) + fourth_trace[k, ell])
            - 0.5 * product_trace[ell, k]
            - 0.5 * p.rank_hessian.get((component.name, estimated[ell].name), 0.0)
        )
        # eta_kl inherits H_l's finite-difference error through beta_kl.
        drift = hessian_error_norm[ell] * direction_h_norm[k] * drift_base
        certificate = 0.5 * (
            float(third_certificate[index]) + fourth_certificate[k, ell] + drift
        ) + 0.5 * (
            relative_norm[ell] * hessian_error_norm[k] + relative_norm[k] * hessian_error_norm[ell]
        )
        hessian[k, ell] = hessian[ell, k] = value
        certificate += 0.5 * p.penalty_hessian_error[k, ell]
        hessian_certificate[k, ell] = hessian_certificate[ell, k] = certificate
    base = p.result
    held, free, response = base.held, len(base.names), None
    if held is not None:
        exact = np.flatnonzero(~p.layout.of_scale)
        curvature, coupling = p.held_curvature.copy(), p.held_coupling.copy()
        curvature[np.ix_(exact, exact)] += hessian[free:, free:]
        coupling[:, exact] = hessian[:free, free:]
        direct = held.directions, held.gradient
        held = held_step(p.layout, *direct, curvature, coupling, held.follows)
        response = p.coefficient_directions[:, :free] + held.directions @ held.response
        profiled = hessian[:free, :free] - held.reduction
        hessian = 0.5 * (profiled + profiled.T)
        hessian_certificate = hessian_certificate[:free, :free]
    return LamlDerivatives(
        names=base.names,
        gradient=base.gradient,
        hessian=hessian,
        gradient_certificate=base.gradient_certificate,
        hessian_certificate=hessian_certificate,
        fs_gradient=base.fs_gradient,
        penalty_hessian=base.penalty_hessian,
        third_derivative_authority=base.third_derivative_authority,
        evaluations=evaluations,
        provenance=base.provenance,
        held=held,
        response=response,
        counter=base.counter,
    )


def laml_derivatives(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    lambdas: Mapping[str, float],
    fit: DenseSolverResult,
    dense_matrices: Sequence[PredictorMatrix],
    step: float = DEFAULT_STEP,
    want_hessian: bool = True,
    reuse: LamlDerivativeWorkspace | None = None,
    curvature: LamlCurvature = "observed",
    tables: BinnedRows | None = None,
    inputs: LamlPassInputs | None = None,
) -> LamlDerivatives:
    """Exact gradient (and Hessian) of the negative LAML in log lambda at ``fit``.

    ``fit`` must be the converged penalised-likelihood fit at ``lambdas`` whose
    published curvature defines ``joint_laplace_objective``; ``dense_matrices``
    are the layout's dense predictor matrices or bounded grouped row adapters.
    With a ``reuse`` workspace, a gradient-only call stores its stencils and
    leverage blocks there and a later Hessian call at the same fit adds only
    the centre and mixed-pair evaluations. Row-sized work is chunked.

    ``curvature="observed"`` refuses a fit whose terminal curvature fell back;
    ``curvature="terminal"`` differentiates the accepted substitute (see the
    module docstring). ``tables`` is a reader of ``layout``'s bins the caller keeps
    across passes (``binned_rows``); without one the pass builds its own. ``inputs``
    (:func:`laml_pass_inputs`) is this fit's penalty geometry and inverse, already formed.
    """
    if not isinstance(fit, DenseSolverResult):
        raise TypeError("fit must be a DenseSolverResult")
    if not fit.converged:
        raise LamlDerivativeError("derivatives require a converged coefficient fit")
    if fit.eta is None:
        raise LamlDerivativeError("derivatives require retained predictor rows")
    if isinstance(step, bool) or not isinstance(step, int | float) or not math.isfinite(step):
        raise ValueError("step must be a finite positive float")
    if step <= 0.0:
        raise ValueError("step must be a finite positive float")
    if not isinstance(want_hessian, bool):
        raise TypeError("want_hessian must be bool")
    if reuse is not None and not isinstance(reuse, LamlDerivativeWorkspace):
        raise TypeError("reuse must be a LamlDerivativeWorkspace")
    source = fit.terminal_curvature.actual_source
    if source != "observed" and not (curvature == "terminal" and source in _SUBSTITUTE_SOURCES):
        raise LamlDerivativeError(
            "derivatives require observed terminal curvature; the fit published "
            f"{source!r}, so its observed Hessian was materially indefinite"
        )
    gradient_pass: _GradientPass | None = None
    if reuse is not None and reuse._pass is not None:
        held = reuse._pass
        if held.matches(family, layout, likelihood_plan, fit, lambdas, float(step), dense_matrices):
            gradient_pass = held
    reused = gradient_pass is not None
    if gradient_pass is None:
        gradient_pass = _gradient_pass(
            family,
            layout,
            y,
            likelihood_plan,
            lambdas=lambdas,
            fit=fit,
            dense_matrices=dense_matrices,
            step=float(step),
            tables=tables,
            inputs=inputs,
        )
        if reuse is not None and not want_hessian:
            reuse._pass = gradient_pass
    if not want_hessian:
        return gradient_pass.result
    return _hessian_pass(gradient_pass, reused=reused)


__all__ = [
    "LamlDerivativeError",
    "LamlDerivativeWorkspace",
    "LamlDerivatives",
    "LamlPassInputs",
    "laml_derivatives",
    "laml_pass_inputs",
]
