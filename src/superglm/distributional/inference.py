"""Joint covariance and solve-based EDF attribution for distributional fits."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from superglm.distributional._common import frozen_float_mapping, readonly_finite
from superglm.distributional.layout import StackedLayout
from superglm.distributional.results.solver import DenseSolverResult
from superglm.distributional.smoothing.counter_curvature import counter_curvature
from superglm.distributional.telemetry import AcceptedCurvatureKind, CurvatureTelemetry
from superglm.solvers._structured.arrow import (
    ArrowInverse,
    ArrowProduct,
    Matrix,
    by_blocks,
    in_full,
    is_finite,
    kept,
    reads_in_full,
    turned,
    with_block,
)


def _owned(matrix: Matrix, *, name: str) -> Matrix:
    """A read-only copy of an array; an arrow's blocks are theirs already."""
    if isinstance(matrix, ArrowInverse | ArrowProduct):
        return matrix
    return readonly_finite(matrix, name=name)


def _is_symmetric(covariance: NDArray) -> bool:
    largest = max(1.0, float(np.linalg.norm(covariance, ord=np.inf)))
    tolerance = 64.0 * np.finfo(float).eps * largest
    return np.allclose(covariance, covariance.T, rtol=0.0, atol=tolerance)


@reads_in_full("covariance", "influence")
@dataclass(frozen=True)
class JointInference:
    """Immutable full-coordinate covariance and qualified EDF attribution.

    The covariance and the influence of a fit kept as an arrow are formed when first read.
    """

    covariance: NDArray[np.float64]
    influence: NDArray[np.float64]
    coefficient_edf: NDArray[np.float64]
    coefficient_names: tuple[str, ...]
    total_edf: float
    predictor_edf: Mapping[str, float]
    intercept_edf: Mapping[str, float]
    term_edf: Mapping[str, float]
    covariance_curvature_source: AcceptedCurvatureKind
    edf_curvature_source: AcceptedCurvatureKind
    curvature_telemetry: CurvatureTelemetry
    rank: int
    reconciliation_tolerance: float
    slice_reconciliation_error: float
    predictor_reconciliation_error: float
    # Unpenalised data curvature and influence of the unconstrained fit before binding shape rules;
    # paired with ``covariance`` so term tests draw all three from one fit, or ``None`` when no rule binds.
    rule_free: tuple[Matrix, Matrix] | None = None
    # Unidentifiable directions from :func:`open_directions` for that unconstrained fit, along
    # which ``covariance`` has zero variance; ``None`` when no fit-time shape rule binds.
    rule_free_open: tuple[list[NDArray[np.float64]], NDArray[np.float64]] | None = None

    def __post_init__(self) -> None:
        covariance = _owned(kept(self, "covariance"), name="covariance")
        influence = _owned(kept(self, "influence"), name="influence")
        coefficient_edf = readonly_finite(self.coefficient_edf, name="coefficient_edf")
        if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
            raise ValueError("covariance must be square")
        width = covariance.shape[0]
        if influence.shape != (width, width) or coefficient_edf.shape != (width,):
            raise ValueError("influence and coefficient EDF must match covariance width")
        if isinstance(covariance, np.ndarray) and not _is_symmetric(covariance):
            raise ValueError("covariance must be symmetric")
        if not np.allclose(
            coefficient_edf,
            influence.diagonal(),
            rtol=0.0,
            atol=64.0 * np.finfo(float).eps,
        ):
            raise ValueError("coefficient EDF must equal the influence diagonal")

        coefficient_names = tuple(self.coefficient_names)
        if (
            len(coefficient_names) != width
            or len(set(coefficient_names)) != width
            or any(not isinstance(name, str) or not name for name in coefficient_names)
        ):
            raise ValueError("coefficient_names must uniquely name every covariance coordinate")
        total_edf = float(self.total_edf)
        if not math.isfinite(total_edf):
            raise ValueError("total_edf must be finite")
        trace_tolerance = 64.0 * np.finfo(float).eps * max(1.0, abs(total_edf))
        if abs(total_edf - float(influence.trace())) > trace_tolerance:
            raise ValueError("total_edf must equal the influence trace")

        if not isinstance(self.curvature_telemetry, CurvatureTelemetry):
            raise TypeError("curvature_telemetry must be CurvatureTelemetry")
        if self.covariance_curvature_source != self.edf_curvature_source:
            raise ValueError("covariance and EDF must use the same terminal curvature source")
        if self.covariance_curvature_source != self.curvature_telemetry.actual_source:
            raise ValueError("inference source must equal the recorded actual terminal curvature")
        if (
            isinstance(self.rank, bool)
            or not isinstance(self.rank, int)
            or not 0 <= self.rank <= width
        ):
            raise ValueError("rank must be a non-negative integer no larger than covariance width")

        tolerance = float(self.reconciliation_tolerance)
        slice_error = float(self.slice_reconciliation_error)
        predictor_error = float(self.predictor_reconciliation_error)
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("reconciliation_tolerance must be finite and positive")
        if any(not math.isfinite(value) or value < 0.0 for value in (slice_error, predictor_error)):
            raise ValueError("reconciliation errors must be finite and non-negative")
        if slice_error > tolerance or predictor_error > tolerance:
            raise ValueError("qualified EDF slices do not reconcile to total EDF")

        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "influence", influence)
        object.__setattr__(self, "coefficient_edf", coefficient_edf)
        object.__setattr__(self, "coefficient_names", coefficient_names)
        object.__setattr__(self, "total_edf", total_edf)
        object.__setattr__(
            self, "predictor_edf", frozen_float_mapping(self.predictor_edf, name="predictor_edf")
        )
        object.__setattr__(
            self, "intercept_edf", frozen_float_mapping(self.intercept_edf, name="intercept_edf")
        )
        object.__setattr__(self, "term_edf", frozen_float_mapping(self.term_edf, name="term_edf"))
        object.__setattr__(self, "reconciliation_tolerance", tolerance)
        object.__setattr__(self, "slice_reconciliation_error", slice_error)
        object.__setattr__(self, "predictor_reconciliation_error", predictor_error)

    @property
    def curvature_source(self) -> AcceptedCurvatureKind:
        """The single terminal curvature source shared by covariance and EDF."""
        return self.covariance_curvature_source

    @property
    def coefficient_edf_by_name(self) -> Mapping[str, float]:
        return MappingProxyType(
            {
                name: float(value)
                for name, value in zip(
                    self.coefficient_names,
                    self.coefficient_edf,
                    strict=True,
                )
            }
        )

    @property
    def negative_coefficient_edf(self) -> Mapping[str, float]:
        """Return every retained negative coordinate contribution without clipping."""
        return MappingProxyType(
            {name: value for name, value in self.coefficient_edf_by_name.items() if value < 0.0}
        )


def _global_slice(value: slice, *, width: int, name: str) -> slice:
    if not isinstance(value, slice) or value.step not in (None, 1):
        raise ValueError(f"{name} must use one contiguous global slice")
    start = value.start
    stop = value.stop
    if (
        not isinstance(start, int)
        or not isinstance(stop, int)
        or start < 0
        or stop <= start
        or stop > width
    ):
        raise ValueError(f"{name} has an invalid global slice")
    return slice(start, stop)


def _attributed_edf(
    layout: StackedLayout,
    diagonal: NDArray[np.float64],
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    width = layout.n_coefficients
    coverage = np.zeros(width, dtype=np.int64)
    intercept_edf: dict[str, float] = {}
    for state in layout.predictors:
        state_slice = _global_slice(
            state.coefficient_slice,
            width=width,
            name=f"predictor {state.name!r}",
        )
        if state.intercept_index is None:
            continue
        if state.intercept_index != state_slice.start:
            raise ValueError("predictor intercept must be first in its global slice")
        coverage[state.intercept_index] += 1
        intercept_edf[f"{state.name}:(intercept)"] = float(diagonal[state.intercept_index])

    term_edf: dict[str, float] = {}
    for name, raw_slice in layout.term_slices.items():
        term_slice = _global_slice(raw_slice, width=width, name=f"term {name!r}")
        predictor_name, separator, _ = name.partition(":")
        if not separator:
            raise ValueError(f"term {name!r} is not predictor-qualified")
        try:
            state = layout.predictor(predictor_name)
        except KeyError as exc:
            raise ValueError(f"term {name!r} has an unknown predictor namespace") from exc
        if (
            term_slice.start < state.coefficient_slice.start
            or term_slice.stop > state.coefficient_slice.stop
        ):
            raise ValueError(f"term {name!r} lies outside its predictor slice")
        coverage[term_slice] += 1
        term_edf[name] = float(np.sum(diagonal[term_slice], dtype=np.float64))

    if width == 0 or np.any(coverage != 1):
        raise ValueError(
            "intercepts and qualified terms must form a complete non-overlapping partition"
        )
    predictor_edf = {
        state.name: float(np.sum(diagonal[state.coefficient_slice], dtype=np.float64))
        for state in layout.predictors
    }
    return predictor_edf, intercept_edf, term_edf


def _influence(result: DenseSolverResult) -> Matrix:
    """``F = G^+ D`` for the matrix the terminal decomposition inverts.

    Where the terminal rank was decided from the rows (``row_decided``), the decomposition
    inverts ``G_rep = E diag(r) E'``, which the formed float64 ``G`` does not resolve, so
    ``F = G^+ G_rep - G^+ S``: the decomposition's projector ``W E'`` (``W`` its solution basis)
    and the exact penalty, so an unpenalized retained direction contributes exactly one. Under
    a face, ``F = N P N' + G^+ G (I - N N') - G^+ S``, which equals ``G^+ D`` when ``N' G N`` is
    the matrix decomposed. Every other fit takes ``G^+ D``.
    """
    face = result.coefficient_face
    decomposition = kept(result, "terminal_rank" if face is None else "terminal_reduced_rank")
    if decomposition is None or not decomposition.row_decided:
        return result.solve_terminal(kept(result, "terminal_data_curvature"))
    # G^+ G_rep = W diag(1/r) W' E diag(r) E' = W E', since W' E = I for the
    # solution basis W; formed directly, a solve would divide by small r again.
    solution = np.asarray(decomposition.solution_basis, dtype=np.float64)
    projector = solution @ np.asarray(decomposition.estimable_functional_basis).T
    influence = -result.solve_terminal(result.penalty)
    if face is None:
        return projector + influence
    null = np.asarray(face.null_basis, dtype=np.float64)
    curvature = np.asarray(result.terminal_penalized_curvature, dtype=np.float64)
    outside = curvature - (curvature @ null) @ null.T
    return null @ projector @ null.T + result.solve_terminal(outside) + influence


def _counting(
    influence: Matrix, result: DenseSolverResult, counted: tuple[NDArray, NDArray] | None
) -> Matrix:
    """Adjust ``influence`` so each rank-dropped direction in ``counted`` contributes 1 EDF.

    An unpenalised direction of recession contributes 1 EDF at any finite point along it,
    matching ``SuperGLM``'s ``held_level_edf``, whereas vanishing curvature can drop it below
    the rank cutoff depending on where the solver stops. Directions excluded by a binding
    fit-time constraint face contribute 0.
    """
    face = result.coefficient_face
    rank = kept(result, "terminal_rank" if face is None else "terminal_reduced_rank")
    if counted is None or rank.rank == rank.width:
        return influence
    ways, parts = counted
    if by_blocks(influence):
        # An arrow drops only zero columns N, where H^+ and D vanish; adding N diag(share) N'
        # to H^+ and N N' to D adds N diag(share) N' to F without leaving the arrow form.
        null = rank.null_basis() if face is None else kept(face, "null_basis") @ rank.null_basis()
        added = ways @ (parts @ null)
        share = np.sum(null * added, axis=0)
        if np.allclose(added, null * share):
            at = np.flatnonzero(np.any(null != 0.0, axis=1))
            matrix = with_block(influence.matrix, at, null[at] @ null[at].T)
            return replace(
                influence, inverse=influence.inverse.plus(null * np.sqrt(share)), matrix=matrix
            )
    # G^+ G = F + G^+ S, so I - F - G^+ S projects onto the subspace dropped by the rank cutoff.
    influence, penalty = np.asarray(in_full(influence)), np.asarray(result.penalty)
    dropped = np.eye(len(influence)) - influence - result.solve_terminal(penalty)
    if face is not None:
        dropped = dropped @ face.null_basis @ face.null_basis.T
    return influence + ways @ (parts @ dropped)


def open_directions(
    layout: StackedLayout, result: DenseSolverResult
) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
    """Return unidentifiable direction bases from ``layout`` and ``result``, with column scales.

    Includes ``layout.lost`` and the null basis from ``result``'s terminal rank decision
    (lifted from any exact face). Each basis is orthonormalised in coordinates scaled by the
    square root of the positive diagonal of ``result``'s terminal penalised curvature.
    """
    face = result.coefficient_face
    rank = kept(result, "terminal_rank" if face is None else "terminal_reduced_rank")
    nulls = [] if layout.lost is None else [layout.lost]
    if rank.rank < rank.width:
        null = rank.null_basis()
        nulls.append(null if face is None else kept(face, "null_basis") @ null)
    diagonal = kept(result, "terminal_penalized_curvature").diagonal()
    scale = np.sqrt(np.where(diagonal > 0.0, diagonal, 1.0))
    return [np.linalg.qr(null * scale[:, None])[0] for null in nulls], scale


def compute_joint_inference(
    layout: StackedLayout,
    result: DenseSolverResult,
    *,
    rule_free: DenseSolverResult | None = None,
    counted: tuple[NDArray, NDArray] | None = None,
) -> JointInference:
    """Compute stabilised covariance and EDF from one accepted terminal geometry.

    When fit-time shape rules bind, ``rule_free`` is the fit at the same smoothing without those
    rules. The returned inference reports its covariance — because the binding rows are themselves
    estimated, the active-face covariance ``Z (Z' H Z)^+ Z'`` is conditional on them and its
    intervals cover too rarely (Wood 2026, *Statistical Modelling* 26(4), section 5.1, p. 397),
    whereas the unconstrained covariance covers at least as often as the unconstrained fit — and
    keeps its data curvature and influence in ``rule_free`` so term tests read all three matrices
    from one fit. Reported degrees of freedom remain those on the active constraint face (Meyer
    and Woodroofe 2000). ``counted`` supplies separated directions that still contribute 1 EDF
    each when rank truncation drops them (``undetermined.counted_directions``, ``_counting``).
    Penalised directions of a limited parameter where data curve against the penalty contribute
    0 EDF rather than negative EDF (``smoothing.counter_curvature``).
    """
    if not isinstance(layout, StackedLayout):
        raise TypeError("layout must be a StackedLayout")
    if not isinstance(result, DenseSolverResult):
        raise TypeError("result must be a DenseSolverResult")
    width = layout.n_coefficients
    if width <= 0 or result.coefficients.shape != (width,):
        raise ValueError("result coefficients must match a non-empty global layout")
    terminal_rank = kept(result, "terminal_rank")
    if terminal_rank.width != width:
        raise ValueError("terminal rank decomposition does not match the global layout")

    inverse = covariance = result.terminal_pseudo_inverse()
    before = None
    if rule_free is not None:
        covariance = np.array(rule_free.terminal_pseudo_inverse(), dtype=np.float64)
        covariance = 0.5 * (covariance + covariance.T)
        before = kept(rule_free, "terminal_data_curvature"), _influence(rule_free)
    if layout.informed is not None:
        # Zero variance along unestimated directions so draws keep them fixed, in any coding.
        columns, holds, _ = layout.informed
        covariance = turned(covariance, columns, holds.T)
    influence = _counting(_influence(result), result, counted)
    if (curved := counter_curvature(layout, result, inverse)) is not None:
        influence = curved.flattened(influence, inverse, kept(result, "penalty"))
    diagonal = influence.diagonal().copy()
    if not is_finite(covariance) or not is_finite(influence):
        raise ValueError("terminal rank solve produced non-finite inference state")
    total_edf = float(influence.trace())
    predictor_edf, intercept_edf, term_edf = _attributed_edf(layout, diagonal)

    scale = max(1.0, abs(total_edf), float(np.sum(np.abs(diagonal), dtype=np.float64)))
    reconciliation_tolerance = (
        max(
            result.config.residual_tolerance,
            128.0 * np.finfo(float).eps,
        )
        * scale
    )
    slice_total = float(sum(intercept_edf.values()) + sum(term_edf.values()))
    predictor_total = float(sum(predictor_edf.values()))
    source = result.terminal_curvature.actual_source
    reduced_rank = kept(result, "terminal_reduced_rank")
    rank = terminal_rank.rank if reduced_rank is None else reduced_rank.rank
    return JointInference(
        covariance=covariance,
        influence=influence,
        coefficient_edf=diagonal,
        coefficient_names=layout.coefficient_names,
        total_edf=total_edf,
        predictor_edf=predictor_edf,
        intercept_edf=intercept_edf,
        term_edf=term_edf,
        covariance_curvature_source=source,
        edf_curvature_source=source,
        curvature_telemetry=result.terminal_curvature,
        rank=rank,
        reconciliation_tolerance=reconciliation_tolerance,
        slice_reconciliation_error=abs(slice_total - total_edf),
        predictor_reconciliation_error=abs(predictor_total - total_edf),
        rule_free=before,
        rule_free_open=None if rule_free is None else open_directions(layout, rule_free),
    )


def _identified(result: DenseSolverResult, block: slice | NDArray, gradient: NDArray) -> bool:
    """Whether the fit's own rank decision identifies the functional ``gradient`` of ``block``."""
    contrast = np.zeros(len(result.coefficients))
    contrast[block] = gradient
    face = result.coefficient_face
    if face is None:
        return bool(kept(result, "terminal_rank").is_estimable(contrast))
    reduced = kept(result, "terminal_reduced_rank")
    return bool(reduced.is_estimable(kept(face, "null_basis").T @ contrast))


__all__ = ["JointInference", "compute_joint_inference"]
