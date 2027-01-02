"""Auditable terminal-curvature retry and fallback policy.

Observed curvature that is materially indefinite at a terminal coefficient
state gets one tighter retry. If it is still indefinite, the policy accepts
the family's expected (Fisher) information when that is supplied and
semidefinite, and otherwise the nearest positive semidefinite matrix to the
observed curvature, as the generalized Fellner-Schall method prescribes for
an indefinite observed Hessian (Wood and Fasiolo, *Biometrics* 73(4), 2017,
section 3; Wood, Pya and Saefken, *JASA* 111, 2016, section 3.3.1). The
solver supplies that matrix; this module only decides which one is accepted
and records the decision.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.family import CurvatureKind
from superglm.distributional.telemetry import AcceptedCurvatureKind, CurvatureTelemetry
from superglm.solvers._structured.arrow import Arrow, Matrix, decompose_arrow
from superglm.solvers.rank import (
    SHARED_RANK_POLICY,
    RankDecomposition,
    RankPolicy,
    _decompose_gram,
    _IndefiniteGramError,
    _validated_symmetric,
    decompose_gram,
)


class CurvaturePolicyError(ValueError):
    """Raised when no policy-permitted curvature result can be published."""


class RepeatedCurvatureIndefinitenessError(CurvaturePolicyError):
    """Requested non-Fisher curvature remained materially indefinite.

    Its retry was exhausted and the caller supplied neither a Fisher nor a
    nearest-semidefinite fallback. The coefficient solver always supplies the
    second, so a fit never raises this.
    """


@dataclass(frozen=True)
class CurvaturePolicyState:
    """Per-request retry state plus the model's cumulative fallback count."""

    retry_attempted: bool = False
    fallback_count: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.retry_attempted, bool):
            raise TypeError("retry_attempted must be bool")
        if (
            isinstance(self.fallback_count, bool)
            or not isinstance(self.fallback_count, int)
            or self.fallback_count < 0
        ):
            raise ValueError("fallback_count must be a non-negative integer")


@dataclass(frozen=True)
class CurvatureDecision:
    """Accepted curvature or an explicit request for one tighter inner solve."""

    matrix: Matrix | None
    decomposition: RankDecomposition | None
    telemetry: CurvatureTelemetry
    retry_required: bool
    state: CurvaturePolicyState
    # The equilibrated eigenpairs ``decomposition`` computed, when it did, for
    # a caller that decomposes the same matrix again (the terminal certificate).
    spectrum: dict | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.retry_required, bool):
            raise TypeError("retry_required must be bool")
        if self.retry_required:
            if self.matrix is not None or self.decomposition is not None:
                raise ValueError("retry decisions cannot publish curvature")
        elif self.matrix is None or self.decomposition is None:
            raise ValueError("accepted decisions must publish curvature and rank state")


@dataclass(frozen=True)
class _CurvatureAnalysis:
    matrix: Matrix
    decomposition: RankDecomposition
    materially_indefinite: bool
    minimum_eigenvalue: float
    condition_estimate: float | None
    spectrum: dict | None = None


# A matrix no wider is as cheap to decompose.
_LANCZOS_WIDTH = 200


@dataclass(frozen=True)
class _Inverse:
    """A full-rank decomposition's inverse, as the operator ARPACK multiplies by."""

    decomposition: RankDecomposition
    shape: tuple[int, int]
    dtype = np.dtype(np.float64)

    def matvec(self, vector: NDArray) -> NDArray[np.float64]:
        return self.decomposition.solve(np.ravel(vector))


def _smallest_eigenvalue(matrix: Matrix, decomposition: RankDecomposition | None) -> float:
    """``lambda_min`` of a symmetric ``matrix``, read off its Cholesky factor where it has one.

    Finds the inverse's largest eigenvalue to 5e-4 relative tolerance by Lanczos on the
    factor's solves: typically tens of solves instead of a tridiagonal reduction.
    """
    width = len(matrix)
    if (
        decomposition is not None
        and decomposition.cholesky_factor is not None
        and decomposition.equilibrated_solution_basis is None
        and decomposition.rank == width > _LANCZOS_WIDTH
    ):
        from scipy.sparse.linalg import ArpackError, aslinearoperator, eigsh

        inverse = aslinearoperator(_Inverse(decomposition, (width, width)))
        start = np.random.default_rng(0).standard_normal(width)
        try:
            # Diagnostics and the polishing-step screen need only a few digits. With crowded
            # smallest eigenvalues, tol and maxiter avoid SciPy's default of 10 restarts a column.
            largest = eigsh(
                inverse, k=1, which="LA", v0=start, tol=5e-4, maxiter=30, return_eigenvectors=False
            )
            return 1.0 / float(largest[0])
        except ArpackError:
            pass
    return float(np.linalg.eigvalsh(matrix)[0])


def _analyze_curvature(
    matrix: Matrix,
    *,
    label: str,
    policy: RankPolicy,
    by_construction: bool = False,
) -> _CurvatureAnalysis:
    """Decompose ``matrix`` and flag negative directions not explained by rounding.

    When ``by_construction`` is true, ``matrix`` is a sum of positive semidefinite row
    contributions, so any negative eigenvalue is attributed to rounding and dropped.
    """
    if isinstance(matrix, Arrow) and (rank := decompose_arrow(matrix)) is not None:
        return _CurvatureAnalysis(
            matrix=matrix,
            decomposition=rank,
            materially_indefinite=False,
            minimum_eigenvalue=0.0 if rank.rank_truncated else _smallest_eigenvalue(matrix, rank),
            condition_estimate=float(rank.pre_truncation_condition),
        )
    try:
        values = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CurvaturePolicyError(f"{label} curvature must be a finite square matrix") from exc
    if values.ndim != 2 or values.shape[0] != values.shape[1] or values.shape[0] == 0:
        raise CurvaturePolicyError(f"{label} curvature must be a non-empty square matrix")
    if not np.all(np.isfinite(values)):
        raise CurvaturePolicyError(f"{label} curvature contains non-finite values")

    symmetric = _validated_symmetric(values)
    if symmetric is values and values.flags.writeable:
        symmetric = values.copy()
    symmetric.setflags(write=False)
    materially_indefinite = False
    spectrum: dict = {}
    try:
        # decompose_gram's own computation, keeping the eigenpairs it forms.
        decomposition = _decompose_gram(symmetric, policy=policy, spectrum=spectrum, validated=True)
        if decomposition is None:  # pragma: no cover - omit_uncertifiable is off
            raise RuntimeError("gram decomposition omitted its subspace without being asked to")
    except _IndefiniteGramError:
        materially_indefinite = not by_construction
        try:
            decomposition = decompose_gram(
                symmetric,
                policy=policy,
                allow_indefinite=materially_indefinite,
                formation_error=np.diag(symmetric),
            )
        except (ValueError, np.linalg.LinAlgError) as fallback_exc:
            raise CurvaturePolicyError(
                f"{label} indefinite-curvature diagnostics failed: {fallback_exc}"
            ) from fallback_exc
    except ValueError as exc:
        raise CurvaturePolicyError(f"{label} curvature rank analysis failed: {exc}") from exc

    try:
        minimum_eigenvalue = _smallest_eigenvalue(
            symmetric, None if materially_indefinite else decomposition
        )
    except np.linalg.LinAlgError as exc:
        raise CurvaturePolicyError(f"{label} curvature eigendecomposition failed") from exc
    raw_condition = decomposition.pre_truncation_condition
    condition_estimate = float(raw_condition) if np.isfinite(raw_condition) else None
    return _CurvatureAnalysis(
        matrix=symmetric,
        decomposition=decomposition,
        materially_indefinite=materially_indefinite,
        minimum_eigenvalue=minimum_eigenvalue,
        condition_estimate=condition_estimate,
        spectrum=None if materially_indefinite or not spectrum else spectrum,
    )


def _telemetry(
    requested_source: CurvatureKind,
    actual_source: AcceptedCurvatureKind,
    *,
    reason: str | None,
    minimum_eigenvalue: float,
    analysis: _CurvatureAnalysis,
    fallback_count: int,
    matrix_kind: Literal["data", "penalized"] | None,
) -> CurvatureTelemetry:
    return CurvatureTelemetry(
        requested_source=requested_source,
        actual_source=actual_source,
        reason=reason,
        minimum_eigenvalue=minimum_eigenvalue,
        rank=analysis.decomposition.rank,
        condition_estimate=analysis.condition_estimate,
        fallback_count=fallback_count,
        matrix_kind=matrix_kind,
    )


def resolve_curvature(
    requested_source: CurvatureKind,
    requested_matrix: Matrix,
    *,
    fisher_matrix: Matrix | None = None,
    semidefinite_fallback: Callable[[], NDArray] | None = None,
    state: CurvaturePolicyState | None = None,
    policy: RankPolicy = SHARED_RANK_POLICY,
    matrix_kind: Literal["data", "penalized"] | None = None,
) -> CurvatureDecision:
    """Apply the binding one-retry policy to a family-supplied curvature.

    ``hybrid`` is diagnosed as the family supplied it. After the retry,
    ``fisher_matrix`` is accepted when semidefinite; otherwise
    ``semidefinite_fallback`` is called once, lazily, for the nearest positive
    semidefinite matrix, accepted with ``actual_source="nearest_semidefinite"``.
    With neither usable the policy raises.
    """
    if requested_source not in ("observed", "fisher", "hybrid"):
        raise ValueError(f"invalid curvature source: {requested_source!r}")
    current_state = CurvaturePolicyState() if state is None else state
    if not isinstance(current_state, CurvaturePolicyState):
        raise TypeError("state must be a CurvaturePolicyState")
    if not isinstance(policy, RankPolicy):
        raise TypeError("policy must be a RankPolicy")

    requested = _analyze_curvature(
        requested_matrix,
        label=requested_source.capitalize(),
        policy=policy,
    )
    if not requested.materially_indefinite:
        reason = "accepted_after_retry" if current_state.retry_attempted else None
        telemetry = _telemetry(
            requested_source,
            requested_source,
            reason=reason,
            minimum_eigenvalue=requested.minimum_eigenvalue,
            analysis=requested,
            fallback_count=current_state.fallback_count,
            matrix_kind=matrix_kind,
        )
        return CurvatureDecision(
            matrix=requested.matrix,
            decomposition=requested.decomposition,
            telemetry=telemetry,
            retry_required=False,
            state=CurvaturePolicyState(
                retry_attempted=False,
                fallback_count=current_state.fallback_count,
            ),
            spectrum=requested.spectrum,
        )

    if requested_source == "fisher":
        raise CurvaturePolicyError("Fisher curvature is materially indefinite")

    if not current_state.retry_attempted:
        telemetry = _telemetry(
            requested_source,
            requested_source,
            reason="material_indefiniteness_retry_required",
            minimum_eigenvalue=requested.minimum_eigenvalue,
            analysis=requested,
            fallback_count=current_state.fallback_count,
            matrix_kind=matrix_kind,
        )
        return CurvatureDecision(
            matrix=None,
            decomposition=None,
            telemetry=telemetry,
            retry_required=True,
            state=CurvaturePolicyState(
                retry_attempted=True,
                fallback_count=current_state.fallback_count,
            ),
        )

    accepted: _CurvatureAnalysis | None = None
    actual_source: AcceptedCurvatureKind = "fisher"
    if fisher_matrix is not None:
        fisher = _analyze_curvature(fisher_matrix, label="Fisher", policy=policy)
        if not fisher.materially_indefinite:
            accepted = fisher
        elif semidefinite_fallback is None:
            raise CurvaturePolicyError("Fisher curvature is materially indefinite")
    if accepted is None:
        if semidefinite_fallback is None:
            raise RepeatedCurvatureIndefinitenessError(
                "Fisher curvature is required after repeated material indefiniteness"
            )
        accepted = _analyze_curvature(
            semidefinite_fallback(),
            label="Nearest semidefinite",
            policy=policy,
            by_construction=True,
        )
        actual_source = "nearest_semidefinite"

    fallback_count = current_state.fallback_count + 1
    telemetry = _telemetry(
        requested_source,
        actual_source,
        reason="material_indefiniteness_after_retry",
        minimum_eigenvalue=requested.minimum_eigenvalue,
        analysis=accepted,
        fallback_count=fallback_count,
        matrix_kind=matrix_kind,
    )
    return CurvatureDecision(
        matrix=accepted.matrix,
        decomposition=accepted.decomposition,
        telemetry=telemetry,
        retry_required=False,
        state=CurvaturePolicyState(retry_attempted=False, fallback_count=fallback_count),
        spectrum=accepted.spectrum,
    )
