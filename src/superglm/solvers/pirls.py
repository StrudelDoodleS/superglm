"""PIRLS solver with pluggable penalty proximal operators."""

from __future__ import annotations

import copy
import logging
import math
import time
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Literal, cast, get_args

import numpy as np
import scipy.linalg
import scipy.optimize
from numpy.typing import NDArray

from superglm._family_link import pair_of
from superglm._fit_trace import TraceRun
from superglm._roundoff import EPS, gamma
from superglm.diagnostics.convergence import inspect_initial_precision
from superglm.distributions import Distribution, scale_is_known
from superglm.group_matrix import (
    DenseGroupMatrix,
    DesignMatrix,
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
    GroupMatrix,
    SparseSSPGroupMatrix,
    SplineCategoricalGroupMatrix,
)
from superglm.links import Link, declared_eta_domain
from superglm.penalties.base import Penalty, penalty_can_zero_groups, penalty_targets_group
from superglm.penalties.group_elastic_net import GroupElasticNet
from superglm.penalties.group_lasso import GroupLasso
from superglm.penalties.ridge import Ridge
from superglm.solvers.centered_system import (
    anchored_dense_moments,
    build_centered_system,
    dense_anchor,
    grouped_augmented_factor,
    grouped_projected_factor,
    grouped_structural_nulls,
    grouped_weighted_factor,
    penalty_factor,
    two_pass_centred_gram,
)
from superglm.solvers.clip_rows import (
    ClipRows,
    count_held_against,
    exported_working_rows,
    likelihood_deviance,
    likelihood_working_rows,
    note_held_against,
    note_solve,
    published_rows,
)
from superglm.solvers.dispersion import hat_diagonal, training_divisor
from superglm.solvers.irls_state import (
    _evaluate_irls_state,
    _irls_objective_relative_change,
    _irls_objective_scale,
    _IRLSState,
    _link_domain_halving_budget,
    _mean_space_halving_budget,
    _poisson_sqrt_halving_budget,
    _select_irls_trial,
    _stable_penalized_deviance_delta,
    boundary_disclosure_detail,
    damped_newton_step,
    interior_start,
    interior_start_intercept,
    mean_space_boundary_rows,
    mean_space_first_halving,
    published_predictor_violates,
    published_representability_rows,
    unclipped_binomial_deviance_delta,
)
from superglm.solvers.mode_score import (
    centred_matvec,
    dense_centred_matvec,
    dense_centred_rmatvec,
    prior_weighted_centre,
)
from superglm.solvers.rank import (
    SHARED_RANK_POLICY,
    RankDecomposition,
    RankInfo,
    decide_data_rank,
    decompose_factor,
    decompose_gram_if_authoritative,
    influence_diagonals,
)
from superglm.solvers.working_rows import (
    coefficient_initial_intercept,
    coefficient_working_rows,
    pearson_chi2,
)
from superglm.types import GroupSlice

logger = logging.getLogger(__name__)


def _lambda2_is_identically_zero(lambda2: float | dict[str, float]) -> bool:
    if isinstance(lambda2, dict):
        return all(float(value) == 0.0 for value in lambda2.values())
    return float(lambda2) == 0.0


def _has_structural_smoothing_penalty(
    gms: list[GroupMatrix],
    groups: list[GroupSlice],
    lambda2: float | dict[str, float],
) -> bool:
    """Whether ordinary penalty assembly can contribute a nonzero S block."""
    from superglm.reml.penalty_algebra import resolve_component_lambda, resolve_group_lambda

    if _lambda2_is_identically_zero(lambda2):
        return False
    for gm, group in zip(gms, groups, strict=True):
        if not group.penalized:
            continue
        if isinstance(
            gm,
            SparseSSPGroupMatrix
            | SplineCategoricalGroupMatrix
            | DiscretizedSplineCategoricalGroupMatrix
            | DiscretizedSSPGroupMatrix,
        ):
            omega_components = getattr(gm, "omega_components", None)
            if omega_components is not None:
                for suffix, _omega_j in omega_components:
                    lam = resolve_component_lambda(lambda2, group.name, suffix)
                    if float(lam) != 0.0:
                        return True
                continue
            lam = resolve_group_lambda(lambda2, group.name)
            if float(lam) != 0.0 and gm.omega is not None:
                return True
    return False


def _positive_working_weight_stats(W: NDArray) -> tuple[float, float, float]:
    """Return positive W minimum, maximum, and ratio, excluding zero-weight rows."""
    positive = W if W.size and np.min(W) > 0 else W[W > 0]  # most fits hold no zero to leave out
    if positive.size == 0:
        return float("nan"), float("nan"), float("inf")

    positive_min = float(np.min(positive))
    positive_max = float(np.max(positive))
    if not np.isfinite(positive_max):
        ratio = float("inf")
    else:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            ratio = float(np.divide(positive_max, positive_min))
    return positive_min, positive_max, ratio


def _extreme_weight_indices(
    W: NDArray[np.float64], k: int = 5
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Indices of the k largest and k smallest working weights, each ordered by W.

    The bottom partition uses ``kth = k - 1``, which ``np.argpartition``
    accepts for every ``k`` in ``[1, W.size]``.
    """
    k = min(k, W.size)
    top_idx = np.argpartition(W, -k)[-k:]
    bot_idx = np.argpartition(W, k - 1)[:k]
    return (
        top_idx[np.argsort(W[top_idx])[::-1]],
        bot_idx[np.argsort(W[bot_idx])],
    )


class _FrozenResultMapping(Mapping[object, object]):
    """Pickle-safe mapping used for recursively published result metadata."""

    __slots__ = ("__mapping",)

    def __init__(self, values: Mapping[object, object]) -> None:
        from types import MappingProxyType

        self.__mapping = MappingProxyType(dict(values))

    def __getitem__(self, key: object) -> object:
        return self.__mapping[key]

    def __iter__(self) -> Iterator[object]:
        return iter(self.__mapping)

    def __len__(self) -> int:
        return len(self.__mapping)

    def __reduce__(self):
        return (type(self), (dict(self.__mapping),))


@dataclass(frozen=True)
class REMLGeometrySummary:
    """Cheap centred-system moments retained for in-loop REML consumers.

    Carries what the unbinned REML gradient and objective would otherwise read
    from ``rank_info`` in O(p), so the optimiser loop can skip per-fit rank
    certification.  ``mean_hi`` and ``mean_lo`` are the system's dense centre
    pair (``None`` without one).  ``data_gram`` is the solver's own centred
    data Gram (not a copy), which raw moments cannot give for columns far from
    zero for their spread or nearly equal to each other; it is ``None`` on the
    solve a model publishes.
    """

    mean_x: NDArray
    sum_w: float
    column_scale: NDArray
    mean_hi: NDArray | None = None
    mean_lo: NDArray | None = None
    data_gram: NDArray | None = None


# Every reason a solver loop may record, so a reason invented inside a loop is
# a type error.  ``continue`` labels an iteration that did not end the loop: it
# reaches diagnostics and the trace, never a result.  ``score_stagnated`` ends a
# solve whose certificate score stopped contracting short of its bar (published
# as not converged, never refused).  ``link_domain_infeasible`` means the
# returned state has a row outside the link's domain.  ``clip_held`` means the
# returned state holds a binomial row against its outcome at the working clip,
# under a link with no closed-form tail rows (``solvers.clip_rows``): the clip,
# not the likelihood, decided where the fit stopped.  The fitted-state
# invalidation marker, stamped later by ``setattr``, is deliberately not here.
type TerminationReason = Literal[
    "constraint_infeasible",
    "constraint_kkt_incomplete",
    "step_rejected",
    "nonfinite_deviance",
    "converged",
    "max_iter",
    "continue",
    "score_stagnated",
    "mean_space_boundary",
    "link_domain_infeasible",
    "clip_held",
]

# The same vocabulary at runtime, for consumers that enumerate the reasons
# instead of annotating against them. A PEP 695 alias resolves lazily, so
# ``get_args`` has to be handed the value rather than the alias object.
PIRLS_TERMINATION_REASONS: frozenset[str] = frozenset(get_args(TerminationReason.__value__))


@dataclass(frozen=True)
class IterationDiagnostics:
    """Per-iteration IRLS diagnostics for debugging convergence issues."""

    iteration: int
    deviance: float
    w_min: float
    w_max: float
    w_ratio: float
    mu_min: float
    mu_max: float
    eta_min: float
    eta_max: float
    intercept: float
    step_halvings: int
    # Indices of the 5 observations with largest/smallest W
    top_w_indices: NDArray  # (5,) int
    bottom_w_indices: NDArray  # (5,) int
    # Condition estimate and SVD fallback flag (direct solver only)
    cond_estimate: float | None = None
    used_svd_fallback: bool | None = None
    raw_w_min: float | None = None
    raw_w_max: float | None = None
    raw_w_ratio: float | None = None
    eta_min_unclipped: float | None = None
    eta_max_unclipped: float | None = None
    eta_clipped: bool | None = None
    working_mu_min: float | None = None
    working_mu_max: float | None = None
    working_eta_min: float | None = None
    working_eta_max: float | None = None
    working_eta_min_unclipped: float | None = None
    working_eta_max_unclipped: float | None = None
    working_eta_clipped: bool | None = None
    step_rejected: bool = False
    rank_truncated: bool | None = None
    trials_attempted: int = 1
    accepted_alpha: float = 1.0
    base_state_id: int | None = None
    proposal_state_id: int | None = None
    committed_state_id: int | None = None
    evaluation_id: int | None = None
    state_space: str = "solver"
    basis_id: int | None = None
    convergence_criterion: str | None = None
    convergence_value: float | None = None
    convergence_tolerance: float | None = None
    termination_reason: TerminationReason | None = None


@dataclass
class PIRLSResult:
    """The coefficients, fit statistics and REML geometry returned by PIRLS."""

    beta: NDArray
    intercept: float
    n_iter: int
    deviance: float
    converged: bool
    phi: float
    effective_df: float
    iteration_log: list[IterationDiagnostics] | tuple[IterationDiagnostics, ...] | None = None
    # REML geometry after profiling the intercept. At full rank ``log_det_H``
    # is log|H_aug|. Under rank truncation it is the identified-coordinate
    # measure log(sum(W)) + log|H_c|_+, not the raw augmented matrix's
    # Moore-Penrose pseudo-determinant.
    log_det_H: float | None = None  # noqa: N815
    reml_hessian_rank: int | None = None
    reml_geometry: REMLGeometrySummary | None = None
    # Centred slope-system decomposition, retained only when the caller opts
    # in, so consumers solve through the factor, not a p x p pseudo-inverse.
    # Dense exact path only.
    reml_slope_decomposition: RankDecomposition | None = None
    rank_info: RankInfo | None = None
    state_id: int | None = None
    evaluation_id: int | None = None
    state_space: str = "solver"
    basis_id: int | None = None
    termination_reason: TerminationReason | None = None
    direct_backend: str | None = None
    # Why direct_solve="auto" took gram for these terms (a structural decision,
    # ``StructuredBackendDecision.fallback_reason``); never a runtime switch.
    direct_fallback_reason: str | None = None
    # Terminal SCOP geometry is retained separately because covariance uses
    # expected Fisher curvature while EDF uses the full-Newton latent Hessian.
    scop_geometry: object | None = None
    scop_inference: object | None = None
    # The centred PIRLS state: ``eta = centred_intercept
    # + (X - 1 state_center') beta + offset`` (``mode_score.linear_predictor``),
    # free of a column's offset; ``intercept = centred_intercept -
    # state_center' beta`` is its raw-coordinate reading.  ``None`` where the
    # solver kept the raw intercept.
    centred_intercept: float | None = None
    state_center: NDArray | None = None
    # A published Gaussian identity fit's ``alpha_lo``: the predictor is the
    # compensated pair ``centred_intercept + ((X - 1 state_center') beta +
    # centred_intercept_lo)`` (``mode_score.centred_intercept_remainder``).
    # ``None`` for every other fit.
    centred_intercept_lo: float | None = None
    # True after a revision carried a centred column's change into the pair
    # (``fit_state._carry_revised_columns``): eta is then one compensated sum of
    # ``centred_intercept``, each column's centred product and
    # ``centred_intercept_lo``.  ``False`` for every fit.
    centred_sum_compensated: bool = False
    # Positive-weight rows the returned state holds at the boundary of the
    # family's mean space (``irls_state.mean_space_boundary_rows``), or, when
    # it holds none, the rows found rising towards it along a direction the
    # factorization truncates: the returned state's own judgement, or the
    # relaxed problem's certified direction of unbounded increase; 0 when the
    # relaxed problem certified the maximum on the boundary at a point the
    # returned state stopped short of (``mean_space_boundary_unresolved``
    # covers all three); nonzero only with
    # ``termination_reason == "mean_space_boundary"``.
    mean_space_boundary_rows: int = 0
    # Optional factual description of a non-1e-7 predictor clip or representability
    # boundary when ``termination_reason == "mean_space_boundary"``; ``None`` uses
    # the standard binomial ``1e-7`` message.
    mean_space_boundary_detail: str | None = None
    # The boundary verdict came from a judgement, not from rows the clip holds:
    # truncated rows (``irls_direct``; ``TruncatedDirection.boundary``) or the
    # relaxed problem's (``irls_direct._mean_space._relaxed_wall_rows``).
    mean_space_boundary_unresolved: bool = False
    # The model's own likelihood, read without the cap, put the maximum's rows
    # in the cap band or past the wall (``irls_direct._mean_space``'s certified
    # ``_relaxed_wall_rows``): the maximum lies in the band or on the boundary.
    mean_space_wall_verdict: bool = False
    # Relaxed-maximum ``(beta, intercept)`` certified past the wall when a
    # smoothing search discards the trial state (``mean_space_wall.wall_at_trial``);
    # ``None`` for a recession verdict or an adopted state.
    mean_space_wall_point: tuple[NDArray, float] | None = None
    # The returned state was certified on the binomial/log true score: it is
    # the model's own penalized mode, where the clipped objective need not be
    # stationary, so a criterion read at it uses the model's own likelihood
    # and curvature.
    mean_space_true_mode: bool = False
    # Which rows the returned state read where the working clip holds a
    # binomial row (``clip_rows.ClipRows``): under ``"likelihood"`` its
    # deviance and working rows are the likelihood's own on every held row, so
    # a criterion read at it takes its likelihood term from ``deviance``.
    # A logit result says ``"working"`` when it holds no positive-weight row.
    clip_rows: str = "working"
    # Positive-weight rows the returned state holds against their outcome;
    # nonzero only with ``termination_reason == "clip_held"``.
    clip_held_rows: int = 0
    # The returned state's total Fisher information is too small for float64 to
    # invert (``clip_rows.information_underflowed``): the data identify no
    # coefficient there, so no reader shows a standard error
    # (``state_ops.standard_error_mask``), and the returned geometry is the
    # clipped rows'.
    information_underflowed: bool = False
    # Rows moved by a direction the factorization truncated, each judged
    # (``mode_score.truncated_direction_ratio``): weakly identified, beyond
    # float64's resolution, rising towards the boundary, or unresolved by the
    # basis; all but the first mean not converged.  The returned state's
    # judgement when it was judged, else (unconverged) the latest that found
    # any, marked ``earlier``; else empty.
    truncated_directions: tuple = ()
    # Retained rank/factor geometry uses 2**weight_exponent times the physical
    # objective. Scalars above remain physical. solver_phi is the estimated
    # dispersion in that unit (which cannot be recovered from an underflowed
    # public phi); None means a known scale or the ordinary, unscaled route.
    # Class defaults also restore results saved before these fields existed.
    weight_exponent: int = 0
    solver_phi: float | None = None
    # Ratio from ``dispersion.training_divisor`` used for ``phi``, or ``None`` for the classical divisor.
    pearson_divisor_ratio: float | None = None
    # Rounding error carried by ``effective_df``; ``0.0`` where nothing is penalised (whole rank),
    # without fit statistics, or on paths without quadratic EDF rounding (proximal BCD without
    # curvature). Block-solved (structured) fits compute it via ``solve_rounding``.
    edf_rounding: float = 0.0
    # ``phi`` is the scale standard errors, intervals and Wald tests read (Pearson's
    # estimate, or 1 for a known scale). ``phi_likelihood`` is the scale densities read and
    # variance components pair with lambda (the REML profile, or ML at the fitted mean);
    # ``solver_phi_likelihood`` is it in the solver unit, as ``solver_phi`` is for ``phi``.
    # The methods name both estimators. ``superglm.solvers.dispersion.publish_scales`` is
    # their one writer. A result saved before the split has no methods (``legacy``); its
    # restore fills ``phi_likelihood`` with its one ``phi``, which serves both.
    phi_likelihood: float | None = None
    solver_phi_likelihood: float | None = None
    phi_method: str | None = None
    phi_likelihood_method: str | None = None
    # The runtime separation backstop's statement about this returned state
    # (``separation.runtime_finding``), or None.  Recorded by every solve not run
    # under separation="ignore"; of a model's solves, only the published fit's is
    # shown (``disclose_runtime_separation``).  A coefficient revision clears it,
    # since no solve returned the revised state (``publish_revised_coefficients``).
    separation_message: str | None = None
    # The groups that finding names, farthest first (``RuntimeFinding.groups``).
    separation_groups: tuple[str, ...] = ()
    # Fixed level contrasts enter the conditional design through the offset.
    held_level_columns: tuple[int, ...] = ()
    # Held directions, ``(1 + p, K)`` with the intercept first, one per held column
    # (``REMLLevelHold.directions``): no contrast along one is determined. Sparse; dense
    # (covering sets alone) on results saved before ``held_level_lines``.
    held_directions: Any = None
    # Column indices within ``held_directions`` not named by a term record (sets or joint numbers).
    held_unnamed: tuple[int, ...] | None = None
    # Redundant held-set directions, ``(p, m)`` (``REMLLevelHold.repeats``):
    # ``effective_df`` adds ``len(held_level_columns) - m`` beyond the free
    # design's rank record (distributed by ``held_level_edf``). ``None`` on
    # results saved before this field, whose ``effective_df`` omitted them.
    held_level_repeats: NDArray | None = None
    # ``(2, p)`` counts of penalty null-space lines for curves emptied by the hold
    # (``REMLLevelHold.lines``): row 0 total, row 1 independent of held directions.
    held_level_lines: NDArray | None = None
    # Training row indices excluded from the coefficient solve by the level hold
    # (``REMLLevelHold.left``): counted in full-book deviance/AIC, not in solve diagnostics.
    separated_rows: NDArray | None = None

    @property
    def free_df(self) -> float:
        """Return ``effective_df`` minus the held-direction share: EDF of the solved rows."""
        repeats, lines = self.held_level_repeats, self.held_level_lines
        if self.separated_rows is None or repeats is None or lines is None:
            return self.effective_df
        held = len(self.held_level_columns) - repeats.shape[1]
        return self.effective_df - held - float(lines[1].sum())

    def __setattr__(self, name: str, value: object) -> None:
        if self.__dict__.get("_publication_locked", False):
            raise AttributeError(f"published PIRLSResult is immutable; cannot rebind {name!r}")
        object.__setattr__(self, name, value)

    def _mutable_copy(self, memo: dict[int, object] | None = None) -> PIRLSResult:
        """Return an unpublished private copy for a fitted-state revision."""
        if memo is None:
            memo = {}
        return self._copy_with_publication(published=False, memo=memo)

    def _publish(self, memo: dict[int, object] | None = None) -> PIRLSResult:
        """Seal this solver result at the fitted-state publication boundary."""
        if self.__dict__.get("_publication_locked", False):
            return self
        if memo is None:
            memo = {}
        for name, value in tuple(self.__dict__.items()):
            if name == "_publication_locked":
                continue
            object.__setattr__(self, name, _freeze_result_arrays(value, memo))
        object.__setattr__(self, "_publication_locked", True)
        return self

    def _copy_with_publication(
        self,
        *,
        published: bool,
        memo: dict[int, object],
    ) -> PIRLSResult:
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        object.__setattr__(clone, "_publication_locked", False)
        for name, value in self.__dict__.items():
            if name == "_publication_locked":
                continue
            object.__setattr__(clone, name, copy.deepcopy(value, memo))
        if published:
            clone._publish(memo)
        return clone

    def __deepcopy__(self, memo: dict[int, object]) -> PIRLSResult:
        existing = memo.get(id(self))
        if existing is not None:
            return existing  # type: ignore[return-value]
        return self._copy_with_publication(
            published=self.__dict__.get("_publication_locked", False),
            memo=memo,
        )

    def __getstate__(self) -> dict[str, object]:
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, object]) -> None:
        published = bool(state.get("_publication_locked", False))
        object.__setattr__(self, "_publication_locked", False)
        for name, value in state.items():
            if name != "_publication_locked":
                object.__setattr__(self, name, value)
        if "phi_likelihood" not in state and "phi" in state:
            # Saved before the split: its one ``phi`` serves both readers (methods ``legacy``).
            object.__setattr__(self, "phi_likelihood", state["phi"])
            object.__setattr__(self, "solver_phi_likelihood", state.get("solver_phi"))
        if published:
            self._publish()


def _immutable_array_copy(value: NDArray) -> NDArray:
    """Copy an array onto a bytes-backed buffer whose write flag cannot be restored."""
    array = np.ascontiguousarray(value)
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


def _freeze_result_arrays(value: object, memo: dict[int, object]) -> object:
    """Replace coefficient-scale arrays in result metadata with immutable copies."""
    if isinstance(value, np.ndarray):
        frozen = _immutable_array_copy(value)
        memo[id(value)] = frozen
        return frozen

    existing = memo.get(id(value))
    if existing is not None:
        return existing

    if isinstance(value, RankInfo):
        # The public and solver projections share rank geometry; freezing in
        # place keeps that identity through deepcopy and pickle instead of two
        # O(p^2) decompositions.
        memo[id(value)] = value
        for item in fields(value):
            object.__setattr__(
                value,
                item.name,
                _freeze_result_arrays(getattr(value, item.name), memo),
            )
        return value

    if is_dataclass(value) and not isinstance(value, type):
        clone = type(value).__new__(type(value))
        memo[id(value)] = clone
        for item in fields(value):
            object.__setattr__(
                clone,
                item.name,
                _freeze_result_arrays(getattr(value, item.name), memo),
            )
        if hasattr(value, "__dict__"):
            field_names = {item.name for item in fields(value)}
            for name, item_value in value.__dict__.items():
                if name not in field_names:
                    object.__setattr__(
                        clone,
                        name,
                        _freeze_result_arrays(item_value, memo),
                    )
        return clone

    if isinstance(value, list):
        clone_tuple = tuple(_freeze_result_arrays(item, memo) for item in value)
        memo[id(value)] = clone_tuple
        return clone_tuple

    if isinstance(value, tuple):
        clone_tuple = tuple(_freeze_result_arrays(item, memo) for item in value)
        memo[id(value)] = clone_tuple
        return clone_tuple

    if isinstance(value, Mapping):
        frozen_mapping = _FrozenResultMapping(
            {
                _freeze_result_arrays(key, memo): _freeze_result_arrays(item, memo)
                for key, item in value.items()
            }
        )
        memo[id(value)] = frozen_mapping
        return frozen_mapping

    return value


def _dense_rows_buffer(dm: DesignMatrix, groups: list[GroupSlice]) -> dict[int, NDArray]:
    """One ``(n, k)`` buffer per dense group, for its rows centred about the outer iteration's mean.

    ``_dense_group_centring`` writes the rows ``fl(x - a)`` there, and that
    outer iteration's block updates read them.  Owner: one
    ``_fit_pirls_inner`` call; lifetime: that call, each outer iteration
    overwriting the rows; invalidation: the outer iteration's weights.
    """
    return {
        index: np.empty((dm.n, matrix.shape[1]), dtype=np.float64)
        for index, (matrix, group) in enumerate(zip(dm.group_matrices, groups, strict=True))
        if type(matrix) is DenseGroupMatrix
    }


def _dense_group_centring(
    dm: DesignMatrix,
    groups: list[GroupSlice],
    W: NDArray,
    response: NDArray | None = None,
    buffer: dict[int, NDArray] | None = None,
) -> list[tuple | None] | None:
    """Per group, ``(design, hi, lo, gram, score, rows)`` for a ``DenseGroupMatrix`` about its ``W``-weighted mean.

    ``None`` for every other group, and ``None`` overall without a dense
    group or a positive weight total.  Centring makes ``X~' W 1 = 0``, so the
    unpenalized intercept separates (Friedman, Hastie & Tibshirani 2010, J.
    Stat. Softw. 33(1), section 2.6).  The moments use the corrected two-pass
    algorithm (``centered_system.two_pass_centred_gram``): ``hi`` the rounded
    mean, ``lo`` the second pass's correction, ``score = sum W z (x - hi)`` (``None`` without a
    ``response``), ``rows`` the buffer written, else ``None``.
    """
    matrices = dm.group_matrices
    if not any(type(matrix) is DenseGroupMatrix for matrix in matrices):
        return None
    sum_w = float(np.sum(W))
    if not (sum_w > 0.0 and np.isfinite(sum_w)):
        return None
    centring: list[tuple | None] = []
    for index, (matrix, group) in enumerate(zip(matrices, groups, strict=True)):
        if type(matrix) is not DenseGroupMatrix:
            centring.append(None)
            continue
        design = DesignMatrix([matrix], n=dm.n, p=matrix.shape[1])
        hi = dense_anchor(design, W, sum_w)
        rows = None if buffer is None else buffer.get(index)
        first, gram, score = anchored_dense_moments(design, W, hi, response, out=rows)
        lo = first / sum_w
        gram = two_pass_centred_gram(first, gram, lo, sum_w)
        centring.append((design, hi, lo, gram, score, rows))
    return centring


def _centred_group_score(centring: tuple, values: NDArray) -> NDArray:
    """``X~_g' v`` of a dense group: its rows' product less ``lo (1' v)``, read or formed in chunks."""
    design, hi, lo, _, _, rows = centring
    if rows is None:
        return dense_centred_rmatvec(design, values, hi, lo)
    return rows.T @ values - lo * float(np.sum(values))


def _centred_group_step(centring: tuple, step: NDArray) -> NDArray:
    """``X~_g d`` of a dense group: its rows' product less ``lo' d``, read or formed in chunks."""
    design, hi, lo, _, _, rows = centring
    if rows is None:
        return dense_centred_matvec(design, step, hi, lo)
    result = rows @ step
    shift = math.fsum(lo * step)
    if shift != 0.0:
        result -= shift
    return result


def _centred_group_gram(centring: tuple, W: NDArray) -> NDArray:
    """``X~_g' W X~_g`` of a dense group: its corrected two-pass Gram."""
    return centring[3]


def _build_group_hessians(
    gms: list[GroupMatrix],
    W: NDArray,
    groups: list[GroupSlice] | None = None,
    S: NDArray | None = None,
    centring: list | None = None,
) -> list[NDArray]:
    """Build the exact per-group Hessians of the smooth subproblem.

    A group with a ``centring`` entry takes the Gram of its centred rows.
    """
    if S is not None and groups is None:
        raise ValueError("groups are required when a smooth penalty matrix is supplied")

    hessians: list[NDArray] = []
    for index, gm in enumerate(gms):
        if centring is not None and centring[index] is not None:
            hessian = _centred_group_gram(centring[index], W)
        else:
            hessian = gm.gram(W)
        if S is not None:
            assert groups is not None
            group_slice = groups[index].sl
            hessian = hessian + S[group_slice, group_slice]
        hessians.append(0.5 * (hessian + hessian.T))
    return hessians


def _compute_group_hessians(
    gms: list[GroupMatrix],
    W: NDArray,
    groups: list[GroupSlice] | None = None,
    S: NDArray | None = None,
    centring: list | None = None,
) -> tuple[list[float], list[NDArray]]:
    """Return per-group smooth Hessians and their Lipschitz constants.

    The smooth block Hessian is ``X_g' diag(W) X_g + S_gg``, with no
    conditioning ridge, which would change the fitted objective.  The exact
    Ridge block solver reuses the matrices.
    """
    hessians = _build_group_hessians(gms, W, groups, S, centring=centring)
    L_groups = [_block_lipschitz(hessian) for hessian in hessians]
    return L_groups, hessians


def _block_lipschitz(hessian: NDArray) -> float:
    """Bound represented positive curvature without introducing a unit floor."""
    scale = float(np.max(np.abs(hessian), initial=0.0))
    if not np.isfinite(scale):
        raise np.linalg.LinAlgError("nonfinite composite block Hessian")
    if scale == 0.0:
        return 0.0
    eigenvalues = scipy.linalg.eigvalsh(hessian / scale, check_finite=False)
    cutoff = np.finfo(float).eps * len(eigenvalues) * float(np.max(np.abs(eigenvalues)))
    if eigenvalues[0] < -cutoff:
        raise np.linalg.LinAlgError("composite block Hessian is not positive semidefinite")
    return float((max(float(eigenvalues[-1]), 0.0) + cutoff) * scale)


def _safe_norm(values: NDArray) -> float:
    """Use the scaled BLAS Euclidean norm instead of squaring raw coordinates."""
    return float(scipy.linalg.norm(values, check_finite=False))


def _positive_product_ratio(left: float, right: float, denominator: float) -> float:
    """Evaluate nonnegative ``left * right / denominator`` without an unsafe product."""
    if not all(np.isfinite(value) for value in (left, right, denominator)):
        return float("inf")
    if denominator <= 0.0 or left < 0.0 or right < 0.0:
        return float("inf")
    if left == 0.0 or right == 0.0:
        return 0.0
    lm, le = math.frexp(left)
    rm, re = math.frexp(right)
    dm, de = math.frexp(denominator)
    try:
        return math.ldexp(lm * rm / dm, le + re - de)
    except OverflowError:
        return float("inf")


def _roundoff_gamma(operations: int) -> float:
    if not 0.0 <= operations * EPS < 1.0:
        raise ValueError("dimensions do not admit the composite stationarity roundoff bound")
    return gamma(2 * operations)


def _stationarity_ratio(residual: float, scale: float, allowance: float, tol: float) -> float:
    """Encode ``residual <= tol * scale + allowance`` in the existing tol units."""
    if not all(np.isfinite(value) and value >= 0.0 for value in (residual, scale, allowance)):
        return float("inf")
    if residual == 0.0:
        return 0.0
    normalizer = max(residual, scale, allowance)
    denominator = tol * (scale / normalizer) + allowance / normalizer
    if denominator == 0.0:
        return float("inf")
    ratio = _positive_product_ratio(tol, residual / normalizer, denominator)
    # An underflowed diagnostic must not turn a nonzero computed residual into
    # an exact fixed point in the published trace.
    return max(ratio, float(np.nextafter(0.0, 1.0)))


def _factor_psd_block(matrix: NDArray) -> tuple[NDArray, bool]:
    """Factor a positive-semidefinite block without perturbing its objective."""
    try:
        return scipy.linalg.cholesky(matrix, lower=True, check_finite=False), True
    except scipy.linalg.LinAlgError:
        return scipy.linalg.pinvh(matrix, check_finite=False), False


def _solve_factored_block(factor: tuple[NDArray, bool], rhs: NDArray) -> NDArray:
    values, is_cholesky = factor
    if is_cholesky:
        return scipy.linalg.cho_solve((values, True), rhs, check_finite=False)
    return values @ rhs


def _ridge_block_factors(
    hessians: list[NDArray],
    groups: list[GroupSlice],
    penalty: Ridge,
) -> list[tuple[NDArray, bool]]:
    """Pre-factor the exact conditional Hessian for every Ridge block."""
    factors: list[tuple[NDArray, bool]] = []
    lam = float(penalty.lambda1 or 0.0)
    for hessian, group in zip(hessians, groups, strict=True):
        system = hessian.copy()
        if penalty_targets_group(penalty, group) and lam != 0.0:
            system[np.diag_indices_from(system)] += lam
        factors.append(_factor_psd_block(system))
    return factors


def _radial_block_eigensystems(
    hessians: list[NDArray],
    groups: list[GroupSlice],
    penalty: GroupLasso | GroupElasticNet,
) -> tuple[list[float], list[tuple[NDArray, NDArray, float, NDArray]]]:
    """Normalize each whole quadratic, preserving its Euclidean radial penalty."""
    systems: list[tuple[NDArray, NDArray, float, NDArray]] = []
    lipschitz: list[float] = []
    lam = float(penalty.lambda1 or 0.0)
    ridge_fraction = 0.0 if type(penalty) is GroupLasso else 1.0 - penalty.alpha
    for hessian, group in zip(hessians, groups, strict=True):
        system = hessian.copy()
        if penalty_targets_group(penalty, group) and ridge_fraction != 0.0:
            system[np.diag_indices_from(system)] += lam * ridge_fraction
        scale = float(np.max(np.abs(system), initial=0.0))
        if not np.isfinite(scale):
            raise np.linalg.LinAlgError("nonfinite composite block Hessian")
        if scale != 0.0:
            system /= scale
        if system.shape == (1, 1):
            eigenvalues = np.array([float(system[0, 0])])
            eigenvectors = np.ones((1, 1))
        else:
            eigenvalues, eigenvectors = scipy.linalg.eigh(system, check_finite=False)
        cutoff = np.finfo(float).eps * len(eigenvalues) * float(np.max(np.abs(eigenvalues)))
        eigenvalues[np.abs(eigenvalues) <= cutoff] = 0.0
        if np.any(eigenvalues < 0.0):
            raise np.linalg.LinAlgError("composite block Hessian is not positive semidefinite")
        systems.append((eigenvalues, eigenvectors, scale, system))
        lipschitz.append(float((eigenvalues[-1] + cutoff) * scale))
    return lipschitz, systems


def _radial_action_is_compatible(
    system: NDArray,
    beta: NDArray,
    rhs: NDArray,
    threshold: float,
) -> bool:
    """Check the original quadratic action, including eigensystem error.

    A componentwise residual bound cannot hide a score in an exactly zero
    matrix row behind the magnitude of unrelated, resolved rows.  The gamma
    count covers the matrix action, radial norm/division and residual assembly.
    """
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        force = np.zeros_like(beta)
        if threshold > 0.0:
            norm = _safe_norm(beta)
            if not np.isfinite(norm):
                return False
            if norm == 0.0:
                # At zero the radial subgradient is a ball.  Its nearest
                # point to rhs certifies the possibly rounded activity test.
                rhs_norm = _safe_norm(rhs)
                if not np.isfinite(rhs_norm):
                    return False
                if rhs_norm > 0.0:
                    force = min(threshold, rhs_norm) * (rhs / rhs_norm)
            else:
                force = threshold * (beta / norm)
        residual = system @ beta + force - rhs
        action_scale = np.abs(system) @ np.abs(beta) + np.abs(force) + np.abs(rhs)
        allowance = _roundoff_gamma(2 * len(beta) + 8) * action_scale
    return bool(
        np.all(np.isfinite(residual))
        and np.all(np.isfinite(allowance))
        and np.all(np.abs(residual) <= allowance)
    )


def _solve_radial_block(
    eigensystem: tuple[NDArray, NDArray, float, NDArray],
    rhs: NDArray,
    threshold: float,
) -> NDArray:
    """Solve the radial KKT equation in whole-quadratic normalized units."""
    eigenvalues, eigenvectors, scale, system = eigensystem
    if not np.isfinite(threshold) or threshold < 0.0 or not np.all(np.isfinite(rhs)):
        raise np.linalg.LinAlgError("nonfinite or invalid radial subproblem")
    if _safe_norm(rhs) <= threshold:
        return np.zeros_like(rhs)
    if scale == 0.0:
        raise np.linalg.LinAlgError("unbounded radial subproblem with zero curvature")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scaled_rhs = rhs / scale
        projected = eigenvectors.T @ scaled_rhs
        threshold = float(np.divide(threshold, scale))
    if not np.all(np.isfinite(projected)) or not np.isfinite(threshold):
        raise np.linalg.LinAlgError("nonfinite normalized radial subproblem")
    rhs_norm = _safe_norm(scaled_rhs)
    norm_allowance = _roundoff_gamma(2 * len(rhs) + 8) * rhs_norm
    if np.isfinite(rhs_norm) and rhs_norm - threshold <= norm_allowance:
        # Normalizing and projecting can erase the last ulp of an active
        # norm margin.  Certify zero against the original normalized RHS
        # instead of asking a rounded root equation for an infinite bracket.
        zero = np.zeros_like(rhs)
        if _radial_action_is_compatible(system, zero, scaled_rhs, threshold):
            return zero
    null = eigenvalues == 0.0
    null_norm = _safe_norm(projected[null])
    if null_norm != 0.0 and null_norm >= threshold:
        # Computed null eigenvectors need not annihilate a compatible RHS
        # exactly.  Certify against the original normalized matrix before
        # discarding any such component; a projection-dot error bound alone
        # would miss errors in the eigenvectors themselves.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            range_beta = eigenvectors[:, ~null] @ (projected[~null] / eigenvalues[~null])
        if _radial_action_is_compatible(system, range_beta, scaled_rhs, 0.0):
            projected[null] = 0.0
            null_norm = 0.0
    if null_norm > threshold:
        raise np.linalg.LinAlgError("unbounded radial subproblem in the quadratic null space")
    if threshold > 0.0 and null_norm == threshold:
        raise np.linalg.LinAlgError("radial subproblem has no finite minimizer")
    if len(eigenvalues) == 1:
        numerator = np.sign(projected[0]) * max(abs(float(projected[0])) - threshold, 0.0)
        with np.errstate(over="ignore"):
            result = eigenvectors[:, 0] * (numerator / eigenvalues[0])
    elif threshold == 0.0:
        inverse = np.divide(
            projected,
            eigenvalues,
            out=np.zeros_like(projected),
            where=eigenvalues > 0.0,
        )
        result = eigenvectors @ inverse
    else:

        def root(rho: float) -> float:
            if rho == 0.0:
                return null_norm - threshold
            # rho/(d+rho) lies in [0, 1].  Forming this ratio first avoids
            # overflowing the inverse or underflowing rho * norm(inverse).
            value = _safe_norm(projected * (rho / (eigenvalues + rho))) - threshold
            if not np.isfinite(value):
                raise np.linalg.LinAlgError("nonfinite radial root equation")
            return value

        upper = float(eigenvalues[-1])
        while root(upper) <= 0.0:
            if upper >= np.finfo(float).max / 2.0:
                raise np.linalg.LinAlgError("radial root has no finite bracket")
            upper *= 2.0
        rho = scipy.optimize.brentq(
            root,
            0.0,
            upper,
            xtol=np.nextafter(0.0, 1.0),
            rtol=4.0 * np.finfo(float).eps,
            maxiter=2048,
        )
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            result = eigenvectors @ (projected / (eigenvalues + rho))
    if not np.all(np.isfinite(result)):
        raise np.linalg.LinAlgError("nonfinite radial block solution")
    if np.any(null) and not _radial_action_is_compatible(system, result, scaled_rhs, threshold):
        raise np.linalg.LinAlgError("radial solution cannot be certified against its quadratic")
    return result


def _composite_kkt_violation(
    *,
    dm: DesignMatrix,
    state: _IRLSState,
    y: NDArray,
    weights: NDArray,
    family: Distribution,
    link: Link,
    offset: NDArray,
    groups: list[GroupSlice],
    penalty: Penalty,
    S: NDArray | None,
    has_smooth_penalty: bool,
    L_groups: list[float] | None = None,
    curvature_weights: NDArray | None = None,
    tol: float = 1e-6,
    likelihood_rows: bool = False,
) -> float:
    """Return homogeneous proximal stationarity with represented-score roundoff.

    Zero is equivalent to the composite KKT equations for every penalty that
    implements the solver's proximal protocol.  The arithmetic allowance is
    for the represented working rows and smooth penalty, not uncertainty in
    likelihood derivatives.  Cached curvature must use these same weights.
    With ``likelihood_rows`` (a fit on the likelihood's rows,
    ``solvers.clip_rows``) every row the working clip holds is the
    likelihood's, about its unclipped predictor.
    """
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("composite stationarity tolerance must be finite and positive")
    n, p = dm.shape
    score_gamma = _roundoff_gamma(n + p + 4)
    intercept_gamma = _roundoff_gamma(n + 2)
    working_rows = coefficient_working_rows(
        distribution=family,
        link=link,
        y=y,
        mu=state.mu,
        eta=state.eta,
        sample_weight=weights,
        prefer_observed=False,
    )
    W = working_rows.weights
    z = working_rows.response
    origin = state.eta
    if likelihood_rows:
        W, z = likelihood_working_rows(
            family,
            link,
            y,
            weights,
            state.eta_unclipped,
            state.eta,
            state.mu,
            W,
            z,
            observed=True,
            settles=True,
        )
        origin = state.eta_unclipped
    working_residual = z - origin
    weights_changed = (
        L_groups is None or curvature_weights is None or not np.array_equal(W, curvature_weights)
    )
    # A dense column's score and curvature are read about its working mean
    # (issue #430): raw, a large column offset hides an unresolved slope.  The
    # intercept is unpenalized, so at stationarity centred and raw scores agree.
    weighted_residual = W * working_residual
    dense_centring = _dense_group_centring(dm, groups, W, working_residual)
    if dense_centring is None:
        loss_gradient = -dm.rmatvec(weighted_residual)
        if weights_changed:
            L_groups, _ = _compute_group_hessians(
                list(dm.group_matrices),
                W,
                groups if has_smooth_penalty else None,
                S if has_smooth_penalty else None,
            )
    else:
        residual_total = float(np.sum(weighted_residual))
        loss_gradient = np.zeros(p, dtype=np.float64)
        for gm, group, centring in zip(dm.group_matrices, groups, dense_centring, strict=True):
            if centring is None:
                loss_gradient[group.sl] = -gm.rmatvec(weighted_residual)
            else:
                loss_gradient[group.sl] = -(centring[4] - centring[2] * residual_total)
        if weights_changed:
            L_groups, _ = _compute_group_hessians(
                list(dm.group_matrices),
                W,
                groups if has_smooth_penalty else None,
                S if has_smooth_penalty else None,
                centring=dense_centring,
            )
        else:
            assert L_groups is not None
            L_groups = list(L_groups)
            for index, (group, centring) in enumerate(zip(groups, dense_centring, strict=True)):
                if centring is None:
                    continue
                hessian = 0.5 * (centring[3] + centring[3].T)
                if has_smooth_penalty and S is not None:
                    hessian = hessian + S[group.sl, group.sl]
                L_groups[index] = _block_lipschitz(hessian)
    assert L_groups is not None
    if has_smooth_penalty:
        assert S is not None
        smooth_gradient = loss_gradient + S @ state.beta
    else:
        smooth_gradient = loss_gradient

    with np.errstate(over="ignore", invalid="ignore"):
        intercept_residual = abs(float(np.sum(W * working_residual)))
        intercept_scale = float(np.sum(W * (np.abs(z) + np.abs(origin))))
        root_w = np.sqrt(W)
        response_norm = _safe_norm(root_w * z) + _safe_norm(root_w * origin)
    if not np.isfinite(response_norm) or not np.all(np.isfinite(smooth_gradient)):
        return float("inf")
    max_violation = _stationarity_ratio(
        intercept_residual,
        intercept_scale,
        intercept_gamma * intercept_scale,
        tol,
    )
    for group, L_g in zip(groups, L_groups, strict=True):
        if not np.isfinite(L_g) or L_g < 0.0:
            return float("inf")
        # An arbitrary positive step is valid for a structurally zero quadratic.
        # It must never replace a represented positive curvature.
        step_curvature = L_g if L_g > 0.0 else 1.0
        step = 1.0 / step_curvature
        if not np.isfinite(step):
            return float("inf")
        beta_g = state.beta[group.sl]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            u = smooth_gradient[group.sl] / step_curvature
            candidate = penalty.prox_group(beta_g - u, group, step)
            d = beta_g - candidate
            penalty_force = d - u
        if not all(np.all(np.isfinite(value)) for value in (u, candidate, d, penalty_force)):
            return float("inf")
        beta_norm, candidate_norm, u_norm = map(_safe_norm, (beta_g, candidate, u))
        scale = max(beta_norm, candidate_norm, u_norm, _safe_norm(penalty_force))
        # || |X_g|' W (|z| + |eta|) || <= sqrt(k_g L_g) R, since
        # each weighted column norm is bounded by sqrt(L_g).
        bound = (
            _positive_product_ratio(math.sqrt(group.size), response_norm, math.sqrt(L_g))
            if L_g > 0.0
            else 0.0
        )
        if has_smooth_penalty:
            assert S is not None
            with np.errstate(over="ignore", invalid="ignore"):
                bound += _safe_norm(np.abs(S[group.sl, :]) @ np.abs(state.beta)) / step_curvature
        allowance = score_gamma * bound
        allowance += _roundoff_gamma(group.size + 5) * (beta_norm + candidate_norm + u_norm)
        max_violation = max(
            max_violation,
            _stationarity_ratio(_safe_norm(d), scale, allowance, tol),
        )
    return max_violation


def _add_selection_local_curvature(
    *,
    curvature: NDArray,
    penalty: Penalty,
    beta: NDArray,
    original_groups: list[GroupSlice],
    active_groups: list[GroupSlice],
) -> None:
    """Add exact built-in selection curvature on the active manifold.

    Ridge contributes its ordinary quadratic Hessian.  For a nonzero group
    lasso block, the Hessian of ``lambda * weight * ||beta_g||`` is the
    tangential projector ``lambda * weight / ||beta_g|| * (I - uu')``.
    ``GroupElasticNet`` adds both: ``(1 - alpha) * lambda`` on the diagonal
    and the projector scaled by ``alpha``.  This is the geometry of the
    general-design group-lasso degrees of freedom.  The check is on exact
    type, so other penalties and subclasses of these three add nothing.
    """
    width = sum(group.size for group in active_groups)
    if curvature.shape != (width, width):
        raise ValueError("selection curvature matrix does not match active groups")
    if type(penalty) not in (Ridge, GroupLasso, GroupElasticNet):
        return

    lam = float(penalty.lambda1 or 0.0)
    if lam == 0.0:
        return
    for original, active in zip(original_groups, active_groups, strict=True):
        if not penalty_targets_group(penalty, original):
            continue
        block = curvature[active.sl, active.sl]
        if type(penalty) is Ridge:
            block[np.diag_indices_from(block)] += lam
            continue

        if type(penalty) is GroupElasticNet:
            elastic_net = cast(GroupElasticNet, penalty)
            radial_fraction = float(elastic_net.alpha)
            ridge_fraction = 1.0 - radial_fraction
            if ridge_fraction != 0.0:
                block[np.diag_indices_from(block)] += lam * ridge_fraction
        else:
            radial_fraction = 1.0

        radial_scale = lam * radial_fraction * original.weight
        beta_group = np.asarray(beta[original.sl], dtype=np.float64)
        norm_group = float(np.linalg.norm(beta_group))
        if radial_scale == 0.0 or norm_group == 0.0:
            continue
        unit = beta_group / norm_group
        block += (radial_scale / norm_group) * (
            np.eye(original.size, dtype=np.float64) - np.outer(unit, unit)
        )


def _selected_penalty_rows(gms, groups, active, lambda2, components, penalty, beta):
    """The active smooth roots and the selection curvature on the fitted coefficients."""
    from functools import cache

    from superglm.inference.covariance import declared_penalty_factor
    from superglm.solvers.centered_system import penalty_factor

    smooth = declared_penalty_factor(gms, groups, active, lambda2, components)
    if (
        smooth is None
        or type(penalty) not in (Ridge, GroupLasso, GroupElasticNet)
        or not penalty.lambda1
    ):
        return smooth
    by_name = {group.name: group for group in groups}
    originals = [by_name[group.name] for group in active]

    @cache
    def rows():
        width = sum(group.size for group in active)
        local = np.zeros((width, width))
        _add_selection_local_curvature(
            curvature=local,
            penalty=penalty,
            beta=beta,
            original_groups=originals,
            active_groups=active,
        )
        return np.vstack((smooth(), penalty_factor(local)))

    return rows


def _selection_local_curvature_depends_on_beta(penalty: Penalty) -> bool:
    """Whether exact built-in inference curvature changes with coefficients."""
    lam = float(penalty.lambda1 or 0.0)
    if lam == 0.0:
        return False
    if type(penalty) is GroupLasso:
        return True
    if type(penalty) is GroupElasticNet:
        return float(cast(GroupElasticNet, penalty).alpha) != 0.0
    return False


def _fit_pirls_inner(
    dm: DesignMatrix,
    y: NDArray,
    weights: NDArray,
    family: Distribution,
    link: Link,
    groups: list[GroupSlice],
    penalty: Penalty,
    offset: NDArray,
    beta_init: NDArray | None = None,
    intercept_init: float | None = None,
    max_iter_outer: int = 100,
    max_iter_inner: int = 5,
    tol: float = 1e-6,
    active_set: bool = False,
    lambda2: float | dict[str, float] = 0.0,
    record_diagnostics: bool = False,
    convergence: str = "deviance",
    trace_run: TraceRun | None = None,
    trace_basis_id: int | None = None,
    trace_purpose: str = "fit",
    separation: str = "warn",
    *,
    weight_semantics: str,
) -> PIRLSResult:
    """Single-pass PIRLS fit with a composite block-coordinate inner solver."""
    n, p = dm.shape
    beta = beta_init.copy() if beta_init is not None else np.zeros(p)
    # Always an empty list; only ``record_diagnostics`` decides whether rows are
    # appended and whether it is published on the result.
    iteration_log: list[IterationDiagnostics] = []
    objective_merit_scale = _irls_objective_scale(y=y, weights=weights, family=family)
    pair = pair_of(family, link)
    outside_link_domain = pair.link_domain_violation
    outside_mean_space = pair.mean_space_violation
    start_guards = tuple(g for g in (outside_mean_space, outside_link_domain) if g is not None)

    # Initialize intercept (cold start moves inside link/mean domain, using phase-one LP when needed;
    # warm start outside the domain is shifted inside the same way as irls_direct).
    start_lowered = False
    if intercept_init is not None:
        intercept = intercept_init
        if start_guards:
            base_eta = dm.matvec(beta) + offset if np.any(beta) else offset
            start_eta = intercept + base_eta
            if any(g(start_eta, weights) for g in start_guards):
                default_level = coefficient_initial_intercept(
                    distribution=family,
                    link=link,
                    y=y,
                    sample_weight=weights,
                )
                intercept = interior_start_intercept(
                    family,
                    link,
                    start_eta,
                    weights,
                    intercept,
                    level=default_level,
                    y=y,
                    base_eta=base_eta,
                    has_features=bool(dm.p > 0),
                )
                interior = interior_start(dm, offset, weights, family, link, beta, intercept)
                if interior is not None:
                    beta, intercept = interior
                start_lowered = outside_mean_space is not None
    else:
        intercept = coefficient_initial_intercept(
            distribution=family,
            link=link,
            y=y,
            sample_weight=weights,
        )
        if start_guards:
            orig_intercept = intercept
            base_eta = dm.matvec(beta) + offset if np.any(beta) else offset
            intercept = interior_start_intercept(
                family,
                link,
                intercept + base_eta,
                weights,
                intercept,
                level=intercept,
                y=y,
                base_eta=base_eta,
                has_features=bool(dm.p > 0),
            )
            interior = interior_start(dm, offset, weights, family, link, beta, intercept)
            if interior is not None:
                beta, intercept = interior
            start_lowered = outside_mean_space is not None and (
                interior is not None or intercept != orig_intercept
            )

    gms = list(dm.group_matrices)
    n_groups = len(groups)
    can_zero_groups = penalty_can_zero_groups(penalty)
    any_dense_group = any(type(gm) is DenseGroupMatrix for gm in gms)
    # As in irls_direct, beside a dense column the state is (alpha, beta) about the fixed prior-weighted centre c0, eta =
    # alpha + (X - 1 c0') beta + offset, and the raw intercept alpha - c0' beta
    # is only its reading.  ``intercept`` below is then that centred alpha.
    state_center = prior_weighted_centre(dm, weights) if any_dense_group else None
    # each dense group's rows about the outer iteration's working mean, formed
    # once per outer iteration and read by its block updates
    dense_rows = _dense_rows_buffer(dm, groups) if any_dense_group else None

    def working_residual(
        z_values: NDArray, beta_values: NDArray, intercept_value: float
    ) -> NDArray:
        """``z - eta``, ``eta = alpha + X beta + offset`` about the state centre when there is one.

        Without one the raw residual keeps its own order of operations, so a
        design with no dense column reproduces its fit bit for bit.
        """
        if state_center is None:
            return z_values - dm.matvec(beta_values) - intercept_value - offset
        return z_values - (intercept_value + centred_matvec(dm, beta_values, state_center) + offset)

    # The fitted composite objective is
    #   0.5 * D(beta) + 0.5 * beta' S beta + penalty.eval(beta).
    # Build S once so coefficient updates, line-search merit, and inference all
    # use the same matrix.  Keep a branch-free fast path for the common S=0
    # selection-only fit.
    if not _has_structural_smoothing_penalty(gms, groups, lambda2):
        S = None
    else:
        from superglm.reml.penalty_algebra import build_penalty_matrix

        S = build_penalty_matrix(gms, groups, lambda2, p)
    has_smooth_penalty = S is not None and bool(np.any(S))
    if not has_smooth_penalty:
        S = None

    t_total = time.perf_counter()
    t_lipschitz_total = 0.0
    t_inner_total = 0.0
    total_inner_iters = 0
    total_groups_skipped = 0

    trace_enabled = trace_run is not None and trace_run.enabled
    if trace_enabled and trace_basis_id is None:
        assert trace_run is not None
        trace_basis_id = trace_run.next_basis_id()
    resolved_lambdas: tuple[tuple[str, object], ...]
    if not trace_enabled:
        resolved_lambdas = ()
    elif isinstance(lambda2, dict):
        resolved_lambdas = tuple(
            [("selection", penalty.lambda1)]
            + [(f"smooth:{name}", float(value)) for name, value in sorted(lambda2.items())]
        )
    else:
        resolved_lambdas = (
            ("selection", penalty.lambda1),
            ("smooth", float(lambda2)),
        )

    def nonsmooth_merit(values: NDArray) -> float:
        """The selection penalty on the *merit* convention.

        The composite objective is ``0.5 * D + 0.5 * b' S b + penalty.eval(b)``
        and the merit tracked here is twice it, on the deviance scale, so the
        nonsmooth term enters at ``2 *``.  The recorded ``penalized_deviance``
        and the line search's merit delta share this closure so they agree on
        that factor.
        """
        return 2.0 * float(penalty.eval(values, groups))

    # Which rows the fit reads where the working clip holds a binomial row
    # (``solvers.clip_rows``).  A logit fit starts on the likelihood's rows
    # (``note_solve``).  Probit and cloglog start on the solver's clipped rows,
    # and an outer iteration that would converge on a row held against its
    # outcome moves them to the likelihood's, one way, so the iterations left
    # solve those: every held row's deviance, working weight and response are
    # then the likelihood's in its unclipped predictor, here and in the KKT test.
    clip_rows = ClipRows()
    note_solve(clip_rows, family, link)

    def likelihood_state_deviance(state: _IRLSState) -> float:
        return likelihood_deviance(
            family, link, y, weights, state.eta_unclipped, state.eta, state.mu, state.deviance
        )

    def evaluate_state(
        beta_values: NDArray,
        intercept_value: float,
        *,
        phase: str,
        outer_iteration: int,
        alpha: float | None = None,
        eta_unclipped: NDArray | None = None,
        centred_intercept: float | None = None,
    ) -> _IRLSState:
        if trace_enabled:
            assert trace_run is not None
            state_id = trace_run.next_state_id()
            evaluation_id = trace_run.next_evaluation_id()
        else:
            state_id = None
            evaluation_id = None
        if state_center is not None:
            # a state entering from raw coordinates (the start) is centred once
            shift = math.fsum(state_center * np.asarray(beta_values, dtype=np.float64))
            if centred_intercept is None:
                centred_intercept = float(intercept_value) + shift
            if eta_unclipped is None:
                eta_unclipped = (
                    centred_intercept + centred_matvec(dm, beta_values, state_center) + offset
                )
            intercept_value = centred_intercept - shift
        state = _evaluate_irls_state(
            dm,
            y,
            weights,
            family,
            link,
            offset,
            beta_values,
            intercept_value,
            eta_unclipped=eta_unclipped,
            state_id=state_id,
            evaluation_id=evaluation_id,
            basis_id=trace_basis_id,
            lambdas=resolved_lambdas,
        )
        if clip_rows.state == "likelihood":
            state = replace(state, deviance=likelihood_state_deviance(state))
        state = replace(
            state,
            penalized_deviance=float(
                state.deviance
                + (
                    float(state.beta @ S @ state.beta)
                    if has_smooth_penalty and S is not None
                    else 0.0
                )
                + nonsmooth_merit(state.beta)
            ),
        )
        if centred_intercept is not None:
            state = replace(state, centred_intercept=float(centred_intercept))
        if trace_enabled:
            assert trace_run is not None
            trace_run.emit_lazy(
                "evaluation",
                lambda: {
                    "state_id": state.state_id,
                    "evaluation_id": state.evaluation_id,
                    "solver": "pirls",
                    "phase": phase,
                    "outer_iteration": outer_iteration,
                    "trial_alpha": alpha,
                    "state_space": state.state_space,
                    "basis_id": state.basis_id,
                    "lambdas": state.lambdas,
                    "dispersion": state.dispersion,
                    "intercept": state.intercept,
                    "deviance": state.deviance,
                    "penalized_deviance": state.penalized_deviance,
                },
                channel="pirls",
                purpose=trace_purpose,
                authoritative=False,
            )
        return state

    def emit_state_commit(
        state: _IRLSState,
        *,
        outer_iteration: int,
        fit_converged: bool,
        convergence_criterion: str | None,
        convergence_value: float | None,
        termination_reason: TerminationReason | None,
    ) -> None:
        if not trace_enabled:
            return
        assert trace_run is not None
        trace_run.emit_lazy(
            "state_commit",
            lambda: {
                "state_id": state.state_id,
                "evaluation_id": state.evaluation_id,
                "solver": "pirls",
                "phase": "initial" if outer_iteration == 0 else "outer",
                "outer_iteration": outer_iteration,
                "state_space": state.state_space,
                "basis_id": state.basis_id,
                "lambdas": state.lambdas,
                "dispersion": state.dispersion,
                "intercept": state.intercept,
                "deviance": state.deviance,
                "penalized_deviance": state.penalized_deviance,
                "fit_converged": fit_converged,
                "convergence_criterion": convergence_criterion,
                "convergence_value": convergence_value,
                "convergence_tolerance": tol,
                "termination_reason": termination_reason,
            },
            channel="pirls",
            purpose=trace_purpose,
        )

    # Freeze the fit-entry state so every trial is evaluated from fixed endpoints.
    committed = evaluate_state(beta, intercept, phase="initial", outer_iteration=0)
    emit_state_commit(
        committed,
        outer_iteration=0,
        fit_converged=False,
        convergence_criterion=None,
        convergence_value=None,
        termination_reason=None,
    )
    objective_prev = committed.penalized_deviance
    if objective_prev is None or not np.isfinite(objective_prev):
        objective_prev = np.inf
    converged = False
    max_halving = 20  # max step-halving attempts per outer iteration
    # Declared, not bound: the loop's reason chain is checked against the shared
    # vocabulary at each assignment, so a reason this module gains has to be
    # added to ``TerminationReason`` before it can leave the loop.
    termination_reason: TerminationReason
    boundary_rows = 0
    clip_held_rows = 0
    for outer in range(max_iter_outer):
        t_outer_start = time.perf_counter()

        beta_prev = committed.beta
        intercept_prev = committed.intercept
        beta = committed.beta.copy()
        intercept = committed.centred_intercept if state_center is not None else committed.intercept

        # Current predictions are the complete retained snapshot.
        eta_unclipped = committed.eta_unclipped
        eta = committed.eta
        mu = committed.mu

        # Working weights and response (PIRLS)
        working_rows = coefficient_working_rows(
            distribution=family,
            link=link,
            y=y,
            mu=mu,
            eta=eta,
            sample_weight=weights,
            prefer_observed=False,
        )
        if outer == 0:
            inspect_initial_precision(groups, working_rows, eta_unclipped, link, weights)
        W = working_rows.weights
        z = working_rows.response
        if clip_rows.state == "likelihood":
            # A held row's metric is its observed information: Fisher's is near
            # zero on a row held against its outcome, where the block updates
            # would contract at the rate that mismatch sets.
            W, z = likelihood_working_rows(
                family,
                link,
                y,
                weights,
                eta_unclipped,
                eta,
                mu,
                W,
                z,
                observed=True,
                settles=True,
            )

        # A dense group is updated in coordinates centred about its exact pair
        # (issue #430), the intercept absorbing -(hi + lo)' d.  Raw, a column at
        # offset m with spread s would converge at only m^2 / (m^2 + s^2) per sweep.
        dense_centring = (
            _dense_group_centring(dm, groups, W, buffer=dense_rows) if any_dense_group else None
        )

        # Per-group Hessians and Lipschitz constants
        t0 = time.perf_counter()
        block_hessians = _build_group_hessians(
            gms,
            W,
            groups if has_smooth_penalty else None,
            S if has_smooth_penalty else None,
            centring=dense_centring,
        )
        if type(penalty) in (GroupLasso, GroupElasticNet):
            radial_penalty = cast(GroupLasso | GroupElasticNet, penalty)
            L_groups, radial_eigensystems = _radial_block_eigensystems(
                block_hessians,
                groups,
                radial_penalty,
            )
        elif type(penalty) is Ridge:
            radial_penalty = None
            # The exact Ridge branch does not use a scalar-gradient step.  A
            # cheap positive upper bound is sufficient for its later KKT map.
            L_groups = [float(np.linalg.norm(hessian, ord=np.inf)) for hessian in block_hessians]
            radial_eigensystems = None
        else:
            radial_penalty = None
            L_groups = [_block_lipschitz(hessian) for hessian in block_hessians]
            radial_eigensystems = None
        ridge_factors = (
            _ridge_block_factors(block_hessians, groups, penalty)
            if type(penalty) is Ridge
            else None
        )
        t_lipschitz_total += time.perf_counter() - t0

        # Initialize residual
        r = working_residual(z, beta, intercept)
        if has_smooth_penalty:
            assert S is not None
            S_beta = S @ beta
        else:
            S_beta = None

        # Active set: track which groups can be skipped.
        # A group is inactive if beta_g == 0 AND ||grad_g|| < lambda1 * w_g
        # (KKT optimality for zeroed group).  First inner iter is always
        # a full sweep; subsequent iters skip inactive groups.
        group_active = [True] * n_groups

        # Inner loop: proximal Newton block coordinate descent
        t_inner_start = time.perf_counter()
        for inner in range(max_iter_inner):
            # Periodic residual refresh to avoid float drift
            if inner > 0 and inner % 5 == 0:
                r = working_residual(z, beta, intercept)
                if has_smooth_penalty:
                    assert S is not None
                    S_beta = S @ beta

            beta_before = beta.copy()

            # Update intercept (closed form, unpenalised)
            delta_int: float = float(np.sum(W * r) / np.sum(W))
            intercept += delta_int
            r -= delta_int

            # BCD cycle over groups.  Generic penalties use a mathematically
            # coherent Euclidean proximal-gradient step.  Ridge uses the exact
            # conditional quadratic solve in the same dispatch.
            for gi, (gm, g, L_g) in enumerate(zip(gms, groups, L_groups, strict=True)):
                # Active set: skip groups confirmed inactive on previous sweep
                if active_set and inner > 0 and not group_active[gi]:
                    total_groups_skipped += 1
                    continue

                bg_old = beta[g.sl].copy()
                step_curvature = L_g if L_g > 0.0 else 1.0
                centring_g = dense_centring[gi] if dense_centring is not None else None

                if centring_g is None:
                    grad_g = -gm.rmatvec(W * r)
                else:
                    grad_g = -_centred_group_score(centring_g, W * r)
                if S_beta is not None:
                    grad_g = grad_g + S_beta[g.sl]

                if ridge_factors is not None:
                    ridge_gradient = grad_g.copy()
                    if penalty_targets_group(penalty, g):
                        ridge_gradient += float(penalty.lambda1 or 0.0) * bg_old
                    bg_new = bg_old - _solve_factored_block(
                        ridge_factors[gi],
                        ridge_gradient,
                    )
                elif radial_eigensystems is not None:
                    assert radial_penalty is not None
                    lam = float(radial_penalty.lambda1 or 0.0)
                    if not penalty_targets_group(radial_penalty, g):
                        threshold = 0.0
                    elif type(radial_penalty) is GroupLasso:
                        threshold = lam * g.weight
                    else:
                        elastic_net = cast(GroupElasticNet, radial_penalty)
                        threshold = lam * elastic_net.alpha * g.weight
                    block_rhs = block_hessians[gi] @ bg_old - grad_g
                    bg_new = _solve_radial_block(
                        radial_eigensystems[gi],
                        block_rhs,
                        threshold,
                    )
                else:
                    step_g = 1.0 / step_curvature
                    bg_cand = bg_old - grad_g / step_curvature
                    bg_new = penalty.prox_group(bg_cand, g, step_g)

                d = bg_new - bg_old
                if np.any(d != 0):
                    if centring_g is None:
                        r -= gm.matvec(d)
                    else:
                        # eta moves by X~ d = (X - 1 c0') d - (hi - c0 + lo)' d:
                        # hi - c0 is exact (Sterbenz) beside the state centre
                        _, hi_g, lo_g = centring_g[:3]
                        assert state_center is not None
                        r -= _centred_group_step(centring_g, d)
                        intercept -= math.fsum(
                            np.concatenate(((hi_g - state_center[g.sl]) * d, lo_g * d))
                        )
                    beta[g.sl] = bg_new
                    if S_beta is not None:
                        assert S is not None
                        S_beta += S[:, g.sl] @ d

                # Active set: check KKT for zeroed groups after the update
                if active_set:
                    if not np.any(bg_new != 0.0):
                        # A zero block is inactive exactly when it is a fixed
                        # point of the penalty's own proximal operator.  This
                        # works for group, sparse-group, elastic-net, and custom
                        # penalties without duplicating their subgradients.
                        if centring_g is None:
                            grad_after = -gm.rmatvec(W * r)
                        else:
                            grad_after = -_centred_group_score(centring_g, W * r)
                        if S_beta is not None:
                            grad_after = grad_after + S_beta[g.sl]
                        zero_probe = penalty.prox_group(
                            -grad_after / step_curvature,
                            g,
                            1.0 / step_curvature,
                        )
                        group_active[gi] = bool(np.any(zero_probe != 0.0))
                    else:
                        group_active[gi] = True

            # Check inner convergence
            change: float = float(np.max(np.abs(beta - beta_before)))
            if change < tol * 0.01:
                break

        inner_iters = inner + 1
        total_inner_iters += inner_iters
        t_inner_total += time.perf_counter() - t_inner_start

        proposal = evaluate_state(
            beta,
            intercept,
            phase="proposal",
            outer_iteration=outer + 1,
            alpha=1.0,
            centred_intercept=intercept if state_center is not None else None,
        )
        trial_cache: dict[float, _IRLSState] = {1.0: proposal}
        trial_directions: tuple[NDArray, float, NDArray] | None = None

        def evaluate_trial(alpha: float) -> _IRLSState:
            nonlocal trial_directions
            if trial_directions is None:
                trial_directions = (
                    proposal.beta - committed.beta,
                    (
                        proposal.centred_intercept - committed.centred_intercept
                        if state_center is not None
                        else proposal.intercept - committed.intercept
                    ),
                    proposal.eta_unclipped - committed.eta_unclipped,
                )
            beta_direction, intercept_direction, eta_direction = trial_directions
            beta_trial = committed.beta + alpha * beta_direction
            base_intercept = (
                committed.centred_intercept if state_center is not None else committed.intercept
            )
            intercept_trial = base_intercept + alpha * intercept_direction
            eta_trial = committed.eta_unclipped + alpha * eta_direction
            candidate = evaluate_state(
                beta_trial,
                intercept_trial,
                phase="line_search_trial",
                outer_iteration=outer + 1,
                alpha=alpha,
                eta_unclipped=eta_trial,
                centred_intercept=intercept_trial if state_center is not None else None,
            )
            trial_cache[alpha] = candidate
            return candidate

        active_guards = tuple(g for g in (outside_mean_space, outside_link_domain) if g is not None)
        rep_rejected = False

        def _pirls_invalid_state(candidate: _IRLSState) -> bool:
            nonlocal rep_rejected
            for guard in active_guards:
                if guard(candidate.eta_unclipped, weights):
                    return True
                if published_predictor_violates(
                    guard, family, link, dm, offset, weights, candidate
                ):
                    rep_rejected = True
                    return True
            return False

        mean_space_active = outside_mean_space is not None and not outside_mean_space(
            committed.eta_unclipped, weights
        )

        def _pirls_first_halving() -> int:
            return mean_space_first_halving(
                committed=committed,
                proposal=proposal,
                weights=weights,
                family=family,
                link=link,
            )

        def _pirls_extended_halving() -> int:
            budget = max(
                _poisson_sqrt_halving_budget(
                    committed=committed,
                    proposal=proposal,
                    y=y,
                    weights=weights,
                    family=family,
                    link=link,
                    default=max_halving,
                ),
                _link_domain_halving_budget(
                    committed=committed,
                    proposal=proposal,
                    weights=weights,
                    family=family,
                    link=link,
                    default=max_halving,
                ),
            )
            if mean_space_active and start_lowered:
                budget = max(
                    budget,
                    _mean_space_halving_budget(
                        committed=committed,
                        proposal=proposal,
                        weights=weights,
                        family=family,
                        link=link,
                        default=max_halving,
                    ),
                )
            return budget

        decision = _select_irls_trial(
            committed=committed,
            proposal=proposal,
            evaluate_state=evaluate_trial,
            max_halving=max_halving,
            extended_max_halving=_pirls_extended_halving,
            merit_scale=objective_merit_scale,
            merit_delta=lambda candidate, base: _stable_penalized_deviance_delta(
                candidate,
                base,
                S,
                nonsmooth_penalty=nonsmooth_merit,
                deviance_delta=unclipped_binomial_deviance_delta(
                    family, link, y, weights, candidate.eta_unclipped, base.eta_unclipped
                ),
            ),
            # each active domain is convex: halving from a state inside it stays inside
            invalid_state=_pirls_invalid_state if active_guards else None,
            first_halving=_pirls_first_halving if mean_space_active else None,
            # The bound also covers the composite step (Sun & Tran-Dinh 2019, section 5,
            # proximal Newton): the selection penalty is convex, so taking a fraction of the
            # step preserves at least that fraction of the penalty's decrease. Passed only
            # for a canonical pair, because this proximal BCD route uses Fisher working rows.
            damped_step=damped_newton_step(
                pair.newton_self_concordance if pair.fisher_equals_observed else None,
                weights,
                W,
                committed,
                proposal,
                lambda move: np.zeros_like(move) if S is None else S @ move,
            ),
        )
        retained = committed if decision.step_rejected else trial_cache[decision.alpha]
        representability_guard_rejected = bool(
            rep_rejected
            or (
                (decision.step_halvings > 0 or decision.step_rejected)
                and declared_eta_domain(link) is not None
                and bool(
                    np.any(
                        published_representability_rows(
                            link,
                            dm,
                            offset,
                            weights,
                            retained.beta,
                            retained.intercept,
                            eta_unclipped=retained.eta_unclipped,
                            centred_intercept=retained.centred_intercept,
                            factor=2.0,
                        )
                    )
                )
            )
        )
        beta = retained.beta.copy()
        intercept = retained.intercept
        eta_new_unclipped = retained.eta_unclipped
        eta_new = retained.eta
        mu_new = retained.mu
        dev = retained.deviance
        objective = retained.penalized_deviance
        if objective is None:  # pragma: no cover - PIRLS always attaches it
            objective = dev
        n_halvings = decision.step_halvings
        step_rejected = decision.step_rejected
        objective_relative_change = _irls_objective_relative_change(
            objective=objective,
            previous=objective_prev,
            objective_scale=objective_merit_scale,
        )

        convergence_criterion = convergence
        kkt_violation: float | None = None
        if step_rejected or not np.isfinite(dev):
            convergence_value = float("inf")
            iteration_converged = False
        elif convergence == "coefficients":
            coef_change = float(np.max(np.abs(beta - beta_prev) / np.maximum(1.0, np.abs(beta))))
            convergence_value = max(
                coef_change,
                abs(intercept - intercept_prev) / max(1.0, abs(intercept)),
            )
            iteration_converged = convergence_value < tol
        else:
            convergence_value = objective_relative_change
            iteration_converged = convergence_value < tol

        # Objective or coefficient stagnation is necessary but not sufficient
        # for a composite fit.  Before accepting convergence, enforce the
        # proximal fixed-point form of the KKT equations on the retained state.
        if iteration_converged:
            kkt_violation = _composite_kkt_violation(
                dm=dm,
                state=retained,
                y=y,
                weights=weights,
                family=family,
                link=link,
                offset=offset,
                groups=groups,
                penalty=penalty,
                S=S,
                has_smooth_penalty=has_smooth_penalty,
                L_groups=L_groups,
                curvature_weights=W,
                tol=tol,
                likelihood_rows=clip_rows.state == "likelihood",
            )
            convergence_value = max(convergence_value, kkt_violation)
            iteration_converged = convergence_value < tol

        if iteration_converged and representability_guard_rejected:
            iteration_converged = False
            step_rejected = True

        # A state that would stop with rows at the mean-space or predictor-clip
        # boundary is not an interior mode (#431). Check whenever the loop would
        # finish (converged, step_rejected, or max_iter) so penalized fits never
        # report ``step_rejected`` with zero boundary rows.
        boundary_rows = 0
        rep_boundary_rows = 0
        will_stop = iteration_converged or step_rejected or outer + 1 == max_iter_outer
        if will_stop and np.isfinite(dev):
            boundary_rows = mean_space_boundary_rows(family, link, retained.eta_unclipped, weights)
            if representability_guard_rejected and not iteration_converged:
                rep_boundary_rows = int(
                    np.count_nonzero(
                        published_representability_rows(
                            link,
                            dm,
                            offset,
                            weights,
                            beta,
                            intercept,
                            eta_unclipped=retained.eta_unclipped,
                            centred_intercept=retained.centred_intercept,
                            factor=2.0,
                        )
                    )
                )
            if boundary_rows or rep_boundary_rows:
                boundary_rows = max(boundary_rows, rep_boundary_rows)
                iteration_converged = False
        # Nor is one on the working rows that holds a binomial row against its
        # outcome at the clip, where that row's score is not the likelihood's
        # (``solvers.clip_rows``).  With tail rows float64 can hold there and an
        # iteration left, the fit moves to the likelihood's rows and carries on
        # from this state; otherwise the stop is the clip's.
        clip_held_rows = 0
        moved_to_likelihood = False
        exiting_loop = iteration_converged or step_rejected or outer + 1 == max_iter_outer
        if exiting_loop and clip_rows.state == "working":
            clip_held_rows = count_held_against(
                family, link, y, weights, retained.eta_unclipped, retained.eta, retained.mu
            )
            moved_to_likelihood = bool(
                iteration_converged
                and clip_held_rows
                and outer + 1 < max_iter_outer
                and pair_of(family, link).tail_rows
                and np.isfinite(likelihood_state_deviance(retained))
            )
            if moved_to_likelihood:
                clip_held_rows = 0
            iteration_converged = iteration_converged and not (
                clip_held_rows or moved_to_likelihood
            )

        if not np.isfinite(dev):
            termination_reason = "nonfinite_deviance"
        elif boundary_rows:
            termination_reason = "mean_space_boundary"
            logger.info(
                "  PIRLS: %d row(s) at the boundary of the family's mean space; "
                "the penalized maximum is constrained, fit is not converged.",
                boundary_rows,
            )
        elif clip_held_rows:
            termination_reason = "clip_held"
        elif step_rejected:
            termination_reason = "step_rejected"
        elif iteration_converged:
            termination_reason = "converged"
        elif outer + 1 == max_iter_outer:
            termination_reason = "max_iter"
        else:
            termination_reason = "continue"

        if trace_enabled:
            assert trace_run is not None
            trace_run.emit_lazy(
                "step_decision",
                lambda: {
                    "solver": "pirls",
                    "outer_iteration": outer + 1,
                    "base_state_id": committed.state_id,
                    "proposal_state_id": proposal.state_id,
                    "committed_state_id": retained.state_id,
                    "accepted_alpha": decision.alpha,
                    "step_halvings": decision.step_halvings,
                    "trials_attempted": decision.trials_attempted,
                    "step_rejected": decision.step_rejected,
                    "fit_converged": iteration_converged,
                    "convergence_criterion": convergence_criterion,
                    "convergence_value": convergence_value,
                    "kkt_violation": kkt_violation,
                    "convergence_tolerance": tol,
                    "termination_reason": termination_reason,
                },
                channel="pirls",
                purpose=trace_purpose,
            )
        emit_state_commit(
            retained,
            outer_iteration=outer + 1,
            fit_converged=iteration_converged,
            convergence_criterion=convergence_criterion,
            convergence_value=convergence_value,
            termination_reason=termination_reason,
        )
        if n_halvings:
            logger.info(
                "  PIRLS outer=%d: accepted step fraction %.5g after %d halvings, dev=%.2e",
                outer + 1,
                decision.alpha,
                n_halvings,
                dev,
            )

        # Warn on extreme working weight range (helps diagnose bad data)
        # A logit fit measures the range and ratio on the guarded rows, as
        # irls_direct does (``_IRLSDirectFit._working``): the separation
        # backstop's bar was set on them, not on likelihood or settled weights.
        rated_weights = working_rows.weights if pair.starts_on_tail_rows else W
        positive_w_min, positive_w_max, w_ratio = _positive_working_weight_stats(rated_weights)
        if w_ratio > 1e12:
            logger.debug(
                f"PIRLS outer={outer + 1}: extreme W ratio {w_ratio:.1e} "
                f"(positive W range [{positive_w_min:.2e}, {positive_w_max:.2e}])"
            )

        # Record per-iteration diagnostics
        if record_diagnostics:
            top_idx, bot_idx = _extreme_weight_indices(W)
            # Each extremum below is reported under two field names and, for
            # the eta pairs, also decides the clipping flag.  Bind once: these
            # are O(n) passes over arrays nothing here mutates.
            w_min = float(W.min())
            w_max = float(W.max())
            eta_min = float(np.min(eta_new))
            eta_max = float(np.max(eta_new))
            eta_min_unclipped = float(np.min(eta_new_unclipped))
            eta_max_unclipped = float(np.max(eta_new_unclipped))
            working_eta_min = float(np.min(eta))
            working_eta_max = float(np.max(eta))
            working_eta_min_unclipped = float(np.min(eta_unclipped))
            working_eta_max_unclipped = float(np.max(eta_unclipped))
            working_eta_clipped = bool(
                working_eta_min_unclipped < working_eta_min
                or working_eta_max_unclipped > working_eta_max
            )
            eta_clipped = bool(eta_min_unclipped < eta_min or eta_max_unclipped > eta_max)
            iteration_log.append(
                IterationDiagnostics(
                    iteration=outer + 1,
                    deviance=dev,
                    w_min=w_min,
                    w_max=w_max,
                    w_ratio=w_ratio,
                    mu_min=float(mu_new.min()),
                    mu_max=float(mu_new.max()),
                    eta_min=eta_min,
                    eta_max=eta_max,
                    intercept=intercept,
                    step_halvings=n_halvings,
                    top_w_indices=top_idx,
                    bottom_w_indices=bot_idx,
                    raw_w_min=w_min,
                    raw_w_max=w_max,
                    raw_w_ratio=w_ratio,
                    eta_min_unclipped=eta_min_unclipped,
                    eta_max_unclipped=eta_max_unclipped,
                    eta_clipped=eta_clipped,
                    working_mu_min=float(mu.min()),
                    working_mu_max=float(mu.max()),
                    working_eta_min=working_eta_min,
                    working_eta_max=working_eta_max,
                    working_eta_min_unclipped=working_eta_min_unclipped,
                    working_eta_max_unclipped=working_eta_max_unclipped,
                    working_eta_clipped=working_eta_clipped,
                    step_rejected=step_rejected,
                    trials_attempted=decision.trials_attempted,
                    accepted_alpha=decision.alpha,
                    base_state_id=committed.state_id,
                    proposal_state_id=proposal.state_id,
                    committed_state_id=retained.state_id,
                    evaluation_id=retained.evaluation_id,
                    state_space=retained.state_space,
                    basis_id=retained.basis_id,
                    convergence_criterion=convergence_criterion,
                    convergence_value=convergence_value,
                    convergence_tolerance=tol,
                    termination_reason=termination_reason,
                )
            )

        t_outer_elapsed = time.perf_counter() - t_outer_start
        logger.info(
            f"  outer={outer + 1:3d}  bcd_cycles={inner_iters:4d}  "
            f"dev={dev:12.1f}  "
            f"pdev_delta={objective_relative_change:10.2e}  "
            f"time={t_outer_elapsed:.3f}s"
        )

        if step_rejected:
            logger.warning(
                "PIRLS rejected all trial steps at outer=%d; restored committed state "
                "(committed dev=%.6g, proposal dev=%.6g, committed pdev=%.6g, "
                "proposal pdev=%.6g, trials=%s)",
                outer + 1,
                committed.deviance,
                proposal.deviance,
                committed.penalized_deviance,
                proposal.penalized_deviance,
                {
                    alpha: (state.deviance, state.penalized_deviance)
                    for alpha, state in trial_cache.items()
                },
            )
            break

        if not np.isfinite(dev):
            logger.warning(f"PIRLS non-finite deviance at outer={outer + 1}: dev={dev:.2e}")
            break

        if boundary_rows or clip_held_rows:
            break
        if iteration_converged:
            converged = True
            break
        committed = retained
        objective_prev = objective
        if moved_to_likelihood:
            note_held_against(clip_rows)
            # the same state on the likelihood's rows: the base of the iterations left
            committed = evaluate_state(
                retained.beta,
                retained.intercept,
                phase="initial",
                outer_iteration=outer + 1,
                eta_unclipped=retained.eta_unclipped,
                centred_intercept=retained.centred_intercept,
            )
            objective_prev = committed.penalized_deviance

    t_elapsed = time.perf_counter() - t_total
    logger.info(
        f"  PIRLS done: {outer + 1} outer iters, {total_inner_iters} total BCD cycles, "
        f"{t_elapsed:.2f}s total"
    )

    if outside_link_domain is not None:
        published_eta = dm.matvec(beta) + intercept + offset if state_center is None else None
        if outside_link_domain(eta_new_unclipped, weights) or (
            published_eta is not None and outside_link_domain(published_eta, weights)
        ):
            converged = False
            termination_reason = "link_domain_infeasible"

    # Runtime separation backstop (issue #341): a predictor pinned at the link's
    # overflow guard, or an exhausted budget with a frozen objective, under an
    # exploded weight range, marks a coefficient drifting to infinity
    # (``separation.runtime_finding``).  Recorded on the returned state, and
    # warned or refused here under "warn" or "error", as irls_direct does.
    separation_message, separation_groups = None, ()
    if separation != "ignore" and np.isfinite(dev):
        from superglm.diagnostics.separation import (
            STAGNANT_DEVIANCE_DELTA,
            SeparationError,
            SeparationWarning,
            runtime_finding,
        )

        finding = runtime_finding(
            dm,
            groups,
            beta,
            family=family,
            ratio=w_ratio,
            n_iter=outer + 1,
            exhausted_stagnant=(
                not converged
                # A mean-space boundary stop sits at a finite constrained
                # maximum, not a drift; 0.37.1 read it converged here, and the
                # direct solver runs its backstop before its demotion.
                and not boundary_rows
                # Only a real budget makes exhaustion-with-stagnation
                # evidence of a drift; warm-started micro-budget solves
                # exhaust theirs by construction (see irls_direct).
                and max_iter_outer >= 10
                and outer + 1 >= max_iter_outer
                and not step_rejected
                and objective_relative_change is not None
                and objective_relative_change < STAGNANT_DEVIANCE_DELTA
            ),
            eta=retained.eta,
            eta_unclipped=retained.eta_unclipped,
            weights=weights,
        )
        if finding is not None:
            separation_message, separation_groups = finding.message, finding.groups
        if separation_message is not None and separation == "error":
            raise SeparationError(separation_message)
        if separation_message is not None and separation == "warn":
            warnings.warn(separation_message, SeparationWarning, stacklevel=2)
    extra = ""
    if active_set:
        total_group_updates = total_inner_iters * n_groups
        extra = f"  groups_skipped={total_groups_skipped}/{total_group_updates}"
    logger.info(
        f"  Breakdown: group_lipschitz={t_lipschitz_total:.2f}s  bcd_cycles={t_inner_total:.2f}s"
        + extra
    )

    # Selection is derived from the final retained coefficients.  A proposal
    # may have been step-halved or rejected, so its proximal state is not an
    # accepted source of rank and inference metadata.
    group_selected = [
        not can_zero_groups
        or not penalty_targets_group(penalty, group)
        or bool(np.any(beta[group.sl] != 0.0))
        for group in groups
    ]
    selected_columns_list: list[int] = []
    selected_groups: list[GroupSlice] = []
    selected_original_groups: list[GroupSlice] = []
    selected_gms: list[GroupMatrix] = []
    selected_group_names: list[str] = []
    selected_offset = 0
    for is_selected, gm, group in zip(group_selected, gms, groups, strict=True):
        if not is_selected:
            continue
        selected_columns_list.extend(range(group.start, group.end))
        selected_group_names.append(group.name)
        selected_gms.append(gm)
        selected_original_groups.append(group)
        selected_groups.append(
            replace(group, start=selected_offset, end=selected_offset + group.size)
        )
        selected_offset += group.size

    selected_columns = np.asarray(selected_columns_list, dtype=int)
    selected_dm = DesignMatrix(selected_gms, n=n, p=len(selected_columns))
    if has_smooth_penalty:
        assert S is not None
        selected_penalty = S[np.ix_(selected_columns, selected_columns)]
    else:
        selected_penalty = np.zeros((len(selected_columns), len(selected_columns)))
    _add_selection_local_curvature(
        curvature=selected_penalty,
        penalty=penalty,
        beta=beta,
        original_groups=selected_original_groups,
        active_groups=selected_groups,
    )
    has_inference_curvature = bool(np.any(selected_penalty))

    final_working_rows = coefficient_working_rows(
        distribution=family,
        link=link,
        y=y,
        mu=mu_new,
        eta=eta_new,
        sample_weight=weights,
        prefer_observed=False,
    )
    W_final = final_working_rows.weights
    z_final = final_working_rows.response
    information_underflowed = False
    if pair_of(family, link).tail_rows:
        # the published rows read the likelihood's information where the clip holds a row
        W_final, z_final, information_underflowed = exported_working_rows(
            family, link, y, weights, eta_new_unclipped, eta_new, mu_new, W_final, z_final
        )
    centered = build_centered_system(
        dm=selected_dm,
        W=W_final,
        z_off=z_final - offset,
        penalty=selected_penalty,
    )
    # The certificates centre their rows exactly as the Gram did: a dense
    # column about its exact pair (issue #430), so both decide the same rank.
    centre, centre_lo = centered.centre_pair()
    penalty_rows = _selected_penalty_rows(
        gms, groups, selected_groups, lambda2, None, penalty, beta
    )
    # Unpenalized, the data rank is also the Hessian's, whose decomposition
    # the standard errors read: it keeps the full factor route.
    data_rank = decide_data_rank(
        centered.data_gram,
        lambda: decompose_factor(
            grouped_weighted_factor(
                selected_dm,
                W_final,
                center=centre,
                center_lo=centre_lo,
            )
        ),
        project=lambda basis: grouped_projected_factor(
            selected_dm, W_final, basis, center=centre, center_lo=centre_lo
        ),
        structural=lambda: grouped_structural_nulls(
            selected_dm, W_final, center=centre, center_lo=centre_lo
        ),
        rows=selected_dm.n,
        psd_by_construction=True,
        certify=not np.any(selected_penalty),
    )
    # Reusing ``data_rank`` cannot need certifying: unpenalized, it is either
    # a factor certificate or a Gram the predicate already accepted.
    augmented_rank = (
        data_rank
        if not np.any(selected_penalty)
        else decompose_gram_if_authoritative(centered.hessian, psd_by_construction=True)
    )
    if augmented_rank is None:
        certified = decompose_factor(
            grouped_augmented_factor(
                selected_dm,
                W_final,
                selected_penalty,
                center=centre,
                center_lo=centre_lo,
                smooth_factor=None if penalty_rows is None else penalty_rows(),
            )
        )
        augmented_rank = certified
    raw_gram, _, _, _ = centered.raw_weighted_moments()
    coefficient_rank = decompose_gram_if_authoritative(
        raw_gram + selected_penalty, psd_by_construction=True
    )
    if coefficient_rank is None:
        certified = decompose_factor(
            grouped_augmented_factor(
                selected_dm,
                W_final,
                selected_penalty,
                smooth_factor=None if penalty_rows is None else penalty_rows(),
            )
        )
        coefficient_rank = certified
    feature_edf = np.zeros(p)
    group_edf = {group.name: 0.0 for group in groups}

    if has_inference_curvature:
        selected_edf, selected_edf1, slope_edf, edf_rounding = influence_diagonals(
            augmented_rank,
            augmented_rank.pseudo_inverse(),
            centered.data_gram,
            centered.penalty,
            selected_dm.n,
            lambda: grouped_weighted_factor(
                selected_dm, W_final, center=centre, center_lo=centre_lo
            ),
            penalty_rows or (lambda: penalty_factor(centered.penalty)),
        )
        selected_edf[np.abs(selected_edf) < 100.0 * np.finfo(float).eps] = 0.0
        feature_edf[selected_columns] = selected_edf
        for selected_group, original_group in zip(
            selected_groups,
            selected_original_groups,
            strict=True,
        ):
            group_edf[original_group.name] = float(np.sum(selected_edf[selected_group.sl]))
    else:
        selected_edf1, slope_edf, edf_rounding = augmented_rank.solved_shares(), None, 0.0
        # Breheny & Huang (2009) group-lasso EDF.  ``p_g`` reads
        # ``GroupSlice.penalty_size``, as the ``sqrt(p_g)`` weight does.  The
        # per-column share divides by the emitted width, so the columns sum
        # back to ``df_group``.
        lam = penalty.lambda1 if penalty.lambda1 is not None else 0.0
        for is_selected, group in zip(group_selected, groups, strict=True):
            if not is_selected:
                continue
            norm_g = float(np.linalg.norm(beta[group.sl]))
            priced = group.penalty_size
            if not penalty_targets_group(penalty, group) or not can_zero_groups:
                df_group = float(priced)
            else:
                shrink = min(1.0, lam * group.weight / max(norm_g, 1e-300))
                df_group = float(priced - (priced - 1) * shrink)
            group_edf[group.name] = df_group
            feature_edf[group.sl] = df_group / group.size

    feature_edf1 = None
    if selected_edf1 is not None:
        feature_edf1 = np.zeros(p)
        feature_edf1[selected_columns] = selected_edf1
        feature_edf1.setflags(write=False)
    mean_x = np.zeros(p)
    mean_x[selected_columns] = centered.mean_x
    selected_columns.setflags(write=False)
    mean_x.setflags(write=False)
    feature_edf.setflags(write=False)
    rank_info = RankInfo(
        policy_version=SHARED_RANK_POLICY.version,
        coordinate_space="solver",
        selected_columns=selected_columns,
        selected_group_names=tuple(selected_group_names),
        sum_w=centered.sum_w,
        mean_x=mean_x,
        intercept_edf=1.0,
        data=data_rank,
        augmented=augmented_rank,
        coefficient=coefficient_rank,
        feature_edf=feature_edf,
        feature_edf1=feature_edf1,
        slope_edf=slope_edf,
        edf_rounding=edf_rounding,
        group_edf=group_edf,
        objective_loss=None,
        covariance_policy="rule_free",
    )
    p_eff = rank_info.total_edf

    # Standard errors read ``phi``: 1 for a family whose scale it fixes (Poisson,
    # binomial), as the direct solver publishes it. The Pearson numerator has the same
    # form under either weight contract -- both scale a row's squared residual by its
    # weight -- so only the denominator's likelihood size distinguishes them.
    if scale_is_known(family):
        phi, divisor_ratio = 1.0, None
    else:
        pearson_sum = pearson_chi2(distribution=family, y=y, mu=mu_new, sample_weight=weights)
        df_resid, divisor_ratio = training_divisor(
            weights,
            p_eff,
            lambda: hat_diagonal(selected_dm, W_final, augmented_rank.pseudo_inverse(), centered),
            weight_semantics=weight_semantics,
        )
        phi = pearson_sum / df_resid

    # The retained centred intercept and its centre, which prediction reads;
    # the raw ``intercept = alpha - c' beta`` cancels at a column's offset
    # (issue #430).  Proximal fits carry no ``centred_intercept_lo``.
    return PIRLSResult(
        beta=beta,
        intercept=intercept,
        n_iter=outer + 1,
        deviance=dev,
        converged=converged,
        phi=phi,
        pearson_divisor_ratio=divisor_ratio,
        effective_df=p_eff,
        edf_rounding=edf_rounding,
        iteration_log=iteration_log if record_diagnostics else None,
        rank_info=rank_info,
        state_id=retained.state_id,
        evaluation_id=retained.evaluation_id,
        state_space=retained.state_space,
        basis_id=retained.basis_id,
        termination_reason=termination_reason,
        centred_intercept=None if state_center is None else retained.centred_intercept,
        state_center=None if state_center is None else state_center.copy(),
        mean_space_boundary_rows=boundary_rows,
        mean_space_boundary_detail=(
            boundary_disclosure_detail(
                family,
                link,
                eta_new_unclipped,
                eta_new,
                weights,
                representability=bool(rep_boundary_rows),
            )
            if termination_reason in ("mean_space_boundary", "clip_held")
            else None
        ),
        clip_rows=published_rows(
            clip_rows, family, link, weights, eta_new_unclipped, eta_new, mu_new
        ),
        clip_held_rows=clip_held_rows if termination_reason == "clip_held" else 0,
        information_underflowed=information_underflowed,
        separation_message=separation_message,
        separation_groups=separation_groups,
    )


def _wrap_dense_X(X: NDArray, groups: list[GroupSlice]) -> DesignMatrix:
    """Wrap a dense NDArray into a DesignMatrix for backward compatibility."""
    n, p = X.shape
    gms: list[GroupMatrix] = [DenseGroupMatrix(X[:, g.sl]) for g in groups]
    return DesignMatrix(gms, n, p)


def fit_pirls(
    X: NDArray | DesignMatrix,
    y: NDArray,
    weights: NDArray,
    family: Distribution,
    link: Link,
    groups: list[GroupSlice],
    penalty: Penalty,
    offset: NDArray | None = None,
    beta_init: NDArray | None = None,
    intercept_init: float | None = None,
    max_iter_outer: int = 100,
    max_iter_inner: int = 5,
    tol: float = 1e-6,
    active_set: bool = False,
    lambda2: float | dict[str, float] = 0.0,
    record_diagnostics: bool = False,
    convergence: str = "deviance",
    trace_run: TraceRun | None = None,
    separation: str = "warn",
    *,
    weight_semantics: str,
) -> PIRLSResult:
    """Fit a penalised GLM via PIRLS with proximal Newton BCD.

    If the penalty has a flavor (e.g. Adaptive), a two-stage fit is performed:
    1. Fit with uniform weights → beta_init
    2. Flavor adjusts group weights based on beta_init
    3. Refit with adjusted weights (warm started from stage 1)

    ``separation`` governs the runtime separation backstop as in
    ``fit_irls_direct``: ``"warn"`` (default), ``"error"``, ``"ignore"``, or
    ``"record"``, under which the finding only rides on the result, for the
    fit that publishes it.
    """
    from superglm.diagnostics.separation import validate_solver_separation_mode

    validate_solver_separation_mode(separation)
    if max_iter_outer < 1:
        raise ValueError(f"max_iter_outer must be at least 1, got {max_iter_outer}")
    if max_iter_inner < 1:
        raise ValueError(f"max_iter_inner must be at least 1, got {max_iter_inner}")
    if isinstance(X, DesignMatrix):
        dm = X
        n = dm.n
    else:
        dm = _wrap_dense_X(X, groups)
        n = X.shape[0]

    if offset is None:
        offset = np.zeros(n)

    trace_basis_id = (
        trace_run.next_basis_id() if trace_run is not None and trace_run.enabled else None
    )

    # Stage 1: initial fit
    result = _fit_pirls_inner(
        dm,
        y,
        weights,
        family,
        link,
        groups,
        penalty,
        offset,
        beta_init,
        intercept_init,
        max_iter_outer,
        max_iter_inner,
        tol,
        active_set,
        lambda2=lambda2,
        record_diagnostics=record_diagnostics,
        convergence=convergence,
        trace_run=trace_run,
        trace_basis_id=trace_basis_id,
        trace_purpose="initial_flavor_fit" if penalty.flavor is not None else "fit",
        # A flavored stage-1 fit is discarded scaffolding; only the final
        # returned fit carries the separation backstop.
        separation="ignore" if penalty.flavor is not None else separation,
        weight_semantics=weight_semantics,
    )

    # Stage 2: if flavor, adjust weights and refit (warm-start both beta and intercept)
    if penalty.flavor is not None:
        adjusted_groups = penalty.flavor.adjust_weights(
            groups, result.beta, group_matrices=list(dm.group_matrices)
        )
        result = _fit_pirls_inner(
            dm,
            y,
            weights,
            family,
            link,
            adjusted_groups,
            penalty,
            offset,
            beta_init=result.beta,
            intercept_init=result.intercept,
            max_iter_outer=max_iter_outer,
            max_iter_inner=max_iter_inner,
            tol=tol,
            active_set=active_set,
            lambda2=lambda2,
            record_diagnostics=record_diagnostics,
            convergence=convergence,
            trace_run=trace_run,
            trace_basis_id=trace_basis_id,
            trace_purpose="adjusted_flavor_fit",
            separation=separation,
            weight_semantics=weight_semantics,
        )

    return result
