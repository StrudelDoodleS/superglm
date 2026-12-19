"""Newton endgame primitives for the smoothing loop.

Damped Newton on the exact LAML gradient in log lambda, stepping on the Hessian
terms that need no third or fourth likelihood derivative where they are positive
definite and the fit keeps more than half its penalty's curvature, and on the exact
Hessian otherwise: the step
(Wood, Pya and Säfken 2016 §3.1.2 diagonal preconditioning; an indefinite
active Hessian replaced by its absolute-eigenvalue modification, Gill, Murray
and Wright 1981 as Wood 2008 §3.4 applies it; the scalar path's proportional
cap), the damped-BFGS fallback (Nocedal and Wright 2006 §18.3, Powell damping
on the inverse update), the hand-off rule from the Fellner–Schall warm-up, and
the bracketed root search in ``tau = 1/lambda`` beyond the cap (Brent's method,
``scipy.optimize.brentq``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_solve
from scipy.optimize import brentq

from superglm.distributional._row_design import PredictorMatrix, bounded_predictor_matrices
from superglm.distributional.family import DistributionalFamily, FamilyLikelihoodPlan
from superglm.distributional.layout import StackedLayout
from superglm.distributional.results.iteration import (
    DistributionalEFSConfig,
    DistributionalEFSIteration,
)
from superglm.distributional.results.solver import (
    DenseSolverConfig,
    DenseSolverResult,
    _assessment_is_numerically_stationary,
)
from superglm.distributional.smoothing.authority import (
    _face_authority_config,
    _fit_endpoint_authority_stationary,
    _fit_fixed_state,
)
from superglm.distributional.smoothing.derivatives import (
    LamlDerivativeError,
    LamlDerivatives,
    LamlDerivativeWorkspace,
    LamlPassInputs,
    laml_derivatives,
    laml_pass_inputs,
)
from superglm.distributional.smoothing.endpoint_laml import _EndpointRows
from superglm.distributional.smoothing.evidence import _fresh_raw_evidence, _FreshRawEvidence
from superglm.distributional.smoothing.history import compact_coefficient_history
from superglm.distributional.smoothing.objective import (
    _complete_mapping,
    _laplace_objective,
    rank_matched_objectives,
)
from superglm.distributional.smoothing.penalty_face import PenaltyFace
from superglm.distributional.smoothing.penalty_geometry import _PenaltyEvaluationMemo
from superglm.distributional.solver.chunks import ChunkSize
from superglm.distributional.solver.solver import _DenseObservedReuseSession
from superglm.distributional.timing import FitPhaseRecorder, measure_phase
from superglm.reml.convergence import (
    FLAT_DIRECTION_FREEZE_FLOOR,
    evaluate_reml_candidate,
    freeze_flat_directions,
    project_reml_gradient,
)
from superglm.solvers._structured.arrow import Arrow, Matrix, is_positive_definite

#: EFS stop reasons after which the endgame takes over under ``outer="efs+newton"``.
HANDOFF_REASONS = frozenset(
    {
        "lambda_change",
        "objective_plateau",
        "practical_plateau",
        "objective_rejected",
        "max_iterations",
        "lambda_cap_unresolved",
    }
)
#: EFS stop reasons the endgame cannot improve on: nothing to estimate, or no
#: converged coefficient fit to differentiate at.
NO_HANDOFF_REASONS = frozenset(
    {"fixed_only", "coefficient_not_converged", "endpoint_revalidation_failed"}
)
BRACKET_WIDTH = 1.0e-3


def _finite_vector(values: NDArray, *, name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite vector")
    return array


def _finite_matrix(values: NDArray, *, name: str, size: int) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size, size) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite {size}-by-{size} matrix")
    return 0.5 * (array + array.T)


def _active_mask(active: NDArray, *, size: int) -> NDArray[np.bool_]:
    mask = np.asarray(active, dtype=bool)
    if mask.shape != (size,):
        raise ValueError("active must be a boolean mask with one entry per component")
    return mask


def _validated_cap(max_log_step: float) -> float:
    if (
        isinstance(max_log_step, bool)
        or not isinstance(max_log_step, int | float)
        or not math.isfinite(max_log_step)
        or max_log_step <= 0.0
    ):
        raise ValueError("max_log_step must be a finite positive float")
    return float(max_log_step)


def _capped(step: NDArray[np.float64], max_log_step: float) -> NDArray[np.float64]:
    """Proportional cap on the whole vector, as ``reml/direct.py`` applies it."""
    largest = float(np.max(np.abs(step), initial=0.0))
    if largest > max_log_step:
        step = step * (max_log_step / largest)
    return step


def _absolute_eigen(
    hessian: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Eigenvalues, eigenvectors and the absolute eigenvalues floored at ``1e-8`` of the largest."""
    values, vectors = np.linalg.eigh(0.5 * (hessian + hessian.T))
    floor = max(float(np.max(np.abs(values), initial=0.0)) * 1.0e-8, np.finfo(np.float64).tiny)
    return values, vectors, np.maximum(np.abs(values), floor)


def newton_direction(
    gradient: NDArray,
    hessian: NDArray,
    active: NDArray,
    *,
    max_log_step: float,
) -> tuple[NDArray[np.float64], float]:
    """Return the capped Newton step on the active set and the eigenvalue raise it needed.

    A positive definite active block is scaled by ``D = diag(|h_ii|^-1/2)``
    (WPS16 §3.1.2), factored by Cholesky and solved.  An indefinite one is
    replaced by ``Q |Lambda| Q'`` with the eigenvalues floored at ``1e-8`` of
    the largest (Gill, Murray and Wright 1981, as Wood 2008 §3.4 applies it to
    the smoothness criterion), so only its indefinite directions change and the
    step is a descent direction.  The step is capped proportionally; inactive
    components get a zero step.  The second value is the largest eigenvalue
    raise, ``0.0`` when the block was already positive definite.
    """
    g = _finite_vector(gradient, name="gradient")
    size = g.size
    h = _finite_matrix(hessian, name="hessian", size=size)
    mask = _active_mask(active, size=size)
    cap = _validated_cap(max_log_step)
    step = np.zeros(size, dtype=np.float64)
    index = np.flatnonzero(mask)
    if index.size == 0:
        return step, 0.0
    sub_gradient = g[index]
    sub_hessian = h[np.ix_(index, index)]
    scale = 1.0 / np.sqrt(np.maximum(np.abs(np.diag(sub_hessian)), np.finfo(np.float64).tiny))
    scaled = (scale[:, None] * sub_hessian) * scale[None, :]
    try:
        factor = np.linalg.cholesky(scaled)
    except np.linalg.LinAlgError:
        values, vectors, modified = _absolute_eigen(sub_hessian)
        direction = -(vectors @ ((vectors.T @ sub_gradient) / modified))
        raised = float(np.max(modified - values))
    else:
        solved = cho_solve((factor, True), scale * sub_gradient)
        direction = -(scale * solved)
        raised = 0.0
    if not np.all(np.isfinite(direction)):
        raise np.linalg.LinAlgError("the Newton direction is not finite")
    step[index] = direction
    return _capped(step, cap), raised


def bfgs_direction(
    gradient: NDArray,
    inverse_hessian: NDArray,
    active: NDArray,
    *,
    max_log_step: float,
) -> NDArray[np.float64]:
    """Capped quasi-Newton step ``-B g`` on the active set from an inverse-Hessian ``B``."""
    g = _finite_vector(gradient, name="gradient")
    size = g.size
    inverse = _finite_matrix(inverse_hessian, name="inverse_hessian", size=size)
    mask = _active_mask(active, size=size)
    cap = _validated_cap(max_log_step)
    step = np.zeros(size, dtype=np.float64)
    index = np.flatnonzero(mask)
    if index.size == 0:
        return step
    step[index] = -(inverse[np.ix_(index, index)] @ g[index])
    return _capped(step, cap)


def bfgs_update(
    inverse_hessian: NDArray,
    delta_rho: NDArray,
    delta_gradient: NDArray,
) -> NDArray[np.float64]:
    """Damped BFGS inverse update (Nocedal and Wright 2006, §18.3).

    With ``B = H^-1`` the current inverse approximation, Powell damping replaces
    the gradient change ``y`` by ``r = theta y + (1 - theta) B s`` where
    ``theta = 1`` when ``s'y >= 0.2 s'Bs`` and ``0.8 s'Bs / (s'Bs - s'y)``
    otherwise, so ``s'r >= 0.2 s'Bs > 0`` and the update stays positive
    definite; the update is skipped when ``s'r <= 1e-8 s'Bs`` after damping
    or when ``s'Bs`` is not positive.

    The pair is taken on the coordinates that moved. One held at a bound or
    frozen has ``s_k = 0``, and its gradient change is no curvature: at a capped
    smoothing parameter it is the rounding of a gradient that vanishes there.
    The memory holds such a coordinate's inverse curvature at the modified-Newton
    floor, 1e8 times the largest curvature's, and would carry that rounding
    into the block that steps. A gradient difference that noise dominates does
    not update the memory (Shi, Xie, Byrd and Nocedal, arXiv 2010.04352, Remark
    1), which then stays free of coupling between held and moving coordinates,
    as the scaling of a projected Newton step must be (Bertsekas, SIAM J.
    Control Optim. 20, 1982, Proposition 1).
    """
    s = _finite_vector(delta_rho, name="delta_rho")
    y = _finite_vector(delta_gradient, name="delta_gradient")
    size = s.size
    if y.size != size:
        raise ValueError("delta_rho and delta_gradient must have the same length")
    y = np.where(s != 0.0, y, 0.0)
    inverse = _finite_matrix(inverse_hessian, name="inverse_hessian", size=size)
    try:
        b_s = np.linalg.solve(inverse, s)
    except np.linalg.LinAlgError:
        return inverse
    s_b_s = float(s @ b_s)
    if not math.isfinite(s_b_s) or s_b_s <= 0.0:
        return inverse
    s_y = float(s @ y)
    theta = 1.0 if s_y >= 0.2 * s_b_s else 0.8 * s_b_s / (s_b_s - s_y)
    r = theta * y + (1.0 - theta) * b_s
    r_s = float(r @ s)
    if not math.isfinite(r_s) or r_s <= 1.0e-8 * s_b_s:
        return inverse
    rho = 1.0 / r_s
    left = np.eye(size) - rho * np.outer(s, r)
    updated = left @ inverse @ left.T + rho * np.outer(s, s)
    updated = 0.5 * (updated + updated.T)
    if not np.all(np.isfinite(updated)):
        return inverse
    return updated


def should_hand_off(
    reason: str | None,
    *,
    max_accepted_step: float,
    iterations: int,
    config: DistributionalEFSConfig,
) -> bool:
    """Whether the EFS warm-up hands over to the Newton endgame now.

    ``reason`` is the EFS stop being considered (``None`` at the tail of an
    accepted iteration). The loop may finish an outward practical plateau
    before consulting this function. Set ``practical_convergence=False`` to
    disable that exception. Under ``outer="efs+newton"`` every consulted
    stop in :data:`HANDOFF_REASONS` hands off; the stops in
    :data:`NO_HANDOFF_REASONS` never do; an accepted iteration hands off once
    its largest accepted ``|delta log lambda|`` is at most ``handoff_step`` or
    the warm-up has run ``handoff_iterations`` iterations.
    """
    if not isinstance(config, DistributionalEFSConfig):
        raise TypeError("config must be DistributionalEFSConfig")
    if config.outer not in ("efs+newton", "efs+stationary"):
        return False
    if reason is not None:
        if reason in NO_HANDOFF_REASONS:
            return False
        if reason in HANDOFF_REASONS:
            return True
        raise ValueError(f"unknown EFS stop reason {reason!r}")
    if (
        isinstance(max_accepted_step, bool)
        or not isinstance(max_accepted_step, int | float)
        or not math.isfinite(max_accepted_step)
        or max_accepted_step < 0.0
    ):
        raise ValueError("max_accepted_step must be a finite non-negative float")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a non-negative integer")
    return max_accepted_step <= config.handoff_step or iterations >= config.handoff_iterations


@dataclass(frozen=True)
class BracketOutcome:
    """The result of the root search beyond the cap in ``u = log(lambda / lambda_cap)``."""

    found: bool
    log_lambda_ratio: float | None
    evaluations: int
    bracket: tuple[float, float] | None

    def __post_init__(self) -> None:
        if not isinstance(self.found, bool):
            raise TypeError("found must be bool")
        if self.found != (self.log_lambda_ratio is not None):
            raise ValueError("a found root must carry its log lambda ratio, and only then")
        if self.log_lambda_ratio is not None and not (
            math.isfinite(self.log_lambda_ratio) and self.log_lambda_ratio >= 0.0
        ):
            raise ValueError("log_lambda_ratio must be finite and non-negative")
        if (
            isinstance(self.evaluations, bool)
            or not isinstance(self.evaluations, int)
            or self.evaluations < 0
        ):
            raise ValueError("evaluations must be a non-negative integer")
        if self.bracket is not None:
            low, high = self.bracket
            if not (math.isfinite(low) and math.isfinite(high) and 0.0 <= low <= high):
                raise ValueError("bracket must be an ordered finite pair in [0, log_span]")
            object.__setattr__(self, "bracket", (float(low), float(high)))


def _finite_scalar(value: float, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite float")
    return float(value)


def bracket_beyond_cap(
    phi_at_cap: float,
    phi_at_endpoint: float,
    evaluate: Callable[[float], float],
    *,
    log_span: float,
    max_evaluations: int = 12,
) -> BracketOutcome:
    """Locate the root of ``phi(u) = dF/dtau`` for ``u = log(lambda/lambda_cap)`` in ``[0, log_span]``.

    A search happens only when the derivative points outward at the cap
    (``phi_at_cap > 0``: ``F`` still falls as ``lambda`` grows) and inward at
    the endpoint (``phi_at_endpoint < 0``: the optimum is finite), so a root
    lies between the cap and infinity.  ``evaluate(u)`` returns ``dF/dtau`` at
    ``lambda_cap * exp(u)``; the cap value is reused, never re-evaluated.
    Brent's method on ``[0, log_span]`` stops when the dimensionless bracket
    is narrower than 1e-3; a root beyond ``log_span`` (``phi`` still positive
    there) or an exhausted budget is reported as not found with the bracket
    searched.
    """
    cap_value = _finite_scalar(phi_at_cap, name="phi_at_cap")
    endpoint_value = _finite_scalar(phi_at_endpoint, name="phi_at_endpoint")
    span = _finite_scalar(log_span, name="log_span")
    if span <= 0.0:
        raise ValueError("log_span must be positive")
    if (
        isinstance(max_evaluations, bool)
        or not isinstance(max_evaluations, int)
        or max_evaluations < 2
    ):
        raise ValueError("max_evaluations must be an integer of at least two")
    if not (cap_value > 0.0 > endpoint_value):
        return BracketOutcome(found=False, log_lambda_ratio=None, evaluations=0, bracket=None)
    evaluations = 0
    cache: dict[float, float] = {0.0: cap_value}

    def phi(u: float) -> float:
        nonlocal evaluations
        known = cache.get(float(u))
        if known is not None:
            return known
        evaluations += 1
        value = float(evaluate(float(u)))
        if not math.isfinite(value):
            raise ValueError("the bracket evaluation is not finite")
        cache[float(u)] = value
        return value

    # The far end of the span may not be fittable (a conditioning limit is
    # exactly where a coefficient fit stops being stationary): halve it, at
    # most twice, before giving up on the search.
    far_end = span
    far: float | None = None
    for _attempt in range(3):
        try:
            far = phi(far_end)
        except ValueError:
            far_end *= 0.5
            continue
        break
    if far is None:
        return BracketOutcome(
            found=False, log_lambda_ratio=None, evaluations=evaluations, bracket=(0.0, span)
        )
    if far > 0.0:
        return BracketOutcome(
            found=False, log_lambda_ratio=None, evaluations=evaluations, bracket=(0.0, far_end)
        )
    try:
        root, results = brentq(
            phi,
            0.0,
            far_end,
            xtol=BRACKET_WIDTH,
            rtol=4.0 * np.finfo(np.float64).eps,
            maxiter=max_evaluations,
            full_output=True,
            disp=False,
        )
    except (ValueError, RuntimeError):
        return BracketOutcome(
            found=False, log_lambda_ratio=None, evaluations=evaluations, bracket=(0.0, span)
        )
    if not bool(results.converged):
        return BracketOutcome(
            found=False, log_lambda_ratio=None, evaluations=evaluations, bracket=(0.0, span)
        )
    location = min(max(float(root), 0.0), far_end)
    return BracketOutcome(
        found=True,
        log_lambda_ratio=location,
        evaluations=evaluations,
        bracket=(max(location - BRACKET_WIDTH, 0.0), min(location + BRACKET_WIDTH, far_end)),
    )


# --------------------------------------------------------------------------
# The endgame inside the smoothing loop
# --------------------------------------------------------------------------

EndgameKind = Literal[
    "stationary",
    "cap_pressure",
    "gradient_unresolved",
    "derivative_unavailable",
    "max_iterations",
    "objective_rejected",
]
ARMIJO_CONSTANT = 1.0e-4
#: The strong Wolfe curvature constant for Newton and quasi-Newton directions
#: (Nocedal and Wright 2006, sec. 3.1, eq. 3.7b).
WOLFE_CURVATURE = 0.9
#: Outer-loop derivative and bookkeeping work is booked under the EFS phase;
#: ``PHASE_NAMES`` is the closed telemetry vocabulary for these timings.
_ENDGAME_PHASE = "newton_endgame"


@dataclass(frozen=True)
class EndgameState:
    """The accepted smoothing state the endgame starts from or ends at."""

    lambdas: Mapping[str, float]
    fit: DenseSolverResult
    objective: float
    face: PenaltyFace | None
    evidence: _FreshRawEvidence
    terminal_fit_index: int


@dataclass(frozen=True)
class NewtonEndgameOutcome:
    """How one endgame run ended, with the state and derivatives it ended at."""

    kind: EndgameKind
    state: EndgameState
    derivatives: LamlDerivatives | None
    projected_gradient_norm: float | None
    cap_pressure: tuple[str, ...]
    newton_iterations: int
    bfgs_iterations: int
    # Components an accepted endpoint trial of this run put on their upper bounds.
    endpoint_components: tuple[str, ...] = ()
    # The rows the gradient pass at ``state``'s fit left, where that fit is on a face.
    endpoint_rows: _EndpointRows | None = None


def _admits_penalty_hessian(fit: DenseSolverResult) -> bool:
    """Whether ``fit`` keeps more than half its penalty's curvature in every retained direction.

    ``v'Hv > v'Pv / 2``, ``H = D + P`` and ``D`` the data's part, is ``v'(H + D)v > 0``: one
    Cholesky factor of ``H + D`` on the subspace the Laplace objective takes its log-determinant
    on, the retained span of the terminal rank (of the face's reduced curvature on a face), in
    its equilibrated coordinates. Discarded and aliased directions lie outside that span, and
    rescaling a column rescales its equilibration with it. A matrix that does not scale to
    finite values is not admitted.
    """
    face = fit.coefficient_face
    rank = fit.terminal_rank if face is None else fit.terminal_reduced_rank
    if rank is None or rank.rank == 0:
        return rank is not None
    curvature: Matrix = fit.terminal_penalized_curvature + fit.terminal_data_curvature
    if face is not None:
        curvature = face.reduce_matrix(curvature)
    if isinstance(curvature, Arrow):  # every direction is retained
        with np.errstate(over="ignore", invalid="ignore"):
            return is_positive_definite(curvature.scaled(rank.column_scale))
    scale = np.asarray(rank.column_scale, dtype=np.float64)
    kept = scale > 0.0
    scale = scale[kept]
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = (curvature[np.ix_(kept, kept)] / scale[:, None]) / scale[None, :]
    discarded = int(scale.size) - int(rank.rank)
    if discarded > 0:
        # The discarded directions in equilibrated coordinates; the aliased columns'
        # structural directions are zero on the kept rows.
        null = rank.null_basis()[kept] * scale[:, None]
        retained = np.linalg.svd(null, full_matrices=True)[0][:, discarded:]
        matrix = retained.T @ matrix @ retained
    if not np.all(np.isfinite(matrix)):
        return False
    try:
        np.linalg.cholesky(0.5 * (matrix + matrix.T))
    except np.linalg.LinAlgError:
        return False
    return True


class _TrialFitter:
    """Warm-started, face-aware trial fits under the EFS loop's own policies."""

    def __init__(
        self,
        family: DistributionalFamily,
        layout: StackedLayout,
        y: NDArray,
        likelihood_plan: FamilyLikelihoodPlan,
        *,
        face: PenaltyFace | None,
        solver_config: DenseSolverConfig,
        objective_tolerance: float,
        chunk_size: ChunkSize | None,
        phase_recorder: FitPhaseRecorder | None,
        reuse_session: _DenseObservedReuseSession,
        penalty_memo: _PenaltyEvaluationMemo | None = None,
    ) -> None:
        self.family = family
        self.layout = layout
        self.y = y
        self.likelihood_plan = likelihood_plan
        self.face = face
        self.config = solver_config if face is None else _face_authority_config(solver_config)
        self.objective_tolerance = objective_tolerance
        self.chunk_size = chunk_size
        self.phase_recorder = phase_recorder
        self.reuse_session = reuse_session
        self.penalty_memo = penalty_memo

    @property
    def tolerance(self) -> float:
        return float(self.config.tolerance)

    def fit(
        self,
        lambdas: Mapping[str, float],
        *,
        initial: NDArray,
        reuse_source: DenseSolverResult | None,
    ) -> tuple[DenseSolverResult, float | None]:
        """Fit at ``lambdas``; the objective is ``None`` unless the fit is stationary."""
        if self.face is None:
            result = _fit_fixed_state(
                self.family,
                self.layout,
                self.y,
                self.likelihood_plan,
                lambdas=lambdas,
                face=None,
                initial=initial,
                config=self.config,
                chunk_size=self.chunk_size,
                phase_recorder=self.phase_recorder,
                _reuse_session=self.reuse_session,
                _reuse_source=reuse_source,
            )
        else:
            result = _fit_endpoint_authority_stationary(
                self.family,
                self.layout,
                self.y,
                self.likelihood_plan,
                lambdas=lambdas,
                face=self.face,
                initial=initial,
                config=self.config,
                chunk_size=self.chunk_size,
                phase_recorder=self.phase_recorder,
                _reuse_session=self.reuse_session,
            )
        stationary = result.converged and (
            self.face is None or _assessment_is_numerically_stationary(result, self.tolerance)
        )
        if not stationary:
            return result, None
        try:
            with measure_phase(self.phase_recorder, _ENDGAME_PHASE):
                objective = _laplace_objective(
                    result,
                    layout=self.layout,
                    lambdas=lambdas,
                    face=self.face,
                    objective_tolerance=self.objective_tolerance,
                    penalty_memo=self.penalty_memo,
                )
        except ValueError:
            return result, None
        return result, float(objective)


def overshoot_minimiser(
    step: NDArray[np.float64],
    fall: float,
    start: tuple[NDArray[np.float64], NDArray[np.float64]],
    end: tuple[NDArray[np.float64], NDArray[np.float64]],
    resolution: float,
) -> float | None:
    """The fraction of an accepted step ``s`` at which the minimum along it lies, if it overshot.

    ``start`` and ``end`` are the gradient and its certificate at either end of
    ``s``, and ``fall`` the objective's change over it. The step overshot when the
    slope along it at its end, ``phi'(1) = g1's``, is positive beyond the strong
    Wolfe bar ``c2 |phi'(0)|`` with both slopes certified: a minimum along ``s`` is
    then bracketed in (0, 1), and the zoom (Nocedal and Wright 2006, Algorithm 3.6)
    takes the minimiser of the cubic matching ``phi`` and ``phi'`` at both ends
    (their eq. 3.59). ``None`` when the step did not overshoot, or when the cubic's
    gain back from the end is within the objective's ``resolution``, where no
    line search can tell the minimum from rounding.
    """
    magnitude = np.abs(step)
    (start_gradient, start_certificate), (end_gradient, end_certificate) = start, end
    slope0, slope1 = float(start_gradient @ step), float(end_gradient @ step)
    descent_bound = slope0 + float(start_certificate @ magnitude)
    if descent_bound >= 0.0 or slope1 - float(end_certificate @ magnitude) <= (
        -WOLFE_CURVATURE * descent_bound
    ):
        return None
    d1 = slope0 + slope1 - 3.0 * fall
    d2 = math.sqrt(d1 * d1 - slope0 * slope1)
    fraction = 1.0 - (slope1 + d2 - d1) / (slope1 - slope0 + 2.0 * d2)
    # The cubic phi(0) + slope0 t + c t^2 + d t^3 through both ends, read back from t = 1.
    cubic, quadratic = slope0 + slope1 - 2.0 * fall, 3.0 * fall - 2.0 * slope0 - slope1
    gain = slope0 * (1.0 - fraction) + quadratic * (1.0 - fraction**2) + cubic * (1.0 - fraction**3)
    return fraction if gain > resolution else None


def _log_steps(before: Mapping[str, float], after: Mapping[str, float]) -> dict[str, float]:
    return {
        name: (
            0.0 if after[name] == before[name] else math.log(after[name]) - math.log(before[name])
        )
        for name in before
    }


def newton_iteration_record(
    *,
    iteration: int,
    state: EndgameState,
    proposed_lambdas: Mapping[str, float],
    lambdas_after: Mapping[str, float],
    objective_after: float,
    evidence: _FreshRawEvidence,
    fit_indices: tuple[int, ...],
    tolerances: tuple[float, ...],
    accepted_fit: DenseSolverResult | None,
    step_source: Literal["newton", "bfgs", "interpolation", "bracket", "endpoint"],
    derivatives: LamlDerivatives,
    projected_gradient_norm: float,
    hessian_certificate: float | None,
    ridge: float | None,
    estimated_names: tuple[str, ...],
    endpoint_components: tuple[str, ...] = (),
) -> DistributionalEFSIteration:
    """One Newton-stage iteration in the smoothing history's own vocabulary."""
    update = evidence.update
    if update is None:
        raise RuntimeError("a Newton iteration requires a fresh EFS update")
    before = dict(state.lambdas)
    proposed = _complete_mapping(before, proposed_lambdas, missing=before)
    after = _complete_mapping(before, lambdas_after, missing=before)
    proposed_steps = _log_steps(before, proposed)
    accepted_steps = _log_steps(before, after)
    accepted = accepted_fit is not None
    objective_before = float(state.objective)
    objective_after = float(objective_after)
    return DistributionalEFSIteration(
        iteration=iteration,
        source_fit_index=state.terminal_fit_index,
        lambdas_before=before,
        proposed_lambdas=proposed,
        lambdas_after=after,
        proposed_log_steps=proposed_steps,
        accepted_log_steps=accepted_steps,
        quadratic_forms=_complete_mapping(before, update.quadratic_forms, missing=0.0),
        trace_terms=_complete_mapping(before, update.trace_terms, missing=0.0),
        objective_before=objective_before,
        objective_after=objective_after,
        objective_relative_change=abs(objective_after - objective_before)
        / (1.0 + abs(objective_before)),
        max_proposed_log_step=max(
            (abs(proposed_steps[name]) for name in estimated_names), default=0.0
        ),
        max_accepted_log_step=max(
            (abs(accepted_steps[name]) for name in estimated_names), default=0.0
        ),
        accepted=accepted,
        acceleration_outcome="disabled",
        acceleration_refusal_reason=None,
        accelerated_fit_index=None,
        backtracks=len(fit_indices) - 1,
        raw_backtracks=len(fit_indices) - 1,
        coefficient_fit_indices=fit_indices,
        accepted_fit_index=fit_indices[-1] if accepted else None,
        coefficient_tolerances=tolerances,
        update_curvature=state.fit.terminal_curvature,
        accepted_curvature=None if accepted_fit is None else accepted_fit.terminal_curvature,
        stage="newton",
        step_source=step_source,
        endpoint_components=endpoint_components,
        gradient=dict(zip(derivatives.names, derivatives.gradient.tolist(), strict=True)),
        gradient_certificate=dict(
            zip(derivatives.names, derivatives.gradient_certificate.tolist(), strict=True)
        ),
        hessian_certificate=hessian_certificate,
        projected_gradient_norm=float(projected_gradient_norm),
        newton_ridge=ridge,
    )


def _positive_definite_on(hessian: NDArray[np.float64], terms: NDArray[np.bool_]) -> bool:
    """Whether the block of ``hessian`` on ``terms`` is positive definite; true of no terms."""
    block = hessian[np.ix_(terms, terms)]
    return block.size == 0 or bool(np.min(np.linalg.eigvalsh(block)) > 0.0)


def _positive_definite_inverse(hessian: NDArray[np.float64]) -> NDArray[np.float64]:
    """Modified-Newton inverse: negative and tiny eigenvalues floored in magnitude."""
    _values, vectors, adjusted = _absolute_eigen(hessian)
    inverse = (vectors / adjusted) @ vectors.T
    return 0.5 * (inverse + inverse.T)


def _hessian_from_inverse(inverse_hessian: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """The Hessian a quasi-Newton inverse memory stands for; ``None`` when it cannot be inverted."""
    try:
        hessian = np.linalg.inv(0.5 * (inverse_hessian + inverse_hessian.T))
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(hessian)):
        return None
    return 0.5 * (hessian + hessian.T)


def _lambda_from_log(
    value: float,
    *,
    lower_log: float,
    upper_log: float,
    upper_lambda: float,
    lower_lambda: float,
) -> float:
    """``exp(value)`` with the bounds landed on exactly."""
    if value <= lower_log:
        return lower_lambda
    if value >= upper_log:
        return upper_lambda
    return float(math.exp(value))


def _derivative_matrices(
    layout: StackedLayout,
    fit: DenseSolverResult,
    reuse_session: _DenseObservedReuseSession,
    phase_recorder: FitPhaseRecorder | None,
) -> Sequence[PredictorMatrix]:
    """The predictor matrices a derivative pass reads: bounded row adapters for a chunked fit."""
    if fit.resolved_chunk_size is not None:
        return bounded_predictor_matrices(layout, chunk_size=min(fit.resolved_chunk_size, 4096))
    return reuse_session.dense_matrices(layout, phase_recorder=phase_recorder)


def _exact_pass(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    state: EndgameState,
    dense: Sequence[PredictorMatrix],
    config: DistributionalEFSConfig,
    want_hessian: bool,
    workspace: LamlDerivativeWorkspace,
    phase_recorder: FitPhaseRecorder | None,
    reuse_session: _DenseObservedReuseSession,
    inputs: LamlPassInputs | None = None,
) -> LamlDerivatives:
    """The endgame's exact LAML derivatives at ``state``, booked under its phase.

    Every pass of one fit reads the bins through the session's one reader; ``inputs``
    is the penalty geometry and inverse at ``state``'s fit where its evidence formed them.
    """
    with measure_phase(phase_recorder, _ENDGAME_PHASE):
        return laml_derivatives(
            family,
            layout,
            y,
            likelihood_plan,
            lambdas=state.lambdas,
            fit=state.fit,
            dense_matrices=dense,
            step=config.derivative_step,
            want_hessian=want_hessian,
            reuse=workspace,
            # A fit whose final curvature fell back is differentiated with
            # the curvature it accepted, the one its Laplace objective uses.
            curvature="terminal",
            tables=reuse_session.binned_reader(layout),
            inputs=inputs,
        )


@dataclass(frozen=True)
class EntryGradient:
    """The endgame's first gradient pass, taken before it starts, at ``fit``.

    The endgame reuses it, with the matrices and workspace its Hessian pass
    reads, when it starts at that fit.
    """

    fit: DenseSolverResult
    derivatives: LamlDerivatives
    dense: Sequence[PredictorMatrix]
    workspace: LamlDerivativeWorkspace


def entry_gradient(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    state: EndgameState,
    config: DistributionalEFSConfig,
    phase_recorder: FitPhaseRecorder | None,
    reuse_session: _DenseObservedReuseSession,
) -> EntryGradient | None:
    """The exact gradient an endgame from ``state`` starts with; ``None`` where it cannot."""
    dense = _derivative_matrices(layout, state.fit, reuse_session, phase_recorder)
    workspace = LamlDerivativeWorkspace()
    try:
        derivatives = _exact_pass(
            family,
            layout,
            y,
            likelihood_plan,
            state=state,
            dense=dense,
            config=config,
            want_hessian=False,
            workspace=workspace,
            phase_recorder=phase_recorder,
            reuse_session=reuse_session,
        )
    except LamlDerivativeError:
        return None
    return EntryGradient(state.fit, derivatives, dense, workspace)


@dataclass(frozen=True)
class StopSlope:
    """The exact slope at a plain Fellner--Schall stop and its certificate, by name.

    ``withheld`` says why no slope was measured; empty when none was attempted
    or the pass could not be evaluated.
    """

    gradient: Mapping[str, float] | None = None
    certificate: Mapping[str, float] | None = None
    withheld: str | None = None


def fellner_schall_stop_slope(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    state: EndgameState,
    config: DistributionalEFSConfig,
    phase_recorder: FitPhaseRecorder | None,
    reuse_session: _DenseObservedReuseSession,
) -> StopSlope:
    """The exact LAML slope in log lambda at a Fellner--Schall stop, projected on the box.

    That fixed point is stationary for LAML only where the log-likelihood Hessian
    does not depend on lambda (Wood and Fasiolo 2017, sec. 3), so one gradient pass
    measures the slope a plain search stops on, for disclosure. Over a substituted
    terminal curvature (Fisher, or the nearest semidefinite) the pass would take the
    mode's response to lambda from the substitute's inverse, an error its certificate
    does not bound, so no slope is measured and the result says why. The pass is
    disclosure only: one that cannot be evaluated publishes nothing.
    """
    if state.fit.terminal_curvature.actual_source != "observed":
        return StopSlope(withheld="slope not certified: terminal curvature substituted")
    try:
        with measure_phase(phase_recorder, _ENDGAME_PHASE):
            derivatives = laml_derivatives(
                family,
                layout,
                y,
                likelihood_plan,
                lambdas=state.lambdas,
                fit=state.fit,
                dense_matrices=_derivative_matrices(
                    layout, state.fit, reuse_session, phase_recorder
                ),
                step=config.derivative_step,
                want_hessian=False,
            )
    except (LamlDerivativeError, ValueError, FloatingPointError, OverflowError):
        return StopSlope()
    names = derivatives.names
    projected = project_reml_gradient(
        derivatives.gradient,
        np.log([state.lambdas[name] for name in names]),
        np.ones(len(names), dtype=bool),
        log_lower=np.log([config.lower(name) for name in names]),
        log_upper=np.log([config.upper(name) for name in names]),
        bound_window=0.0,
    )
    return StopSlope(
        dict(zip(names, projected.tolist(), strict=True)),
        dict(zip(names, derivatives.gradient_certificate.tolist(), strict=True)),
    )


def run_newton_endgame(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    state: EndgameState,
    solver_config: DenseSolverConfig,
    efs_config: DistributionalEFSConfig,
    chunk_size: ChunkSize | None,
    phase_recorder: FitPhaseRecorder | None,
    reuse_session: _DenseObservedReuseSession,
    history: list[DistributionalEFSIteration],
    coefficient_fits: list[DenseSolverResult],
    upper_bounds: Mapping[str, float] | None = None,
    budget: int | None = None,
    cap_tolerance: float | None = None,
    endpoint_trial: Callable[[EndgameState, Mapping[str, float], tuple[str, ...]], tuple[str, ...]]
    | None = None,
    entry: EntryGradient | None = None,
    penalty_memo: _PenaltyEvaluationMemo | None = None,
) -> NewtonEndgameOutcome:
    """Damped Newton on the exact LAML gradient from an accepted smoothing state.

    Each iteration evaluates the gradient at the current fit, projects it
    onto the box, freezes flat directions (WPS16 step 4(b) through
    ``freeze_flat_directions``) and tests Wood's compound criterion, judging
    the curvature arms on the secant-updated memory of the last exact Hessian
    (the penalty-only Hessian before one exists).  Only when it must step
    does it need a Hessian.  Under ``newton_hessian="penalty"`` the first is
    the gradient pass's own penalty-only Hessian ``B``, every term of the exact
    Hessian that needs no third or fourth likelihood derivative (Wood, Pya and
    Säfken 2016, sec. 3; Wood and Fasiolo 2017, sec. 3), when its active block is
    positive definite; then the memory's quasi-Newton step when the memory
    holds (it was seeded from a positive definite exact Hessian), else one
    exact Hessian pass reusing the gradient pass's stencils (damped BFGS on
    the terms whose diagonal that Hessian's certificate does not sign), with Armijo
    backtracking through warm-started fits; a refused step on ``B`` or from the
    memory is retried from the same point with a fresh exact Hessian, and a refused
    mixed step with the full quasi-Newton step on that Hessian's pass.  An accepted
    step on ``B`` that did not at least halve the gradient along itself (measured by
    the next pass's gradient) shows ``B`` wrong: until an exact Hessian pass is formed,
    ``B`` takes no step and the stop's positive definite arm is not judged on it.  A
    finish that formed no exact Hessian judges its stop's curvature on ``B`` and on the
    gradient's change along the steps it took.
    ``B`` omits the terms that carry the likelihood's third and fourth derivatives
    through the mode's response to lambda, which grows without bound as the data's
    curvature cancels the penalty's along a direction. So ``B`` is admitted only at a
    fit that keeps more than half its penalty's curvature in every direction the
    Laplace objective retains (``_admits_penalty_hessian``). At any other fit ``B``
    takes no step and the stop's positive definite arm is not judged on it; a trial
    of a step on ``B`` that is such a fit is not accepted, so a shorter step is tried
    and then the exact path from the same point.  Trials of other steps are not tested.
    ``newton_hessian="exact"``, which every schedule but ``"efs+finish"`` runs
    (``loop._endgame_config``), never steps on ``B``; it judges the stop's curvature on
    the quasi-Newton memory of a trusted exact Hessian, else on ``B`` beside the last
    exact Hessian's verdict. ``"efs+stationary"`` then forms the exact Hessian at that
    stop, and steps on from it where it is not positive definite on the active terms.
    A step on ``B`` that rounds onto the current lambdas is refused like any other.
    ``B`` steers steps only: the published Hessian is an exact pass's, or none.
    ``upper_bounds``
    raises the box for components released beyond the cap.  ``cap_tolerance``
    is the bar for outward pressure at a bound, so a search tighter than
    ``reml_tol`` can keep that bar at ``reml_tol``; ``None`` reads the config's.
    Iterations and trial fits are appended to ``history`` and ``coefficient_fits`` as the
    loop's own are; a convergence check that makes no trial leaves no record.

    Newton in log lambda moves a component whose optimum is infinite about one unit
    an iteration (on a tail ``V + c exp(-rho)`` the gradient and the curvature are
    equal and opposite), and a bound-constrained Newton method reaches a bound by
    landing on it (Mishchenko, Holmgren and Ronnegard, arXiv 0711.2619, section
    4.3). ``endpoint_trial(state, log_steps, names)`` names the flat-tail components
    to land on their upper bounds beside the step ``log_steps`` from ``state``, each
    once in a search. That candidate is tried before the line search, and before a
    converged point is returned, and is kept when the objective is no worse. What
    follows judges the bound: the next iteration's exact gradient takes a component
    back that it asks inward, and the caller's face assessor reads the multiplier
    of the bound. The Fellner--Schall evidence at the trial fit does not: at a
    bound its penalised quadratic form is of the order of the coefficient fit's
    tolerance, which leaves the sign of its step undetermined.

    ``entry`` is a gradient pass already taken at ``state``'s fit; the first
    iteration uses it in place of its own.
    """
    config = efs_config
    stationary = config.outer == "efs+stationary"
    penalty_first = config.newton_hessian == "penalty"
    tolerance = config.stationarity_tolerance
    cap_bar = config.tolerance if cap_tolerance is None else float(cap_tolerance)
    released = {} if upper_bounds is None else dict(upper_bounds)
    if budget is not None:
        remaining = int(budget)
    else:
        remaining = config.max_newton_iterations or config.max_iterations
    fitter = _TrialFitter(
        family,
        layout,
        y,
        likelihood_plan,
        face=state.face,
        solver_config=solver_config,
        objective_tolerance=config.objective_tolerance,
        chunk_size=chunk_size,
        phase_recorder=phase_recorder,
        reuse_session=reuse_session,
        penalty_memo=penalty_memo,
    )
    if entry is not None and entry.fit is not state.fit:
        entry = None
    dense = (
        _derivative_matrices(layout, state.fit, reuse_session, phase_recorder)
        if entry is None
        else entry.dense
    )
    current = state
    # The last accepted fit's penalty geometry and inverse, which its next gradient pass reads.
    accepted_inputs: LamlPassInputs | None = None
    previous: LamlDerivatives | None = None
    previous_rho: NDArray[np.float64] | None = None
    previous_gradient: NDArray[np.float64] | None = None
    # The last accepted step's gradient certificate at its start and its rank-matched
    # objective change, which with ``previous_rho`` and ``previous_gradient`` place a
    # minimum it overshot (``overshoot_minimiser``).
    previous_certificate: NDArray[np.float64] | None = None
    previous_fall = 0.0
    # Whether the last accepted step was on the derivative-free Hessian.
    stepped_on_penalty = False
    # A step on it that failed the contraction test shows it wrong here: until an exact
    # Hessian pass is formed, it takes no step and judges no stop.
    penalty_refuted = False
    # Wood's compound criterion judges the objective change of the last accepted
    # step, whoever made it: at the hand-off that is the warm-up's, so a hand-off
    # point already inside the bar ends stationary on its first gradient pass.
    previous_objective = float(state.objective)
    accepted_count = 0
    if (
        history
        and history[-1].accepted
        and dict(history[-1].lambdas_after) == dict(state.lambdas)
        and history[-1].objective_after == float(state.objective)
    ):
        previous_objective = float(history[-1].objective_before)
        accepted_count = 1
    consecutive_provenance_changes = 0
    # The quasi-Newton memory ``B ~ H^-1``, secant-updated with every accepted
    # step. Seeded from a trusted exact Hessian that was positive definite on
    # the active set it is reused until a step from it is refused; a memory
    # seeded from a modified Hessian, or a fallback memory, keeps updating but
    # is not reused.
    inverse_memory: NDArray[np.float64] | None = None
    memory_reusable = False
    last_good_hessian: NDArray[np.float64] | None = None
    last_exact_positive_definite: bool | None = None
    newton_count = 0
    bfgs_count = 0
    landed: list[str] = []

    def finish(
        kind: EndgameKind,
        derivatives: LamlDerivatives | None,
        norm: float | None,
        caps: tuple[str, ...] = (),
    ) -> NewtonEndgameOutcome:
        compact_coefficient_history(
            coefficient_fits, history, terminal_fit_index=current.terminal_fit_index, config=config
        )
        return NewtonEndgameOutcome(
            kind=kind,
            state=current,
            derivatives=derivatives,
            projected_gradient_norm=norm,
            cap_pressure=caps,
            newton_iterations=newton_count,
            bfgs_iterations=bfgs_count,
            endpoint_components=tuple(landed),
            endpoint_rows=workspace.endpoint_rows(current.fit),
        )

    def upper_lambda(name: str) -> float:
        return float(released.get(name, config.upper(name)))

    def derivative_pass(want_hessian: bool, workspace: LamlDerivativeWorkspace) -> LamlDerivatives:
        return _exact_pass(
            family,
            layout,
            y,
            likelihood_plan,
            state=current,
            dense=dense,
            config=config,
            want_hessian=want_hessian,
            workspace=workspace,
            phase_recorder=phase_recorder,
            reuse_session=reuse_session,
            inputs=accepted_inputs,
        )

    def endpoint_names(log_steps: NDArray[np.float64]) -> tuple[str, ...]:
        """The flat tails to land on their bounds beside ``log_steps``; naming one spends its trial."""
        if endpoint_trial is None or remaining <= 0:
            return ()
        steps = dict(zip(names, log_steps.tolist(), strict=True))
        return endpoint_trial(current, steps, names)

    def landed_evidence(
        trial_lambdas: Mapping[str, float],
        trial_fit: DenseSolverResult,
        trial_objective: float | None,
    ) -> _FreshRawEvidence | None:
        """The evidence at an endpoint trial that is kept: its objective is no worse."""
        if trial_objective is None:
            return None
        reference, landed_objective = rank_matched_objectives(
            current.fit, objective, trial_fit, trial_objective
        )
        if landed_objective > reference + config.objective_tolerance * score_scale:
            return None
        return _fresh_raw_evidence(
            layout,
            trial_lambdas,
            trial_fit,
            config,
            face=current.face,
            penalty_memo=penalty_memo,
            states=current.evidence.components,
        )

    def land_at_convergence(published: LamlDerivatives) -> bool:
        """Before a converged point is returned, land its untried flat tails; true when it moved.

        The landing is no step of the iteration, so the objective change Wood's
        criterion reads stays that of the last step, and the quasi-Newton memory,
        which a jump to a bound would corrupt, is dropped.
        """
        nonlocal current, previous, previous_rho, previous_gradient, previous_objective
        nonlocal inverse_memory, memory_reusable, last_good_hessian, last_exact_positive_definite
        nonlocal newton_count, remaining
        trial_names = endpoint_names(np.zeros(count))
        if not trial_names:
            return False
        newton_count += 1
        remaining -= 1
        trial_lambdas = dict(current.lambdas)
        trial_lambdas.update({name: upper_lambda(name) for name in trial_names})
        trial_fit, trial_objective = fitter.fit(
            trial_lambdas, initial=current.fit.coefficients, reuse_source=current.fit
        )
        coefficient_fits.append(trial_fit)
        fit_index = len(coefficient_fits) - 1
        evidence = landed_evidence(trial_lambdas, trial_fit, trial_objective)
        kept = evidence is not None and trial_objective is not None
        history.append(
            newton_iteration_record(
                iteration=len(history) + 1,
                state=current,
                proposed_lambdas=trial_lambdas,
                lambdas_after=trial_lambdas if kept else current.lambdas,
                objective_after=trial_objective if kept else objective,
                evidence=evidence if kept else current.evidence,
                fit_indices=(fit_index,),
                tolerances=(fitter.tolerance,),
                accepted_fit=trial_fit if kept else None,
                step_source="endpoint",
                derivatives=published,
                projected_gradient_norm=norm,
                hessian_certificate=None,
                ridge=None,
                estimated_names=names,
                endpoint_components=trial_names,
            )
        )
        if not kept:
            return False
        landed.extend(trial_names)
        previous = published
        previous_objective += trial_objective - objective
        previous_rho = previous_gradient = None
        inverse_memory = last_good_hessian = None
        memory_reusable = False
        last_exact_positive_definite = None
        current = EndgameState(
            lambdas=trial_lambdas,
            fit=trial_fit,
            objective=trial_objective,
            face=current.face,
            evidence=evidence,
            terminal_fit_index=fit_index,
        )
        return True

    while True:
        compact_coefficient_history(
            coefficient_fits, history, terminal_fit_index=current.terminal_fit_index, config=config
        )
        if entry is not None:
            derivatives, workspace, entry = entry.derivatives, entry.workspace, None
        else:
            workspace = LamlDerivativeWorkspace()
            try:
                derivatives = derivative_pass(False, workspace)
            except LamlDerivativeError:
                # The accepted fit remains valid when its derivative evaluation
                # fails. Let the outer loop resume EFS from it; a gradient from the
                # preceding point cannot certify or step from this state.
                return finish("derivative_unavailable", None, None)

        names = derivatives.names
        count = len(names)
        rho = np.array([math.log(current.lambdas[name]) for name in names])
        upper_logs = np.array([math.log(upper_lambda(name)) for name in names])
        lower_logs = np.array([math.log(config.lower(name)) for name in names])
        if previous is not None and derivatives.provenance != previous.provenance:
            consecutive_provenance_changes += 1
            inverse_memory = None
            memory_reusable = False
            last_good_hessian = None
            last_exact_positive_definite = None
            previous_gradient = None
            previous_rho = None
            if consecutive_provenance_changes >= 2:
                return finish("gradient_unresolved", derivatives, None)
        else:
            consecutive_provenance_changes = 0
        gradient = derivatives.gradient
        certificate = derivatives.gradient_certificate
        if (
            inverse_memory is not None
            and previous_gradient is not None
            and previous_rho is not None
            and previous_gradient.shape == gradient.shape
        ):
            inverse_memory = bfgs_update(
                inverse_memory, rho - previous_rho, gradient - previous_gradient
            )
        # B takes the next step only where its last one at least halved the gradient along
        # itself, as a full Newton step on a right Hessian does; otherwise, as after a step
        # the line search cut short, the next step is exact.
        contracted = True
        if (
            stepped_on_penalty
            and previous_gradient is not None
            and previous_rho is not None
            and previous_gradient.shape == gradient.shape
        ):
            moved = rho - previous_rho
            contracted = abs(float(moved @ gradient)) <= 0.5 * abs(float(moved @ previous_gradient))
        penalty_refuted = penalty_refuted or not contracted
        # The curvature the gradient-only pass freezes and judges with: the
        # reusable memory's Hessian after a trusted step, else the penalty-only
        # Hessian, which vanishes at a working infinity as the exact one does
        # (the Fellner--Schall diagonal tends to half the penalty rank there).
        # The memory is the exact Hessian of a nearby point, corrected along every
        # step since by its secant; its error shrinks with the steps, where the
        # penalty-only Hessian's, the omitted third and fourth derivatives, does not.
        # It is also positive definite wherever the exact Hessian was, which the
        # penalty-only Hessian need not be.
        estimate: NDArray[np.float64] | None = None
        if inverse_memory is not None and memory_reusable:
            estimate = _hessian_from_inverse(inverse_memory)
        judged_on_penalty = estimate is None
        if estimate is None:
            estimate = derivatives.penalty_hessian
        # B models the exact Hessian only at a fit that keeps more than half its penalty's
        # curvature in every direction; at any other it neither steps nor judges the stop.
        penalty_barred = penalty_first and not _admits_penalty_hessian(current.fit)
        objective = float(current.objective)
        score_scale = 1.0 + abs(objective)
        estimated_mask = np.ones(count, dtype=bool)
        projected = project_reml_gradient(
            gradient,
            rho,
            estimated_mask,
            log_lower=lower_logs,
            log_upper=upper_logs,
            bound_window=0.0,
        )
        fs_stepped = certificate >= np.abs(gradient)
        score_bar = config.score_bar(objective, float(np.max(certificate, initial=0.0)))
        blocking = certificate > score_bar
        ranks_by_name = {
            component.name: component.rank for component in current.evidence.components
        }
        penalty_ranks = np.array([ranks_by_name.get(name, 1.0) for name in names])

        def classify(curvature):
            return freeze_flat_directions(
                projected,
                curvature,
                penalty_ranks,
                estimated_mask,
                objective=objective,
                tolerance=tolerance,
                step_bound=config.max_log_step if stationary else None,
                gradient_bar=None
                if stationary
                else max(0.1 * tolerance, FLAT_DIRECTION_FREEZE_FLOOR) * config.scale(objective),
            )

        freeze = classify(derivatives.penalty_hessian if stationary else estimate)
        checked_curvature = None
        if stationary and np.any(freeze.frozen & (projected > 0.0)):
            # A positive score descends away from the upper tail. The penalty
            # Hessian omits likelihood derivatives that can turn it concave.
            # Check the actual row before holding an inward-pulling term.
            try:
                checked_curvature = derivative_pass(True, workspace)
            except LamlDerivativeError:
                return finish("gradient_unresolved", derivatives, None)
            assert checked_curvature.hessian is not None
            estimate = checked_curvature.hessian
            judged_on_penalty = penalty_refuted = False
            freeze = classify(estimate)
        frozen = np.asarray(freeze.frozen, dtype=bool)
        # Only outward scores are projected off a bound. Curvature coupled to
        # such a term must not displace the free Newton coordinates
        # (``bound_held_directions``). A score its certificate cannot sign
        # holds nothing: that term keeps its Fellner--Schall step.
        frozen = frozen | ((projected != gradient) & ~fs_stepped)
        stop_gradient = np.where(frozen, 0.0, projected)
        candidate = evaluate_reml_candidate(
            iteration=accepted_count,
            objective=objective,
            previous_objective=previous_objective,
            projected_gradient=stop_gradient,
            tolerance=tolerance,
            gradient_bar=score_bar,
        )
        norm = float(candidate.projected_gradient_norm)
        active = ~frozen & ~fs_stepped
        active_index = np.flatnonzero(active)
        active_pairs = np.ix_(active_index, active_index)
        if active_index.size:
            # WPS16 4(c) on what is at hand: the estimate's active block, and the
            # last exact Hessian's verdict where one has been formed. A refuted or barred
            # derivative-free Hessian gives none: the exact pass judges instead.
            positive_definite = (
                _positive_definite_on(estimate, active)
                and last_exact_positive_definite is not False
                and not (judged_on_penalty and (penalty_refuted or penalty_barred))
            )
        else:
            positive_definite = True

        def converged_outcome(published: LamlDerivatives) -> NewtonEndgameOutcome:
            if bool(np.any(blocking)):
                return finish("gradient_unresolved", published, norm)
            # A component at its upper bound is under cap pressure only when its
            # gradient is materially outward; within the bar it is KKT-stationary
            # at the box bound.
            caps = tuple(
                name
                for k, name in enumerate(names)
                if current.lambdas[name] == upper_lambda(name)
                and gradient[k] < -(score_bar if stationary else cap_bar * score_scale)
            )
            if caps:
                return finish("cap_pressure", published, norm, caps)
            return finish("stationary", published, norm)

        if stationary and frozen.all():
            # Every direction at this accepted coefficient mode passed the
            # current gradient/curvature or outward-bound test. There is no
            # Newton block to differentiate a second time.
            if land_at_convergence(checked_curvature or derivatives):
                continue
            return converged_outcome(checked_curvature or derivatives)

        # A third arm beside Wood's criterion, on the objective's scale: the
        # Newton decrement 0.5 * g' H^-1 g must be below the bar too. A bound on
        # step length in log lambda never fires where the objective is flat to
        # round-off.
        remaining_gain = 0.0
        if candidate.converged and active_index.size:
            try:
                probe_step, _probe_ridge = newton_direction(
                    stop_gradient, estimate, active, max_log_step=config.max_log_step
                )
                remaining_gain = float(-0.5 * stop_gradient @ probe_step)
            except np.linalg.LinAlgError:
                remaining_gain = math.inf
        viable_curvature = positive_definite and not bool(np.any(freeze.shoulder))
        if candidate.converged and viable_curvature and remaining_gain <= tolerance * score_scale:
            if land_at_convergence(checked_curvature or derivatives):
                continue
            if stationary:
                # The strict schedule's stop stands on the exact Hessian at this point.
                if checked_curvature is None:
                    try:
                        checked_curvature = derivative_pass(True, workspace)
                    except LamlDerivativeError:
                        return finish("gradient_unresolved", derivatives, norm)
                exact = checked_curvature.hessian
                assert exact is not None
                viable_curvature = _positive_definite_on(exact, active)
                if viable_curvature and not _positive_definite_on(exact, ~frozen):
                    # It curves downward along a free term whose slope has no sign to step on.
                    return finish("gradient_unresolved", checked_curvature, norm)
            if viable_curvature:
                return converged_outcome(checked_curvature or derivatives)
            # The step from here is the exact Hessian's, not the memory's it refuted.
            memory_reusable = False
        if bool(np.any(blocking)):
            # Within its certificate the gradient cannot be told from zero: the
            # endgame can make no certified progress on such a component.
            effective = np.sign(stop_gradient) * np.maximum(
                np.abs(stop_gradient) - certificate, 0.0
            )
            limited = evaluate_reml_candidate(
                iteration=accepted_count,
                objective=objective,
                previous_objective=previous_objective,
                projected_gradient=effective,
                tolerance=tolerance,
                gradient_bar=score_bar,
            )
            if limited.converged:
                return finish("gradient_unresolved", derivatives, norm)
        if remaining <= 0:
            return finish("max_iterations", derivatives, norm)

        refresh = (
            candidate.converged
            and remaining_gain <= tolerance * score_scale
            and last_exact_positive_definite is False
        )
        if refresh:
            # Accepted BFGS steps can leave the region where the last exact
            # Hessian was indefinite, so refresh it before the next step; the
            # inverse memory stays for the unavailable-Hessian fallback.
            memory_reusable = False

        # The step.  Back into the last step where it overshot; else the Newton step
        # on the derivative-free Hessian where it may step; else a quasi-Newton step
        # from the memory when one holds; else one exact Hessian pass on the gradient
        # pass's stencils.  A refused interpolation, derivative-free or quasi-Newton
        # step comes back here for the next of these at this point.
        overshoot = (
            None
            if previous_rho is None or previous_gradient is None or previous_certificate is None
            else overshoot_minimiser(
                rho - previous_rho,
                previous_fall,
                (previous_gradient, previous_certificate),
                (gradient, certificate),
                config.objective_tolerance * score_scale,
            )
        )
        # A step on B that did not contract is treated as a refused one: the exact path.
        force_exact = not contracted
        newton_refused = False
        while True:
            hessian_pass: LamlDerivatives | None = None
            hessian_trusted = False
            active_certificate: float | None = None
            ridge: float | None = None
            # A trusted exact Hessian becomes the memory once its step is accepted: the
            # quasi-Newton retry of a refused modified step would repeat it from |Lambda|.
            seed: NDArray[np.float64] | None = None
            reused = inverse_memory is not None and memory_reusable and not force_exact
            # The pass's derivative-free Hessian steps when it passes the test an exact
            # Hessian's step must pass to be unmodified Newton (a Cholesky factor of its
            # scaled active block) at a fit that admits it. An exact Hessian already formed
            # here, one an old indefinite verdict asks for, a refusal at this point, or a
            # refutation since the last exact pass takes the exact path.
            penalty_step: NDArray[np.float64] | None = None
            if (
                penalty_first
                and overshoot is None
                and checked_curvature is None
                and not (refresh or force_exact or penalty_refuted or penalty_barred)
            ):
                try:
                    direction, raised = newton_direction(
                        gradient,
                        derivatives.penalty_hessian,
                        active,
                        max_log_step=config.max_log_step,
                    )
                except np.linalg.LinAlgError:
                    pass
                else:
                    penalty_step = direction if raised == 0.0 else None
            step_source: Literal["newton", "bfgs", "interpolation"]
            if overshoot is not None:
                assert previous_rho is not None
                step = (overshoot - 1.0) * (rho - previous_rho)
                step_source = "interpolation"
                reused = False
            elif penalty_step is not None:
                step = penalty_step
                ridge = 0.0
                step_source = "newton"
                reused = False
            elif reused:
                assert inverse_memory is not None
                step = bfgs_direction(
                    gradient, inverse_memory, active, max_log_step=config.max_log_step
                )
                step_source = "bfgs"
                bfgs_count += 1
            else:
                hessian: NDArray[np.float64] | None = None
                certified = np.zeros(count, dtype=bool)
                try:
                    hessian_pass = checked_curvature or derivative_pass(True, workspace)
                except LamlDerivativeError:
                    hessian_pass = None
                if hessian_pass is not None:
                    penalty_refuted = False
                    hessian = hessian_pass.hessian
                    assert hessian is not None and hessian_pass.hessian_certificate is not None
                    if active_index.size:
                        active_block = hessian[active_pairs]
                        active_certificate = float(
                            np.max(hessian_pass.hessian_certificate[active_pairs])
                        )
                        # The active terms whose curvature the certificate signs on its own,
                        # either sign: a certified negative curvature is the modified Newton
                        # step's to take (``newton_direction``'s |Lambda|, WPS16 4(d)).
                        certified = active & (
                            config.hessian_certificate_fraction * np.abs(np.diag(hessian))
                            > active_certificate
                        )
                        hessian_trusted = bool(np.all(certified[active_index]))
                        last_exact_positive_definite = bool(
                            np.min(np.linalg.eigvalsh(active_block)) > 0.0
                        )
                    else:
                        active_certificate = 0.0
                        hessian_trusted = True
                        last_exact_positive_definite = True
                if hessian_trusted and not newton_refused:
                    assert hessian is not None
                    try:
                        step, ridge_value = newton_direction(
                            gradient, hessian, active, max_log_step=config.max_log_step
                        )
                    except np.linalg.LinAlgError:
                        return finish("objective_rejected", hessian_pass, norm)
                    ridge = float(ridge_value)
                    seed = hessian
                    # |Lambda| reverses the curvature of every direction it
                    # flipped, so a memory seeded from it misjudges the next
                    # step there: that step forms the exact Hessian again, as
                    # modified Newton does at every iteration (Wood 2008 §3.4).
                    memory_reusable = ridge == 0.0
                    step_source = "newton"
                else:
                    if inverse_memory is None:
                        # Seed the memory from the last trusted exact Hessian, else
                        # the identity (Nocedal and Wright 2006 §6.1).
                        inverse_memory = (
                            np.eye(count)
                            if last_good_hessian is None
                            else _positive_definite_inverse(last_good_hessian)
                        )
                    memory_reusable = False
                    step_source = "bfgs"
                    if hessian is not None and np.any(certified) and not newton_refused:
                        # WPS16 4(b) and (e): the exact Hessian steps the terms it certifies
                        # and the rest take the quasi-Newton step on their own block. Both
                        # blocks are positive definite, so the step descends.
                        try:
                            step, ridge_value = newton_direction(
                                gradient, hessian, certified, max_log_step=config.max_log_step
                            )
                        except np.linalg.LinAlgError:
                            pass
                        else:
                            step += bfgs_direction(
                                gradient,
                                inverse_memory,
                                active & ~certified,
                                max_log_step=config.max_log_step,
                            )
                            ridge = float(ridge_value)
                            step_source = "newton"
                    if step_source == "bfgs":
                        step = bfgs_direction(
                            gradient, inverse_memory, active, max_log_step=config.max_log_step
                        )
                        bfgs_count += 1
            recorded = derivatives if hessian_pass is None else hessian_pass
            update = current.evidence.update
            if update is not None:
                for k in np.flatnonzero(fs_stepped & ~frozen):
                    step[k] = float(update.log_steps[names[k]])
            step[frozen] = 0.0
            trial_names = endpoint_names(step)
            if not np.any(step != 0.0) and not trial_names:
                if step_source == "interpolation":
                    # Freezing erased the step back along the last one: the next
                    # direction is tried, as after a refused one.
                    overshoot = None
                    continue
                # Nothing to move (every direction frozen or at a bound): a
                # gradient under the bar is the stationary point.
                if not stationary and norm < score_bar:
                    return converged_outcome(recorded)
                return finish("objective_rejected", recorded, norm)

            newton_count += 1
            remaining -= 1
            descent = float(gradient @ step)
            proposed_lambdas = dict(current.lambdas)
            for k, name in enumerate(names):
                value = float(np.clip(rho[k] + step[k], lower_logs[k], upper_logs[k]))
                proposed_lambdas[name] = _lambda_from_log(
                    value,
                    lower_log=lower_logs[k],
                    upper_log=upper_logs[k],
                    upper_lambda=upper_lambda(name),
                    lower_lambda=config.lower(name),
                )
            fit_indices: list[int] = []
            tolerances: list[float] = []
            accepted_fit: DenseSolverResult | None = None
            accepted_lambdas: dict[str, float] | None = None
            accepted_objective: float | None = None
            ceiling_slack = config.objective_tolerance * score_scale
            landing: _FreshRawEvidence | None = None
            if trial_names:
                # The first candidate: the full step with the flat tails on their bounds.
                trial_lambdas = dict(proposed_lambdas)
                trial_lambdas.update({name: upper_lambda(name) for name in trial_names})
                trial_fit, trial_objective = fitter.fit(
                    trial_lambdas, initial=current.fit.coefficients, reuse_source=current.fit
                )
                coefficient_fits.append(trial_fit)
                fit_indices.append(len(coefficient_fits) - 1)
                tolerances.append(fitter.tolerance)
                landing = landed_evidence(trial_lambdas, trial_fit, trial_objective)
                if penalty_step is not None and not _admits_penalty_hessian(trial_fit):
                    landing = None  # a trial of a step on B where B is not admitted
                if landing is not None:
                    accepted_fit = trial_fit
                    accepted_lambdas = proposed_lambdas = trial_lambdas
                    accepted_objective = trial_objective
            for backtrack in range(config.max_backtracks + 1 if landing is None else 0):
                scale = config.backtrack_factor**backtrack
                trial_lambdas = dict(current.lambdas)
                for k, name in enumerate(names):
                    value = float(np.clip(rho[k] + scale * step[k], lower_logs[k], upper_logs[k]))
                    trial_lambdas[name] = _lambda_from_log(
                        value,
                        lower_log=lower_logs[k],
                        upper_log=upper_logs[k],
                        upper_lambda=upper_lambda(name),
                        lower_lambda=config.lower(name),
                    )
                if all(trial_lambdas[name] == current.lambdas[name] for name in names):
                    break
                trial_fit, trial_objective = fitter.fit(
                    trial_lambdas, initial=current.fit.coefficients, reuse_source=current.fit
                )
                coefficient_fits.append(trial_fit)
                fit_indices.append(len(coefficient_fits) - 1)
                tolerances.append(fitter.tolerance)
                if trial_objective is None:
                    continue
                reference, candidate = rank_matched_objectives(
                    current.fit, objective, trial_fit, trial_objective
                )
                if candidate <= reference + ARMIJO_CONSTANT * scale * descent + ceiling_slack:
                    if penalty_step is not None and not _admits_penalty_hessian(trial_fit):
                        # B steps only to a fit that admits it: a shorter step is tried,
                        # and when none is admitted the exact path steps from here.
                        continue
                    accepted_fit = trial_fit
                    accepted_lambdas = trial_lambdas
                    accepted_objective = trial_objective
                    previous_fall = candidate - reference
                    break
            if not fit_indices:
                # Every trial collapsed onto the current point: nothing to move.
                newton_count -= 1
                remaining += 1
                if penalty_step is not None:
                    # A step on B that rounds onto this point is refused there: the
                    # exact Hessian is formed here, as after any refused step on B.
                    force_exact = True
                    continue
                if not stationary and norm < score_bar:
                    return converged_outcome(recorded)
                return finish("objective_rejected", recorded, norm)
            accepted = accepted_fit is not None
            if landing is not None:
                evidence = landing
            elif accepted and accepted_lambdas is not None and accepted_fit is not None:
                # The accepted fit's evidence and its next gradient pass read one penalty
                # geometry and inverse, formed here; the pass's lambdas and fit must match.
                accepted_inputs = (
                    laml_pass_inputs(layout, accepted_lambdas, accepted_fit)
                    if current.face is None
                    else None
                )
                evidence = _fresh_raw_evidence(
                    layout,
                    accepted_lambdas,
                    accepted_fit,
                    config,
                    face=current.face,
                    penalty_memo=penalty_memo,
                    inputs=accepted_inputs,
                    states=current.evidence.components,
                )
            else:
                evidence = current.evidence
            history.append(
                newton_iteration_record(
                    iteration=len(history) + 1,
                    state=current,
                    proposed_lambdas=proposed_lambdas,
                    lambdas_after=accepted_lambdas
                    if accepted and accepted_lambdas
                    else current.lambdas,
                    objective_after=accepted_objective
                    if accepted and accepted_objective is not None
                    else objective,
                    evidence=evidence,
                    fit_indices=tuple(fit_indices),
                    tolerances=tuple(tolerances),
                    accepted_fit=accepted_fit,
                    step_source=step_source if landing is None else "endpoint",
                    derivatives=recorded,
                    projected_gradient_norm=norm,
                    hessian_certificate=active_certificate,
                    ridge=ridge,
                    estimated_names=names,
                    endpoint_components=trial_names,
                )
            )
            if accepted:
                break
            if step_source == "interpolation" and remaining > 0:
                overshoot = None
                continue
            if penalty_step is not None and remaining > 0:
                # The derivative-free Hessian misjudged this point: form the exact
                # Hessian here, as after a refused quasi-Newton step.
                force_exact = True
                continue
            if reused and remaining > 0:
                # The memory misjudged this point: form the exact Hessian here
                # and step again before giving up on the line search.
                inverse_memory = None
                force_exact = True
                continue
            if step_source == "newton" and (not hessian_trusted or ridge != 0.0) and remaining > 0:
                # WPS16 4(e): a refused mixed or modified Newton step falls back to the
                # full quasi-Newton step from the same point, on the Hessian pass
                # already formed. Only a refused unmodified Newton step ends the search.
                newton_refused = True
                checked_curvature = hessian_pass
                continue
            # A dead line search with the gradient under the bar is convergence
            # at precision (the scalar path's classify_dead_feasible_exit).
            if not stationary and norm < score_bar:
                return converged_outcome(recorded)
            return finish("objective_rejected", recorded, norm)
        workspace.clear()
        assert accepted_fit is not None and accepted_lambdas is not None
        assert accepted_objective is not None
        if seed is not None:
            last_good_hessian = seed
            inverse_memory = _positive_definite_inverse(seed)
        previous = recorded
        previous_rho = rho
        previous_gradient = gradient
        previous_certificate = certificate
        stepped_on_penalty = penalty_step is not None
        previous_objective = objective
        accepted_count += 1
        if landing is not None:
            # A jump to a bound is no secant pair: the next step forms its own Hessian.
            landed.extend(trial_names)
            previous_rho = previous_gradient = None
            inverse_memory = last_good_hessian = None
            memory_reusable = False
            last_exact_positive_definite = None
        current = EndgameState(
            lambdas=accepted_lambdas,
            fit=accepted_fit,
            objective=accepted_objective,
            face=current.face,
            evidence=evidence,
            terminal_fit_index=fit_indices[-1],
        )


@dataclass(frozen=True)
class BracketRelease:
    """A refused cap component whose optimum the bracketed search located."""

    name: str
    lambdas: dict[str, float]
    fit: DenseSolverResult
    objective: float
    fits: tuple[DenseSolverResult, ...]
    tolerance: float
    outcome: BracketOutcome


@dataclass(frozen=True)
class BracketAttempt:
    """A bracketed search that made fits but found no root within the span."""

    name: str
    fits: tuple[DenseSolverResult, ...]
    tolerance: float
    outcome: BracketOutcome


def bracket_refused_component(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    name: str,
    endpoint_derivative: float,
    pending: NewtonEndgameOutcome,
    state: EndgameState,
    solver_config: DenseSolverConfig,
    efs_config: DistributionalEFSConfig,
    chunk_size: ChunkSize | None,
    phase_recorder: FitPhaseRecorder | None,
    reuse_session: _DenseObservedReuseSession,
    penalty_memo: _PenaltyEvaluationMemo | None = None,
) -> BracketRelease | BracketAttempt | None:
    """Search ``(lambda_cap, maximum_lambda_conditioning]`` for the optimum of one refused cap.

    ``phi(u) = dF/dtau = -g_k lambda_k`` at ``lambda_k = lambda_cap exp(u)``,
    every evaluation a warm-started fit plus a gradient pass.  ``None`` when
    the search never starts (no gradient for the component, or the signs do
    not bracket a root).
    """
    derivatives = pending.derivatives
    if derivatives is None or name not in derivatives.names:
        return None
    index = derivatives.names.index(name)
    cap = float(state.lambdas[name])
    phi_at_cap = -float(derivatives.gradient[index]) * cap
    log_span = math.log(efs_config.conditioning_limit(name)) - math.log(cap)
    if log_span <= 0.0:
        return None
    fitter = _TrialFitter(
        family,
        layout,
        y,
        likelihood_plan,
        face=state.face,
        solver_config=solver_config,
        objective_tolerance=efs_config.objective_tolerance,
        chunk_size=chunk_size,
        phase_recorder=phase_recorder,
        reuse_session=reuse_session,
        penalty_memo=penalty_memo,
    )
    dense = (
        bounded_predictor_matrices(layout, chunk_size=min(state.fit.resolved_chunk_size, 4096))
        if state.fit.resolved_chunk_size is not None
        else reuse_session.dense_matrices(layout, phase_recorder=phase_recorder)
    )
    made: list[tuple[float, DenseSolverResult, dict[str, float], float]] = []

    def evaluate(u: float) -> float:
        lambdas = dict(state.lambdas)
        lambdas[name] = cap * math.exp(u)
        warm = made[-1][1] if made else state.fit
        fit, objective = fitter.fit(lambdas, initial=warm.coefficients, reuse_source=warm)
        if objective is None:
            raise ValueError("bracket fit did not reach a stationary coefficient state")
        made.append((u, fit, lambdas, objective))
        with measure_phase(phase_recorder, _ENDGAME_PHASE):
            gradient = laml_derivatives(
                family,
                layout,
                y,
                likelihood_plan,
                lambdas=lambdas,
                fit=fit,
                dense_matrices=dense,
                step=efs_config.derivative_step,
                want_hessian=False,
                curvature="terminal",
            ).gradient
        return -float(gradient[index]) * lambdas[name]

    try:
        outcome = bracket_beyond_cap(phi_at_cap, endpoint_derivative, evaluate, log_span=log_span)
    except LamlDerivativeError:
        outcome = BracketOutcome(
            found=False, log_lambda_ratio=None, evaluations=len(made), bracket=(0.0, log_span)
        )
    fits = tuple(record[1] for record in made)
    if not outcome.found or outcome.log_lambda_ratio is None:
        if not fits:
            return None
        return BracketAttempt(name=name, fits=fits, tolerance=fitter.tolerance, outcome=outcome)
    root = outcome.log_lambda_ratio
    if made and made[-1][0] == root:
        _u, fit, lambdas, objective = made[-1]
    else:
        lambdas = dict(state.lambdas)
        lambdas[name] = cap * math.exp(root)
        warm = made[-1][1] if made else state.fit
        fit, objective_value = fitter.fit(lambdas, initial=warm.coefficients, reuse_source=warm)
        if objective_value is None:
            return BracketAttempt(
                name=name, fits=(*fits, fit), tolerance=fitter.tolerance, outcome=outcome
            )
        objective = objective_value
        fits = (*fits, fit)
    return BracketRelease(
        name=name,
        lambdas=lambdas,
        fit=fit,
        objective=objective,
        fits=fits,
        tolerance=fitter.tolerance,
        outcome=outcome,
    )


__all__ = [
    "ARMIJO_CONSTANT",
    "HANDOFF_REASONS",
    "NO_HANDOFF_REASONS",
    "BracketAttempt",
    "BracketOutcome",
    "BracketRelease",
    "EndgameState",
    "NewtonEndgameOutcome",
    "bfgs_direction",
    "bfgs_update",
    "bracket_beyond_cap",
    "bracket_refused_component",
    "newton_direction",
    "newton_iteration_record",
    "run_newton_endgame",
    "should_hand_off",
]
