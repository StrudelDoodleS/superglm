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
from dataclasses import dataclass, field, replace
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
from superglm.distributional.smoothing.counter_curvature import curves_everywhere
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
from superglm.distributional.smoothing.held import HeldPace, HeldStep, least_held_step
from superglm.distributional.smoothing.history import compact_coefficient_history
from superglm.distributional.smoothing.objective import (
    _complete_mapping,
    _laplace_objective,
    rank_matched_objectives,
)
from superglm.distributional.smoothing.penalty_face import PenaltyFace
from superglm.distributional.smoothing.penalty_geometry import _PenaltyEvaluationMemo
from superglm.distributional.solver.chunks import ChunkSize
from superglm.distributional.solver.curvature import CurvaturePolicyError
from superglm.distributional.solver.solver import _DenseObservedReuseSession
from superglm.distributional.timing import FitPhaseRecorder, measure_phase
from superglm.reml.convergence import (
    FLAT_DIRECTION_FREEZE_FLOOR,
    FlatDirectionDecision,
    evaluate_reml_candidate,
    freeze_flat_directions,
    project_reml_gradient,
)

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

# Minimum share of smoothing curvature removed by held coupling, or of a limited parameter's
# penalty curvature offset by counter-curved data, above which exact LAML Hessians are required.
_COUPLED = 0.1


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
    """Return whether ``fit`` keeps more than half its penalty curvature in every retained direction.

    ``v' H v > v' P v / 2`` (with ``H = D + P``) is equivalent to ``v' (H + D) v > 0``, checked
    with one Cholesky factor on the Laplace log-determinant subspace via
    ``counter_curvature.curves_everywhere``.
    """
    return curves_everywhere(fit, fit.terminal_penalized_curvature + fit.terminal_data_curvature)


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
            try:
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
            except CurvaturePolicyError:
                if reuse_source is None:
                    raise
                # NEON: A step this long ends where no curvature can be read: the accepted fit
                # stands, with no work of its own, and the caller tries a shorter step.
                curvature = replace(reuse_source.terminal_curvature, fallback_count=0)
                idle = {"iterations": 0, "history": (), "backtracking_steps": 0}
                return replace(reuse_source, terminal_curvature=curvature, **idle), None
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
                _reuse_source=reuse_source,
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
    Non-finite values or unformable held axes raise ``LamlDerivativeError``.
    """
    with measure_phase(phase_recorder, _ENDGAME_PHASE):
        try:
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
        except (ValueError, FloatingPointError, OverflowError) as error:
            raise LamlDerivativeError(str(error)) from error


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
    want_hessian: bool = False,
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
            want_hessian=want_hessian,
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


@dataclass
class _EndgameLoopState:
    """Mutable iteration, secant-memory and budget state for ``run_newton_endgame``."""

    current: EndgameState
    previous_objective: float
    remaining: int
    accepted_inputs: LamlPassInputs | None = None
    previous: LamlDerivatives | None = None
    previous_rho: NDArray[np.float64] | None = None
    previous_gradient: NDArray[np.float64] | None = None
    previous_certificate: NDArray[np.float64] | None = None
    previous_fall: float = 0.0
    stepped_on_penalty: bool = False
    penalty_refuted: bool = False
    shortened: bool = False
    accepted_count: int = 0
    consecutive_provenance_changes: int = 0
    inverse_memory: NDArray[np.float64] | None = None
    memory_reusable: bool = False
    last_good_hessian: NDArray[np.float64] | None = None
    last_exact_positive_definite: bool | None = None
    newton_count: int = 0
    bfgs_count: int = 0
    landed: list[str] = field(default_factory=list)
    pace: HeldPace = field(default_factory=HeldPace)

    @classmethod
    def from_initial(
        cls,
        state: EndgameState,
        history: Sequence[DistributionalEFSIteration],
        remaining: int,
    ) -> _EndgameLoopState:
        """Initialise loop state, inheriting the warm-up step's objective change if matched."""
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
        return cls(
            current=state,
            previous_objective=previous_objective,
            remaining=remaining,
            accepted_count=accepted_count,
        )

    def reset_curvature_memory(self) -> None:
        """Drop secant history, BFGS memory and exact-Hessian PD verdict."""
        self.previous_rho = None
        self.previous_gradient = None
        self.inverse_memory = None
        self.last_good_hessian = None
        self.memory_reusable = False
        self.last_exact_positive_definite = None

    def record_provenance(self, derivatives: LamlDerivatives) -> bool:
        """Track derivative-provenance switches; return True when two occur consecutively."""
        if self.previous is not None and derivatives.provenance != self.previous.provenance:
            self.consecutive_provenance_changes += 1
            self.reset_curvature_memory()
            return self.consecutive_provenance_changes >= 2
        self.consecutive_provenance_changes = 0
        return False

    def update_secant(self, rho: NDArray[np.float64], gradient: NDArray[np.float64]) -> bool:
        """Apply the BFGS secant update and test whether the last ``B`` step contracted."""
        if (
            self.inverse_memory is not None
            and self.previous_gradient is not None
            and self.previous_rho is not None
            and self.previous_gradient.shape == gradient.shape
        ):
            self.inverse_memory = bfgs_update(
                self.inverse_memory, rho - self.previous_rho, gradient - self.previous_gradient
            )
        # B takes the next step only where its last one at least halved the gradient along
        # itself, as a full Newton step on a right Hessian does; otherwise, as after a step
        # the line search cut short, the next step is exact.
        contracted = True
        if (
            self.stepped_on_penalty
            and self.previous_gradient is not None
            and self.previous_rho is not None
            and self.previous_gradient.shape == gradient.shape
        ):
            moved = rho - self.previous_rho
            contracted = abs(float(moved @ gradient)) <= 0.5 * abs(
                float(moved @ self.previous_gradient)
            )
        self.penalty_refuted = self.penalty_refuted or not contracted
        return contracted

    def record_convergence_landing(
        self,
        *,
        published: LamlDerivatives,
        trial_names: tuple[str, ...],
        trial_lambdas: dict[str, float],
        trial_fit: DenseSolverResult,
        trial_objective: float,
        evidence: _FreshRawEvidence,
        fit_index: int,
        objective: float,
    ) -> None:
        """Advance state after a kept endpoint landing at convergence."""
        self.landed.extend(trial_names)
        self.previous = published
        self.shortened = False
        self.previous_objective += trial_objective - objective
        self.reset_curvature_memory()
        self.current = EndgameState(
            lambdas=trial_lambdas,
            fit=trial_fit,
            objective=trial_objective,
            face=self.current.face,
            evidence=evidence,
            terminal_fit_index=fit_index,
        )

    def record_accepted_step(
        self,
        *,
        recorded: LamlDerivatives,
        rho: NDArray[np.float64],
        gradient: NDArray[np.float64],
        certificate: NDArray[np.float64],
        objective: float,
        penalty_used: bool,
        shortened: bool,
        seed: NDArray[np.float64] | None,
        landing: _FreshRawEvidence | None,
        trial_names: tuple[str, ...],
        accepted_lambdas: dict[str, float],
        accepted_fit: DenseSolverResult,
        accepted_objective: float,
        evidence: _FreshRawEvidence,
        fit_index: int,
    ) -> None:
        """Advance state after an accepted line-search or endpoint-landing step."""
        if seed is not None:
            self.last_good_hessian = seed
            self.inverse_memory = _positive_definite_inverse(seed)
        self.previous = recorded
        self.previous_rho = rho
        self.previous_gradient = gradient
        self.previous_certificate = certificate
        self.stepped_on_penalty = penalty_used
        self.shortened = shortened
        self.previous_objective = objective
        self.accepted_count += 1
        if landing is not None:
            # A jump to a bound is no secant pair: the next step forms its own Hessian.
            self.landed.extend(trial_names)
            self.reset_curvature_memory()
        self.current = EndgameState(
            lambdas=accepted_lambdas,
            fit=accepted_fit,
            objective=accepted_objective,
            face=self.current.face,
            evidence=evidence,
            terminal_fit_index=fit_index,
        )


@dataclass(frozen=True)
class _StepProposal:
    """Candidate log-lambda direction and provenance from one step-selection pass."""

    step: NDArray[np.float64]
    gradient: NDArray[np.float64]
    step_source: Literal["newton", "bfgs", "interpolation"]
    ridge: float | None
    hessian_pass: LamlDerivatives | None
    hessian_trusted: bool
    active_certificate: float | None
    seed: NDArray[np.float64] | None
    reused: bool
    penalty_used: bool
    held: HeldStep | None


@dataclass(frozen=True)
class _TrialOutcome:
    """Result of evaluating endpoint landings and Armijo backtracks for one step."""

    proposed_lambdas: dict[str, float]
    fit_indices: list[int]
    tolerances: list[float]
    accepted_fit: DenseSolverResult | None
    accepted_lambdas: dict[str, float] | None
    accepted_objective: float | None
    landing: _FreshRawEvidence | None
    accepted_fall: float | None
    shortened: bool


class _NewtonEndgame:
    """Executes the box-constrained Newton endgame loop with explicit state."""

    def __init__(
        self,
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
        endpoint_trial: Callable[
            [EndgameState, Mapping[str, float], tuple[str, ...]], tuple[str, ...]
        ]
        | None = None,
        entry: EntryGradient | None = None,
        penalty_memo: _PenaltyEvaluationMemo | None = None,
    ) -> None:
        self.family = family
        self.layout = layout
        self.y = y
        self.likelihood_plan = likelihood_plan
        self.config = efs_config
        self.stationary = efs_config.outer == "efs+stationary"
        self.penalty_first = efs_config.newton_hessian == "penalty"
        self.tolerance = efs_config.stationarity_tolerance
        self.cap_bar = efs_config.tolerance if cap_tolerance is None else float(cap_tolerance)
        self.released = {} if upper_bounds is None else dict(upper_bounds)
        remaining = (
            int(budget)
            if budget is not None
            else (efs_config.max_newton_iterations or efs_config.max_iterations)
        )
        self.penalty_memo = penalty_memo
        self.fitter = _TrialFitter(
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
        if entry is not None and entry.fit is not state.fit:
            entry = None
        self.entry = entry
        self.dense = (
            _derivative_matrices(layout, state.fit, reuse_session, phase_recorder)
            if entry is None
            else entry.dense
        )
        self.phase_recorder = phase_recorder
        self.reuse_session = reuse_session
        self.history = history
        self.coefficient_fits = coefficient_fits
        self.endpoint_trial = endpoint_trial
        self.loop = _EndgameLoopState.from_initial(state, history, remaining)
        bar = self.tolerance if self.stationary else self.cap_bar
        self.loop.pace = HeldPace(least_held_step(bar))

    def _upper_lambda(self, name: str) -> float:
        """Effective upper bound for ``name``, honouring any cap-release override."""
        return float(self.released.get(name, self.config.upper(name)))

    def _finish(
        self,
        kind: EndgameKind,
        derivatives: LamlDerivatives | None,
        norm: float | None,
        workspace: LamlDerivativeWorkspace,
        caps: tuple[str, ...] = (),
    ) -> NewtonEndgameOutcome:
        """Compact retained coefficient fits and package the terminal endgame outcome."""
        loop = self.loop
        compact_coefficient_history(
            self.coefficient_fits,
            self.history,
            terminal_fit_index=loop.current.terminal_fit_index,
            config=self.config,
        )
        return NewtonEndgameOutcome(
            kind=kind,
            state=loop.current,
            derivatives=derivatives,
            projected_gradient_norm=norm,
            cap_pressure=caps,
            newton_iterations=loop.newton_count,
            bfgs_iterations=loop.bfgs_count,
            endpoint_components=tuple(loop.landed),
            endpoint_rows=workspace.endpoint_rows(loop.current.fit),
        )

    @property
    def _steps_beside(self) -> bool:
        """Return whether held coefficients step beside the smoothing penalties.

        Only then are shortened steps recorded, because a kept or partial Hessian
        can stay too weak on held-coefficient curvature and cut back every step.
        """
        return bool(self.layout.held)

    def _derivative_pass(
        self, want_hessian: bool, workspace: LamlDerivativeWorkspace
    ) -> LamlDerivatives:
        """Evaluate exact LAML derivatives at the current state.

        After a shortened step, a Hessian pass computes full second derivatives
        for held scales instead of average information, using a fresh row pass.
        """
        layout = self.layout
        full = want_hessian and self.loop.shortened and bool(layout.held_scales)
        if full:
            layout = replace(layout, held_scales=())
            # Release memory only: the pass cannot reuse cached averaged-scale rows.
            workspace.clear()
        derivatives = _exact_pass(
            self.family,
            layout,
            self.y,
            self.likelihood_plan,
            state=self.loop.current,
            dense=self.dense,
            config=self.config,
            want_hessian=want_hessian,
            workspace=workspace,
            phase_recorder=self.phase_recorder,
            reuse_session=self.reuse_session,
            inputs=self.loop.accepted_inputs,
        )
        if full and derivatives.held is not None:
            # Keep ``scale=True`` so ``HeldPace`` retains its scale trust-region and tail rules.
            derivatives = replace(derivatives, held=replace(derivatives.held, scale=True))
        return derivatives

    def _endpoint_names(
        self, names: tuple[str, ...], log_steps: NDArray[np.float64]
    ) -> tuple[str, ...]:
        """Flat tails to land on their upper bounds beside ``log_steps``; spends their trial."""
        if self.endpoint_trial is None or self.loop.remaining <= 0:
            return ()
        steps = dict(zip(names, log_steps.tolist(), strict=True))
        return self.endpoint_trial(self.loop.current, steps, names)

    def _landed_evidence(
        self,
        objective: float,
        score_scale: float,
        trial_lambdas: Mapping[str, float],
        trial_fit: DenseSolverResult,
        trial_objective: float | None,
    ) -> _FreshRawEvidence | None:
        """Fresh evidence at a kept endpoint trial whose objective is no worse."""
        if trial_objective is None:
            return None
        current = self.loop.current
        reference, landed_objective = rank_matched_objectives(
            current.fit, objective, trial_fit, trial_objective
        )
        if landed_objective > reference + self.config.objective_tolerance * score_scale:
            return None
        return _fresh_raw_evidence(
            self.layout,
            trial_lambdas,
            trial_fit,
            self.config,
            face=current.face,
            penalty_memo=self.penalty_memo,
            states=current.evidence.components,
        )

    def _classify_flat_directions(
        self,
        projected: NDArray[np.float64],
        curvature: NDArray[np.float64],
        penalty_ranks: NDArray[np.float64],
        estimated_mask: NDArray[np.bool_],
        *,
        objective: float,
    ) -> FlatDirectionDecision:
        """Freeze flat directions under WPS16 step 4(b) for the active schedule."""
        return freeze_flat_directions(
            projected,
            curvature,
            penalty_ranks,
            estimated_mask,
            objective=objective,
            tolerance=self.tolerance,
            step_bound=self.config.max_log_step if self.stationary else None,
            gradient_bar=None
            if self.stationary
            else max(0.1 * self.tolerance, FLAT_DIRECTION_FREEZE_FLOOR)
            * self.config.scale(objective),
        )

    def _converged_outcome(
        self,
        published: LamlDerivatives,
        workspace: LamlDerivativeWorkspace,
        *,
        names: tuple[str, ...],
        gradient: NDArray[np.float64],
        norm: float,
        score_bar: float,
        score_scale: float,
        blocking: NDArray[np.bool_],
    ) -> NewtonEndgameOutcome:
        """Classify a converged point as ``gradient_unresolved``, ``cap_pressure`` or ``stationary``."""
        if bool(np.any(blocking)):
            return self._finish("gradient_unresolved", published, norm, workspace)
        # A component at its upper bound is under cap pressure only when its
        # gradient is materially outward; within the bar it is KKT-stationary
        # at the box bound.
        current = self.loop.current
        caps = tuple(
            name
            for k, name in enumerate(names)
            if current.lambdas[name] == self._upper_lambda(name)
            and gradient[k] < -(score_bar if self.stationary else self.cap_bar * score_scale)
        )
        if caps:
            return self._finish("cap_pressure", published, norm, workspace, caps)
        return self._finish("stationary", published, norm, workspace)

    def _land_at_convergence(
        self,
        published: LamlDerivatives,
        *,
        names: tuple[str, ...],
        objective: float,
        score_scale: float,
        norm: float,
    ) -> bool:
        """Before a converged point is returned, land its untried flat tails; True if moved.

        The landing is no step of the iteration, so Wood's objective-change bar
        stays anchored to the last step and the secant memory is dropped.
        """
        loop = self.loop
        trial_names = self._endpoint_names(names, np.zeros(len(names)))
        if not trial_names:
            return False
        loop.newton_count += 1
        loop.remaining -= 1
        current = loop.current
        trial_lambdas = dict(current.lambdas)
        trial_lambdas.update({name: self._upper_lambda(name) for name in trial_names})
        trial_fit, trial_objective = self.fitter.fit(
            trial_lambdas, initial=current.fit.coefficients, reuse_source=current.fit
        )
        self.coefficient_fits.append(trial_fit)
        fit_index = len(self.coefficient_fits) - 1
        evidence = self._landed_evidence(
            objective, score_scale, trial_lambdas, trial_fit, trial_objective
        )
        kept = evidence is not None and trial_objective is not None
        self.history.append(
            newton_iteration_record(
                iteration=len(self.history) + 1,
                state=current,
                proposed_lambdas=trial_lambdas,
                lambdas_after=trial_lambdas if kept else current.lambdas,
                objective_after=trial_objective if kept else objective,
                evidence=evidence if kept else current.evidence,
                fit_indices=(fit_index,),
                tolerances=(self.fitter.tolerance,),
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
        assert evidence is not None and trial_objective is not None
        loop.record_convergence_landing(
            published=published,
            trial_names=trial_names,
            trial_lambdas=trial_lambdas,
            trial_fit=trial_fit,
            trial_objective=trial_objective,
            evidence=evidence,
            fit_index=fit_index,
            objective=objective,
        )
        return True

    def _propose_step(
        self,
        *,
        derivatives: LamlDerivatives,
        workspace: LamlDerivativeWorkspace,
        rho: NDArray[np.float64],
        gradient: NDArray[np.float64],
        active: NDArray[np.bool_],
        active_index: NDArray[np.intp],
        active_pairs: tuple[NDArray[np.intp], NDArray[np.intp]],
        count: int,
        norm: float,
        overshoot: float | None,
        checked_curvature: LamlDerivatives | None,
        refresh: bool,
        force_exact: bool,
        penalty_barred: bool,
        newton_refused: bool,
    ) -> _StepProposal | NewtonEndgameOutcome:
        """Select the next step direction along the interpolation -> B -> BFGS -> exact ladder."""
        loop = self.loop
        held = derivatives.held
        hessian_pass: LamlDerivatives | None = None
        hessian_trusted = False
        active_certificate: float | None = None
        ridge: float | None = None
        # A trusted exact Hessian becomes the memory once its step is accepted: the
        # quasi-Newton retry of a refused modified step would repeat it from |Lambda|.
        seed: NDArray[np.float64] | None = None
        # Require exact LAML Hessians when held coupling or counter-curvature exceeds _COUPLED.
        coupled = derivatives.counter > _COUPLED or (
            held is not None
            and np.any(
                np.diag(held.reduction) > _COUPLED * np.abs(np.diag(derivatives.penalty_hessian))
            )
        )
        reused = loop.inverse_memory is not None and loop.memory_reusable and not force_exact
        reused = reused and not coupled
        # The pass's derivative-free Hessian steps when it passes the test an exact
        # Hessian's step must pass to be unmodified Newton (a Cholesky factor of its
        # scaled active block) at a fit that admits it. An exact Hessian already formed
        # here, one an old indefinite verdict asks for, a refusal at this point, or a
        # refutation since the last exact pass takes the exact path.
        penalty_step: NDArray[np.float64] | None = None
        if (
            self.penalty_first
            and overshoot is None
            and checked_curvature is None
            and not (refresh or force_exact or loop.penalty_refuted or penalty_barred)
            and not coupled
        ):
            try:
                direction, raised = newton_direction(
                    gradient,
                    derivatives.penalty_hessian - (0.0 if held is None else held.reduction),
                    active,
                    max_log_step=self.config.max_log_step,
                )
            except np.linalg.LinAlgError:
                pass
            else:
                penalty_step = direction if raised == 0.0 else None
        step_source: Literal["newton", "bfgs", "interpolation"]
        if overshoot is not None:
            assert loop.previous_rho is not None
            step = (overshoot - 1.0) * (rho - loop.previous_rho)
            step_source = "interpolation"
            reused = False
        elif penalty_step is not None:
            step = penalty_step
            ridge = 0.0
            step_source = "newton"
            reused = False
        elif reused:
            assert loop.inverse_memory is not None
            step = bfgs_direction(
                gradient, loop.inverse_memory, active, max_log_step=self.config.max_log_step
            )
            step_source = "bfgs"
            loop.bfgs_count += 1
        else:
            hessian: NDArray[np.float64] | None = None
            certified = np.zeros(count, dtype=bool)
            try:
                hessian_pass = checked_curvature or self._derivative_pass(True, workspace)
            except LamlDerivativeError:
                hessian_pass = None
            if hessian_pass is not None:
                loop.penalty_refuted = False
                hessian = hessian_pass.hessian
                assert hessian is not None and hessian_pass.hessian_certificate is not None
                held = hessian_pass.held
                if held is not None:
                    gradient = derivatives.gradient + held.response.T @ held.gradient
                if active_index.size:
                    active_block = hessian[active_pairs]
                    active_certificate = float(
                        np.max(hessian_pass.hessian_certificate[active_pairs])
                    )
                    # The active terms whose curvature the certificate signs on its own,
                    # either sign: a certified negative curvature is the modified Newton
                    # step's to take (``newton_direction``'s |Lambda|, WPS16 4(d)).
                    certified = active & (
                        self.config.hessian_certificate_fraction * np.abs(np.diag(hessian))
                        > active_certificate
                    )
                    hessian_trusted = bool(np.all(certified[active_index]))
                    loop.last_exact_positive_definite = bool(
                        np.min(np.linalg.eigvalsh(active_block)) > 0.0
                    )
                else:
                    active_certificate = 0.0
                    hessian_trusted = True
                    loop.last_exact_positive_definite = True
            if hessian_trusted and not newton_refused:
                assert hessian is not None
                try:
                    step, ridge_value = newton_direction(
                        gradient, hessian, active, max_log_step=self.config.max_log_step
                    )
                except np.linalg.LinAlgError:
                    return self._finish("objective_rejected", hessian_pass, norm, workspace)
                ridge = float(ridge_value)
                seed = hessian
                # |Lambda| reverses the curvature of every direction it
                # flipped, so a memory seeded from it misjudges the next
                # step there: that step forms the exact Hessian again, as
                # modified Newton does at every iteration (Wood 2008 §3.4).
                loop.memory_reusable = ridge == 0.0
                step_source = "newton"
            else:
                if loop.inverse_memory is None:
                    # Seed the memory from the last trusted exact Hessian, else
                    # the identity (Nocedal and Wright 2006 §6.1).
                    loop.inverse_memory = (
                        np.eye(count)
                        if loop.last_good_hessian is None
                        else _positive_definite_inverse(loop.last_good_hessian)
                    )
                loop.memory_reusable = False
                step_source = "bfgs"
                if hessian is not None and np.any(certified) and not newton_refused:
                    # WPS16 4(b) and (e): the exact Hessian steps the terms it certifies
                    # and the rest take the quasi-Newton step on their own block. Both
                    # blocks are positive definite, so the step descends.
                    try:
                        step, ridge_value = newton_direction(
                            gradient, hessian, certified, max_log_step=self.config.max_log_step
                        )
                    except np.linalg.LinAlgError:
                        pass
                    else:
                        step += bfgs_direction(
                            gradient,
                            loop.inverse_memory,
                            active & ~certified,
                            max_log_step=self.config.max_log_step,
                        )
                        ridge = float(ridge_value)
                        step_source = "newton"
                if step_source == "bfgs":
                    step = bfgs_direction(
                        gradient, loop.inverse_memory, active, max_log_step=self.config.max_log_step
                    )
                    loop.bfgs_count += 1
        return _StepProposal(
            step=step,
            gradient=gradient,
            step_source=step_source,
            ridge=ridge,
            hessian_pass=hessian_pass,
            hessian_trusted=hessian_trusted,
            active_certificate=active_certificate,
            seed=seed,
            reused=reused,
            penalty_used=penalty_step is not None,
            held=held,
        )

    def _evaluate_step_trials(
        self,
        *,
        names: tuple[str, ...],
        rho: NDArray[np.float64],
        lower_logs: NDArray[np.float64],
        upper_logs: NDArray[np.float64],
        gradient: NDArray[np.float64],
        step: NDArray[np.float64],
        held: HeldStep | None,
        trial_names: tuple[str, ...],
        objective: float,
        score_scale: float,
        penalty_used: bool,
    ) -> _TrialOutcome:
        """Evaluate any flat-tail endpoint trial first, else run Armijo backtracking."""
        current = self.loop.current
        descent = float(gradient @ step)
        coefficients = current.fit.coefficients
        coefficient_step = np.zeros(len(coefficients))
        if held is not None:
            descent += float(held.gradient @ held.step)
            coefficient_step = held.start(step)
        proposed_lambdas = dict(current.lambdas)
        for k, name in enumerate(names):
            value = float(np.clip(rho[k] + step[k], lower_logs[k], upper_logs[k]))
            proposed_lambdas[name] = _lambda_from_log(
                value,
                lower_log=lower_logs[k],
                upper_log=upper_logs[k],
                upper_lambda=self._upper_lambda(name),
                lower_lambda=self.config.lower(name),
            )
        fit_indices: list[int] = []
        tolerances: list[float] = []
        accepted_fit: DenseSolverResult | None = None
        accepted_lambdas: dict[str, float] | None = None
        accepted_objective: float | None = None
        accepted_fall: float | None = None
        shortened = False
        ceiling_slack = self.config.objective_tolerance * score_scale
        landing: _FreshRawEvidence | None = None
        at, readable = list(self.layout.held), 1.0
        if trial_names:
            # The first candidate: the full step with the flat tails on their bounds.
            trial_lambdas = dict(proposed_lambdas)
            trial_lambdas.update({name: self._upper_lambda(name) for name in trial_names})
            trial_fit, trial_objective = self.fitter.fit(
                trial_lambdas, initial=coefficients + coefficient_step, reuse_source=current.fit
            )
            self.coefficient_fits.append(trial_fit)
            fit_indices.append(len(self.coefficient_fits) - 1)
            tolerances.append(self.fitter.tolerance)
            landing = self._landed_evidence(
                objective, score_scale, trial_lambdas, trial_fit, trial_objective
            )
            if penalty_used and not _admits_penalty_hessian(trial_fit):
                landing = None  # a trial of a step on B where B is not admitted
            if landing is not None:
                accepted_fit = trial_fit
                accepted_lambdas = proposed_lambdas = trial_lambdas
                accepted_objective = trial_objective
        for backtrack in range(self.config.max_backtracks + 1 if landing is None else 0):
            scale = self.config.backtrack_factor**backtrack
            trial_lambdas = dict(current.lambdas)
            for k, name in enumerate(names):
                value = float(np.clip(rho[k] + scale * step[k], lower_logs[k], upper_logs[k]))
                trial_lambdas[name] = _lambda_from_log(
                    value,
                    lower_log=lower_logs[k],
                    upper_log=upper_logs[k],
                    upper_lambda=self._upper_lambda(name),
                    lower_lambda=self.config.lower(name),
                )
            if all(trial_lambdas[name] == current.lambdas[name] for name in names):
                break
            start = coefficients + scale * coefficient_step
            trial_fit, trial_objective = self.fitter.fit(
                trial_lambdas, initial=start, reuse_source=current.fit
            )
            self.coefficient_fits.append(trial_fit)
            fit_indices.append(len(self.coefficient_fits) - 1)
            tolerances.append(self.fitter.tolerance)
            started = np.array_equal(trial_fit.coefficients[at], start[at])
            if not started:
                # The solver fell back to the accepted fit when ``start`` was invalid; shrink the trust region.
                readable = scale * self.config.backtrack_factor
            if trial_objective is None:
                continue
            reference, candidate_objective = rank_matched_objectives(
                current.fit, objective, trial_fit, trial_objective
            )
            if candidate_objective <= reference + ARMIJO_CONSTANT * scale * descent + ceiling_slack:
                if penalty_used and not _admits_penalty_hessian(trial_fit):
                    # B steps only to a fit that admits it: a shorter step is tried,
                    # and when none is admitted the exact path steps from here.
                    continue
                accepted_fit = trial_fit
                accepted_lambdas = trial_lambdas
                accepted_objective = trial_objective
                accepted_fall = candidate_objective - reference
                break
            # A trial refused on its objective shows the step overshot; an invalid start
            # says nothing about local curvature.
            shortened = shortened or (started and self._steps_beside)
        if held is not None:
            self.loop.pace.learn(readable)
        return _TrialOutcome(
            proposed_lambdas=proposed_lambdas,
            fit_indices=fit_indices,
            tolerances=tolerances,
            accepted_fit=accepted_fit,
            accepted_lambdas=accepted_lambdas,
            accepted_objective=accepted_objective,
            landing=landing,
            accepted_fall=accepted_fall,
            shortened=shortened,
        )

    def run(self) -> NewtonEndgameOutcome:
        """Iterate gradient checks, step proposals and line searches until termination."""
        loop = self.loop
        while True:
            compact_coefficient_history(
                self.coefficient_fits,
                self.history,
                terminal_fit_index=loop.current.terminal_fit_index,
                config=self.config,
            )
            if self.entry is not None:
                derivatives, workspace, self.entry = (
                    self.entry.derivatives,
                    self.entry.workspace,
                    None,
                )
            else:
                workspace = LamlDerivativeWorkspace()
                try:
                    derivatives = self._derivative_pass(False, workspace)
                except LamlDerivativeError:
                    # The accepted fit remains valid when its derivative evaluation
                    # fails. Let the outer loop resume EFS from it; a gradient from the
                    # preceding point cannot certify or step from this state.
                    return self._finish("derivative_unavailable", None, None, workspace)

            names = derivatives.names
            count = len(names)
            rho = np.array([math.log(loop.current.lambdas[name]) for name in names])
            upper_logs = np.array([math.log(self._upper_lambda(name)) for name in names])
            lower_logs = np.array([math.log(self.config.lower(name)) for name in names])
            if loop.record_provenance(derivatives):
                return self._finish("gradient_unresolved", derivatives, None, workspace)
            gradient = derivatives.gradient
            if derivatives.held is not None:  # Profiled gradient with held columns following.
                gradient = gradient + derivatives.held.response.T @ derivatives.held.gradient
            certificate = derivatives.gradient_certificate
            contracted = loop.update_secant(rho, gradient)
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
            if loop.inverse_memory is not None and loop.memory_reusable:
                estimate = _hessian_from_inverse(loop.inverse_memory)
            judged_on_penalty = estimate is None
            if estimate is None:
                estimate = derivatives.penalty_hessian
            # B models the exact Hessian only at a fit that keeps more than half its penalty's
            # curvature in every direction; at any other it neither steps nor judges the stop.
            penalty_barred = self.penalty_first and not _admits_penalty_hessian(loop.current.fit)
            objective = float(loop.current.objective)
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
            score_bar = self.config.score_bar(objective, float(np.max(certificate, initial=0.0)))
            blocking = certificate > score_bar
            ranks_by_name = {
                component.name: component.rank for component in loop.current.evidence.components
            }
            penalty_ranks = np.array([ranks_by_name.get(name, 1.0) for name in names])

            freeze = self._classify_flat_directions(
                projected,
                derivatives.penalty_hessian if self.stationary else estimate,
                penalty_ranks,
                estimated_mask,
                objective=objective,
            )
            checked_curvature: LamlDerivatives | None = None
            if self.stationary and np.any(freeze.frozen & (projected > 0.0)):
                # A positive score descends away from the upper tail. The penalty
                # Hessian omits likelihood derivatives that can turn it concave.
                # Check the actual row before holding an inward-pulling term.
                try:
                    checked_curvature = self._derivative_pass(True, workspace)
                except LamlDerivativeError:
                    return self._finish("gradient_unresolved", derivatives, None, workspace)
                assert checked_curvature.hessian is not None
                estimate = checked_curvature.hessian
                judged_on_penalty = loop.penalty_refuted = False
                freeze = self._classify_flat_directions(
                    projected, estimate, penalty_ranks, estimated_mask, objective=objective
                )
            frozen = np.asarray(freeze.frozen, dtype=bool)
            # Only outward scores are projected off a bound. Curvature coupled to
            # such a term must not displace the free Newton coordinates
            # (``bound_held_directions``). A score its certificate cannot sign
            # holds nothing: that term keeps its Fellner--Schall step.
            frozen = frozen | ((projected != gradient) & ~fs_stepped)
            stop_gradient = np.where(frozen, 0.0, projected)
            candidate = evaluate_reml_candidate(
                iteration=loop.accepted_count,
                objective=objective,
                previous_objective=loop.previous_objective,
                projected_gradient=stop_gradient,
                tolerance=self.tolerance,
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
                    and loop.last_exact_positive_definite is not False
                    and not (judged_on_penalty and (loop.penalty_refuted or penalty_barred))
                )
            else:
                positive_definite = True

            if self.stationary and frozen.all():
                # Every direction at this accepted coefficient mode passed the
                # current gradient/curvature or outward-bound test. There is no
                # Newton block to differentiate a second time.
                if self._land_at_convergence(
                    checked_curvature or derivatives,
                    names=names,
                    objective=objective,
                    score_scale=score_scale,
                    norm=norm,
                ):
                    continue
                return self._converged_outcome(
                    checked_curvature or derivatives,
                    workspace,
                    names=names,
                    gradient=gradient,
                    norm=norm,
                    score_bar=score_bar,
                    score_scale=score_scale,
                    blocking=blocking,
                )

            # A third arm beside Wood's criterion, on the objective's scale: the
            # Newton decrement 0.5 * g' H^-1 g must be below the bar too. A bound on
            # step length in log lambda never fires where the objective is flat to
            # round-off.
            remaining_gain = 0.0
            if candidate.converged and active_index.size:
                try:
                    probe_step, _probe_ridge = newton_direction(
                        stop_gradient, estimate, active, max_log_step=self.config.max_log_step
                    )
                    remaining_gain = float(-0.5 * stop_gradient @ probe_step)
                except np.linalg.LinAlgError:
                    remaining_gain = math.inf
            viable_curvature = positive_definite and not bool(np.any(freeze.shoulder))
            if (
                candidate.converged
                and viable_curvature
                and remaining_gain <= self.tolerance * score_scale
            ):
                if self._land_at_convergence(
                    checked_curvature or derivatives,
                    names=names,
                    objective=objective,
                    score_scale=score_scale,
                    norm=norm,
                ):
                    continue
                if self.stationary:
                    # The strict schedule's stop stands on the exact Hessian at this point.
                    if checked_curvature is None:
                        try:
                            checked_curvature = self._derivative_pass(True, workspace)
                        except LamlDerivativeError:
                            return self._finish("gradient_unresolved", derivatives, norm, workspace)
                    exact = checked_curvature.hessian
                    assert exact is not None
                    viable_curvature = _positive_definite_on(exact, active)
                    if viable_curvature and not _positive_definite_on(exact, ~frozen):
                        # It curves downward along a free term whose slope has no sign to step on.
                        return self._finish(
                            "gradient_unresolved", checked_curvature, norm, workspace
                        )
                if viable_curvature:
                    return self._converged_outcome(
                        checked_curvature or derivatives,
                        workspace,
                        names=names,
                        gradient=gradient,
                        norm=norm,
                        score_bar=score_bar,
                        score_scale=score_scale,
                        blocking=blocking,
                    )
                # The step from here is the exact Hessian's, not the memory's it refuted.
                loop.memory_reusable = False
            if bool(np.any(blocking)):
                # Within its certificate the gradient cannot be told from zero: the
                # endgame can make no certified progress on such a component.
                effective = np.sign(stop_gradient) * np.maximum(
                    np.abs(stop_gradient) - certificate, 0.0
                )
                limited = evaluate_reml_candidate(
                    iteration=loop.accepted_count,
                    objective=objective,
                    previous_objective=loop.previous_objective,
                    projected_gradient=effective,
                    tolerance=self.tolerance,
                    gradient_bar=score_bar,
                )
                if limited.converged:
                    return self._finish("gradient_unresolved", derivatives, norm, workspace)
            if loop.remaining <= 0:
                return self._finish("max_iterations", derivatives, norm, workspace)

            refresh = (
                candidate.converged
                and remaining_gain <= self.tolerance * score_scale
                and loop.last_exact_positive_definite is False
            )
            if refresh:
                # Accepted BFGS steps can leave the region where the last exact
                # Hessian was indefinite, so refresh it before the next step; the
                # inverse memory stays for the unavailable-Hessian fallback.
                loop.memory_reusable = False

            # The step.  Back into the last step where it overshot; else the Newton step
            # on the derivative-free Hessian where it may step; else a quasi-Newton step
            # from the memory when one holds; else one exact Hessian pass on the gradient
            # pass's stencils.  A refused interpolation, derivative-free or quasi-Newton
            # step comes back here for the next of these at this point.
            overshoot = (
                None
                if loop.previous_rho is None
                or loop.previous_gradient is None
                or loop.previous_certificate is None
                or derivatives.held is not None
                else overshoot_minimiser(
                    rho - loop.previous_rho,
                    loop.previous_fall,
                    (loop.previous_gradient, loop.previous_certificate),
                    (gradient, certificate),
                    self.config.objective_tolerance * score_scale,
                )
            )
            # A shortened step or a non-contracting B step takes the exact Hessian path.
            force_exact = loop.shortened or not contracted
            if loop.shortened and loop.memory_reusable:
                # Drop reusable memory as after a refused step so an untrusted or failed
                # exact pass reseeds from the last trusted Hessian instead.
                loop.inverse_memory = None
            newton_refused = False
            while True:
                proposal = self._propose_step(
                    derivatives=derivatives,
                    workspace=workspace,
                    rho=rho,
                    gradient=gradient,
                    active=active,
                    active_index=active_index,
                    active_pairs=active_pairs,
                    count=count,
                    norm=norm,
                    overshoot=overshoot,
                    checked_curvature=checked_curvature,
                    refresh=refresh,
                    force_exact=force_exact,
                    penalty_barred=penalty_barred,
                    newton_refused=newton_refused,
                )
                if isinstance(proposal, NewtonEndgameOutcome):
                    return proposal
                step = proposal.step
                recorded = derivatives if proposal.hessian_pass is None else proposal.hessian_pass
                update = loop.current.evidence.update
                if update is not None:
                    for k in np.flatnonzero(fs_stepped & ~frozen):
                        step[k] = float(update.log_steps[names[k]])
                step[frozen] = 0.0
                trial_names = self._endpoint_names(names, step)
                if not np.any(step != 0.0) and not trial_names:
                    if proposal.step_source == "interpolation":
                        # Freezing erased the step back along the last one: the next
                        # direction is tried, as after a refused one.
                        overshoot = None
                        continue
                    # Nothing to move (every direction frozen or at a bound): a
                    # gradient under the bar is the stationary point.
                    if not self.stationary and norm < score_bar:
                        return self._converged_outcome(
                            recorded,
                            workspace,
                            names=names,
                            gradient=gradient,
                            norm=norm,
                            score_bar=score_bar,
                            score_scale=score_scale,
                            blocking=blocking,
                        )
                    return self._finish("objective_rejected", recorded, norm, workspace)

                held = proposal.held
                slope = np.where(active, proposal.gradient, 0.0)
                if (
                    held is not None
                    and proposal.hessian_trusted
                    and proposal.ridge == 0.0
                    and not (trial_names or np.any(freeze.shoulder))
                    and held.length <= loop.pace.least
                    and float(np.max(np.abs(slope), initial=0.0)) < score_bar
                    and -0.5 * float(slope @ step) <= self.tolerance * score_scale
                ):
                    # The exact Hessian leaves no held or smoothing step above tolerance, whereas
                    # the earlier stop check used the gradient pass's approximate held curvature.
                    return self._converged_outcome(
                        recorded,
                        workspace,
                        names=names,
                        gradient=proposal.gradient,
                        norm=norm,
                        score_bar=score_bar,
                        score_scale=score_scale,
                        blocking=blocking,
                    )
                if held is not None:
                    assert derivatives.held is not None
                    held = loop.pace.step(held, derivatives.held)
                loop.newton_count += 1
                loop.remaining -= 1
                search = self._evaluate_step_trials(
                    names=names,
                    rho=rho,
                    lower_logs=lower_logs,
                    upper_logs=upper_logs,
                    gradient=proposal.gradient,
                    step=step,
                    held=held,
                    trial_names=trial_names,
                    objective=objective,
                    score_scale=score_scale,
                    penalty_used=proposal.penalty_used,
                )
                if search.accepted_fall is not None:
                    loop.previous_fall = search.accepted_fall
                if not search.fit_indices:
                    # Every trial collapsed onto the current point: nothing to move.
                    loop.newton_count -= 1
                    loop.remaining += 1
                    if proposal.penalty_used:
                        # A step on B that rounds onto this point is refused there: the
                        # exact Hessian is formed here, as after any refused step on B.
                        force_exact = True
                        continue
                    if not self.stationary and norm < score_bar:
                        return self._converged_outcome(
                            recorded,
                            workspace,
                            names=names,
                            gradient=gradient,
                            norm=norm,
                            score_bar=score_bar,
                            score_scale=score_scale,
                            blocking=blocking,
                        )
                    return self._finish("objective_rejected", recorded, norm, workspace)
                accepted = search.accepted_fit is not None
                if search.landing is not None:
                    evidence = search.landing
                elif (
                    accepted
                    and search.accepted_lambdas is not None
                    and search.accepted_fit is not None
                ):
                    # The accepted fit's evidence and its next gradient pass read one penalty
                    # geometry and inverse, formed here; the pass's lambdas and fit must match.
                    loop.accepted_inputs = (
                        laml_pass_inputs(self.layout, search.accepted_lambdas, search.accepted_fit)
                        if loop.current.face is None
                        else None
                    )
                    evidence = _fresh_raw_evidence(
                        self.layout,
                        search.accepted_lambdas,
                        search.accepted_fit,
                        self.config,
                        face=loop.current.face,
                        penalty_memo=self.penalty_memo,
                        inputs=loop.accepted_inputs,
                        states=loop.current.evidence.components,
                    )
                else:
                    evidence = loop.current.evidence
                self.history.append(
                    newton_iteration_record(
                        iteration=len(self.history) + 1,
                        state=loop.current,
                        proposed_lambdas=search.proposed_lambdas,
                        lambdas_after=search.accepted_lambdas
                        if accepted and search.accepted_lambdas
                        else loop.current.lambdas,
                        objective_after=search.accepted_objective
                        if accepted and search.accepted_objective is not None
                        else objective,
                        evidence=evidence,
                        fit_indices=tuple(search.fit_indices),
                        tolerances=tuple(search.tolerances),
                        accepted_fit=search.accepted_fit,
                        step_source=proposal.step_source if search.landing is None else "endpoint",
                        derivatives=recorded,
                        projected_gradient_norm=norm,
                        hessian_certificate=proposal.active_certificate,
                        ridge=proposal.ridge,
                        estimated_names=names,
                        endpoint_components=trial_names,
                    )
                )
                if accepted:
                    break
                if proposal.step_source == "interpolation" and loop.remaining > 0:
                    overshoot = None
                    continue
                if proposal.penalty_used and loop.remaining > 0:
                    # The derivative-free Hessian misjudged this point: form the exact
                    # Hessian here, as after a refused quasi-Newton step.
                    force_exact = True
                    continue
                if proposal.reused and loop.remaining > 0:
                    # The memory misjudged this point: form the exact Hessian here
                    # and step again before giving up on the line search.
                    loop.inverse_memory = None
                    force_exact = True
                    continue
                if (
                    proposal.step_source == "newton"
                    and (not proposal.hessian_trusted or proposal.ridge != 0.0)
                    and loop.remaining > 0
                ):
                    # WPS16 4(e): a refused mixed or modified Newton step falls back to the
                    # full quasi-Newton step from the same point, on the Hessian pass
                    # already formed. Only a refused unmodified Newton step ends the search.
                    newton_refused = True
                    checked_curvature = proposal.hessian_pass
                    continue
                # A dead line search with the gradient under the bar is convergence
                # at precision (the scalar path's classify_dead_feasible_exit).
                if not self.stationary and norm < score_bar:
                    return self._converged_outcome(
                        recorded,
                        workspace,
                        names=names,
                        gradient=gradient,
                        norm=norm,
                        score_bar=score_bar,
                        score_scale=score_scale,
                        blocking=blocking,
                    )
                return self._finish("objective_rejected", recorded, norm, workspace)
            workspace.clear()
            assert search.accepted_fit is not None and search.accepted_lambdas is not None
            assert search.accepted_objective is not None
            if held is not None and len(search.fit_indices) == 1:
                assert derivatives.held is not None
                moved = search.accepted_fit.coefficients - loop.current.fit.coefficients
                loop.pace.last = (derivatives.held.step, moved[list(self.layout.held)])
            # Do not request another full pass if this step already used full second
            # derivatives (including any held scales) and was still shortened.
            own_scales = loop.shortened or not self.layout.held_scales
            told = proposal.hessian_pass is not None and own_scales
            loop.record_accepted_step(
                recorded=recorded,
                rho=rho,
                gradient=proposal.gradient,
                certificate=certificate,
                objective=objective,
                penalty_used=proposal.penalty_used,
                shortened=search.shortened and not told,
                seed=proposal.seed,
                landing=search.landing,
                trial_names=trial_names,
                accepted_lambdas=search.accepted_lambdas,
                accepted_fit=search.accepted_fit,
                accepted_objective=search.accepted_objective,
                evidence=evidence,
                fit_index=search.fit_indices[-1],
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
    """Refine an accepted smoothing state by minimising negative LAML ``V(rho)`` in bounded ``rho = log(lambda)``.

    Each smoothing component ``j`` is constrained to the box
    ``[log(lower_j), log(upper_j)]``, where ``lower_j = efs_config.lower(j)``
    and ``upper_j`` is ``upper_bounds[j]`` when supplied, else
    ``efs_config.upper(j)`` (``upper_bounds`` raises the ceiling for components
    released beyond the nominal cap). Projecting the exact gradient onto this
    box zeroes outward components at bounds — negative gradient at an upper
    bound, positive at a lower bound — giving the KKT stationarity test for
    box-constrained minimisation.

    **Curvature sources, cheapest first**

    * ``B`` (penalty-only Hessian): every term of the exact Hessian needing no
      third or fourth likelihood derivative (Wood, Pya and Säfken 2016 [WPS16],
      sec. 3; Wood and Fasiolo 2017, sec. 3). Computed free with each gradient pass.
    * Secant memory: a Powell-damped BFGS inverse Hessian updated on every
      accepted step. Reused to step only when seeded from a certified, positive
      definite exact Hessian and until a step from it is refused — or, when
      held coefficients step beside smoothing penalties, shortened by a trial
      refused on its objective, in which case the memory is dropped too.
    * Exact Hessian pass on the gradient pass's stencils. Only an exact Hessian
      is ever published (or none); ``B`` steers steps only. When held
      coefficients step beside smoothing penalties, the step after a shortened
      one is formed here regardless of the short step's source, with full
      second derivatives for held scales instead of average information (a
      safeguard against kept or partial curvature that stays too weak and
      causes repeated backtracking). If a step on that full Hessian is itself
      shortened, the following step resumes normal source selection rather than
      forcing another full pass; searches with no shortened step form no extra
      pass.

    **Per-iteration loop**

    1. *Gradient & secant update:* evaluate the exact gradient at the current fit
       (reusing ``entry`` on iteration 1 when ``entry.fit is state.fit``), reset
       curvature memory on provenance changes, update the BFGS memory and test
       whether the last ``B`` step halved the directional gradient.
    2. *Classify & stop test:* project the gradient onto the box, freeze flat
       directions (``freeze_flat_directions``, WPS16 step 4(b)) and resolved
       outward-bound terms, and keep sign-uncertain free terms
       (``certificate >= |g|``) on their Fellner–Schall log steps. With
       ``tol = efs_config.stationarity_tolerance``, stop when Wood's compound
       criterion, active positive definiteness (no shoulder, not contradicted by
       the last exact pass) and the capped Newton decrement
       ``-0.5 * g' p <= tol * (1 + |V|)`` (with ``p`` from ``newton_direction``)
       all hold. Under ``outer="efs+stationary"``, an all-frozen point converges
       outright (after any endpoint landing), while inward-pulling frozen terms
       and regular stops are verified against an exact Hessian pass.
    3. *Step ladder:* pick the first applicable direction — (a) cubic overshoot
       interpolation along the previous step (``overshoot_minimiser``);
       (b) unmodified Cholesky Newton on ``B`` (only under
       ``newton_hessian="penalty"`` when admitted and unrefuted); (c) reusable
       BFGS memory; (d) exact Hessian pass (full/``|Lambda|``-modified Newton if
       all active diagonals are certified, hybrid exact-Newton + BFGS on
       uncertified active terms per WPS16 4(b)/(e), else full BFGS).
    4. *Trial & escalation:* try any ``endpoint_trial`` flat-tail landings onto
       their upper bounds first (kept when rank-matched objective is no worse),
       otherwise run Armijo backtracking (``c1 = 1e-4``) through warm-started
       fits. Refused steps retry from the same point down the ladder
       (interpolation -> next source; ``B`` or reused memory -> exact pass;
       mixed or modified Newton -> full BFGS on the same pass).

    **When ``B`` may step and judge curvature**

    ``B`` omits the mode-response terms carrying third and fourth likelihood
    derivatives, which grow where data curvature cancels penalty curvature.
    Under ``newton_hessian="penalty"``, ``B`` steps (requiring an unmodified
    scaled Cholesky factor) and judges the stop's eigenvalue positive-definite
    arm only when the fit retains more than half its penalty curvature in every
    retained direction (``_admits_penalty_hessian``, enforced on trial fits of a
    ``B`` step too) and ``B`` has not been refuted since the last exact pass.
    Under ``newton_hessian="exact"`` (every schedule except ``"efs+finish"``),
    ``B`` never steps, and the stop judges curvature on reusable secant memory,
    else on ``B`` (without the admission gate) beside the last exact Hessian's
    verdict.

    **Endpoint landing**

    On an infinite tail ``V(rho) = V_inf + c exp(-rho)``, Newton moves roughly
    one unit per iteration; bound-constrained Newton reaches the bound by
    landing on it (Mishchenko, Holmgren and Ronnegard, arXiv 0711.2619,
    sec. 4.3). ``endpoint_trial(state, log_steps, names)`` selects flat tails to
    snap onto their upper bounds (each once per search) before backtracking and
    before a converged point is returned. A kept landing drops the secant memory
    so the next pass reassesses the bound with an exact gradient.

    **Side effects & return value**

    Appends trial records to ``history`` and trial fits to ``coefficient_fits``,
    compacting old fits as configured; a convergence check that runs no trial
    appends no records to either list. ``budget`` caps step attempts (including
    retries and endpoint trials), and ``cap_tolerance`` sets the outward-gradient
    bar for ``"cap_pressure"`` outside ``"efs+stationary"`` (``None`` reads
    ``efs_config.tolerance``). Returns a ``NewtonEndgameOutcome`` whose ``kind``
    is one of:

    * ``"stationary"``: the stop test passed with no material cap pressure.
    * ``"cap_pressure"``: stationary, but at least one upper-bound component has
      a materially outward gradient (named in ``cap_pressure``).
    * ``"gradient_unresolved"``: gradient certificates block the stop or all
      certified progress, provenance switched twice consecutively, or a required
      exact Hessian under ``"efs+stationary"`` failed or curved downward along
      an unsigned free term.
    * ``"derivative_unavailable"``: the gradient pass failed (caller resumes EFS).
    * ``"max_iterations"``: ``budget`` step attempts were exhausted.
    * ``"objective_rejected"``: no step could be accepted or formed.
    """
    runner = _NewtonEndgame(
        family,
        layout,
        y,
        likelihood_plan,
        state=state,
        solver_config=solver_config,
        efs_config=efs_config,
        chunk_size=chunk_size,
        phase_recorder=phase_recorder,
        reuse_session=reuse_session,
        history=history,
        coefficient_fits=coefficient_fits,
        upper_bounds=upper_bounds,
        budget=budget,
        cap_tolerance=cap_tolerance,
        endpoint_trial=endpoint_trial,
        entry=entry,
        penalty_memo=penalty_memo,
    )
    # Release the caller-passed EntryGradient (and its O(n K^2) workspace)
    # once ownership has moved to runner so it does not stay live across run().
    del entry
    return runner.run()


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
