"""Shape-constrained coefficients for SuperLSS: the rows, a sequential QP, and the face it ends on.

A ``Constraint.fit`` rule reaches a compiled design as linear rows ``A b >= c`` on its term's
solver coefficients (``GroupSlice.constraints``, the SuperGLM spline builders' rows). SuperLSS
chooses its smoothing without the rows, then refits the coefficients at that smoothing under
them, as ``SuperGLM`` documents for its own constrained terms. The refit is sequential quadratic
programming from a feasible start (Wood 2026, "Shape constrained additive smooth models",
Statistical Modelling; Nocedal and Wright 2006, ch. 18): each step solves the convex QP
``min  d' H d / 2 - s' d   s.t.  A (b + d) >= c`` over the solver's own penalized Newton model
(``s`` the penalized score, ``H`` the positive-definite penalized curvature), written for the
new point ``b + d`` as the SuperGLM QP route writes it so every row is read at the scale of its
own action, with the repository's active-set QP (``solvers/constrained_qp.py``), then backtracks along ``d`` on the
penalized log-likelihood. Every iterate is feasible, since the rows are linear and both ends of
a step are, so that likelihood is the merit function.

The rows binding at the end hold the fit on an affine face (``ShapeFace``). The solver's own
face fit then certifies it, and the degrees of freedom of the fit are those of the fit on that
face, read from ``Z (Z' H Z)^+ Z'`` as the SuperGLM QP route reads its own. The covariance the
fit reports is the one it had without the rules (``inference.compute_joint_inference``): the
face's is conditional on which rows bind, and its intervals cover too rarely (Wood 2026,
section 5.1).
"""

from __future__ import annotations

import time
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm._roundoff import gamma
from superglm.distributional.family import DistributionalFamily, FamilyLikelihoodPlan
from superglm.distributional.layout import StackedLayout
from superglm.distributional.predictor import CompiledPredictor
from superglm.distributional.results.shape import ShapeFace, ShapeFit, ShapeTermRecord
from superglm.distributional.results.solver import DenseSolverConfig, DenseSolverResult
from superglm.distributional.smoothing.penalty_face import PenaltyFace, _null_space_and_range
from superglm.distributional.solver import chunks as chunking
from superglm.distributional.solver import solver as _solver
from superglm.distributional.timing import FitPhaseRecorder
from superglm.features._interaction_rules import rules_text
from superglm.features._spline_penalties import leads_with_line, line_beside_limit
from superglm.features.constraint import rules_of
from superglm.features.given_curve import closest_miss
from superglm.links import LogLink
from superglm.solvers.constrained_qp import (
    _IMPLIED_TOL,
    QPResult,
    _constraint_structure,
    _ConstraintStructure,
    _feasibility_slack,
    _is_feasible,
)
from superglm.solvers.irls_direct._finalise import _binding_rank
from superglm.solvers.irls_direct._qp import (
    _QP_FEASIBILITY_TOL,
    _binding_rows,
    _solve_constrained_qp_with_cold_retry,
)
from superglm.types import stack_group_constraints

# Projecting onto the rows is one QP when the curvature is a good model of the likelihood;
# a few more allow for a step the predictor cap shortened.
_MAX_PROJECTIONS = 8

# One entry of ``ShapeRows.terms``.
_Term = tuple[str, str, slice, slice, tuple[tuple[Hashable, slice], ...]]


class _Line(NamedTuple):
    """The straight line beside the curve a P-spline's penalty leaves free (``line_beside_limit``).

    ``rows`` are those of ``ShapeRows.A`` that only a bend moves, ``columns`` a group's in the
    stack and ``curve`` the line's coefficients on them, at unit length.
    """

    rows: NDArray[np.intp]
    columns: slice
    curve: NDArray[np.float64]


@dataclass(frozen=True)
class ShapeRows:
    """Every term's fit-time rows as ``A b >= c`` on the stacked coefficients.

    ``terms`` lists, per constrained term, its qualified name, the rules as written, its rows
    ``rows`` in ``A``, its coefficients ``columns`` in the stack and ``reached``: for each group
    its rows also sit on (``.with_interactions``), that group's interaction and its
    coefficients in the stack. ``equal`` are the rows that come as a row and its opposite.
    ``lines`` are the straight lines of the P-splines under a curvature rule.
    """

    A: NDArray[np.float64]
    b: NDArray[np.float64]
    terms: tuple[_Term, ...]
    equal: list[int]
    lines: tuple[_Line, ...] = ()

    @property
    def checkpoints(self) -> NDArray[np.bool_]:
        """The rows to count: a pair of opposite rows is one."""
        counted = np.ones(len(self.A), dtype=bool)
        for _, _, rows, _, _ in self.terms:
            pairs = [i for i in self.equal if rows.start <= i < rows.stop]
            counted[pairs[len(pairs) // 2 :]] = False
        return counted


def shape_rows(layout: StackedLayout, compiled: Sequence[CompiledPredictor]) -> ShapeRows | None:
    """The stacked rows of every compiled group that carries fit-time rules, or ``None``.

    A curvature row is exactly zero on the coordinate that draws a straight line. A row's
    rounding there is no bound on the line, and on knots far apart it can pass the row's
    other entries.
    """
    blocks: list[NDArray] = []
    bounds: list[NDArray] = []
    terms: list[_Term] = []
    equal: list[int] = []
    lines: list[_Line] = []
    width = layout.n_coefficients
    row = 0
    for state, built in zip(layout.predictors, compiled, strict=True):
        slope_start = state.coefficient_slice.start + int(state.intercept_index is not None)
        # one predictor's groups at its slopes: a row never reaches an intercept
        block, bound, held = stack_group_constraints(state.groups, width, offset=slope_start)
        blocks.append(block)
        bounds.append(np.asarray(bound, dtype=np.float64))
        placed = {g.name: slice(slope_start + g.start, slope_start + g.end) for g in state.groups}
        maps = {
            g.name: getattr(matrix, "R_inv", None)
            for g, matrix in zip(state.groups, state.design.group_matrices, strict=True)
        }
        feature = {g.name: g.feature_name for g in state.groups}
        ruled = ((g, g.constraints) for g in state.groups if g.constraints is not None)
        for (group, constraints), rows in zip(ruled, held, strict=True):
            rules = rules_of(built.compiled.specs.get(group.feature_name))
            ispec = built.compiled.interaction_specs.get(group.feature_name)
            text = rules.describe() or rules_text(ispec, built.compiled.specs) or "shape rule"
            at = slice(row + rows.start, row + rows.stop)
            reached = tuple((feature[name], placed[name]) for name, _ in constraints.linked)
            if constraints.bends is not None and np.any(constraints.bends):
                term = built.compiled.specs.get(group.feature_name)
                spline = getattr(term, "_basis_spline", term)
                on = rows.start + np.flatnonzero(constraints.bends)
                for name in (group.name, *(name for name, _ in constraints.linked)):
                    if leads_with_line(spline, maps[name]):
                        block[on, placed[name].start] = 0.0
                    elif (line := line_beside_limit(spline, maps[name])) is not None:
                        lines.append(_Line(row + on, placed[name], line))
            terms.append((f"{state.name}:{group.name}", text, at, placed[group.name], reached))
            equal.extend(range(at.start, at.start + constraints.n_equal))
        row += block.shape[0]
    if not terms:
        return None
    return ShapeRows(np.vstack(blocks), np.concatenate(bounds), tuple(terms), equal, tuple(lines))


def _qp_step(
    curvature: NDArray,
    target: NDArray,
    anchor: NDArray,
    A: NDArray,
    rhs: NDArray,
    active: list[int] | None,
    structure: _ConstraintStructure,
    config: DenseSolverConfig,
) -> QPResult | None:
    """The QP's new point ``x`` for ``curvature @ x = target`` under the rows, damping as
    ``_solve_direction`` does if the curvature is indefinite.

    ``target`` is ``curvature @ anchor + score``, so the unconstrained point is the Newton step
    from ``anchor``. A damped curvature ``curvature + shift * D`` takes ``shift * D @ anchor`` into
    its target too: the step from ``anchor`` is then the damped Newton step, not one pulled toward
    zero.
    """
    diagonal = np.maximum(np.abs(np.diag(curvature)), np.finfo(np.float64).tiny)
    # Zero-curvature columns (such as separated levels) are undetermined in an undamped QP and
    # get pulled to zero; damping keeps them near ``anchor`` or at the nearest feasible bound.
    idle = np.diag(curvature) == 0.0
    diagonal[idle] = np.max(diagonal)
    shifts = [] if idle.any() else [0.0]
    shifts.extend(
        config.initial_levenberg_shift * config.levenberg_growth**attempt
        for attempt in range(config.max_levenberg_attempts)
    )
    for shift in shifts:
        system = curvature if shift == 0.0 else curvature + shift * np.diag(diagonal)
        shifted = target if shift == 0.0 else target + shift * diagonal * anchor
        try:
            result = _solve_constrained_qp_with_cold_retry(
                system, shifted, A, rhs, active, structure=structure, max_iter=200
            )
            # The QP starts from the unconstrained point moved onto the rows, which need not reach
            # them; where zero meets every row, that start does.
            if not result.converged and np.all(rhs <= 0.0):
                retry = _solve_constrained_qp_with_cold_retry(
                    system,
                    shifted,
                    A,
                    rhs,
                    None,
                    structure=structure,
                    max_iter=200,
                    beta_start=np.zeros(A.shape[1]),
                )
                result = retry if retry.converged else result
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.all(np.isfinite(result.beta)):
            return result
    return None


def _moves(A: NDArray, face: PenaltyFace) -> NDArray[np.bool_]:
    """Whether each row of ``A`` changes along ``face``, and not by its rounding alone."""
    along = np.linalg.norm(A @ face.null_basis, axis=1)
    return along > _IMPLIED_TOL * np.linalg.norm(A, axis=1)


def _face_through(anchor: NDArray, base: PenaltyFace) -> ShapeFace:
    """``base`` moved to run through ``anchor``: its terms keep the bend they have there."""
    return ShapeFace(
        component_names=base.component_names,
        coefficient_names=base.coefficient_names,
        constraint_matrix=np.asarray(base.constraint_matrix, dtype=np.float64),
        null_basis=np.asarray(base.null_basis, dtype=np.float64),
        constraint_basis=np.asarray(base.constraint_basis, dtype=np.float64),
        constraint_rank=base.constraint_rank,
        anchor=anchor,
        base=base,
    )


def _face_of(
    held: NDArray, anchor: NDArray, base: PenaltyFace | None, names: tuple[str, ...]
) -> ShapeFace | None:
    """The affine face through ``anchor`` that the binding rows ``held`` hold, inside ``base``."""
    width = held.shape[1]
    inside = np.eye(width) if base is None else np.asarray(base.null_basis, dtype=np.float64)
    reduced = held @ inside
    norms = np.linalg.norm(reduced, axis=1)
    kept = norms > np.finfo(np.float64).eps * max(1.0, float(np.max(norms, initial=0.0)))
    if not np.any(kept):
        return None
    touched, vt, rank = _binding_rank(reduced[kept])
    if rank == 0:
        return None
    row_space = np.zeros((inside.shape[1], rank))
    row_space[touched] = vt[:rank].T
    free = np.zeros((inside.shape[1], inside.shape[1] - rank))
    untouched = np.setdiff1d(np.arange(inside.shape[1]), touched)
    free[untouched, np.arange(untouched.size)] = 1.0
    free[np.ix_(touched, np.arange(untouched.size, free.shape[1]))] = vt[rank:].T
    constraint_basis = inside @ row_space
    constraint = constraint_basis @ constraint_basis.T
    if base is not None:
        constraint = constraint + np.asarray(base.constraint_matrix, dtype=np.float64)
        constraint_basis = np.column_stack((base.constraint_basis, constraint_basis))
    return ShapeFace(
        component_names=() if base is None else base.component_names,
        coefficient_names=names,
        constraint_matrix=0.5 * (constraint + constraint.T),
        null_basis=inside @ free,
        constraint_basis=constraint_basis,
        constraint_rank=constraint_basis.shape[1],
        anchor=anchor,
        base=base,
    )


def _slack(A: NDArray, b: NDArray, beta: NDArray, scale: NDArray) -> NDArray[np.float64]:
    """The slack of the rows ``A beta >= b`` on their own scale, or zero for a miss by rounding.

    A curve held level everywhere has coefficients at round-off, whose own scale reads that as
    a miss: the row's opposite then binds on the whole fit's scale (``_binding_rows``).
    """
    slack = _feasibility_slack(A, beta, b)
    for i in _missed(slack, A.shape[1]):
        if len(_binding_rows(-A[[i]], -b[[i]], beta, scale)):
            slack[i] = 0.0
    return slack


def _missed(slack: NDArray, width: int) -> NDArray[np.intp]:
    """The rows, over ``width`` columns, that ``slack`` says are missed."""
    return np.flatnonzero(slack < -_QP_FEASIBILITY_TOL - gamma(width + 2))


def _column_scale(geometry: Any) -> NDArray[np.float64]:
    """The working columns' norms, which ``_binding_rows`` reads a fit's scale from."""
    return np.sqrt(np.maximum(np.diag(np.asarray(geometry.data_curvature)), 0.0))


def _term_changes(
    layout: StackedLayout,
    rows: ShapeRows,
    weights: NDArray,
    before: NDArray,
    after: NDArray,
    binding: NDArray,
) -> tuple[ShapeTermRecord, ...]:
    """Per term: rows, rows binding, and the largest change of its centred effect on the data.

    The effect is the term's together with the interactions its rows reach: the rows hold
    their sum, so a rule can move the sum while the term's own curve stands still.
    """
    records: list[ShapeTermRecord] = []
    total = float(np.sum(weights))
    counted = rows.checkpoints
    for name, text, row_slice, columns, reached in rows.terms:
        state = layout.predictor(name.partition(":")[0])
        slope_start = state.coefficient_slice.start + int(state.intercept_index is not None)
        moved = np.r_[(columns, *(held for _, held in reached))]
        change = np.zeros(state.design.p)
        change[moved - slope_start] = after[moved] - before[moved]
        # a fit the rules left alone moved nothing: no row pass for its record
        effect = (
            np.asarray(state.design.matvec(change), dtype=np.float64)
            if np.any(change)
            else np.zeros(state.design.n)
        )
        centred = effect - float(weights @ effect) / total
        records.append(
            ShapeTermRecord(
                term=name,
                rules=text,
                n_rows=int(np.count_nonzero(counted[row_slice])),
                n_binding=int(np.count_nonzero((binding & counted)[row_slice])),
                largest_change=float(np.max(np.abs(centred), initial=0.0)),
                log_scale=isinstance(state.link, LogLink),
                # a term's jumps and kinks are its own
                reached=tuple(
                    dict.fromkeys(each for each, _ in reached if f"{state.name}:{each}" != name)
                ),
            )
        )
    return tuple(records)


def _straightened(
    layout: StackedLayout, base: PenaltyFace, rows: ShapeRows
) -> tuple[PenaltyFace, ShapeRows]:
    """``base`` and ``rows`` with each P-spline at its smoothing limit on the straight line itself.

    The curve that limit leaves bends slightly at its ends (``line_beside_limit``). A curvature
    rule allows no bend, so the only multiple of that curve to meet it is zero, however steep the
    line beside it.
    """
    limits = [
        part.group_sl
        for part in layout.penalties
        if part.name in base.component_names
        and part.rank == part.group_sl.stop - part.group_sl.start - 1
    ]
    lines = [line for line in rows.lines if line.columns in limits]
    if not lines:
        return base, rows
    A, constraint = rows.A.copy(), np.array(base.constraint_matrix, dtype=np.float64)
    for on, columns, curve in lines:
        A[on, columns] -= np.outer(A[on, columns] @ curve, curve)
        constraint[columns, columns] = np.eye(len(curve)) - np.outer(curve, curve)
    null_basis, constraint_basis = _null_space_and_range(constraint, base.constraint_rank)
    straight = ShapeFace(
        component_names=base.component_names,
        coefficient_names=base.coefficient_names,
        constraint_matrix=constraint,
        null_basis=null_basis,
        constraint_basis=constraint_basis,
        constraint_rank=base.constraint_rank,
        anchor=np.zeros(layout.n_coefficients),
        base=base,
    )
    return straight, replace(rows, A=A)


def _rows_on(A: NDArray, face: PenaltyFace) -> NDArray:
    """``A`` with zero for each row that all of ``face`` meets.

    Such a row, as a straight line meets a convex rule, is held by the smoothing and not by the
    rule. It is zero, and not its rounding, which a solver that scales its rows would read as a
    bound on the line.
    """
    return np.where(_moves(A, face)[:, None], A, 0)


def refit_with_shape_rules(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    penalty: NDArray,
    unconstrained: DenseSolverResult,
    rows: ShapeRows,
    *,
    lambdas: Mapping[str, float],
    config: DenseSolverConfig | None = None,
    chunk_size: chunking.ChunkSize | None = None,
    phase_recorder: FitPhaseRecorder | None = None,
    session: _solver._DenseObservedReuseSession | None = None,
) -> tuple[DenseSolverResult, ShapeFit]:
    """Refit ``unconstrained``'s coefficients at its smoothing under ``rows``.

    Returns ``unconstrained`` itself, with a record that nothing was applied, when it already
    meets every row. Otherwise returns the fit on the face of the rows that bind, certified by
    the solver's face fit, so its degrees of freedom treat those rows as fixed.
    A refit that does not converge, or finds no feasible point, is returned and disclosed
    (``converged`` False with the reason), never refused. Where the smoothing fixed a term to a
    face on which nothing meets the rows, as a straight line, the term takes the least bend that
    does, read at ``lambdas``, its finite strengths. A P-spline on its face is refitted on the
    straight line that face stands for (``_straightened``), and bends from that line. Refits of
    one design share a ``session``.
    """
    started = time.perf_counter()
    solver_config = DenseSolverConfig() if config is None else config
    A, b = rows.A, rows.b
    base = unconstrained.coefficient_face
    if base is not None:
        A = _rows_on(A, base)
    structure = _constraint_structure(A, [i for i in rows.equal if A[i].any()])
    beta0 = np.asarray(unconstrained.coefficients, dtype=np.float64)
    weights = np.asarray(likelihood_plan.weights.values, dtype=np.float64)
    scale = np.zeros(A.shape[1])

    def record(
        result: DenseSolverResult,
        *,
        applied: bool,
        converged: bool,
        reason: str,
        iterations: int = 0,
        backtracks: int = 0,
        binding: NDArray | None = None,
    ) -> tuple[DenseSolverResult, ShapeFit]:
        beta = np.asarray(result.coefficients, dtype=np.float64)
        flags = np.zeros(A.shape[0], dtype=bool) if binding is None else binding
        slack = _slack(A, b, beta, scale)
        unruled = applied and result is unconstrained
        # A refit that stopped short is a fit that did not converge, whatever the solver said
        # of the fit it started from.
        if applied and not converged:
            unsaid = reason in ("no_feasible_start", "least_bend")
            solver_reason = "line_search_failed" if unsaid else reason
            result = replace(result, converged=False, convergence_reason=solver_reason)
        return result, ShapeFit(
            unruled=unruled,
            terms=_term_changes(layout, rows, weights, beta0, beta, flags),
            applied=applied,
            converged=converged,
            reason=reason,
            iterations=iterations,
            backtracks=backtracks,
            n_rows=int(np.count_nonzero(rows.checkpoints)),
            n_binding=int(np.count_nonzero(flags & rows.checkpoints)),
            max_violation=float(max(0.0, -np.min(slack, initial=0.0))),
            unconstrained_coefficients=beta0,
            unconstrained_penalized_log_likelihood=float(unconstrained.penalized_log_likelihood),
            penalized_log_likelihood=float(result.penalized_log_likelihood),
            seconds=time.perf_counter() - started,
            # The fit publishes the covariance with no shape row held (``_fit_candidate``).
            covariance="rule_free",
        )

    if _is_feasible(A, beta0, b, _QP_FEASIBILITY_TOL, abs_A=structure.abs_entries):
        return record(unconstrained, applied=False, converged=True, reason="not_violated")

    # Clear ``informed`` so the constrained refit reads full scores along directions that the
    # data alone left unestimated, allowing binding shape rules to place them at their bounds.
    layout = replace(layout, informed=None)
    start, left, straight = beta0, None, False
    if base is not None and rows.lines:
        limit = base
        base, rows = _straightened(layout, limit, rows)
        if base is not limit:
            start, A = base.project(beta0), _rows_on(rows.A, base)
            structure = _constraint_structure(A, [i for i in rows.equal if A[i].any()])

    # Zero is on every face, and meets every row but an anchor's or a cap's against a given curve.
    if base is not None and np.any(b > 0.0) and closest_miss(A @ base.null_basis, b):
        straight = base is not unconstrained.coefficient_face
        left, base = (base, penalty), None
        penalty = layout.penalty_matrix(lambdas)
        A, structure = rows.A, _constraint_structure(rows.A, rows.equal)

    session = _solver._DenseObservedReuseSession() if session is None else session
    memoised = (
        session.dense_matrices(layout, phase_recorder=phase_recorder)
        if chunk_size is None
        else None
    )

    def context_on(base: PenaltyFace | None, penalty: NDArray):
        return _solver._validated_context(
            family,
            layout,
            y,
            likelihood_plan,
            penalty,
            coefficient_curvature=solver_config.coefficient_curvature,
            chunk_size=chunk_size,
            coefficient_face=base,
            dense_matrices=memoised,
            _reuse_session=session,
        )

    context = context_on(base, penalty)
    inside = None if base is None else np.asarray(base.null_basis, dtype=np.float64)
    A_inside, inside_b, inner = A, b, structure
    if inside is not None:
        A_inside = A @ inside
        # A level stretch of a curve that is level throughout on the face is no row there.
        inner = _constraint_structure(A_inside, [i for i in rows.equal if A_inside[i].any()])

    def reduce(vector: NDArray) -> NDArray:
        return vector if inside is None else inside.T @ vector

    def lift(vector: NDArray) -> NDArray:
        return vector if inside is None else inside @ vector

    def measure(state: _solver._AcceptedState):
        return _solver._measured_geometry(
            context, state, solver_config.coefficient_curvature, phase_recorder
        )

    def reduced_curvature(geometry) -> NDArray:
        matrix = np.asarray(geometry.penalized_curvature, dtype=np.float64)
        return matrix if inside is None else inside.T @ matrix @ inside

    state = _solver._evaluate_state(context, start, phase_recorder=phase_recorder)
    if state is None:
        return record(unconstrained, applied=True, converged=False, reason="no_ascent_direction")
    geometry = measure(state)
    beta = start
    active: list[int] | None = None

    def propose(geometry, beta: NDArray, *, with_score: bool) -> tuple[QPResult, NDArray] | None:
        """The QP's new point for the model at ``beta`` and its step, or None when the QP finds
        none; the model's pure projection without the score."""
        matrix = reduced_curvature(geometry)
        here = reduce(beta)
        score = reduce(np.asarray(geometry.score_penalized, dtype=np.float64))
        target = matrix @ here + (score if with_score else 0.0)
        found = _qp_step(matrix, target, here, A_inside, inside_b, active, inner, solver_config)
        return None if found is None else (found, lift(found.beta) - beta)

    # A feasible start: the unconstrained fit projected onto the rows in the curvature's metric,
    # which is the first QP, since the score vanishes there.
    projected = True
    for _ in range(_MAX_PROJECTIONS):
        if _is_feasible(A, beta, b, _QP_FEASIBILITY_TOL, abs_A=structure.abs_entries):
            break
        proposal = propose(geometry, beta, with_score=False)
        if proposal is None:
            break
        step, direction = proposal
        # The projection lands on the rows whatever the response's units; only a move the link
        # cannot evaluate is taken in the solver's capped steps instead.
        candidate = beta + direction
        moved = _solver._evaluate_state(context, candidate, phase_recorder=phase_recorder)
        projected = projected and step.converged and moved is not None
        if moved is None:
            capped, _ = _solver._cap_predictor_step(
                context, state, direction, solver_config.max_predictor_step
            )
            candidate = beta + capped
            moved = _solver._evaluate_state(context, candidate, phase_recorder=phase_recorder)
        if moved is None:
            break
        beta, state = candidate, moved
        geometry = measure(state)
        active = step.active_set
    scale = _column_scale(geometry)
    if _missed(_slack(A, b, beta, scale), A.shape[1]).size:
        return record(unconstrained, applied=True, converged=False, reason="no_feasible_start")

    # At strengths this far above the data's, the projection is the smoothest curve that meets the
    # rows, and every such curve has its bend. That bend is held (the null-space method, Nocedal
    # and Wright 2006, section 16.2) and the data choose the rest: under the strengths themselves
    # the likelihood they choose by is below the penalty's rounding. They would also flatten a
    # P-spline put on its straight line, so there a bend that may not be the least is held too.
    resting: PenaltyFace | None = base
    if left is not None and (projected or straight):
        base, penalty = left
        resting = _face_through(beta, base)
        along = np.asarray(base.null_basis, dtype=np.float64)
        bend = beta - along @ (along.T @ beta)
        size = float(np.linalg.norm(bend))
        # The bend is a coordinate that two rows fix, so that each rule's row is read at its size.
        inside = np.column_stack((along, bend / size))
        fixed = np.eye(inside.shape[1])[-1:]
        moves = _moves(A, base)
        A_inside = np.vstack([np.where(moves[:, None], A @ inside, 0.0), fixed, -fixed])
        inside_b = np.r_[np.where(moves, b, 0.0), size, -size]
        inner, active = _constraint_structure(A_inside), None
        context = context_on(base, penalty)
        state = _solver._evaluate_state(context, beta, phase_recorder=phase_recorder)
        if state is None:
            return record(
                unconstrained, applied=True, converged=False, reason="no_ascent_direction"
            )
        geometry = measure(state)

    iterations = backtracks = 0
    converged, reason = False, "max_iterations"
    last_active: list[int] = [] if active is None else list(active)
    tolerance = solver_config.tolerance
    for iterations in range(1, solver_config.max_iterations + 1):
        proposal = propose(geometry, beta, with_score=True)
        if proposal is None:
            converged, reason = False, "no_ascent_direction"
            break
        step, direction = proposal
        active = step.active_set
        last_active = [row for row in active if row < len(A)]
        step_relative = context.score_units.step_relative(direction, beta)
        if step.converged and step_relative <= tolerance:
            converged, reason = True, "kkt"
            break
        # A step that can add nothing to the log-likelihood is the last, however long it is: the
        # coefficient of a level with no response has no end to run to.
        gain = float(np.asarray(geometry.score_penalized, dtype=np.float64) @ direction)
        last = step.converged and abs(gain) <= tolerance
        capped, _ = _solver._cap_predictor_step(
            context, state, direction, solver_config.max_predictor_step
        )
        slope = float(np.asarray(geometry.score_penalized, dtype=np.float64) @ capped)
        accepted = None
        alpha = 1.0
        for attempt in range(solver_config.max_backtracks + 1):
            candidate = beta + alpha * capped
            trial = _solver._evaluate_state(
                context,
                candidate,
                phase_recorder=phase_recorder,
                derivative_order=2 if attempt == 0 else 0,
            )
            required = (
                state.penalized_optimizing_log_likelihood
                + solver_config.armijo_constant * alpha * slope
            )
            if trial is not None and trial.penalized_optimizing_log_likelihood >= required:
                if attempt:
                    trial = _solver._evaluate_state(
                        context, candidate, phase_recorder=phase_recorder
                    )
                accepted = (candidate, trial) if trial is not None else None
                break
            alpha *= solver_config.backtrack_factor
            backtracks += 1
        if accepted is not None:
            beta, state = accepted
            geometry = measure(state)
        if last or accepted is None:
            converged, reason = (True, "kkt") if last else (False, "line_search_failed")
            break

    # The fit is refined on the face of the rows that bind, which its degrees of freedom hold.
    # The other rows must still hold there: a refinement that crosses one steps back to where it
    # meets that row, which is then held too, and refines again (a primal active-set step).
    scale = _column_scale(geometry)
    held_rows = list(last_active)
    anchor = beta
    for _ in range(A.shape[0] + 1):
        rows_held = np.asarray(held_rows, dtype=np.intp)
        held = (
            _binding_rows(A[rows_held], b[rows_held], anchor, scale)
            if rows_held.size
            else np.empty((0, A.shape[1]))
        )
        face = _face_of(held, anchor, base, layout.coefficient_names) if held.shape[0] else None
        polished = _solver.fit_dense_fixed_lambda(
            family,
            layout,
            y,
            likelihood_plan,
            penalty,
            initial=anchor,
            config=solver_config,
            chunk_size=chunk_size,
            phase_recorder=phase_recorder,
            coefficient_face=face if face is not None else resting,
            _reuse_session=session,
        )
        moved = np.asarray(polished.coefficients, dtype=np.float64)
        crossed = _missed(_slack(A, b, moved, scale), A.shape[1])
        if not crossed.size:
            break
        before, after = A[crossed] @ anchor - b[crossed], A[crossed] @ moved - b[crossed]
        reach = np.clip(before / (before - after), 0.0, 1.0)
        anchor = anchor + float(np.min(reach)) * (moved - anchor)
        held_rows.append(int(crossed[np.argmin(reach)]))
    else:
        converged, reason = False, "line_search_failed"
    # A row binds by the reading that built the face, so the rows Diagnose names are the rows
    # the degrees of freedom hold.
    final = np.asarray(polished.coefficients, dtype=np.float64)
    binding = np.array(
        [_binding_rows(A[[i]], b[[i]], final, scale).shape[0] == 1 for i in range(A.shape[0])],
        dtype=bool,
    ) & np.any(A, axis=1)
    if not converged:
        polished = replace(polished, converged=False, convergence_reason=reason)
    elif not polished.converged:
        converged, reason = False, "line_search_failed"
    if straight and not projected:
        converged, reason = False, "least_bend"
    return record(
        polished,
        applied=True,
        converged=converged,
        reason=reason,
        iterations=iterations,
        backtracks=backtracks,
        binding=binding,
    )
