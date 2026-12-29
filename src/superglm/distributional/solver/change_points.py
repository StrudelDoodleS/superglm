"""Where a SuperLSS fit puts its change points: the fits its search compares, and the one it keeps.

A fit is compared on minus twice its penalised log-likelihood, at the smoothing chosen without
the jumps and kinks to find and the rules that end at change points. Each is the fit the same
places typed would have.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import numpy as np

from superglm._frame import EagerFrame
from superglm.distributional.layout import StackedLayout, build_stacked_layout
from superglm.distributional.predictor import CompiledPredictor, terms_of
from superglm.distributional.results.shape import ShapeFit
from superglm.distributional.results.solver import DenseSolverResult
from superglm.distributional.smoothing.penalty_face import build_penalty_face
from superglm.distributional.solver.chunks import materialize_terminal_predictions
from superglm.distributional.solver.shape import refit_with_shape_rules, shape_rows
from superglm.distributional.solver.solver import (
    DenseSolverConfig,
    DenseSolverError,
    _DenseObservedReuseSession,
    fit_dense_fixed_lambda,
)
from superglm.features._change_point_rows import Positions, without_always_level
from superglm.features.change_point import Measure, Placements
from superglm.features.constraint import declared_rules
from superglm.features.points import yet_to_find
from superglm.model.change_point_ops import on_wider_basis, place, put_rows, with_found_columns
from superglm.model.reml_setup import collect_reml_groups
from superglm.reml.penalty_algebra import build_penalty_components
from superglm.solvers.change_point_search import Refit
from superglm.solvers.constrained_qp import _is_feasible
from superglm.solvers.irls_direct._qp import _QP_FEASIBILITY_TOL

logger = logging.getLogger(__name__)

# A fit that did not converge and misses a row by more, on the row's scale, is outside its rules.
_OUTSIDE = 1e-9


class Ended(NamedTuple):
    """A fit, and what its shape rules did; None without one that has rows.

    ``bend`` is twice the penalty on the bend the rules force on a term whose smoothing fixed it
    straight. The refit holds that bend and leaves it out of its objective, and places are
    compared with it in.
    """

    result: DenseSolverResult
    shape: ShapeFit | None
    bend: float = 0.0


def search(
    placements: Placements,
    layout: StackedLayout,
    compiled: Sequence[CompiledPredictor],
    lambdas: Mapping[str, float],
    free: DenseSolverResult,
    base: Ended,
    *,
    smoothed: bool,
    frame: EagerFrame,
    data: tuple,
    **settings: Any,
) -> Ended:
    """The fit at the change points found, or ``base`` where no position could be fitted.

    ``free`` is the fit the smoothing was chosen on, and ``base`` the fit under every rule that
    ends at no change point, also returned where a place is found that its design has no
    column for. The compiled groups are left with the rows of the fit returned. ``frame`` is
    the rows fitted, ``data`` the family, the response and the likelihood plan, ``settings`` what
    ``free`` was solved with, and ``smoothed`` whether the fit chose its smoothing.
    """
    base = base._replace(bend=_bend(layout, lambdas, base.result))
    refits = _Refits(layout, compiled, lambdas, free, base, frame, data, settings)
    specs = {name: spec for name, (_, _, spec) in terms_of(compiled).items()}
    chosen = {
        f"{state.name}:{state.groups[component.group_index].feature_name}"
        for state in layout.predictors
        for component in state.penalties
        if smoothed and (component.lambda_policy is None or component.lambda_policy.mode != "fixed")
    }
    ended = place(
        placements,
        specs,
        refits,
        scale=1.0,
        tolerance=(settings["config"] or DenseSolverConfig()).tolerance,
        smoothed=chosen,
    )
    if ended is None or any(map(yet_to_find, specs.values())):
        refits.put({})
        ended = base
    return ended


def as_read(
    shape: ShapeFit, placements: Placements, compiled: Sequence[CompiledPredictor]
) -> ShapeFit:
    """``shape`` with the rules that end at change points as the fit holds and prints them."""
    read = {
        f"{built.name}:{group.name}": placements.read(rules).describe()
        for built in compiled
        for group in built.compiled.groups
        if (rules := declared_rules(built.compiled.specs.get(group.feature_name))).change_points
    }
    terms = tuple(replace(term, rules=read.get(term.term, term.rules)) for term in shape.terms)
    return replace(shape, terms=terms)


@dataclass
class _Refits:
    """The fits of one design with its change points placed, all at the smoothing of ``free``."""

    layout: StackedLayout
    compiled: Sequence[CompiledPredictor]
    lambdas: Mapping[str, float]
    # None where a wider design's could not be fitted, so none of these can be.
    free: DenseSolverResult | None
    base: Ended
    frame: EagerFrame
    data: tuple
    settings: dict[str, Any]
    # One of the compared fits' design, so their rows are read once.
    session: _DenseObservedReuseSession = field(default_factory=_DenseObservedReuseSession)
    measure: Measure = "log_likelihood"

    def put(self, positions: Positions) -> None:
        """Give the groups their rows at ``positions``."""
        for built in self.compiled:
            own, matrices = built.compiled, built.compiled.design.group_matrices
            put_rows(own.specs, own.interaction_specs, own.groups, matrices, positions)

    def at(self, positions: Positions) -> Refit:
        """The fit at ``positions``, without its fitted rows: a search holds many."""
        try:
            fits = self if self.free is None else self.with_points(positions)
            if fits.free is None:
                return Refit("failed")
            fits.put(positions)
            rows = shape_rows(fits.layout, fits.compiled)
            if rows is None:
                result, shape = fits.free, None
            else:
                family, y, plan = self.data
                result, shape = refit_with_shape_rules(
                    family,
                    fits.layout,
                    y,
                    plan,
                    fits.free.penalty,
                    fits.free,
                    rows,
                    lambdas=fits.lambdas,
                    session=fits.session,
                    **self.settings,
                )
            if result is not self.free:
                result = replace(result, eta=None, theta=None)
        except (ValueError, DenseSolverError) as why:
            logger.info("no fit with change points at %s: %s", list(positions.values()), why)
            return Refit("failed")
        if shape is not None and (
            shape.unruled or (not shape.converged and shape.max_violation > _OUTSIDE)
        ):
            return Refit("failed")
        ended = Ended(result, shape, _bend(fits.layout, fits.lambdas, result))
        rise = self.criterion(positions, ended) - self.criterion(positions, self.base)
        return Refit("converged" if result.converged else "not_converged", rise, ended)

    def with_points(self, positions: Positions) -> _Refits:
        """These fits with the columns that ``positions`` places."""
        if not self.moves:
            return self
        compiled, start = [], []
        for state, built in zip(self.layout.predictors, self.compiled, strict=True):
            own = built.compiled
            dm, groups, came = with_found_columns(
                own.design, own.groups, own.specs, positions, self.frame, own
            )
            own = replace(own, design=dm, groups=tuple(groups))
            placed = replace(built, compiled=own)
            compiled.append(placed if own.again is None else _with_penalties(placed))
            beta = self.free.coefficients[state.coefficient_slice]
            first = len(beta) - built.compiled.design.p
            start += [beta[:first], np.append(beta[first:], 0.0)[came]]
        return self._on(compiled, np.concatenate(start))

    @property
    def moves(self) -> bool:
        """Whether the design's columns move with the places to find."""
        return any(yet_to_find(spec) for *_, spec in terms_of(self.compiled).values())

    def unheld(self, name: str) -> _Refits:
        """These fits with the curve of ``name`` level only where a rule holds it at a position."""
        if self.free is None:
            return self
        i, column, spec = terms_of(self.compiled)[name]
        built, state, design = (
            self.compiled[i],
            self.layout.predictors[i],
            self.compiled[i].compiled,
        )
        spec = without_always_level(spec)
        dm, groups, moved = on_wider_basis(design.design, design.groups, column, spec)
        compiled = [*self.compiled]
        specs = {**design.specs, column: spec}
        wide = replace(design, design=dm, groups=tuple(groups), specs=specs)
        compiled[i] = _with_penalties(replace(built, compiled=wide))
        beta, at = self.free.coefficients, state.coefficient_slice
        first = at.start + int(state.intercept_index is not None)
        start = np.concatenate([beta[:first], moved(beta[first : at.stop]), beta[at.stop :]])
        return self._on(compiled, start)

    def _on(self, compiled: Sequence[CompiledPredictor], start: np.ndarray) -> _Refits:
        """These fits on the designs ``compiled``, with the rule-free one found from ``start``."""
        layout = build_stacked_layout(compiled)
        # An interaction on two levels has no penalty.
        lambdas = {n: self.lambdas[n] for n in layout.penalty_names}
        face = self.free.coefficient_face
        faces = () if face is None else [n for n in face.component_names if n in lambdas]
        family, y, plan = self.data
        try:
            free = fit_dense_fixed_lambda(
                family,
                layout,
                y,
                plan,
                layout.penalty_matrix({**lambdas, **dict.fromkeys(faces, 0.0)}),
                initial=start,
                coefficient_face=build_penalty_face(layout, faces) if faces else None,
                **self.settings,
            )
        except (ValueError, DenseSolverError):
            free = None
        session = _DenseObservedReuseSession()
        fits = replace(self, layout=layout, compiled=compiled, lambdas=lambdas)
        return replace(fits, free=free, session=session)

    def result(self, refit: Refit) -> Ended:
        return refit.fit

    def publish(self, positions: Positions, refit: Refit) -> Ended:
        """The fit that ended at ``refit``, with its fitted rows.

        One with a place to find is fitted again with it typed, and needs none.
        """
        result = refit.fit.result
        if self.moves:
            return refit.fit
        self.put(positions)
        if result.eta is None:
            eta, theta = materialize_terminal_predictions(
                self.layout,
                result.coefficients,
                chunk_size=result.resolved_chunk_size or len(self.data[1]),
            )
            result = replace(result, eta=eta, theta=theta)
        return refit.fit._replace(result=result)

    def deviance(self, ended: Ended) -> float:
        return -2.0 * ended.result.log_likelihood

    def criterion(self, positions: Positions, ended: Ended) -> float:
        # Use the penalised log-likelihood directly, excluding any REML tilt in ``result.objective``.
        return -2.0 * ended.result.penalized_log_likelihood + ended.bend

    def changes_nothing(self) -> bool:
        """Whether the fit under no rule that ends at a change point meets the rows in place."""
        rows = shape_rows(self.layout, self.compiled)
        return rows is None or _is_feasible(
            rows.A, self.base.result.coefficients, rows.b, _QP_FEASIBILITY_TOL
        )


def _bend(layout: StackedLayout, lambdas: Mapping[str, float], result: DenseSolverResult) -> float:
    """``Ended.bend`` of a fit of ``layout``, at the finite strengths ``lambdas``."""
    face = result.coefficient_face
    if face is None or not face.component_names:
        return 0.0
    straight = {name: lam * (name in face.component_names) for name, lam in lambdas.items()}
    beta = np.asarray(result.coefficients, dtype=np.float64)
    return float(beta @ np.asarray(layout.penalty_matrix(straight)) @ beta)


def _with_penalties(built: CompiledPredictor) -> CompiledPredictor:
    """A predictor with the penalties of its design."""
    matrices = list(built.compiled.design.group_matrices)
    penalised: list[tuple[int, object]] = [
        *collect_reml_groups(list(built.compiled.groups), matrices)
    ]
    components = build_penalty_components(matrices, penalised, certified=True)
    return replace(built, penalties=tuple(components))


__all__ = ["Ended", "as_read", "search"]
